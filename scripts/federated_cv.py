"""
python -u scripts/federated_cv.py --config configs/federated_cv.yaml
"""


import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import copy
import gc
import json
import random
import argparse
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from torch.amp import autocast, GradScaler

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    cohen_kappa_score,
)

import yaml
import timm


# =========================================================
# Args / Config
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="5-fold CV for centralized / FL baselines / FedVGA on 5-class DR grading"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/federated_cv.yaml",
        help="Path to YAML config file, relative to project root",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="Algorithms to run. Defaults to run_algorithms in the YAML config.",
    )
    return parser.parse_args()


def load_config():
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["_cli_algorithms"] = args.algorithms
    print(f"Using config: {config_path}", flush=True)
    return cfg


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    def __init__(self, mode: str = "max", patience: int = 5, min_delta: float = 0.0):
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, current_score: float) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            return False

        if self.mode == "max":
            improved = current_score > self.best_score + self.min_delta
        else:
            improved = current_score < self.best_score - self.min_delta

        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def find_first_existing(paths: List[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(f"None of these paths exists: {paths}")


def infer_image_col(df: pd.DataFrame, candidates: List[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Image column not found. Available columns: {list(df.columns)}")


def infer_label_col(df: pd.DataFrame, candidates: List[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Label column not found. Available columns: {list(df.columns)}")


def build_image_path(img_dir: Path, image_id: str) -> str:
    image_id = str(image_id)

    if Path(image_id).suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
        candidate = img_dir / image_id
        if candidate.exists():
            return str(candidate)

    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        candidate = img_dir / f"{image_id}{ext}"
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(f"Image not found for id={image_id} in {img_dir}")


def filter_five_class(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    df = df.copy()
    df = df[df[label_col].isin([0, 1, 2, 3, 4])].copy()
    df["label"] = df[label_col].astype(int)
    return df


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_confusion_matrix(cm: np.ndarray, save_path: Path):
    pd.DataFrame(cm).to_csv(save_path, index=False)


def save_confusion_matrix_json(cm: np.ndarray, save_path: Path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(cm.tolist(), f, ensure_ascii=False, indent=2)


def get_model_weights(model: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def set_model_weights(model: nn.Module, weights):
    model.load_state_dict(weights, strict=True)


def select_monitor_value(metrics: Dict, monitor: str) -> float:
    if monitor == "qwk":
        return metrics["qwk"]
    if monitor == "accuracy":
        return metrics["accuracy"]
    if monitor == "macro_f1":
        return metrics["macro_f1"]
    if monitor == "weighted_f1":
        return metrics["weighted_f1"]
    if monitor == "macro_recall":
        return metrics["macro_recall"]
    if monitor == "loss":
        return metrics["loss"]
    raise ValueError(f"Unsupported early stopping monitor: {monitor}")


def estimate_flops(model: nn.Module, input_size=(1, 3, 224, 224), device="cpu") -> Optional[float]:
    try:
        from fvcore.nn import FlopCountAnalysis

        model_copy = copy.deepcopy(model).to(device)
        model_copy.eval()
        dummy = torch.randn(*input_size).to(device)
        flops = FlopCountAnalysis(model_copy, dummy).total()
        return float(flops)
    except Exception as e:
        print(f"[WARN] FLOPs estimation failed: {e}", flush=True)
        return None


# =========================================================
# Dataset loaders
# =========================================================
def load_aptos_metadata(base_dir: Path) -> pd.DataFrame:
    aptos_dir = base_dir / "APTOS"

    csv_candidates = [
        aptos_dir / "train_1.csv",
        aptos_dir / "train.csv",
        aptos_dir / "valid.csv",
    ]
    found_csvs = [p for p in csv_candidates if p.exists()]
    if len(found_csvs) == 0:
        raise FileNotFoundError(f"No APTOS csv found in {aptos_dir}")

    image_dir_map = {
        "train_1.csv": aptos_dir / "train_images",
        "train.csv": aptos_dir / "train_images",
        "valid.csv": aptos_dir / "val_images",
    }

    dfs = []
    for csv_path in found_csvs:
        df = pd.read_csv(csv_path)
        image_col = infer_image_col(df, ["id_code", "image", "image_id", "img", "filename"])
        label_col = infer_label_col(df, ["diagnosis", "label", "level", "grade"])

        img_dir = image_dir_map[csv_path.name]
        if not img_dir.exists():
            raise FileNotFoundError(f"APTOS image folder not found: {img_dir}")

        df = df[[image_col, label_col]].copy()
        df.columns = ["image_id", "dr_grade"]
        df["dataset"] = "APTOS"
        df["image_path"] = df["image_id"].apply(lambda x: build_image_path(img_dir, x))
        dfs.append(df)

    merged = pd.concat(dfs, axis=0, ignore_index=True)
    merged = filter_five_class(merged, "dr_grade")
    return merged[["image_path", "dr_grade", "label", "dataset"]]


def load_ddr_metadata(base_dir: Path) -> pd.DataFrame:
    ddr_dir = base_dir / "DDR"

    csv_path = find_first_existing([
        ddr_dir / "DR_grading.csv",
        ddr_dir / "DR_grading" / "DR_grading.csv",
    ])
    image_dir = find_first_existing([
        ddr_dir / "DR_grading" / "DR_grading",
        ddr_dir / "DR_grading",
    ])

    df = pd.read_csv(csv_path)
    image_col = infer_image_col(df, ["image", "image_id", "img", "id_code", "filename"])
    label_col = infer_label_col(df, ["label", "grade", "diagnosis", "level"])

    df = df[[image_col, label_col]].copy()
    df.columns = ["image_id", "dr_grade"]
    df["dataset"] = "DDR"
    df["image_path"] = df["image_id"].apply(lambda x: build_image_path(image_dir, x))

    df = filter_five_class(df, "dr_grade")
    return df[["image_path", "dr_grade", "label", "dataset"]]


def load_messidor2_metadata(base_dir: Path) -> pd.DataFrame:
    messidor_dir = base_dir / "messidor-2"

    csv_path = find_first_existing([
        messidor_dir / "messidor_data.csv",
        messidor_dir / "messidor-2" / "messidor_data.csv",
    ])
    image_dir = find_first_existing([
        messidor_dir / "messidor-2" / "preprocess",
        messidor_dir / "preprocess",
    ])

    df = pd.read_csv(csv_path)
    image_col = infer_image_col(df, ["image", "image_id", "img", "id_code", "filename", "file"])
    label_col = infer_label_col(df, ["label", "grade", "diagnosis", "level", "dr_grade"])

    df = df[[image_col, label_col]].copy()
    df.columns = ["image_id", "dr_grade"]
    df["dataset"] = "MESSIDOR2"
    df["image_path"] = df["image_id"].apply(lambda x: build_image_path(image_dir, x))

    df = filter_five_class(df, "dr_grade")
    return df[["image_path", "dr_grade", "label", "dataset"]]


def load_idrid_metadata(base_dir: Path) -> pd.DataFrame:
    idrid_dir = base_dir / "IDRiD"

    csv_candidates = [
        idrid_dir / "labels.csv",
        idrid_dir / "train.csv",
        idrid_dir / "idrid_labels.csv",
        idrid_dir / "idrid.csv",
        idrid_dir / "IDRiD.csv",
        idrid_dir / "grading.csv",
        idrid_dir / "Groundtruths.csv",
        idrid_dir / "groundtruth.csv",
        idrid_dir / "gt.csv",
    ]
    found_csvs = [p for p in csv_candidates if p.exists()]

    if len(found_csvs) == 0:
        recursive_csvs = list(idrid_dir.rglob("*.csv"))
        if len(recursive_csvs) == 0:
            raise FileNotFoundError(f"No csv file found under IDRiD directory: {idrid_dir}")
        csv_path = recursive_csvs[0]
    else:
        csv_path = found_csvs[0]

    image_dir = find_first_existing([
        idrid_dir / "Imagenes",
        idrid_dir / "images",
        idrid_dir / "Images",
        idrid_dir / "train_images",
        idrid_dir / "1. Original Images" / "a. Training Set",
        idrid_dir / "1. Original Images" / "b. Testing Set",
        idrid_dir / "a. Training Set",
        idrid_dir / "b. Testing Set",
        idrid_dir,
    ])

    df = pd.read_csv(csv_path)
    image_col = infer_image_col(df, [
        "image", "image_id", "img", "id_code", "filename", "file", "Image name", "Image"
    ])
    label_col = infer_label_col(df, [
        "label", "grade", "diagnosis", "level", "dr_grade", "Retinopathy grade", "Grade"
    ])

    df = df[[image_col, label_col]].copy()
    df.columns = ["image_id", "dr_grade"]
    df["dataset"] = "IDRiD"
    df["image_path"] = df["image_id"].apply(lambda x: build_image_path(image_dir, x))

    df = filter_five_class(df, "dr_grade")
    return df[["image_path", "dr_grade", "label", "dataset"]]


def load_dataset_by_type(ds_type: str, base_data_dir: Path) -> pd.DataFrame:
    ds_type = ds_type.lower()
    if ds_type == "aptos":
        return load_aptos_metadata(base_data_dir)
    if ds_type == "ddr":
        return load_ddr_metadata(base_data_dir)
    if ds_type == "messidor2":
        return load_messidor2_metadata(base_data_dir)
    if ds_type == "idrid":
        return load_idrid_metadata(base_data_dir)
    raise ValueError(f"Unsupported dataset type: {ds_type}")


# =========================================================
# Dataset / folds
# =========================================================
class ImagePathDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        label = int(row["label"])
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def make_stratified_folds(df: pd.DataFrame, n_splits: int, seed: int):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X = np.arange(len(df))
    y = df["label"].values

    folds = []
    for train_idx, val_idx in skf.split(X, y):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        folds.append((train_df, val_df))
    return folds


# =========================================================
# Model
# =========================================================
def replace_classifier_head(model: nn.Module, num_classes: int) -> nn.Module:
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(num_classes=num_classes)
        return model

    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        return model

    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    raise ValueError("Could not reset classifier head for this model.")


def build_model(
    model_name: str = "convnext_base",
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    model = timm.create_model(model_name, pretrained=pretrained)
    model = replace_classifier_head(model, num_classes=num_classes)
    return model


# =========================================================
# Metrics
# =========================================================
def compute_multiclass_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_recall": macro_recall,
        "qwk": qwk,
        "confusion_matrix": cm,
    }


# =========================================================
# Train / Eval
# =========================================================
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=(device == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)

        if device == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def train_local_fedprox(
    model,
    global_model,
    loader,
    criterion,
    optimizer,
    device,
    mu: float,
    scaler=None,
):
    model.train()
    total_loss = 0.0

    global_params = {
        name: p.detach().clone().to(device)
        for name, p in global_model.named_parameters()
    }

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=(device == "cuda")):
            logits = model(images)
            ce_loss = criterion(logits, labels)

            prox_term = 0.0
            for name, p in model.named_parameters():
                prox_term = prox_term + torch.sum((p - global_params[name]) ** 2)

            loss = ce_loss + (mu / 2.0) * prox_term

        if device == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(device == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)

        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

    metrics = compute_multiclass_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


# =========================================================
# Aggregation
# =========================================================
def simple_average(client_weights: List[Dict[str, torch.Tensor]], client_sizes: List[int]):
    total = float(sum(client_sizes))
    agg = OrderedDict()

    for key in client_weights[0].keys():
        ref = client_weights[0][key]
        if torch.is_floating_point(ref):
            agg[key] = sum(
                client_weights[i][key] * (client_sizes[i] / total)
                for i in range(len(client_weights))
            )
        else:
            agg[key] = ref.clone()

    return agg


def build_server_optimizer_state(weights: Dict[str, torch.Tensor], tau: float):
    return {
        "m": OrderedDict(
            (k, torch.zeros_like(v)) for k, v in weights.items()
            if torch.is_floating_point(v)
        ),
        "v": OrderedDict(
            (k, torch.full_like(v, tau * tau)) for k, v in weights.items()
            if torch.is_floating_point(v)
        ),
    }


def adaptive_server_update(
    global_weights: Dict[str, torch.Tensor],
    averaged_client_weights: Dict[str, torch.Tensor],
    server_state: Dict[str, OrderedDict],
    method: str,
    server_lr: float,
    beta1: float,
    beta2: float,
    tau: float,
):
    updated = OrderedDict()

    for key, global_tensor in global_weights.items():
        if not torch.is_floating_point(global_tensor):
            updated[key] = averaged_client_weights[key].clone()
            continue

        delta = averaged_client_weights[key] - global_tensor
        m = server_state["m"][key]
        v = server_state["v"][key]

        m.mul_(beta1).add_(delta, alpha=1.0 - beta1)

        delta_sq = delta.pow(2)
        if method == "fedadagrad":
            v.add_(delta_sq)
        elif method == "fedadam":
            v.mul_(beta2).add_(delta_sq, alpha=1.0 - beta2)
        elif method == "fedyogi":
            v.addcmul_(
                torch.sign(v - delta_sq),
                delta_sq,
                value=-(1.0 - beta2),
            )
        else:
            raise ValueError(f"Unsupported adaptive server optimizer: {method}")

        updated[key] = global_tensor + server_lr * m / (v.sqrt() + tau)

    return updated


def get_method_federated_cfg(cfg: Dict, method: str) -> Dict:
    federated_cfg = copy.deepcopy(cfg.get("federated", {}))
    method_configs = federated_cfg.pop("method_configs", {})
    method_cfg = copy.deepcopy(method_configs.get(method, {}))

    for key, value in method_cfg.items():
        if (
            isinstance(value, dict)
            and isinstance(federated_cfg.get(key), dict)
        ):
            merged_nested = copy.deepcopy(federated_cfg[key])
            merged_nested.update(value)
            federated_cfg[key] = merged_nested
        else:
            federated_cfg[key] = value

    return federated_cfg


def compute_fedvga_score(metrics: Dict[str, float], algorithm: str, eps: float = 1e-8) -> float:
    qwk = float(metrics["qwk"])
    macro_f1 = float(metrics["macro_f1"])
    accuracy = float(metrics["accuracy"])

    if algorithm == "fedvga_v1":
        score = qwk
    elif algorithm == "fedvga_v2":
        score = 0.7 * qwk + 0.3 * macro_f1
    elif algorithm == "fedvga_v3":
        score = 0.6 * qwk + 0.3 * macro_f1 + 0.1 * accuracy
    else:
        raise ValueError(f"Unsupported FedVGA algorithm: {algorithm}")

    return max(score, eps)


def fedvga_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    client_sizes: List[int],
    client_metrics: List[Dict[str, float]],
    algorithm: str,
):
    weighted_scores = []
    for size, metrics in zip(client_sizes, client_metrics):
        score = compute_fedvga_score(metrics, algorithm)
        weighted_scores.append(size * score)

    total_weight = sum(weighted_scores)
    agg = OrderedDict()

    for key in client_weights[0].keys():
        ref = client_weights[0][key]
        if torch.is_floating_point(ref):
            agg[key] = sum(
                client_weights[i][key] * (weighted_scores[i] / total_weight)
                for i in range(len(client_weights))
            )
        else:
            agg[key] = ref.clone()

    return agg, weighted_scores


# =========================================================
# Build fold loaders
# =========================================================
def build_fold_data(cfg: Dict, fold_idx: int, device: str, train_transform, eval_transform):
    base_data_dir = Path(cfg["data"]["base_dir"])
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]
    n_splits = cfg["cv"]["n_splits"]

    clients_cfg = [c for c in cfg["data"]["clients"] if c["enabled"]]
    unseen_cfg = cfg["data"]["unseen_client"]

    client_entries = []
    pooled_train_sets = []
    pooled_val_sets = []

    for client in clients_cfg:
        client_name = client["name"]
        client_type = client["type"].lower()

        df = load_dataset_by_type(client_type, base_data_dir)
        folds = make_stratified_folds(df, n_splits=n_splits, seed=cfg["seed"])
        train_df, val_df = folds[fold_idx]

        print(f"\n[{client_name}] fold {fold_idx + 1}/{n_splits}", flush=True)
        print(f"train={len(train_df)}, val={len(val_df)}", flush=True)

        train_ds = ImagePathDataset(train_df, transform=train_transform)
        val_ds = ImagePathDataset(val_df, transform=eval_transform)

        pooled_train_sets.append(train_ds)
        pooled_val_sets.append(val_ds)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
            persistent_workers=(num_workers > 0),
        )

        client_entries.append({
            "name": client_name,
            "type": client_type,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "train_size": len(train_ds),
            "val_size": len(val_ds),
        })

    pooled_train_loader = DataLoader(
        ConcatDataset(pooled_train_sets),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    pooled_val_loader = DataLoader(
        ConcatDataset(pooled_val_sets),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    unseen_df = load_dataset_by_type(unseen_cfg["type"].lower(), base_data_dir)
    unseen_ds = ImagePathDataset(unseen_df, transform=eval_transform)
    unseen_loader = DataLoader(
        unseen_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    return client_entries, pooled_train_loader, pooled_val_loader, unseen_loader, unseen_cfg["name"]


# =========================================================
# One fold runner
# =========================================================
def run_one_fold(cfg: Dict, method: str, fold_idx: int):
    set_seed(cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    image_size = cfg["data"]["image_size"]
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    client_entries, pooled_train_loader, pooled_val_loader, unseen_loader, unseen_name = build_fold_data(
        cfg=cfg,
        fold_idx=fold_idx,
        device=device,
        train_transform=train_transform,
        eval_transform=eval_transform,
    )

    method = method.lower()
    save_dir = PROJECT_ROOT / cfg["save_dir"] / method / f"fold_{fold_idx + 1}"
    save_dir.mkdir(parents=True, exist_ok=True)

    model_name = cfg["model"]["name"]
    num_classes = cfg["model"]["num_classes"]
    pretrained = cfg["model"].get("pretrained", True)

    federated_cfg = get_method_federated_cfg(cfg, method)
    global_rounds = federated_cfg["global_rounds"]
    local_epochs = federated_cfg["local_epochs"]
    mu = federated_cfg.get("mu", 0.01)

    lr = cfg["training"]["lr"]
    weight_decay = cfg["training"].get("weight_decay", 0.01)

    criterion_name = cfg.get("criterion", {}).get("name", "cross_entropy")
    optimizer_name = cfg.get("optimizer", {}).get("name", "adamw")

    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda", enabled=(device == "cuda"))

    early_cfg = cfg["early_stopping"]
    early_stopper = EarlyStopping(
        mode=early_cfg["mode"],
        patience=early_cfg["patience"],
        min_delta=early_cfg["min_delta"],
    )

    global_model = build_model(model_name, num_classes, pretrained=pretrained).to(device)

    server_optimizer_cfg = federated_cfg.get("server_optimizer", {})
    server_lr = server_optimizer_cfg.get("lr", federated_cfg.get("server_lr", 1.0))
    server_beta1 = server_optimizer_cfg.get("beta1", federated_cfg.get("server_beta1", 0.9))
    server_beta2 = server_optimizer_cfg.get(
        "beta2",
        None if method == "fedadagrad" else federated_cfg.get("server_beta2", 0.99),
    )
    server_tau = server_optimizer_cfg.get("tau", federated_cfg.get("server_tau", 1e-3))
    server_state = None
    if method in {"fedadagrad", "fedadam", "fedyogi"}:
        server_state = build_server_optimizer_state(get_model_weights(global_model), server_tau)
        print(
            f"[Server Optimizer] method={method} | "
            f"lr={server_lr} | beta1={server_beta1} | "
            f"beta2={server_beta2} | tau={server_tau}",
            flush=True,
        )

    flops = estimate_flops(
        model=global_model,
        input_size=(1, 3, image_size, image_size),
        device=device,
    )

    history = []
    unseen_history = []

    best_primary = -1e18
    best_secondary = -1e18
    best_tertiary = -1e18
    best_round = -1
    best_seen_metrics = None
    best_unseen_metrics = None

    total_start_time = time.perf_counter()
    max_peak_gpu_memory_gb = None

    for rnd in range(1, global_rounds + 1):
        round_start_time = time.perf_counter()

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        print(f"\n========== {method} | fold {fold_idx + 1} | round {rnd}/{global_rounds} ==========", flush=True)

        if method == "centralized":
            optimizer = torch.optim.AdamW(global_model.parameters(), lr=lr, weight_decay=weight_decay)

            train_start_time = time.perf_counter()
            train_losses = []
            for _ in range(local_epochs):
                train_loss = train_one_epoch(global_model, pooled_train_loader, criterion, optimizer, device, scaler)
                train_losses.append(train_loss)
            train_time_sec = time.perf_counter() - train_start_time

            mean_train_loss = float(np.mean(train_losses))

            val_start_time = time.perf_counter()
            pooled_metrics = evaluate_model(global_model, pooled_val_loader, criterion, device)
            unseen_metrics = evaluate_model(global_model, unseen_loader, criterion, device)
            val_time_sec = time.perf_counter() - val_start_time

            del optimizer

        else:
            global_weights = get_model_weights(global_model)

            client_weight_list = []
            client_sizes = []
            client_metric_list = []
            client_train_losses = []

            train_start_time = time.perf_counter()

            for entry in client_entries:
                local_model = build_model(model_name, num_classes, pretrained=False).to(device)
                set_model_weights(local_model, global_weights)
                optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr, weight_decay=weight_decay)

                if method == "fedprox":
                    train_loss = train_local_fedprox(
                        model=local_model,
                        global_model=global_model,
                        loader=entry["train_loader"],
                        criterion=criterion,
                        optimizer=optimizer,
                        device=device,
                        mu=mu,
                        scaler=scaler,
                    )
                else:
                    train_losses = []
                    for _ in range(local_epochs):
                        one_loss = train_one_epoch(local_model, entry["train_loader"], criterion, optimizer, device, scaler)
                        train_losses.append(one_loss)
                    train_loss = float(np.mean(train_losses))

                local_val_metrics = evaluate_model(local_model, entry["val_loader"], criterion, device)

                client_weight_list.append(get_model_weights(local_model))
                client_sizes.append(entry["train_size"])
                client_train_losses.append(train_loss)
                client_metric_list.append({
                    "qwk": local_val_metrics["qwk"],
                    "macro_f1": local_val_metrics["macro_f1"],
                    "accuracy": local_val_metrics["accuracy"],
                })

                print(
                    f"[Client {entry['name']}] train_loss={train_loss:.4f} | "
                    f"QWK={local_val_metrics['qwk']:.4f} | "
                    f"Acc={local_val_metrics['accuracy']:.4f} | "
                    f"Macro-F1={local_val_metrics['macro_f1']:.4f} | "
                    f"Macro-Recall={local_val_metrics['macro_recall']:.4f}",
                    flush=True,
                )

                del optimizer
                del local_model
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

            train_time_sec = time.perf_counter() - train_start_time

            if method in {"fedavg", "fedprox"}:
                aggregated = simple_average(client_weight_list, client_sizes)
            elif method in {"fedadagrad", "fedadam", "fedyogi"}:
                averaged_client_weights = simple_average(client_weight_list, client_sizes)
                aggregated = adaptive_server_update(
                    global_weights=global_weights,
                    averaged_client_weights=averaged_client_weights,
                    server_state=server_state,
                    method=method,
                    server_lr=server_lr,
                    beta1=server_beta1,
                    beta2=server_beta2,
                    tau=server_tau,
                )
            elif method in {"fedvga_v1", "fedvga_v2", "fedvga_v3"}:
                aggregated, _ = fedvga_aggregate(client_weight_list, client_sizes, client_metric_list, method)
            else:
                raise ValueError(f"Unsupported method: {method}")

            set_model_weights(global_model, aggregated)
            mean_train_loss = float(np.mean(client_train_losses))

            val_start_time = time.perf_counter()
            pooled_metrics = evaluate_model(global_model, pooled_val_loader, criterion, device)
            unseen_metrics = evaluate_model(global_model, unseen_loader, criterion, device)
            val_time_sec = time.perf_counter() - val_start_time

            del global_weights
            del client_weight_list
            del client_sizes
            del client_metric_list
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        round_time_sec = time.perf_counter() - round_start_time

        peak_gpu_memory_gb = None
        if device == "cuda":
            peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            if max_peak_gpu_memory_gb is None:
                max_peak_gpu_memory_gb = peak_gpu_memory_gb
            else:
                max_peak_gpu_memory_gb = max(max_peak_gpu_memory_gb, peak_gpu_memory_gb)

        history.append({
            "fold": fold_idx + 1,
            "round": rnd,
            "train_loss": mean_train_loss,
            "val_loss": pooled_metrics["loss"],
            "qwk": pooled_metrics["qwk"],
            "accuracy": pooled_metrics["accuracy"],
            "macro_f1": pooled_metrics["macro_f1"],
            "weighted_f1": pooled_metrics["weighted_f1"],
            "macro_recall": pooled_metrics["macro_recall"],
            "train_time_sec": train_time_sec,
            "val_time_sec": val_time_sec,
            "round_time_sec": round_time_sec,
            "peak_gpu_memory_gb": peak_gpu_memory_gb,
            "criterion": criterion_name,
            "optimizer": optimizer_name,
            "model_name": model_name,
            "server_optimizer_lr": server_lr if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
            "server_optimizer_beta1": server_beta1 if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
            "server_optimizer_beta2": server_beta2 if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
            "server_optimizer_tau": server_tau if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
        })

        unseen_history.append({
            "fold": fold_idx + 1,
            "round": rnd,
            "unseen_name": unseen_name,
            "qwk": unseen_metrics["qwk"],
            "accuracy": unseen_metrics["accuracy"],
            "macro_f1": unseen_metrics["macro_f1"],
            "weighted_f1": unseen_metrics["weighted_f1"],
            "macro_recall": unseen_metrics["macro_recall"],
            "loss": unseen_metrics["loss"],
        })

        print(
            f"[Seen] QWK={pooled_metrics['qwk']:.4f} | Acc={pooled_metrics['accuracy']:.4f} | "
            f"Macro-F1={pooled_metrics['macro_f1']:.4f} | Macro-Recall={pooled_metrics['macro_recall']:.4f} | "
            f"Loss={pooled_metrics['loss']:.4f}",
            flush=True,
        )
        print(
            f"[Unseen: {unseen_name}] QWK={unseen_metrics['qwk']:.4f} | Acc={unseen_metrics['accuracy']:.4f} | "
            f"Macro-F1={unseen_metrics['macro_f1']:.4f} | Macro-Recall={unseen_metrics['macro_recall']:.4f} | "
            f"Loss={unseen_metrics['loss']:.4f}",
            flush=True,
        )

        current_primary = pooled_metrics["qwk"]
        current_secondary = pooled_metrics["accuracy"]
        current_tertiary = pooled_metrics["macro_f1"]

        is_better = (
            (current_primary > best_primary) or
            (current_primary == best_primary and current_secondary > best_secondary) or
            (
                current_primary == best_primary and
                current_secondary == best_secondary and
                current_tertiary > best_tertiary
            )
        )

        if is_better:
            best_primary = current_primary
            best_secondary = current_secondary
            best_tertiary = current_tertiary
            best_round = rnd
            best_seen_metrics = {
                "qwk": pooled_metrics["qwk"],
                "accuracy": pooled_metrics["accuracy"],
                "macro_f1": pooled_metrics["macro_f1"],
                "weighted_f1": pooled_metrics["weighted_f1"],
                "macro_recall": pooled_metrics["macro_recall"],
                "loss": pooled_metrics["loss"],
                "confusion_matrix": pooled_metrics["confusion_matrix"].copy(),
            }
            best_unseen_metrics = {
                "qwk": unseen_metrics["qwk"],
                "accuracy": unseen_metrics["accuracy"],
                "macro_f1": unseen_metrics["macro_f1"],
                "weighted_f1": unseen_metrics["weighted_f1"],
                "macro_recall": unseen_metrics["macro_recall"],
                "loss": unseen_metrics["loss"],
                "confusion_matrix": unseen_metrics["confusion_matrix"].copy(),
            }

            torch.save(copy.deepcopy(global_model.state_dict()), save_dir / f"{method}_best.pth")
            save_confusion_matrix(best_seen_metrics["confusion_matrix"], save_dir / f"{method}_best_seen_cm.csv")
            save_confusion_matrix(best_unseen_metrics["confusion_matrix"], save_dir / f"{method}_best_unseen_cm.csv")
            save_confusion_matrix_json(best_seen_metrics["confusion_matrix"], save_dir / f"{method}_best_seen_cm.json")
            save_confusion_matrix_json(best_unseen_metrics["confusion_matrix"], save_dir / f"{method}_best_unseen_cm.json")

        stop = early_stopper.step(select_monitor_value(pooled_metrics, cfg["early_stopping"]["monitor"]))
        if stop:
            print(f"[Early Stopping] fold {fold_idx + 1}, round {rnd}", flush=True)
            break

    total_runtime_sec = time.perf_counter() - total_start_time
    avg_round_time_sec = total_runtime_sec / len(history) if len(history) > 0 else 0.0

    pd.DataFrame(history).to_csv(save_dir / f"{method}_history.csv", index=False)
    pd.DataFrame(unseen_history).to_csv(save_dir / f"{method}_unseen_history.csv", index=False)

    fold_summary = {
        "method": method,
        "fold": fold_idx + 1,
        "best_round": best_round,

        "seen_qwk": best_seen_metrics["qwk"],
        "seen_accuracy": best_seen_metrics["accuracy"],
        "seen_macro_f1": best_seen_metrics["macro_f1"],
        "seen_weighted_f1": best_seen_metrics["weighted_f1"],
        "seen_macro_recall": best_seen_metrics["macro_recall"],
        "seen_loss": best_seen_metrics["loss"],

        "unseen_qwk": best_unseen_metrics["qwk"],
        "unseen_accuracy": best_unseen_metrics["accuracy"],
        "unseen_macro_f1": best_unseen_metrics["macro_f1"],
        "unseen_weighted_f1": best_unseen_metrics["weighted_f1"],
        "unseen_macro_recall": best_unseen_metrics["macro_recall"],
        "unseen_loss": best_unseen_metrics["loss"],

        "trainable_params": count_trainable_params(global_model),
        "flops": flops,
        "peak_gpu_memory_gb": max_peak_gpu_memory_gb,
        "total_runtime_sec": total_runtime_sec,
        "avg_round_time_sec": avg_round_time_sec,
        "criterion": criterion_name,
        "optimizer": optimizer_name,
        "model_name": model_name,
        "server_optimizer_lr": server_lr if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
        "server_optimizer_beta1": server_beta1 if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
        "server_optimizer_beta2": server_beta2 if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
        "server_optimizer_tau": server_tau if method in {"fedadagrad", "fedadam", "fedyogi"} else None,
    }

    pd.DataFrame([fold_summary]).to_csv(save_dir / f"{method}_fold_summary.csv", index=False)
    return fold_summary


# =========================================================
# CV runner
# =========================================================
def run_cv_for_method(cfg: Dict, method: str):
    n_splits = cfg["cv"]["n_splits"]
    all_fold_rows = []

    for fold_idx in range(n_splits):
        row = run_one_fold(cfg, method, fold_idx)
        all_fold_rows.append(row)

    df = pd.DataFrame(all_fold_rows)

    method_dir = PROJECT_ROOT / cfg["save_dir"] / method
    method_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(method_dir / f"{method}_cv_all_folds.csv", index=False)

    summary = {
        "method": method,
        "n_splits": n_splits,

        "seen_qwk_mean": df["seen_qwk"].mean(),
        "seen_qwk_std": df["seen_qwk"].std(ddof=1),
        "seen_accuracy_mean": df["seen_accuracy"].mean(),
        "seen_accuracy_std": df["seen_accuracy"].std(ddof=1),
        "seen_macro_f1_mean": df["seen_macro_f1"].mean(),
        "seen_macro_f1_std": df["seen_macro_f1"].std(ddof=1),
        "seen_weighted_f1_mean": df["seen_weighted_f1"].mean(),
        "seen_weighted_f1_std": df["seen_weighted_f1"].std(ddof=1),
        "seen_macro_recall_mean": df["seen_macro_recall"].mean(),
        "seen_macro_recall_std": df["seen_macro_recall"].std(ddof=1),
        "seen_loss_mean": df["seen_loss"].mean(),
        "seen_loss_std": df["seen_loss"].std(ddof=1),

        "unseen_qwk_mean": df["unseen_qwk"].mean(),
        "unseen_qwk_std": df["unseen_qwk"].std(ddof=1),
        "unseen_accuracy_mean": df["unseen_accuracy"].mean(),
        "unseen_accuracy_std": df["unseen_accuracy"].std(ddof=1),
        "unseen_macro_f1_mean": df["unseen_macro_f1"].mean(),
        "unseen_macro_f1_std": df["unseen_macro_f1"].std(ddof=1),
        "unseen_weighted_f1_mean": df["unseen_weighted_f1"].mean(),
        "unseen_weighted_f1_std": df["unseen_weighted_f1"].std(ddof=1),
        "unseen_macro_recall_mean": df["unseen_macro_recall"].mean(),
        "unseen_macro_recall_std": df["unseen_macro_recall"].std(ddof=1),
        "unseen_loss_mean": df["unseen_loss"].mean(),
        "unseen_loss_std": df["unseen_loss"].std(ddof=1),

        "trainable_params": df["trainable_params"].iloc[0],
        "flops": df["flops"].iloc[0],
        "peak_gpu_memory_gb_mean": df["peak_gpu_memory_gb"].mean(),
        "peak_gpu_memory_gb_std": df["peak_gpu_memory_gb"].std(ddof=1),
        "total_runtime_sec_mean": df["total_runtime_sec"].mean(),
        "total_runtime_sec_std": df["total_runtime_sec"].std(ddof=1),
        "avg_round_time_sec_mean": df["avg_round_time_sec"].mean(),
        "avg_round_time_sec_std": df["avg_round_time_sec"].std(ddof=1),
        "criterion": df["criterion"].iloc[0],
        "optimizer": df["optimizer"].iloc[0],
        "model_name": df["model_name"].iloc[0],
        "server_optimizer_lr": df["server_optimizer_lr"].iloc[0],
        "server_optimizer_beta1": df["server_optimizer_beta1"].iloc[0],
        "server_optimizer_beta2": df["server_optimizer_beta2"].iloc[0],
        "server_optimizer_tau": df["server_optimizer_tau"].iloc[0],
    }

    pd.DataFrame([summary]).to_csv(method_dir / f"{method}_cv_summary.csv", index=False)

    print("\n===== CV SUMMARY =====", flush=True)
    print(pd.DataFrame([summary]), flush=True)


# =========================================================
# Main
# =========================================================
def main():
    cfg = load_config()
    set_seed(cfg["seed"])

    valid_methods = {
        "centralized",
        "fedavg",
        "fedprox",
        "fedadagrad",
        "fedadam",
        "fedyogi",
        "fedvga_v1",
        "fedvga_v2",
        "fedvga_v3",
    }

    configured_methods = list(cfg.get("federated", {}).get("method_configs", {}).keys())
    run_algorithms = cfg.get("_cli_algorithms") or cfg.get("run_algorithms", configured_methods)
    if not run_algorithms:
        raise ValueError("No algorithms configured. Set run_algorithms or federated.method_configs.")

    for method in run_algorithms:
        method = method.lower()
        if method not in valid_methods:
            raise ValueError(f"Unsupported method: {method}")

        print("\n" + "=" * 100, flush=True)
        print(f"Starting 5-fold CV: {method}", flush=True)
        print("=" * 100, flush=True)

        run_cv_for_method(cfg, method)

        print("\n" + "=" * 100, flush=True)
        print(f"Finished 5-fold CV: {method}", flush=True)
        print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
