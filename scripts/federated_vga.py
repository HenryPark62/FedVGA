"""
python scripts/federated_vga.py --config configs/federated_vga.yaml
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import copy
import gc
import random
import argparse
import sys
import time
import json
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
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.cuda.amp import autocast, GradScaler

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    cohen_kappa_score,
)

import yaml
import timm


def parse_args():
    parser = argparse.ArgumentParser(
        description="FedVGA training for 5-class DR grading"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/federated_vga.yaml",
        help="Path to YAML config file, relative to project root",
    )
    return parser.parse_args()


def set_seed(seed: int = 52):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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


def split_train_val(df: pd.DataFrame, val_ratio: float, seed: int):
    train_df, val_df = train_test_split(
        df,
        test_size=val_ratio,
        random_state=seed,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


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


def compute_multiclass_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "qwk": qwk,
        "confusion_matrix": cm,
    }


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


def save_confusion_matrix(cm: np.ndarray, save_path: Path):
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(save_path, index=False)


def train_local(
    model,
    loader,
    criterion,
    optimizer,
    device,
    local_epochs=1,
    scaler=None,
):
    model.train()
    epoch_losses = []

    for _ in range(local_epochs):
        epoch_loss = 0.0

        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if device == "cuda":
                with autocast():
                    logits = model(images)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        epoch_losses.append(epoch_loss / len(loader.dataset))

    return float(np.mean(epoch_losses))


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if device == "cuda":
            with autocast():
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

    metrics = compute_multiclass_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def get_model_weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def set_model_weights(model, weights):
    model.load_state_dict(weights, strict=True)


def load_config():
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / args.config

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"Using config: {config_path}", flush=True)
    return cfg, project_root


def build_seen_unseen_loaders(
    cfg: Dict,
    device: str,
    train_transform,
    eval_transform,
):
    base_data_dir = Path(cfg["data"]["base_dir"])
    val_ratio = cfg["data"].get("val_ratio", 0.2)
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]

    clients_cfg = [c for c in cfg["data"]["clients"] if c["enabled"]]
    if len(clients_cfg) == 0:
        raise ValueError("No enabled seen clients found in config.")

    unseen_cfg = cfg["data"].get("unseen_client", None)

    client_entries = []
    pooled_val_sets = []

    print("\n===== Loading seen client datasets =====", flush=True)
    for client in clients_cfg:
        client_type = client["type"].lower()
        client_name = client["name"]

        df = load_dataset_by_type(client_type, base_data_dir)
        train_df, val_df = split_train_val(df, val_ratio=val_ratio, seed=cfg["seed"])

        print(f"\n[{client_name}]", flush=True)
        print(f"train: {len(train_df)}, val: {len(val_df)}", flush=True)
        print("train label counts:", flush=True)
        print(train_df["label"].value_counts().sort_index(), flush=True)
        print("val label counts:", flush=True)
        print(val_df["label"].value_counts().sort_index(), flush=True)

        train_ds = ImagePathDataset(train_df, transform=train_transform)
        val_ds = ImagePathDataset(val_df, transform=eval_transform)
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

    pooled_val_loader = DataLoader(
        torch.utils.data.ConcatDataset(pooled_val_sets),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    unseen_loader = None
    unseen_name = None

    if unseen_cfg is not None and unseen_cfg.get("enabled", False):
        unseen_type = unseen_cfg["type"].lower()
        unseen_name = unseen_cfg["name"]

        unseen_df = load_dataset_by_type(unseen_type, base_data_dir)

        print(f"\n===== Loading unseen client: {unseen_name} =====", flush=True)
        print(f"total: {len(unseen_df)}", flush=True)
        print(unseen_df["label"].value_counts().sort_index(), flush=True)

        unseen_ds = ImagePathDataset(unseen_df, transform=eval_transform)
        unseen_loader = DataLoader(
            unseen_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
            persistent_workers=(num_workers > 0),
        )

    return client_entries, pooled_val_loader, unseen_loader, unseen_name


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
    if total_weight == 0:
        raise ValueError("Total FedVGA weight is zero.")

    agg = OrderedDict()

    for key in client_weights[0].keys():
        ref_tensor = client_weights[0][key]

        if torch.is_floating_point(ref_tensor):
            agg[key] = sum(
                client_weights[i][key] * (weighted_scores[i] / total_weight)
                for i in range(len(client_weights))
            )
        else:
            agg[key] = ref_tensor.clone()

    return agg, weighted_scores


def select_monitor_value(metrics: Dict, monitor: str) -> float:
    if monitor == "qwk":
        return metrics["qwk"]
    if monitor == "accuracy":
        return metrics["accuracy"]
    if monitor == "macro_f1":
        return metrics["macro_f1"]
    if monitor == "weighted_f1":
        return metrics["weighted_f1"]
    if monitor == "loss":
        return metrics["loss"]
    raise ValueError(f"Unsupported early stopping monitor: {monitor}")


def run_fedvga(cfg: Dict, project_root: Path, algorithm: str):
    set_seed(cfg["seed"])

    image_size = cfg["data"]["image_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    scaler = GradScaler(enabled=(device == "cuda"))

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

    client_entries, pooled_val_loader, unseen_loader, unseen_name = build_seen_unseen_loaders(
        cfg=cfg,
        device=device,
        train_transform=train_transform,
        eval_transform=eval_transform,
    )

    method = algorithm.lower()
    save_dir = project_root / Path(cfg["save_dir"]) / method
    save_dir.mkdir(parents=True, exist_ok=True)

    global_rounds = cfg["federated"]["global_rounds"]
    local_epochs = cfg["federated"]["local_epochs"]

    model_name = cfg["model"].get("name", "convnext_base")
    num_classes = cfg["model"].get("num_classes", 5)
    pretrained = cfg["model"].get("pretrained", True)

    lr = cfg["training"]["lr"]
    weight_decay = cfg["training"].get("weight_decay", 0.01)

    criterion_name = cfg.get("criterion", {}).get("name", "cross_entropy")
    optimizer_name = cfg.get("optimizer", {}).get("name", "adamw")

    early_cfg = cfg.get("early_stopping", {})
    early_enabled = early_cfg.get("enabled", True)
    early_monitor = early_cfg.get("monitor", "qwk")
    early_patience = early_cfg.get("patience", 10)
    early_min_delta = early_cfg.get("min_delta", 0.0)
    early_mode = early_cfg.get("mode", "max")

    global_model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    if criterion_name == "cross_entropy":
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported criterion: {criterion_name}")

    flops = estimate_flops(
        model=global_model,
        input_size=(1, 3, image_size, image_size),
        device=device,
    )

    history = []
    client_local_history = []
    unseen_history = []

    best_primary = -1e18
    best_secondary = -1e18
    best_tertiary = -1e18
    best_round = -1
    best_metrics = None

    early_stopper = None
    if early_enabled:
        early_stopper = EarlyStopping(
            mode=early_mode,
            patience=early_patience,
            min_delta=early_min_delta,
        )

    total_start_time = time.perf_counter()
    max_peak_gpu_memory_gb = None

    for rnd in range(1, global_rounds + 1):
        round_start_time = time.perf_counter()

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        print(f"\n================ ROUND {rnd}/{global_rounds} ================", flush=True)

        global_weights = get_model_weights(global_model)

        client_weight_list = []
        client_sizes = []
        client_metric_list = []
        client_metric_list_full = []
        client_train_losses = []

        train_start_time = time.perf_counter()

        for entry in client_entries:
            client_name = entry["name"]

            local_model = build_model(
                model_name=model_name,
                num_classes=num_classes,
                pretrained=False,
            ).to(device)
            set_model_weights(local_model, global_weights)

            if optimizer_name == "adamw":
                optimizer = torch.optim.AdamW(
                    local_model.parameters(),
                    lr=lr,
                    weight_decay=weight_decay,
                )
            else:
                raise ValueError(f"Unsupported optimizer: {optimizer_name}")

            train_loss = train_local(
                model=local_model,
                loader=entry["train_loader"],
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                local_epochs=local_epochs,
                scaler=scaler,
            )

            local_val_metrics = evaluate_model(local_model, entry["val_loader"], criterion, device)

            client_train_losses.append(train_loss)
            client_weight_list.append(get_model_weights(local_model))
            client_sizes.append(entry["train_size"])

            client_metric_list.append({
                "qwk": local_val_metrics["qwk"],
                "macro_f1": local_val_metrics["macro_f1"],
                "accuracy": local_val_metrics["accuracy"],
            })
            client_metric_list_full.append(local_val_metrics)

            print(
                f"[Client: {client_name}] "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={local_val_metrics['loss']:.4f} | "
                f"QWK={local_val_metrics['qwk']:.4f} | "
                f"Acc={local_val_metrics['accuracy']:.4f} | "
                f"Macro-F1={local_val_metrics['macro_f1']:.4f}",
                flush=True,
            )

            del optimizer
            del local_model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        train_time_sec = time.perf_counter() - train_start_time
        mean_train_loss = float(np.mean(client_train_losses))

        aggregated, fedvga_weights = fedvga_aggregate(
            client_weights=client_weight_list,
            client_sizes=client_sizes,
            client_metrics=client_metric_list,
            algorithm=method,
        )
        set_model_weights(global_model, aggregated)

        total_agg_weight = sum(fedvga_weights)
        for i, entry in enumerate(client_entries):
            client_local_history.append({
                "round": rnd,
                "client": entry["name"],
                "train_loss": client_train_losses[i],
                "val_loss": client_metric_list_full[i]["loss"],
                "qwk": client_metric_list_full[i]["qwk"],
                "accuracy": client_metric_list_full[i]["accuracy"],
                "macro_f1": client_metric_list_full[i]["macro_f1"],
                "weighted_f1": client_metric_list_full[i]["weighted_f1"],
                "fedvga_score": compute_fedvga_score(client_metric_list[i], method),
                "aggregation_weight": fedvga_weights[i] / total_agg_weight,
            })

        val_start_time = time.perf_counter()
        pooled_metrics = evaluate_model(global_model, pooled_val_loader, criterion, device)
        val_time_sec = time.perf_counter() - val_start_time
        round_time_sec = time.perf_counter() - round_start_time

        peak_gpu_memory_gb = None
        if device == "cuda":
            peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            if max_peak_gpu_memory_gb is None:
                max_peak_gpu_memory_gb = peak_gpu_memory_gb
            else:
                max_peak_gpu_memory_gb = max(max_peak_gpu_memory_gb, peak_gpu_memory_gb)

        history.append({
            "round": rnd,
            "train_loss": mean_train_loss,
            "val_loss": pooled_metrics["loss"],
            "qwk": pooled_metrics["qwk"],
            "accuracy": pooled_metrics["accuracy"],
            "macro_f1": pooled_metrics["macro_f1"],
            "weighted_f1": pooled_metrics["weighted_f1"],
            "train_time_sec": train_time_sec,
            "val_time_sec": val_time_sec,
            "round_time_sec": round_time_sec,
            "peak_gpu_memory_gb": peak_gpu_memory_gb,
            "criterion": criterion_name,
            "optimizer": optimizer_name,
            "model_name": model_name,
        })

        if unseen_loader is not None:
            unseen_metrics = evaluate_model(global_model, unseen_loader, criterion, device)
            unseen_history.append({
                "round": rnd,
                "unseen_name": unseen_name,
                "qwk": unseen_metrics["qwk"],
                "accuracy": unseen_metrics["accuracy"],
                "macro_f1": unseen_metrics["macro_f1"],
                "weighted_f1": unseen_metrics["weighted_f1"],
                "loss": unseen_metrics["loss"],
            })

            print(
                f"[Unseen] {unseen_name} | "
                f"QWK={unseen_metrics['qwk']:.4f} | "
                f"Acc={unseen_metrics['accuracy']:.4f} | "
                f"Macro-F1={unseen_metrics['macro_f1']:.4f} | "
                f"Weighted-F1={unseen_metrics['weighted_f1']:.4f} | "
                f"Loss={unseen_metrics['loss']:.4f}",
                flush=True,
            )

        print(
            f"[{rnd:02d}/{global_rounds}] "
            f"train_loss={mean_train_loss:.4f} | "
            f"val_loss={pooled_metrics['loss']:.4f} | "
            f"QWK={pooled_metrics['qwk']:.4f} | "
            f"Acc={pooled_metrics['accuracy']:.4f} | "
            f"Macro-F1={pooled_metrics['macro_f1']:.4f} | "
            f"Weighted-F1={pooled_metrics['weighted_f1']:.4f} | "
            f"train_time={train_time_sec:.2f}s | "
            f"val_time={val_time_sec:.2f}s | "
            f"round_time={round_time_sec:.2f}s | "
            f"peak_gpu_memory={peak_gpu_memory_gb if peak_gpu_memory_gb is not None else 'N/A'} GB",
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
            best_metrics = {
                "loss": pooled_metrics["loss"],
                "qwk": pooled_metrics["qwk"],
                "accuracy": pooled_metrics["accuracy"],
                "macro_f1": pooled_metrics["macro_f1"],
                "weighted_f1": pooled_metrics["weighted_f1"],
                "confusion_matrix": pooled_metrics["confusion_matrix"].copy(),
            }

            torch.save(copy.deepcopy(global_model.state_dict()), save_dir / f"{method}_best.pth")
            save_confusion_matrix(
                pooled_metrics["confusion_matrix"],
                save_dir / f"{method}_best_confusion_matrix.csv",
            )
            with open(save_dir / f"{method}_best_confusion_matrix.json", "w", encoding="utf-8") as f:
                json.dump(
                    pooled_metrics["confusion_matrix"].tolist(),
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            print(f"Saved best {method} global model at round {rnd}", flush=True)

        if early_enabled and early_stopper is not None:
            monitor_value = select_monitor_value(pooled_metrics, early_monitor)
            stop = early_stopper.step(monitor_value)

            print(
                f"early_stopping monitor={early_monitor} | "
                f"best={early_stopper.best_score:.4f} | "
                f"counter={early_stopper.counter}/{early_patience}",
                flush=True,
            )

            if stop:
                print(f"[Early Stopping] Stopped at round {rnd} for {method}", flush=True)
                break

        del global_weights
        del client_weight_list
        del client_sizes
        del client_metric_list
        del client_metric_list_full
        del fedvga_weights
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    total_runtime_sec = time.perf_counter() - total_start_time
    avg_round_time_sec = total_runtime_sec / len(history) if len(history) > 0 else 0.0

    pd.DataFrame(history).to_csv(save_dir / f"{method}_history.csv", index=False)
    pd.DataFrame(client_local_history).to_csv(save_dir / f"{method}_client_local_history.csv", index=False)

    if unseen_history:
        pd.DataFrame(unseen_history).to_csv(save_dir / f"{method}_unseen_history.csv", index=False)

    result_row = {
        "model_name": model_name,
        "best_round": best_round,
        "qwk": best_metrics["qwk"] if best_metrics is not None else None,
        "accuracy": best_metrics["accuracy"] if best_metrics is not None else None,
        "macro_f1": best_metrics["macro_f1"] if best_metrics is not None else None,
        "weighted_f1": best_metrics["weighted_f1"] if best_metrics is not None else None,
        "val_loss": best_metrics["loss"] if best_metrics is not None else None,
        "trainable_params": count_trainable_params(global_model),
        "flops": flops,
        "peak_gpu_memory_gb": max_peak_gpu_memory_gb,
        "total_runtime_sec": total_runtime_sec,
        "avg_round_time_sec": avg_round_time_sec,
        "criterion": criterion_name,
        "optimizer": optimizer_name,
        "algorithm": method,
    }

    pd.DataFrame([result_row]).to_csv(save_dir / f"{method}_summary.csv", index=False)

    print(f"\n===== {method.upper()} Finished =====", flush=True)
    print(pd.DataFrame([result_row]), flush=True)


def main():
    cfg, project_root = load_config()

    run_algorithms = cfg.get(
        "run_algorithms",
        [cfg["federated"]["algorithm"]]
    )

    valid_algorithms = {"fedvga_v1", "fedvga_v2", "fedvga_v3"}

    for algorithm in run_algorithms:
        algorithm = algorithm.lower()

        if algorithm not in valid_algorithms:
            raise ValueError(
                f"Unsupported algorithm in run_algorithms: {algorithm}. "
                f"Supported algorithms: {sorted(valid_algorithms)}"
            )

        print("\n" + "=" * 80, flush=True)
        print(f"Starting experiment: {algorithm}", flush=True)
        print("=" * 80, flush=True)

        cfg_for_run = copy.deepcopy(cfg)
        cfg_for_run["federated"]["algorithm"] = algorithm

        run_fedvga(cfg_for_run, project_root, algorithm)

        print("\n" + "=" * 80, flush=True)
        print(f"Finished experiment: {algorithm}", flush=True)
        print("=" * 80, flush=True)


if __name__ == "__main__":
    main()