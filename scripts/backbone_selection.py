"""
python scripts/backbone_selection.py --config configs/backbone_selection.yaml
"""


import os
import random
import argparse
import sys
import time
import copy
import json
from pathlib import Path
from typing import List, Tuple, Optional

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

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    cohen_kappa_score,
)

import timm
import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="5-class backbone selection with configurable YAML file"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/backbone_selection.yaml",
        help="Path to YAML config file, relative to project root",
    )
    return parser.parse_args()


def set_seed(seed: int = 42):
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


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator != 0 else 0.0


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

    csv_path = find_first_existing([
        idrid_dir / "labels.csv",
        idrid_dir / "train.csv",
        idrid_dir / "idrid_labels.csv",
    ])

    image_dir = find_first_existing([
        idrid_dir / "images",
        idrid_dir / "train_images",
        idrid_dir,
    ])

    df = pd.read_csv(csv_path)

    image_col = infer_image_col(df, ["image", "image_id", "img", "id_code", "filename"])
    label_col = infer_label_col(df, ["label", "grade", "diagnosis", "level", "dr_grade"])

    df = df[[image_col, label_col]].copy()
    df.columns = ["image_id", "dr_grade"]
    df["dataset"] = "IDRiD"
    df["image_path"] = df["image_id"].apply(lambda x: build_image_path(image_dir, x))

    df = filter_five_class(df, "dr_grade")
    return df[["image_path", "dr_grade", "label", "dataset"]]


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


def split_dataset_df(df: pd.DataFrame, val_ratio: float = 0.2, seed: int = 42):
    train_df, val_df = train_test_split(
        df,
        test_size=val_ratio,
        random_state=seed,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_pooled_datasets(dataset_dfs, train_transform, val_transform, val_ratio=0.2, seed=42):
    train_sets = []
    val_sets = []

    for df in dataset_dfs:
        dataset_name = df["dataset"].iloc[0]
        train_df, val_df = split_dataset_df(df, val_ratio=val_ratio, seed=seed)

        print(f"\n[{dataset_name}]", flush=True)
        print(f"total: {len(df)}", flush=True)
        print("train label counts:", flush=True)
        print(train_df["label"].value_counts().sort_index(), flush=True)
        print("val label counts:", flush=True)
        print(val_df["label"].value_counts().sort_index(), flush=True)

        train_sets.append(ImagePathDataset(train_df, transform=train_transform))
        val_sets.append(ImagePathDataset(val_df, transform=val_transform))

    pooled_train = ConcatDataset(train_sets)
    pooled_val = ConcatDataset(val_sets)
    return pooled_train, pooled_val


def replace_classifier_head(model: nn.Module, num_classes: int):
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(num_classes=num_classes)
        return model

    if hasattr(model, "get_classifier"):
        classifier = model.get_classifier()

        if isinstance(classifier, nn.Linear):
            in_features = classifier.in_features
            model.reset_classifier(0)
            if hasattr(model, "classifier"):
                model.classifier = nn.Linear(in_features, num_classes)
            elif hasattr(model, "fc"):
                model.fc = nn.Linear(in_features, num_classes)
            elif hasattr(model, "head"):
                model.head = nn.Linear(in_features, num_classes)
            else:
                raise ValueError("Unable to replace classifier head.")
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

    raise ValueError("Unsupported model structure for classifier replacement.")


def build_model(
    model_name: str,
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    timm_name_map = {
        "resnet50": "resnet50",
        "deit_small_patch16_224": "deit_small_patch16_224",
        "swin_tiny_patch4_window7_224": "swin_tiny_patch4_window7_224",
        "convnext_tiny": "convnext_tiny",
        "convnext_small": "convnext_small",
        "convnext_base": "convnext_base",
        "resnext50_32x4d": "resnext50_32x4d",
        "resnext101_32x8d": "resnext101_32x8d",
        "resnext101_64x4d": "resnext101_64x4d",
        "regnety_016": "regnety_016",
        "regnety_032": "regnety_032",
        "regnetx_032": "regnetx_032",
    }

    if model_name not in timm_name_map:
        raise ValueError(
            f"Unsupported model_name: {model_name}. "
            f"Supported models: {list(timm_name_map.keys())}"
        )

    model = timm.create_model(
        timm_name_map[model_name],
        pretrained=pretrained,
    )
    model = replace_classifier_head(model, num_classes)
    return model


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


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    y_true, y_pred = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * images.size(0)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

    metrics = compute_multiclass_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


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


def rank_results(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values(
            by=["qwk", "accuracy", "macro_f1"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )


def save_confusion_matrix(cm: np.ndarray, save_path: Path):
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(save_path, index=False)


def run_backbone_selection():
    cfg, project_root = load_config()

    set_seed(cfg["seed"])

    base_data_dir = Path(cfg["data"]["base_dir"])
    val_ratio = cfg["data"]["val_ratio"]
    image_size = cfg["data"]["image_size"]

    batch_size = cfg["training"]["batch_size"]
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["lr"]
    weight_decay = cfg["training"].get("weight_decay", 0.01)
    num_workers = cfg["training"]["num_workers"]

    num_classes = cfg["model"].get("num_classes", 5)

    criterion_name = cfg.get("criterion", {}).get("name", "cross_entropy")
    optimizer_name = cfg.get("optimizer", {}).get("name", "adamw")

    early_cfg = cfg.get("early_stopping", {})
    early_enabled = early_cfg.get("enabled", True)
    early_monitor = early_cfg.get("monitor", "qwk")
    early_patience = early_cfg.get("patience", 5)
    early_min_delta = early_cfg.get("min_delta", 0.0)
    early_mode = early_cfg.get("mode", "max")

    save_dir = project_root / Path(cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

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

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset_dfs = []
    enabled_datasets = [ds for ds in cfg["data"]["datasets"] if ds["enabled"]]

    for ds in enabled_datasets:
        ds_type = ds["type"].lower()
        print(f"loading dataset: {ds['name']}", flush=True)

        if ds_type == "aptos":
            dataset_dfs.append(load_aptos_metadata(base_data_dir))
        elif ds_type == "ddr":
            dataset_dfs.append(load_ddr_metadata(base_data_dir))
        elif ds_type == "messidor2":
            dataset_dfs.append(load_messidor2_metadata(base_data_dir))
        elif ds_type == "idrid":
            dataset_dfs.append(load_idrid_metadata(base_data_dir))
        else:
            raise ValueError(f"Unsupported dataset type: {ds_type}")

    if len(dataset_dfs) == 0:
        raise ValueError("No enabled datasets were loaded. Check your YAML config.")

    pooled_train, pooled_val = build_pooled_datasets(
        dataset_dfs=dataset_dfs,
        train_transform=train_transform,
        val_transform=val_transform,
        val_ratio=val_ratio,
        seed=cfg["seed"],
    )

    train_loader = DataLoader(
        pooled_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        pooled_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    model_names = cfg["model"]["candidates"]
    all_results = []

    for model_name in model_names:
        print("\n==============================", flush=True)
        print(f"Model: {model_name}", flush=True)
        print("==============================", flush=True)

        model = build_model(model_name, num_classes=num_classes).to(device)

        if criterion_name == "cross_entropy":
            criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported criterion: {criterion_name}")

        if optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        flops = estimate_flops(
            model=model,
            input_size=(1, 3, image_size, image_size),
            device=device,
        )

        best_primary = -1e18
        best_secondary = -1e18
        best_tertiary = -1e18
        best_metrics = None
        best_epoch = -1
        best_state_dict = None
        history = []

        early_stopper = None
        if early_enabled:
            early_stopper = EarlyStopping(
                mode=early_mode,
                patience=early_patience,
                min_delta=early_min_delta,
            )

        model_start_time = time.perf_counter()

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for epoch in range(epochs):
            epoch_start_time = time.perf_counter()

            train_start_time = time.perf_counter()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            train_time_sec = time.perf_counter() - train_start_time

            val_start_time = time.perf_counter()
            val_metrics = evaluate(model, val_loader, criterion, device)
            val_time_sec = time.perf_counter() - val_start_time

            epoch_time_sec = time.perf_counter() - epoch_start_time

            peak_gpu_memory_gb = None
            if device == "cuda":
                peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

            print(
                f"[{epoch + 1:02d}/{epochs}] "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"QWK={val_metrics['qwk']:.4f} | "
                f"Acc={val_metrics['accuracy']:.4f} | "
                f"Macro-F1={val_metrics['macro_f1']:.4f} | "
                f"Weighted-F1={val_metrics['weighted_f1']:.4f} | "
                f"train_time={train_time_sec:.2f}s | "
                f"val_time={val_time_sec:.2f}s | "
                f"epoch_time={epoch_time_sec:.2f}s | "
                f"peak_gpu_memory={peak_gpu_memory_gb if peak_gpu_memory_gb is not None else 'N/A'} GB",
                flush=True,
            )

            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "qwk": val_metrics["qwk"],
                "accuracy": val_metrics["accuracy"],
                "macro_f1": val_metrics["macro_f1"],
                "weighted_f1": val_metrics["weighted_f1"],
                "train_time_sec": train_time_sec,
                "val_time_sec": val_time_sec,
                "epoch_time_sec": epoch_time_sec,
                "peak_gpu_memory_gb": peak_gpu_memory_gb,
                "criterion": criterion_name,
                "optimizer": optimizer_name,
                "model_name": model_name,
            })

            current_primary = val_metrics["qwk"]
            current_secondary = val_metrics["accuracy"]
            current_tertiary = val_metrics["macro_f1"]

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
                best_metrics = {
                    "loss": val_metrics["loss"],
                    "qwk": val_metrics["qwk"],
                    "accuracy": val_metrics["accuracy"],
                    "macro_f1": val_metrics["macro_f1"],
                    "weighted_f1": val_metrics["weighted_f1"],
                    "confusion_matrix": val_metrics["confusion_matrix"].copy(),
                }
                best_epoch = epoch + 1
                best_state_dict = copy.deepcopy(model.state_dict())
                torch.save(best_state_dict, save_dir / f"{model_name}_best.pth")

                cm_path = save_dir / f"{model_name}_best_confusion_matrix.csv"
                save_confusion_matrix(val_metrics["confusion_matrix"], cm_path)

            if early_enabled and early_stopper is not None:
                stop = early_stopper.step(val_metrics[early_monitor])
                print(
                    f"early_stopping monitor={early_monitor} | "
                    f"best={early_stopper.best_score:.4f} | "
                    f"counter={early_stopper.counter}/{early_patience}",
                    flush=True,
                )
                if stop:
                    print(
                        f"[Early Stopping] Stopped at epoch {epoch + 1} for model {model_name}",
                        flush=True,
                    )
                    break

        total_runtime_sec = time.perf_counter() - model_start_time
        avg_epoch_time_sec = total_runtime_sec / len(history) if len(history) > 0 else 0.0

        final_peak_gpu_memory_gb = None
        if device == "cuda":
            final_peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        history_df = pd.DataFrame(history)
        history_path = save_dir / f"{model_name}_history.csv"
        history_df.to_csv(history_path, index=False)
        print(f"Saved history to: {history_path}", flush=True)

        result_row = {
            "model_name": model_name,
            "best_epoch": best_epoch,
            "qwk": best_metrics["qwk"],
            "accuracy": best_metrics["accuracy"],
            "macro_f1": best_metrics["macro_f1"],
            "weighted_f1": best_metrics["weighted_f1"],
            "val_loss": best_metrics["loss"],
            "trainable_params": count_trainable_params(model),
            "flops": flops,
            "peak_gpu_memory_gb": final_peak_gpu_memory_gb,
            "total_runtime_sec": total_runtime_sec,
            "avg_epoch_time_sec": avg_epoch_time_sec,
            "criterion": criterion_name,
            "optimizer": optimizer_name,
        }
        all_results.append(result_row)

        cm_json_path = save_dir / f"{model_name}_best_confusion_matrix.json"
        with open(cm_json_path, "w", encoding="utf-8") as f:
            json.dump(best_metrics["confusion_matrix"].tolist(), f, ensure_ascii=False, indent=2)

    result_df = pd.DataFrame(all_results)
    result_df = rank_results(result_df)

    result_path = save_dir / "backbone_selection_summary.csv"
    result_df.to_csv(result_path, index=False)

    print("\n===== Final Ranking =====", flush=True)
    print(result_df, flush=True)
    print(f"\nSaved summary to: {result_path}", flush=True)


if __name__ == "__main__":
    run_backbone_selection()