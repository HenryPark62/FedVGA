"""Generate publication-ready result figures for the FedVGA paper.

This script only reads existing logs/checkpoints and writes figures/processed
CSVs. It does not retrain models and does not modify the training code.

Default assumptions:
    - Training dynamics are read from results/federated_cv because those logs
      contain fold-wise round histories for FedAvg/FedProx/FedVGA-v1/v2/v3.
    - Confusion matrix and t-SNE use fold_1 best checkpoints by default.

If a different checkpoint is the final selected model for your paper, set it in
MANUAL_CHECKPOINT_PATHS below or pass --checkpoint method=path on the CLI.
The unseen IDRiD loader is used only here for post-hoc evaluation/visualization.

Examples:
    python scripts/generate_result_figures.py --only training
    python scripts/generate_result_figures.py --only all --device cuda
    python scripts/generate_result_figures.py --checkpoint fedvga_v3=results/seed42/federated_vga/fedvga_v3/fedvga_v3_best.pth
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Iterable

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper_experiments import data_splits
from scripts import federated_baseline


SEED = 42
NUM_CLASSES = 5
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]

FIGURE_DIR = PROJECT_ROOT / "figures"
PROCESSED_DIR = PROJECT_ROOT / "results" / "processed"

DEFAULT_CV_ROOT = PROJECT_ROOT / "results" / "federated_cv"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 0
DEFAULT_TSNE_PERPLEXITY = 30

TRAINING_METHODS = ["fedavg", "fedprox", "fedvga_v1", "fedvga_v2", "fedvga_v3"]
CONFUSION_METHODS = ["centralized", "fedavg", "fedprox", "fedvga_v3"]
TSNE_METHODS = ["fedavg", "fedvga_v3"]

METHOD_LABELS = {
    "centralized": "Centralized",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fedvga_v1": "FedVGA-v1 (Ours)",
    "fedvga_v2": "FedVGA-v2 (Ours)",
    "fedvga_v3": "FedVGA-v3 (Ours)",
}

# Set paths here if automatic discovery is not the selected paper checkpoint.
# Keys: centralized, fedavg, fedprox, fedvga_v1, fedvga_v2, fedvga_v3.
MANUAL_CHECKPOINT_PATHS: dict[str, str] = {
    # "fedvga_v3": "results/seed42/federated_vga/fedvga_v3/fedvga_v3_best.pth",
}

COLORS = {
    "fedavg": "#1f77b4",
    "fedprox": "#ff7f0e",
    "fedvga_v1": "#2ca02c",
    "fedvga_v2": "#9467bd",
    "fedvga_v3": "#d62728",
    "centralized": "#4d4d4d",
}

IEEE_TWO_COLUMN_WIDTH_IN = 7.16
PNG_DPI = 600

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "lines.linewidth": 1.15,
})


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_output_dirs() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_checkpoint_overrides(items: Iterable[str] | None) -> dict[str, Path]:
    overrides = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Checkpoint override must be method=path, got: {item}")
        method, path = item.split("=", 1)
        overrides[method.strip().lower()] = resolve_path(path.strip())
    return overrides


def auto_checkpoint_path(method: str, checkpoint_overrides: dict[str, Path], cv_root: Path) -> Path:
    if method in checkpoint_overrides:
        return checkpoint_overrides[method]
    if method in MANUAL_CHECKPOINT_PATHS:
        return resolve_path(MANUAL_CHECKPOINT_PATHS[method])

    candidates = [
        cv_root / method / "fold_1" / f"{method}_best.pth",
        PROJECT_ROOT / "results" / "seed42" / "federated_convnext_base_seed42" / method / f"{method}_best.pth",
        PROJECT_ROOT / "results" / "seed42" / "federated_vga" / method / f"{method}_best.pth",
        PROJECT_ROOT / "paper_results" / "federated_learning" / method / f"{method}_best.pth",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No checkpoint found for {method}. Set MANUAL_CHECKPOINT_PATHS or pass "
        f"--checkpoint {method}=path/to/{method}_best.pth"
    )


def load_model(
    method: str,
    checkpoint_path: Path,
    device: str,
    model_name: str = "convnext_base",
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    """Load an existing ConvNeXt-Base checkpoint for evaluation only."""
    model = federated_baseline.build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        for key in ["state_dict", "model_state_dict", "model"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break

    cleaned = {}
    for key, value in state_dict.items():
        cleaned[key.replace("module.", "", 1)] = value
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    print(f"[checkpoint] {METHOD_LABELS.get(method, method)} <- {checkpoint_path}", flush=True)
    return model


def load_unseen_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    device: str = "cpu",
) -> DataLoader:
    """Build IDRiD unseen-client test loader without touching training splits."""
    eval_transform = federated_baseline.transforms.Compose([
        federated_baseline.transforms.Resize((image_size, image_size)),
        federated_baseline.transforms.ToTensor(),
        federated_baseline.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    df = data_splits.load_idrid_metadata_robust(data_dir, federated_baseline)
    if "split" in df.columns:
        test_df = df[df["split"] == "test"].copy()
        df = test_df if not test_df.empty else df
    dataset = federated_baseline.ImagePathDataset(df, transform=eval_transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )


@torch.no_grad()
def extract_predictions(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    labels_all = []
    preds_all = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = torch.argmax(logits, dim=1)
        labels_all.append(labels.cpu().numpy())
        preds_all.append(preds.cpu().numpy())
    return np.concatenate(labels_all), np.concatenate(preds_all)


def _forward_penultimate(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "forward_features"):
        features = model.forward_features(images)
        if hasattr(model, "forward_head"):
            try:
                features = model.forward_head(features, pre_logits=True)
            except TypeError:
                pass
    else:
        features = model(images)

    if isinstance(features, (tuple, list)):
        features = features[-1]
    if features.ndim == 4:
        features = features.mean(dim=(2, 3))
    elif features.ndim == 3:
        features = features.mean(dim=1)
    else:
        features = features.view(features.size(0), -1)
    return features


@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_batches = []
    label_batches = []
    pred_batches = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        features = _forward_penultimate(model, images)
        logits = model(images)
        preds = torch.argmax(logits, dim=1)
        feature_batches.append(features.cpu())
        label_batches.append(labels.cpu())
        pred_batches.append(preds.cpu())
    return (
        torch.cat(feature_batches).numpy(),
        torch.cat(label_batches).numpy(),
        torch.cat(pred_batches).numpy(),
    )


def _read_history_file(path: Path, method: str, metric_source: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "round" not in df.columns:
        raise ValueError(f"Missing round column in {path}")
    if "fold" not in df.columns:
        fold = path.parent.name.replace("fold_", "")
        df["fold"] = int(fold) if fold.isdigit() else 1
    df["method"] = method
    df["metric_source"] = metric_source
    df["source_file"] = str(path.relative_to(PROJECT_ROOT))
    return df


def collect_training_dynamics(cv_root: Path) -> pd.DataFrame:
    rows = []
    for method in TRAINING_METHODS:
        method_dir = cv_root / method
        history_paths = sorted(method_dir.glob(f"fold_*/*{method}_history.csv"))
        unseen_paths = sorted(method_dir.glob(f"fold_*/*{method}_unseen_history.csv"))
        if not history_paths:
            history_paths = sorted(method_dir.glob(f"*{method}_history.csv"))
        if not unseen_paths:
            unseen_paths = sorted(method_dir.glob(f"*{method}_unseen_history.csv"))

        for path in history_paths:
            rows.append(_read_history_file(path, method, "pooled_validation"))
        for path in unseen_paths:
            rows.append(_read_history_file(path, method, "unseen_posthoc"))

        if not history_paths:
            print(f"[warn] No validation history found for {method} under {method_dir}", flush=True)
        if not unseen_paths:
            print(f"[warn] No unseen post-hoc history found for {method} under {method_dir}", flush=True)

    if not rows:
        raise FileNotFoundError(f"No training histories found under {cv_root}")
    return pd.concat(rows, axis=0, ignore_index=True)


def summarize_curves(raw: pd.DataFrame) -> pd.DataFrame:
    metric_specs = [
        ("pooled_validation", "qwk", "pooled_val_qwk"),
        ("pooled_validation", "val_loss", "pooled_val_loss"),
        ("unseen_posthoc", "qwk", "unseen_qwk"),
    ]
    summaries = []
    for source, column, metric_name in metric_specs:
        subset = raw[raw["metric_source"] == source].copy()
        if column not in subset.columns:
            continue
        subset[column] = pd.to_numeric(subset[column], errors="coerce")
        grouped = (
            subset.dropna(subset=[column])
            .groupby(["method", "round"], as_index=False)
            .agg(
                mean=(column, "mean"),
                std=(column, "std"),
                n_folds=("fold", "nunique"),
            )
        )
        grouped["std"] = grouped["std"].fillna(0.0)
        grouped["metric"] = metric_name
        summaries.append(grouped)
    if not summaries:
        raise ValueError("Could not summarize any training dynamics metrics.")
    return pd.concat(summaries, axis=0, ignore_index=True)


def plot_training_dynamics(cv_root: Path) -> pd.DataFrame:
    raw = collect_training_dynamics(cv_root)
    summary = summarize_curves(raw)
    summary.to_csv(PROCESSED_DIR / "training_dynamics.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_TWO_COLUMN_WIDTH_IN, 2.55), dpi=PNG_DPI)
    panels = [
        ("pooled_val_qwk", "(a) Pooled validation QWK", "QWK ↑", "%.2f"),
        ("pooled_val_loss", "(b) Pooled validation loss", "Loss ↓", "%.1f"),
        ("unseen_qwk", "(c) IDRiD QWK (post-hoc)", "QWK ↑", "%.2f"),
    ]
    for ax, (metric, title, ylabel, tick_format) in zip(axes, panels):
        metric_df = summary[summary["metric"] == metric]
        for method in TRAINING_METHODS:
            curve = metric_df[metric_df["method"] == method].sort_values("round")
            if curve.empty:
                continue
            x = curve["round"].to_numpy(dtype=float)
            y = curve["mean"].to_numpy(dtype=float)
            sd = curve["std"].to_numpy(dtype=float)
            label = METHOD_LABELS[method]
            ax.plot(x, y, label=label, color=COLORS[method], linewidth=1.1)
            if curve["n_folds"].max() > 1:
                ax.fill_between(x, y - sd, y + sd, color=COLORS[method], alpha=0.14, linewidth=0)
        ax.set_title(title, fontsize=6.7, pad=2.5)
        ax.set_xlabel("Communication round", fontsize=7, labelpad=1)
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
        ax.yaxis.set_major_formatter(FormatStrFormatter(tick_format))
        ax.grid(True, linewidth=0.3, alpha=0.35)
        ax.tick_params(labelsize=6.5, width=0.7, length=2.5)

    axes[0].text(
        0.02,
        0.05,
        "mean +/- SD, n=5",
        transform=axes[0].transAxes,
        fontsize=5.2,
        ha="left",
        va="bottom",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=5,
        fontsize=6.5,
        frameon=False,
        handlelength=1.6,
        columnspacing=0.8,
    )
    fig.subplots_adjust(left=0.058, right=0.995, top=0.86, bottom=0.28, wspace=0.30)
    fig.savefig(FIGURE_DIR / "training_dynamics.pdf")
    fig.savefig(FIGURE_DIR / "training_dynamics.png")
    plt.close(fig)
    return summary


def plot_confusion_matrices(
    loader: DataLoader,
    checkpoint_overrides: dict[str, Path],
    cv_root: Path,
    device: str,
) -> pd.DataFrame:
    records = []
    fig, axes = plt.subplots(1, 4, figsize=(IEEE_TWO_COLUMN_WIDTH_IN, 2.25), dpi=PNG_DPI)
    last_im = None

    for ax, method in zip(axes, CONFUSION_METHODS):
        ckpt = auto_checkpoint_path(method, checkpoint_overrides, cv_root)
        model = load_model(method, ckpt, device)
        labels, preds = extract_predictions(model, loader, device)
        cm_raw = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
        row_sums = cm_raw.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_raw, row_sums, out=np.zeros_like(cm_raw, dtype=float), where=row_sums != 0)

        last_im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        panel_title = f"({chr(ord('a') + CONFUSION_METHODS.index(method))}) {METHOD_LABELS[method]}"
        ax.set_title(panel_title, fontsize=6.2, pad=1.5)
        ax.set_xlabel("Pred.", fontsize=6.2, labelpad=1)
        if method == CONFUSION_METHODS[0]:
            ax.set_ylabel("True", fontsize=6.2, labelpad=1)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(range(NUM_CLASSES), fontsize=5.8)
        ax.set_yticklabels(range(NUM_CLASSES), fontsize=5.8)
        ax.tick_params(width=0.65, length=2.2)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                value = cm_norm[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.2,
                    color="white" if value > 0.55 else "black",
                )
                records.append({
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "true_label": i,
                    "pred_label": j,
                    "raw_count": int(cm_raw[i, j]),
                    "row_normalized": float(value),
                    "checkpoint": str(ckpt.relative_to(PROJECT_ROOT) if ckpt.is_relative_to(PROJECT_ROOT) else ckpt),
                })

    fig.subplots_adjust(left=0.042, right=0.91, top=0.88, bottom=0.14, wspace=0.13)
    if last_im is not None:
        cbar_ax = fig.add_axes([0.936, 0.25, 0.011, 0.48])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=5.8, width=0.65, length=2.2)
        cbar.ax.set_title("Norm.", fontsize=5.6, pad=1.5)

    fig.savefig(FIGURE_DIR / "confusion_matrix_unseen.pdf")
    fig.savefig(FIGURE_DIR / "confusion_matrix_unseen.png")
    plt.close(fig)

    df = pd.DataFrame(records)
    df.to_csv(PROCESSED_DIR / "confusion_matrices_unseen.csv", index=False)
    return df


def plot_tsne(
    loader: DataLoader,
    checkpoint_overrides: dict[str, Path],
    cv_root: Path,
    device: str,
    tsne_perplexity: int,
) -> pd.DataFrame:
    records = []
    embeddings_by_method = {}

    for method in TSNE_METHODS:
        ckpt = auto_checkpoint_path(method, checkpoint_overrides, cv_root)
        model = load_model(method, ckpt, device)
        features, labels, preds = extract_features(model, loader, device)
        perplexity = min(tsne_perplexity, max(2, len(labels) - 1))
        tsne = TSNE(
            n_components=2,
            random_state=SEED,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
        )
        coords = tsne.fit_transform(features)
        embeddings_by_method[method] = (coords, labels, preds, perplexity, ckpt)
        for idx, (xy, label, pred) in enumerate(zip(coords, labels, preds)):
            records.append({
                "method": method,
                "method_label": METHOD_LABELS[method],
                "sample_index": idx,
                "tsne_1": float(xy[0]),
                "tsne_2": float(xy[1]),
                "label": int(label),
                "label_name": CLASS_NAMES[int(label)],
                "prediction": int(pred),
                "perplexity": int(perplexity),
                "random_state": SEED,
                "checkpoint": str(ckpt.relative_to(PROJECT_ROOT) if ckpt.is_relative_to(PROJECT_ROOT) else ckpt),
            })

    fig, axes = plt.subplots(1, 2, figsize=(IEEE_TWO_COLUMN_WIDTH_IN, 2.95), dpi=PNG_DPI)
    cmap = plt.get_cmap("tab10")
    for ax, method in zip(axes, TSNE_METHODS):
        coords, labels, _, perplexity, _ = embeddings_by_method[method]
        for label_id, class_name in enumerate(CLASS_NAMES):
            mask = labels == label_id
            if not np.any(mask):
                continue
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=4.2,
                alpha=0.66,
                color=cmap(label_id),
                label=class_name,
                linewidths=0,
            )
        panel_title = f"({chr(ord('a') + TSNE_METHODS.index(method))}) {METHOD_LABELS[method]}"
        ax.set_title(panel_title, fontsize=7, pad=2)
        ax.set_xlabel("t-SNE 1", fontsize=7, labelpad=1)
        ax.set_ylabel("t-SNE 2", fontsize=7, labelpad=1)
        ax.grid(True, linewidth=0.3, alpha=0.25)
        ax.tick_params(labelsize=6.5, width=0.7, length=2.5)
        ax.text(
            0.02,
            0.02,
            f"perplexity={perplexity}",
            transform=ax.transAxes,
            fontsize=5.6,
            ha="left",
            va="bottom",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=5,
        fontsize=5.8,
        frameon=False,
        markerscale=1.1,
        handletextpad=0.3,
        columnspacing=0.7,
    )
    fig.subplots_adjust(left=0.06, right=0.995, top=0.91, bottom=0.31, wspace=0.20)
    fig.savefig(FIGURE_DIR / "tsne_unseen.pdf")
    fig.savefig(FIGURE_DIR / "tsne_unseen.png")
    plt.close(fig)

    df = pd.DataFrame(records)
    df.to_csv(PROCESSED_DIR / "tsne_unseen.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FedVGA Results-section figures.")
    parser.add_argument(
        "--only",
        choices=["all", "training", "confusion", "tsne"],
        default="all",
        help="Which figure set to generate.",
    )
    parser.add_argument("--cv-root", default=str(DEFAULT_CV_ROOT), help="Root containing method/fold histories.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Dataset root containing IDRiD.")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument(
        "--tsne-perplexity",
        type=int,
        default=DEFAULT_TSNE_PERPLEXITY,
        help="Requested t-SNE perplexity. It is reduced automatically if n_samples is smaller.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for checkpoint inference.",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Override checkpoint path as method=path. May be repeated.",
    )
    args = parser.parse_args()

    set_seed(SEED)
    ensure_output_dirs()
    cv_root = resolve_path(args.cv_root)
    data_dir = resolve_path(args.data_dir)
    checkpoint_overrides = parse_checkpoint_overrides(args.checkpoint)
    device = args.device

    if args.only in {"all", "training"}:
        print("[figure] training dynamics", flush=True)
        plot_training_dynamics(cv_root)

    if args.only in {"all", "confusion", "tsne"}:
        print("[data] loading IDRiD unseen client for post-hoc evaluation", flush=True)
        unseen_loader = load_unseen_dataset(
            data_dir=data_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        if args.only in {"all", "confusion"}:
            print("[figure] unseen confusion matrices", flush=True)
            plot_confusion_matrices(unseen_loader, checkpoint_overrides, cv_root, device)
        if args.only in {"all", "tsne"}:
            print("[figure] unseen t-SNE", flush=True)
            plot_tsne(unseen_loader, checkpoint_overrides, cv_root, device, args.tsne_perplexity)

    print(f"Saved figures to {FIGURE_DIR}", flush=True)
    print(f"Saved processed CSVs to {PROCESSED_DIR}", flush=True)


if __name__ == "__main__":
    main()
