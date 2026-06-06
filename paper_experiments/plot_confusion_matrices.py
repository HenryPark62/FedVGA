"""Plot pooled-test confusion matrices for paper federated experiments.

Example:
    python paper_experiments/plot_confusion_matrices.py --config paper_experiments/configs/federated_learning.yaml --methods centralized fedavg fedprox fedadam fedyogi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
VALID_METHODS = {"centralized", "fedavg", "fedprox", "fedadam", "fedyogi"}
METHOD_LABELS = {
    "centralized": "Centralized learning",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fedadam": "FedAdam",
    "fedyogi": "FedYogi",
}


def load_yaml(config: str) -> dict:
    config_path = PROJECT_ROOT / config
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    save_path: Path,
    normalize: bool = False,
    metrics_text: str | None = None,
) -> None:
    values = cm.astype(float)
    if normalize:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(6.5, 5.8), dpi=180)
    im = ax.imshow(values, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    if metrics_text:
        ax.set_title(f"{title}\n{metrics_text}", fontsize=11, pad=10)
    else:
        ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Predicted label", fontsize=10)
    ax.set_ylabel("True label", fontsize=10)
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=0, ha="center", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)

    threshold = values.max() / 2.0 if values.size else 0.0
    total_count = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if normalize:
                text = f"{int(cm[i, j])}\n{values[i, j] * 100:.1f}%"
            else:
                pct = (cm[i, j] / total_count * 100.0) if total_count else 0.0
                text = f"{int(cm[i, j])}\n{pct:.1f}%"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if values[i, j] > threshold else "black",
            )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def draw_confusion_matrix_on_axis(
    ax,
    cm: np.ndarray,
    title: str,
    normalize: bool = False,
    metrics_text: str | None = None,
):
    values = cm.astype(float)
    if normalize:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums != 0)

    im = ax.imshow(values, interpolation="nearest", cmap="Blues")
    full_title = f"{title}\n{metrics_text}" if metrics_text else title
    ax.set_title(full_title, fontsize=10, pad=8)
    ax.set_xlabel("Predicted label", fontsize=9)
    ax.set_ylabel("True label", fontsize=9)
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=0, ha="center", fontsize=7)
    ax.set_yticklabels(CLASS_NAMES, fontsize=7)

    threshold = values.max() / 2.0 if values.size else 0.0
    total_count = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if normalize:
                text = f"{int(cm[i, j])}\n{values[i, j] * 100:.1f}%"
            else:
                pct = (cm[i, j] / total_count * 100.0) if total_count else 0.0
                text = f"{int(cm[i, j])}\n{pct:.1f}%"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if values[i, j] > threshold else "black",
            )
    return im


def save_combined_confusion_matrix(root: Path, methods: list[str], normalize: bool = False) -> None:
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods) + 0.9, 5.6), dpi=180)
    if len(methods) == 1:
        axes = [axes]

    last_im = None
    for ax, method in zip(axes, methods):
        cm = pd.read_csv(root / method / f"{method}_test_confusion_matrix.csv").values
        summary = pd.read_csv(root / method / f"{method}_test_summary.csv").iloc[0]
        metrics_text = (
            f"QWK={summary['test_qwk']:.4f} | "
            f"Acc={summary['test_accuracy']:.4f} | "
            f"Macro-F1={summary['test_macro_f1']:.4f}"
        )
        last_im = draw_confusion_matrix_on_axis(
            ax=ax,
            cm=cm,
            title=METHOD_LABELS[method],
            normalize=normalize,
            metrics_text=metrics_text,
        )

    suffix = "normalized" if normalize else "raw"
    title_suffix = "Row-normalized" if normalize else "Raw counts"
    fig.suptitle(f"Confusion Matrices ({title_suffix})", fontsize=13, y=0.972)
    fig.subplots_adjust(left=0.045, right=0.91, bottom=0.12, top=0.83, wspace=0.24)
    if last_im is not None:
        cbar_ax = fig.add_axes([0.935, 0.18, 0.012, 0.58])
        fig.colorbar(last_im, cax=cbar_ax)
    save_path = root / f"combined_test_confusion_matrices_{suffix}.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined confusion matrix: {save_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot confusion matrices for paper experiments.")
    parser.add_argument(
        "--config",
        default="paper_experiments/configs/federated_learning.yaml",
        help="YAML config path relative to the project root.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["centralized", "fedavg", "fedprox", "fedadam", "fedyogi"],
        help="Methods to plot: centralized fedavg fedprox fedadam fedyogi.",
    )
    parser.add_argument(
        "--normalized",
        action="store_true",
        help="Also save row-normalized confusion matrices.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    root = PROJECT_ROOT / Path(cfg["save_dir"])

    for method in args.methods:
        method = method.lower()
        if method not in VALID_METHODS:
            raise ValueError(f"Unsupported method: {method}. Supported: {sorted(VALID_METHODS)}")

        cm_path = root / method / f"{method}_test_confusion_matrix.csv"
        summary_path = root / method / f"{method}_test_summary.csv"
        if not cm_path.exists():
            raise FileNotFoundError(
                f"Missing confusion matrix: {cm_path}. Run federated_learning.py first."
            )
        if not summary_path.exists():
            raise FileNotFoundError(
                f"Missing test summary: {summary_path}. Run federated_learning.py first."
            )

        cm = pd.read_csv(cm_path).values
        summary = pd.read_csv(summary_path).iloc[0]
        metrics_text = (
            f"QWK={summary['test_qwk']:.4f} | "
            f"Accuracy={summary['test_accuracy']:.4f} | "
            f"Macro-F1={summary['test_macro_f1']:.4f}"
        )
        plot_confusion_matrix(
            cm=cm,
            title=f"{METHOD_LABELS[method]} Confusion Matrix",
            save_path=root / method / f"{method}_test_confusion_matrix.png",
            normalize=False,
            metrics_text=metrics_text,
        )

        if args.normalized:
            plot_confusion_matrix(
                cm=cm,
                title=f"{METHOD_LABELS[method]} Confusion Matrix (Row-normalized)",
                save_path=root / method / f"{method}_test_confusion_matrix_normalized.png",
                normalize=True,
                metrics_text=metrics_text,
            )

        print(f"Saved confusion matrix plot for {method}", flush=True)

    save_combined_confusion_matrix(root, [m.lower() for m in args.methods], normalize=False)
    if args.normalized:
        save_combined_confusion_matrix(root, [m.lower() for m in args.methods], normalize=True)


if __name__ == "__main__":
    main()
