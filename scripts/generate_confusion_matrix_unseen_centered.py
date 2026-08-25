"""Generate the final two-row unseen-client confusion matrix figure.

This script reads the already processed row-normalized confusion-matrix
values and only redraws the figure with DR grade axis labels.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "figures"
PROCESSED_DIR = PROJECT_ROOT / "results" / "processed"

PNG_DPI = 600
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
METHOD_ORDER = [
    "centralized",
    "fedavg",
    "fedprox",
    "fedadagrad",
    "fedadam",
    "fedyogi",
    "fedvga",
]
METHOD_LABELS = {
    "centralized": "Centralized",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fedadagrad": "FedAdagrad",
    "fedadam": "FedAdam",
    "fedyogi": "FedYogi",
    "fedvga": "FedVGA (Ours)",
}


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.75,
        "axes.labelsize": 6.0,
        "axes.titlesize": 6.4,
        "xtick.labelsize": 5.0,
        "ytick.labelsize": 5.0,
    })

    cm_df = pd.read_csv(PROCESSED_DIR / "confusion_matrices_unseen.csv")
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.95), dpi=PNG_DPI)
    axes_flat = axes.ravel()
    last_im = None

    for idx, method in enumerate(METHOD_ORDER):
        ax = axes_flat[idx]
        sub = cm_df[cm_df["method"] == method]
        matrix = np.zeros((5, 5), dtype=float)
        for _, row in sub.iterrows():
            matrix[int(row["true_label"]), int(row["pred_label"])] = float(
                row["row_normalized"]
            )

        last_im = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"({chr(ord('a') + idx)}) {METHOD_LABELS[method]}", fontsize=6.4, pad=2.0)
        ax.set_xlabel("Predicted grade", fontsize=5.8, labelpad=1.5)
        ax.set_ylabel("")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=5.0)
        ax.set_yticklabels(CLASS_NAMES, fontsize=5.0)
        ax.tick_params(width=0.55, length=1.8, pad=1.0)

        for i in range(5):
            for j in range(5):
                value = matrix[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=4.55,
                    color="white" if value > 0.55 else "black",
                )

    axes_flat[-1].axis("off")
    fig.subplots_adjust(
        left=0.075,
        right=0.895,
        top=0.925,
        bottom=0.105,
        wspace=0.46,
        hspace=0.56,
    )

    top_axes = [axes[0, i] for i in range(4)]
    bottom_axes = [axes[1, i] for i in range(3)]
    top_center = (
        min(ax.get_position().y0 for ax in top_axes)
        + max(ax.get_position().y1 for ax in top_axes)
    ) / 2.0
    bottom_center = (
        min(ax.get_position().y0 for ax in bottom_axes)
        + max(ax.get_position().y1 for ax in bottom_axes)
    ) / 2.0
    fig.text(0.014, top_center, "True grade", va="center", ha="center", rotation="vertical", fontsize=6.3)
    fig.text(0.014, bottom_center, "True grade", va="center", ha="center", rotation="vertical", fontsize=6.3)

    if last_im is not None:
        cbar_ax = fig.add_axes([0.925, 0.24, 0.014, 0.52])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=5.6, width=0.55, length=2.0)
        cbar.ax.set_title("Norm.", fontsize=5.7, pad=2.0)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "confusion_matrix_unseen.pdf")
    fig.savefig(FIGURE_DIR / "confusion_matrix_unseen.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
