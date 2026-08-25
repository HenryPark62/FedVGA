"""Regenerate the four-panel training-dynamics figure from saved summaries.

This script reads results/processed/training_dynamics.csv and writes the
manuscript figure without rerunning training or inference.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "figures"
PROCESSED_DIR = PROJECT_ROOT / "results" / "processed"

IEEE_TWO_COLUMN_WIDTH_IN = 7.16
PNG_DPI = 600

TRAINING_METHODS = [
    "fedavg",
    "fedprox",
    "fedadagrad",
    "fedadam",
    "fedyogi",
    "fedvga",
]

METHOD_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fedadagrad": "FedAdagrad",
    "fedadam": "FedAdam",
    "fedyogi": "FedYogi",
    "fedvga": "FedVGA (Ours)",
}

COLORS = {
    "fedavg": "#1f77b4",
    "fedprox": "#ff7f0e",
    "fedadagrad": "#17becf",
    "fedadam": "#8c564b",
    "fedyogi": "#9467bd",
    "fedvga": "#d62728",
}

PANELS = [
    ("pooled_val_qwk", "(a) Validation QWK", "QWK", "%.2f"),
    ("pooled_val_accuracy", "(b) Validation Accuracy", "Accuracy", "%.2f"),
    ("pooled_val_loss", "(c) Validation Loss", "Loss", "%.1f"),
    ("pooled_val_macro_f1", "(d) Validation Macro-F1", "Macro-F1", "%.2f"),
]


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "lines.linewidth": 1.15,
    })

    summary_path = PROCESSED_DIR / "training_dynamics.csv"
    summary = pd.read_csv(summary_path)

    fig, axes = plt.subplots(1, 4, figsize=(IEEE_TWO_COLUMN_WIDTH_IN, 2.45), dpi=PNG_DPI)
    for ax, (metric, title, ylabel, tick_format) in zip(axes, PANELS):
        metric_df = summary[summary["metric"] == metric]
        for method in TRAINING_METHODS:
            curve = metric_df[metric_df["method"] == method].sort_values("round")
            if curve.empty:
                continue
            x = curve["round"].to_numpy(dtype=float)
            y = curve["mean"].to_numpy(dtype=float)
            sd = curve["std"].to_numpy(dtype=float)
            ax.plot(x, y, label=METHOD_LABELS[method], color=COLORS[method], linewidth=1.05)
            if curve["n_folds"].max() > 1:
                ax.fill_between(x, y - sd, y + sd, color=COLORS[method], alpha=0.13, linewidth=0)

        ax.set_title(title, fontsize=6.7, pad=2.5)
        ax.set_xlabel("Communication round", fontsize=6.7, labelpad=1)
        ax.set_ylabel(ylabel, fontsize=6.7, labelpad=1)
        ax.yaxis.set_major_formatter(FormatStrFormatter(tick_format))
        ax.grid(True, linewidth=0.3, alpha=0.35)
        ax.tick_params(labelsize=6.0, width=0.7, length=2.4)

    axes[0].text(
        0.02,
        0.05,
        "mean +/- SD, n=5",
        transform=axes[0].transAxes,
        fontsize=5.0,
        ha="left",
        va="bottom",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=6,
        fontsize=5.8,
        frameon=False,
        handlelength=1.45,
        columnspacing=0.58,
    )
    fig.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.285, wspace=0.38)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "training_dynamics_four_panel.pdf")
    fig.savefig(FIGURE_DIR / "training_dynamics_four_panel.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
