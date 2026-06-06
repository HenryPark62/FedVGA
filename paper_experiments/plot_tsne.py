"""Generate pooled-test t-SNE plots for paper federated experiments.

Example:
    python paper_experiments/plot_tsne.py --config paper_experiments/configs/federated_learning.yaml --methods centralized fedavg fedprox fedadam fedyogi
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.manifold import TSNE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import federated_baseline
from paper_experiments import data_splits


CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
CLIENT_LABELS = {
    "APTOS": "APTOS",
    "DDR": "DDR",
    "MESSIDOR2": "MESSIDOR-2",
    "MESSIDOR-2": "MESSIDOR-2",
    "IDRiD": "IDRiD",
    "IDRID": "IDRiD",
}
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def patch_paper_dataset_loaders() -> None:
    federated_baseline.load_aptos_metadata = (
        lambda base_dir: data_splits.load_aptos_metadata_with_predefined_splits(
            base_dir,
            federated_baseline,
        )
    )
    federated_baseline.load_dataset_by_type = (
        lambda ds_type, base_data_dir: data_splits.load_dataset_by_type(
            ds_type,
            base_data_dir,
            federated_baseline,
        )
    )


def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "forward_features"):
        feats = model.forward_features(images)
        if hasattr(model, "forward_head"):
            try:
                feats = model.forward_head(feats, pre_logits=True)
            except TypeError:
                pass
    else:
        feats = model(images)

    if isinstance(feats, (list, tuple)):
        feats = feats[-1]
    if feats.ndim == 4:
        feats = feats.mean(dim=(2, 3))
    elif feats.ndim == 3:
        feats = feats.mean(dim=1)
    else:
        feats = feats.view(feats.size(0), -1)
    return feats


@torch.no_grad()
def collect_features(model: nn.Module, loader, device: str, max_samples: int | None):
    model.eval()
    feature_batches = []
    label_batches = []
    pred_batches = []
    seen = 0

    for images, labels in loader:
        if max_samples is not None and seen >= max_samples:
            break

        if max_samples is not None and seen + images.size(0) > max_samples:
            keep = max_samples - seen
            images = images[:keep]
            labels = labels[:keep]

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        feats = extract_features(model, images)
        logits = model(images)
        preds = torch.argmax(logits, dim=1)

        feature_batches.append(feats.detach().cpu())
        label_batches.append(labels.detach().cpu())
        pred_batches.append(preds.detach().cpu())
        seen += images.size(0)

    features = torch.cat(feature_batches, dim=0).numpy()
    labels = torch.cat(label_batches, dim=0).numpy()
    preds = torch.cat(pred_batches, dim=0).numpy()
    return features, labels, preds


@torch.no_grad()
def collect_client_features(
    model: nn.Module,
    client_loaders,
    device: str,
    max_samples: int | None,
):
    model.eval()
    feature_batches = []
    label_batches = []
    pred_batches = []
    client_batches = []
    seen = 0

    for client in client_loaders:
        client_name = CLIENT_LABELS.get(client["name"], client["name"])
        for images, labels in client["loader"]:
            if max_samples is not None and seen >= max_samples:
                break

            if max_samples is not None and seen + images.size(0) > max_samples:
                keep = max_samples - seen
                images = images[:keep]
                labels = labels[:keep]

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            feats = extract_features(model, images)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)

            feature_batches.append(feats.detach().cpu())
            label_batches.append(labels.detach().cpu())
            pred_batches.append(preds.detach().cpu())
            client_batches.extend([client_name] * images.size(0))
            seen += images.size(0)

        if max_samples is not None and seen >= max_samples:
            break

    if not feature_batches:
        raise RuntimeError("No features were collected from client test loaders.")

    features = torch.cat(feature_batches, dim=0).numpy()
    labels = torch.cat(label_batches, dim=0).numpy()
    preds = torch.cat(pred_batches, dim=0).numpy()
    clients = np.array(client_batches)
    return features, labels, preds, clients


def plot_tsne(
    embedding: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    title: str,
    save_path: Path,
    metrics_text: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
    markers = np.where(labels == preds, "o", "x")

    colors = plt.get_cmap("tab10")
    for label_id, class_name in enumerate(CLASS_NAMES):
        idx = labels == label_id
        if not np.any(idx):
            continue

        correct_idx = idx & (markers == "o")
        wrong_idx = idx & (markers == "x")

        if np.any(correct_idx):
            ax.scatter(
                embedding[correct_idx, 0],
                embedding[correct_idx, 1],
                s=18,
                alpha=0.72,
                c=[colors(label_id)],
                marker="o",
                linewidths=0.0,
                label=class_name,
            )
        if np.any(wrong_idx):
            ax.scatter(
                embedding[wrong_idx, 0],
                embedding[wrong_idx, 1],
                s=28,
                alpha=0.9,
                c=[colors(label_id)],
                marker="x",
                linewidths=0.9,
            )

    if metrics_text:
        ax.set_title(f"{title}\n{metrics_text}", fontsize=11, pad=10)
    else:
        ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("t-SNE 1", fontsize=10)
    ax.set_ylabel("t-SNE 2", fontsize=10)
    ax.grid(True, linewidth=0.35, alpha=0.25)
    ax.legend(fontsize=8, loc="best", frameon=True)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_tsne_by_client(
    embedding: np.ndarray,
    clients: np.ndarray,
    title: str,
    save_path: Path,
    metrics_text: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
    colors = plt.get_cmap("tab10")
    ordered_clients = ["APTOS", "DDR", "MESSIDOR-2", "IDRiD"]

    for client_id, client_name in enumerate(ordered_clients):
        idx = clients == client_name
        if not np.any(idx):
            continue
        ax.scatter(
            embedding[idx, 0],
            embedding[idx, 1],
            s=18,
            alpha=0.72,
            c=[colors(client_id)],
            marker="o",
            linewidths=0.0,
            label=client_name,
        )

    if metrics_text:
        ax.set_title(f"{title}\n{metrics_text}", fontsize=11, pad=10)
    else:
        ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("t-SNE 1", fontsize=10)
    ax.set_ylabel("t-SNE 2", fontsize=10)
    ax.grid(True, linewidth=0.35, alpha=0.25)
    ax.legend(fontsize=8, loc="best", frameon=True)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def draw_tsne_on_axis(ax, df: pd.DataFrame, title: str, metrics_text: str | None = None) -> None:
    labels = df["label"].to_numpy()
    preds = df["prediction"].to_numpy()
    embedding = df[["tsne_1", "tsne_2"]].to_numpy()
    colors = plt.get_cmap("tab10")

    for label_id, class_name in enumerate(CLASS_NAMES):
        idx = labels == label_id
        if not np.any(idx):
            continue
        correct_idx = idx & (labels == preds)
        wrong_idx = idx & (labels != preds)
        if np.any(correct_idx):
            ax.scatter(
                embedding[correct_idx, 0],
                embedding[correct_idx, 1],
                s=14,
                alpha=0.72,
                c=[colors(label_id)],
                marker="o",
                linewidths=0.0,
                label=class_name,
            )
        if np.any(wrong_idx):
            ax.scatter(
                embedding[wrong_idx, 0],
                embedding[wrong_idx, 1],
                s=22,
                alpha=0.9,
                c=[colors(label_id)],
                marker="x",
                linewidths=0.85,
            )

    if metrics_text:
        ax.set_title(f"{title}\n{metrics_text}", fontsize=10, pad=8)
    else:
        ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    ax.grid(True, linewidth=0.35, alpha=0.25)


def draw_tsne_client_on_axis(ax, df: pd.DataFrame, title: str, metrics_text: str | None = None) -> None:
    embedding = df[["tsne_1", "tsne_2"]].to_numpy()
    clients = df["client"].to_numpy()
    colors = plt.get_cmap("tab10")
    ordered_clients = ["APTOS", "DDR", "MESSIDOR-2", "IDRiD"]

    for client_id, client_name in enumerate(ordered_clients):
        idx = clients == client_name
        if not np.any(idx):
            continue
        ax.scatter(
            embedding[idx, 0],
            embedding[idx, 1],
            s=14,
            alpha=0.72,
            c=[colors(client_id)],
            marker="o",
            linewidths=0.0,
            label=client_name,
        )

    if metrics_text:
        ax.set_title(f"{title}\n{metrics_text}", fontsize=10, pad=8)
    else:
        ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    ax.grid(True, linewidth=0.35, alpha=0.25)


def save_combined_tsne(root: Path, methods: list[str]) -> None:
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 5.6), dpi=180)
    if len(methods) == 1:
        axes = [axes]

    handles = labels = None
    for ax, method in zip(axes, methods):
        csv_path = root / method / f"{method}_pooled_test_tsne.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing t-SNE CSV: {csv_path}. Run plot_tsne.py once to generate embeddings."
            )
        df = pd.read_csv(csv_path)
        summary_path = root / method / f"{method}_test_summary.csv"
        metrics_text = None
        if summary_path.exists():
            summary = pd.read_csv(summary_path).iloc[0]
            metrics_text = (
                f"QWK={summary['test_qwk']:.4f} | "
                f"Acc={summary['test_accuracy']:.4f} | "
                f"Macro-F1={summary['test_macro_f1']:.4f}"
            )
        draw_tsne_on_axis(ax, df, METHOD_LABELS[method], metrics_text=metrics_text)
        handles, labels = ax.get_legend_handles_labels()

    if handles and labels:
        fig.legend(handles, labels, loc="lower center", ncol=len(CLASS_NAMES), fontsize=8)
    fig.suptitle("t-SNE Visualizations", fontsize=13, y=0.972)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92), w_pad=1.2)
    save_path = root / "combined_pooled_test_tsne.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined t-SNE: {save_path}", flush=True)


def save_combined_tsne_by_client(root: Path, methods: list[str]) -> None:
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 5.6), dpi=180)
    if len(methods) == 1:
        axes = [axes]

    handles = labels = None
    for ax, method in zip(axes, methods):
        csv_path = root / method / f"{method}_pooled_test_tsne_by_client.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing client-colored t-SNE CSV: {csv_path}. Run plot_tsne.py once to generate embeddings."
            )
        df = pd.read_csv(csv_path)
        summary_path = root / method / f"{method}_test_summary.csv"
        metrics_text = None
        if summary_path.exists():
            summary = pd.read_csv(summary_path).iloc[0]
            metrics_text = (
                f"QWK={summary['test_qwk']:.4f} | "
                f"Acc={summary['test_accuracy']:.4f} | "
                f"Macro-F1={summary['test_macro_f1']:.4f}"
            )
        draw_tsne_client_on_axis(ax, df, METHOD_LABELS[method], metrics_text=metrics_text)
        handles, labels = ax.get_legend_handles_labels()

    if handles and labels:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Client-colored t-SNE Visualizations", fontsize=13, y=0.972)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92), w_pad=1.2)
    save_path = root / "combined_pooled_test_tsne_by_client.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined client-colored t-SNE: {save_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate t-SNE plots for paper experiments.")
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
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--perplexity", type=float, default=30.0)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    cfg.setdefault("training", {})["num_workers"] = 0
    set_seed(cfg.get("seed", 42))
    patch_paper_dataset_loaders()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = cfg["data"]["image_size"]
    root = PROJECT_ROOT / Path(cfg["save_dir"])

    eval_transform = federated_baseline.transforms.Compose([
        federated_baseline.transforms.Resize((image_size, image_size)),
        federated_baseline.transforms.ToTensor(),
        federated_baseline.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    client_test_loaders = data_splits.build_client_test_loaders(
        cfg=cfg,
        device=device,
        eval_transform=eval_transform,
        source_module=federated_baseline,
    )
    if not client_test_loaders:
        raise RuntimeError("No client test loaders available.")

    for method in args.methods:
        method = method.lower()
        if method not in VALID_METHODS:
            raise ValueError(f"Unsupported method: {method}. Supported: {sorted(VALID_METHODS)}")

        checkpoint_path = root / method / f"{method}_best.pth"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}. Run federated_learning.py first."
            )

        model = federated_baseline.build_model(
            model_name=cfg["model"].get("name", "convnext_base"),
            num_classes=cfg["model"].get("num_classes", 5),
            pretrained=False,
        ).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=True)

        features, labels, preds, clients = collect_client_features(
            model=model,
            client_loaders=client_test_loaders,
            device=device,
            max_samples=args.max_samples,
        )
        n_samples = len(labels)
        perplexity = min(args.perplexity, max(5.0, (n_samples - 1) / 3.0))
        embedding = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=cfg.get("seed", 42),
            n_jobs=1,
        ).fit_transform(features)

        out_dir = root / method
        summary_path = out_dir / f"{method}_test_summary.csv"
        metrics_text = None
        if summary_path.exists():
            summary = pd.read_csv(summary_path).iloc[0]
            metrics_text = (
                f"QWK={summary['test_qwk']:.4f} | "
                f"Acc={summary['test_accuracy']:.4f} | "
                f"Macro-F1={summary['test_macro_f1']:.4f}"
            )
        pd.DataFrame({
            "tsne_1": embedding[:, 0],
            "tsne_2": embedding[:, 1],
            "label": labels,
            "prediction": preds,
            "correct": labels == preds,
            "client": clients,
        }).to_csv(out_dir / f"{method}_pooled_test_tsne.csv", index=False)
        pd.DataFrame({
            "tsne_1": embedding[:, 0],
            "tsne_2": embedding[:, 1],
            "label": labels,
            "prediction": preds,
            "correct": labels == preds,
            "client": clients,
        }).to_csv(out_dir / f"{method}_pooled_test_tsne_by_client.csv", index=False)

        plot_tsne(
            embedding=embedding,
            labels=labels,
            preds=preds,
            title=f"{METHOD_LABELS[method]} t-SNE",
            save_path=out_dir / f"{method}_pooled_test_tsne.png",
            metrics_text=metrics_text,
        )
        plot_tsne_by_client(
            embedding=embedding,
            clients=clients,
            title=f"{METHOD_LABELS[method]} t-SNE",
            save_path=out_dir / f"{method}_pooled_test_tsne_by_client.png",
            metrics_text=metrics_text,
        )

        print(f"Saved t-SNE for {method} with n={n_samples}", flush=True)

    save_combined_tsne(root, [m.lower() for m in args.methods])
    save_combined_tsne_by_client(root, [m.lower() for m in args.methods])


if __name__ == "__main__":
    main()
