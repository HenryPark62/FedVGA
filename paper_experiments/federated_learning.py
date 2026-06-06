"""Paper entry point for centralized and federated baseline experiments.

Example:
    python paper_experiments/federated_learning.py --config paper_experiments/configs/federated_learning.yaml --algorithms centralized fedavg fedprox fedadam fedyogi
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import federated_baseline
from paper_experiments import data_splits


VALID_ALGORITHMS = {"centralized", "fedavg", "fedprox", "fedadam", "fedyogi"}


def load_yaml(config: str) -> dict:
    config_path = PROJECT_ROOT / config
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"Using config: {config_path}", flush=True)
    return cfg


def evaluate_best_checkpoint_on_pooled_test(cfg: dict, method: str) -> None:
    """Evaluate the best validation checkpoint on pooled and client-wise test splits."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = cfg["data"]["image_size"]

    eval_transform = federated_baseline.transforms.Compose([
        federated_baseline.transforms.Resize((image_size, image_size)),
        federated_baseline.transforms.ToTensor(),
        federated_baseline.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_loader = data_splits.build_pooled_test_loader(
        cfg=cfg,
        device=device,
        eval_transform=eval_transform,
        source_module=federated_baseline,
    )
    if test_loader is None:
        print("[WARN] No pooled test split was available; skipping test evaluation.", flush=True)
        return

    save_dir = PROJECT_ROOT / Path(cfg["save_dir"]) / method
    checkpoint_path = save_dir / f"{method}_best.pth"
    if not checkpoint_path.exists():
        print(f"[WARN] Best checkpoint not found: {checkpoint_path}", flush=True)
        return

    model = federated_baseline.build_model(
        model_name=cfg["model"].get("name", "convnext_base"),
        num_classes=cfg["model"].get("num_classes", 5),
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=True)

    criterion = nn.CrossEntropyLoss()
    test_metrics = federated_baseline.evaluate_model(model, test_loader, criterion, device)
    client_test_loaders = data_splits.build_client_test_loaders(
        cfg=cfg,
        device=device,
        eval_transform=eval_transform,
        source_module=federated_baseline,
    )

    row = {
        "algorithm": method,
        "model_name": cfg["model"].get("name", "convnext_base"),
        "test_loss": test_metrics["loss"],
        "test_qwk": test_metrics["qwk"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
    }

    pd.DataFrame([row]).to_csv(save_dir / f"{method}_test_summary.csv", index=False)
    pd.DataFrame(test_metrics["confusion_matrix"]).to_csv(
        save_dir / f"{method}_test_confusion_matrix.csv",
        index=False,
    )
    with open(save_dir / f"{method}_test_confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics["confusion_matrix"].tolist(), f, ensure_ascii=False, indent=2)

    summary_path = save_dir / f"{method}_summary.csv"
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        for key, value in row.items():
            if key not in {"algorithm", "model_name"}:
                summary_df[key] = value
        summary_df.to_csv(summary_path, index=False)

    client_rows = []
    for entry in client_test_loaders:
        client_metrics = federated_baseline.evaluate_model(
            model,
            entry["loader"],
            criterion,
            device,
        )
        client_row = {
            "algorithm": method,
            "model_name": cfg["model"].get("name", "convnext_base"),
            "client": entry["name"],
            "client_type": entry["type"],
            "n_test": entry["n_test"],
            "test_loss": client_metrics["loss"],
            "test_qwk": client_metrics["qwk"],
            "test_accuracy": client_metrics["accuracy"],
            "test_macro_f1": client_metrics["macro_f1"],
            "test_weighted_f1": client_metrics["weighted_f1"],
        }
        client_rows.append(client_row)

        safe_client_name = str(entry["name"]).lower().replace("-", "_").replace(" ", "_")
        pd.DataFrame(client_metrics["confusion_matrix"]).to_csv(
            save_dir / f"{method}_{safe_client_name}_test_confusion_matrix.csv",
            index=False,
        )
        with open(
            save_dir / f"{method}_{safe_client_name}_test_confusion_matrix.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(client_metrics["confusion_matrix"].tolist(), f, ensure_ascii=False, indent=2)

        print(
            f"[Client Test] {entry['name']} | "
            f"n={entry['n_test']} | "
            f"QWK={client_metrics['qwk']:.4f} | "
            f"Acc={client_metrics['accuracy']:.4f} | "
            f"Macro-F1={client_metrics['macro_f1']:.4f} | "
            f"Weighted-F1={client_metrics['weighted_f1']:.4f} | "
            f"Loss={client_metrics['loss']:.4f}",
            flush=True,
        )

    if client_rows:
        pd.DataFrame(client_rows).to_csv(
            save_dir / f"{method}_client_test_summary.csv",
            index=False,
        )

    print(
        f"[Test] pooled clients | "
        f"QWK={test_metrics['qwk']:.4f} | "
        f"Acc={test_metrics['accuracy']:.4f} | "
        f"Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"Weighted-F1={test_metrics['weighted_f1']:.4f} | "
        f"Loss={test_metrics['loss']:.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paper federated-learning baselines for 5-class DR grading."
    )
    parser.add_argument(
        "--config",
        default="paper_experiments/configs/federated_learning.yaml",
        help="YAML config path relative to the project root.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="Algorithms to run: centralized fedavg fedprox fedadam fedyogi.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    algorithms = args.algorithms or cfg.get(
        "run_algorithms",
        ["centralized", "fedavg", "fedprox", "fedadam", "fedyogi"],
    )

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
    federated_baseline.build_seen_unseen_loaders = (
        lambda cfg, device, train_transform, eval_transform:
        data_splits.build_seen_unseen_loaders(
            cfg=cfg,
            device=device,
            train_transform=train_transform,
            eval_transform=eval_transform,
            source_module=federated_baseline,
        )
    )

    for algorithm in algorithms:
        method = algorithm.lower()
        if method not in VALID_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm: {algorithm}. Supported: {sorted(VALID_ALGORITHMS)}"
            )

        print("\n" + "=" * 80, flush=True)
        print(f"Starting paper experiment: {method}", flush=True)
        print("=" * 80, flush=True)

        cfg_for_run = copy.deepcopy(cfg)
        cfg_for_run.setdefault("federated", {})["algorithm"] = method

        if method == "centralized":
            federated_baseline.run_centralized(cfg_for_run, PROJECT_ROOT)
        else:
            federated_baseline.run_federated(cfg_for_run, PROJECT_ROOT, method)

        evaluate_best_checkpoint_on_pooled_test(cfg_for_run, method)

        print("\n" + "=" * 80, flush=True)
        print(f"Finished paper experiment: {method}", flush=True)
        print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
