"""Paper entry point for backbone selection.

Example:
    python paper_experiments/backbone_selection.py --config paper_experiments/configs/backbone_selection.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import backbone_selection as legacy_backbone_selection
from paper_experiments import data_splits


def _load_yaml(config: str) -> dict:
    config_path = PROJECT_ROOT / config
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_backbone_checkpoints_on_test(cfg: dict) -> None:
    """Evaluate each validation-selected backbone checkpoint on pooled test splits."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = cfg["data"]["image_size"]
    save_dir = PROJECT_ROOT / Path(cfg["save_dir"])
    summary_path = save_dir / "backbone_selection_summary.csv"

    if not summary_path.exists():
        print(f"[WARN] Backbone summary not found, skipping test evaluation: {summary_path}", flush=True)
        return

    eval_transform = legacy_backbone_selection.transforms.Compose([
        legacy_backbone_selection.transforms.Resize((image_size, image_size)),
        legacy_backbone_selection.transforms.ToTensor(),
        legacy_backbone_selection.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_loader = data_splits.build_pooled_test_loader(
        cfg={
            "seed": cfg["seed"],
            "data": {
                "base_dir": cfg["data"]["base_dir"],
                "val_ratio": cfg["data"].get("val_ratio", 0.1),
                "test_ratio": cfg["data"].get("test_ratio", 0.1),
                "clients": cfg["data"]["datasets"],
            },
            "training": cfg["training"],
        },
        device=device,
        eval_transform=eval_transform,
        source_module=legacy_backbone_selection,
    )
    if test_loader is None:
        print("[WARN] No pooled test split was available for backbone selection.", flush=True)
        return

    criterion = nn.CrossEntropyLoss()
    summary_df = pd.read_csv(summary_path)
    test_rows = []

    for idx, row in summary_df.iterrows():
        model_name = row["model_name"]
        checkpoint_path = save_dir / f"{model_name}_best.pth"
        if not checkpoint_path.exists():
            print(f"[WARN] Missing checkpoint for {model_name}: {checkpoint_path}", flush=True)
            continue

        model = legacy_backbone_selection.build_model(
            model_name=model_name,
            num_classes=cfg["model"].get("num_classes", 5),
            pretrained=False,
        ).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=True)

        metrics = legacy_backbone_selection.evaluate(model, test_loader, criterion, device)
        summary_df.loc[idx, "test_loss"] = metrics["loss"]
        summary_df.loc[idx, "test_qwk"] = metrics["qwk"]
        summary_df.loc[idx, "test_accuracy"] = metrics["accuracy"]
        summary_df.loc[idx, "test_macro_f1"] = metrics["macro_f1"]
        summary_df.loc[idx, "test_weighted_f1"] = metrics["weighted_f1"]

        test_rows.append({
            "model_name": model_name,
            "test_loss": metrics["loss"],
            "test_qwk": metrics["qwk"],
            "test_accuracy": metrics["accuracy"],
            "test_macro_f1": metrics["macro_f1"],
            "test_weighted_f1": metrics["weighted_f1"],
        })

        pd.DataFrame(metrics["confusion_matrix"]).to_csv(
            save_dir / f"{model_name}_test_confusion_matrix.csv",
            index=False,
        )

        print(
            f"[Test] {model_name} | "
            f"QWK={metrics['qwk']:.4f} | "
            f"Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | "
            f"Weighted-F1={metrics['weighted_f1']:.4f} | "
            f"Loss={metrics['loss']:.4f}",
            flush=True,
        )

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    summary_df.to_csv(summary_path, index=False)
    if test_rows:
        pd.DataFrame(test_rows).sort_values(
            by=["test_qwk", "test_accuracy", "test_macro_f1"],
            ascending=[False, False, False],
        ).to_csv(save_dir / "backbone_selection_test_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-class DR backbone selection.")
    parser.add_argument(
        "--config",
        default="paper_experiments/configs/backbone_selection.yaml",
        help="YAML config path relative to the project root.",
    )
    args = parser.parse_args()

    legacy_backbone_selection.load_aptos_metadata = (
        lambda base_dir: data_splits.load_aptos_metadata_with_predefined_splits(
            base_dir,
            legacy_backbone_selection,
        )
    )
    legacy_backbone_selection.load_idrid_metadata = (
        lambda base_dir: data_splits.load_idrid_metadata_robust(
            base_dir,
            legacy_backbone_selection,
        )
    )
    legacy_backbone_selection.build_pooled_datasets = (
        lambda dataset_dfs, train_transform, val_transform, val_ratio=0.2, seed=42:
        data_splits.build_backbone_pooled_datasets(
            dataset_dfs=dataset_dfs,
            train_transform=train_transform,
            val_transform=val_transform,
            val_ratio=val_ratio,
            seed=seed,
            source_module=legacy_backbone_selection,
            test_ratio=_load_yaml(args.config)["data"].get("test_ratio", 0.1),
        )
    )

    sys.argv = [
        "scripts/backbone_selection.py",
        "--config",
        args.config,
    ]
    legacy_backbone_selection.run_backbone_selection()
    evaluate_backbone_checkpoints_on_test(_load_yaml(args.config))


if __name__ == "__main__":
    main()
