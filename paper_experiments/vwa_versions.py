"""Paper entry point and definitions for VWA version experiments.

The underlying local training loop is reused from the legacy federated module,
but paper-facing algorithm names and outputs are kept as VWA:
    v1 -> vwa_v1
    v2 -> vwa_v2
    v3 -> vwa_v3

Example:
    python paper_experiments/vwa_versions.py --config paper_experiments/configs/vwa_versions.yaml --versions v1 v2 v3
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Mapping

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import federated_vga
from paper_experiments import data_splits


VWA_TO_ALGORITHM = {
    "v1": "vwa_v1",
    "v2": "vwa_v2",
    "v3": "vwa_v3",
}


def compute_vwa_score(metrics: Mapping[str, float], version: str, eps: float = 1e-8) -> float:
    """Return the unnormalized validation score for one client.

    Expected metric keys are `qwk`, `macro_f1`, and `accuracy`.
    """
    version = version.lower()
    qwk = float(metrics["qwk"])
    macro_f1 = float(metrics["macro_f1"])
    accuracy = float(metrics["accuracy"])

    version = version.replace("vwa_", "").replace("fedvga_", "")

    if version == "v1":
        score = qwk
    elif version == "v2":
        score = 0.7 * qwk + 0.3 * macro_f1
    elif version == "v3":
        score = 0.6 * qwk + 0.3 * macro_f1 + 0.1 * accuracy
    else:
        raise ValueError(f"Unsupported VWA version: {version}. Supported: {sorted(VWA_TO_ALGORITHM)}")

    return max(score, eps)


def compute_vwa_score_for_runner(metrics: Mapping[str, float], algorithm: str, eps: float = 1e-8) -> float:
    """Compatibility adapter for the reused federated training loop."""
    return compute_vwa_score(metrics, algorithm, eps=eps)


def normalize_vwa_weights(
    client_sizes: list[int],
    client_metrics: list[Mapping[str, float]],
    version: str,
) -> list[float]:
    """Compute normalized server aggregation weights for reporting or tests."""
    if len(client_sizes) != len(client_metrics):
        raise ValueError("client_sizes and client_metrics must have the same length.")

    raw_weights = [
        size * compute_vwa_score(metrics, version)
        for size, metrics in zip(client_sizes, client_metrics)
    ]
    total = sum(raw_weights)
    if total <= 0:
        raise ValueError("Total VWA aggregation weight must be positive.")

    return [w / total for w in raw_weights]


def load_yaml(config: str) -> dict:
    config_path = PROJECT_ROOT / config
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"Using config: {config_path}", flush=True)
    return cfg


def rewrite_vwa_output_columns(save_dir: Path, method: str) -> None:
    """Rename legacy internal columns in CSV outputs to paper-facing VWA names."""
    client_history = save_dir / f"{method}_client_local_history.csv"
    if not client_history.exists():
        return

    df = pd.read_csv(client_history)
    rename_map = {}
    if "fedvga_score" in df.columns:
        rename_map["fedvga_score"] = "vwa_score"
    if rename_map:
        df = df.rename(columns=rename_map)
        df.to_csv(client_history, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paper VWA version experiments.")
    parser.add_argument(
        "--config",
        default="paper_experiments/configs/vwa_versions.yaml",
        help="YAML config path relative to the project root.",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        default=None,
        help="VWA versions to run: v1 v2 v3.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    versions = args.versions or cfg.get("run_versions", ["v1", "v2", "v3"])

    federated_vga.load_aptos_metadata = (
        lambda base_dir: data_splits.load_aptos_metadata_with_predefined_splits(
            base_dir,
            federated_vga,
        )
    )
    federated_vga.load_dataset_by_type = (
        lambda ds_type, base_data_dir: data_splits.load_dataset_by_type(
            ds_type,
            base_data_dir,
            federated_vga,
        )
    )
    federated_vga.build_seen_unseen_loaders = (
        lambda cfg, device, train_transform, eval_transform:
        data_splits.build_vwa_seen_unseen_loaders(
            cfg=cfg,
            device=device,
            train_transform=train_transform,
            eval_transform=eval_transform,
            source_module=federated_vga,
        )
    )
    federated_vga.compute_fedvga_score = compute_vwa_score_for_runner

    for version in versions:
        key = version.lower()
        if key not in VWA_TO_ALGORITHM:
            raise ValueError(f"Unsupported VWA version: {version}. Supported: {sorted(VWA_TO_ALGORITHM)}")

        algorithm = VWA_TO_ALGORITHM[key]

        print("\n" + "=" * 80, flush=True)
        print(f"Starting paper VWA experiment: {key} ({algorithm})", flush=True)
        print("=" * 80, flush=True)

        cfg_for_run = copy.deepcopy(cfg)
        cfg_for_run.setdefault("federated", {})["algorithm"] = algorithm
        federated_vga.run_fedvga(cfg_for_run, PROJECT_ROOT, algorithm)
        rewrite_vwa_output_columns(PROJECT_ROOT / Path(cfg_for_run["save_dir"]) / algorithm, algorithm)

        print("\n" + "=" * 80, flush=True)
        print(f"Finished paper VWA experiment: {key} ({algorithm})", flush=True)
        print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
