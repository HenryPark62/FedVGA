"""Dataset split overrides for paper experiments.

The legacy scripts split every dataset with `train_test_split`. For the paper
experiments, APTOS is special because it already has separate train, validation,
and test CSV/image folders. This module keeps those official/local splits from
being mixed back into training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, DataLoader


def _load_aptos_split(base_dir: Path, csv_name: str, image_dir_name: str, split: str, source_module) -> pd.DataFrame:
    aptos_dir = base_dir / "APTOS"
    csv_path = aptos_dir / csv_name
    image_dir = aptos_dir / image_dir_name

    if not csv_path.exists():
        raise FileNotFoundError(f"APTOS {split} CSV not found: {csv_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"APTOS {split} image folder not found: {image_dir}")

    df = pd.read_csv(csv_path)
    image_col = source_module.infer_image_col(df, ["id_code", "image", "image_id", "img", "filename"])
    label_col = source_module.infer_label_col(df, ["diagnosis", "label", "level", "grade"])

    df = df[[image_col, label_col]].copy()
    df.columns = ["image_id", "dr_grade"]
    df["dataset"] = "APTOS"
    df["split"] = split
    df["image_path"] = df["image_id"].apply(lambda x: source_module.build_image_path(image_dir, x))
    df = source_module.filter_five_class(df, "dr_grade")
    return df[["image_path", "dr_grade", "label", "dataset", "split"]]


def load_aptos_metadata_with_predefined_splits(base_dir: Path, source_module) -> pd.DataFrame:
    frames = [
        _load_aptos_split(base_dir, "train_1.csv", "train_images", "train", source_module),
        _load_aptos_split(base_dir, "valid.csv", "val_images", "val", source_module),
    ]

    test_csv = base_dir / "APTOS" / "test.csv"
    test_images = base_dir / "APTOS" / "test_images"
    if test_csv.exists() and test_images.exists():
        frames.append(_load_aptos_split(base_dir, "test.csv", "test_images", "test", source_module))

    return pd.concat(frames, axis=0, ignore_index=True)


def load_idrid_metadata_robust(base_dir: Path, source_module) -> pd.DataFrame:
    idrid_dir = base_dir / "IDRiD"
    csv_path = idrid_dir / "idrid_labels.csv"
    image_dir = idrid_dir / "Imagenes"

    if not csv_path.exists():
        raise FileNotFoundError(f"IDRiD label CSV not found: {csv_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"IDRiD image folder not found: {image_dir}")

    df = pd.read_csv(csv_path)
    image_col = source_module.infer_image_col(
        df,
        ["id_code", "image", "image_id", "img", "filename", "file", "Image name", "Image"],
    )
    label_col = source_module.infer_label_col(
        df,
        ["diagnosis", "label", "grade", "level", "dr_grade", "Retinopathy grade", "Grade"],
    )

    df = df[[image_col, label_col]].copy()
    df.columns = ["image_id", "dr_grade"]
    df["dataset"] = "IDRiD"
    df["image_path"] = df["image_id"].apply(lambda x: source_module.build_image_path(image_dir, x))
    df = source_module.filter_five_class(df, "dr_grade")
    return df[["image_path", "dr_grade", "label", "dataset"]]


def split_df_respecting_predefined_splits(
    df: pd.DataFrame,
    val_ratio: float,
    seed: int,
    test_ratio: float = 0.1,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    if "split" in df.columns:
        train_df = df[df["split"] == "train"].copy()
        val_df = df[df["split"] == "val"].copy()
        test_df = df[df["split"] == "test"].copy()

        if train_df.empty or val_df.empty:
            raise ValueError("Predefined split dataset must contain non-empty train and val rows.")

        return (
            train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True) if not test_df.empty else None,
        )

    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError(f"test_ratio must be between 0 and 1, got {test_ratio}")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError(
            f"val_ratio + test_ratio must be less than 1, got {val_ratio + test_ratio}"
        )

    if test_ratio > 0:
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_ratio,
            random_state=seed,
            stratify=df["label"],
        )
        adjusted_val_ratio = val_ratio / (1.0 - test_ratio)
    else:
        train_val_df = df
        test_df = None
        adjusted_val_ratio = val_ratio

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_ratio,
        random_state=seed,
        stratify=train_val_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True) if test_df is not None else None,
    )


def load_dataset_by_type(ds_type: str, base_data_dir: Path, source_module) -> pd.DataFrame:
    ds_type = ds_type.lower()
    if ds_type == "aptos":
        return load_aptos_metadata_with_predefined_splits(base_data_dir, source_module)
    if ds_type == "ddr":
        return source_module.load_ddr_metadata(base_data_dir)
    if ds_type == "messidor2":
        return source_module.load_messidor2_metadata(base_data_dir)
    if ds_type == "idrid":
        return load_idrid_metadata_robust(base_data_dir, source_module)
    raise ValueError(f"Unsupported dataset type: {ds_type}")


def build_backbone_pooled_datasets(
    dataset_dfs,
    train_transform,
    val_transform,
    val_ratio=0.2,
    seed=42,
    source_module=None,
    test_ratio=0.1,
):
    train_sets = []
    val_sets = []

    for df in dataset_dfs:
        dataset_name = df["dataset"].iloc[0]
        train_df, val_df, test_df = split_df_respecting_predefined_splits(
            df,
            val_ratio,
            seed,
            test_ratio=test_ratio,
        )

        print(f"\n[{dataset_name}]", flush=True)
        print(f"total: {len(df)}", flush=True)
        print(f"train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df) if test_df is not None else 0}", flush=True)
        print("train label counts:", flush=True)
        print(train_df["label"].value_counts().sort_index(), flush=True)
        print("val label counts:", flush=True)
        print(val_df["label"].value_counts().sort_index(), flush=True)
        if test_df is not None:
            print("test label counts, held out from train/val:", flush=True)
            print(test_df["label"].value_counts().sort_index(), flush=True)

        train_sets.append(source_module.ImagePathDataset(train_df, transform=train_transform))
        val_sets.append(source_module.ImagePathDataset(val_df, transform=val_transform))

    return ConcatDataset(train_sets), ConcatDataset(val_sets)


def build_seen_unseen_loaders(
    cfg: Dict,
    device: str,
    train_transform,
    eval_transform,
    source_module,
):
    base_data_dir = Path(cfg["data"]["base_dir"])
    val_ratio = cfg["data"].get("val_ratio", 0.2)
    test_ratio = cfg["data"].get("test_ratio", 0.1)
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]

    clients_cfg = [c for c in cfg["data"]["clients"] if c["enabled"]]
    if len(clients_cfg) == 0:
        raise ValueError("No enabled seen clients found in config.")

    client_entries = []
    pooled_train_sets = []
    pooled_val_sets = []

    print("\n===== Loading seen client datasets =====", flush=True)
    for client in clients_cfg:
        client_type = client["type"].lower()
        client_name = client["name"]

        df = load_dataset_by_type(client_type, base_data_dir, source_module)
        train_df, val_df, test_df = split_df_respecting_predefined_splits(
            df,
            val_ratio=val_ratio,
            seed=cfg["seed"],
            test_ratio=test_ratio,
        )

        print(f"\n[{client_name}]", flush=True)
        print(f"train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df) if test_df is not None else 0}", flush=True)
        print("train label counts:", flush=True)
        print(train_df["label"].value_counts().sort_index(), flush=True)
        print("val label counts:", flush=True)
        print(val_df["label"].value_counts().sort_index(), flush=True)
        if test_df is not None:
            print("test label counts, held out from train/val:", flush=True)
            print(test_df["label"].value_counts().sort_index(), flush=True)

        train_ds = source_module.ImagePathDataset(train_df, transform=train_transform)
        val_ds = source_module.ImagePathDataset(val_df, transform=eval_transform)

        pooled_train_sets.append(train_ds)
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

    pooled_train_loader = DataLoader(
        ConcatDataset(pooled_train_sets),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    pooled_val_loader = DataLoader(
        ConcatDataset(pooled_val_sets),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    unseen_loader = None
    unseen_name = None
    unseen_cfg = cfg["data"].get("unseen_client", None)
    if unseen_cfg is not None and unseen_cfg.get("enabled", False):
        unseen_type = unseen_cfg["type"].lower()
        unseen_name = unseen_cfg["name"]
        unseen_df = load_dataset_by_type(unseen_type, base_data_dir, source_module)
        if "split" in unseen_df.columns:
            unseen_df = unseen_df[unseen_df["split"] == "test"].copy()
            if unseen_df.empty:
                raise ValueError(f"Unseen client {unseen_name} has predefined splits but no test rows.")

        print(f"\n===== Loading unseen client: {unseen_name} =====", flush=True)
        print(f"total: {len(unseen_df)}", flush=True)
        print(unseen_df["label"].value_counts().sort_index(), flush=True)

        unseen_ds = source_module.ImagePathDataset(unseen_df, transform=eval_transform)
        unseen_loader = DataLoader(
            unseen_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
            persistent_workers=(num_workers > 0),
        )

    return client_entries, pooled_train_loader, pooled_val_loader, unseen_loader, unseen_name


def build_pooled_test_loader(
    cfg: Dict,
    device: str,
    eval_transform,
    source_module,
):
    base_data_dir = Path(cfg["data"]["base_dir"])
    val_ratio = cfg["data"].get("val_ratio", 0.2)
    test_ratio = cfg["data"].get("test_ratio", 0.1)
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]

    test_sets = []
    clients_cfg = [c for c in cfg["data"]["clients"] if c["enabled"]]

    for client in clients_cfg:
        df = load_dataset_by_type(client["type"].lower(), base_data_dir, source_module)
        _, _, test_df = split_df_respecting_predefined_splits(
            df,
            val_ratio=val_ratio,
            seed=cfg["seed"],
            test_ratio=test_ratio,
        )
        if test_df is not None and not test_df.empty:
            test_sets.append(source_module.ImagePathDataset(test_df, transform=eval_transform))

    if not test_sets:
        return None

    return DataLoader(
        ConcatDataset(test_sets),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def build_client_test_loaders(
    cfg: Dict,
    device: str,
    eval_transform,
    source_module,
):
    base_data_dir = Path(cfg["data"]["base_dir"])
    val_ratio = cfg["data"].get("val_ratio", 0.1)
    test_ratio = cfg["data"].get("test_ratio", 0.1)
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]

    client_loaders = []
    clients_cfg = [c for c in cfg["data"]["clients"] if c["enabled"]]

    for client in clients_cfg:
        df = load_dataset_by_type(client["type"].lower(), base_data_dir, source_module)
        _, _, test_df = split_df_respecting_predefined_splits(
            df,
            val_ratio=val_ratio,
            seed=cfg["seed"],
            test_ratio=test_ratio,
        )
        if test_df is None or test_df.empty:
            continue

        test_ds = source_module.ImagePathDataset(test_df, transform=eval_transform)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        client_loaders.append({
            "name": client["name"],
            "type": client["type"],
            "n_test": len(test_ds),
            "loader": test_loader,
        })

    return client_loaders


def build_vwa_seen_unseen_loaders(
    cfg: Dict,
    device: str,
    train_transform,
    eval_transform,
    source_module,
):
    client_entries, _, pooled_val_loader, unseen_loader, unseen_name = build_seen_unseen_loaders(
        cfg=cfg,
        device=device,
        train_transform=train_transform,
        eval_transform=eval_transform,
        source_module=source_module,
    )
    return client_entries, pooled_val_loader, unseen_loader, unseen_name
