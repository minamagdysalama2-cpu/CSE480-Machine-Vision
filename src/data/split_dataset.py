"""Create and persist the single official TRAIN / VAL / TEST split for the team.

Rules enforced:
- Uses the official Oxford-IIIT Pet ``annotations/trainval.txt`` and
  ``annotations/test.txt`` files.
- Splits official ``trainval`` into breed-stratified ``TRAIN`` (80%) and
  ``VAL`` (20%) with a fixed random seed (default ``42``).
- Keeps the official ``test.txt`` 100% untouched as ``TEST`` (preserving its
  exact official ordering).
- Verifies zero overlap across splits, complete 37-breed coverage in every
  split, and existence of all image and trimap mask files on disk.
- Writes deterministic manifests (``train.csv``, ``val.csv``, ``test.csv``,
  ``train_ids.txt``, ``val_ids.txt``, ``test_ids.txt``), ``breed_mapping.json``,
  and ``split_metadata.json`` under ``data/splits/``.

CLI usage:
    python -m src.data.split_dataset
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.dataset_loader import (
    DATASET_NAME,
    DEFAULT_RAW_DIR,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SPLITS_DIR,
    DEFAULT_VAL_RATIO,
    IMAGE_CHANNEL_ORDER,
    IMAGE_DEFAULT_DTYPE,
    IMAGE_VALUE_RANGE,
    NUM_CLASSES,
    RAW_TRIMAP_TO_NAME,
    SPECIES_ID_TO_NAME,
    TRIMAP_CLASS_NAMES,
    TRIMAP_ID_TO_NAME,
    TRIMAP_NAME_TO_ID,
)


def parse_official_list(list_path: str | Path) -> pd.DataFrame:
    """Parse an official Oxford-IIIT Pet annotation list (``trainval.txt`` or ``test.txt``)."""
    path = Path(list_path)
    if not path.is_file():
        raise FileNotFoundError(f"Official annotation file not found: {path}")

    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed annotation line in {path}: {line!r}")
        image_id = parts[0]
        official_class_id = int(parts[1])  # 1..37
        species_id = int(parts[2])  # 1=cat, 2=dog
        breed_name = image_id.rsplit("_", 1)[0]
        label = official_class_id - 1  # 0..36

        if not (0 <= label < NUM_CLASSES):
            raise ValueError(f"Class ID out of range in {path}: {line!r}")
        if species_id not in SPECIES_ID_TO_NAME:
            raise ValueError(f"Species ID out of range in {path}: {line!r}")

        rows.append(
            {
                "image_id": image_id,
                "breed_name": breed_name,
                "label": label,
                "species": SPECIES_ID_TO_NAME[species_id],
                "image_relpath": f"images/{image_id}.jpg",
                "mask_relpath": f"annotations/trimaps/{image_id}.png",
            }
        )

    return pd.DataFrame(rows)


def _verify_files_exist(df: pd.DataFrame, raw_dir: Path, split_name: str) -> None:
    missing_imgs: list[str] = []
    missing_masks: list[str] = []
    for row in df.itertuples(index=False):
        if not (raw_dir / row.image_relpath).is_file():
            missing_imgs.append(row.image_relpath)
        if not (raw_dir / row.mask_relpath).is_file():
            missing_masks.append(row.mask_relpath)
    if missing_imgs or missing_masks:
        raise FileNotFoundError(
            f"Split '{split_name}' has missing files in {raw_dir}: "
            f"{len(missing_imgs)} missing images (e.g. {missing_imgs[:3]}), "
            f"{len(missing_masks)} missing masks (e.g. {missing_masks[:3]})."
        )


def _finalize_manifest(df: pd.DataFrame) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    out.insert(0, "index", np.arange(len(out), dtype=np.int64))
    return out


def create_and_save_splits(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Build breed-stratified TRAIN/VAL from official trainval and keep official TEST.

    Preserves the relative ordering of the official annotation files within each
    split so index-based references remain deterministic across all team members.
    """
    raw_root = Path(raw_dir)
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainval_df = parse_official_list(raw_root / "annotations" / "trainval.txt")
    test_df = parse_official_list(raw_root / "annotations" / "test.txt")

    # Verify official trainval/test disjointness
    official_overlap = set(trainval_df["image_id"]) & set(test_df["image_id"])
    if official_overlap:
        raise ValueError(
            f"Official trainval and test overlap on {len(official_overlap)} IDs."
        )

    # Verify canonical 1-to-1 breed_name <-> label mapping across all 37 breeds
    combined_df = pd.concat([trainval_df, test_df], ignore_index=True)
    label_to_breeds = (
        combined_df.groupby("label")["breed_name"].unique().to_dict()
    )
    if len(label_to_breeds) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(label_to_breeds)}."
        )
    label_to_breed: dict[str, str] = {}
    breed_to_label: dict[str, int] = {}
    label_to_species: dict[str, str] = {}
    for label_int in range(NUM_CLASSES):
        breeds = label_to_breeds[label_int]
        if len(breeds) != 1:
            raise ValueError(f"Label {label_int} maps to multiple breeds: {breeds}")
        breed = str(breeds[0])
        species = str(
            combined_df.loc[combined_df["label"] == label_int, "species"].iloc[0]
        )
        label_to_breed[str(label_int)] = breed
        breed_to_label[breed] = label_int
        label_to_species[str(label_int)] = species

    # Stratified TRAIN / VAL split on official trainval ONLY
    indices = np.arange(len(trainval_df))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=seed,
        stratify=trainval_df["label"].to_numpy(),
    )
    # Sort indices to keep exact relative ordering from official trainval.txt
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    train_df = _finalize_manifest(trainval_df.iloc[train_idx])
    val_df = _finalize_manifest(trainval_df.iloc[val_idx])
    test_df = _finalize_manifest(test_df)

    # Strict integrity checks
    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])
    assert len(train_ids & val_ids) == 0, "TRAIN and VAL overlap!"
    assert len(train_ids & test_ids) == 0, "TRAIN and TEST overlap!"
    assert len(val_ids & test_ids) == 0, "VAL and TEST overlap!"
    assert len(train_df) + len(val_df) == len(trainval_df)
    assert set(train_df["label"].unique()) == set(range(NUM_CLASSES))
    assert set(val_df["label"].unique()) == set(range(NUM_CLASSES))
    assert set(test_df["label"].unique()) == set(range(NUM_CLASSES))

    if verify_files:
        _verify_files_exist(train_df, raw_root, "train")
        _verify_files_exist(val_df, raw_root, "val")
        _verify_files_exist(test_df, raw_root, "test")

    # Save CSV manifests and plain ID index lists
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        df.to_csv(out_dir / f"{name}.csv", index=False)
        (out_dir / f"{name}_ids.txt").write_text(
            "\n".join(df["image_id"].astype(str).tolist()) + "\n",
            encoding="utf-8",
        )

    # Save canonical breed & mask conventions JSON
    breed_mapping = {
        "dataset": DATASET_NAME,
        "num_classes": NUM_CLASSES,
        "image_conventions": {
            "channel_order": IMAGE_CHANNEL_ORDER,
            "default_dtype": IMAGE_DEFAULT_DTYPE,
            "value_range": list(IMAGE_VALUE_RANGE),
            "image_id_format": "<Breed_Name>_<number> (stem without extension)",
        },
        "label_to_breed": label_to_breed,
        "breed_to_label": breed_to_label,
        "label_to_species": label_to_species,
        "trimap_mask": {
            "raw_values": {str(k): v for k, v in RAW_TRIMAP_TO_NAME.items()},
            "zero_indexed_values": {str(k): v for k, v in TRIMAP_ID_TO_NAME.items()},
            "class_names": list(TRIMAP_CLASS_NAMES),
            "name_to_id": TRIMAP_NAME_TO_ID,
            "conversion_rule": "zero_indexed_mask = raw_mask - 1",
        },
    }
    (out_dir / "breed_mapping.json").write_text(
        json.dumps(breed_mapping, indent=2), encoding="utf-8"
    )

    # Compute per-breed counts for metadata and auditability
    per_breed_counts: dict[str, dict[str, int]] = {}
    tr_cnt = Counter(train_df["breed_name"])
    va_cnt = Counter(val_df["breed_name"])
    te_cnt = Counter(test_df["breed_name"])
    for label_int in range(NUM_CLASSES):
        breed = label_to_breed[str(label_int)]
        per_breed_counts[breed] = {
            "label": label_int,
            "train": int(tr_cnt[breed]),
            "val": int(va_cnt[breed]),
            "test": int(te_cnt[breed]),
            "total": int(tr_cnt[breed] + va_cnt[breed] + te_cnt[breed]),
        }

    metadata = {
        "dataset": DATASET_NAME,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": int(seed),
        "val_ratio_of_trainval": float(val_ratio),
        "stratification_method": "sklearn.model_selection.train_test_split(stratify=breed_label) on official trainval.txt",
        "ordering_policy": "Preserves exact relative row order from official annotations/trainval.txt and annotations/test.txt",
        "test_set_policy": "Official annotations/test.txt kept 100% untouched as TEST",
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "trainval_total": int(len(trainval_df)),
            "grand_total": int(len(train_df) + len(val_df) + len(test_df)),
        },
        "num_classes": NUM_CLASSES,
        "overlap_checks": {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
        },
        "files_verified_on_disk": bool(verify_files),
        "per_breed_counts": per_breed_counts,
    }
    (out_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate official stratified TRAIN/VAL/TEST split manifests for Oxford-IIIT Pet."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Skip verifying every raw image/mask file exists on disk.",
    )
    args = parser.parse_args()

    meta = create_and_save_splits(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        verify_files=not args.skip_file_check,
    )
    counts = meta["counts"]
    print(
        f"Saved official splits to {args.splits_dir}: "
        f"TRAIN={counts['train']}, VAL={counts['val']}, TEST={counts['test']} "
        f"(total={counts['grand_total']}, classes={meta['num_classes']}, seed={meta['random_seed']})."
    )


if __name__ == "__main__":
    main()
