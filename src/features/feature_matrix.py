from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val", "test")
FEATURE_FAMILIES: tuple[str, ...] = ("handcrafted", "bovw", "transformer")

EXPECTED_COUNTS: dict[str, int] = {
    "train": 2944,
    "val": 736,
    "test": 3669,
}

EXPECTED_DIMS: dict[str, int] = {
    "handcrafted": 2100,
    "bovw": 100,
    "transformer": 768,
}


@dataclass(frozen=True)
class SplitFeatureBundle:
    split: str
    X: np.ndarray
    y: np.ndarray
    image_ids: np.ndarray
    slices: dict[str, tuple[int, int]]


def _load_single_family(
    family: str,
    split: str,
    features_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if split not in SPLITS:
        raise ValueError(f"Invalid split '{split}'. Expected one of {SPLITS}.")

    if family == "handcrafted":
        X_path = features_root / "handcrafted" / f"{split}_all.npy"
        ids_path = features_root / "handcrafted" / f"{split}_image_ids.npy"
        labels_path = features_root / "handcrafted" / f"{split}_labels.npy"
    elif family == "bovw":
        X_path = features_root / "bovw" / f"{split}_histograms.npy"
        ids_path = features_root / "bovw" / f"{split}_image_ids.npy"
        labels_path = features_root / "bovw" / f"{split}_labels.npy"
    elif family == "transformer":
        X_path = features_root / "transformer" / f"{split}_features.npy"
        ids_path = features_root / "transformer" / f"{split}_image_ids.npy"
        labels_path = features_root / "transformer" / f"{split}_labels.npy"
    else:
        raise ValueError(
            f"Unknown feature family '{family}'. Expected one of {FEATURE_FAMILIES}."
        )

    X = np.asarray(np.load(X_path), dtype=np.float32)
    raw_ids = np.load(ids_path, allow_pickle=True)
    image_ids = np.asarray([str(item).strip() for item in raw_ids], dtype=str)
    labels = np.asarray(np.load(labels_path), dtype=np.int64).reshape(-1)

    expected_n = EXPECTED_COUNTS[split]
    expected_d = EXPECTED_DIMS[family]

    if X.shape != (expected_n, expected_d):
        raise ValueError(
            f"[{family}/{split}] Expected X shape {(expected_n, expected_d)}, got {X.shape}."
        )
    if image_ids.shape != (expected_n,):
        raise ValueError(
            f"[{family}/{split}] Expected {expected_n} image_ids, got {image_ids.shape}."
        )
    if labels.shape != (expected_n,):
        raise ValueError(
            f"[{family}/{split}] Expected {expected_n} labels, got {labels.shape}."
        )
    if len(set(image_ids.tolist())) != expected_n:
        raise ValueError(f"[{family}/{split}] Duplicate image_ids detected.")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"[{family}/{split}] Non-finite values (NaN/Inf) found in X.")

    return X, labels, image_ids


def _align_to_reference(
    X: np.ndarray,
    labels: np.ndarray,
    image_ids: np.ndarray,
    ref_ids: np.ndarray,
    ref_labels: np.ndarray,
    family: str,
    split: str,
) -> np.ndarray:
    if np.array_equal(image_ids, ref_ids):
        if not np.array_equal(labels, ref_labels):
            raise ValueError(
                f"[{family}/{split}] Labels mismatch despite identical image_ids order."
            )
        return X

    if set(image_ids.tolist()) != set(ref_ids.tolist()):
        missing = set(ref_ids.tolist()) - set(image_ids.tolist())
        extra = set(image_ids.tolist()) - set(ref_ids.tolist())
        raise ValueError(
            f"[{family}/{split}] image_id set mismatch. Missing={len(missing)}, Extra={len(extra)}."
        )

    index_map = {img_id: idx for idx, img_id in enumerate(image_ids.tolist())}
    perm = np.asarray([index_map[img_id] for img_id in ref_ids.tolist()], dtype=np.int64)

    aligned_labels = labels[perm]
    if not np.array_equal(aligned_labels, ref_labels):
        raise ValueError(
            f"[{family}/{split}] Labels mismatch after aligning by image_id."
        )

    return X[perm]


def build_split_matrix(
    split: str,
    families: Sequence[str] = FEATURE_FAMILIES,
    features_root: str | Path = "features",
) -> SplitFeatureBundle:
    root = Path(features_root)
    if not families:
        raise ValueError("At least one feature family must be provided.")

    ref_family = families[0]
    X_ref, ref_labels, ref_ids = _load_single_family(ref_family, split, root)

    blocks: list[np.ndarray] = [X_ref]
    slices: dict[str, tuple[int, int]] = {ref_family: (0, X_ref.shape[1])}
    cursor = X_ref.shape[1]

    for family in families[1:]:
        X_fam, fam_labels, fam_ids = _load_single_family(family, split, root)
        X_aligned = _align_to_reference(
            X=X_fam,
            labels=fam_labels,
            image_ids=fam_ids,
            ref_ids=ref_ids,
            ref_labels=ref_labels,
            family=family,
            split=split,
        )
        blocks.append(X_aligned)
        slices[family] = (cursor, cursor + X_aligned.shape[1])
        cursor += X_aligned.shape[1]

    X_combined = np.hstack(blocks).astype(np.float32, copy=False)
    return SplitFeatureBundle(
        split=split,
        X=X_combined,
        y=ref_labels,
        image_ids=ref_ids,
        slices=slices,
    )


def export_combined_features(
    features_root: str | Path = "features",
    output_dir: str | Path = "features/combined",
) -> dict[str, dict]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {
        "families": list(FEATURE_FAMILIES),
        "total_dimensions": sum(EXPECTED_DIMS.values()),
        "slices": {},
        "splits": {},
    }

    for split in SPLITS:
        bundle = build_split_matrix(
            split=split, families=FEATURE_FAMILIES, features_root=features_root
        )
        np.save(out_path / f"{split}_all_features.npy", bundle.X)
        np.save(out_path / f"{split}_labels.npy", bundle.y)
        np.save(out_path / f"{split}_image_ids.npy", bundle.image_ids)

        if not summary["slices"]:
            summary["slices"] = {k: list(v) for k, v in bundle.slices.items()}

        summary["splits"][split] = {
            "num_samples": int(bundle.X.shape[0]),
            "num_features": int(bundle.X.shape[1]),
            "dtype": str(bundle.X.dtype),
            "num_classes": int(len(np.unique(bundle.y))),
        }

    with open(out_path / "combined_metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    meta = export_combined_features()
    print(json.dumps(meta, indent=2))
