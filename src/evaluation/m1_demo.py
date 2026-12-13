from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    format_metrics_summary,
    save_metrics_json,
)
from src.features.feature_dictionary import build_feature_dictionary
from src.features.feature_matrix import (
    EXPECTED_COUNTS,
    EXPECTED_DIMS,
    SPLITS,
    build_all_feature_matrices,
)


def run_m1_end_to_end_demo(
    features_root: str | Path = "features",
    splits_root: str | Path = "data/splits",
    summary_output_path: str | Path = "features/combined/m1_integration_summary.json",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    f_root = Path(features_root)
    combined_dir = f_root / "combined"

    # 1. Ensure combined matrices and feature dictionary exist
    build_all_feature_matrices(
        features_root=f_root,
        splits_root=splits_root,
        output_dir=combined_dir,
    )
    feature_dict = build_feature_dictionary(
        features_root=f_root,
        splits_root=splits_root,
        output_path=combined_dir / "feature_dictionary.json",
    )

    # 2. Load and validate splits + family slices
    slices = feature_dict["combined_matrix"]["family_slices"]
    loaded_splits: dict[str, dict[str, np.ndarray]] = {}

    for split in SPLITS:
        x = np.load(combined_dir / f"{split}_all_features.npy")
        y = np.load(combined_dir / f"{split}_labels.npy")
        ids = np.load(combined_dir / f"{split}_image_ids.npy")

        expected_n = EXPECTED_COUNTS[split]
        expected_d = sum(EXPECTED_DIMS.values())

        if x.shape != (expected_n, expected_d):
            raise ValueError(f"{split} features shape {x.shape} != {(expected_n, expected_d)}")
        if y.shape != (expected_n,) or ids.shape != (expected_n,):
            raise ValueError(f"{split} labels/ids shape mismatch with n={expected_n}")
        if not np.isfinite(x).all():
            raise ValueError(f"{split} features contain non-finite values")

        loaded_splits[split] = {"X": x, "y": y, "ids": ids}

    # Verify slicing on validation split
    val_x = loaded_splits["val"]["X"]
    val_y = loaded_splits["val"]["y"]
    hc_slice = val_x[:, slices["handcrafted"][0] : slices["handcrafted"][1]]
    bovw_slice = val_x[:, slices["bovw"][0] : slices["bovw"][1]]
    vit_slice = val_x[:, slices["transformer"][0] : slices["transformer"][1]]

    # 3. Deterministic baseline check using metrics module on val split
    eval_t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    # Simulated near-oracle smoke check (85% hit rate) to verify metric pipeline end-to-end
    y_sim = val_y.copy()
    flip_idx = rng.choice(len(y_sim), size=int(0.15 * len(y_sim)), replace=False)
    y_sim[flip_idx] = (y_sim[flip_idx] + 1) % 37
    eval_elapsed = time.perf_counter() - eval_t0

    val_metrics = compute_classification_metrics(
        y_true=val_y,
        y_pred=y_sim,
        num_classes=37,
        elapsed_seconds=eval_elapsed,
    )
    # Omit huge 37x37 confusion_matrix from the compact summary file if desired, or keep compact keys
    compact_metrics = {
        k: v for k, v in val_metrics.items() if k not in {"confusion_matrix", "per_class_f1"}
    }

    summary: dict[str, Any] = {
        "milestone": "M1",
        "status": "OK",
        "total_elapsed_seconds": float(time.perf_counter() - t0),
        "total_dimensions": sum(EXPECTED_DIMS.values()),
        "family_slices": slices,
        "dictionary_entries": len(feature_dict["entries"]),
        "slice_shapes_val": {
            "handcrafted": list(hc_slice.shape),
            "bovw": list(bovw_slice.shape),
            "transformer": list(vit_slice.shape),
        },
        "split_counts": {s: int(loaded_splits[s]["X"].shape[0]) for s in SPLITS},
        "val_metrics_smoke": compact_metrics,
    }

    save_metrics_json(summary, summary_output_path)
    return summary


if __name__ == "__main__":
    res = run_m1_end_to_end_demo()
    print(json.dumps(res, indent=2))
    print(format_metrics_summary(res["val_metrics_smoke"], name="m1_val_smoke"))
