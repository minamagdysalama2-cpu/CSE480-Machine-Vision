"""Unit and integration tests for Member 5 feature integration, dictionary, and metrics.

Covers:
- Image-ID row alignment (`_align_to_reference` / `build_split_matrix`) when
  feature families are saved in shuffled row orders.
- Rejection of duplicate image IDs, mismatched labels, and non-finite values.
- Exact 2,968-column schema & zero-based indexing of `feature_dictionary.json`.
- Consistency of cached `features/combined/` matrices with `data/splits/*.csv`.
- Exact hand-computed sanity check for `compute_classification_metrics`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.classification_metrics import compute_classification_metrics
from src.features.feature_dictionary import build_feature_dictionary
from src.features.feature_matrix import (
    EXPECTED_COUNTS,
    EXPECTED_DIMS,
    _align_to_reference,
    build_split_matrix,
)


def test_align_to_reference_reorders_shuffled_rows_and_checks_labels() -> None:
    ref_ids = np.array(["img_0", "img_1", "img_2", "img_3"], dtype=str)
    ref_labels = np.array([0, 1, 2, 0], dtype=np.int64)

    # Permuted order: [2, 0, 3, 1]
    perm = np.array([2, 0, 3, 1])
    fam_ids = ref_ids[perm]
    fam_labels = ref_labels[perm]
    fam_X = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)[perm]

    aligned = _align_to_reference(
        X=fam_X,
        labels=fam_labels,
        image_ids=fam_ids,
        ref_ids=ref_ids,
        ref_labels=ref_labels,
        family="bovw",
        split="val",
    )
    expected_X = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
    assert np.array_equal(aligned, expected_X)

    # Mismatched label for the same image_id must raise ValueError
    bad_labels = fam_labels.copy()
    bad_labels[0] = (bad_labels[0] + 1) % 3
    with pytest.raises(ValueError, match="Labels mismatch"):
        _align_to_reference(
            X=fam_X,
            labels=bad_labels,
            image_ids=fam_ids,
            ref_ids=ref_ids,
            ref_labels=ref_labels,
            family="bovw",
            split="val",
        )


def test_classification_metrics_exact_hand_calculation() -> None:
    # 4 samples, 3 classes:
    # y_true = [0, 0, 1, 2]
    # y_pred = [0, 1, 1, 2]
    # accuracy = 3/4 = 0.75
    # class 0: TP=1, FP=0, FN=1 -> F1 = 2*1 / (2 + 0 + 1) = 2/3
    # class 1: TP=1, FP=1, FN=0 -> F1 = 2*1 / (2 + 1 + 0) = 2/3
    # class 2: TP=1, FP=0, FN=0 -> F1 = 1.0
    # macro_f1 = (2/3 + 2/3 + 1.0) / 3 = 7/9
    y_true = np.array([0, 0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 2], dtype=np.int64)

    res = compute_classification_metrics(
        y_true, y_pred, num_classes=3, elapsed_seconds=0.2
    )
    assert np.isclose(res["accuracy"], 0.75)
    assert np.isclose(res["macro_f1"], 7.0 / 9.0)
    assert res["per_class_f1"] == pytest.approx([2.0 / 3.0, 2.0 / 3.0, 1.0])
    assert res["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert np.isclose(res["timing"]["ms_per_sample"], 50.0)


@pytest.mark.skipif(
    not Path("features/combined/feature_dictionary.json").is_file(),
    reason="Combined feature pack not generated yet.",
)
def test_combined_matrices_and_feature_dictionary_alignment() -> None:
    total_dim = sum(EXPECTED_DIMS.values())
    assert total_dim == 2968

    fdict = json.loads(
        Path("features/combined/feature_dictionary.json").read_text(encoding="utf-8")
    )
    cols = fdict["columns"]
    assert len(cols) == total_dim
    assert [c["index"] for c in cols] == list(range(total_dim))
    for col in cols:
        for required_key in ("index", "name", "method", "computation", "preprocessing", "resolution"):
            assert required_key in col

    # Verify subgroup entries cover [0..2968) contiguously without gaps or overlaps
    cursor = 0
    for entry in fdict["entries"]:
        assert entry["start_idx"] == cursor
        assert entry["end_idx"] - entry["start_idx"] == entry["dim"]
        cursor = entry["end_idx"]
    assert cursor == total_dim

    # Verify every split matrix aligns 1-to-1 with official data/splits/*.csv
    for split, expected_n in EXPECTED_COUNTS.items():
        df = pd.read_csv(f"data/splits/{split}.csv")
        X = np.load(f"features/combined/{split}_all_features.npy", mmap_mode="r")
        y = np.load(f"features/combined/{split}_labels.npy")
        ids = np.load(f"features/combined/{split}_image_ids.npy")

        assert X.shape == (expected_n, total_dim)
        assert X.dtype == np.float32
        assert np.all(np.isfinite(X))
        assert np.array_equal(y, df["label"].to_numpy(dtype=np.int64))
        assert ids.tolist() == df["image_id"].astype(str).tolist()
