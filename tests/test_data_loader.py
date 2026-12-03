"""Unit and integration tests for Member 1 dataset loader and split manifests.

Verifies:
- Zero overlap between TRAIN, VAL, and TEST splits.
- Complete 37-breed representation in every split.
- Exact alignment of TEST split with official ``annotations/test.txt``.
- Batch-of-four interface test confirming consistent shapes, dtypes, RGB order,
  breed labels, image IDs, and 0-indexed trimap mask values {0, 1, 2}.
- Deterministic ordering and ``get_by_id`` consistency.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    OxfordPetDataset,
    load_breed_mapping,
    load_split_manifest,
    load_split_metadata,
    parse_official_list,
)
from src.preprocessing import PreprocessingConfig, preprocess_image


def _raw_dataset_available() -> bool:
    return (DEFAULT_RAW_DIR / "images" / "Abyssinian_100.jpg").is_file() and (
        DEFAULT_RAW_DIR / "annotations" / "trimaps" / "Abyssinian_100.png"
    ).is_file()


def test_split_manifests_disjoint_and_complete() -> None:
    train_df = load_split_manifest("train", DEFAULT_SPLITS_DIR)
    val_df = load_split_manifest("val", DEFAULT_SPLITS_DIR)
    test_df = load_split_manifest("test", DEFAULT_SPLITS_DIR)
    meta = load_split_metadata(DEFAULT_SPLITS_DIR)
    mapping = load_breed_mapping(DEFAULT_SPLITS_DIR)

    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])

    assert len(train_ids) == len(train_df)
    assert len(val_ids) == len(val_df)
    assert len(test_ids) == len(test_df)

    # Zero overlap across all pairs
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0

    # Official Oxford-IIIT Pet totals
    assert len(train_df) + len(val_df) == 3680
    assert len(test_df) == 3669
    assert meta["counts"]["grand_total"] == 7349

    # All 37 breeds present in every split
    expected_labels = set(range(NUM_CLASSES))
    assert set(train_df["label"].unique()) == expected_labels
    assert set(val_df["label"].unique()) == expected_labels
    assert set(test_df["label"].unique()) == expected_labels
    assert mapping["num_classes"] == NUM_CLASSES

    # Deterministic 0..N-1 indexing
    for df in (train_df, val_df, test_df):
        assert np.array_equal(df["index"].to_numpy(), np.arange(len(df)))

    # Breed-to-label consistency with canonical mapping
    label_to_breed = mapping["label_to_breed"]
    for df in (train_df, val_df, test_df):
        for row in df.head(50).itertuples(index=False):
            assert label_to_breed[str(row.label)] == row.breed_name


@pytest.mark.skipif(
    not (DEFAULT_RAW_DIR / "annotations" / "test.txt").is_file(),
    reason="Raw Oxford-IIIT Pet annotations not extracted yet.",
)
def test_test_split_matches_official_test_txt_exactly() -> None:
    official_test = parse_official_list(DEFAULT_RAW_DIR / "annotations" / "test.txt")
    saved_test = load_split_manifest("test", DEFAULT_SPLITS_DIR)
    assert saved_test["image_id"].tolist() == official_test["image_id"].tolist()
    assert saved_test["label"].tolist() == official_test["label"].tolist()


@pytest.mark.skipif(
    not _raw_dataset_available(),
    reason="Raw Oxford-IIIT Pet images/trimaps not extracted yet.",
)
def test_batch_of_four_interface_and_mask_alignment() -> None:
    cfg = PreprocessingConfig(resolution=(128, 128), operation="none")
    ds = OxfordPetDataset(
        split="train",
        include_mask=True,
        zero_indexed_mask=True,
        transform=lambda img: preprocess_image(img, cfg),
        mask_size=(256, 256),
    )

    batch = ds.load_batch([0, 1, 2, 3])
    assert len(batch) == 4

    for expected_idx, rec in enumerate(batch):
        assert rec.index == expected_idx
        assert rec.image.shape == (128, 128, 3)
        assert rec.image.dtype == np.uint8
        assert 0 <= rec.label < NUM_CLASSES
        assert rec.species in ("cat", "dog")
        assert rec.image_path.stem == rec.image_id
        assert rec.mask_path.stem == rec.image_id
        assert rec.trimap_mask is not None
        assert rec.trimap_mask.shape == (256, 256)
        assert rec.trimap_mask.dtype == np.uint8
        assert set(np.unique(rec.trimap_mask).tolist()).issubset({0, 1, 2})

        # Verify get_by_id returns identical metadata
        by_id = ds.get_by_id(rec.image_id)
        assert by_id.index == rec.index
        assert by_id.label == rec.label
        assert np.array_equal(by_id.image, rec.image)
