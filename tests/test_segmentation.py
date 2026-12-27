"""Unit and integration tests for Member 5 instance segmentation and combined feature alignment.

Covers all checks specified in the Member 5 Repository Guide (Section 3):
  1. Trimap-to-instance binary pet mask conversion (`include_border=True` and `False`)
     and matched semantic-to-foreground mask mapping (`{0: pet, 1: bg, 2: border}`).
  2. Tight bounding-box (`xyxy`) derivation, positive width/height validity, and empty-mask safety.
  3. `PetInstanceDataset` tensor shapes, dtypes, mask dimensions, horizontal flip geometric
     consistency, and real Oxford-IIIT Pet split integration.
  4. `build_pet_mask_rcnn` 2-class predictor heads, backbone stage freezing, finite training
     multi-task losses, and eval prediction output structure (`boxes`, `labels`, `scores`, `masks`).
  5. COCO Box/Mask AP dictionary extraction and binary IoU/Dice hand-calculated sanity checks.
  6. Row and label alignment integration test across `features/combined/` and `data/splits/*.csv`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from src.evaluation.segmentation_metrics import (
    compute_binary_segmentation_metrics,
    summarize_paired_iou_series,
)
from src.segmentation.instance.dataset import (
    DEFAULT_IMAGES_DIR,
    DEFAULT_TRIMAPS_DIR,
    PetInstanceDataset,
    collate_instance_batch,
    mask_to_box_xyxy,
    semantic_pred_to_pet_mask,
    trimap_to_pet_mask,
)
from src.segmentation.instance.model import (
    NUM_INSTANCE_CLASSES,
    build_pet_mask_rcnn,
    get_instance_model_summary,
)
from src.segmentation.instance.predict import (
    _extract_ap_dict,
    binary_iou_and_dice,
    predict_instance_image,
)


def test_trimap_and_semantic_foreground_conversion_consistency() -> None:
    # Raw Oxford-IIIT Pet trimap: 1=pet, 2=background, 3=border
    raw_trimap = np.array(
        [
            [2, 2, 2, 2],
            [2, 3, 3, 2],
            [2, 3, 1, 2],
            [2, 2, 2, 2],
        ],
        dtype=np.uint8,
    )
    # Corresponding Member 1 semantic class IDs: 0=pet, 1=background, 2=border
    sem_pred = np.array(
        [
            [1, 1, 1, 1],
            [1, 2, 2, 1],
            [1, 2, 0, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )

    m_merged = trimap_to_pet_mask(raw_trimap, include_border=True)
    s_merged = semantic_pred_to_pet_mask(sem_pred, include_border=True)
    assert m_merged.dtype == np.uint8
    assert np.array_equal(m_merged, s_merged)
    assert int(m_merged.sum()) == 4
    assert m_merged[0, 0] == 0 and m_merged[1, 1] == 1 and m_merged[2, 2] == 1

    m_strict = trimap_to_pet_mask(raw_trimap, include_border=False)
    s_strict = semantic_pred_to_pet_mask(sem_pred, include_border=False)
    assert np.array_equal(m_strict, s_strict)
    assert int(m_strict.sum()) == 1
    assert m_strict[2, 2] == 1 and m_strict[1, 1] == 0


def test_mask_to_box_xyxy_validity_and_empty_mask() -> None:
    mask = np.zeros((40, 60), dtype=np.uint8)
    assert mask_to_box_xyxy(mask) is None

    # Single pixel at row y=12, col x=25 -> half-open [25.0, 12.0, 26.0, 13.0]
    mask[12, 25] = 1
    box_1px = mask_to_box_xyxy(mask)
    assert box_1px == [25.0, 12.0, 26.0, 13.0]
    assert box_1px[2] > box_1px[0] and box_1px[3] > box_1px[1]

    # Rectangle rows 10..19, cols 20..34 -> [20.0, 10.0, 35.0, 20.0]
    mask[10:20, 20:35] = 1
    box_rect = mask_to_box_xyxy(mask)
    assert box_rect == [20.0, 10.0, 35.0, 20.0]


def test_pet_instance_dataset_shapes_flip_and_empty_target(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    tri_dir = tmp_path / "trimaps"
    img_dir.mkdir()
    tri_dir.mkdir()

    # Sample 0: pet rectangle on left side x in [10, 30), y in [15, 45) of a 64x100 image
    rgb = np.zeros((64, 100, 3), dtype=np.uint8)
    rgb[15:45, 10:30, 0] = 240
    tm = np.full((64, 100), 2, dtype=np.uint8)
    tm[15:45, 10:25] = 1
    tm[15:45, 25:30] = 3
    Image.fromarray(rgb).save(img_dir / "cat_01.jpg")
    Image.fromarray(tm, mode="L").save(tri_dir / "cat_01.png")

    # Sample 1: empty background-only trimap (edge-case guard)
    Image.fromarray(rgb).save(img_dir / "empty_02.jpg")
    Image.fromarray(np.full((64, 100), 2, dtype=np.uint8), mode="L").save(tri_dir / "empty_02.png")

    csv_path = tmp_path / "split.csv"
    pd.DataFrame({"image_id": ["cat_01", "empty_02"]}).to_csv(csv_path, index=False)

    ds = PetInstanceDataset(csv_path, img_dir, tri_dir, include_border=True, horizontal_flip_prob=0.0)
    img_t, tgt = ds[0]
    assert img_t.shape == (3, 64, 100)
    assert img_t.dtype == torch.float32
    assert 0.0 <= float(img_t.min()) and float(img_t.max()) <= 1.0
    assert tgt["boxes"].shape == (1, 4) and tgt["boxes"].dtype == torch.float32
    assert tgt["boxes"].tolist() == [[10.0, 15.0, 30.0, 45.0]]
    assert tgt["labels"].tolist() == [1] and tgt["labels"].dtype == torch.int64
    assert tgt["masks"].shape == (1, 64, 100) and tgt["masks"].dtype == torch.uint8

    # Deterministic 100% horizontal flip -> x in [70, 90)
    ds_flip = PetInstanceDataset(csv_path, img_dir, tri_dir, include_border=True, horizontal_flip_prob=1.0)
    _, tgt_f = ds_flip[0]
    assert tgt_f["boxes"].tolist() == [[70.0, 15.0, 90.0, 45.0]]
    assert int(tgt_f["masks"][0, 20, 80].item()) == 1
    assert int(tgt_f["masks"][0, 20, 15].item()) == 0

    # Empty mask yields zero-instance tensors satisfying GeneralizedRCNN negative-sample contract
    _, tgt_empty = ds[1]
    assert tgt_empty["boxes"].shape == (0, 4)
    assert tgt_empty["labels"].shape == (0,)
    assert tgt_empty["masks"].shape == (0, 64, 100)


def test_mask_rcnn_freezing_training_loss_and_prediction_structure() -> None:
    m_frozen = build_pet_mask_rcnn(
        num_classes=NUM_INSTANCE_CLASSES,
        pretrained=False,
        trainable_backbone_layers=0,
        min_size=224,
        max_size=320,
    )
    m_partial = build_pet_mask_rcnn(
        num_classes=NUM_INSTANCE_CLASSES,
        pretrained=False,
        trainable_backbone_layers=2,
        min_size=224,
        max_size=320,
    )

    s_frozen = get_instance_model_summary(m_frozen, trainable_backbone_layers=0)
    s_partial = get_instance_model_summary(m_partial, trainable_backbone_layers=2)
    assert s_frozen["num_classes"] == 2
    assert s_frozen["total_params"] == s_partial["total_params"]
    assert s_frozen["trainable_params"] < s_partial["trainable_params"]
    assert len(s_frozen["fine_tuned_backbone_stages"]) == 0
    assert s_partial["fine_tuned_backbone_stages"] == ["layer3", "layer4"]

    # Verify finite multi-task loss dictionary in training mode
    img = torch.rand(3, 128, 160, dtype=torch.float32)
    mask = torch.zeros((1, 128, 160), dtype=torch.uint8)
    mask[0, 30:90, 40:120] = 1
    target = {
        "boxes": torch.tensor([[40.0, 30.0, 120.0, 90.0]], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.int64),
        "masks": mask,
    }
    m_frozen.train()
    losses = m_frozen([img], [target])
    expected_loss_keys = {"loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"}
    assert expected_loss_keys.issubset(set(losses.keys()))
    total_loss = sum(losses.values())
    assert torch.isfinite(total_loss)

    # Verify eval prediction structure & predict_instance_image helper
    m_frozen.eval()
    with torch.no_grad():
        raw_out = m_frozen([img])[0]
    assert {"boxes", "labels", "scores", "masks"}.issubset(set(raw_out.keys()))
    assert raw_out["boxes"].ndim == 2 and raw_out["boxes"].shape[1] == 4
    assert raw_out["masks"].ndim == 4 and raw_out["masks"].shape[1:] == (1, 128, 160)

    pred_info = predict_instance_image(m_frozen, img, device="cpu", score_thresh=0.5)
    assert pred_info["combined_pet_mask"].shape == (128, 160)
    assert pred_info["combined_pet_mask"].dtype == np.uint8


def test_ap_extraction_and_binary_iou_dice_math() -> None:
    gt = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    pr = np.array([[1, 1, 1], [0, 0, 0]], dtype=bool)
    # inter = 2, union = 4 -> IoU = 0.5; denom_dice = 3 + 3 = 6 -> Dice = 4/6 = 2/3
    iou, dice = binary_iou_and_dice(gt, pr)
    assert np.isclose(iou, 0.5)
    assert np.isclose(dice, 2.0 / 3.0)

    fake_tm = {
        "bbox_map": torch.tensor(0.75),
        "bbox_map_50": torch.tensor(0.95),
        "bbox_map_75": torch.tensor(0.85),
        "segm_map": torch.tensor(0.72),
        "segm_map_50": torch.tensor(0.94),
        "segm_map_75": torch.tensor(0.82),
    }
    ap = _extract_ap_dict(fake_tm)
    assert np.isclose(ap["box_ap_50_95"], 0.75)
    assert np.isclose(ap["mask_ap_50"], 0.94)

    m = compute_binary_segmentation_metrics(gt, pr)
    assert np.isclose(m["iou"], 0.5)
    assert np.isclose(m["dice"], 2.0 / 3.0)
    assert np.isclose(m["precision"], 2.0 / 3.0)
    assert np.isclose(m["recall"], 2.0 / 3.0)

    paired = summarize_paired_iou_series(np.array([0.90, 0.80]), np.array([0.85, 0.85]))
    assert paired["count"] == 2
    assert np.isclose(paired["mean_diff_instance_minus_semantic"], 0.0)
    assert np.isclose(paired["instance_higher_fraction"], 0.5)


def test_combined_feature_matrices_row_and_label_alignment() -> None:
    comb_dir = Path("features/combined")
    splits_dir = Path("data/splits")
    if not (comb_dir.exists() and splits_dir.exists()):
        pytest.skip("Combined feature matrices or split CSVs not present.")

    for split, expected_n in (("train", 2944), ("val", 736), ("test", 3669)):
        split_df = pd.read_csv(splits_dir / f"{split}.csv")
        X_all = np.load(comb_dir / f"{split}_all_features.npy")
        y_saved = np.load(comb_dir / f"{split}_labels.npy")
        ids_saved = np.load(comb_dir / f"{split}_image_ids.npy", allow_pickle=True).astype(str)

        assert len(split_df) == expected_n
        assert X_all.shape == (expected_n, 2968)
        assert np.isfinite(X_all).all()
        assert np.array_equal(ids_saved, split_df["image_id"].to_numpy(dtype=str))
        assert np.array_equal(y_saved, split_df["label"].to_numpy(dtype=np.int64))


@pytest.mark.skipif(not DEFAULT_IMAGES_DIR.exists(), reason="Raw Oxford-IIIT Pet dataset not available locally.")
def test_real_oxford_pet_instance_batch_collation() -> None:
    ds = PetInstanceDataset("data/splits/val.csv", DEFAULT_IMAGES_DIR, DEFAULT_TRIMAPS_DIR, include_border=True)
    batch = collate_instance_batch([ds[0], ds[1]])
    images, targets = batch
    assert len(images) == 2 and len(targets) == 2
    for img, tgt in zip(images, targets):
        assert img.ndim == 3 and img.shape[0] == 3
        assert tgt["masks"].shape[1:] == img.shape[1:]
        assert tgt["boxes"].shape == (1, 4)
        x1, y1, x2, y2 = tgt["boxes"][0].tolist()
        assert 0.0 <= x1 < x2 <= img.shape[2]
        assert 0.0 <= y1 < y2 <= img.shape[1]
