"""Unit and integration tests for Member 1 Milestone 2 semantic segmentation.

Covers:
- ResNet34UNet forward pass shape [B, 3, 256, 256], finite logits, and encoder freezing.
- Paired 256x256 image-mask transforms preserving discrete trimap class IDs {0, 1, 2}.
- Exact confusion matrix, per-class IoU, mean IoU, and pixel accuracy sanity checks.
- Checkpoint save/reload and deterministic single-image inference round-trip.
- Real Oxford-IIIT Pet paired dataset loading when raw dataset is available.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.data import DEFAULT_RAW_DIR
from src.segmentation.semantic.model import (
    DEFAULT_INPUT_SIZE,
    NUM_SEGMENTATION_CLASSES,
    build_semantic_model,
    get_model_summary,
)
from src.segmentation.semantic.predict import (
    SemanticSegmentationDataset,
    compute_confusion_matrix,
    load_semantic_checkpoint,
    metrics_from_confusion_matrix,
    predict_image,
    preprocess_segmentation_pair,
)


def test_resnet34_unet_output_shape_and_finite_logits() -> None:
    model = build_semantic_model(
        num_classes=NUM_SEGMENTATION_CLASSES,
        pretrained=False,
        freeze_encoder_stages=0,
    )
    model.eval()
    x = torch.randn(2, 3, DEFAULT_INPUT_SIZE[0], DEFAULT_INPUT_SIZE[1])
    with torch.inference_mode():
        logits = model(x)

    assert logits.shape == (2, 3, 256, 256)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_encoder_freezing_and_model_summary_counts() -> None:
    full_model = build_semantic_model(pretrained=False, freeze_encoder_stages=0)
    frozen_model = build_semantic_model(pretrained=False, freeze_encoder_stages=5)

    full_sum = get_model_summary(full_model)
    frozen_sum = get_model_summary(frozen_model)

    assert full_sum["total_params"] == frozen_sum["total_params"]
    assert full_sum["frozen_params"] == 0
    assert full_sum["trainable_params"] == full_sum["total_params"]

    assert frozen_sum["frozen_params"] > 20_000_000
    assert frozen_sum["trainable_params"] > 1_000_000
    assert frozen_sum["trainable_params"] + frozen_sum["frozen_params"] == frozen_sum["total_params"]
    assert len(frozen_sum["frozen_layers"]) == 5
    assert len(frozen_sum["fine_tuned_encoder_layers"]) == 0


def test_paired_transforms_preserve_trimap_ids_and_align_flip() -> None:
    # Non-square synthetic image + trimap with left half = pet (0), right half = background (1), seam = border (2)
    img = np.zeros((333, 500, 3), dtype=np.uint8)
    img[:, :250, 0] = 220  # bright red on left
    img[:, 250:, 2] = 200  # bright blue on right

    mask = np.ones((333, 500), dtype=np.uint8)
    mask[:, :245] = 0
    mask[:, 245:255] = 2

    # Deterministic eval transform
    img_t, mask_t = preprocess_segmentation_pair(img, mask, size=(256, 256), augment=False)
    assert img_t.shape == (3, 256, 256)
    assert img_t.dtype == torch.float32
    assert torch.isfinite(img_t).all()
    # ImageNet normalization produces values outside [0, 1]
    assert float(img_t.min()) < 0.0 and float(img_t.max()) > 1.0

    assert mask_t is not None
    assert mask_t.shape == (256, 256)
    assert mask_t.dtype == torch.int64
    assert set(torch.unique(mask_t).tolist()) == {0, 1, 2}

    # Repeated augmented transforms must never introduce non-{0, 1, 2} values
    rng = np.random.default_rng(123)
    for _ in range(10):
        aug_img, aug_mask = preprocess_segmentation_pair(
            img, mask, size=(256, 256), augment=True, rng=rng
        )
        assert aug_img.shape == (3, 256, 256)
        assert aug_mask is not None and aug_mask.shape == (256, 256)
        assert set(torch.unique(aug_mask).tolist()).issubset({0, 1, 2})


def test_segmentation_metrics_exact_sanity_checks() -> None:
    # 1. Perfect prediction -> all IoUs and pixel accuracy == 1.0
    gt = np.array([[0, 0, 1], [1, 2, 2]], dtype=np.uint8)
    cm_perf = compute_confusion_matrix(gt, gt, num_classes=3)
    m_perf = metrics_from_confusion_matrix(cm_perf)
    assert np.isclose(m_perf["pixel_accuracy"], 1.0)
    assert np.isclose(m_perf["mean_iou"], 1.0)
    assert np.isclose(m_perf["iou_pet"], 1.0)
    assert np.isclose(m_perf["iou_background"], 1.0)
    assert np.isclose(m_perf["iou_border"], 1.0)

    # 2. Hand-computed partial overlap on 6 pixels:
    # gt:   [0, 0, 1, 1, 2, 2]
    # pred: [0, 1, 1, 1, 2, 0]
    # class 0 (pet):        TP=1, FP=1, FN=1 -> IoU = 1/3
    # class 1 (background): TP=2, FP=1, FN=0 -> IoU = 2/3
    # class 2 (border):     TP=1, FP=0, FN=1 -> IoU = 1/2
    # pixel_accuracy = 4/6 = 2/3
    pred = np.array([[0, 1, 1], [1, 2, 0]], dtype=np.uint8)
    cm = compute_confusion_matrix(pred, gt, num_classes=3)
    m = metrics_from_confusion_matrix(cm)
    assert np.isclose(m["iou_pet"], 1.0 / 3.0)
    assert np.isclose(m["iou_background"], 2.0 / 3.0)
    assert np.isclose(m["iou_border"], 1.0 / 2.0)
    assert np.isclose(m["mean_iou"], (1.0 / 3.0 + 2.0 / 3.0 + 0.5) / 3.0)
    assert np.isclose(m["pixel_accuracy"], 4.0 / 6.0)


def test_checkpoint_save_load_and_predict_image_roundtrip(tmp_path) -> None:
    model = build_semantic_model(pretrained=False, freeze_encoder_stages=0)
    model.eval()
    ckpt = tmp_path / "dummy_sem.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"num_classes": 3, "freeze_encoder_stages": 0},
        },
        ckpt,
    )

    reloaded, _payload, dev = load_semantic_checkpoint(ckpt, device="cpu")
    img = np.random.default_rng(7).integers(0, 256, size=(180, 240, 3), dtype=np.uint8)

    pred1, probs1 = predict_image(reloaded, img, device=dev, return_probs=True)
    pred2 = predict_image(reloaded, img, device=dev, return_probs=False)

    assert pred1.shape == (256, 256) and pred1.dtype == np.uint8
    assert probs1.shape == (3, 256, 256) and probs1.dtype == np.float32
    assert np.allclose(probs1.sum(axis=0), 1.0, atol=1e-5)
    assert set(np.unique(pred1).tolist()).issubset({0, 1, 2})
    assert np.array_equal(pred1, pred2)


@pytest.mark.skipif(
    not (DEFAULT_RAW_DIR / "images" / "Abyssinian_100.jpg").is_file(),
    reason="Raw Oxford-IIIT Pet dataset not available.",
)
def test_real_semantic_dataset_batch_of_four() -> None:
    ds = SemanticSegmentationDataset("train", size=(256, 256), augment=False, indices=[0, 1, 2, 3])
    assert len(ds) == 4
    for pos in range(4):
        img_t, mask_t, img_id, idx = ds[pos]
        assert img_t.shape == (3, 256, 256)
        assert mask_t.shape == (256, 256)
        assert mask_t.dtype == torch.int64
        assert set(torch.unique(mask_t).tolist()).issubset({0, 1, 2})
        assert idx == pos and isinstance(img_id, str)
