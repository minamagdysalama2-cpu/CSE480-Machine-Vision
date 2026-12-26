"""Automated unit tests for Member 3 Milestone 2 Pretrained Transformer Classifier.

All tests run offline in a few seconds using `pretrained=False` and synthetic RGB
images / temporary manifests so teammates can run `pytest` without downloading
330 MB checkpoints or raw Oxford-IIIT Pet images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.classification.transformer.model import (
    NUM_BREED_CLASSES,
    build_transformer_classifier,
    get_transformer_model_summary,
)
from src.classification.transformer.predict import (
    PetClassificationDataset,
    build_eval_transform,
    build_train_transform,
    evaluate_classifier,
    load_transformer_checkpoint,
    predict_image,
    predict_logits,
)


def test_vit_b16_output_shape_and_finite_logits() -> None:
    model = build_transformer_classifier(
        arch="vit_b_16",
        num_classes=NUM_BREED_CLASSES,
        pretrained=False,
        freeze_encoder_blocks=8,
        dropout=0.1,
    )
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.inference_mode():
        logits = model(x)

    assert logits.shape == (4, 37)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_swin_t_supported_output_shape() -> None:
    model = build_transformer_classifier(
        arch="swin_t",
        num_classes=37,
        pretrained=False,
        freeze_encoder_blocks=2,
        dropout=0.1,
    )
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        logits = model(x)

    assert logits.shape == (2, 37)
    assert torch.isfinite(logits).all()


def test_freezing_policy_parameter_counts_and_eval_mode_discipline() -> None:
    m_full = build_transformer_classifier(
        arch="vit_b_16",
        pretrained=False,
        freeze_encoder_blocks=0,
    )
    m_partial = build_transformer_classifier(
        arch="vit_b_16",
        pretrained=False,
        freeze_encoder_blocks=8,
    )
    m_head_only = build_transformer_classifier(
        arch="vit_b_16",
        pretrained=False,
        freeze_encoder_blocks=12,
        freeze_final_norm=True,
    )

    s_full = get_transformer_model_summary(m_full)
    s_partial = get_transformer_model_summary(m_partial)
    s_head = get_transformer_model_summary(m_head_only)

    assert s_full["total_params"] == s_partial["total_params"] == s_head["total_params"]
    assert s_full["trainable_params"] == s_full["total_params"]
    assert s_head["trainable_params"] == 768 * 37 + 37  # 28,453 head-only params
    assert s_head["trainable_params"] < s_partial["trainable_params"] < s_full["trainable_params"]

    # Calling .train() must keep frozen blocks in eval mode while trainable top blocks enter train mode
    m_partial.train()
    assert not m_partial.backbone.conv_proj.training
    assert not m_partial.backbone.encoder.layers[0].training
    assert not m_partial.backbone.encoder.layers[7].training
    assert m_partial.backbone.encoder.layers[8].training
    assert m_partial.backbone.encoder.layers[11].training
    assert m_partial.backbone.heads.training


def test_transforms_shapes_and_eval_determinism() -> None:
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 256, size=(190, 275, 3), dtype=np.uint8)

    train_tf = build_train_transform(image_size=224)
    eval_tf = build_eval_transform(image_size=224, resize_shorter_side=256)

    t_train = train_tf(rgb)
    t_eval_1 = eval_tf(rgb)
    t_eval_2 = eval_tf(rgb)

    assert t_train.shape == (3, 224, 224)
    assert t_eval_1.shape == (3, 224, 224)
    assert torch.isfinite(t_train).all()
    assert torch.isfinite(t_eval_1).all()
    assert torch.equal(t_eval_1, t_eval_2)


def test_checkpoint_roundtrip_and_inference_helpers(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = build_transformer_classifier(
        arch="vit_b_16",
        num_classes=37,
        pretrained=False,
        freeze_encoder_blocks=8,
        dropout=0.1,
    )
    model.eval()

    ckpt_path = tmp_path / "best_vit_b_16.pt"
    class_names = [f"breed_{i:02d}" for i in range(37)]
    torch.save(
        {
            "arch": "vit_b_16",
            "num_classes": 37,
            "freeze_encoder_blocks": 8,
            "dropout": 0.1,
            "freeze_final_norm": False,
            "best_epoch": 5,
            "class_names": class_names,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    reloaded, meta, dev = load_transformer_checkpoint(ckpt_path, device="cpu")
    assert meta["best_epoch"] == 5
    assert dev.type == "cpu"

    rng = np.random.default_rng(42)
    imgs = [rng.integers(0, 256, size=(240, 240, 3), dtype=np.uint8) for _ in range(3)]

    orig_logits = predict_logits(model, imgs, device="cpu")
    reload_logits = predict_logits(reloaded, imgs, device="cpu")

    assert orig_logits.shape == (3, 37)
    assert np.allclose(orig_logits, reload_logits, atol=1e-6)

    single_pred = predict_image(reloaded, imgs[0], device="cpu", class_names=class_names, top_k=3)
    assert 0 <= single_pred["pred_label"] < 37
    assert single_pred["logits"].shape == (37,)
    assert np.isclose(float(np.sum(single_pred["probabilities"])), 1.0, atol=1e-5)
    assert len(single_pred["top_k"]) == 3


def test_manifest_dataset_alignment_and_evaluate_classifier(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    splits_dir = tmp_path / "splits"
    (raw_dir / "images").mkdir(parents=True)
    (raw_dir / "annotations" / "trimaps").mkdir(parents=True)
    splits_dir.mkdir(parents=True)

    rng = np.random.default_rng(99)
    rows = []
    for idx in range(5):
        img_id = f"SampleBreed_{idx + 1}"
        img_arr = rng.integers(0, 256, size=(160, 180, 3), dtype=np.uint8)
        Image.fromarray(img_arr).save(raw_dir / "images" / f"{img_id}.jpg")
        rows.append(
            {
                "index": idx,
                "image_id": img_id,
                "breed_name": f"breed_{idx}",
                "label": idx,
                "species": "cat" if idx % 2 == 0 else "dog",
                "image_relpath": f"images/{img_id}.jpg",
                "mask_relpath": f"annotations/trimaps/{img_id}.png",
            }
        )

    pd.DataFrame(rows).to_csv(splits_dir / "val.csv", index=False)
    (splits_dir / "breed_mapping.json").write_text(
        json.dumps({"index_to_breed": {str(i): f"breed_{i}" for i in range(37)}}),
        encoding="utf-8",
    )

    ds = PetClassificationDataset("val", raw_dir=raw_dir, splits_dir=splits_dir, augment=False)
    assert len(ds) == 5
    tensor0, label0, id0 = ds[0]
    assert tensor0.shape == (3, 224, 224)
    assert label0 == 0
    assert id0 == "SampleBreed_1"

    loader = DataLoader(ds, batch_size=3, shuffle=False)
    model = build_transformer_classifier(arch="vit_b_16", pretrained=False, freeze_encoder_blocks=12)
    eval_out = evaluate_classifier(model, loader, device="cpu")

    assert eval_out["logits"].shape == (5, 37)
    assert eval_out["image_ids"] == [f"SampleBreed_{i + 1}" for i in range(5)]
    assert np.array_equal(eval_out["y_true"], np.arange(5, dtype=np.int64))
    assert 0.0 <= eval_out["metrics"]["accuracy"] <= 1.0
