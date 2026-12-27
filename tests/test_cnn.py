"""Automated unit tests for Member 2 Milestone 2 ResNet-50 CNN classifier.

Runs offline (``pretrained=False``) on small synthetic tensors so pytest
completes in seconds without downloading ImageNet weights or raw datasets.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest
import torch

from src.classification.cnn.model import build_cnn_classifier, get_model_summary
from src.classification.cnn.predict import build_eval_transforms, build_train_transforms
from src.classification.cnn.train import DEFAULT_TRIALS, SHARED_CLASSIFIER_PROTOCOL
from src.data.dataset_loader import NUM_CLASSES


def test_cnn_forward_output_shape_and_class_count() -> None:
    model = build_cnn_classifier(num_classes=NUM_CLASSES, pretrained=False, freeze_stages=0)
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (4, 37)
    assert torch.isfinite(logits).all()


def test_cnn_freezing_stages_and_gradient_flow() -> None:
    model = build_cnn_classifier(
        num_classes=NUM_CLASSES, pretrained=False, freeze_stages=5, dropout=0.2
    )
    summary = get_model_summary(model)
    assert summary["num_classes"] == 37
    assert summary["frozen_layers"] == ["stem", "layer1", "layer2", "layer3", "layer4"]
    assert summary["fine_tuned_backbone_layers"] == []
    assert summary["trainable_params"] == 2048 * 37 + 37
    assert summary["frozen_params"] > 20_000_000

    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0, 36], dtype=torch.long)
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    assert model.backbone.conv1.weight.grad is None
    assert model.backbone.layer4[0].conv1.weight.grad is None
    assert model.backbone.fc[1].weight.grad is not None


def test_cnn_full_finetune_all_params_trainable() -> None:
    model = build_cnn_classifier(num_classes=NUM_CLASSES, pretrained=False, freeze_stages=0)
    summary = get_model_summary(model)
    assert summary["frozen_params"] == 0
    assert summary["trainable_params"] == summary["total_params"]
    assert summary["estimated_fp32_size_mb"] > 80.0


def test_invalid_hyperparameters_raise() -> None:
    with pytest.raises(ValueError):
        build_cnn_classifier(pretrained=False, freeze_stages=6)
    with pytest.raises(ValueError):
        build_cnn_classifier(pretrained=False, dropout=1.0)


def test_shared_transforms_output_shape() -> None:
    rng = np.random.default_rng(42)
    img = Image.fromarray(rng.integers(0, 256, size=(300, 240, 3), dtype=np.uint8), mode="RGB")
    train_t = build_train_transforms()(img)
    eval_t = build_eval_transforms()(img)
    assert train_t.shape == (3, 224, 224)
    assert eval_t.shape == (3, 224, 224)
    assert torch.isfinite(train_t).all()
    assert torch.isfinite(eval_t).all()


def test_trial_budget_within_assignment_limit() -> None:
    assert 1 <= len(DEFAULT_TRIALS) <= SHARED_CLASSIFIER_PROTOCOL["max_initial_trials"]
    assert SHARED_CLASSIFIER_PROTOCOL["max_initial_trials"] == 8
