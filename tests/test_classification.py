"""Automated unit tests for Member 4 Milestone 2 (ConvNeXt-Tiny, Table 2.1, Random Search & Viz).

Runs completely offline (``pretrained=False``) on tiny synthetic tensors/files so pytest
completes in seconds without downloading ImageNet weights or raw Oxford-IIIT Pet images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from src.classification.convnext.model import (
    build_convnext_classifier,
    get_convnext_model_summary,
)
from src.classification.convnext.predict import (
    AUGMENTATION_STRENGTHS,
    build_eval_transforms,
    build_train_transforms,
)
from src.classification.convnext.train import (
    DEFAULT_CONVNEXT_TRIALS,
    SHARED_CLASSIFIER_PROTOCOL,
)
from src.classification.hyperparameter_search import (
    MAX_TUNING_TRIALS,
    MIN_TUNED_HYPERPARAMETERS,
    SEARCH_SPACES,
    TUNED_HYPERPARAMETER_PLOT_SPECS,
    build_table_2_1_and_select_winner,
    sample_random_search_configs,
)
from src.classification.models import SUPPORTED_CLASSIFIER_ARCHS, build_classifier
from src.data.dataset_loader import NUM_CLASSES
from src.evaluation.confusion_matrix import (
    compute_confusion_matrix,
    per_class_summary,
    top_confused_pairs,
)
from src.evaluation.visualization import (
    plot_accuracy_vs_cost,
    plot_confusion_matrix,
    plot_convnext_architecture_diagram,
    plot_training_curves,
    plot_val_vs_hyperparameters,
)


def test_convnext_forward_shape_and_finiteness() -> None:
    model = build_convnext_classifier(num_classes=NUM_CLASSES, pretrained=False, freeze_stages=0)
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (4, 37)
    assert torch.isfinite(logits).all()


def test_convnext_freezing_stages_and_gradient_flow() -> None:
    model = build_convnext_classifier(
        num_classes=NUM_CLASSES, pretrained=False, freeze_stages=5, dropout=0.2
    )
    summary = get_convnext_model_summary(model)
    assert summary["num_classes"] == 37
    assert summary["frozen_layers"] == ["stem", "stage1", "stage2", "stage3", "stage4"]
    assert summary["fine_tuned_backbone_layers"] == []
    assert summary["trainable_params"] + summary["frozen_params"] == summary["total_params"]
    assert summary["frozen_params"] > 25_000_000
    assert summary["trainable_params"] < 50_000

    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0, 36], dtype=torch.long)
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    # Stem parameters are frozen -> no gradient
    stem_param = next(model.backbone.features[0].parameters())
    assert stem_param.grad is None
    # New classification linear layer is trainable -> receives gradient
    head_linear = model.backbone.classifier[2][1]
    assert head_linear.weight.grad is not None


def test_convnext_full_finetune_and_invalid_args() -> None:
    model = build_convnext_classifier(num_classes=NUM_CLASSES, pretrained=False, freeze_stages=0)
    summary = get_convnext_model_summary(model)
    assert summary["frozen_params"] == 0
    assert summary["trainable_params"] == summary["total_params"]
    assert summary["estimated_fp32_size_mb"] > 100.0

    with pytest.raises(ValueError):
        build_convnext_classifier(pretrained=False, freeze_stages=6)
    with pytest.raises(ValueError):
        build_convnext_classifier(pretrained=False, dropout=1.0)


@pytest.mark.parametrize("arch", SUPPORTED_CLASSIFIER_ARCHS)
def test_unified_classifier_factory(arch: str) -> None:
    model = build_classifier(arch=arch, num_classes=NUM_CLASSES, pretrained=False, freeze_depth=0)
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 37)
    assert torch.isfinite(logits).all()


def test_augmentation_strengths_and_eval_transform() -> None:
    rng = np.random.default_rng(7)
    img = Image.fromarray(rng.integers(0, 256, size=(280, 250, 3), dtype=np.uint8), mode="RGB")
    for strength in AUGMENTATION_STRENGTHS:
        t = build_train_transforms(aug_strength=strength)(img)
        assert t.shape == (3, 224, 224)
        assert torch.isfinite(t).all()
    e = build_eval_transforms()(img)
    assert e.shape == (3, 224, 224)
    assert torch.isfinite(e).all()


def test_initial_trial_budget_within_limit() -> None:
    assert 1 <= len(DEFAULT_CONVNEXT_TRIALS) <= SHARED_CLASSIFIER_PROTOCOL["max_initial_trials"]
    assert SHARED_CLASSIFIER_PROTOCOL["max_initial_trials"] == 8


def test_random_search_sampler_reproducibility_bounds_and_cap() -> None:
    assert len(TUNED_HYPERPARAMETER_PLOT_SPECS) >= MIN_TUNED_HYPERPARAMETERS
    assert MAX_TUNING_TRIALS == 30

    c1 = sample_random_search_configs("convnext_tiny", num_trials=20, search_seed=42)
    c2 = sample_random_search_configs("convnext_tiny", num_trials=20, search_seed=42)
    assert c1 == c2
    assert len(c1) == 20
    assert [c.trial_id for c in c1[:3]] == ["RS01", "RS02", "RS03"]

    sp = SEARCH_SPACES["convnext_tiny"]
    for c in c1:
        assert 10.0 ** sp["lr_log10_range"][0] * 0.99 <= c.lr <= 10.0 ** sp["lr_log10_range"][1] * 1.01
        assert (
            10.0 ** sp["weight_decay_log10_range"][0] * 0.99
            <= c.weight_decay
            <= 10.0 ** sp["weight_decay_log10_range"][1] * 1.01
        )
        assert c.batch_size in sp["batch_size_choices"]
        assert sp["dropout_range"][0] <= c.dropout <= sp["dropout_range"][1]
        assert c.label_smoothing in sp["label_smoothing_choices"]
        assert c.augmentation_strength in sp["augmentation_strength_choices"]
        assert c.freeze_depth in sp["freeze_depth_choices"]

    with pytest.raises(ValueError):
        sample_random_search_configs("convnext_tiny", num_trials=31, search_seed=42)
    with pytest.raises(ValueError):
        sample_random_search_configs("convnext_tiny", num_trials=0, search_seed=42)


def test_table_2_1_selects_strictly_on_val_not_test(tmp_path: Path) -> None:
    """Verify VAL-only ranking even when another model has higher TEST accuracy."""
    def _write_model_files(
        csv_name: str,
        json_name: str,
        val_acc: float,
        val_f1: float,
        test_acc: float,
        test_f1: float,
        params: int,
    ) -> None:
        pd.DataFrame(
            [
                {
                    "trial_id": "X1",
                    "split": "VAL",
                    "accuracy": val_acc,
                    "macro_f1": val_f1,
                    "total_params": params,
                    "trainable_params": params,
                    "model_size_mb": 100.0,
                    "training_time_sec": 200.0,
                    "inference_ms_per_image": 4.0,
                    "is_selected": True,
                },
                {
                    "trial_id": "X1_TEST",
                    "split": "TEST",
                    "accuracy": test_acc,
                    "macro_f1": test_f1,
                    "total_params": params,
                    "trainable_params": params,
                    "model_size_mb": 100.0,
                    "training_time_sec": 200.0,
                    "inference_ms_per_image": 4.2,
                    "is_selected": True,
                },
            ]
        ).to_csv(tmp_path / csv_name, index=False)
        (tmp_path / json_name).write_text(
            json.dumps({"splits": {"train": 2944, "val": 736, "test": 3669}}),
            encoding="utf-8",
        )

    # ConvNeXt wins VAL (0.968), while ViT has artificially higher TEST (0.990)
    _write_model_files("cnn_trials_summary.csv", "cnn_metrics.json", 0.950, 0.951, 0.917, 0.916, 23_583_845)
    _write_model_files(
        "transformer_classifier_trials.csv",
        "transformer_classifier_metrics.json",
        0.960,
        0.961,
        0.990,
        0.990,
        85_827_109,
    )
    _write_model_files(
        "convnext_trials_summary.csv",
        "convnext_metrics.json",
        0.968,
        0.969,
        0.940,
        0.940,
        28_589_000,
    )

    sel = build_table_2_1_and_select_winner(tables_dir=tmp_path)
    assert sel["selected_arch"] == "convnext_tiny"
    assert (tmp_path / "table_2_1_classifiers.csv").is_file()
    assert (tmp_path / "m2_classifier_selection.json").is_file()


def test_confusion_matrix_and_visualizations(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0, 2])
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
    assert cm.shape == (3, 3)
    assert cm.sum() == 7
    assert cm[0, 1] == 1 and cm[2, 0] == 1

    cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=3, normalize="true")
    assert np.allclose(cm_norm.sum(axis=1), 1.0)

    pairs = top_confused_pairs(cm, class_names=["cat_a", "cat_b", "dog_c"], top_k=5)
    assert len(pairs) == 2
    summary_rows = per_class_summary(cm, class_names=["cat_a", "cat_b", "dog_c"])
    assert len(summary_rows) == 3

    # Verify figures render cleanly to disk
    arch_png = plot_convnext_architecture_diagram(
        {
            "pretrained_weights": "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
            "total_params": 28_600_000,
            "trainable_params": 28_600_000,
            "frozen_params": 0,
            "estimated_fp32_size_mb": 109.1,
            "dropout": 0.2,
            "freeze_stages": 0,
            "frozen_layers": [],
        },
        tmp_path / "arch.png",
    )
    curves_png = plot_training_curves(
        [
            {"epoch": 1, "train_loss": 1.2, "val_loss": 0.8, "train_accuracy": 0.6, "val_accuracy": 0.75, "val_macro_f1": 0.74},
            {"epoch": 2, "train_loss": 0.5, "val_loss": 0.4, "train_accuracy": 0.85, "val_accuracy": 0.90, "val_macro_f1": 0.89},
        ],
        "Test Curves",
        tmp_path / "curves.png",
        best_epoch=2,
    )
    cm_png = plot_confusion_matrix(cm, ["cat_a", "cat_b", "dog_c"], "Test CM", tmp_path / "cm.png")
    hp_png = plot_val_vs_hyperparameters(
        [
            {
                "trial_id": "RS01",
                "status": "completed",
                "lr": 1e-4,
                "weight_decay": 1e-4,
                "batch_size": 32,
                "dropout": 0.1,
                "label_smoothing": 0.0,
                "augmentation_strength": "medium",
                "freeze_depth": 0,
                "val_accuracy": 0.95,
                "val_macro_f1": 0.95,
            },
            {
                "trial_id": "RS02",
                "status": "completed",
                "lr": 3e-5,
                "weight_decay": 1e-3,
                "batch_size": 16,
                "dropout": 0.25,
                "label_smoothing": 0.1,
                "augmentation_strength": "light",
                "freeze_depth": 2,
                "val_accuracy": 0.965,
                "val_macro_f1": 0.966,
            },
        ],
        TUNED_HYPERPARAMETER_PLOT_SPECS,
        tmp_path / "hp.png",
        best_trial_id="RS02",
    )
    cost_png = plot_accuracy_vs_cost(
        [
            {"group": "Milestone 1", "label": "M1 Backbone 9-NN", "test_accuracy": 0.905, "inference_ms_per_image": 18.4, "model_or_matrix_size_mb": 21.5},
            {"group": "Milestone 2 (Tuned)", "label": "M2 Tuned", "test_accuracy": 0.955, "inference_ms_per_image": 4.2, "model_or_matrix_size_mb": 109.1},
        ],
        tmp_path / "cost.png",
    )
    for p in (arch_png, curves_png, cm_png, hp_png, cost_png):
        assert p.is_file() and p.stat().st_size > 1000
