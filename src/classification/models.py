"""Unified factory for all Milestone 2 advanced image classifiers.

Supports:
- ``"resnet50"``      (Member 2 — CNN)
- ``"vit_b_16"``      (Member 3 — Vision Transformer)
- ``"convnext_tiny"`` (Member 4 — Third Classifier, ConvNeXt-Tiny)
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from src.classification.cnn.model import build_cnn_classifier, get_model_summary as get_cnn_summary
from src.classification.convnext.model import (
    build_convnext_classifier,
    get_convnext_model_summary,
)
from src.classification.transformer.model import (
    build_transformer_classifier,
    get_transformer_model_summary,
)
from src.data.dataset_loader import NUM_CLASSES

SUPPORTED_CLASSIFIER_ARCHS: tuple[str, ...] = ("resnet50", "vit_b_16", "convnext_tiny")


def build_classifier(
    arch: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_depth: int = 0,
    dropout: float = 0.2,
) -> nn.Module:
    """Build any of the three Milestone 2 classifiers with a consistent interface."""
    key = str(arch).lower().strip()
    if key == "resnet50":
        return build_cnn_classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_stages=int(freeze_depth),
            dropout=float(dropout),
        )
    if key == "vit_b_16":
        return build_transformer_classifier(
            arch="vit_b_16",
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_encoder_blocks=int(freeze_depth),
            dropout=float(dropout),
        )
    if key == "convnext_tiny":
        return build_convnext_classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_stages=int(freeze_depth),
            dropout=float(dropout),
        )
    raise ValueError(
        f"Unsupported classifier architecture '{arch}'. "
        f"Expected one of {SUPPORTED_CLASSIFIER_ARCHS}."
    )


def get_classifier_summary(model: nn.Module, arch: str) -> dict[str, Any]:
    """Return standardized architecture summary & parameter counts for any classifier."""
    key = str(arch).lower().strip()
    if key == "resnet50":
        return get_cnn_summary(model)  # type: ignore[arg-type]
    if key == "vit_b_16":
        return get_transformer_model_summary(model)  # type: ignore[arg-type]
    if key == "convnext_tiny":
        return get_convnext_model_summary(model)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported architecture '{arch}'.")
