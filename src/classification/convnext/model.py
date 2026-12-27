"""ImageNet-pretrained ConvNeXt-Tiny classifier for 37-breed Oxford-IIIT Pet classification.

Member 4 — Milestone 2 (Third Advanced Classifier, ``src/classification/convnext/model.py``).

Architecture
------------
- Backbone: ``torchvision.models.convnext_tiny`` initialized with
  ``ConvNeXt_Tiny_Weights.IMAGENET1K_V1``.
- Hierarchical ConvNeXt stages (in order of depth):
    1. ``stem``   (``features[0]``: 4x4 patchify conv, stride 4, 96 channels + LayerNorm2d)
    2. ``stage1`` (``features[1]``: 3 ConvNeXt blocks, 96 channels, stride 4)
    3. ``stage2`` (``features[2..3]``: 2x2 downsample + 3 ConvNeXt blocks, 192 channels, stride 8)
    4. ``stage3`` (``features[4..5]``: 2x2 downsample + 9 ConvNeXt blocks, 384 channels, stride 16)
    5. ``stage4`` (``features[6..7]``: 2x2 downsample + 3 ConvNeXt blocks, 768 channels, stride 32)
- Pooling: Global Average Pooling (``AdaptiveAvgPool2d((1, 1))``) -> 768-D.
- New classification head: preserves pretrained ``LayerNorm2d(768) -> Flatten(1)`` and replaces
  the 1000-class ImageNet linear projection with ``Dropout(p=dropout) -> Linear(768, 37)``.

Freezing policy (``freeze_stages`` in ``0..5``):
- ``0``: Full fine-tuning (all backbone stages + head trainable).
- ``1``: Freeze ``stem``; fine-tune ``stage1..4`` + head.
- ``2``: Freeze ``stem, stage1``; fine-tune ``stage2..4`` + head.
- ``3``: Freeze ``stem, stage1, stage2``; fine-tune ``stage3, stage4`` + head.
- ``4``: Freeze ``stem, stage1, stage2, stage3``; fine-tune ``stage4`` + head.
- ``5``: Freeze entire backbone (``stem..stage4``); train classifier head only.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ConvNeXt_Tiny_Weights

from src.data.dataset_loader import NUM_CLASSES

DEFAULT_CONVNEXT_BACKBONE = "torchvision.models.convnext_tiny"
DEFAULT_CONVNEXT_WEIGHTS = "ConvNeXt_Tiny_Weights.IMAGENET1K_V1"

CONVNEXT_STAGE_NAMES: tuple[str, ...] = (
    "stem",
    "stage1",
    "stage2",
    "stage3",
    "stage4",
)


class ConvNeXtTinyBreedClassifier(nn.Module):
    """ConvNeXt-Tiny fine-tuning wrapper with explicit stage-level freezing and 37-breed head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        freeze_stages: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not (0 <= freeze_stages <= len(CONVNEXT_STAGE_NAMES)):
            raise ValueError(
                f"freeze_stages must be in [0, {len(CONVNEXT_STAGE_NAMES)}], got {freeze_stages}."
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.freeze_stages = int(freeze_stages)
        self.dropout = float(dropout)
        self.weights_name = DEFAULT_CONVNEXT_WEIGHTS if pretrained else "None"

        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.convnext_tiny(weights=weights)

        # torchvision ConvNeXt classifier is Sequential(LayerNorm2d, Flatten, Linear)
        in_features = int(backbone.classifier[2].in_features)  # 768
        self.hidden_dim = in_features
        backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(in_features, self.num_classes),
        )
        self.backbone = backbone
        self._apply_freezing(self.freeze_stages)

    def _stage_modules(self) -> dict[str, list[nn.Module]]:
        feats = self.backbone.features
        return {
            "stem": [feats[0]],
            "stage1": [feats[1]],
            "stage2": [feats[2], feats[3]],
            "stage3": [feats[4], feats[5]],
            "stage4": [feats[6], feats[7]],
        }

    def _apply_freezing(self, freeze_stages: int) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

        stage_map = self._stage_modules()
        for stage_name in CONVNEXT_STAGE_NAMES[:freeze_stages]:
            for mod in stage_map[stage_name]:
                for param in mod.parameters():
                    param.requires_grad = False

        # Classifier head (final LayerNorm2d + Dropout + Linear) stays trainable
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True) -> "ConvNeXtTinyBreedClassifier":
        """Keep frozen stages in eval mode (disables stochastic depth in frozen blocks)."""
        super().train(mode)
        if mode and self.freeze_stages > 0:
            stage_map = self._stage_modules()
            for stage_name in CONVNEXT_STAGE_NAMES[: self.freeze_stages]:
                for mod in stage_map[stage_name]:
                    mod.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``[B, 3, 224, 224]`` -> ``[B, num_classes]`` unnormalized logits."""
        return self.backbone(x)


def build_convnext_classifier(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_stages: int = 0,
    dropout: float = 0.2,
) -> ConvNeXtTinyBreedClassifier:
    """Factory function to construct the Member 4 ConvNeXt-Tiny classifier."""
    return ConvNeXtTinyBreedClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_stages=freeze_stages,
        dropout=dropout,
    )


def get_convnext_model_summary(model: ConvNeXtTinyBreedClassifier) -> dict[str, Any]:
    """Return a structured dictionary of architecture metadata and parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    buffer_elements = sum(b.numel() for b in model.buffers())
    fp32_size_mb = ((total_params + buffer_elements) * 4) / (1024 ** 2)

    frozen_layers = list(CONVNEXT_STAGE_NAMES[: model.freeze_stages])
    fine_tuned_layers = list(CONVNEXT_STAGE_NAMES[model.freeze_stages :])

    return {
        "architecture": "ConvNeXtTinyBreedClassifier",
        "backbone": DEFAULT_CONVNEXT_BACKBONE,
        "pretrained_weights": model.weights_name,
        "input_shape": [3, 224, 224],
        "output_shape": [model.num_classes],
        "num_classes": model.num_classes,
        "hidden_dim": model.hidden_dim,
        "dropout": model.dropout,
        "head": (
            f"LayerNorm2d({model.hidden_dim}) -> Flatten -> "
            f"Dropout(p={model.dropout}) -> Linear({model.hidden_dim}, {model.num_classes})"
        ),
        "freeze_stages": model.freeze_stages,
        "frozen_layers": frozen_layers,
        "fine_tuned_backbone_layers": fine_tuned_layers,
        "new_trainable_layers": ["backbone.classifier.2"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "estimated_fp32_size_mb": round(float(fp32_size_mb), 2),
    }
