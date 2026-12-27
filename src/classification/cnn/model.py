"""ImageNet-pretrained ResNet-50 classifier for 37-breed Oxford-IIIT Pet classification.

Architecture
------------
- Backbone: ``torchvision.models.resnet50`` initialized with
  ``ResNet50_Weights.IMAGENET1K_V2``.
- Stages (in order of depth):
    1. ``stem`` (``conv1``, ``bn1``, ``relu``, ``maxpool``)
    2. ``layer1`` (3 bottleneck blocks, 256 channels, stride 4)
    3. ``layer2`` (4 bottleneck blocks, 512 channels, stride 8)
    4. ``layer3`` (6 bottleneck blocks, 1024 channels, stride 16)
    5. ``layer4`` (3 bottleneck blocks, 2048 channels, stride 32)
- Pooling: Global Average Pooling (``AdaptiveAvgPool2d((1, 1))``) -> 2048-D.
- New classification head: ``Dropout(p=dropout) -> Linear(2048, 37)``.

Freezing policy (``freeze_stages`` in ``0..5``):
- ``0``: Full fine-tuning (all backbone stages + head trainable).
- ``1``: Freeze ``stem``; fine-tune ``layer1..4`` + head.
- ``2``: Freeze ``stem, layer1``; fine-tune ``layer2..4`` + head.
- ``3``: Freeze ``stem, layer1, layer2``; fine-tune ``layer3, layer4`` + head.
- ``4``: Freeze ``stem, layer1, layer2, layer3``; fine-tune ``layer4`` + head.
- ``5``: Freeze entire backbone (``stem..layer4``); train new head only.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights

from src.data.dataset_loader import NUM_CLASSES

DEFAULT_CNN_BACKBONE = "torchvision.models.resnet50"
DEFAULT_PRETRAINED_WEIGHTS = "ResNet50_Weights.IMAGENET1K_V2"

STAGE_NAMES: tuple[str, ...] = ("stem", "layer1", "layer2", "layer3", "layer4")


class ResNet50BreedClassifier(nn.Module):
    """ResNet-50 fine-tuning wrapper with explicit stage-level freezing and 37-class head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        freeze_stages: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not (0 <= freeze_stages <= len(STAGE_NAMES)):
            raise ValueError(
                f"freeze_stages must be in [0, {len(STAGE_NAMES)}], got {freeze_stages}."
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.freeze_stages = int(freeze_stages)
        self.dropout = float(dropout)
        self.weights_name = DEFAULT_PRETRAINED_WEIGHTS if pretrained else "None"

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        in_features = backbone.fc.in_features  # 2048
        backbone.fc = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(in_features, self.num_classes),
        )
        self.backbone = backbone
        self._apply_freezing(self.freeze_stages)

    def _stage_modules(self) -> dict[str, list[nn.Module]]:
        return {
            "stem": [self.backbone.conv1, self.backbone.bn1],
            "layer1": [self.backbone.layer1],
            "layer2": [self.backbone.layer2],
            "layer3": [self.backbone.layer3],
            "layer4": [self.backbone.layer4],
        }

    def _apply_freezing(self, freeze_stages: int) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

        stage_map = self._stage_modules()
        for stage_name in STAGE_NAMES[:freeze_stages]:
            for mod in stage_map[stage_name]:
                for param in mod.parameters():
                    param.requires_grad = False

        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True) -> "ResNet50BreedClassifier":
        """Keep frozen BatchNorm layers in eval mode so running stats stay intact."""
        super().train(mode)
        if mode and self.freeze_stages > 0:
            stage_map = self._stage_modules()
            for stage_name in STAGE_NAMES[: self.freeze_stages]:
                for mod in stage_map[stage_name]:
                    mod.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``[B, 3, 224, 224]`` -> ``[B, num_classes]`` logits."""
        return self.backbone(x)


def build_cnn_classifier(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_stages: int = 0,
    dropout: float = 0.2,
) -> ResNet50BreedClassifier:
    """Factory function to construct the Member 2 ResNet-50 classifier."""
    return ResNet50BreedClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_stages=freeze_stages,
        dropout=dropout,
    )


def get_model_summary(model: ResNet50BreedClassifier) -> dict[str, Any]:
    """Return a structured dictionary of architecture metadata and parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    buffer_elements = sum(b.numel() for b in model.buffers())
    fp32_size_mb = ((total_params + buffer_elements) * 4) / (1024 ** 2)

    frozen_layers = list(STAGE_NAMES[: model.freeze_stages])
    fine_tuned_layers = list(STAGE_NAMES[model.freeze_stages :])

    return {
        "architecture": "ResNet50BreedClassifier",
        "backbone": DEFAULT_CNN_BACKBONE,
        "pretrained_weights": model.weights_name,
        "input_shape": [3, 224, 224],
        "output_shape": [model.num_classes],
        "num_classes": model.num_classes,
        "dropout": model.dropout,
        "head": f"Dropout(p={model.dropout}) -> Linear(2048, {model.num_classes})",
        "freeze_stages": model.freeze_stages,
        "frozen_layers": frozen_layers,
        "fine_tuned_backbone_layers": fine_tuned_layers,
        "new_trainable_layers": ["backbone.fc"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "estimated_fp32_size_mb": round(float(fp32_size_mb), 2),
    }
