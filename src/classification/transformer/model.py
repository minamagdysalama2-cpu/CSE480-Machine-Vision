"""Pretrained Vision Transformer classifier for 37-breed Oxford-IIIT Pet recognition.

Member 3 — Milestone 2 (`src/classification/transformer/model.py`).

Architecture summary (default `vit_b_16`):
- Pretrained backbone: ``torchvision.models.vit_b_16`` initialized with
  ``ViT_B_16_Weights.IMAGENET1K_V1`` ( directly comparable to Member 3's Milestone 1
  frozen ``ViT-B/16`` feature extractor).
- Input tensor: ImageNet-normalized RGB ``[B, 3, 224, 224]``.
- Patch projection & tokenization:
    * ``conv_proj``: ``Conv2d(3, 768, kernel_size=16, stride=16)`` -> ``14x14 = 196`` patch tokens.
    * Prepend learnable ``class_token`` ``[1, 1, 768]`` + ``encoder.pos_embedding`` ``[1, 197, 768]``.
- Transformer encoder:
    * 12 Transformer encoder blocks (``encoder.layers.encoder_layer_0`` .. ``encoder_layer_11``),
      each with 12-head Multi-Head Self-Attention (``hidden_dim=768``) and MLP (``mlp_dim=3072``).
    * Final ``encoder.ln`` LayerNorm on the ``[CLS]`` token representation ``[B, 768]``.
- New classification head:
    * Replaces the 1000-class ImageNet head with ``Dropout(p) -> Linear(768, 37)`` producing
      unnormalized 37-breed logits ``[B, 37]``.

Also supports ``arch="swin_t"`` (``Swin_T_Weights.IMAGENET1K_V1``) with 4 hierarchical
Swin Transformer stages for modular experimentation.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision.models import (
    Swin_T_Weights,
    ViT_B_16_Weights,
    swin_t,
    vit_b_16,
)

from src.data import NUM_CLASSES

NUM_BREED_CLASSES: int = NUM_CLASSES  # 37
DEFAULT_INPUT_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

SUPPORTED_ARCHS: tuple[str, ...] = ("vit_b_16", "swin_t")

# Shared Milestone 2 classification protocol used across CNN, Transformer, and 3rd classifier
COMMON_CLASSIFICATION_PROTOCOL: dict[str, Any] = {
    "input_size": [224, 224],
    "eval_resize_shorter_side": 256,
    "normalization": {
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
    },
    "train_augmentation": (
        "RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.90, 1.11)) + "
        "RandomHorizontalFlip(p=0.5) + "
        "ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)"
    ),
    "eval_preprocessing": "Resize(256, bilinear) + CenterCrop(224) + ImageNet Normalize",
    "loss": "CrossEntropyLoss",
    "optimizer": "AdamW (weight_decay=1e-4)",
    "scheduler": "CosineAnnealingLR (T_max=max_epochs, eta_min=1e-6)",
    "batch_size": 32,
    "max_epochs": 15,
    "early_stopping_metric": "val_accuracy (tie-breaker: val_macro_f1, -val_loss)",
    "early_stopping_patience": 4,
    "max_initial_trials_per_model": 8,
    "seed": 42,
}


class TransformerClassifier(nn.Module):
    """ImageNet-pretrained Vision Transformer adapted for 37-class breed classification.

    Parameters
    ----------
    arch:
        Backbone identifier: ``"vit_b_16"`` (default, 12 encoder blocks, 768-D) or
        ``"swin_t"`` (4 hierarchical Swin stages, 768-D).
    num_classes:
        Number of target breed classes (default ``37``).
    pretrained:
        If True, loads pinned ``IMAGENET1K_V1`` weights from ``torchvision.models``.
    freeze_encoder_blocks:
        Number of early encoder blocks/stages to freeze:
        - For ``vit_b_16`` (0..12):
            * ``0``: full fine-tuning (patch projection + all 12 blocks + head trainable).
            * ``1..11``: freeze ``conv_proj``, ``class_token``, ``pos_embedding``, and the
              first ``freeze_encoder_blocks`` encoder layers; fine-tune the remaining top
              ``12 - freeze_encoder_blocks`` blocks, ``encoder.ln``, and the 37-class head.
            * ``12``: linear probe (freeze entire backbone including ``encoder.ln`` or keep
              only final head trainable; here patch projection + all 12 blocks are frozen and
              ``encoder.ln`` + 37-class head are trainable when ``freeze_final_norm=False``,
              or strictly head-only when ``freeze_final_norm=True``).
        - For ``swin_t`` (0..4): number of hierarchical Swin stages (0..4) to freeze.
    dropout:
        Dropout probability applied immediately before the final 37-class linear projection.
    freeze_final_norm:
        If True when all blocks are frozen, also freezes the final encoder LayerNorm so only
        the newly attached linear head has trainable parameters.
    """

    def __init__(
        self,
        arch: str = "vit_b_16",
        num_classes: int = NUM_BREED_CLASSES,
        pretrained: bool = True,
        freeze_encoder_blocks: int = 0,
        dropout: float = 0.1,
        freeze_final_norm: bool = False,
    ) -> None:
        super().__init__()
        arch_lower = arch.lower()
        if arch_lower not in SUPPORTED_ARCHS:
            raise ValueError(
                f"Unsupported transformer arch '{arch}'. Expected one of {SUPPORTED_ARCHS}."
            )
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.arch = arch_lower
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.dropout_p = float(dropout)
        self.freeze_final_norm = bool(freeze_final_norm)

        if self.arch == "vit_b_16":
            self.max_blocks = 12
            if not (0 <= freeze_encoder_blocks <= self.max_blocks):
                raise ValueError(
                    f"freeze_encoder_blocks for vit_b_16 must be in [0, 12], got {freeze_encoder_blocks}."
                )
            self.freeze_encoder_blocks = int(freeze_encoder_blocks)
            weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
            self.weights_name = (
                "ViT_B_16_Weights.IMAGENET1K_V1" if pretrained else "None (random_init)"
            )
            backbone = vit_b_16(weights=weights)
            in_features = int(backbone.heads.head.in_features)
            backbone.heads = self._make_head(in_features, self.num_classes, self.dropout_p)
            self.backbone = backbone
            self.hidden_dim = in_features
        else:
            self.max_blocks = 4
            if not (0 <= freeze_encoder_blocks <= self.max_blocks):
                raise ValueError(
                    f"freeze_encoder_blocks for swin_t must be in [0, 4], got {freeze_encoder_blocks}."
                )
            self.freeze_encoder_blocks = int(freeze_encoder_blocks)
            weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
            self.weights_name = (
                "Swin_T_Weights.IMAGENET1K_V1" if pretrained else "None (random_init)"
            )
            backbone = swin_t(weights=weights)
            in_features = int(backbone.head.in_features)
            backbone.head = self._make_head(in_features, self.num_classes, self.dropout_p)
            self.backbone = backbone
            self.hidden_dim = in_features

        self._apply_freezing_policy()

    @staticmethod
    def _make_head(in_features: int, num_classes: int, dropout: float) -> nn.Sequential:
        layers: list[nn.Module] = []
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        linear = nn.Linear(in_features, num_classes)
        nn.init.trunc_normal_(linear.weight, std=0.02)
        if linear.bias is not None:
            nn.init.zeros_(linear.bias)
        layers.append(linear)
        return nn.Sequential(*layers)

    def _swin_stage_groups(self) -> list[tuple[str, list[nn.Module]]]:
        # torchvision swin_t.features has 8 sequential entries:
        # [0: patch_embed, 1: stage1], [2: merging, 3: stage2],
        # [4: merging, 5: stage3], [6: merging, 7: stage4]
        feats = self.backbone.features
        return [
            ("stage1_patch_and_blocks", [feats[0], feats[1]]),
            ("stage2_merge_and_blocks", [feats[2], feats[3]]),
            ("stage3_merge_and_blocks", [feats[4], feats[5]]),
            ("stage4_merge_and_blocks", [feats[6], feats[7]]),
        ]

    def _apply_freezing_policy(self) -> None:
        # Start with everything trainable, then freeze requested early components
        for param in self.backbone.parameters():
            param.requires_grad = True

        if self.arch == "vit_b_16":
            if self.freeze_encoder_blocks > 0:
                # Freeze patch projection + class token + positional embedding
                for param in self.backbone.conv_proj.parameters():
                    param.requires_grad = False
                self.backbone.class_token.requires_grad = False
                self.backbone.encoder.pos_embedding.requires_grad = False

                for idx in range(self.freeze_encoder_blocks):
                    block = self.backbone.encoder.layers[idx]
                    for param in block.parameters():
                        param.requires_grad = False

                if (
                    self.freeze_encoder_blocks == self.max_blocks
                    and self.freeze_final_norm
                ):
                    for param in self.backbone.encoder.ln.parameters():
                        param.requires_grad = False
        else:
            groups = self._swin_stage_groups()
            for idx in range(self.freeze_encoder_blocks):
                for mod in groups[idx][1]:
                    for param in mod.parameters():
                        param.requires_grad = False
            if (
                self.freeze_encoder_blocks == self.max_blocks
                and self.freeze_final_norm
            ):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True) -> "TransformerClassifier":
        """Put trainable layers in train mode while keeping frozen blocks in eval mode."""
        super().train(mode)
        if mode and self.freeze_encoder_blocks > 0:
            if self.arch == "vit_b_16":
                self.backbone.conv_proj.eval()
                for idx in range(self.freeze_encoder_blocks):
                    self.backbone.encoder.layers[idx].eval()
                if (
                    self.freeze_encoder_blocks == self.max_blocks
                    and self.freeze_final_norm
                ):
                    self.backbone.encoder.ln.eval()
            else:
                groups = self._swin_stage_groups()
                for idx in range(self.freeze_encoder_blocks):
                    for mod in groups[idx][1]:
                        mod.eval()
                if (
                    self.freeze_encoder_blocks == self.max_blocks
                    and self.freeze_final_norm
                ):
                    self.backbone.norm.eval()
        return self

    def get_layer_breakdown(self) -> dict[str, list[str]]:
        """Return explicit lists of frozen, fine-tuned pretrained, and newly attached layers."""
        frozen: list[str] = []
        fine_tuned: list[str] = []
        new_layers: list[str] = []

        if self.arch == "vit_b_16":
            if self.freeze_encoder_blocks > 0:
                frozen.extend(["conv_proj", "class_token", "encoder.pos_embedding"])
            else:
                fine_tuned.extend(["conv_proj", "class_token", "encoder.pos_embedding"])

            for idx in range(self.max_blocks):
                name = f"encoder.layers.encoder_layer_{idx}"
                if idx < self.freeze_encoder_blocks:
                    frozen.append(name)
                else:
                    fine_tuned.append(name)

            if self.freeze_encoder_blocks == self.max_blocks and self.freeze_final_norm:
                frozen.append("encoder.ln")
            else:
                fine_tuned.append("encoder.ln")

            new_layers.append(
                f"heads (Dropout(p={self.dropout_p}) -> Linear({self.hidden_dim}, {self.num_classes}))"
                if self.dropout_p > 0
                else f"heads (Linear({self.hidden_dim}, {self.num_classes}))"
            )
        else:
            groups = self._swin_stage_groups()
            for idx, (stage_name, _) in enumerate(groups):
                if idx < self.freeze_encoder_blocks:
                    frozen.append(stage_name)
                else:
                    fine_tuned.append(stage_name)
            if self.freeze_encoder_blocks == self.max_blocks and self.freeze_final_norm:
                frozen.append("norm")
            else:
                fine_tuned.append("norm")
            new_layers.append(
                f"head (Dropout(p={self.dropout_p}) -> Linear({self.hidden_dim}, {self.num_classes}))"
                if self.dropout_p > 0
                else f"head (Linear({self.hidden_dim}, {self.num_classes}))"
            )

        return {
            "frozen_pretrained_layers": frozen,
            "fine_tuned_pretrained_layers": fine_tuned,
            "new_attached_head_layers": new_layers,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute 37-breed logits ``[B, num_classes]`` from ``[B, 3, 224, 224]`` inputs."""
        return self.backbone(x)


def build_transformer_classifier(
    arch: str = "vit_b_16",
    num_classes: int = NUM_BREED_CLASSES,
    pretrained: bool = True,
    freeze_encoder_blocks: int = 0,
    dropout: float = 0.1,
    freeze_final_norm: bool = False,
) -> TransformerClassifier:
    """Factory helper for constructing :class:`TransformerClassifier`."""
    return TransformerClassifier(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_encoder_blocks=freeze_encoder_blocks,
        dropout=dropout,
        freeze_final_norm=freeze_final_norm,
    )


def get_transformer_model_summary(model: TransformerClassifier) -> dict[str, Any]:
    """Compute parameter counts, FP32 size in MB, and layer freezing breakdown."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    fp32_size_mb = (total_params * 4) / (1024.0 * 1024.0)
    breakdown = model.get_layer_breakdown()

    return {
        "architecture": model.arch,
        "backbone_library": f"torchvision.models.{model.arch}",
        "pretrained_weights": model.weights_name,
        "input_shape": [3, DEFAULT_INPUT_SIZE[0], DEFAULT_INPUT_SIZE[1]],
        "output_shape": [model.num_classes],
        "num_classes": model.num_classes,
        "hidden_dim": model.hidden_dim,
        "total_encoder_blocks": model.max_blocks,
        "freeze_encoder_blocks": model.freeze_encoder_blocks,
        "freeze_final_norm": model.freeze_final_norm,
        "dropout": model.dropout_p,
        "frozen_pretrained_layers": breakdown["frozen_pretrained_layers"],
        "fine_tuned_pretrained_layers": breakdown["fine_tuned_pretrained_layers"],
        "new_attached_head_layers": breakdown["new_attached_head_layers"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "trainable_ratio": round(float(trainable_params) / max(total_params, 1), 6),
        "estimated_fp32_size_mb": round(fp32_size_mb, 2),
    }
