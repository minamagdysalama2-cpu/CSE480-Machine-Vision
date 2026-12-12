"""Encoder-decoder semantic segmentation model (ResNet-34 U-Net) for Oxford-IIIT Pet.

Architecture summary:
- Encoder: ImageNet-pretrained ResNet-34 (``torchvision.models.resnet34``,
  weights ``ResNet34_Weights.IMAGENET1K_V1``) producing 5 multi-scale feature maps:
    * enc0 (conv1 + bn1 + relu): [B,  64, 128, 128] (stride 2)
    * enc1 (maxpool + layer1):   [B,  64,  64,  64] (stride 4)
    * enc2 (layer2):             [B, 128,  32,  32] (stride 8)
    * enc3 (layer3):             [B, 256,  16,  16] (stride 16)
    * enc4 (layer4, bottleneck): [B, 512,   8,   8] (stride 32)
- Decoder: Custom U-Net upsampling path with skip connections at strides 16, 8, 4, 2,
  followed by final 2x upsampling to full 256x256 resolution and a 1x1 conv head.
- Output: Unnormalized per-pixel logits of shape ``[B, 3, H, W]`` corresponding to
  the canonical 0-indexed trimap classes ``{0: pet, 1: background, 2: border}``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

NUM_SEGMENTATION_CLASSES = 3
DEFAULT_INPUT_SIZE = (256, 256)
ENCODER_WEIGHTS_NAME = "ResNet34_Weights.IMAGENET1K_V1"


class ConvBNReLU(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Bilinear upsampling + encoder skip concatenation + double 3x3 Conv-BN-ReLU."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.conv = ConvBNReLU(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """U-Net encoder-decoder with a ResNet-34 backbone for 3-class trimap segmentation.

    Parameters
    ----------
    num_classes:
        Number of semantic output classes (default 3: pet, background, border).
    pretrained:
        If True, initialize the ResNet-34 encoder with ``IMAGENET1K_V1`` weights.
    freeze_encoder_stages:
        Number of encoder stages to freeze (0..5):
        - 0: fine-tune entire encoder and decoder (all parameters trainable).
        - 1: freeze stem (conv1, bn1).
        - 2: freeze stem + layer1.
        - 3: freeze stem + layer1..layer2.
        - 4: freeze stem + layer1..layer3.
        - 5: freeze entire encoder (only decoder + segmentation head trainable).
    """

    def __init__(
        self,
        num_classes: int = NUM_SEGMENTATION_CLASSES,
        pretrained: bool = True,
        freeze_encoder_stages: int = 0,
    ) -> None:
        super().__init__()
        if not (0 <= freeze_encoder_stages <= 5):
            raise ValueError(
                f"freeze_encoder_stages must be in [0, 5], got {freeze_encoder_stages}."
            )

        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.freeze_encoder_stages = int(freeze_encoder_stages)

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        # Encoder stages
        self.enc_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.enc_pool = backbone.maxpool
        self.enc_layer1 = backbone.layer1  # 64 ch, stride 4
        self.enc_layer2 = backbone.layer2  # 128 ch, stride 8
        self.enc_layer3 = backbone.layer3  # 256 ch, stride 16
        self.enc_layer4 = backbone.layer4  # 512 ch, stride 32 (bottleneck)

        # Decoder stages (newly initialized)
        self.dec4 = DecoderBlock(512, 256, 256)  # stride 16
        self.dec3 = DecoderBlock(256, 128, 128)  # stride 8
        self.dec2 = DecoderBlock(128, 64, 64)    # stride 4
        self.dec1 = DecoderBlock(64, 64, 64)     # stride 2

        # Final 2x upsample to input resolution + refinement + 1x1 classification head
        self.final_refine = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.seg_head = nn.Conv2d(32, self.num_classes, kernel_size=1)

        self._apply_encoder_freezing()

    def _encoder_stage_modules(self) -> list[tuple[str, nn.Module]]:
        return [
            ("enc_stem", self.enc_stem),
            ("enc_layer1", self.enc_layer1),
            ("enc_layer2", self.enc_layer2),
            ("enc_layer3", self.enc_layer3),
            ("enc_layer4", self.enc_layer4),
        ]

    def _apply_encoder_freezing(self) -> None:
        stages = self._encoder_stage_modules()
        for idx, (_name, module) in enumerate(stages):
            trainable = idx >= self.freeze_encoder_stages
            for param in module.parameters():
                param.requires_grad = trainable

    def train(self, mode: bool = True) -> "ResNet34UNet":
        super().train(mode)
        # Keep frozen BatchNorm layers in eval mode so ImageNet running stats do not drift
        if mode and self.freeze_encoder_stages > 0:
            for idx, (_name, module) in enumerate(self._encoder_stage_modules()):
                if idx < self.freeze_encoder_stages:
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]

        e0 = self.enc_stem(x)              # [B,  64, H/2,  W/2]
        e1 = self.enc_layer1(self.enc_pool(e0))  # [B,  64, H/4,  W/4]
        e2 = self.enc_layer2(e1)           # [B, 128, H/8,  W/8]
        e3 = self.enc_layer3(e2)           # [B, 256, H/16, W/16]
        e4 = self.enc_layer4(e3)           # [B, 512, H/32, W/32]

        d4 = self.dec4(e4, e3)             # [B, 256, H/16, W/16]
        d3 = self.dec3(d4, e2)             # [B, 128, H/8,  W/8]
        d2 = self.dec2(d3, e1)             # [B,  64, H/4,  W/4]
        d1 = self.dec1(d2, e0)             # [B,  64, H/2,  W/2]

        out = F.interpolate(d1, size=input_hw, mode="bilinear", align_corners=False)
        out = self.final_refine(out)       # [B,  32, H,    W]
        logits = self.seg_head(out)        # [B,   3, H,    W]
        return logits


def build_semantic_model(
    num_classes: int = NUM_SEGMENTATION_CLASSES,
    pretrained: bool = True,
    freeze_encoder_stages: int = 0,
) -> ResNet34UNet:
    """Factory function constructing the team's Milestone 2 semantic segmentation model."""
    return ResNet34UNet(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_encoder_stages=freeze_encoder_stages,
    )


def get_model_summary(model: ResNet34UNet) -> dict[str, Any]:
    """Return structured architecture metadata and parameter counts for the report."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())

    stages = model._encoder_stage_modules()
    frozen_stage_names = [
        name for idx, (name, _) in enumerate(stages) if idx < model.freeze_encoder_stages
    ]
    finetuned_stage_names = [
        name for idx, (name, _) in enumerate(stages) if idx >= model.freeze_encoder_stages
    ]

    return {
        "architecture": "ResNet34UNet",
        "encoder": "torchvision.models.resnet34",
        "pretrained_weights": ENCODER_WEIGHTS_NAME if model.pretrained else "none",
        "decoder": "Custom 4-stage U-Net bilinear upsampling decoder + skip connections (strides 16,8,4,2) + 3x3 refine",
        "head": f"Conv2d(32, {model.num_classes}, kernel_size=1)",
        "input_shape": [3, DEFAULT_INPUT_SIZE[0], DEFAULT_INPUT_SIZE[1]],
        "output_shape": [model.num_classes, DEFAULT_INPUT_SIZE[0], DEFAULT_INPUT_SIZE[1]],
        "num_classes": model.num_classes,
        "class_names": ["pet", "background", "border"],
        "freeze_encoder_stages": model.freeze_encoder_stages,
        "frozen_layers": frozen_stage_names,
        "fine_tuned_encoder_layers": finetuned_stage_names,
        "new_trainable_layers": ["dec4", "dec3", "dec2", "dec1", "final_refine", "seg_head"],
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "estimated_fp32_size_mb": round((param_bytes + buffer_bytes) / (1024.0 ** 2), 2),
    }
