"""COCO-pretrained torchvision Mask R-CNN model builder and architecture introspection.

Uses `maskrcnn_resnet50_fpn_v2` initialized with `MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT`
(COCO_V1) and replaces the 91-class COCO box and mask prediction heads with 2-class heads:
    class 0 -> background
    class 1 -> pet (single foreground class)
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

NUM_INSTANCE_CLASSES = 2
INSTANCE_CLASS_NAMES = ("background", "pet")
DEFAULT_MIN_SIZE = 480
DEFAULT_MAX_SIZE = 640

BACKBONE_STAGE_ORDER = ("conv1+bn1", "layer1", "layer2", "layer3", "layer4")


def build_pet_mask_rcnn(
    num_classes: int = NUM_INSTANCE_CLASSES,
    pretrained: bool = True,
    trainable_backbone_layers: int = 3,
    min_size: int = DEFAULT_MIN_SIZE,
    max_size: int = DEFAULT_MAX_SIZE,
    box_score_thresh: float = 0.05,
) -> nn.Module:
    """Build a 2-class COCO-pretrained Mask R-CNN (`maskrcnn_resnet50_fpn_v2`) detector/segmenter.

    Args:
        num_classes: Number of classes including background (`2` = background + pet).
        pretrained: If `True`, loads `MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT` (COCO_V1).
        trainable_backbone_layers: Number of top ResNet-50 stages (`0..5`) unfrozen for fine-tuning.
            When `pretrained=False`, torchvision leaves all 5 stages trainable unless frozen explicitly,
            so we explicitly apply the same `0..5` stage-freezing rule in both modes for deterministic tests.
        min_size: Shorter-side resize target inside `GeneralizedRCNNTransform` (default `480`,
            matching native Oxford-IIIT Pet ~330x500 image scale).
        max_size: Longer-side cap inside `GeneralizedRCNNTransform` (default `640`).
        box_score_thresh: Minimum detection score retained by RoI heads before NMS.
    """
    if not (0 <= trainable_backbone_layers <= 5):
        raise ValueError(f"trainable_backbone_layers must be in [0, 5], got {trainable_backbone_layers}")

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn_v2(
        weights=weights,
        weights_backbone=None,
        trainable_backbone_layers=trainable_backbone_layers if pretrained else None,
        min_size=min_size,
        max_size=max_size,
        box_score_thresh=box_score_thresh,
    )

    # Apply explicit ResNet-50 body freezing even when pretrained=False so unit tests behave identically
    layers_to_train = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_backbone_layers]
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad_(any(name.startswith(layer) for layer in layers_to_train))

    # Replace 91-class COCO Fast R-CNN box predictor with 2-class predictor (background + pet)
    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    # Replace 91-class COCO Mask R-CNN convtranspose predictor with 2-class mask head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def get_instance_model_summary(
    model: nn.Module,
    trainable_backbone_layers: int | None = None,
) -> dict[str, Any]:
    """Return parameter counts, FP32 size, and frozen/fine-tuned/new head breakdown for reporting."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    stage_groups = [
        ("stem (conv1+bn1)", ["conv1", "bn1"]),
        ("layer1", ["layer1"]),
        ("layer2", ["layer2"]),
        ("layer3", ["layer3"]),
        ("layer4", ["layer4"]),
    ]
    frozen_backbone_stages: list[str] = []
    fine_tuned_backbone_stages: list[str] = []
    for label, prefixes in stage_groups:
        params = [
            p
            for n, p in model.backbone.body.named_parameters()
            if any(n.startswith(pref) for pref in prefixes)
        ]
        if params and any(p.requires_grad for p in params):
            fine_tuned_backbone_stages.append(label)
        else:
            frozen_backbone_stages.append(label)

    box_head_params = sum(p.numel() for p in model.roi_heads.box_predictor.parameters())
    mask_head_params = sum(p.numel() for p in model.roi_heads.mask_predictor.parameters())

    min_sz = getattr(model.transform, "min_size", (DEFAULT_MIN_SIZE,))
    max_sz = getattr(model.transform, "max_size", DEFAULT_MAX_SIZE)

    return {
        "architecture": "MaskRCNN_ResNet50_FPN_V2",
        "backbone": "ResNet-50 + Feature Pyramid Network v2 (P2-P6)",
        "pretrained_weights": "MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 (DEFAULT)",
        "num_classes": int(model.roi_heads.box_predictor.cls_score.out_features),
        "class_names": list(INSTANCE_CLASS_NAMES),
        "transform_resize": f"GeneralizedRCNNTransform(min_size={list(min_sz)}, max_size={max_sz})",
        "trainable_backbone_layers": trainable_backbone_layers,
        "frozen_backbone_stages": frozen_backbone_stages,
        "fine_tuned_backbone_stages": fine_tuned_backbone_stages,
        "fine_tuned_detection_modules": [
            "backbone.fpn",
            "rpn.head",
            "roi_heads.box_head",
            "roi_heads.mask_head",
        ],
        "new_replaced_heads": {
            "box_predictor": "FastRCNNPredictor(1024 -> 2 classes + 8 box deltas)",
            "mask_predictor": "MaskRCNNPredictor(256 -> 256 ConvTranspose2d 2x2 + 1x1 Conv2d -> 2 classes)",
            "new_head_params": int(box_head_params + mask_head_params),
        },
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "estimated_fp32_size_mb": round(total_params * 4 / (1024 * 1024), 2),
    }
