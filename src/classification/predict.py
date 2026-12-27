"""Unified checkpoint loading and inference entry points for Milestone 2 classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.classification.convnext.predict import (
    PetClassificationDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_file_sha256,
    evaluate_classifier,
    get_ordered_breed_names,
    load_convnext_checkpoint,
    predict_image,
)
from src.classification.models import build_classifier
from src.data.dataset_loader import NUM_CLASSES


def load_classifier_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any], torch.device]:
    """Load any saved Milestone 2 classifier checkpoint (ResNet-50, ViT-B/16, or ConvNeXt-Tiny)."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {ckpt_file}")

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(ckpt_file, map_location=resolved_device, weights_only=False)
    config = payload.get("config", payload)
    arch = str(payload.get("arch", config.get("arch", "convnext_tiny"))).lower()

    if "freeze_depth" in config:
        freeze_depth = int(config["freeze_depth"])
    elif "freeze_stages" in config:
        freeze_depth = int(config["freeze_stages"])
    elif "freeze_encoder_blocks" in config:
        freeze_depth = int(config["freeze_encoder_blocks"])
    else:
        freeze_depth = int(payload.get("freeze_encoder_blocks", 0))

    model = build_classifier(
        arch=arch,
        num_classes=int(payload.get("num_classes", config.get("num_classes", NUM_CLASSES))),
        pretrained=False,
        freeze_depth=freeze_depth,
        dropout=float(config.get("dropout", payload.get("dropout", 0.2))),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(resolved_device)
    model.eval()
    metadata = {k: v for k, v in payload.items() if k != "model_state_dict"}
    return model, metadata, resolved_device


__all__ = [
    "PetClassificationDataset",
    "build_eval_transforms",
    "build_train_transforms",
    "compute_file_sha256",
    "evaluate_classifier",
    "get_ordered_breed_names",
    "load_classifier_checkpoint",
    "load_convnext_checkpoint",
    "predict_image",
]
