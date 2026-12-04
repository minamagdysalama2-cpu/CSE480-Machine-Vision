"""Frozen pretrained transformer feature extraction."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models import ViT_B_16_Weights, vit_b_16


MODEL_NAME = "vit_b_16"
WEIGHTS = "IMAGENET1K_V1"


def build_transformer_backbone(
    device: str | torch.device | None = None,
) -> tuple[
    torch.nn.Module,
    Callable[[Image.Image], torch.Tensor],
    torch.device,
]:
    """Create a frozen ViT-B/16 without its classification head."""
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    weights = ViT_B_16_Weights.IMAGENET1K_V1
    model = vit_b_16(weights=weights)
    model.heads = torch.nn.Identity()
    model.eval()
    model.to(selected_device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    transform = weights.transforms()
    return model, transform, selected_device


def extract_image_feature(
    model: torch.nn.Module,
    transform: Callable[[Image.Image], torch.Tensor],
    image: Image.Image | np.ndarray,
    device: str | torch.device,
) -> np.ndarray:
    """Extract one finite one-dimensional feature vector from one image."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        feature = model(tensor)
    if feature.ndim != 2 or feature.shape[0] != 1:
        raise RuntimeError(
            f"Backbone returned shape {tuple(feature.shape)}; expected [1, D]"
        )
    vector = feature.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if not np.all(np.isfinite(vector)):
        raise RuntimeError("Backbone returned NaN or infinite feature values")
    return vector


def extract_transformer_features(
    image_paths: Sequence[str | Path],
    image_ids: Sequence[str],
    labels: Sequence[int],
    split: str,
    cache_dir: str | Path,
    device: str | torch.device | None = None,
    batch_size: int = 32,
    backbone: tuple[
        torch.nn.Module,
        Callable[[Image.Image], torch.Tensor],
        torch.device,
    ]
    | None = None,
) -> dict:
    """Extract and cache aligned transformer features for a split."""
    if not (len(image_paths) == len(image_ids) == len(labels)):
        raise ValueError("image_paths, image_ids and labels must have equal lengths")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if backbone is not None and device is not None:
        raise ValueError("device cannot be provided with a prebuilt backbone")

    started = time.perf_counter()
    model, transform, selected_device = (
        backbone if backbone is not None else build_transformer_backbone(device)
    )
    matrix = np.empty((len(image_paths), 768), dtype=np.float32)

    for start in range(0, len(image_paths), batch_size):
        end = min(start + batch_size, len(image_paths))
        tensors = []
        for path in image_paths[start:end]:
            with Image.open(path) as image:
                tensors.append(transform(image.convert("RGB")))
        batch = torch.stack(tensors).to(selected_device)
        with torch.inference_mode():
            output = model(batch)
        if output.shape != (end - start, 768):
            raise RuntimeError(
                f"Backbone returned shape {tuple(output.shape)}; expected "
                f"({end - start}, 768)"
            )
        batch_features = output.detach().cpu().numpy().astype(
            np.float32, copy=False
        )
        if not np.all(np.isfinite(batch_features)):
            raise RuntimeError("Backbone returned NaN or infinite feature values")
        matrix[start:end] = batch_features

    elapsed = time.perf_counter() - started
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise RuntimeError("Invalid transformer feature matrix")
    if matrix.shape != (len(image_paths), 768):
        raise RuntimeError(
            f"Backbone returned matrix shape {matrix.shape}; expected "
            f"({len(image_paths)}, 768)"
        )

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    np.save(cache_path / f"{split}_features.npy", matrix)
    np.save(cache_path / f"{split}_labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(cache_path / f"{split}_image_ids.npy", np.asarray(image_ids))

    metadata = {
        "model": MODEL_NAME,
        "weights": WEIGHTS,
        "library": "torchvision",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "feature_layer": "ViT encoder output before classification head",
        "feature_dimension": int(matrix.shape[1]),
        "input_size": [224, 224],
        "normalization": "ImageNet weights.transforms()",
        "classification_head_removed": True,
        "gradients_disabled": True,
        "split": split,
        "batch_size": batch_size,
        "backbone_reused": backbone is not None,
        "elapsed_seconds": elapsed,
        "seconds_per_image": elapsed / max(len(image_paths), 1),
        "image_ids": list(image_ids),
    }
    with (cache_path / f"{split}_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2)

    return metadata

