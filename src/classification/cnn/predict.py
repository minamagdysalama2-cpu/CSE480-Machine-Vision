"""Dataset wrapper, shared transforms, checkpoint loading, and inference for ResNet-50.

Uses the exact team split manifests from ``src.data.dataset_loader`` without
creating any private splits or shuffling manifest order during evaluation.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.classification.cnn.model import ResNet50BreedClassifier, build_cnn_classifier
from src.data.dataset_loader import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    load_breed_mapping,
    load_image_rgb,
    load_split_manifest,
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
INPUT_SIZE: int = 224


def build_train_transforms(input_size: int = INPUT_SIZE) -> transforms.Compose:
    """Shared Milestone 2 TRAIN augmentation pipeline (224x224 RGB, ImageNet norm)."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(input_size: int = INPUT_SIZE) -> transforms.Compose:
    """Shared Milestone 2 deterministic VAL/TEST transform pipeline."""
    resize_shorter = int(round(input_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_shorter),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PetClassificationDataset(Dataset):
    """PyTorch Dataset backed by the official team split manifests in ``data/splits/``."""

    def __init__(
        self,
        split: str,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        splits_dir: str | Path = DEFAULT_SPLITS_DIR,
        transform: transforms.Compose | None = None,
        limit: int | None = None,
    ) -> None:
        self.split = split.lower()
        self.raw_dir = Path(raw_dir)
        self.splits_dir = Path(splits_dir)
        self.manifest = load_split_manifest(self.split, splits_dir=self.splits_dir)
        if limit is not None:
            self.manifest = self.manifest.iloc[: int(limit)].reset_index(drop=True)
        self.transform = (
            transform
            if transform is not None
            else (
                build_train_transforms()
                if self.split == "train"
                else build_eval_transforms()
            )
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.manifest.iloc[idx]
        img_path = self.raw_dir / str(row["image_relpath"])
        rgb = load_image_rgb(img_path)
        pil_img = Image.fromarray(rgb, mode="RGB")
        tensor = self.transform(pil_img)
        label = int(row["label"])
        image_id = str(row["image_id"])
        return tensor, label, image_id


def load_cnn_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[ResNet50BreedClassifier, dict[str, Any], torch.device]:
    """Load a saved ResNet-50 checkpoint and return ``(model, metadata, device)``."""
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = torch.load(Path(checkpoint_path), map_location=resolved_device, weights_only=False)
    config = ckpt.get("config", {})
    model = build_cnn_classifier(
        num_classes=int(config.get("num_classes", NUM_CLASSES)),
        pretrained=False,
        freeze_stages=int(config.get("freeze_stages", 0)),
        dropout=float(config.get("dropout", 0.2)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    metadata = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, metadata, resolved_device


@torch.no_grad()
def predict_image(
    model: ResNet50BreedClassifier,
    rgb_image: np.ndarray,
    device: torch.device | str | None = None,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
) -> dict[str, Any]:
    """Predict breed label and confidence for a single RGB uint8 image ``(H, W, 3)``."""
    resolved_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    model.eval()
    pil_img = Image.fromarray(np.asarray(rgb_image, dtype=np.uint8), mode="RGB")
    x = build_eval_transforms()(pil_img).unsqueeze(0).to(resolved_device)
    logits = model(x)
    probs = torch.softmax(logits, dim=-1)[0]
    conf, pred_idx = torch.max(probs, dim=0)
    label = int(pred_idx.item())
    breed_name = str(label)
    try:
        mapping = load_breed_mapping(splits_dir)
        breed_name = mapping["label_to_breed"].get(str(label), str(label))
    except FileNotFoundError:
        pass
    return {
        "pred_label": label,
        "pred_breed": breed_name,
        "confidence": float(conf.item()),
    }


@torch.no_grad()
def predict_split(
    model: ResNet50BreedClassifier,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run deterministic inference over a DataLoader and return predictions & timing."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []
    all_ids: list[str] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for images, labels, image_ids in dataloader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=-1)
        confs, preds = torch.max(probs, dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())
        all_confs.append(confs.cpu().numpy())
        all_ids.extend(list(image_ids))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    y_pred = np.concatenate(all_preds).astype(np.int64)
    y_true = np.concatenate(all_labels).astype(np.int64)
    confidences = np.concatenate(all_confs).astype(np.float32)

    return {
        "image_ids": all_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confidences,
        "elapsed_seconds": float(elapsed),
        "ms_per_image": float((elapsed * 1000.0) / max(len(y_true), 1)),
    }


@torch.no_grad()
def benchmark_inference(
    model: ResNet50BreedClassifier,
    device: torch.device,
    batch_size: int = 32,
    num_batches: int = 10,
    use_amp: bool = True,
) -> float:
    """Measure average inference latency (ms/image) on synthetic 224x224 batches."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    dummy = torch.randn(batch_size, 3, INPUT_SIZE, INPUT_SIZE, device=device)

    for _ in range(3):
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(num_batches):
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return float((elapsed * 1000.0) / (batch_size * num_batches))
