"""Dataset wrapper, shared transforms, checkpoint loading, and evaluation for ConvNeXt-Tiny.

Member 4 — Milestone 2 (`src/classification/convnext/predict.py`).

Uses Member 1's exact saved split manifests (`data/splits/{train,val,test}.csv`) and
Member 5's `compute_classification_metrics` (`src/evaluation/classification_metrics.py`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.classification.convnext.model import (
    ConvNeXtTinyBreedClassifier,
    build_convnext_classifier,
)
from src.data.dataset_loader import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    load_breed_mapping,
    load_image_rgb,
    load_split_manifest,
)
from src.evaluation.classification_metrics import compute_classification_metrics

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
INPUT_SIZE: int = 224

AUGMENTATION_STRENGTHS: tuple[str, ...] = ("default", "light", "medium", "strong")


def build_train_transforms(
    input_size: int = INPUT_SIZE,
    aug_strength: str = "default",
) -> transforms.Compose:
    """Build TRAIN augmentation pipeline (224x224 RGB, ImageNet normalization).

    - ``"default"`` / ``"medium"``: Exact Shared Milestone 2 Classifier Protocol
      (``RandomResizedCrop(224, scale=(0.8, 1.0))``, ``RandomHorizontalFlip(0.5)``,
      ``ColorJitter(0.2, 0.2, 0.2, 0.05)``).
    - ``"light"``: Gentler crop ``scale=(0.88, 1.0)`` + flip + mild jitter ``(0.1, 0.1, 0.1, 0.02)``.
    - ``"strong"``: Wider crop ``scale=(0.65, 1.0)`` + flip + ``RandomRotation(15)`` +
      stronger jitter ``(0.3, 0.3, 0.3, 0.08)`` + ``RandomErasing(p=0.15)``.
    """
    strength = str(aug_strength).lower()
    if strength not in AUGMENTATION_STRENGTHS:
        raise ValueError(
            f"Unsupported aug_strength '{aug_strength}'. Expected one of {AUGMENTATION_STRENGTHS}."
        )

    if strength == "light":
        ops: list[Any] = [
            transforms.RandomResizedCrop(input_size, scale=(0.88, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    elif strength in ("default", "medium"):
        ops = [
            transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    else:  # "strong"
        ops = [
            transforms.RandomResizedCrop(input_size, scale=(0.65, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
        ]
    return transforms.Compose(ops)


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


def get_ordered_breed_names(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> list[str]:
    """Return the 37 canonical breed names ordered by 0-indexed class ID ``0..36``."""
    mapping = load_breed_mapping(splits_dir=splits_dir)
    for key in ("label_to_breed", "index_to_breed"):
        if key in mapping:
            idx_map = mapping[key]
            return [str(idx_map[str(i)]) for i in range(NUM_CLASSES)]
    if "breed_to_index" in mapping:
        inv = {int(v): str(k) for k, v in mapping["breed_to_index"].items()}
        return [inv[i] for i in range(NUM_CLASSES)]
    df = load_split_manifest("train", splits_dir=splits_dir)
    pairs = df[["label", "breed_name"]].drop_duplicates().sort_values("label")
    return pairs["breed_name"].astype(str).tolist()


class PetClassificationDataset(Dataset):
    """PyTorch Dataset backed by the official team split manifests in ``data/splits/``."""

    def __init__(
        self,
        split: str,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        splits_dir: str | Path = DEFAULT_SPLITS_DIR,
        transform: transforms.Compose | None = None,
        aug_strength: str = "default",
        indices: Sequence[int] | None = None,
        limit: int | None = None,
    ) -> None:
        self.split = split.lower()
        self.raw_dir = Path(raw_dir)
        self.splits_dir = Path(splits_dir)
        manifest = load_split_manifest(self.split, splits_dir=self.splits_dir)
        if indices is not None:
            manifest = manifest.iloc[list(indices)].reset_index(drop=True)
        elif limit is not None:
            manifest = manifest.iloc[: int(limit)].reset_index(drop=True)
        self.manifest = manifest

        if transform is not None:
            self.transform = transform
        elif self.split == "train":
            self.transform = build_train_transforms(aug_strength=aug_strength)
        else:
            self.transform = build_eval_transforms()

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


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a saved checkpoint or artifact file."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


@torch.inference_mode()
def evaluate_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    criterion: nn.Module | None = None,
    num_classes: int = NUM_CLASSES,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run deterministic evaluation over a DataLoader and return loss, predictions, metrics & timing."""
    dev = torch.device(device)
    model.eval()
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    amp_enabled = bool(use_amp and dev.type == "cuda")

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_ids: list[str] = []
    total_loss = 0.0
    total_count = 0

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for images, labels, image_ids in dataloader:
        images = images.to(dev, non_blocking=True)
        labels_dev = torch.as_tensor(labels, dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            loss = loss_fn(logits, labels_dev)

        batch_n = int(images.shape[0])
        total_loss += float(loss.item()) * batch_n
        total_count += batch_n

        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels_dev.detach().cpu().numpy())
        all_ids.extend(str(x) for x in image_ids)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    logits_arr = np.concatenate(all_logits, axis=0).astype(np.float32)
    y_true = np.concatenate(all_labels, axis=0).astype(np.int64)
    y_pred = np.argmax(logits_arr, axis=1).astype(np.int64)

    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = (exp_scores / np.sum(exp_scores, axis=1, keepdims=True)).astype(np.float32)
    confidences = probs[np.arange(len(y_pred)), y_pred]

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=num_classes,
        elapsed_seconds=elapsed,
    )
    avg_loss = total_loss / max(total_count, 1)

    return {
        "loss": float(avg_loss),
        "metrics": metrics,
        "logits": logits_arr,
        "probs": probs,
        "confidences": confidences,
        "y_true": y_true,
        "y_pred": y_pred,
        "image_ids": all_ids,
        "elapsed_seconds": float(elapsed),
        "inference_ms_per_image": float((elapsed * 1000.0) / max(total_count, 1)),
    }


def load_convnext_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[ConvNeXtTinyBreedClassifier, dict[str, Any], torch.device]:
    """Load a saved ConvNeXt-Tiny checkpoint and return ``(model, metadata, device)``."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"ConvNeXt checkpoint not found: {ckpt_file}")

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(ckpt_file, map_location=resolved_device, weights_only=False)
    config = payload.get("config", payload)
    model = build_convnext_classifier(
        num_classes=int(config.get("num_classes", NUM_CLASSES)),
        pretrained=False,
        freeze_stages=int(config.get("freeze_stages", config.get("freeze_depth", 0))),
        dropout=float(config.get("dropout", 0.2)),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(resolved_device)
    model.eval()
    metadata = {k: v for k, v in payload.items() if k != "model_state_dict"}
    return model, metadata, resolved_device


@torch.inference_mode()
def predict_image(
    model: nn.Module,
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
        names = get_ordered_breed_names(splits_dir)
        breed_name = names[label]
    except (FileNotFoundError, IndexError):
        pass
    return {
        "pred_label": label,
        "pred_breed": breed_name,
        "confidence": float(conf.item()),
    }
