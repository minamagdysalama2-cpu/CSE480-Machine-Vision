"""Paired 256x256 segmentation data pipeline, metrics, inference, and figures (Member 1, Milestone 2).

Conventions:
- Uses Member 1's exact saved split manifests under ``data/splits/`` via ``OxfordPetDataset``.
- Images are resized to ``256x256`` with bilinear/area interpolation and normalized
  with ImageNet mean/std (image ONLY — mask class IDs are never normalized or blended).
- Trimap masks are ALWAYS resized to ``256x256`` with nearest-neighbour interpolation
  (``cv2.INTER_NEAREST``) so discrete class IDs ``{0: pet, 1: background, 2: border}``
  remain strictly intact.
- Provides per-image TEST predictions and pet-class IoU indexed by exact ``image_id``
  so Member 5 can compare semantic vs. instance segmentation on identical TEST images.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    TRIMAP_CLASS_NAMES,
    OxfordPetDataset,
)
from src.preprocessing.resizing import resize_image, resize_mask
from src.segmentation.semantic.model import (
    DEFAULT_INPUT_SIZE,
    NUM_SEGMENTATION_CLASSES,
    ResNet34UNet,
    build_semantic_model,
    get_model_summary,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Paired Image-Mask Transforms & PyTorch Dataset
# ---------------------------------------------------------------------------


def preprocess_segmentation_pair(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    size: tuple[int, int] = DEFAULT_INPUT_SIZE,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply paired 256x256 resizing, optional identical geometric augmentation, and ImageNet norm.

    Parameters
    ----------
    image_rgb:
        Input RGB ``uint8`` array ``(H, W, 3)``. Left unmodified.
    mask:
        Optional 2D ``uint8`` 0-indexed trimap mask ``(H, W)`` with values in ``{0, 1, 2}``.
    size:
        Target ``(height, width)``, default ``(256, 256)``.
    augment:
        If True (TRAIN only), applies paired random horizontal flip, paired mild
        random crop-and-resize (mask strictly nearest-neighbour), and image-only
        brightness/contrast jitter.
    rng:
        Optional NumPy random generator for deterministic testing.

    Returns
    -------
    image_tensor : torch.Tensor
        ImageNet-normalized ``float32`` tensor of shape ``[3, H, W]``.
    mask_tensor : torch.Tensor | None
        ``int64`` tensor of shape ``[H, W]`` with values strictly in ``{0, 1, 2}``,
        or ``None`` if ``mask`` was ``None``.
    """
    gen = rng if rng is not None else np.random.default_rng()

    img = resize_image(image_rgb, size=size, interpolation="auto")
    msk = resize_mask(mask, size=size) if mask is not None else None

    if augment:
        # 1. Paired horizontal flip (p=0.5)
        if float(gen.random()) < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            if msk is not None:
                msk = np.ascontiguousarray(msk[:, ::-1])

        # 2. Paired mild random resized crop (scale in [0.85, 1.0], p=0.5)
        if float(gen.random()) < 0.5:
            h, w = img.shape[:2]
            scale = float(gen.uniform(0.85, 1.0))
            crop_h = max(16, int(round(h * scale)))
            crop_w = max(16, int(round(w * scale)))
            top = int(gen.integers(0, h - crop_h + 1)) if h > crop_h else 0
            left = int(gen.integers(0, w - crop_w + 1)) if w > crop_w else 0
            img = resize_image(
                img[top : top + crop_h, left : left + crop_w],
                size=size,
                interpolation="bilinear",
            )
            if msk is not None:
                msk = resize_mask(
                    msk[top : top + crop_h, left : left + crop_w],
                    size=size,
                )

        # 3. Image-only light brightness/contrast jitter (never modifies mask!)
        if float(gen.random()) < 0.5:
            alpha = float(gen.uniform(0.88, 1.12))  # contrast
            beta = float(gen.uniform(-12.0, 12.0))  # brightness
            img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
                np.uint8
            )

    # ImageNet normalization on image ONLY
    img_f = img.astype(np.float32) / 255.0
    img_norm = (img_f - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
    image_tensor = torch.from_numpy(np.ascontiguousarray(img_norm.transpose(2, 0, 1)))

    mask_tensor: torch.Tensor | None = None
    if msk is not None:
        unique_vals = set(np.unique(msk).tolist())
        if not unique_vals.issubset({0, 1, 2}):
            raise ValueError(
                f"Corrupted mask class IDs {sorted(unique_vals)} after transform; "
                "expected subset of {0, 1, 2}."
            )
        mask_tensor = torch.from_numpy(np.ascontiguousarray(msk.astype(np.int64)))

    return image_tensor, mask_tensor


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized ``[3, H, W]`` tensor back to ``uint8`` RGB ``(H, W, 3)``."""
    arr = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD[None, None, :] + IMAGENET_MEAN[None, None, :]
    return np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)


class SemanticSegmentationDataset(Dataset):
    """PyTorch Dataset backed by Member 1's official split manifests (no private splits)."""

    def __init__(
        self,
        split: str,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        splits_dir: str | Path = DEFAULT_SPLITS_DIR,
        size: tuple[int, int] = DEFAULT_INPUT_SIZE,
        augment: bool = False,
        indices: list[int] | None = None,
    ) -> None:
        self.split = split.lower()
        self.size = size
        self.augment = augment
        self.base = OxfordPetDataset(
            split=self.split,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            include_mask=True,
            zero_indexed_mask=True,
            transform=None,
            mask_size=None,
        )
        self.indices = (
            list(indices) if indices is not None else list(range(len(self.base)))
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> tuple[torch.Tensor, torch.Tensor, str, int]:
        real_idx = self.indices[pos]
        rec = self.base[real_idx]
        assert rec.trimap_mask is not None
        img_t, mask_t = preprocess_segmentation_pair(
            rec.image,
            rec.trimap_mask,
            size=self.size,
            augment=self.augment,
        )
        assert mask_t is not None
        return img_t, mask_t, rec.image_id, rec.index


# ---------------------------------------------------------------------------
# Segmentation Metrics (Confusion Matrix, Per-Class IoU, Mean IoU, Pixel Acc)
# ---------------------------------------------------------------------------


def compute_confusion_matrix(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = NUM_SEGMENTATION_CLASSES,
) -> np.ndarray:
    """Compute a ``[num_classes, num_classes]`` pixel confusion matrix (rows=GT, cols=Pred)."""
    p = np.asarray(preds, dtype=np.int64).ravel()
    t = np.asarray(targets, dtype=np.int64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: preds {p.shape} vs targets {t.shape}.")
    valid = (t >= 0) & (t < num_classes) & (p >= 0) & (p < num_classes)
    combined = t[valid] * num_classes + p[valid]
    return np.bincount(combined, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def metrics_from_confusion_matrix(cm: np.ndarray) -> dict[str, float]:
    """Compute per-class IoU, mean IoU, and pixel accuracy from a 3x3 confusion matrix."""
    mat = np.asarray(cm, dtype=np.float64)
    tp = np.diag(mat)
    fp = mat.sum(axis=0) - tp
    fn = mat.sum(axis=1) - tp
    denom = tp + fp + fn

    ious = np.where(denom > 0.0, tp / np.where(denom > 0.0, denom, 1.0), np.nan)
    total_pixels = float(mat.sum())
    pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0.0 else 0.0
    mean_iou = float(np.nanmean(ious)) if not np.all(np.isnan(ious)) else 0.0

    result: dict[str, float] = {
        "mean_iou": mean_iou,
        "pixel_accuracy": pixel_acc,
    }
    for cls_idx, cls_name in enumerate(TRIMAP_CLASS_NAMES):
        val = float(ious[cls_idx]) if not np.isnan(ious[cls_idx]) else 0.0
        result[f"iou_{cls_name}"] = val
    return result


def compute_per_image_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> dict[str, float]:
    """Compute per-image IoU metrics (including ``iou_pet`` for Member 5 comparison)."""
    cm = compute_confusion_matrix(pred_mask, gt_mask, num_classes=NUM_SEGMENTATION_CLASSES)
    return metrics_from_confusion_matrix(cm)


# ---------------------------------------------------------------------------
# Checkpoint Loading & Reproducible Inference
# ---------------------------------------------------------------------------


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_semantic_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[ResNet34UNet, dict[str, Any], torch.device]:
    """Load a trained ResNet34UNet checkpoint in evaluation mode for reproducible inference."""
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(
        Path(checkpoint_path), map_location=selected_device, weights_only=False
    )
    cfg = payload.get("config", {})
    model = build_semantic_model(
        num_classes=int(cfg.get("num_classes", NUM_SEGMENTATION_CLASSES)),
        pretrained=False,
        freeze_encoder_stages=int(cfg.get("freeze_encoder_stages", 0)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(selected_device)
    model.eval()
    return model, payload, selected_device


@torch.inference_mode()
def predict_image(
    model: ResNet34UNet,
    image_rgb: np.ndarray,
    device: str | torch.device | None = None,
    size: tuple[int, int] = DEFAULT_INPUT_SIZE,
    return_probs: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run semantic segmentation inference on a single RGB image.

    Returns
    -------
    pred_mask : np.ndarray
        Predicted 2D ``uint8`` mask of shape ``(256, 256)`` with values in ``{0, 1, 2}``.
    probs : np.ndarray (only when ``return_probs=True``)
        Per-class softmax probabilities of shape ``(3, 256, 256)`` (``float32``).
    """
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    img_t, _ = preprocess_segmentation_pair(image_rgb, mask=None, size=size, augment=False)
    logits = model(img_t.unsqueeze(0).to(dev))
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    if not return_probs:
        return pred
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
    return pred, probs


@torch.inference_mode()
def evaluate_split(
    model: ResNet34UNet,
    split: str,
    device: torch.device,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    batch_size: int = 16,
    num_workers: int = 0,
    collect_predictions: bool = False,
) -> dict[str, Any]:
    """Evaluate a semantic model on an entire split (``val`` or ``test``).

    Returns aggregate mIoU, per-class IoU, pixel accuracy, pixel cross-entropy loss,
    3x3 confusion matrix, inference ms/image, and optionally per-image metrics +
    predicted masks ``[N, 256, 256] uint8`` in exact manifest order.
    """
    dataset = SemanticSegmentationDataset(
        split=split,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        size=DEFAULT_INPUT_SIZE,
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    cm_total = np.zeros(
        (NUM_SEGMENTATION_CLASSES, NUM_SEGMENTATION_CLASSES), dtype=np.int64
    )
    total_loss = 0.0
    total_samples = 0

    pred_masks: list[np.ndarray] = []
    per_image_rows: list[dict[str, Any]] = []
    manifest = dataset.base.manifest

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for imgs, masks, img_ids, indices in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks_dev = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss = criterion(logits, masks_dev)

        bsz = imgs.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz

        preds_np = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
        masks_np = masks.numpy().astype(np.uint8)
        cm_total += compute_confusion_matrix(preds_np, masks_np)

        if collect_predictions:
            pred_masks.append(preds_np)
            for b in range(bsz):
                row_idx = int(indices[b])
                m_row = manifest.iloc[row_idx]
                im_metrics = compute_per_image_metrics(preds_np[b], masks_np[b])
                per_image_rows.append(
                    {
                        "index": row_idx,
                        "image_id": str(img_ids[b]),
                        "breed_name": str(m_row["breed_name"]),
                        "species": str(m_row["species"]),
                        "iou_pet": round(im_metrics["iou_pet"], 6),
                        "iou_background": round(im_metrics["iou_background"], 6),
                        "iou_border": round(im_metrics["iou_border"], 6),
                        "mean_iou": round(im_metrics["mean_iou"], 6),
                        "pixel_accuracy": round(im_metrics["pixel_accuracy"], 6),
                    }
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    agg = metrics_from_confusion_matrix(cm_total)
    result: dict[str, Any] = {
        "split": split,
        "num_images": total_samples,
        "loss": total_loss / max(total_samples, 1),
        **agg,
        "confusion_matrix": cm_total,
        "elapsed_seconds": elapsed,
        "inference_ms_per_image": (elapsed / max(total_samples, 1)) * 1000.0,
    }
    if collect_predictions:
        result["pred_masks"] = np.concatenate(pred_masks, axis=0)  # (N, 256, 256) uint8
        result["per_image_df"] = pd.DataFrame(per_image_rows)
        result["image_ids"] = dataset.base.get_image_ids()
    return result


# ---------------------------------------------------------------------------
# Report Figures (Architecture, Training Curves, Predictions vs GT, Confusion)
# ---------------------------------------------------------------------------


def plot_architecture_diagram(
    summary: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Save a crisp ResNet-34 U-Net encoder-decoder block diagram for the Milestone 2 report."""
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    def draw_box(x, y, w, h, text, facecolor, edgecolor="#1e293b", fontsize=8.5):
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="#0f172a",
            fontweight="bold",
        )

    def draw_arrow(x1, y1, x2, y2, color="#334155", style="->", ls="-"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=1.5, linestyle=ls),
        )

    # Encoder path (left descending)
    draw_box(0.3, 5.25, 2.3, 0.82, "Input RGB Image\n[B, 3, 256, 256]\nImageNet Norm", "#e0f2fe")
    draw_box(0.3, 4.10, 2.3, 0.82, "Enc0: ResNet-34 Stem\nConv7x7/s2 + BN + ReLU\n[B, 64, 128, 128]", "#bfdbfe")
    draw_box(0.3, 2.95, 2.3, 0.82, "Enc1: MaxPool + Layer1\n3x BasicBlock (s4)\n[B, 64, 64, 64]", "#93c5fd")
    draw_box(0.3, 1.80, 2.3, 0.82, "Enc2: Layer2\n4x BasicBlock (s8)\n[B, 128, 32, 32]", "#60a5fa")
    draw_box(0.3, 0.65, 2.3, 0.82, "Enc3: Layer3\n6x BasicBlock (s16)\n[B, 256, 16, 16]", "#3b82f6")

    # Bottleneck (bottom center, cleanly below Skip Enc3)
    draw_box(4.8, 0.05, 3.0, 0.78, "Bottleneck — Enc4: Layer4\n3x BasicBlock (s32, Pretrained)\n[B, 512, 8, 8]", "#fde68a")

    # Decoder path (right ascending)
    draw_box(9.6, 0.65, 2.7, 0.82, "Dec4: Up2x + Skip(Enc3)\n2x Conv3x3-BN-ReLU\n[B, 256, 16, 16]", "#bbf7d0")
    draw_box(9.6, 1.80, 2.7, 0.82, "Dec3: Up2x + Skip(Enc2)\n2x Conv3x3-BN-ReLU\n[B, 128, 32, 32]", "#86efac")
    draw_box(9.6, 2.95, 2.7, 0.82, "Dec2: Up2x + Skip(Enc1)\n2x Conv3x3-BN-ReLU\n[B, 64, 64, 64]", "#4ade80")
    draw_box(9.6, 4.10, 2.7, 0.82, "Dec1: Up2x + Skip(Enc0)\n2x Conv3x3-BN-ReLU\n[B, 64, 128, 128]", "#34d399")
    draw_box(9.6, 5.25, 2.7, 0.82, "Final Up2x + Refine 3x3\n+ Head Conv1x1(32->3)\nLogits [B, 3, 256, 256]", "#fecdd3")

    # Vertical encoder & decoder arrows
    for y_top in (5.25, 4.10, 2.95, 1.80):
        draw_arrow(1.45, y_top, 1.45, y_top - 0.33)
    draw_arrow(2.6, 0.85, 4.8, 0.44)
    draw_arrow(7.8, 0.44, 9.6, 0.85)
    for y_bot in (1.47, 2.62, 3.77, 4.92):
        draw_arrow(10.95, y_bot, 10.95, y_bot + 0.33)

    # Skip connections (all completely clear of Bottleneck box)
    for y_skip, lbl in [
        (4.51, "Skip Enc0 (64 ch, 128x128)"),
        (3.36, "Skip Enc1 (64 ch, 64x64)"),
        (2.21, "Skip Enc2 (128 ch, 32x32)"),
        (1.22, "Skip Enc3 (256 ch, 16x16)"),
    ]:
        draw_arrow(2.65, y_skip, 9.55, y_skip, color="#dc2626", ls="--")
        ax.text(6.1, y_skip + 0.12, lbl, ha="center", va="bottom", fontsize=7.8, color="#991b1b")

    # Metadata subtitle
    total_m = summary["total_params"] / 1e6
    train_m = summary["trainable_params"] / 1e6
    ax.set_title(
        f"Member 1 (Milestone 2): ResNet-34 U-Net Semantic Segmentation Architecture\n"
        f"Pretrained Encoder: {summary['pretrained_weights']} | Total Params: {total_m:.2f}M "
        f"(Trainable: {train_m:.2f}M, ~{summary['estimated_fp32_size_mb']} MB FP32) | Output: 3 Trimap Classes (Pet, Background, Border)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(
    history_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot training/validation loss and VAL mean IoU across all semantic trials."""
    trials = history_df["trial_id"].unique().tolist()
    palette = ["#2563eb", "#10b981", "#f59e0b", "#ef4444"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for idx, tid in enumerate(trials):
        sub = history_df[history_df["trial_id"] == tid]
        color = palette[idx % len(palette)]
        label = str(sub["trial_label"].iloc[0])

        axes[0].plot(sub["epoch"], sub["train_loss"], "--", color=color, alpha=0.65, label=f"{tid} Train")
        axes[0].plot(sub["epoch"], sub["val_loss"], "-", color=color, lw=2.0, label=f"{tid} Val ({label})")
        axes[1].plot(sub["epoch"], sub["val_mean_iou"] * 100.0, "-o", ms=4, color=color, lw=2.0, label=f"{tid}: {label}")
        axes[2].plot(sub["epoch"], sub["val_iou_pet"] * 100.0, "-o", ms=4, color=color, lw=2.0, label=f"{tid} Pet IoU")
        axes[2].plot(sub["epoch"], sub["val_iou_border"] * 100.0, ":", ms=3, color=color, lw=1.6, label=f"{tid} Border IoU")

    axes[0].set_title("Pixel-wise Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.2)

    axes[1].set_title("Validation Mean IoU (3 Trimap Classes)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean IoU (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.8)

    axes[2].set_title("Validation Pet IoU vs. Border IoU")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Class IoU (%)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7.2, ncol=1)

    fig.suptitle(
        "Milestone 2 — ResNet-34 U-Net Training & Validation Curves Across VAL Trials",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_predictions_vs_ground_truth(
    samples: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot Input RGB, Ground Truth Trimap, Predicted Trimap, and Error Map for TEST images."""
    n = len(samples)
    trimap_cmap = matplotlib.colors.ListedColormap(["#22c55e", "#1e293b", "#f59e0b"])
    fig, axes = plt.subplots(n, 4, figsize=(13.5, 3.0 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Input RGB (256×256)",
        "Ground Truth Trimap\n(Green=Pet, Dark=Bg, Amber=Border)",
        "Predicted Trimap",
        "Pixel Error Map\n(Red = Misclassified)",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=9.5, fontweight="bold")

    for r, item in enumerate(samples):
        img = item["image"]
        gt = item["gt_mask"]
        pred = item["pred_mask"]
        err = (pred != gt).astype(np.uint8)

        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(
            f"{item['image_id']}\n({item['species']}, {item['tag']})",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])

        axes[r, 1].imshow(gt, cmap=trimap_cmap, vmin=0, vmax=2)
        axes[r, 1].axis("off")

        axes[r, 2].imshow(pred, cmap=trimap_cmap, vmin=0, vmax=2)
        axes[r, 2].set_xlabel(
            f"mIoU={item['mean_iou']*100:.1f}% | Pet IoU={item['iou_pet']*100:.1f}%",
            fontsize=8.5,
        )
        axes[r, 2].set_xticks([])
        axes[r, 2].set_yticks([])

        # Overlay misclassified pixels in red on dimmed grayscale input
        gray_bg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        overlay = np.stack([gray_bg, gray_bg, gray_bg], axis=-1).astype(np.float32) * 0.55
        overlay[err == 1] = np.array([239.0, 68.0, 68.0], dtype=np.float32)
        axes[r, 3].imshow(overlay.astype(np.uint8))
        axes[r, 3].set_xlabel(
            f"Pixel Acc={item['pixel_accuracy']*100:.1f}%", fontsize=8.5
        )
        axes[r, 3].set_xticks([])
        axes[r, 3].set_yticks([])

    fig.suptitle(
        "Milestone 2 — Semantic Segmentation Predictions vs. Ground Truth (Exact TEST IDs for Member 5 Comparison)",
        fontsize=11.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: np.ndarray,
    out_path: str | Path,
    split_name: str = "TEST",
) -> Path:
    """Plot a row-normalized 3x3 pixel confusion matrix for trimap classes."""
    mat = np.asarray(cm, dtype=np.float64)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, np.where(row_sums > 0, row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Proportion")

    labels = ["0: Pet", "1: Background", "2: Border"]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Predicted Pixel Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("Ground Truth Pixel Class", fontsize=10, fontweight="bold")
    ax.set_title(f"Semantic Segmentation Pixel Confusion Matrix ({split_name})", fontsize=11, fontweight="bold")

    for i in range(3):
        for j in range(3):
            pct = norm[i, j] * 100.0
            cnt_m = mat[i, j] / 1e6
            txt_color = "white" if norm[i, j] > 0.55 else "#0f172a"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({cnt_m:.2f}M px)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
