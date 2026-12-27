"""Dataset pipeline, evaluation, checkpoint reload, inference, and figures for Transformer Classifier.

Member 3 — Milestone 2 (`src/classification/transformer/predict.py`).

Conventions:
- Uses Member 1's exact saved split manifests (`data/splits/{train,val,test}.csv`) and
  canonical 37-breed mapping (`data/splits/breed_mapping.json`) via `src.data`.
- Never creates private splits or touches `TEST` during model selection.
- Uses Member 5's shared `compute_classification_metrics` (`src.evaluation.classification_metrics`)
  for consistent accuracy, macro-F1, weighted-F1, per-class F1, and 37x37 confusion matrix.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.classification.transformer.model import (
    DEFAULT_INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_BREED_CLASSES,
    TransformerClassifier,
    build_transformer_classifier,
    get_transformer_model_summary,
)
from src.data import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    load_breed_mapping,
    load_image_rgb,
    load_split_manifest,
)
from src.evaluation.classification_metrics import compute_classification_metrics


# ---------------------------------------------------------------------------
# Common Classification Protocol Transforms & Dataset
# ---------------------------------------------------------------------------


class _RGBTransformCallable:
    """Top-level picklable callable wrapper around a torchvision PIL transform pipeline."""

    def __init__(self, pipeline: transforms.Compose) -> None:
        self.pipeline = pipeline

    def __call__(self, img: Image.Image | np.ndarray) -> torch.Tensor:
        if isinstance(img, np.ndarray):
            pil_img = Image.fromarray(img).convert("RGB")
        else:
            pil_img = img.convert("RGB")
        return self.pipeline(pil_img)


def build_train_transform(
    image_size: int = DEFAULT_INPUT_SIZE[0],
) -> Callable[[Image.Image | np.ndarray], torch.Tensor]:
    """Build the common Milestone 2 TRAIN augmentation & ImageNet normalization pipeline."""
    pipeline = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.80, 1.0),
                ratio=(0.90, 1.11),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.03,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return _RGBTransformCallable(pipeline)


def build_eval_transform(
    image_size: int = DEFAULT_INPUT_SIZE[0],
    resize_shorter_side: int = 256,
) -> Callable[[Image.Image | np.ndarray], torch.Tensor]:
    """Build deterministic VAL/TEST preprocessing matching ImageNet ViT evaluation."""
    pipeline = transforms.Compose(
        [
            transforms.Resize(
                size=resize_shorter_side,
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.CenterCrop(size=(image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return _RGBTransformCallable(pipeline)


def get_ordered_breed_names(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> list[str]:
    """Return the 37 canonical breed names ordered by 0-indexed class ID `0..36`."""
    mapping = load_breed_mapping(splits_dir=splits_dir)
    if "index_to_breed" in mapping:
        idx_map = mapping["index_to_breed"]
        return [str(idx_map[str(i)]) for i in range(NUM_BREED_CLASSES)]
    if "breed_to_index" in mapping:
        inv = {int(v): str(k) for k, v in mapping["breed_to_index"].items()}
        return [inv[i] for i in range(NUM_BREED_CLASSES)]
    df = load_split_manifest("train", splits_dir=splits_dir)
    pairs = (
        df[["label", "breed_name"]]
        .drop_duplicates()
        .sort_values("label")
    )
    return pairs["breed_name"].astype(str).tolist()


class PetClassificationDataset(Dataset):
    """Manifest-backed PyTorch Dataset for 37-breed classification.

    Strictly preserves row ordering and IDs from `data/splits/{split}.csv`.
    """

    def __init__(
        self,
        split: str,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        splits_dir: str | Path = DEFAULT_SPLITS_DIR,
        augment: bool = False,
        image_size: int = DEFAULT_INPUT_SIZE[0],
        indices: Sequence[int] | None = None,
    ) -> None:
        self.split = split.lower()
        self.raw_dir = Path(raw_dir)
        self.splits_dir = Path(splits_dir)
        self.augment = bool(augment)
        self.image_size = int(image_size)

        manifest = load_split_manifest(self.split, splits_dir=self.splits_dir)
        if indices is not None:
            manifest = manifest.iloc[list(indices)].reset_index(drop=True)
        self.manifest = manifest

        self.transform = (
            build_train_transform(self.image_size)
            if self.augment
            else build_eval_transform(self.image_size)
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.manifest.iloc[idx]
        img_path = self.raw_dir / str(row["image_relpath"])
        rgb = load_image_rgb(img_path)
        tensor = self.transform(rgb)
        label = int(row["label"])
        image_id = str(row["image_id"])
        return tensor, label, image_id


# ---------------------------------------------------------------------------
# Evaluation, Checkpoint I/O & Reproducible Inference
# ---------------------------------------------------------------------------


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a saved checkpoint or artifact file."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    criterion: nn.Module | None = None,
    num_classes: int = NUM_BREED_CLASSES,
) -> dict[str, Any]:
    """Evaluate a classifier on a DataLoader and return predictions, logits, loss, and metrics."""
    dev = torch.device(device)
    model.eval()
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_ids: list[str] = []
    total_loss = 0.0
    total_count = 0

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for images, labels, image_ids in loader:
            images = images.to(dev, non_blocking=True)
            labels_dev = torch.as_tensor(labels, dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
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

    # Numerically stable softmax probabilities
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


def load_transformer_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[TransformerClassifier, dict[str, Any], torch.device]:
    """Load a saved TransformerClassifier checkpoint in clean inference mode."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Transformer checkpoint not found: {ckpt_file}")

    selected_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(ckpt_file, map_location=selected_device, weights_only=False)

    arch = str(payload.get("arch", "vit_b_16"))
    num_classes = int(payload.get("num_classes", NUM_BREED_CLASSES))
    freeze_blocks = int(payload.get("freeze_encoder_blocks", 0))
    dropout = float(payload.get("dropout", 0.1))
    freeze_final_norm = bool(payload.get("freeze_final_norm", False))

    model = build_transformer_classifier(
        arch=arch,
        num_classes=num_classes,
        pretrained=False,
        freeze_encoder_blocks=freeze_blocks,
        dropout=dropout,
        freeze_final_norm=freeze_final_norm,
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(selected_device)
    model.eval()

    meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
    return model, meta, selected_device


def predict_logits(
    model: nn.Module,
    images: Image.Image | np.ndarray | Sequence[Image.Image | np.ndarray] | torch.Tensor,
    device: str | torch.device | None = None,
    image_size: int = DEFAULT_INPUT_SIZE[0],
) -> np.ndarray:
    """Run deterministic inference and return `[B, 37]` finite `float32` logits."""
    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    model.eval()
    eval_tf = build_eval_transform(image_size=image_size)

    if isinstance(images, torch.Tensor):
        batch = images.unsqueeze(0) if images.ndim == 3 else images
        batch = batch.to(dev, dtype=torch.float32)
    elif isinstance(images, Image.Image):
        batch = eval_tf(images).unsqueeze(0).to(dev)
    elif isinstance(images, np.ndarray):
        if images.ndim == 3:
            batch = eval_tf(images).unsqueeze(0).to(dev)
        elif images.ndim == 4:
            batch = torch.stack([eval_tf(img) for img in images], dim=0).to(dev)
        else:
            raise ValueError(f"Expected 3D or 4D numpy image array, got shape {images.shape}.")
    else:
        img_list = list(images)
        if not img_list:
            raise ValueError("images sequence must not be empty.")
        batch = torch.stack([eval_tf(img) for img in img_list], dim=0).to(dev)

    with torch.inference_mode():
        logits = model(batch)

    out = logits.detach().float().cpu().numpy().astype(np.float32)
    if out.ndim != 2 or not np.all(np.isfinite(out)):
        raise RuntimeError(f"Model returned invalid logits with shape {out.shape}.")
    return out


def predict_image(
    model: nn.Module,
    image_rgb: Image.Image | np.ndarray,
    device: str | torch.device | None = None,
    class_names: Sequence[str] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Predict 37-breed logits, class index, breed name, and top-k probabilities for one image."""
    logits = predict_logits(model, image_rgb, device=device)[0]
    shifted = logits - float(np.max(logits))
    probs = np.exp(shifted)
    probs = probs / float(np.sum(probs))

    pred_idx = int(np.argmax(probs))
    names = list(class_names) if class_names is not None else get_ordered_breed_names()
    k = min(max(int(top_k), 1), len(probs))
    top_indices = np.argsort(probs)[::-1][:k]

    return {
        "pred_label": pred_idx,
        "pred_breed": names[pred_idx] if pred_idx < len(names) else f"class_{pred_idx}",
        "confidence": float(probs[pred_idx]),
        "logits": logits,
        "probabilities": probs.astype(np.float32),
        "top_k": [
            {
                "label": int(i),
                "breed_name": names[int(i)] if int(i) < len(names) else f"class_{int(i)}",
                "probability": float(probs[int(i)]),
            }
            for i in top_indices
        ],
    }


# ---------------------------------------------------------------------------
# Publication-Quality Figures (Member 3 Milestone 2)
# ---------------------------------------------------------------------------


def plot_transformer_architecture_diagram(
    model_summary: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render a block diagram of the 37-class ViT-B/16 classifier showing frozen/tuned/new layers."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    freeze_n = int(model_summary.get("freeze_encoder_blocks", 0))
    total_blocks = int(model_summary.get("total_encoder_blocks", 12))
    tuned_n = total_blocks - freeze_n
    total_p = model_summary["total_params"] / 1e6
    train_p = model_summary["trainable_params"] / 1e6
    frozen_p = model_summary["frozen_params"] / 1e6
    size_mb = model_summary["estimated_fp32_size_mb"]
    dropout_p = model_summary.get("dropout", 0.1)

    fig, ax = plt.subplots(figsize=(15.5, 5.8), dpi=180)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)
    ax.axis("off")

    if freeze_n == 0:
        embed_color = "#DCEEFB"
        embed_edge = "#1D6FA5"
        embed_tag = "Fine-Tuned Pretrained"
    else:
        embed_color = "#ECEFF1"
        embed_edge = "#607D8B"
        embed_tag = "Frozen Pretrained"

    boxes = [
        (
            0.35,
            1.55,
            2.15,
            2.85,
            "#FFF8E1",
            "#F57F17",
            "RGB Input\n\n[B, 3, 224, 224]\n\nResize(256) + Crop(224)\nImageNet Norm\nμ=(0.485,0.456,0.406)\nσ=(0.229,0.224,0.225)",
        ),
        (
            2.95,
            1.55,
            2.55,
            2.85,
            embed_color,
            embed_edge,
            f"Patch Embed & Pos\n({embed_tag})\n\nConv2d(3→768, k=16, s=16)\n196 Patch Tokens\n+ [CLS] Token [1,1,768]\n+ Pos Embed [1,197,768]\n→ [B, 197, 768]",
        ),
    ]

    if freeze_n > 0 and tuned_n > 0:
        boxes.append(
            (
                5.95,
                1.55,
                2.45,
                2.85,
                "#ECEFF1",
                "#607D8B",
                f"Early ViT Blocks\n(Frozen: 0..{freeze_n - 1})\n\n{freeze_n} × Encoder Block\nLN → 12-Head MSA\nLN → MLP (768→3072→768)\nResidual Connections\n→ [B, 197, 768]",
            )
        )
        boxes.append(
            (
                8.85,
                1.55,
                2.55,
                2.85,
                "#DCEEFB",
                "#1D6FA5",
                f"Top ViT Blocks + LN\n(Fine-Tuned: {freeze_n}..{total_blocks - 1})\n\n{tuned_n} × Encoder Block\n12-Head MSA + MLP\n+ Final encoder.ln\nExtract [CLS] Slice\n→ [B, 768]",
            )
        )
    elif freeze_n == total_blocks:
        boxes.append(
            (
                5.95,
                1.55,
                5.45,
                2.85,
                "#ECEFF1",
                "#607D8B",
                f"ViT-B/16 Transformer Encoder\n(Frozen Blocks 0..11 + Trainable Final LN)\n\n12 × Transformer Encoder Block (12-Head MSA, d=768, MLP=3072)\nExtract [CLS] Representation → [B, 768]",
            )
        )
    else:
        boxes.append(
            (
                5.95,
                1.55,
                5.45,
                2.85,
                "#DCEEFB",
                "#1D6FA5",
                "ViT-B/16 Transformer Encoder\n(All 12 Blocks Fine-Tuned: 0..11 + Final LN)\n\n12 × Transformer Encoder Block (12-Head MSA, d=768, MLP=3072)\nExtract [CLS] Representation → [B, 768]",
            )
        )

    boxes.append(
        (
            11.85,
            1.55,
            2.15,
            2.85,
            "#E8F5E9",
            "#2E7D32",
            f"New 37-Breed Head\n(Newly Attached)\n\nDropout(p={dropout_p})\nLinear(768 → 37)\n28,453 params\n→ Logits [B, 37]",
        )
    )
    boxes.append(
        (
            14.35,
            1.95,
            1.35,
            2.05,
            "#FCE4EC",
            "#AD1457",
            "Output\n\n37 Pet\nBreeds\n(0..36)",
        )
    )

    for x, y, w, h, facecolor, edgecolor, label in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            label,
            ha="center",
            va="center",
            fontsize=8.7,
            fontweight="medium",
            color="#1A1A1A",
        )

    # Connecting arrows
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.08
        x2 = boxes[i + 1][0] - 0.08
        ymid = 2.98
        ax.annotate(
            "",
            xy=(x2, ymid),
            xytext=(x1, ymid),
            arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.25", lw=2.0, color="#37474F"),
        )

    ax.text(
        8.0,
        5.35,
        f"Pretrained Vision Transformer Classifier — ViT-B/16 (ViT_B_16_Weights.IMAGENET1K_V1 → 37 Breeds)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#102A43",
    )
    ax.text(
        8.0,
        0.65,
        f"Selected Model Summary: Total = {total_p:.2f}M params ({size_mb:.2f} MB FP32)  |  "
        f"Trainable = {train_p:.2f}M  |  Frozen = {frozen_p:.2f}M  |  "
        f"Frozen Encoder Blocks = {freeze_n}/{total_blocks}",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="semibold",
        color="#243B53",
    )

    legend_handles = [
        mpatches.Patch(facecolor="#ECEFF1", edgecolor="#607D8B", linewidth=1.5, label="Frozen Pretrained Layers"),
        mpatches.Patch(facecolor="#DCEEFB", edgecolor="#1D6FA5", linewidth=1.5, label="Fine-Tuned Pretrained Layers"),
        mpatches.Patch(facecolor="#E8F5E9", edgecolor="#2E7D32", linewidth=1.5, label="New 37-Class Classification Head"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_transformer_training_curves(
    history_df: pd.DataFrame,
    trials_df: pd.DataFrame,
    m1_val_acc: float,
    output_path: str | Path,
) -> Path:
    """Plot TRAIN/VAL loss, VAL accuracy curves across trials, and accuracy-vs-cost comparison."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1), dpi=180)
    palette = ["#1D6FA5", "#2E7D32", "#D97706", "#8E24AA", "#C62828"]

    val_trials = trials_df[trials_df["split"] == "VAL"].reset_index(drop=True)

    for idx, row in val_trials.iterrows():
        tid = str(row["trial_id"])
        tlabel = f"{tid}: {row['trial_label']}"
        sub = history_df[history_df["trial_id"] == tid].sort_values("epoch")
        color = palette[idx % len(palette)]
        lw = 2.4 if bool(row["is_selected"]) else 1.6

        axes[0].plot(sub["epoch"], sub["train_loss"], linestyle="--", alpha=0.55, color=color, linewidth=1.3)
        axes[0].plot(sub["epoch"], sub["val_loss"], marker="o", markersize=3.8, color=color, linewidth=lw, label=tlabel)

        axes[1].plot(
            sub["epoch"],
            sub["val_accuracy"] * 100.0,
            marker="o",
            markersize=4.0,
            color=color,
            linewidth=lw,
            label=f"{tid} (best={row['accuracy']*100:.2f}%)",
        )

    axes[0].set_title("Train (dashed) & VAL (solid) Cross-Entropy Loss", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="upper right")

    axes[1].axhline(
        m1_val_acc * 100.0,
        color="#37474F",
        linestyle=":",
        linewidth=1.8,
        label=f"M1 Frozen ViT 9-NN ({m1_val_acc*100:.2f}%)",
    )
    axes[1].set_title("Validation Breed Accuracy vs. Epoch", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("VAL Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="lower right")

    # Panel 3: VAL Accuracy vs Training Time (Accuracy vs Cost across trials)
    x_pos = np.arange(len(val_trials))
    bars = axes[2].bar(
        x_pos,
        val_trials["accuracy"] * 100.0,
        width=0.56,
        color=[palette[i % len(palette)] for i in range(len(val_trials))],
        edgecolor="#102A43",
        alpha=0.88,
    )
    axes[2].axhline(m1_val_acc * 100.0, color="#37474F", linestyle=":", linewidth=1.8, label="M1 Best K-NN (VAL)")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(
        [f"{r['trial_id']}\n({r['trainable_params']/1e6:.1f}M, {r['training_time_sec']:.0f}s)" for _, r in val_trials.iterrows()],
        fontsize=8.3,
    )
    y_min = max(75.0, float(val_trials["accuracy"].min() * 100.0) - 4.0)
    axes[2].set_ylim(y_min, min(100.0, float(val_trials["accuracy"].max() * 100.0) + 2.5))
    axes[2].set_ylabel("Best VAL Accuracy (%)")
    axes[2].set_title("VAL Accuracy vs. Trainable Params & Time", fontsize=11, fontweight="bold")
    axes[2].grid(True, axis="y", alpha=0.3)

    for bar, (_, r) in zip(bars, val_trials.iterrows()):
        star = " ★" if bool(r["is_selected"]) else ""
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.25,
            f"{r['accuracy']*100:.2f}%{star}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Member 3 Milestone 2 — ViT-B/16 Transformer Classifier Learning Curves & VAL Selection",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_transformer_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    per_class_f1: Sequence[float],
    test_acc: float,
    test_macro_f1: float,
    output_path: str | Path,
) -> Path:
    """Plot the 37x37 row-normalized TEST confusion matrix alongside hardest per-breed F1 scores."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = (cm_arr / row_sums) * 100.0

    fig, (ax_cm, ax_f1) = plt.subplots(
        1,
        2,
        figsize=(18.5, 9.2),
        dpi=180,
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
    pretty_names = [name.replace("_", " ") for name in class_names]
    ax_cm.set_xticks(np.arange(len(pretty_names)))
    ax_cm.set_yticks(np.arange(len(pretty_names)))
    ax_cm.set_xticklabels(pretty_names, rotation=90, fontsize=6.7)
    ax_cm.set_yticklabels(pretty_names, fontsize=6.7)
    ax_cm.set_xlabel("Predicted Breed", fontsize=10, fontweight="bold")
    ax_cm.set_ylabel("True Breed", fontsize=10, fontweight="bold")
    ax_cm.set_title(
        f"37-Breed TEST Confusion Matrix (Row-Normalized %)\n"
        f"TEST Accuracy = {test_acc*100:.2f}%  |  Macro-F1 = {test_macro_f1*100:.2f}% (n = {int(cm_arr.sum())})",
        fontsize=11,
        fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.03)
    cbar.set_label("Row Recall (%)", fontsize=9)

    # Right panel: Bottom-10 and Top-8 breeds by F1 score
    f1_arr = np.asarray(per_class_f1, dtype=np.float64) * 100.0
    order = np.argsort(f1_arr)
    selected_idx = np.concatenate([order[:10], order[-8:]])
    colors = ["#D97706" if i < 10 else "#1D6FA5" for i in range(len(selected_idx))]

    y_pos = np.arange(len(selected_idx))
    ax_f1.barh(y_pos, f1_arr[selected_idx], color=colors, edgecolor="#102A43", alpha=0.88)
    ax_f1.set_yticks(y_pos)
    ax_f1.set_yticklabels([pretty_names[i] for i in selected_idx], fontsize=8.5)
    ax_f1.set_xlim(max(0.0, float(f1_arr.min()) - 10.0), 103.5)
    ax_f1.set_xlabel("TEST F1 Score (%)", fontsize=10, fontweight="bold")
    ax_f1.set_title("Per-Breed TEST F1 (10 Hardest & 8 Strongest Breeds)", fontsize=11, fontweight="bold")
    ax_f1.grid(True, axis="x", alpha=0.3)

    for pos, val in zip(y_pos, f1_arr[selected_idx]):
        ax_f1.text(val + 0.5, pos, f"{val:.1f}%", va="center", fontsize=8.0, fontweight="semibold")

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_transformer_predictions_vs_gt(
    manifest_df: pd.DataFrame,
    raw_dir: str | Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Plot 8 representative TEST examples (5 correct across diverse breeds + 3 hard errors)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_root = Path(raw_dir)

    correct_indices = np.where(y_true == y_pred)[0]
    wrong_indices = np.where(y_true != y_pred)[0]

    # Pick 5 deterministic diverse correct predictions across the label spectrum
    chosen_correct: list[int] = []
    target_labels = np.linspace(0, len(class_names) - 1, num=5, dtype=int)
    for lbl in target_labels:
        matches = [int(i) for i in correct_indices if int(y_true[i]) == int(lbl)]
        if matches:
            chosen_correct.append(matches[0])
    if len(chosen_correct) < 5:
        for idx in correct_indices:
            if int(idx) not in chosen_correct:
                chosen_correct.append(int(idx))
            if len(chosen_correct) == 5:
                break

    # Pick 3 instructive high-confidence misclassifications
    if len(wrong_indices) > 0:
        wrong_conf = probs[wrong_indices, y_pred[wrong_indices]]
        sorted_wrong = wrong_indices[np.argsort(wrong_conf)[::-1]]
        chosen_wrong: list[int] = []
        seen_pairs: set[tuple[int, int]] = set()
        for idx in sorted_wrong:
            pair = (int(y_true[idx]), int(y_pred[idx]))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                chosen_wrong.append(int(idx))
            if len(chosen_wrong) == 3:
                break
        if len(chosen_wrong) < 3:
            for idx in sorted_wrong:
                if int(idx) not in chosen_wrong:
                    chosen_wrong.append(int(idx))
                if len(chosen_wrong) == 3:
                    break
    else:
        chosen_wrong = []

    display_indices = (chosen_correct + chosen_wrong)[:8]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), dpi=180)
    axes_flat = axes.flatten()

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= len(display_indices):
            ax.axis("off")
            continue

        sample_i = display_indices[ax_idx]
        row = manifest_df.iloc[sample_i]
        img = load_image_rgb(raw_root / str(row["image_relpath"]))

        true_lbl = int(y_true[sample_i])
        pred_lbl = int(y_pred[sample_i])
        p_vec = probs[sample_i]
        top2 = np.argsort(p_vec)[::-1][:2]

        true_name = class_names[true_lbl].replace("_", " ")
        pred_name = class_names[pred_lbl].replace("_", " ")
        second_name = class_names[int(top2[1])].replace("_", " ")
        is_ok = true_lbl == pred_lbl

        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        border_color = "#2E7D32" if is_ok else "#C62828"
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3.0)

        tag = "CORRECT" if is_ok else "MISCLASSIFIED"
        ax.set_title(
            f"[{tag}] {row['image_id']}\n"
            f"GT: {true_name}\n"
            f"Pred: {pred_name} ({p_vec[pred_lbl]*100:.1f}%)\n"
            f"2nd: {second_name} ({p_vec[int(top2[1])]*100:.1f}%)",
            fontsize=8.3,
            fontweight="semibold",
            color=border_color,
        )

    fig.suptitle(
        "ViT-B/16 Transformer Classifier — Sample TEST Predictions vs. Ground Truth (Top-2 Softmax Probabilities)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
