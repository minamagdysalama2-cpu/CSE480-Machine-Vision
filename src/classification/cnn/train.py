"""Member 2 — Milestone 2: ResNet-50 Training, VAL Selection, Single TEST Eval & Artifacts.

Shared Milestone 2 Classifier Training Protocol (aligned for Members 2, 3, and 4)
---------------------------------------------------------------------------------
- Splits: Fixed Milestone 1 splits (TRAIN=2,944, VAL=736, TEST=3,669), 37 breeds.
- Input: 224x224 RGB, ImageNet mean/std normalization.
- Augmentation (TRAIN only): RandomResizedCrop(224, scale=(0.8, 1.0)),
  RandomHorizontalFlip(0.5), ColorJitter(0.2, 0.2, 0.2, 0.05).
- Loss: CrossEntropyLoss(label_smoothing=0.0).
- Optimizer: AdamW + CosineAnnealingLR(T_max=max_epochs, eta_min=1e-6).
- Batch size: 32 | Epoch budget: 15 | Early stopping: patience=4 on VAL accuracy.
- Seed: 42 | Search budget: <= 8 trials on VAL | TEST evaluated ONCE on winner.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.classification.cnn.model import (
    DEFAULT_CNN_BACKBONE,
    DEFAULT_PRETRAINED_WEIGHTS,
    ResNet50BreedClassifier,
    build_cnn_classifier,
    get_model_summary,
)
from src.classification.cnn.predict import (
    PetClassificationDataset,
    build_eval_transforms,
    build_train_transforms,
    predict_split,
)
from src.data.dataset_loader import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
    load_breed_mapping,
    load_image_rgb,
)
from src.evaluation.classification_metrics import compute_classification_metrics

# ---------------------------------------------------------------------------
# Shared Team Protocol Constants (for Members 2, 3, and 4)
# ---------------------------------------------------------------------------

SHARED_CLASSIFIER_PROTOCOL: dict[str, Any] = {
    "dataset": "Oxford-IIIT Pet (37 breeds, official Milestone 1 splits)",
    "input_size": [224, 224],
    "normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "train_augmentation": [
        "RandomResizedCrop(224, scale=(0.8, 1.0))",
        "RandomHorizontalFlip(p=0.5)",
        "ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)",
    ],
    "eval_transform": ["Resize(256)", "CenterCrop(224)"],
    "loss": "CrossEntropyLoss(label_smoothing=0.0)",
    "optimizer": "AdamW",
    "scheduler": "CosineAnnealingLR(T_max=max_epochs, eta_min=1e-6)",
    "batch_size": 32,
    "max_epochs": 15,
    "early_stopping_metric": "val_accuracy",
    "early_stopping_patience": 4,
    "early_stopping_min_delta": 1e-4,
    "max_initial_trials": 8,
    "seed": 42,
    "mixed_precision": "AMP FP16 on CUDA",
}


@dataclass(frozen=True)
class TrialConfig:
    trial_id: str
    trial_label: str
    freeze_stages: int
    lr: float
    weight_decay: float = 1e-4
    dropout: float = 0.2
    batch_size: int = 32
    max_epochs: int = 15
    patience: int = 4
    seed: int = 42


# 6 controlled trials (<= 8 allowed) exploring freezing depth, LR, weight decay & dropout
DEFAULT_TRIALS: tuple[TrialConfig, ...] = (
    TrialConfig(
        trial_id="C1",
        trial_label="Head Only (freeze=5, lr=1e-3)",
        freeze_stages=5,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.0,
    ),
    TrialConfig(
        trial_id="C2",
        trial_label="Unfreeze L4 (freeze=4, lr=3e-4)",
        freeze_stages=4,
        lr=3e-4,
        weight_decay=1e-4,
        dropout=0.2,
    ),
    TrialConfig(
        trial_id="C3",
        trial_label="Unfreeze L3+L4 (freeze=3, lr=3e-4)",
        freeze_stages=3,
        lr=3e-4,
        weight_decay=1e-4,
        dropout=0.2,
    ),
    TrialConfig(
        trial_id="C4",
        trial_label="Unfreeze L3+L4 (freeze=3, lr=1e-4)",
        freeze_stages=3,
        lr=1e-4,
        weight_decay=1e-4,
        dropout=0.2,
    ),
    TrialConfig(
        trial_id="C5",
        trial_label="Full Fine-Tune (freeze=0, lr=1e-4)",
        freeze_stages=0,
        lr=1e-4,
        weight_decay=1e-4,
        dropout=0.2,
    ),
    TrialConfig(
        trial_id="C6",
        trial_label="Full Fine-Tune (freeze=0, lr=5e-5, wd=5e-4)",
        freeze_stages=0,
        lr=5e-5,
        weight_decay=5e-4,
        dropout=0.3,
    ),
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def run_overfit_sanity_check(
    raw_dir: Path,
    splits_dir: Path,
    device: torch.device,
    num_samples: int = 8,
    steps: int = 35,
) -> dict[str, Any]:
    """Verify training loop & gradient flow by overfitting 8 TRAIN images."""
    set_seed(42)
    ds = PetClassificationDataset(
        "train",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        transform=build_eval_transforms(),
        limit=num_samples,
    )
    loader = DataLoader(ds, batch_size=num_samples, shuffle=False)
    images, labels, image_ids = next(iter(loader))
    images, labels = images.to(device), labels.to(device)

    model = build_cnn_classifier(
        num_classes=NUM_CLASSES, pretrained=True, freeze_stages=0, dropout=0.0
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)

    t0 = time.perf_counter()
    model.train()
    initial_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        preds = model(images).argmax(dim=-1)
        acc = float((preds == labels).float().mean().item())
    elapsed = time.perf_counter() - t0

    return {
        "num_samples": num_samples,
        "image_ids": list(image_ids),
        "steps": steps,
        "initial_loss": round(initial_loss, 5),
        "final_loss": round(final_loss, 5),
        "final_accuracy": round(acc, 4),
        "elapsed_seconds": round(elapsed, 2),
        "passed": bool(final_loss < initial_loss * 0.25 and acc >= 0.99),
    }


def train_one_epoch(
    model: ResNet50BreedClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Run one training epoch and return ``(avg_loss, accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        running_loss += float(loss.item()) * bs
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        total += bs

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_epoch(
    model: ResNet50BreedClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate model without gradient tracking and return loss, acc, y_true, y_pred."""
    model.eval()
    running_loss = 0.0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels_dev)

        running_loss += float(loss.item()) * labels.size(0)
        all_true.append(labels.numpy())
        all_pred.append(logits.argmax(dim=-1).cpu().numpy())

    y_true = np.concatenate(all_true).astype(np.int64)
    y_pred = np.concatenate(all_pred).astype(np.int64)
    avg_loss = running_loss / max(len(y_true), 1)
    acc = float((y_true == y_pred).mean())
    return avg_loss, acc, y_true, y_pred


def run_trial(
    cfg: TrialConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_dir: Path,
) -> dict[str, Any]:
    """Train a single ResNet-50 trial on TRAIN with early stopping on VAL."""
    set_seed(cfg.seed)
    use_amp = device.type == "cuda"

    model = build_cnn_classifier(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_stages=cfg.freeze_stages,
        dropout=cfg.dropout,
    ).to(device)
    summary = get_model_summary(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.max_epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        ep_t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp
        )
        val_loss, val_acc, _, _ = evaluate_epoch(
            model, val_loader, criterion, device, use_amp
        )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "trial_id": cfg.trial_id,
                "trial_label": cfg.trial_label,
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "epoch_seconds": round(ep_sec, 2),
            }
        )
        print(
            f"[{cfg.trial_id}] Epoch {epoch:02d}/{cfg.max_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({ep_sec:.1f}s)"
        )

        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                print(
                    f"[{cfg.trial_id}] Early stopping at epoch {epoch} "
                    f"(best VAL acc={best_val_acc:.4f} @ epoch {best_epoch})."
                )
                break

    training_time_sec = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    val_pred_out = predict_split(model, val_loader, device=device, use_amp=use_amp)
    val_metrics = compute_classification_metrics(
        val_pred_out["y_true"],
        val_pred_out["y_pred"],
        num_classes=NUM_CLASSES,
        elapsed_seconds=val_pred_out["elapsed_seconds"],
    )

    ckpt_path = checkpoint_dir / f"{cfg.trial_id.lower()}_resnet50.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "config": {**asdict(cfg), "num_classes": NUM_CLASSES},
            "model_summary": summary,
            "best_epoch": best_epoch,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        },
        ckpt_path,
    )

    return {
        "config": asdict(cfg),
        "model_summary": summary,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "training_time_sec": round(training_time_sec, 2),
        "val_inference_ms_per_image": round(val_pred_out["ms_per_image"], 4),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }


def plot_architecture_diagram(summary: dict[str, Any], out_path: Path) -> None:
    """Draw a clean block diagram of ResNet-50 showing frozen, fine-tuned, and new layers."""
    fig, ax = plt.subplots(figsize=(15, 4.8), dpi=180)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    frozen_set = set(summary.get("frozen_layers", []))
    stages = [
        ("Input\nImage", "3 × 224 × 224\nImageNet Norm", "#ECEFF1", "#455A64", "input"),
        ("Stem\nConv7×7 + Pool", "64 × 56 × 56\nstride 4", None, None, "stem"),
        ("Stage 1\n3× Bottleneck", "256 × 56 × 56\nstride 4", None, None, "layer1"),
        ("Stage 2\n4× Bottleneck", "512 × 28 × 28\nstride 8", None, None, "layer2"),
        ("Stage 3\n6× Bottleneck", "1024 × 14 × 14\nstride 16", None, None, "layer3"),
        ("Stage 4\n3× Bottleneck", "2048 × 7 × 7\nstride 32", None, None, "layer4"),
        ("Global\nAvgPool", "2048-D\nfeature vector", "#E8F5E9", "#2E7D32", "pool"),
        (
            "New Head\nDrop + FC",
            f"Drop({summary['dropout']})\n2048 → 37 logits",
            "#FFF3E0",
            "#E65100",
            "head",
        ),
    ]

    x_positions = [0.2 + i * 1.88 for i in range(len(stages))]
    box_w, box_h, y0 = 1.58, 1.95, 1.45

    for idx, (title, sub, fc, ec, key) in enumerate(stages):
        x = x_positions[idx]
        if key in {"stem", "layer1", "layer2", "layer3", "layer4"}:
            if key in frozen_set:
                fc, ec = "#E3F2FD", "#1565C0"
                tag = "FROZEN"
            else:
                fc, ec = "#E8EAF6", "#283593"
                tag = "FINE-TUNED"
        elif key == "head":
            tag = "NEW (TRAINED)"
        else:
            tag = ""

        rect = patches.FancyBboxPatch(
            (x, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(
            x + box_w / 2,
            y0 + box_h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            x + box_w / 2,
            y0 + box_h * 0.28,
            sub,
            ha="center",
            va="center",
            fontsize=8.0,
            color="#333333",
        )
        if tag:
            ax.text(
                x + box_w / 2,
                y0 - 0.25,
                tag,
                ha="center",
                va="top",
                fontsize=7.5,
                fontweight="bold",
                color=ec,
            )

        if idx < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.04, y0 + box_h / 2),
                xytext=(x + box_w + 0.04, y0 + box_h / 2),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.6),
            )

    ax.text(
        7.6,
        4.15,
        f"ResNet-50 Classifier Architecture ({summary['pretrained_weights']})",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        7.6,
        3.72,
        (
            f"Total Params: {summary['total_params']:,}  |  "
            f"Trainable: {summary['trainable_params']:,}  |  "
            f"Frozen: {summary['frozen_params']:,}  |  "
            f"FP32 Size: {summary['estimated_fp32_size_mb']:.2f} MB"
        ),
        ha="center",
        va="center",
        fontsize=9.5,
        color="#333333",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    history_df: pd.DataFrame, selected_trial_id: str, out_path: Path
) -> None:
    """Plot training & validation loss and accuracy curves for all trials."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    trial_ids = list(history_df["trial_id"].unique())
    cmap = plt.get_cmap("tab10")

    for i, tid in enumerate(trial_ids):
        sub = history_df[history_df["trial_id"] == tid]
        color = cmap(i % 10)
        is_best = tid == selected_trial_id
        lw = 2.6 if is_best else 1.4
        alpha = 1.0 if is_best else 0.72
        label_prefix = f"{tid} (Best)" if is_best else tid

        axes[0].plot(
            sub["epoch"], sub["train_loss"], linestyle="--", color=color, lw=lw * 0.8, alpha=alpha * 0.8
        )
        axes[0].plot(
            sub["epoch"], sub["val_loss"], linestyle="-", color=color, lw=lw, alpha=alpha, label=label_prefix
        )
        axes[1].plot(
            sub["epoch"], sub["train_acc"] * 100, linestyle="--", color=color, lw=lw * 0.8, alpha=alpha * 0.8
        )
        axes[1].plot(
            sub["epoch"], sub["val_acc"] * 100, linestyle="-", color=color, lw=lw, alpha=alpha, label=label_prefix
        )

    axes[0].set_title("Training (dashed) vs. Validation (solid) Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Training (dashed) vs. Validation (solid) Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        f"Member 2 — ResNet-50 Learning Curves (Selected on VAL: {selected_trial_id})",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    breed_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Plot row-normalized 37x37 confusion matrix."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.maximum(row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(13, 11.5), dpi=160)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (Row-Normalized)")

    ticks = np.arange(len(breed_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(breed_names, rotation=90, fontsize=7.5)
    ax.set_yticklabels(breed_names, fontsize=7.5)
    ax.set_xlabel("Predicted Breed", fontsize=10.5)
    ax.set_ylabel("True Breed", fontsize=10.5)
    ax.set_title(title, fontsize=12.5, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_predictions_vs_gt(
    preds_df: pd.DataFrame,
    test_manifest: pd.DataFrame,
    raw_dir: Path,
    out_path: Path,
) -> None:
    """Plot a 2x6 grid of TEST examples: top row correct, bottom row misclassified."""
    merged = preds_df.merge(
        test_manifest[["image_id", "image_relpath"]], on="image_id", how="left"
    )
    correct_df = merged[merged["correct"]].sort_values("confidence", ascending=False)
    wrong_df = merged[~merged["correct"]].sort_values("confidence", ascending=False)

    chosen_correct = correct_df.drop_duplicates("true_breed").head(6)
    chosen_wrong = wrong_df.drop_duplicates("true_breed").head(6)
    rows = [chosen_correct, chosen_wrong]

    fig, axes = plt.subplots(2, 6, figsize=(16, 6.2), dpi=160)
    row_titles = ["Correct TEST Predictions", "Misclassified TEST Examples"]
    for r, subset in enumerate(rows):
        for c in range(6):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(subset):
                continue
            item = subset.iloc[c]
            img = load_image_rgb(raw_dir / str(item["image_relpath"]))
            ax.imshow(img)
            color = "#1B5E20" if bool(item["correct"]) else "#B71C1C"
            ax.set_title(
                f"GT: {item['true_breed']}\nPred: {item['pred_breed']}\n({item['confidence']*100:.1f}%)",
                fontsize=8.0,
                color=color,
                fontweight="bold",
            )
            if c == 0:
                ax.text(
                    -0.12,
                    0.5,
                    row_titles[r],
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=9.5,
                    fontweight="bold",
                )

    fig.suptitle(
        "Member 2 — ResNet-50 TEST Predictions vs. Ground Truth",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_all_experiments(
    raw_dir: Path = DEFAULT_RAW_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    models_dir: Path = PROJECT_ROOT / "models" / "cnn",
    tables_dir: Path = PROJECT_ROOT / "results" / "tables",
    figures_dir: Path = PROJECT_ROOT / "results" / "figures",
    num_workers: int = 2,
    trials: tuple[TrialConfig, ...] = DEFAULT_TRIALS,
) -> dict[str, Any]:
    """Run overfit sanity check, VAL trials, single TEST evaluation, and save all artifacts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_info = get_hardware_info(device)
    print("Hardware:", json.dumps(hw_info, indent=2))

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 1: 8-Image Overfit Sanity Check ===")
    overfit_res = run_overfit_sanity_check(raw_dir, splits_dir, device)
    print("Overfit check:", json.dumps(overfit_res, indent=2))
    if not overfit_res["passed"]:
        raise RuntimeError(f"Overfit sanity check failed: {overfit_res}")

    train_ds = PetClassificationDataset(
        "train", raw_dir=raw_dir, splits_dir=splits_dir, transform=build_train_transforms()
    )
    val_ds = PetClassificationDataset(
        "val", raw_dir=raw_dir, splits_dir=splits_dir, transform=build_eval_transforms()
    )
    test_ds = PetClassificationDataset(
        "test", raw_dir=raw_dir, splits_dir=splits_dir, transform=build_eval_transforms()
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, num_workers=num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=pin
    )

    print(f"\n=== Step 2: Running {len(trials)} ResNet-50 VAL Trials ===")
    trial_results: list[dict[str, Any]] = []
    all_history_rows: list[dict[str, Any]] = []
    for cfg in trials:
        print(f"\n--- Trial {cfg.trial_id}: {cfg.trial_label} ---")
        res = run_trial(cfg, train_loader, val_loader, device, models_dir)
        trial_results.append(res)
        all_history_rows.extend(res["history"])

    best_trial = max(
        trial_results, key=lambda r: (r["val_accuracy"], r["val_macro_f1"])
    )
    best_tid = best_trial["config"]["trial_id"]
    print(
        f"\n=== Selected Best Trial on VAL: {best_tid} "
        f"(VAL acc={best_trial['val_accuracy']:.4f}, macro-F1={best_trial['val_macro_f1']:.4f}) ==="
    )

    best_ckpt_src = Path(best_trial["checkpoint_path"])
    best_ckpt_dst = models_dir / "best_resnet50.pt"
    best_ckpt_dst.write_bytes(best_ckpt_src.read_bytes())
    best_ckpt_sha256 = sha256_file(best_ckpt_dst)

    print("\n=== Step 3: Single Final Evaluation on TEST ===")
    ckpt = torch.load(best_ckpt_dst, map_location=device, weights_only=False)
    best_cfg = best_trial["config"]
    model = build_cnn_classifier(
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_stages=int(best_cfg["freeze_stages"]),
        dropout=float(best_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_out = predict_split(
        model, test_loader, device=device, use_amp=(device.type == "cuda")
    )
    test_metrics = compute_classification_metrics(
        test_out["y_true"],
        test_out["y_pred"],
        num_classes=NUM_CLASSES,
        elapsed_seconds=test_out["elapsed_seconds"],
    )
    print(
        f"[TEST - {best_tid}] Accuracy: {test_metrics['accuracy']*100:.2f}% | "
        f"Macro-F1: {test_metrics['macro_f1']*100:.2f}% | "
        f"Inference: {test_out['ms_per_image']:.3f} ms/img"
    )

    summary_rows: list[dict[str, Any]] = []
    for r in trial_results:
        c = r["config"]
        ms = r["model_summary"]
        summary_rows.append(
            {
                "trial_id": c["trial_id"],
                "trial_label": c["trial_label"],
                "split": "VAL",
                "freeze_stages": c["freeze_stages"],
                "lr": c["lr"],
                "weight_decay": c["weight_decay"],
                "dropout": c["dropout"],
                "epochs_run": r["epochs_run"],
                "best_epoch": r["best_epoch"],
                "accuracy": round(r["val_accuracy"], 6),
                "macro_f1": round(r["val_macro_f1"], 6),
                "total_params": ms["total_params"],
                "trainable_params": ms["trainable_params"],
                "model_size_mb": ms["estimated_fp32_size_mb"],
                "training_time_sec": r["training_time_sec"],
                "inference_ms_per_image": r["val_inference_ms_per_image"],
                "is_selected": c["trial_id"] == best_tid,
            }
        )
    best_ms = best_trial["model_summary"]
    summary_rows.append(
        {
            "trial_id": f"{best_tid}_TEST",
            "trial_label": f"Selected ({best_cfg['trial_label']}) — Single TEST Eval",
            "split": "TEST",
            "freeze_stages": best_cfg["freeze_stages"],
            "lr": best_cfg["lr"],
            "weight_decay": best_cfg["weight_decay"],
            "dropout": best_cfg["dropout"],
            "epochs_run": best_trial["epochs_run"],
            "best_epoch": best_trial["best_epoch"],
            "accuracy": round(test_metrics["accuracy"], 6),
            "macro_f1": round(test_metrics["macro_f1"], 6),
            "total_params": best_ms["total_params"],
            "trainable_params": best_ms["trainable_params"],
            "model_size_mb": best_ms["estimated_fp32_size_mb"],
            "training_time_sec": best_trial["training_time_sec"],
            "inference_ms_per_image": round(test_out["ms_per_image"], 4),
            "is_selected": True,
        }
    )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tables_dir / "cnn_trials_summary.csv", index=False)

    history_df = pd.DataFrame(all_history_rows)
    history_df.to_csv(tables_dir / "cnn_training_history.csv", index=False)

    mapping = load_breed_mapping(splits_dir)
    label_to_breed = mapping["label_to_breed"]
    breed_names = [label_to_breed[str(i)] for i in range(NUM_CLASSES)]

    preds_df = pd.DataFrame(
        {
            "image_id": test_out["image_ids"],
            "true_label": test_out["y_true"],
            "pred_label": test_out["y_pred"],
            "true_breed": [label_to_breed[str(int(y))] for y in test_out["y_true"]],
            "pred_breed": [label_to_breed[str(int(y))] for y in test_out["y_pred"]],
            "confidence": np.round(test_out["confidences"], 6),
            "correct": test_out["y_true"] == test_out["y_pred"],
        }
    )
    preds_df.to_csv(tables_dir / "cnn_test_predictions.csv", index=False)

    metrics_payload = {
        "member": "Member 2 — Pretrained CNN Classifier (ResNet-50)",
        "backbone": DEFAULT_CNN_BACKBONE,
        "pretrained_weights": DEFAULT_PRETRAINED_WEIGHTS,
        "shared_protocol": SHARED_CLASSIFIER_PROTOCOL,
        "hardware": hw_info,
        "overfit_sanity_check": overfit_res,
        "selected_trial_id": best_tid,
        "selected_config": best_cfg,
        "model_summary": best_ms,
        "checkpoint": {
            "path": "models/cnn/best_resnet50.pt",
            "sha256": best_ckpt_sha256,
            "size_mb": round(best_ckpt_dst.stat().st_size / (1024 ** 2), 2),
        },
        "val_trials": [
            {k: v for k, v in r.items() if k not in {"history", "checkpoint_path"}}
            for r in trial_results
        ],
        "test_metrics": test_metrics,
    }
    (tables_dir / "cnn_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    plot_architecture_diagram(best_ms, figures_dir / "fig_m2_cnn_architecture.png")
    plot_training_curves(
        history_df, best_tid, figures_dir / "fig_m2_cnn_training_curves.png"
    )
    plot_confusion_matrix(
        np.asarray(test_metrics["confusion_matrix"]),
        breed_names,
        title=(
            f"ResNet-50 ({best_tid}) TEST Confusion Matrix — "
            f"Acc: {test_metrics['accuracy']*100:.2f}%, Macro-F1: {test_metrics['macro_f1']*100:.2f}%"
        ),
        out_path=figures_dir / "fig_m2_cnn_confusion_matrix.png",
    )
    plot_predictions_vs_gt(
        preds_df,
        test_ds.manifest,
        raw_dir,
        figures_dir / "fig_m2_cnn_predictions_vs_gt.png",
    )
    print("\nAll Member 2 Milestone 2 tables and figures saved successfully!")
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Member 2 ResNet-50 classifier (Milestone 2)."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models" / "cnn")
    parser.add_argument("--tables-dir", type=Path, default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "results" / "figures")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all_experiments(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        num_workers=args.num_workers,
    )
