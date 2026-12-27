"""Member 4 — Milestone 2: ConvNeXt-Tiny (Classifier 3) Training, VAL Selection & Single TEST Eval.

Shared Milestone 2 Classifier Training Protocol (aligned with Members 2 & 3)
---------------------------------------------------------------------------
- Splits: Fixed Milestone 1 splits (TRAIN=2,944, VAL=736, TEST=3,669), 37 breeds.
- Input: 224x224 RGB, ImageNet mean/std normalization.
- Augmentation (TRAIN only): RandomResizedCrop(224, scale=(0.8, 1.0)),
  RandomHorizontalFlip(0.5), ColorJitter(0.2, 0.2, 0.2, 0.05).
- Eval transform: Resize(256) -> CenterCrop(224).
- Loss: CrossEntropyLoss(label_smoothing=0.0).
- Optimizer: AdamW(weight_decay=1e-4) + CosineAnnealingLR(T_max=15, eta_min=1e-6).
- Batch size: 32 | Epoch budget: 15 | Early stopping: patience=4 on VAL accuracy (min_delta=1e-4).
- Seed: 42 | Initial search budget: 5 trials (<= 8 cap) on VAL | TEST evaluated ONCE on winner.

CLI usage:
    python -m src.classification.convnext.train
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision

from src.classification.convnext.model import (
    DEFAULT_CONVNEXT_BACKBONE,
    DEFAULT_CONVNEXT_WEIGHTS,
    build_convnext_classifier,
    get_convnext_model_summary,
)
from src.classification.convnext.predict import (
    PetClassificationDataset,
    build_eval_transforms,
    compute_file_sha256,
    evaluate_classifier,
    get_ordered_breed_names,
    load_convnext_checkpoint,
)
from src.data.dataset_loader import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
    load_split_manifest,
)
from src.evaluation.confusion_matrix import top_confused_pairs
from src.evaluation.visualization import (
    plot_confusion_matrix,
    plot_convnext_architecture_diagram,
    plot_predictions_vs_ground_truth,
    plot_training_curves,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "convnext"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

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
class ConvNeXtTrialConfig:
    """Reproducible configuration for one initial ConvNeXt-Tiny VAL trial."""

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


# 5 controlled initial trials (<= 8 allowed by the assignment)
DEFAULT_CONVNEXT_TRIALS: tuple[ConvNeXtTrialConfig, ...] = (
    ConvNeXtTrialConfig(
        trial_id="N1",
        trial_label="Head Only (freeze=5, lr=1e-3)",
        freeze_stages=5,
        lr=1e-3,
        dropout=0.1,
    ),
    ConvNeXtTrialConfig(
        trial_id="N2",
        trial_label="Unfreeze Stage 4 (freeze=4, lr=3e-4)",
        freeze_stages=4,
        lr=3e-4,
        dropout=0.2,
    ),
    ConvNeXtTrialConfig(
        trial_id="N3",
        trial_label="Unfreeze Stages 3+4 (freeze=3, lr=1e-4)",
        freeze_stages=3,
        lr=1e-4,
        dropout=0.2,
    ),
    ConvNeXtTrialConfig(
        trial_id="N4",
        trial_label="Full Fine-Tune (freeze=0, lr=1e-4)",
        freeze_stages=0,
        lr=1e-4,
        dropout=0.2,
    ),
    ConvNeXtTrialConfig(
        trial_id="N5",
        trial_label="Full Fine-Tune Conservative (freeze=0, lr=5e-5)",
        freeze_stages=0,
        lr=5e-5,
        dropout=0.2,
    ),
)


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def run_overfit_sanity_check(
    device: torch.device,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    num_samples: int = 8,
    steps: int = 35,
    lr: float = 5e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify loss descent, finite gradients, and 100% memorization on 8 TRAIN images."""
    set_seed(seed)
    train_df = load_split_manifest("train", splits_dir=splits_dir)
    stride = max(1, len(train_df) // num_samples)
    subset_indices = [i * stride for i in range(num_samples)]

    ds = PetClassificationDataset(
        split="train",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        transform=build_eval_transforms(),
        indices=subset_indices,
    )
    loader = DataLoader(ds, batch_size=num_samples, shuffle=False)
    imgs, labels, img_ids = next(iter(loader))
    imgs = imgs.to(device)
    labels_dev = torch.as_tensor(labels, dtype=torch.long, device=device)

    model = build_convnext_classifier(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_stages=4,
        dropout=0.0,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    model.train()
    initial_loss = 0.0
    final_loss = 0.0
    t0 = time.perf_counter()

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss = criterion(logits, labels_dev)
        if step == 0:
            initial_loss = float(loss.item())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        final_loss = float(loss.item())

    model.eval()
    with torch.inference_mode():
        preds = torch.argmax(model(imgs), dim=1)
        final_acc = float((preds == labels_dev).float().mean().item())
    elapsed = time.perf_counter() - t0
    passed = bool(final_loss < initial_loss * 0.25 and final_acc >= 0.99)
    if not passed:
        raise RuntimeError(
            f"ConvNeXt-Tiny 8-image overfit check failed: "
            f"loss {initial_loss:.4f} -> {final_loss:.4f}, acc={final_acc:.4f}"
        )

    return {
        "num_samples": int(num_samples),
        "image_ids": [str(x) for x in img_ids],
        "labels": [int(x) for x in labels.tolist()],
        "steps": int(steps),
        "initial_loss": round(initial_loss, 5),
        "final_loss": round(final_loss, 5),
        "final_accuracy": round(final_acc, 4),
        "elapsed_seconds": round(elapsed, 2),
        "passed": passed,
    }


def train_one_convnext_trial(
    cfg: ConvNeXtTrialConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Train one ConvNeXt-Tiny configuration with custom PyTorch loop & VAL early stopping."""
    set_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = build_convnext_classifier(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_stages=cfg.freeze_stages,
        dropout=cfg.dropout,
    ).to(device)
    model_summary = get_convnext_model_summary(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.max_epochs,
        eta_min=1e-6,
    )
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_eval: dict[str, Any] | None = None
    no_improve = 0
    min_delta = float(SHARED_CLASSIFIER_PROTOCOL["early_stopping_min_delta"])

    t_start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels_dev = torch.as_tensor(labels, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels_dev)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = int(images.shape[0])
            running_loss += float(loss.item()) * batch_n
            running_correct += int((torch.argmax(logits, dim=1) == labels_dev).sum().item())
            running_total += batch_n

        scheduler.step()
        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        val_eval = evaluate_classifier(
            model=model,
            dataloader=val_loader,
            device=device,
            criterion=criterion,
            num_classes=NUM_CLASSES,
            use_amp=amp_enabled,
        )
        val_loss = float(val_eval["loss"])
        val_acc = float(val_eval["metrics"]["accuracy"])
        val_f1 = float(val_eval["metrics"]["macro_f1"])

        history.append(
            {
                "trial_id": cfg.trial_id,
                "epoch": int(epoch),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(train_loss, 5),
                "train_accuracy": round(train_acc, 6),
                "val_loss": round(val_loss, 5),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
            }
        )

        improved = (val_acc > best_val_acc + min_delta) or (
            abs(val_acc - best_val_acc) <= min_delta and val_f1 > best_val_f1 + 1e-6
        )
        if improved:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_eval = val_eval
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"[{cfg.trial_id}] Epoch {epoch:02d}/{cfg.max_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% val_f1={val_f1*100:.2f}% "
            f"{'*' if no_improve == 0 else ''}",
            flush=True,
        )

        if no_improve >= cfg.patience:
            print(f"[{cfg.trial_id}] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    train_elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    assert best_state_dict is not None and best_val_eval is not None
    return {
        "config": asdict(cfg),
        "model_summary": model_summary,
        "history": history,
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "val_loss": round(best_val_loss, 5),
        "val_accuracy": round(best_val_acc, 6),
        "val_macro_f1": round(best_val_f1, 6),
        "val_weighted_f1": round(float(best_val_eval["metrics"]["weighted_f1"]), 6),
        "training_time_sec": round(train_elapsed, 2),
        "peak_gpu_memory_mb": round(peak_vram_mb, 2),
        "inference_ms_per_image": round(float(best_val_eval["inference_ms_per_image"]), 4),
        "best_state_dict": best_state_dict,
    }


def run_convnext_experiment(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    num_workers: int = 2,
    trials: tuple[ConvNeXtTrialConfig, ...] = DEFAULT_CONVNEXT_TRIALS,
    skip_overfit_check: bool = False,
) -> dict[str, Any]:
    """Run ConvNeXt-Tiny overfit check, <=8 VAL trials, single TEST eval & generate all artifacts."""
    if len(trials) > int(SHARED_CLASSIFIER_PROTOCOL["max_initial_trials"]):
        raise ValueError(
            f"Initial trial count {len(trials)} exceeds cap of "
            f"{SHARED_CLASSIFIER_PROTOCOL['max_initial_trials']}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_path = Path(models_dir)
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    print(f"=== Member 4 Classifier 3 (ConvNeXt-Tiny) on {device} ===", flush=True)
    hw_info = get_hardware_info(device)
    print(f"Hardware: {hw_info}", flush=True)

    overfit_res = (
        {"skipped": True}
        if skip_overfit_check
        else run_overfit_sanity_check(device=device, raw_dir=raw_dir, splits_dir=splits_dir)
    )
    print(f"Overfit sanity check: {overfit_res}", flush=True)

    train_ds = PetClassificationDataset("train", raw_dir=raw_dir, splits_dir=splits_dir)
    val_ds = PetClassificationDataset("val", raw_dir=raw_dir, splits_dir=splits_dir)
    test_ds = PetClassificationDataset("test", raw_dir=raw_dir, splits_dir=splits_dir)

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

    trial_results: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None

    for cfg in trials:
        print(f"\n--- Running Trial {cfg.trial_id}: {cfg.trial_label} ---", flush=True)
        res = train_one_convnext_trial(cfg, train_loader, val_loader, device)
        state = res.pop("best_state_dict")
        all_history.extend(res["history"])
        trial_results.append(res)

        # Rank strictly on VAL (primary: VAL macro-F1, tie-break: VAL accuracy, -VAL loss)
        is_better = best_result is None or (
            (res["val_macro_f1"], res["val_accuracy"], -res["val_loss"])
            > (best_result["val_macro_f1"], best_result["val_accuracy"], -best_result["val_loss"])
        )
        if is_better:
            best_result = res
            best_state_dict = state

    assert best_result is not None and best_state_dict is not None
    selected_id = str(best_result["config"]["trial_id"])
    print(
        f"\n>>> Selected ConvNeXt-Tiny Trial on VAL: {selected_id} "
        f"(VAL acc={best_result['val_accuracy']*100:.2f}%, "
        f"VAL macro-F1={best_result['val_macro_f1']*100:.2f}%)",
        flush=True,
    )

    # Save frozen best VAL checkpoint
    ckpt_path = models_path / "best_convnext_tiny.pt"
    torch.save(
        {
            "arch": "convnext_tiny",
            "backbone": DEFAULT_CONVNEXT_BACKBONE,
            "pretrained_weights": DEFAULT_CONVNEXT_WEIGHTS,
            "num_classes": NUM_CLASSES,
            "selected_trial_id": selected_id,
            "config": best_result["config"],
            "model_summary": best_result["model_summary"],
            "val_accuracy": best_result["val_accuracy"],
            "val_macro_f1": best_result["val_macro_f1"],
            "best_epoch": best_result["best_epoch"],
            "model_state_dict": best_state_dict,
        },
        ckpt_path,
    )
    ckpt_sha = compute_file_sha256(ckpt_path)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)

    # Reload from disk cleanly to verify reproducibility, then evaluate ONCE on TEST
    reloaded_model, _, _ = load_convnext_checkpoint(ckpt_path, device=device)
    val_verify = evaluate_classifier(reloaded_model, val_loader, device=device)
    val_repro_diff = abs(float(val_verify["metrics"]["accuracy"]) - float(best_result["val_accuracy"]))
    print(
        f"Checkpoint reload VAL verification: acc={val_verify['metrics']['accuracy']*100:.2f}% "
        f"(diff={val_repro_diff:.6f}), sha256={ckpt_sha[:16]}...",
        flush=True,
    )

    print("Running single authorized TEST evaluation for selected ConvNeXt-Tiny...", flush=True)
    test_eval = evaluate_classifier(reloaded_model, test_loader, device=device)
    test_metrics = test_eval["metrics"]
    breed_names = get_ordered_breed_names(splits_dir=splits_dir)
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.int64)
    confused = top_confused_pairs(cm, breed_names, top_k=10)

    print(
        f">>> ConvNeXt-Tiny ({selected_id}) TEST: "
        f"acc={test_metrics['accuracy']*100:.2f}%, "
        f"macro-F1={test_metrics['macro_f1']*100:.2f}%, "
        f"inference={test_eval['inference_ms_per_image']:.2f} ms/img",
        flush=True,
    )

    # Save aligned TEST predictions CSV
    test_pred_df = pd.DataFrame(
        {
            "image_id": test_eval["image_ids"],
            "true_label": test_eval["y_true"],
            "true_breed": [breed_names[int(i)] for i in test_eval["y_true"]],
            "pred_label": test_eval["y_pred"],
            "pred_breed": [breed_names[int(i)] for i in test_eval["y_pred"]],
            "confidence": np.round(test_eval["confidences"], 6),
            "correct": (test_eval["y_true"] == test_eval["y_pred"]),
        }
    )
    test_pred_df.to_csv(tables_path / "convnext_test_predictions.csv", index=False)

    # Save training history CSV
    pd.DataFrame(all_history).to_csv(tables_path / "convnext_training_history.csv", index=False)

    # Save trials summary CSV (matching cnn_trials_summary.csv & transformer_classifier_trials.csv)
    summary_rows: list[dict[str, Any]] = []
    for res in trial_results:
        c = res["config"]
        ms = res["model_summary"]
        summary_rows.append(
            {
                "trial_id": c["trial_id"],
                "trial_label": c["trial_label"],
                "architecture": "convnext_tiny",
                "split": "VAL",
                "freeze_stages": c["freeze_stages"],
                "lr": c["lr"],
                "weight_decay": c["weight_decay"],
                "batch_size": c["batch_size"],
                "dropout": c["dropout"],
                "epochs_run": res["epochs_run"],
                "best_epoch": res["best_epoch"],
                "loss": res["val_loss"],
                "accuracy": res["val_accuracy"],
                "macro_f1": res["val_macro_f1"],
                "weighted_f1": res["val_weighted_f1"],
                "total_params": ms["total_params"],
                "trainable_params": ms["trainable_params"],
                "model_size_mb": ms["estimated_fp32_size_mb"],
                "training_time_sec": res["training_time_sec"],
                "peak_gpu_memory_mb": res["peak_gpu_memory_mb"],
                "inference_ms_per_image": res["inference_ms_per_image"],
                "is_selected": c["trial_id"] == selected_id,
            }
        )
    best_cfg = best_result["config"]
    best_ms = best_result["model_summary"]
    summary_rows.append(
        {
            "trial_id": f"{selected_id}_TEST",
            "trial_label": f"Selected convnext_tiny ({selected_id}) — Single TEST Eval",
            "architecture": "convnext_tiny",
            "split": "TEST",
            "freeze_stages": best_cfg["freeze_stages"],
            "lr": best_cfg["lr"],
            "weight_decay": best_cfg["weight_decay"],
            "batch_size": best_cfg["batch_size"],
            "dropout": best_cfg["dropout"],
            "epochs_run": best_result["epochs_run"],
            "best_epoch": best_result["best_epoch"],
            "loss": round(float(test_eval["loss"]), 5),
            "accuracy": round(float(test_metrics["accuracy"]), 6),
            "macro_f1": round(float(test_metrics["macro_f1"]), 6),
            "weighted_f1": round(float(test_metrics["weighted_f1"]), 6),
            "total_params": best_ms["total_params"],
            "trainable_params": best_ms["trainable_params"],
            "model_size_mb": best_ms["estimated_fp32_size_mb"],
            "training_time_sec": best_result["training_time_sec"],
            "peak_gpu_memory_mb": best_result["peak_gpu_memory_mb"],
            "inference_ms_per_image": round(float(test_eval["inference_ms_per_image"]), 4),
            "is_selected": True,
        }
    )
    pd.DataFrame(summary_rows).to_csv(tables_path / "convnext_trials_summary.csv", index=False)

    # Save full metrics JSON
    per_breed_f1 = {
        breed_names[i]: round(float(test_metrics["per_class_f1"][i]), 6)
        for i in range(NUM_CLASSES)
    }
    full_payload: dict[str, Any] = {
        "member": "Member 4 — Milestone 2: Third Advanced Classifier (ConvNeXt-Tiny)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": DEFAULT_CONVNEXT_BACKBONE,
        "pretrained_weights": DEFAULT_CONVNEXT_WEIGHTS,
        "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds), "num_classes": NUM_CLASSES},
        "shared_protocol": SHARED_CLASSIFIER_PROTOCOL,
        "hardware": hw_info,
        "overfit_sanity_check": overfit_res,
        "selected_trial_id": selected_id,
        "selected_config": best_cfg,
        "model_summary": best_ms,
        "checkpoint": {
            "path": "models/convnext/best_convnext_tiny.pt",
            "sha256": ckpt_sha,
            "size_mb": ckpt_size_mb,
            "val_reload_acc_diff": round(val_repro_diff, 8),
            "git_ignored": True,
        },
        "selected_val_metrics": {
            "best_epoch": best_result["best_epoch"],
            "loss": best_result["val_loss"],
            "accuracy": best_result["val_accuracy"],
            "macro_f1": best_result["val_macro_f1"],
            "weighted_f1": best_result["val_weighted_f1"],
            "training_time_sec": best_result["training_time_sec"],
            "peak_gpu_memory_mb": best_result["peak_gpu_memory_mb"],
            "inference_ms_per_image": best_result["inference_ms_per_image"],
        },
        "val_trials": [
            {k: v for k, v in r.items() if k != "history"} for r in trial_results
        ],
        "test_metrics": {
            "loss": round(float(test_eval["loss"]), 5),
            "accuracy": float(test_metrics["accuracy"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "weighted_f1": float(test_metrics["weighted_f1"]),
            "macro_precision": float(test_metrics["macro_precision"]),
            "macro_recall": float(test_metrics["macro_recall"]),
            "inference_elapsed_seconds": round(float(test_eval["elapsed_seconds"]), 3),
            "inference_ms_per_image": round(float(test_eval["inference_ms_per_image"]), 4),
            "per_breed_f1": per_breed_f1,
            "top_confused_pairs": confused,
            "confusion_matrix": test_metrics["confusion_matrix"],
        },
    }
    with open(tables_path / "convnext_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(full_payload, handle, indent=2)

    # Generate all 4 required Classifier 3 figures
    plot_convnext_architecture_diagram(
        best_ms,
        figures_path / "fig_m2_convnext_architecture.png",
    )
    plot_training_curves(
        best_result["history"],
        title=f"ConvNeXt-Tiny ({selected_id}: {best_cfg['trial_label']}) — Training & Validation Curves",
        output_path=figures_path / "fig_m2_convnext_training_curves.png",
        best_epoch=best_result["best_epoch"],
    )
    plot_confusion_matrix(
        cm=cm,
        class_names=breed_names,
        title=(
            f"ConvNeXt-Tiny ({selected_id}) — TEST Confusion Matrix "
            f"(Acc={test_metrics['accuracy']*100:.2f}%, Macro-F1={test_metrics['macro_f1']*100:.2f}%)"
        ),
        output_path=figures_path / "fig_m2_convnext_confusion_matrix.png",
        normalize=True,
    )
    test_img_paths = [Path(raw_dir) / str(p) for p in test_ds.manifest["image_relpath"]]
    plot_predictions_vs_ground_truth(
        image_paths=test_img_paths,
        image_ids=test_eval["image_ids"],
        y_true=test_eval["y_true"],
        y_pred=test_eval["y_pred"],
        confidences=test_eval["confidences"],
        class_names=breed_names,
        title=f"ConvNeXt-Tiny ({selected_id}) — Sample TEST Predictions vs. Ground Truth",
        output_path=figures_path / "fig_m2_convnext_predictions_vs_gt.png",
    )

    print("All ConvNeXt-Tiny tables and figures saved cleanly.", flush=True)
    return full_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate ConvNeXt-Tiny (Classifier 3).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--skip-overfit-check", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_convnext_experiment(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        num_workers=args.num_workers,
        skip_overfit_check=args.skip_overfit_check,
    )
