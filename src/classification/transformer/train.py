"""Training, VAL hyperparameter/freezing selection, and single TEST evaluation for Transformer Classifier.

Member 3 — Milestone 2 (`src/classification/transformer/train.py`).

Protocol:
1. Uses Member 1's fixed splits (`TRAIN=2944`, `VAL=736`, `TEST=3669`, 37 breeds).
2. Runs a tiny 8-image overfit sanity check first to verify loss descent and gradient flow.
3. Trains up to 4 controlled VAL trials (`<= 8` trial cap) under the Common Classification Protocol:
   - Same `224x224` RandomResizedCrop + HorizontalFlip + ColorJitter augmentation on TRAIN.
   - Same `Resize(256) + CenterCrop(224)` + ImageNet normalization on VAL and TEST.
   - Same `CrossEntropyLoss`, `AdamW (weight_decay=1e-4)`, `CosineAnnealingLR`, `batch_size=32`,
     `max_epochs=15`, and early stopping on VAL accuracy (`patience=4`).
4. Saves the single best VAL checkpoint (`models/transformer/best_vit_b_16.pt`, git-ignored),
   records its SHA-256 hash, evaluates ONCE on TEST, compares against Milestone 1's best K-NN
   (`92.53%` VAL / `90.52%` TEST on frozen ViT-B/16 features), and writes all tables & figures.

CLI usage:
    python -m src.classification.transformer.train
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

from src.classification.transformer.model import (
    COMMON_CLASSIFICATION_PROTOCOL,
    DEFAULT_INPUT_SIZE,
    NUM_BREED_CLASSES,
    build_transformer_classifier,
    get_transformer_model_summary,
)
from src.classification.transformer.predict import (
    PetClassificationDataset,
    compute_file_sha256,
    evaluate_classifier,
    get_ordered_breed_names,
    load_transformer_checkpoint,
    plot_transformer_architecture_diagram,
    plot_transformer_confusion_matrix,
    plot_transformer_predictions_vs_gt,
    plot_transformer_training_curves,
)
from src.data import DEFAULT_RAW_DIR, DEFAULT_SPLITS_DIR, load_split_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "transformer"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

# Milestone 1 best K-NN baseline (Frozen ViT-B/16 768-D + Cosine 9-NN, Table 1.2)
M1_BEST_KNN_BASELINE: dict[str, Any] = {
    "method": "Milestone 1 Best K-NN (Frozen ViT-B/16 + Cosine K=9)",
    "val_accuracy": 0.925272,
    "val_macro_f1": 0.925101,
    "test_accuracy": 0.905151,
    "test_macro_f1": 0.903743,
}


@dataclass(frozen=True)
class TransformerTrialConfig:
    """Reproducible configuration for one Transformer Classifier VAL trial."""

    trial_id: str
    trial_label: str
    arch: str = "vit_b_16"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 15
    patience: int = 4
    freeze_encoder_blocks: int = 0
    dropout: float = 0.1
    freeze_final_norm: bool = False
    pretrained: bool = True
    seed: int = 42


DEFAULT_TRIALS: tuple[TransformerTrialConfig, ...] = (
    TransformerTrialConfig(
        trial_id="T1",
        trial_label="Frozen Backbone Linear Probe (freeze=12/12, lr=1e-3)",
        lr=1e-3,
        freeze_encoder_blocks=12,
        dropout=0.1,
    ),
    TransformerTrialConfig(
        trial_id="T2",
        trial_label="Partial Fine-Tune Top-4 Blocks (freeze=8/12, lr=1e-4)",
        lr=1e-4,
        freeze_encoder_blocks=8,
        dropout=0.1,
    ),
    TransformerTrialConfig(
        trial_id="T3",
        trial_label="Partial Fine-Tune Top-6 Blocks (freeze=6/12, lr=1e-4)",
        lr=1e-4,
        freeze_encoder_blocks=6,
        dropout=0.1,
    ),
    TransformerTrialConfig(
        trial_id="T4",
        trial_label="Full Fine-Tune All 12 Blocks (freeze=0/12, lr=3e-5)",
        lr=3e-5,
        freeze_encoder_blocks=0,
        dropout=0.1,
    ),
)


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_tiny_overfit_check(
    device: torch.device,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    num_samples: int = 8,
    steps: int = 30,
    lr: float = 5e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify loss descent, finite gradients, and 100% memorization on 8 TRAIN images."""
    set_seed(seed)
    # Pick 8 images spanning distinct classes (every ~350th row in TRAIN)
    full_train_df = load_split_manifest("train", splits_dir=splits_dir)
    step_stride = max(1, len(full_train_df) // num_samples)
    subset_indices = [i * step_stride for i in range(num_samples)]

    ds = PetClassificationDataset(
        split="train",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        augment=False,
        indices=subset_indices,
    )
    loader = DataLoader(ds, batch_size=num_samples, shuffle=False)
    imgs, labels, img_ids = next(iter(loader))
    imgs = imgs.to(device)
    labels_dev = torch.as_tensor(labels, dtype=torch.long, device=device)

    model = build_transformer_classifier(
        arch="vit_b_16",
        num_classes=NUM_BREED_CLASSES,
        pretrained=True,
        freeze_encoder_blocks=8,
        dropout=0.0,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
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

    passed = bool(final_loss < initial_loss * 0.20 and final_acc >= 0.99)
    if not passed:
        raise RuntimeError(
            f"Overfit sanity check failed: initial_loss={initial_loss:.4f}, "
            f"final_loss={final_loss:.4f}, final_acc={final_acc:.4f}"
        )

    return {
        "num_samples": int(num_samples),
        "image_ids": [str(x) for x in img_ids],
        "labels": [int(x) for x in labels],
        "steps": int(steps),
        "initial_loss": round(initial_loss, 5),
        "final_loss": round(final_loss, 5),
        "final_accuracy": round(final_acc, 4),
        "elapsed_seconds": round(elapsed, 2),
        "passed": passed,
    }


def _is_better_val(
    candidate: tuple[float, float, float],
    best: tuple[float, float, float],
    tol: float = 1e-6,
) -> bool:
    """Compare `(val_acc, val_macro_f1, -val_loss)` lexicographically with float tolerance."""
    c_acc, c_f1, c_neg_loss = candidate
    b_acc, b_f1, b_neg_loss = best
    if c_acc > b_acc + tol:
        return True
    if abs(c_acc - b_acc) <= tol:
        if c_f1 > b_f1 + tol:
            return True
        if abs(c_f1 - b_f1) <= tol and c_neg_loss > b_neg_loss + tol:
            return True
    return False


def train_single_trial(
    cfg: TransformerTrialConfig,
    train_ds: PetClassificationDataset,
    val_ds: PetClassificationDataset,
    device: torch.device,
    num_workers: int = 0,
    progress_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Train one TransformerClassifier trial on TRAIN and select best epoch on VAL."""
    set_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)

    use_workers = num_workers if len(train_ds) >= 64 else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=use_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(use_workers > 0),
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=use_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(use_workers > 0),
    )

    model = build_transformer_classifier(
        arch=cfg.arch,
        num_classes=NUM_BREED_CLASSES,
        pretrained=cfg.pretrained,
        freeze_encoder_blocks=cfg.freeze_encoder_blocks,
        dropout=cfg.dropout,
        freeze_final_norm=cfg.freeze_final_norm,
    ).to(device)
    summary = get_transformer_model_summary(model)

    criterion = nn.CrossEntropyLoss()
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
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = (-1.0, -1.0, -1e9)
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_eval: dict[str, Any] | None = None
    epochs_no_improve = 0
    history_rows: list[dict[str, Any]] = []
    start_epoch = 1
    prior_elapsed_sec = 0.0

    if progress_cache_path is not None and progress_cache_path.is_file():
        prog = torch.load(progress_cache_path, map_location="cpu", weights_only=False)
        model.load_state_dict(prog["current_model_state"])
        optimizer.load_state_dict(prog["optimizer_state"])
        scheduler.load_state_dict(prog["scheduler_state"])
        best_score = tuple(prog["best_score"])
        best_epoch = int(prog["best_epoch"])
        best_state = prog["best_state"]
        best_val_eval = prog["best_val_eval"]
        epochs_no_improve = int(prog["epochs_no_improve"])
        history_rows = list(prog["history_rows"])
        start_epoch = int(prog["last_epoch"]) + 1
        prior_elapsed_sec = float(prog.get("elapsed_sec", 0.0))
        print(
            f"\n--- [{cfg.trial_id}] Resuming in-progress trial at epoch {start_epoch}/{cfg.max_epochs} ---",
            flush=True,
        )
    else:
        print(
            f"\n--- [{cfg.trial_id}] {cfg.trial_label} | "
            f"trainable={summary['trainable_params']:,}/{summary['total_params']:,} ---",
            flush=True,
        )
    trial_t0 = time.perf_counter()

    for epoch in range(start_epoch, cfg.max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels, _ids in train_loader:
            images = images.to(device, non_blocking=True)
            labels_dev = torch.as_tensor(labels, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels_dev)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            batch_n = int(images.shape[0])
            running_loss += float(loss.item()) * batch_n
            preds = torch.argmax(logits.detach(), dim=1)
            running_correct += int((preds == labels_dev).sum().item())
            running_total += batch_n

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        val_eval = evaluate_classifier(
            model=model,
            loader=val_loader,
            device=device,
            criterion=criterion,
        )
        val_loss = val_eval["loss"]
        val_acc = val_eval["metrics"]["accuracy"]
        val_f1 = val_eval["metrics"]["macro_f1"]
        ep_sec = time.perf_counter() - ep_t0

        history_rows.append(
            {
                "trial_id": cfg.trial_id,
                "trial_label": cfg.trial_label,
                "epoch": epoch,
                "lr": round(current_lr, 8),
                "train_loss": round(train_loss, 5),
                "train_accuracy": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_accuracy": round(val_acc, 5),
                "val_macro_f1": round(val_f1, 5),
                "epoch_time_sec": round(ep_sec, 2),
            }
        )

        cand = (val_acc, val_f1, -val_loss)
        marker = ""
        if _is_better_val(cand, best_score):
            best_score = cand
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_val_eval = val_eval
            epochs_no_improve = 0
            marker = " *BEST*"
        else:
            epochs_no_improve += 1

        print(
            f"  Epoch {epoch:02d}/{cfg.max_epochs:02d} | lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc*100:.2f}% f1={val_f1*100:.2f}% | "
            f"{ep_sec:.1f}s{marker}",
            flush=True,
        )

        if progress_cache_path is not None:
            torch.save(
                {
                    "last_epoch": epoch,
                    "current_model_state": {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    },
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_state": best_state,
                    "best_val_eval": best_val_eval,
                    "epochs_no_improve": epochs_no_improve,
                    "history_rows": history_rows,
                    "elapsed_sec": prior_elapsed_sec + (time.perf_counter() - trial_t0),
                },
                progress_cache_path,
            )

        if epochs_no_improve >= cfg.patience:
            print(
                f"  Early stopping triggered at epoch {epoch} "
                f"(no VAL improvement for {cfg.patience} epochs; best_epoch={best_epoch}).",
                flush=True,
            )
            break

    total_train_sec = prior_elapsed_sec + (time.perf_counter() - trial_t0)
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    assert best_state is not None and best_val_eval is not None
    return {
        "config": cfg,
        "model_summary": summary,
        "best_epoch": best_epoch,
        "epochs_run": len(history_rows),
        "training_time_sec": round(total_train_sec, 2),
        "peak_gpu_memory_mb": round(peak_mem_mb, 2),
        "best_state_dict": best_state,
        "best_val_eval": best_val_eval,
        "history": history_rows,
    }


def _top_confused_pairs(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Return top off-diagonal `(true_breed -> pred_breed)` error pairs."""
    arr = np.asarray(cm, dtype=np.int64).copy()
    np.fill_diagonal(arr, 0)
    flat_order = np.argsort(arr.ravel())[::-1]
    pairs: list[dict[str, Any]] = []
    n_cls = arr.shape[0]
    for flat_idx in flat_order[:top_n]:
        count = int(arr.ravel()[flat_idx])
        if count <= 0:
            break
        r = int(flat_idx // n_cls)
        c = int(flat_idx % n_cls)
        pairs.append(
            {
                "true_label": r,
                "true_breed": class_names[r],
                "pred_label": c,
                "pred_breed": class_names[c],
                "count": count,
            }
        )
    return pairs


def run_training_pipeline(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    trials: tuple[TransformerTrialConfig, ...] = DEFAULT_TRIALS,
    num_workers: int = 0,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Execute full Member 3 Milestone 2 Transformer Classifier experiment & save artifacts."""
    device = torch.device(
        device_str if device_str is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    models_path = Path(models_dir)
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Member 3 Milestone 2: Pretrained Transformer Classifier ===\n"
        f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
        f"PyTorch: {torch.__version__} | torchvision: {torchvision.__version__}",
        flush=True,
    )

    # 1. Tiny 8-image overfit sanity check
    print("\n[Step 1/4] Running 8-image overfit sanity check...", flush=True)
    overfit_result = run_tiny_overfit_check(
        device=device,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
    )
    print(
        f"  Overfit sanity check PASSED: loss {overfit_result['initial_loss']:.4f} -> "
        f"{overfit_result['final_loss']:.5f}, acc={overfit_result['final_accuracy']*100:.1f}% "
        f"({overfit_result['elapsed_seconds']}s)",
        flush=True,
    )

    # 2. Build shared datasets (TRAIN with common augmentation, VAL/TEST deterministic)
    train_ds = PetClassificationDataset("train", raw_dir=raw_dir, splits_dir=splits_dir, augment=True)
    val_ds = PetClassificationDataset("val", raw_dir=raw_dir, splits_dir=splits_dir, augment=False)
    test_ds = PetClassificationDataset("test", raw_dir=raw_dir, splits_dir=splits_dir, augment=False)
    class_names = get_ordered_breed_names(splits_dir=splits_dir)
    print(
        f"\n[Step 2/4] Loaded official splits: TRAIN={len(train_ds)}, "
        f"VAL={len(val_ds)}, TEST={len(test_ds)}, Breeds={len(class_names)}",
        flush=True,
    )

    # 3. Run controlled VAL trials (<= 8 trials rule)
    if len(trials) > 8:
        raise ValueError(f"Protocol caps initial trials per model at 8, got {len(trials)}.")

    trial_results: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []

    for cfg in trials:
        trial_cache_path = models_path / f"trial_cache_{cfg.trial_id}.pt"
        epoch_cache_path = models_path / f"epoch_progress_{cfg.trial_id}.pt"
        if trial_cache_path.is_file():
            print(f"\n--- [{cfg.trial_id}] Resuming from cached trial checkpoint {trial_cache_path.name} ---", flush=True)
            res = torch.load(trial_cache_path, map_location="cpu", weights_only=False)
        else:
            res = train_single_trial(
                cfg=cfg,
                train_ds=train_ds,
                val_ds=val_ds,
                device=device,
                num_workers=num_workers,
                progress_cache_path=epoch_cache_path,
            )
            torch.save(res, trial_cache_path)
            if epoch_cache_path.is_file():
                epoch_cache_path.unlink()
        trial_results.append(res)
        all_history.extend(res["history"])

    # Select single winning trial strictly on VAL
    best_idx = 0
    best_tuple = (-1.0, -1.0, -1e9)
    for idx, res in enumerate(trial_results):
        vm = res["best_val_eval"]["metrics"]
        cand = (vm["accuracy"], vm["macro_f1"], -res["best_val_eval"]["loss"])
        if _is_better_val(cand, best_tuple):
            best_tuple = cand
            best_idx = idx

    winner = trial_results[best_idx]
    winner_cfg: TransformerTrialConfig = winner["config"]
    winner_summary: dict[str, Any] = winner["model_summary"]
    print(
        f"\n[Step 3/4] Selected VAL Winner: [{winner_cfg.trial_id}] {winner_cfg.trial_label} "
        f"(epoch {winner['best_epoch']}, VAL acc={winner['best_val_eval']['metrics']['accuracy']*100:.2f}%, "
        f"VAL macro-F1={winner['best_val_eval']['metrics']['macro_f1']*100:.2f}%)",
        flush=True,
    )

    # Save best checkpoint to models/transformer/best_vit_b_16.pt (git-ignored)
    ckpt_path = models_path / f"best_{winner_cfg.arch}.pt"
    ckpt_payload = {
        "arch": winner_cfg.arch,
        "num_classes": NUM_BREED_CLASSES,
        "freeze_encoder_blocks": winner_cfg.freeze_encoder_blocks,
        "dropout": winner_cfg.dropout,
        "freeze_final_norm": winner_cfg.freeze_final_norm,
        "pretrained_weights": winner_summary["pretrained_weights"],
        "input_size": list(DEFAULT_INPUT_SIZE),
        "trial_config": asdict(winner_cfg),
        "best_epoch": winner["best_epoch"],
        "val_accuracy": winner["best_val_eval"]["metrics"]["accuracy"],
        "val_macro_f1": winner["best_val_eval"]["metrics"]["macro_f1"],
        "class_names": class_names,
        "protocol": COMMON_CLASSIFICATION_PROTOCOL,
        "model_state_dict": winner["best_state_dict"],
    }
    torch.save(ckpt_payload, ckpt_path)
    ckpt_sha256 = compute_file_sha256(ckpt_path)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)

    # 4. Reload checkpoint cleanly and evaluate ONCE on TEST
    print("\n[Step 4/4] Reloading saved checkpoint and running single authorized TEST evaluation...", flush=True)
    reloaded_model, _meta, eval_dev = load_transformer_checkpoint(ckpt_path, device=device)
    use_workers = num_workers if len(test_ds) >= 64 else 0
    test_loader = DataLoader(
        test_ds,
        batch_size=winner_cfg.batch_size * 2,
        shuffle=False,
        num_workers=use_workers,
        pin_memory=(eval_dev.type == "cuda"),
    )
    test_eval = evaluate_classifier(
        model=reloaded_model,
        loader=test_loader,
        device=eval_dev,
        criterion=nn.CrossEntropyLoss(),
    )
    tm = test_eval["metrics"]
    print(
        f"  FINAL TEST ({len(test_ds)} imgs): Accuracy={tm['accuracy']*100:.2f}% | "
        f"Macro-F1={tm['macro_f1']*100:.2f}% | Weighted-F1={tm['weighted_f1']*100:.2f}% | "
        f"Inference={test_eval['inference_ms_per_image']:.2f} ms/img\n"
        f"  vs. Milestone 1 Best K-NN (Frozen ViT-B/16 Cosine K=9): "
        f"TEST Acc {M1_BEST_KNN_BASELINE['test_accuracy']*100:.2f}% -> {tm['accuracy']*100:.2f}% "
        f"({(tm['accuracy'] - M1_BEST_KNN_BASELINE['test_accuracy'])*100:+.2f} pp)",
        flush=True,
    )

    # Save git-ignored compressed numpy TEST logits/predictions
    np.savez_compressed(
        models_path / "test_predictions.npz",
        image_ids=np.asarray(test_eval["image_ids"]),
        y_true=test_eval["y_true"],
        y_pred=test_eval["y_pred"],
        confidences=test_eval["confidences"],
        logits=test_eval["logits"],
    )

    # Save CSV of TEST predictions aligned to data/splits/test.csv
    pred_df = pd.DataFrame(
        {
            "index": np.arange(len(test_eval["image_ids"]), dtype=int),
            "image_id": test_eval["image_ids"],
            "true_label": test_eval["y_true"],
            "true_breed": [class_names[int(y)] for y in test_eval["y_true"]],
            "pred_label": test_eval["y_pred"],
            "pred_breed": [class_names[int(y)] for y in test_eval["y_pred"]],
            "correct": (test_eval["y_true"] == test_eval["y_pred"]),
            "confidence": np.round(test_eval["confidences"], 6),
        }
    )
    pred_df.to_csv(tables_path / "transformer_test_predictions.csv", index=False)

    # Build trials summary CSV (Table 2.1 ready: all VAL trials + single TEST + M1 K-NN ref)
    table_rows: list[dict[str, Any]] = []
    for idx, res in enumerate(trial_results):
        c: TransformerTrialConfig = res["config"]
        s = res["model_summary"]
        ve = res["best_val_eval"]
        vm = ve["metrics"]
        table_rows.append(
            {
                "trial_id": c.trial_id,
                "trial_label": c.trial_label,
                "architecture": c.arch,
                "split": "VAL",
                "lr": c.lr,
                "weight_decay": c.weight_decay,
                "batch_size": c.batch_size,
                "dropout": c.dropout,
                "freeze_encoder_blocks": c.freeze_encoder_blocks,
                "epochs_run": res["epochs_run"],
                "best_epoch": res["best_epoch"],
                "loss": round(ve["loss"], 5),
                "accuracy": round(vm["accuracy"], 6),
                "macro_f1": round(vm["macro_f1"], 6),
                "weighted_f1": round(vm["weighted_f1"], 6),
                "total_params": s["total_params"],
                "trainable_params": s["trainable_params"],
                "model_size_mb": s["estimated_fp32_size_mb"],
                "training_time_sec": res["training_time_sec"],
                "peak_gpu_memory_mb": res["peak_gpu_memory_mb"],
                "inference_ms_per_image": round(ve["inference_ms_per_image"], 4),
                "is_selected": (idx == best_idx),
            }
        )

    # Single TEST evaluation row for selected winner
    table_rows.append(
        {
            "trial_id": f"{winner_cfg.trial_id}_TEST",
            "trial_label": f"Selected {winner_cfg.arch} ({winner_cfg.trial_id}) — Single TEST Eval",
            "architecture": winner_cfg.arch,
            "split": "TEST",
            "lr": winner_cfg.lr,
            "weight_decay": winner_cfg.weight_decay,
            "batch_size": winner_cfg.batch_size,
            "dropout": winner_cfg.dropout,
            "freeze_encoder_blocks": winner_cfg.freeze_encoder_blocks,
            "epochs_run": winner["epochs_run"],
            "best_epoch": winner["best_epoch"],
            "loss": round(test_eval["loss"], 5),
            "accuracy": round(tm["accuracy"], 6),
            "macro_f1": round(tm["macro_f1"], 6),
            "weighted_f1": round(tm["weighted_f1"], 6),
            "total_params": winner_summary["total_params"],
            "trainable_params": winner_summary["trainable_params"],
            "model_size_mb": winner_summary["estimated_fp32_size_mb"],
            "training_time_sec": winner["training_time_sec"],
            "peak_gpu_memory_mb": winner["peak_gpu_memory_mb"],
            "inference_ms_per_image": round(test_eval["inference_ms_per_image"], 4),
            "is_selected": True,
        }
    )

    # Milestone 1 Best K-NN baseline reference row for Table 2.1 comparison
    table_rows.append(
        {
            "trial_id": "M1_BEST_KNN",
            "trial_label": M1_BEST_KNN_BASELINE["method"],
            "architecture": "vit_b_16_frozen_cosine_9nn",
            "split": "TEST",
            "lr": np.nan,
            "weight_decay": np.nan,
            "batch_size": np.nan,
            "dropout": np.nan,
            "freeze_encoder_blocks": 12,
            "epochs_run": 0,
            "best_epoch": 0,
            "loss": np.nan,
            "accuracy": M1_BEST_KNN_BASELINE["test_accuracy"],
            "macro_f1": M1_BEST_KNN_BASELINE["test_macro_f1"],
            "weighted_f1": np.nan,
            "total_params": 85798656,
            "trainable_params": 0,
            "model_size_mb": 327.30,
            "training_time_sec": 0.0,
            "peak_gpu_memory_mb": 0.0,
            "inference_ms_per_image": np.nan,
            "is_selected": False,
        }
    )

    trials_df = pd.DataFrame(table_rows)
    trials_df.to_csv(tables_path / "transformer_classifier_trials.csv", index=False)

    history_df = pd.DataFrame(all_history)
    history_df.to_csv(tables_path / "transformer_training_history.csv", index=False)

    # Generate all 4 figures
    plot_transformer_architecture_diagram(
        model_summary=winner_summary,
        output_path=figures_path / "fig_m2_transformer_architecture.png",
    )
    plot_transformer_training_curves(
        history_df=history_df,
        trials_df=trials_df,
        m1_val_acc=M1_BEST_KNN_BASELINE["val_accuracy"],
        output_path=figures_path / "fig_m2_transformer_training_curves.png",
    )
    plot_transformer_confusion_matrix(
        cm=np.asarray(tm["confusion_matrix"], dtype=np.int64),
        class_names=class_names,
        per_class_f1=tm["per_class_f1"],
        test_acc=tm["accuracy"],
        test_macro_f1=tm["macro_f1"],
        output_path=figures_path / "fig_m2_transformer_confusion_matrix.png",
    )
    plot_transformer_predictions_vs_gt(
        manifest_df=test_ds.manifest,
        raw_dir=raw_dir,
        y_true=test_eval["y_true"],
        y_pred=test_eval["y_pred"],
        probs=test_eval["probs"],
        class_names=class_names,
        output_path=figures_path / "fig_m2_transformer_predictions_vs_gt.png",
    )

    # Save full reproducibility JSON record
    per_breed_f1_named = {
        class_names[i]: round(float(tm["per_class_f1"][i]), 6)
        for i in range(len(class_names))
    }
    full_record: dict[str, Any] = {
        "component": "Member 3 — Milestone 2: Pretrained Transformer Classifier",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        },
        "splits": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
            "num_classes": len(class_names),
        },
        "common_classification_protocol": COMMON_CLASSIFICATION_PROTOCOL,
        "overfit_sanity_check": overfit_result,
        "selected_trial_id": winner_cfg.trial_id,
        "selected_trial_config": asdict(winner_cfg),
        "selected_model_summary": winner_summary,
        "checkpoint_provenance": {
            "relative_path": f"models/transformer/{ckpt_path.name}",
            "sha256": ckpt_sha256,
            "file_size_mb": ckpt_size_mb,
            "git_ignored": True,
        },
        "val_trials_summary": [r for r in table_rows if r["split"] == "VAL"],
        "selected_val_metrics": {
            "best_epoch": winner["best_epoch"],
            "loss": round(winner["best_val_eval"]["loss"], 5),
            "accuracy": round(winner["best_val_eval"]["metrics"]["accuracy"], 6),
            "macro_f1": round(winner["best_val_eval"]["metrics"]["macro_f1"], 6),
            "weighted_f1": round(winner["best_val_eval"]["metrics"]["weighted_f1"], 6),
            "macro_precision": round(winner["best_val_eval"]["metrics"]["macro_precision"], 6),
            "macro_recall": round(winner["best_val_eval"]["metrics"]["macro_recall"], 6),
            "training_time_sec": winner["training_time_sec"],
            "inference_ms_per_image": round(winner["best_val_eval"]["inference_ms_per_image"], 4),
        },
        "final_test_metrics": {
            "loss": round(test_eval["loss"], 5),
            "accuracy": round(tm["accuracy"], 6),
            "macro_f1": round(tm["macro_f1"], 6),
            "weighted_f1": round(tm["weighted_f1"], 6),
            "macro_precision": round(tm["macro_precision"], 6),
            "macro_recall": round(tm["macro_recall"], 6),
            "inference_elapsed_seconds": round(test_eval["elapsed_seconds"], 3),
            "inference_ms_per_image": round(test_eval["inference_ms_per_image"], 4),
            "per_breed_f1": per_breed_f1_named,
            "top_confused_pairs": _top_confused_pairs(tm["confusion_matrix"], class_names, top_n=10),
            "confusion_matrix": tm["confusion_matrix"],
        },
        "milestone1_knn_comparison": {
            **M1_BEST_KNN_BASELINE,
            "val_accuracy_gain_pp": round(
                (winner["best_val_eval"]["metrics"]["accuracy"] - M1_BEST_KNN_BASELINE["val_accuracy"]) * 100.0,
                2,
            ),
            "test_accuracy_gain_pp": round(
                (tm["accuracy"] - M1_BEST_KNN_BASELINE["test_accuracy"]) * 100.0,
                2,
            ),
            "test_macro_f1_gain_pp": round(
                (tm["macro_f1"] - M1_BEST_KNN_BASELINE["test_macro_f1"]) * 100.0,
                2,
            ),
        },
    }

    with open(tables_path / "transformer_classifier_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(full_record, handle, indent=2)

    print("\nSaved all Member 3 Milestone 2 tables, figures, and checkpoint provenance.", flush=True)
    return full_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Member 3 Milestone 2 Transformer Classifier.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        num_workers=args.num_workers,
        device_str=args.device,
    )
