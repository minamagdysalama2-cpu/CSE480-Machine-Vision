"""Training, VAL hyperparameter comparison, and single TEST evaluation for Semantic Segmentation.

Follows Member 1 Milestone 2 protocol strictly:
1. Uses Member 1's exact saved splits (``TRAIN=2944``, ``VAL=736``, ``TEST=3669``).
2. Resizes images to 256x256 and trimap masks to 256x256 via nearest-neighbour.
3. Runs a tiny 8-image overfit sanity check BEFORE full training.
4. Trains with pixel-wise cross-entropy on TRAIN; selects learning rate, encoder
   freezing strategy, epochs, and early-stopping checkpoint strictly on VAL mIoU.
5. Evaluates the single selected checkpoint ONCE on TEST and saves:
   - ``models/semantic/best_resnet34_unet.pt`` (git-ignored checkpoint)
   - ``models/semantic/test_pred_masks.npz`` (git-ignored compressed uint8 TEST masks)
   - ``results/tables/table_2_2_semantic_segmentation.csv``
   - ``results/tables/semantic_training_history.csv``
   - ``results/tables/semantic_metrics.json``
   - ``results/tables/semantic_test_per_image_metrics.csv`` (Member 5 handoff)
   - ``results/tables/semantic_selected_test_ids.json`` (exact TEST IDs for Member 5)
   - ``results/figures/fig_m2_semantic_*.png`` (architecture, curves, predictions, CM)

CLI usage:
    python -m src.segmentation.semantic.train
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

from src.data import DEFAULT_RAW_DIR, DEFAULT_SPLITS_DIR, OxfordPetDataset
from src.preprocessing.resizing import resize_image, resize_mask
from src.segmentation.semantic.model import (
    DEFAULT_INPUT_SIZE,
    NUM_SEGMENTATION_CLASSES,
    ResNet34UNet,
    build_semantic_model,
    get_model_summary,
)
from src.segmentation.semantic.predict import (
    SemanticSegmentationDataset,
    compute_confusion_matrix,
    compute_file_sha256,
    evaluate_split,
    metrics_from_confusion_matrix,
    plot_architecture_diagram,
    plot_confusion_matrix,
    plot_predictions_vs_ground_truth,
    plot_training_curves,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "semantic"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


@dataclass(frozen=True)
class SemanticTrialConfig:
    """Reproducible configuration for a single semantic segmentation training trial."""

    trial_id: str
    trial_label: str
    lr: float
    weight_decay: float = 1e-4
    batch_size: int = 16
    max_epochs: int = 15
    patience: int = 4
    freeze_encoder_stages: int = 0
    pretrained: bool = True
    seed: int = 42


def set_seed(seed: int = 42) -> None:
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
    steps: int = 45,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify the model, paired data pipeline, and loss can overfit 8 TRAIN images cleanly."""
    set_seed(seed)
    ds = SemanticSegmentationDataset(
        split="train",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        size=DEFAULT_INPUT_SIZE,
        augment=False,
        indices=list(range(num_samples)),
    )
    loader = DataLoader(ds, batch_size=num_samples, shuffle=False)
    imgs, masks, img_ids, _ = next(iter(loader))
    imgs = imgs.to(device)
    masks = masks.to(device)

    model = build_semantic_model(
        num_classes=NUM_SEGMENTATION_CLASSES,
        pretrained=True,
        freeze_encoder_stages=0,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    model.train()
    initial_loss = 0.0
    final_loss = 0.0
    t0 = time.perf_counter()

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss = criterion(logits, masks)
        if step == 0:
            initial_loss = float(loss.item())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        final_loss = float(loss.item())

    model.eval()
    with torch.inference_mode():
        logits = model(imgs)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    cm = compute_confusion_matrix(preds, masks.cpu().numpy())
    metrics = metrics_from_confusion_matrix(cm)
    elapsed = time.perf_counter() - t0

    result = {
        "num_samples": num_samples,
        "image_ids": list(img_ids),
        "steps": steps,
        "initial_loss": round(initial_loss, 5),
        "final_loss": round(final_loss, 5),
        "final_mean_iou": round(metrics["mean_iou"], 4),
        "final_pixel_accuracy": round(metrics["pixel_accuracy"], 4),
        "elapsed_seconds": round(elapsed, 2),
        "passed": bool(final_loss < initial_loss * 0.35 and metrics["mean_iou"] > 0.75),
    }
    print(
        f"[OVERFIT CHECK] {num_samples} imgs x {steps} steps: "
        f"loss {initial_loss:.4f} -> {final_loss:.4f}, "
        f"mIoU={metrics['mean_iou']*100:.2f}%, px_acc={metrics['pixel_accuracy']*100:.2f}% "
        f"({'PASS' if result['passed'] else 'FAIL'}, {elapsed:.1f}s)",
        flush=True,
    )
    if not result["passed"]:
        raise RuntimeError(f"Tiny overfit sanity test failed: {result}")
    return result


def train_single_trial(
    config: SemanticTrialConfig,
    device: torch.device,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    num_workers: int = 0,
) -> tuple[ResNet34UNet, dict[str, Any], list[dict[str, Any]]]:
    """Train one semantic segmentation configuration on TRAIN and select best epoch on VAL."""
    set_seed(config.seed)

    train_ds = SemanticSegmentationDataset(
        split="train",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        size=DEFAULT_INPUT_SIZE,
        augment=True,
    )
    val_ds = SemanticSegmentationDataset(
        split="val",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        size=DEFAULT_INPUT_SIZE,
        augment=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_semantic_model(
        num_classes=NUM_SEGMENTATION_CLASSES,
        pretrained=config.pretrained,
        freeze_encoder_stages=config.freeze_encoder_stages,
    ).to(device)
    summary = get_model_summary(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        trainable_params, lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=config.lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_miou = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improve = 0
    history_rows: list[dict[str, Any]] = []

    print(
        f"\n=== Trial {config.trial_id}: {config.trial_label} "
        f"(lr={config.lr}, freeze_stages={config.freeze_encoder_stages}, "
        f"trainable={summary['trainable_params']/1e6:.2f}M/{summary['total_params']/1e6:.2f}M) ===",
        flush=True,
    )
    t_trial0 = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for imgs, masks, _ids, _idxs in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bsz = imgs.size(0)
            train_loss_sum += float(loss.item()) * bsz
            train_n += bsz

        scheduler.step()
        train_loss = train_loss_sum / max(train_n, 1)

        # Validation pass (no gradient tracking)
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_cm = np.zeros((NUM_SEGMENTATION_CLASSES, NUM_SEGMENTATION_CLASSES), dtype=np.int64)
        with torch.inference_mode():
            for imgs, masks, _ids, _idxs in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks_dev = masks.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, masks_dev)
                bsz = imgs.size(0)
                val_loss_sum += float(loss.item()) * bsz
                val_n += bsz
                preds_np = torch.argmax(logits, dim=1).cpu().numpy()
                val_cm += compute_confusion_matrix(preds_np, masks.numpy())

        val_loss = val_loss_sum / max(val_n, 1)
        val_metrics = metrics_from_confusion_matrix(val_cm)
        ep_sec = time.perf_counter() - t_ep0

        row = {
            "trial_id": config.trial_id,
            "trial_label": config.trial_label,
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_mean_iou": round(val_metrics["mean_iou"], 6),
            "val_iou_pet": round(val_metrics["iou_pet"], 6),
            "val_iou_background": round(val_metrics["iou_background"], 6),
            "val_iou_border": round(val_metrics["iou_border"], 6),
            "val_pixel_accuracy": round(val_metrics["pixel_accuracy"], 6),
            "epoch_seconds": round(ep_sec, 2),
        }
        history_rows.append(row)

        improved = val_metrics["mean_iou"] > best_val_miou + 1e-4
        if improved:
            best_val_miou = val_metrics["mean_iou"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            best_val_metrics["val_loss"] = val_loss
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        marker = "*" if improved else " "
        print(
            f"  Epoch {epoch:02d}/{config.max_epochs:02d} {marker} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"VAL mIoU={val_metrics['mean_iou']*100:.2f}% "
            f"(pet={val_metrics['iou_pet']*100:.2f}%, bg={val_metrics['iou_background']*100:.2f}%, "
            f"border={val_metrics['iou_border']*100:.2f}%) | "
            f"px_acc={val_metrics['pixel_accuracy']*100:.2f}% | {ep_sec:.1f}s",
            flush=True,
        )

        if epochs_without_improve >= config.patience:
            print(
                f"  Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, "
                f"best VAL mIoU={best_val_miou*100:.2f}%).",
                flush=True,
            )
            break

    train_elapsed = time.perf_counter() - t_trial0
    model.load_state_dict(best_state_dict)

    # Measure clean VAL inference latency on best weights
    val_eval = evaluate_split(
        model=model,
        split="val",
        device=device,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        batch_size=config.batch_size,
        num_workers=num_workers,
        collect_predictions=False,
    )

    trial_summary = {
        "trial_id": config.trial_id,
        "trial_label": config.trial_label,
        "model": "ResNet34UNet",
        "split": "VAL",
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "batch_size": config.batch_size,
        "freeze_encoder_stages": config.freeze_encoder_stages,
        "trainable_params": summary["trainable_params"],
        "total_params": summary["total_params"],
        "epochs_run": len(history_rows),
        "best_epoch": best_epoch,
        "mean_iou": round(val_eval["mean_iou"], 6),
        "iou_pet": round(val_eval["iou_pet"], 6),
        "iou_background": round(val_eval["iou_background"], 6),
        "iou_border": round(val_eval["iou_border"], 6),
        "pixel_accuracy": round(val_eval["pixel_accuracy"], 6),
        "training_time_sec": round(train_elapsed, 2),
        "inference_ms_per_image": round(val_eval["inference_ms_per_image"], 4),
        "is_selected": False,
    }
    return model, trial_summary, history_rows


def _select_curated_test_examples(
    per_image_df: pd.DataFrame,
    raw_dir: str | Path,
    splits_dir: str | Path,
    pred_masks: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 6 diverse TEST examples (high-performing cats/dogs + challenging boundary cases)."""
    test_ds = OxfordPetDataset(
        split="test",
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        include_mask=True,
        zero_indexed_mask=True,
    )
    selected_rows: list[tuple[str, pd.Series]] = []
    used_ids: set[str] = set()
    used_breeds: set[str] = set()

    def _pick(sub_df: pd.DataFrame, tag: str, count: int) -> None:
        picked = 0
        for _, row in sub_df.iterrows():
            iid = str(row["image_id"])
            breed = str(row["breed_name"])
            if iid in used_ids or breed in used_breeds:
                continue
            used_ids.add(iid)
            used_breeds.add(breed)
            selected_rows.append((tag, row))
            picked += 1
            if picked >= count:
                break

    # 2 typical/strong cats, 2 typical/strong dogs, 2 difficult boundary/low-border-IoU cases
    cats = per_image_df[per_image_df["species"] == "cat"].sort_values("mean_iou", ascending=False)
    dogs = per_image_df[per_image_df["species"] == "dog"].sort_values("mean_iou", ascending=False)
    # Take median-to-good examples (around 75th percentile) + hardest boundary cases (5th percentile)
    _pick(cats.iloc[len(cats) // 6 :], "cat-typical", 2)
    _pick(dogs.iloc[len(dogs) // 6 :], "dog-typical", 2)
    hard = per_image_df.sort_values("iou_border", ascending=True).iloc[15:]
    _pick(hard, "difficult-boundary", 2)

    figure_items: list[dict[str, Any]] = []
    id_records: list[dict[str, Any]] = []
    for tag, row in selected_rows:
        idx = int(row["index"])
        rec = test_ds[idx]
        assert rec.trimap_mask is not None
        img_256 = resize_image(rec.image, size=DEFAULT_INPUT_SIZE, interpolation="auto")
        gt_256 = resize_mask(rec.trimap_mask, size=DEFAULT_INPUT_SIZE)
        figure_items.append(
            {
                "index": idx,
                "image_id": str(row["image_id"]),
                "breed_name": str(row["breed_name"]),
                "species": str(row["species"]),
                "tag": tag,
                "image": img_256,
                "gt_mask": gt_256,
                "pred_mask": pred_masks[idx],
                "iou_pet": float(row["iou_pet"]),
                "mean_iou": float(row["mean_iou"]),
                "pixel_accuracy": float(row["pixel_accuracy"]),
            }
        )
        id_records.append(
            {
                "test_index": idx,
                "image_id": str(row["image_id"]),
                "breed_name": str(row["breed_name"]),
                "species": str(row["species"]),
                "category": tag,
                "semantic_iou_pet": float(row["iou_pet"]),
                "semantic_mean_iou": float(row["mean_iou"]),
                "semantic_pixel_accuracy": float(row["pixel_accuracy"]),
            }
        )
    return figure_items, id_records


def run_semantic_segmentation_pipeline(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    trials: list[SemanticTrialConfig] | None = None,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Execute the complete Member 1 Milestone 2 semantic segmentation pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running Member 1 Milestone 2 Semantic Segmentation on device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else platform.processor()})",
        flush=True,
    )

    models_path = Path(models_dir)
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    # 1. Tiny overfit sanity check
    overfit_res = run_tiny_overfit_check(
        device=device, raw_dir=raw_dir, splits_dir=splits_dir
    )

    # 2. Controlled VAL trials (Table 2.2)
    trial_configs = trials or [
        SemanticTrialConfig(
            trial_id="S1",
            trial_label="Frozen Encoder (lr=1e-3)",
            lr=1e-3,
            batch_size=16,
            max_epochs=12,
            patience=4,
            freeze_encoder_stages=5,
            seed=42,
        ),
        SemanticTrialConfig(
            trial_id="S2",
            trial_label="Full Fine-Tune (lr=3e-4)",
            lr=3e-4,
            batch_size=16,
            max_epochs=15,
            patience=4,
            freeze_encoder_stages=0,
            seed=42,
        ),
        SemanticTrialConfig(
            trial_id="S3",
            trial_label="Full Fine-Tune (lr=1e-4)",
            lr=1e-4,
            batch_size=16,
            max_epochs=15,
            patience=4,
            freeze_encoder_stages=0,
            seed=42,
        ),
    ]

    all_history: list[dict[str, Any]] = []
    trial_summaries: list[dict[str, Any]] = []
    best_model: ResNet34UNet | None = None
    best_cfg: SemanticTrialConfig | None = None
    best_val_idx = -1
    best_val_miou = -1.0

    for idx, cfg in enumerate(trial_configs):
        model, summary_row, hist_rows = train_single_trial(
            config=cfg,
            device=device,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            num_workers=num_workers,
        )
        all_history.extend(hist_rows)
        trial_summaries.append(summary_row)

        if summary_row["mean_iou"] > best_val_miou:
            best_val_miou = summary_row["mean_iou"]
            best_val_idx = idx
            best_model = model
            best_cfg = cfg

    assert best_model is not None and best_cfg is not None
    trial_summaries[best_val_idx]["is_selected"] = True
    selected_val_row = trial_summaries[best_val_idx]

    # 3. Save best checkpoint under models/semantic/
    model_summary = get_model_summary(best_model)
    ckpt_path = models_path / "best_resnet34_unet.pt"
    ckpt_payload = {
        "model_state_dict": best_model.state_dict(),
        "config": {
            **asdict(best_cfg),
            "num_classes": NUM_SEGMENTATION_CLASSES,
            "input_size": list(DEFAULT_INPUT_SIZE),
        },
        "model_summary": model_summary,
        "val_metrics": {
            "mean_iou": selected_val_row["mean_iou"],
            "iou_pet": selected_val_row["iou_pet"],
            "iou_background": selected_val_row["iou_background"],
            "iou_border": selected_val_row["iou_border"],
            "pixel_accuracy": selected_val_row["pixel_accuracy"],
        },
    }
    torch.save(ckpt_payload, ckpt_path)
    ckpt_sha256 = compute_file_sha256(ckpt_path)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 ** 2), 2)
    print(
        f"\nSaved best checkpoint: {ckpt_path} ({ckpt_size_mb} MB, sha256={ckpt_sha256[:12]}...) "
        f"from Trial {best_cfg.trial_id} (VAL mIoU={best_val_miou*100:.2f}%)",
        flush=True,
    )

    # 4. Single authorized TEST evaluation (after all decisions are fixed!)
    print("\n=== Evaluating Selected Best Model ONCE on Official TEST (3,669 images) ===", flush=True)
    test_eval = evaluate_split(
        model=best_model,
        split="test",
        device=device,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        batch_size=best_cfg.batch_size,
        num_workers=num_workers,
        collect_predictions=True,
    )
    print(
        f"[TEST] mIoU={test_eval['mean_iou']*100:.2f}% | "
        f"Pet IoU={test_eval['iou_pet']*100:.2f}% | "
        f"Bg IoU={test_eval['iou_background']*100:.2f}% | "
        f"Border IoU={test_eval['iou_border']*100:.2f}% | "
        f"Pixel Acc={test_eval['pixel_accuracy']*100:.2f}% | "
        f"{test_eval['inference_ms_per_image']:.2f} ms/img",
        flush=True,
    )

    # Append single TEST row to Table 2.2 CSV
    test_row = {
        "trial_id": f"{best_cfg.trial_id}_TEST",
        "trial_label": f"{best_cfg.trial_label} (Final TEST)",
        "model": "ResNet34UNet",
        "split": "TEST",
        "lr": best_cfg.lr,
        "weight_decay": best_cfg.weight_decay,
        "batch_size": best_cfg.batch_size,
        "freeze_encoder_stages": best_cfg.freeze_encoder_stages,
        "trainable_params": model_summary["trainable_params"],
        "total_params": model_summary["total_params"],
        "epochs_run": selected_val_row["epochs_run"],
        "best_epoch": selected_val_row["best_epoch"],
        "mean_iou": round(test_eval["mean_iou"], 6),
        "iou_pet": round(test_eval["iou_pet"], 6),
        "iou_background": round(test_eval["iou_background"], 6),
        "iou_border": round(test_eval["iou_border"], 6),
        "pixel_accuracy": round(test_eval["pixel_accuracy"], 6),
        "training_time_sec": selected_val_row["training_time_sec"],
        "inference_ms_per_image": round(test_eval["inference_ms_per_image"], 4),
        "is_selected": True,
    }
    table_2_2_df = pd.DataFrame(trial_summaries + [test_row])
    table_2_2_df.to_csv(tables_path / "table_2_2_semantic_segmentation.csv", index=False)

    history_df = pd.DataFrame(all_history)
    history_df.to_csv(tables_path / "semantic_training_history.csv", index=False)

    # Save per-image TEST metrics CSV & compressed predicted masks for Member 5
    per_image_df: pd.DataFrame = test_eval["per_image_df"]
    per_image_df.to_csv(
        tables_path / "semantic_test_per_image_metrics.csv", index=False
    )

    test_masks_path = models_path / "test_pred_masks.npz"
    np.savez_compressed(
        test_masks_path,
        pred_masks=test_eval["pred_masks"],
        image_ids=np.asarray(test_eval["image_ids"]),
    )

    # Curated TEST examples + figures
    fig_items, selected_test_ids = _select_curated_test_examples(
        per_image_df=per_image_df,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        pred_masks=test_eval["pred_masks"],
    )
    (tables_path / "semantic_selected_test_ids.json").write_text(
        json.dumps(selected_test_ids, indent=2), encoding="utf-8"
    )

    plot_architecture_diagram(
        model_summary, figures_path / "fig_m2_semantic_architecture.png"
    )
    plot_training_curves(
        history_df, figures_path / "fig_m2_semantic_training_curves.png"
    )
    plot_predictions_vs_ground_truth(
        fig_items, figures_path / "fig_m2_semantic_predictions_vs_gt.png"
    )
    plot_confusion_matrix(
        test_eval["confusion_matrix"],
        figures_path / "fig_m2_semantic_confusion_matrix.png",
        split_name="TEST",
    )

    # Save comprehensive semantic_metrics.json for report & Member 5 handoff
    metrics_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "member": "Member 1 — Semantic Segmentation",
        "milestone": "Milestone 2",
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
        "overfit_sanity_check": overfit_res,
        "selected_trial": asdict(best_cfg),
        "model_summary": model_summary,
        "checkpoint": {
            "path": "models/semantic/best_resnet34_unet.pt",
            "size_mb": ckpt_size_mb,
            "sha256": ckpt_sha256,
        },
        "val_metrics": {
            "mean_iou": selected_val_row["mean_iou"],
            "iou_pet": selected_val_row["iou_pet"],
            "iou_background": selected_val_row["iou_background"],
            "iou_border": selected_val_row["iou_border"],
            "pixel_accuracy": selected_val_row["pixel_accuracy"],
            "training_time_sec": selected_val_row["training_time_sec"],
            "inference_ms_per_image": selected_val_row["inference_ms_per_image"],
        },
        "test_metrics": {
            "num_images": test_eval["num_images"],
            "loss": round(test_eval["loss"], 6),
            "mean_iou": round(test_eval["mean_iou"], 6),
            "iou_pet": round(test_eval["iou_pet"], 6),
            "iou_background": round(test_eval["iou_background"], 6),
            "iou_border": round(test_eval["iou_border"], 6),
            "pixel_accuracy": round(test_eval["pixel_accuracy"], 6),
            "inference_ms_per_image": round(test_eval["inference_ms_per_image"], 4),
            "confusion_matrix": test_eval["confusion_matrix"].tolist(),
        },
        "member5_handoff": {
            "test_per_image_metrics_csv": "results/tables/semantic_test_per_image_metrics.csv",
            "selected_comparison_test_ids_json": "results/tables/semantic_selected_test_ids.json",
            "compressed_test_masks_npz": "models/semantic/test_pred_masks.npz",
            "inference_api": "src.segmentation.semantic.predict.load_semantic_checkpoint / predict_image / evaluate_split",
            "mask_class_mapping": {"0": "pet", "1": "background", "2": "border"},
        },
    }
    (tables_path / "semantic_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Member 1 Milestone 2 Semantic Segmentation (ResNet34-UNet)."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    run_semantic_segmentation_pipeline(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
