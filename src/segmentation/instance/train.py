"""Controlled Mask R-CNN training, VAL hyperparameter selection, and single TEST evaluation.

Implements Member 5's Milestone 2 experimental pipeline:
  1. 8-image multi-task loss overfit sanity check on TRAIN.
  2. Controlled VAL trials comparing ResNet-50 backbone freezing depth and learning rate
     using Mask R-CNN's built-in 5-component multi-task loss (`loss_classifier`,
     `loss_box_reg`, `loss_mask`, `loss_objectness`, `loss_rpn_box_reg`).
  3. Selection of the winning configuration and epoch strictly on VAL `mask_ap_50_95`.
  4. One-time final TEST evaluation (`3,669` images) reporting COCO Box/Mask AP (`0.5` and
     `0.5:0.95`), inference latency, and per-image aligned Pet-class IoU comparison against
     Member 1's ResNet34-UNet semantic segmentation model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.segmentation.instance.dataset import (
    DEFAULT_IMAGES_DIR,
    DEFAULT_TRIMAPS_DIR,
    PetInstanceDataset,
    collate_instance_batch,
)
from src.segmentation.instance.model import (
    DEFAULT_MAX_SIZE,
    DEFAULT_MIN_SIZE,
    NUM_INSTANCE_CLASSES,
    build_pet_mask_rcnn,
    get_instance_model_summary,
)
from src.segmentation.instance.predict import (
    compare_with_semantic_on_test,
    evaluate_instance_split,
    load_instance_checkpoint,
)

DEFAULT_TRIAL_SUITE: list[dict[str, Any]] = [
    {
        "trial_id": "I1",
        "trial_label": "Frozen ResNet Backbone + FPN/Heads (trainable_layers=0, lr=3e-4)",
        "trainable_backbone_layers": 0,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "epochs": 4,
    },
    {
        "trial_id": "I2",
        "trial_label": "Fine-Tune Top-2 Stages L3-L4 (trainable_layers=2, lr=2e-4)",
        "trainable_backbone_layers": 2,
        "lr": 2e-4,
        "weight_decay": 1e-4,
        "epochs": 4,
    },
    {
        "trial_id": "I3",
        "trial_label": "Fine-Tune Top-3 Stages L2-L4 (trainable_layers=3, lr=1e-4)",
        "trainable_backbone_layers": 3,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "epochs": 5,
    },
]


def set_reproducible_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_targets(targets: tuple[dict[str, Any], ...], device: torch.device) -> list[dict[str, Any]]:
    moved: list[dict[str, Any]] = []
    for t in targets:
        moved.append({k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()})
    return moved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_overfit_sanity_check(
    train_csv: str | Path,
    images_dir: str | Path,
    trimaps_dir: str | Path,
    device: torch.device,
    include_border: bool = True,
    seed: int = 42,
    steps: int = 12,
) -> dict[str, Any]:
    """Verify multi-task Mask R-CNN loss decreases cleanly on an 8-image TRAIN subset."""
    set_reproducible_seed(seed)
    ds = PetInstanceDataset(
        train_csv,
        images_dir,
        trimaps_dir,
        include_border=include_border,
        horizontal_flip_prob=0.0,
    )
    sub = Subset(ds, list(range(min(8, len(ds)))))
    loader = DataLoader(sub, batch_size=4, shuffle=False, collate_fn=collate_instance_batch, num_workers=0)

    model = build_pet_mask_rcnn(
        num_classes=NUM_INSTANCE_CLASSES,
        pretrained=True,
        trainable_backbone_layers=2,
        min_size=DEFAULT_MIN_SIZE,
        max_size=DEFAULT_MAX_SIZE,
    ).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=2e-4,
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.perf_counter()
    initial_loss: float | None = None
    final_loss: float = 0.0
    sample_ids = [str(ds.df.iloc[i]["image_id"]) for i in range(min(8, len(ds)))]

    step = 0
    while step < steps:
        for images, targets in loader:
            if step >= steps:
                break
            imgs_dev = [img.to(device) for img in images]
            tgts_dev = _move_targets(targets, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss_dict = model(imgs_dev, tgts_dev)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            lval = float(loss.item())
            if initial_loss is None:
                initial_loss = lval
            final_loss = lval
            step += 1

    elapsed = time.perf_counter() - t0
    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    init_v = float(initial_loss if initial_loss is not None else final_loss)
    return {
        "num_samples": len(sample_ids),
        "image_ids": sample_ids,
        "steps": steps,
        "initial_loss": round(init_v, 5),
        "final_loss": round(final_loss, 5),
        "elapsed_seconds": round(elapsed, 2),
        "passed": bool(np.isfinite(final_loss) and final_loss < init_v),
    }


def train_single_trial(
    trial_cfg: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    ckpt_dir: Path,
    batch_size: int,
    grad_accum: int,
    include_border: bool,
    use_amp: bool,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    """Train one Mask R-CNN configuration on TRAIN and select its best epoch on VAL."""
    set_reproducible_seed(seed)
    trial_id = str(trial_cfg["trial_id"])
    trainable_layers = int(trial_cfg["trainable_backbone_layers"])
    lr = float(trial_cfg["lr"])
    wd = float(trial_cfg["weight_decay"])
    epochs = int(trial_cfg["epochs"])

    model = build_pet_mask_rcnn(
        num_classes=NUM_INSTANCE_CLASSES,
        pretrained=True,
        trainable_backbone_layers=trainable_layers,
        min_size=DEFAULT_MIN_SIZE,
        max_size=DEFAULT_MAX_SIZE,
    ).to(device)
    summary_info = get_instance_model_summary(model, trainable_backbone_layers=trainable_layers)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    trial_ckpt_path = ckpt_dir / f"trial_{trial_id}_best.pt"
    best_val_mask_ap = -1.0
    best_epoch_metrics: dict[str, Any] = {}
    best_epoch = 1
    epoch_rows: list[dict[str, Any]] = []

    trial_t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        loss_totals = {
            "total": 0.0,
            "loss_classifier": 0.0,
            "loss_box_reg": 0.0,
            "loss_mask": 0.0,
            "loss_objectness": 0.0,
            "loss_rpn_box_reg": 0.0,
        }
        steps = 0

        for step_idx, (images, targets) in enumerate(train_loader):
            imgs_dev = [img.to(device, non_blocking=True) for img in images]
            tgts_dev = _move_targets(targets, device)

            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                loss_dict = model(imgs_dev, tgts_dev)
                raw_loss = sum(loss_dict.values())
                scaled_loss = raw_loss / max(grad_accum, 1)

            scaler.scale(scaled_loss).backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=5.0,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_totals["total"] += float(raw_loss.item())
            for comp in ("loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"):
                if comp in loss_dict:
                    loss_totals[comp] += float(loss_dict[comp].item())
            steps += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        val_res = evaluate_instance_split(
            model,
            val_loader,
            device=device,
            score_thresh=0.5,
            use_amp=use_amp,
            collect_masks_256=False,
        )
        ep_sec = time.perf_counter() - ep_t0

        ep_row = {
            "trial_id": trial_id,
            "trial_label": trial_cfg["trial_label"],
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(loss_totals["total"] / max(steps, 1), 5),
            "loss_classifier": round(loss_totals["loss_classifier"] / max(steps, 1), 5),
            "loss_box_reg": round(loss_totals["loss_box_reg"] / max(steps, 1), 5),
            "loss_mask": round(loss_totals["loss_mask"] / max(steps, 1), 5),
            "loss_objectness": round(loss_totals["loss_objectness"] / max(steps, 1), 5),
            "loss_rpn_box_reg": round(loss_totals["loss_rpn_box_reg"] / max(steps, 1), 5),
            "val_box_ap_50": val_res["box_ap_50"],
            "val_box_ap_50_95": val_res["box_ap_50_95"],
            "val_mask_ap_50": val_res["mask_ap_50"],
            "val_mask_ap_50_95": val_res["mask_ap_50_95"],
            "val_pet_iou": val_res["pet_iou_native"],
            "val_pet_iou_256": val_res["pet_iou_256"],
            "val_inference_ms_per_image": val_res["inference_ms_per_image"],
            "epoch_time_sec": round(ep_sec, 2),
        }
        epoch_rows.append(ep_row)
        print(
            f"[{trial_id} | Ep {epoch}/{epochs}] "
            f"loss={ep_row['train_loss']:.4f} | "
            f"VAL BoxAP50={val_res['box_ap_50']*100:.2f}% BoxAP={val_res['box_ap_50_95']*100:.2f}% | "
            f"MaskAP50={val_res['mask_ap_50']*100:.2f}% MaskAP={val_res['mask_ap_50_95']*100:.2f}% | "
            f"PetIoU={val_res['pet_iou_native']*100:.2f}% ({ep_sec:.1f}s)",
            flush=True,
        )

        if val_res["mask_ap_50_95"] > best_val_mask_ap:
            best_val_mask_ap = val_res["mask_ap_50_95"]
            best_epoch = epoch
            best_epoch_metrics = val_res
            torch.save(
                {
                    "trial_id": trial_id,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_mask_ap_50_95": val_res["mask_ap_50_95"],
                    "val_box_ap_50_95": val_res["box_ap_50_95"],
                    "val_pet_iou": val_res["pet_iou_native"],
                    "config": {
                        **trial_cfg,
                        "include_border": include_border,
                        "min_size": DEFAULT_MIN_SIZE,
                        "max_size": DEFAULT_MAX_SIZE,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                    },
                },
                trial_ckpt_path,
            )

    total_train_sec = time.perf_counter() - trial_t0
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    trial_summary = {
        "trial_id": trial_id,
        "trial_label": trial_cfg["trial_label"],
        "model": "MaskRCNN_ResNet50_FPN_V2",
        "split": "VAL",
        "lr": lr,
        "weight_decay": wd,
        "batch_size": batch_size * grad_accum,
        "trainable_backbone_layers": trainable_layers,
        "trainable_params": summary_info["trainable_params"],
        "total_params": summary_info["total_params"],
        "model_size_mb": summary_info["estimated_fp32_size_mb"],
        "epochs_run": epochs,
        "best_epoch": best_epoch,
        "box_ap_50": best_epoch_metrics["box_ap_50"],
        "box_ap_50_95": best_epoch_metrics["box_ap_50_95"],
        "mask_ap_50": best_epoch_metrics["mask_ap_50"],
        "mask_ap_50_95": best_epoch_metrics["mask_ap_50_95"],
        "pet_iou": best_epoch_metrics["pet_iou_native"],
        "pet_iou_256": best_epoch_metrics["pet_iou_256"],
        "training_time_sec": round(total_train_sec, 2),
        "peak_gpu_memory_mb": peak_mem_mb,
        "inference_ms_per_image": best_epoch_metrics["inference_ms_per_image"],
        "is_selected": False,
        "model_summary": summary_info,
    }

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return trial_summary, epoch_rows, trial_ckpt_path


def main() -> None:
    if os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = argparse.ArgumentParser(description="Train & select COCO-pretrained Mask R-CNN on VAL, then evaluate TEST once.")
    parser.add_argument("--train-csv", default="data/splits/train.csv")
    parser.add_argument("--val-csv", default="data/splits/val.csv")
    parser.add_argument("--test-csv", default="data/splits/test.csv")
    parser.add_argument("--images-dir", default=str(DEFAULT_IMAGES_DIR))
    parser.add_argument("--trimaps-dir", default=str(DEFAULT_TRIMAPS_DIR))
    parser.add_argument("--semantic-npz", default="models/semantic/test_pred_masks.npz")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--include-border", action="store_true", default=True)
    parser.add_argument("--no-border", dest="include_border", action="store_false")
    parser.add_argument("--checkpoint-dir", default="models/maskrcnn")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_reproducible_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running Member 5 Mask R-CNN pipeline on device={device}", flush=True)
    overfit_check = run_overfit_sanity_check(
        train_csv=args.train_csv,
        images_dir=args.images_dir,
        trimaps_dir=args.trimaps_dir,
        device=device,
        include_border=args.include_border,
        seed=args.seed,
    )
    print(f"Overfit sanity check: {json.dumps(overfit_check)}", flush=True)

    train_ds = PetInstanceDataset(
        args.train_csv,
        args.images_dir,
        args.trimaps_dir,
        include_border=args.include_border,
        horizontal_flip_prob=0.5,
    )
    val_ds = PetInstanceDataset(
        args.val_csv,
        args.images_dir,
        args.trimaps_dir,
        include_border=args.include_border,
        horizontal_flip_prob=0.0,
    )
    test_ds = PetInstanceDataset(
        args.test_csv,
        args.images_dir,
        args.trimaps_dir,
        include_border=args.include_border,
        horizontal_flip_prob=0.0,
    )

    persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_instance_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_instance_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=persistent,
    )

    trial_summaries: list[dict[str, Any]] = []
    all_history_rows: list[dict[str, Any]] = []
    trial_ckpts: dict[str, Path] = {}

    for tcfg in DEFAULT_TRIAL_SUITE:
        tsum, hist, tckpt = train_single_trial(
            trial_cfg=tcfg,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            ckpt_dir=ckpt_dir,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            include_border=args.include_border,
            use_amp=args.amp,
            seed=args.seed,
        )
        trial_summaries.append(tsum)
        all_history_rows.extend(hist)
        trial_ckpts[tsum["trial_id"]] = tckpt

    # Strictly select best trial on VAL mask_ap_50_95 (tie-break by box_ap_50_95)
    best_idx = max(
        range(len(trial_summaries)),
        key=lambda i: (trial_summaries[i]["mask_ap_50_95"], trial_summaries[i]["box_ap_50_95"]),
    )
    trial_summaries[best_idx]["is_selected"] = True
    selected_trial = trial_summaries[best_idx]
    selected_id = selected_trial["trial_id"]

    final_ckpt_path = ckpt_dir / "best_maskrcnn_pet.pt"
    winning_tmp_ckpt = trial_ckpts[selected_id]
    if final_ckpt_path.exists():
        final_ckpt_path.unlink()
    winning_tmp_ckpt.replace(final_ckpt_path)
    for tid, p in trial_ckpts.items():
        if tid != selected_id and p.exists():
            p.unlink()

    ckpt_size_mb = round(final_ckpt_path.stat().st_size / (1024 * 1024), 2)
    ckpt_sha256 = _sha256_file(final_ckpt_path)
    print(f"Selected VAL winner: {selected_id} (Mask AP={selected_trial['mask_ap_50_95']*100:.2f}%) -> {final_ckpt_path}", flush=True)

    # Single one-time evaluation on untouched official TEST split (3,669 images)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_instance_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    best_model, _ = load_instance_checkpoint(final_ckpt_path, device=device)
    test_res = evaluate_instance_split(
        best_model,
        test_loader,
        device=device,
        score_thresh=0.5,
        use_amp=args.amp,
        collect_masks_256=True,
    )
    print(
        f"[FINAL TEST | {selected_id}] "
        f"BoxAP50={test_res['box_ap_50']*100:.2f}% BoxAP={test_res['box_ap_50_95']*100:.2f}% | "
        f"MaskAP50={test_res['mask_ap_50']*100:.2f}% MaskAP={test_res['mask_ap_50_95']*100:.2f}% | "
        f"PetIoU={test_res['pet_iou_native']*100:.2f}% ({test_res['inference_ms_per_image']:.2f} ms/img)",
        flush=True,
    )

    # Cache compressed 256x256 TEST binary predictions for fast qualitative plotting & notebook demo
    pred_npz_path = ckpt_dir / "test_pred_masks_256.npz"
    np.savez_compressed(
        pred_npz_path,
        pred_masks=test_res["pred_masks_256"],
        image_ids=test_res["image_ids"],
    )

    # Aligned Pet-class IoU comparison against Member 1's semantic model on all 3,669 TEST images
    semantic_comp = None
    if Path(args.semantic_npz).exists():
        semantic_comp, comp_df = compare_with_semantic_on_test(
            instance_pred_masks_256=test_res["pred_masks_256"],
            instance_image_ids=test_res["image_ids"],
            semantic_npz_path=args.semantic_npz,
            test_csv_path=args.test_csv,
            trimaps_dir=args.trimaps_dir,
            include_border=args.include_border,
        )
        comp_df.to_csv(tables_dir / "instance_vs_semantic_test_per_image.csv", index=False)

    # Save Required Table 2.3 CSV (all VAL trials + 1-time TEST row of selected model)
    csv_cols = [
        "trial_id",
        "trial_label",
        "model",
        "split",
        "lr",
        "weight_decay",
        "batch_size",
        "trainable_backbone_layers",
        "trainable_params",
        "total_params",
        "model_size_mb",
        "epochs_run",
        "best_epoch",
        "box_ap_50",
        "box_ap_50_95",
        "mask_ap_50",
        "mask_ap_50_95",
        "pet_iou",
        "pet_iou_256",
        "training_time_sec",
        "peak_gpu_memory_mb",
        "inference_ms_per_image",
        "is_selected",
    ]
    table_rows = [{c: t[c] for c in csv_cols} for t in trial_summaries]
    table_rows.append(
        {
            "trial_id": f"{selected_id}_TEST",
            "trial_label": f"{selected_trial['trial_label']} — Single TEST Eval",
            "model": "MaskRCNN_ResNet50_FPN_V2",
            "split": "TEST",
            "lr": selected_trial["lr"],
            "weight_decay": selected_trial["weight_decay"],
            "batch_size": selected_trial["batch_size"],
            "trainable_backbone_layers": selected_trial["trainable_backbone_layers"],
            "trainable_params": selected_trial["trainable_params"],
            "total_params": selected_trial["total_params"],
            "model_size_mb": selected_trial["model_size_mb"],
            "epochs_run": selected_trial["epochs_run"],
            "best_epoch": selected_trial["best_epoch"],
            "box_ap_50": test_res["box_ap_50"],
            "box_ap_50_95": test_res["box_ap_50_95"],
            "mask_ap_50": test_res["mask_ap_50"],
            "mask_ap_50_95": test_res["mask_ap_50_95"],
            "pet_iou": test_res["pet_iou_native"],
            "pet_iou_256": test_res["pet_iou_256"],
            "training_time_sec": selected_trial["training_time_sec"],
            "peak_gpu_memory_mb": selected_trial["peak_gpu_memory_mb"],
            "inference_ms_per_image": test_res["inference_ms_per_image"],
            "is_selected": True,
        }
    )
    pd.DataFrame(table_rows).to_csv(tables_dir / "table_2_3_instance_segmentation.csv", index=False)
    pd.DataFrame(all_history_rows).to_csv(tables_dir / "instance_mrcnn_training_history.csv", index=False)

    hw_info = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }

    train_log_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "member": "Member 5 — Instance Segmentation (Mask R-CNN)",
        "milestone": "Milestone 2",
        "hardware": hw_info,
        "seed": args.seed,
        "target_policy": {
            "num_classes": 2,
            "class_mapping": {"0": "background", "1": "pet"},
            "include_border": bool(args.include_border),
            "raw_trimap_mapping": {
                "1_pet_interior": 1,
                "2_background": 0,
                "3_border_collar": 1 if args.include_border else 0,
            },
            "rationale": (
                "Border pixels (trimap == 3) are merged into the pet instance mask (1 | 3 -> 1) "
                "so the binary silhouette and tight xyxy bounding box enclose the full physical pet "
                "up to its outer fur boundary, matching COCO instance segmentation conventions."
            ),
        },
        "overfit_sanity_check": overfit_check,
        "selected_trial_id": selected_id,
        "selected_trial": {k: v for k, v in selected_trial.items() if k != "model_summary"},
        "model_summary": selected_trial["model_summary"],
        "checkpoint": {
            "path": "models/maskrcnn/best_maskrcnn_pet.pt",
            "size_mb": ckpt_size_mb,
            "sha256": ckpt_sha256,
        },
        "val_trials": [{k: v for k, v in t.items() if k != "model_summary"} for t in trial_summaries],
        "history": all_history_rows,
    }
    with open(tables_dir / "instance_mrcnn_train_log.json", "w", encoding="utf-8") as f:
        json.dump(train_log_payload, f, indent=2)

    test_metrics_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "member": "Member 5 — Instance Segmentation (Mask R-CNN)",
        "selected_trial_id": selected_id,
        "selected_trial_label": selected_trial["trial_label"],
        "checkpoint": "models/maskrcnn/best_maskrcnn_pet.pt",
        "checkpoint_epoch": selected_trial["best_epoch"],
        "checkpoint_sha256": ckpt_sha256,
        "score_threshold": 0.5,
        "mask_threshold": 0.5,
        "include_border": bool(args.include_border),
        "val_metrics": {
            "num_samples": len(val_ds),
            "box_ap_50": selected_trial["box_ap_50"],
            "box_ap_50_95": selected_trial["box_ap_50_95"],
            "mask_ap_50": selected_trial["mask_ap_50"],
            "mask_ap_50_95": selected_trial["mask_ap_50_95"],
            "pet_iou_native": selected_trial["pet_iou"],
            "pet_iou_256": selected_trial["pet_iou_256"],
            "inference_ms_per_image": selected_trial["inference_ms_per_image"],
        },
        "test_metrics": {
            "num_samples": test_res["num_samples"],
            "box_ap_50": test_res["box_ap_50"],
            "box_ap_50_95": test_res["box_ap_50_95"],
            "box_ap_75": test_res["box_ap_75"],
            "mask_ap_50": test_res["mask_ap_50"],
            "mask_ap_50_95": test_res["mask_ap_50_95"],
            "mask_ap_75": test_res["mask_ap_75"],
            "pet_iou_native": test_res["pet_iou_native"],
            "pet_dice_native": test_res["pet_dice_native"],
            "pet_iou_256": test_res["pet_iou_256"],
            "inference_ms_per_image": test_res["inference_ms_per_image"],
        },
        "semantic_comparison": semantic_comp,
    }
    with open(tables_dir / "instance_mrcnn_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics_payload, f, indent=2)

    print("Saved Table 2.3 CSV, training history, train_log.json, test_metrics.json, and semantic comparison CSV.", flush=True)


if __name__ == "__main__":
    main()
