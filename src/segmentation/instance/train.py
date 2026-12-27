from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.segmentation.instance.dataset import PetInstanceDataset, collate_instance_batch
from src.segmentation.instance.model import build_pet_mask_rcnn


def _move_targets(targets, device):
    moved = []
    for t in targets:
        item = {}
        for k, v in t.items():
            item[k] = v.to(device) if torch.is_tensor(v) else v
        moved.append(item)
    return moved


@torch.no_grad()
def evaluate_val_pet_iou(model, loader, device, score_thresh: float = 0.5, use_amp: bool = True):
    model.eval()
    ious = []
    for images, targets in loader:
        images = [img.to(device) for img in images]
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            preds = model(images)
        for pred, tgt in zip(preds, targets):
            gt_masks = tgt["masks"].numpy()
            gt_union = (gt_masks.sum(axis=0) > 0) if gt_masks.size > 0 else None

            scores = pred["scores"].detach().cpu().numpy()
            masks = pred["masks"].detach().cpu().numpy()
            keep = scores >= score_thresh
            pred_union = (masks[keep, 0] >= 0.5).any(axis=0) if keep.any() else None

            if gt_union is None and pred_union is None:
                ious.append(1.0)
            elif gt_union is None or pred_union is None:
                ious.append(0.0)
            else:
                inter = float((gt_union & pred_union).sum())
                union = float((gt_union | pred_union).sum())
                ious.append(inter / union if union > 0 else 1.0)
    return float(sum(ious) / max(len(ious), 1))


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="data/splits/train.csv")
    parser.add_argument("--val-csv", default="data/splits/val.csv")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--trimaps-dir", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--include-border", action="store_true", default=True)
    parser.add_argument("--no-border", dest="include_border", action="store_false")
    parser.add_argument("--output-dir", default="results/instance_mrcnn")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PetInstanceDataset(
        args.train_csv, args.images_dir, args.trimaps_dir,
        include_border=args.include_border, horizontal_flip_prob=0.5,
    )
    val_ds = PetInstanceDataset(
        args.val_csv, args.images_dir, args.trimaps_dir,
        include_border=args.include_border, horizontal_flip_prob=0.0,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_instance_batch, num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_instance_batch, num_workers=args.num_workers,
    )

    model = build_pet_mask_rcnn(num_classes=2, pretrained=True).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )

    best_val_iou = -1.0
    best_ckpt = out_dir / "best_mask_rcnn.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        steps = 0

        for step_idx, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = _move_targets(targets, device)

            with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                loss_dict = model(images, targets)
                raw_loss = sum(loss_dict.values())
                loss = raw_loss / max(args.grad_accum, 1)

            scaler.scale(loss).backward()

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(raw_loss.item())
            steps += 1

        val_iou = evaluate_val_pet_iou(model, val_loader, device, use_amp=args.amp)
        elapsed = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(steps, 1),
            "val_pet_iou": val_iou,
            "elapsed_sec": elapsed,
        }
        history.append(row)
        print(json.dumps(row))

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_pet_iou": val_iou}, best_ckpt)

    summary = {
        "backbone": "maskrcnn_resnet50_fpn_v2",
        "pretrained": "COCO_DEFAULT",
        "num_classes": 2,
        "include_border": args.include_border,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "amp": args.amp,
        "lr": args.lr,
        "epochs": args.epochs,
        "best_val_pet_iou": best_val_iou,
        "best_checkpoint": str(best_ckpt),
        "device": str(device),
        "history": history,
    }
    with open(out_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
