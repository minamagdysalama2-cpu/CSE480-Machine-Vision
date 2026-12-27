from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src.segmentation.instance.dataset import (
    PetInstanceDataset,
    collate_instance_batch,
    trimap_to_pet_mask,
)
from src.segmentation.instance.model import build_pet_mask_rcnn


def _resize_mask_nn(mask_2d: np.ndarray, size_hw=(256, 256)) -> np.ndarray:
    img = Image.fromarray(mask_2d.astype(np.uint8), mode="L")
    resized = img.resize((size_hw[1], size_hw[0]), resample=Image.NEAREST)
    return np.array(resized, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-csv", default="data/splits/test.csv")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--trimaps-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--semantic-preds-dir", default=None)
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--include-border", action="store_true", default=True)
    parser.add_argument("--no-border", dest="include_border", action="store_false")
    parser.add_argument("--output-json", default="results/tables/instance_mrcnn_test_metrics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PetInstanceDataset(
        args.split_csv, args.images_dir, args.trimaps_dir,
        include_border=args.include_border, horizontal_flip_prob=0.0,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_instance_batch, num_workers=2)

    model = build_pet_mask_rcnn(num_classes=2, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    metric = MeanAveragePrecision(iou_type=("bbox", "segm"))
    inst_ious = []
    sem_ious = []
    per_image_rows = []

    t0 = time.perf_counter()
    total_imgs = 0

    with torch.no_grad():
        for images, targets in loader:
            imgs_dev = [img.to(device) for img in images]
            preds = model(imgs_dev)

            tm_preds = []
            tm_targets = []
            for pred, tgt in zip(preds, targets):
                total_imgs += 1
                img_name = tgt["image_name"]

                tm_preds.append({
                    "boxes": pred["boxes"].cpu(),
                    "scores": pred["scores"].cpu(),
                    "labels": pred["labels"].cpu(),
                    "masks": (pred["masks"][:, 0] >= 0.5).to(torch.uint8).cpu(),
                })
                tm_targets.append({
                    "boxes": tgt["boxes"],
                    "labels": tgt["labels"],
                    "masks": tgt["masks"].to(torch.uint8),
                })

                gt_union = (tgt["masks"].numpy().sum(axis=0) > 0).astype(np.uint8)
                gt_256 = _resize_mask_nn(gt_union, (256, 256)) > 0

                scores = pred["scores"].cpu().numpy()
                masks = pred["masks"][:, 0].cpu().numpy()
                keep = scores >= args.score_thresh
                inst_union = (masks[keep] >= 0.5).any(axis=0).astype(np.uint8) if keep.any() else np.zeros_like(gt_union)
                inst_256 = _resize_mask_nn(inst_union, (256, 256)) > 0

                inter = float((gt_256 & inst_256).sum())
                union = float((gt_256 | inst_256).sum())
                inst_iou = inter / union if union > 0 else 1.0
                inst_ious.append(inst_iou)

                row = {"image_id": img_name, "instance_pet_iou_256": inst_iou}

                if args.semantic_preds_dir:
                    sem_path = Path(args.semantic_preds_dir) / f"{img_name}.png"
                    if sem_path.exists():
                        sem_arr = np.array(Image.open(sem_path))
                        sem_mask = trimap_to_pet_mask(sem_arr, include_border=args.include_border) if sem_arr.max() in (1, 2, 3) else (sem_arr > 0).astype(np.uint8)
                        sem_256 = _resize_mask_nn(sem_mask, (256, 256)) > 0
                        s_inter = float((gt_256 & sem_256).sum())
                        s_union = float((gt_256 | sem_256).sum())
                        sem_iou = s_inter / s_union if s_union > 0 else 1.0
                        sem_ious.append(sem_iou)
                        row["semantic_pet_iou_256"] = sem_iou

                per_image_rows.append(row)

            metric.update(tm_preds, tm_targets)

    elapsed = time.perf_counter() - t0
    ap = metric.compute()

    out = {
        "num_samples": total_imgs,
        "elapsed_seconds": elapsed,
        "ms_per_sample": (elapsed * 1000.0) / max(total_imgs, 1),
        "box_map_50_95": float(ap["map"].item()),
        "box_map_50": float(ap["map_50"].item()),
        "mask_map_50_95": float(ap["map_mask"].item()),
        "mask_map_50": float(ap["map_mask_50"].item()),
        "mean_instance_pet_iou_256": float(np.mean(inst_ious)),
        "mean_semantic_pet_iou_256": float(np.mean(sem_ious)) if sem_ious else None,
        "aligned_semantic_count": len(sem_ious),
        "per_image_sample": per_image_rows[:25],
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "per_image_sample"}, indent=2))


if __name__ == "__main__":
    main()
