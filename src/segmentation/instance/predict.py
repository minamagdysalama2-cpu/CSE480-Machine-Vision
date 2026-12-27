"""Mask R-CNN evaluation (COCO Box/Mask AP@0.5 & 0.5:0.95), single-image inference,
and per-image aligned comparison against Member 1's semantic segmentation on TEST.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import faster_coco_eval.core.mask as coco_mask_util
from faster_coco_eval import COCO, COCOeval_faster
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src.segmentation.instance.dataset import (
    DEFAULT_IMAGES_DIR,
    DEFAULT_TRIMAPS_DIR,
    PetInstanceDataset,
    collate_instance_batch,
    semantic_pred_to_pet_mask,
    trimap_to_pet_mask,
)
from src.segmentation.instance.model import (
    DEFAULT_MAX_SIZE,
    DEFAULT_MIN_SIZE,
    NUM_INSTANCE_CLASSES,
    build_pet_mask_rcnn,
)


def resize_mask_nearest(mask_2d: np.ndarray, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Nearest-neighbour resize of a 2D integer/binary mask preserving discrete labels."""
    img = Image.fromarray(np.asarray(mask_2d, dtype=np.uint8), mode="L")
    resized = img.resize((size_hw[1], size_hw[0]), resample=Image.NEAREST)
    return np.array(resized, dtype=np.uint8)


def binary_iou_and_dice(gt_bool: np.ndarray, pred_bool: np.ndarray) -> tuple[float, float]:
    """Compute exact binary Intersection-over-Union and Dice score."""
    gt = np.asarray(gt_bool, dtype=bool)
    pr = np.asarray(pred_bool, dtype=bool)
    inter = float(np.logical_and(gt, pr).sum())
    union = float(np.logical_or(gt, pr).sum())
    denom_dice = float(gt.sum() + pr.sum())
    iou = inter / union if union > 0.0 else 1.0
    dice = (2.0 * inter) / denom_dice if denom_dice > 0.0 else 1.0
    return iou, dice


def _build_coco_map_metric() -> MeanAveragePrecision:
    """Instantiate torchmetrics COCO MeanAveragePrecision for both bounding boxes and masks."""
    try:
        return MeanAveragePrecision(iou_type=("bbox", "segm"), backend="faster_coco_eval")
    except Exception:
        return MeanAveragePrecision(iou_type=("bbox", "segm"))


def _extract_ap_dict(raw_ap: dict[str, torch.Tensor]) -> dict[str, float]:
    """Normalize torchmetrics single- vs multi-iou_type key names (`bbox_map` vs `map`)."""
    def _pick(*keys: str) -> float:
        for k in keys:
            if k in raw_ap:
                val = float(raw_ap[k].item())
                return max(val, 0.0)
        raise KeyError(f"None of {keys} found in MeanAveragePrecision output keys {list(raw_ap.keys())}")

    return {
        "box_ap_50_95": _pick("bbox_map", "map"),
        "box_ap_50": _pick("bbox_map_50", "map_50"),
        "box_ap_75": _pick("bbox_map_75", "map_75"),
        "mask_ap_50_95": _pick("segm_map", "map_mask"),
        "mask_ap_50": _pick("segm_map_50", "map_mask_50"),
        "mask_ap_75": _pick("segm_map_75", "map_mask_75"),
    }


def load_instance_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str | None = None,
    min_size: int = DEFAULT_MIN_SIZE,
    max_size: int = DEFAULT_MAX_SIZE,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a saved Mask R-CNN checkpoint cleanly onto `device` in eval mode."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        cfg = ckpt.get("config", {})
        min_size = int(cfg.get("min_size", min_size))
        max_size = int(cfg.get("max_size", max_size))
    else:
        state_dict = ckpt
        ckpt = {}

    model = build_pet_mask_rcnn(
        num_classes=NUM_INSTANCE_CLASSES,
        pretrained=False,
        trainable_backbone_layers=0,
        min_size=min_size,
        max_size=max_size,
    ).to(dev)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_instance_image(
    model: torch.nn.Module,
    image: np.ndarray | Image.Image | torch.Tensor,
    device: torch.device | str | None = None,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
) -> dict[str, Any]:
    """Run single-image Mask R-CNN inference and return filtered boxes, scores, labels, and masks."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    dev = torch.device(device)

    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"), dtype=np.uint8)
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).to(torch.float32) / 255.0
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).to(torch.float32) / 255.0
    elif torch.is_tensor(image):
        img_tensor = image.detach().to(torch.float32)
    else:
        raise TypeError(f"Unsupported image input type: {type(image)}")

    _, h, w = img_tensor.shape
    pred = model([img_tensor.to(dev)])[0]

    scores_all = pred["scores"].detach().cpu().numpy().astype(np.float32)
    boxes_all = pred["boxes"].detach().cpu().numpy().astype(np.float32)
    labels_all = pred["labels"].detach().cpu().numpy().astype(np.int64)
    masks_prob_all = pred["masks"][:, 0].detach().cpu().numpy().astype(np.float32)

    keep = scores_all >= score_thresh
    boxes = boxes_all[keep]
    scores = scores_all[keep]
    labels = labels_all[keep]
    binary_masks = (masks_prob_all[keep] >= mask_thresh).astype(np.uint8)

    if binary_masks.shape[0] > 0:
        combined_mask = binary_masks.any(axis=0).astype(np.uint8)
    else:
        combined_mask = np.zeros((h, w), dtype=np.uint8)

    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "masks": binary_masks,
        "combined_pet_mask": combined_mask,
        "top_score": float(scores[0]) if scores.size > 0 else 0.0,
        "num_instances": int(boxes.shape[0]),
    }


@torch.no_grad()
def evaluate_instance_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
    use_amp: bool = True,
    collect_masks_256: bool = False,
) -> dict[str, Any]:
    """Evaluate COCO Box/Mask AP (`0.5` & `0.5:0.95`) via streaming RLE, Pet IoU/Dice, and latency."""
    model.eval()

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    coco_detections: list[dict[str, Any]] = []
    ann_id = 1

    native_ious: list[float] = []
    native_dices: list[float] = []
    ious_256: list[float] = []
    per_image: list[dict[str, Any]] = []
    masks_256_list: list[np.ndarray] = []
    image_ids: list[str] = []

    pure_infer_sec = 0.0
    wall_t0 = time.perf_counter()
    total_imgs = 0

    for images, targets in loader:
        imgs_dev = [img.to(device, non_blocking=True) for img in images]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inf = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            preds = model(imgs_dev)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pure_infer_sec += time.perf_counter() - t_inf

        for img_t, pred, tgt in zip(images, preds, targets):
            total_imgs += 1
            coco_img_id = total_imgs
            img_name = str(tgt["image_name"])
            image_ids.append(img_name)
            _, h, w = img_t.shape
            coco_images.append({"id": coco_img_id, "height": int(h), "width": int(w)})

            boxes_np = pred["boxes"].detach().cpu().numpy().astype(np.float64)
            scores_np = pred["scores"].detach().cpu().numpy().astype(np.float64)
            labels_np = pred["labels"].detach().cpu().numpy().astype(np.int64)
            masks_bin_np = (pred["masks"][:, 0] >= mask_thresh).to(torch.uint8).detach().cpu().numpy()

            gt_boxes_np = tgt["boxes"].cpu().numpy().astype(np.float64)
            gt_labels_np = tgt["labels"].cpu().numpy().astype(np.int64)
            gt_masks_np = tgt["masks"].to(torch.uint8).cpu().numpy()

            for gb, gl, gm in zip(gt_boxes_np, gt_labels_np, gt_masks_np):
                gx1, gy1, gx2, gy2 = gb.tolist()
                gw = max(0.0, gx2 - gx1)
                gh = max(0.0, gy2 - gy1)
                coco_annotations.append(
                    {
                        "id": ann_id,
                        "image_id": coco_img_id,
                        "category_id": int(gl),
                        "bbox": [gx1, gy1, gw, gh],
                        "area": float(gm.sum()),
                        "iscrowd": 0,
                        "segmentation": coco_mask_util.encode(np.asfortranarray(gm)),
                    }
                )
                ann_id += 1

            for pb, ps, pl, pm in zip(boxes_np, scores_np, labels_np, masks_bin_np):
                px1, py1, px2, py2 = pb.tolist()
                pw = max(0.0, px2 - px1)
                ph = max(0.0, py2 - py1)
                coco_detections.append(
                    {
                        "image_id": coco_img_id,
                        "category_id": int(pl),
                        "score": float(ps),
                        "bbox": [px1, py1, pw, ph],
                        "segmentation": coco_mask_util.encode(np.asfortranarray(pm)),
                    }
                )

            if gt_masks_np.shape[0] > 0:
                gt_union = (gt_masks_np.sum(axis=0) > 0).astype(np.uint8)
            else:
                gt_union = np.zeros((h, w), dtype=np.uint8)

            keep = scores_np >= score_thresh
            if keep.any():
                pred_union = masks_bin_np[keep].any(axis=0).astype(np.uint8)
            else:
                pred_union = np.zeros_like(gt_union)

            iou_nat, dice_nat = binary_iou_and_dice(gt_union > 0, pred_union > 0)
            native_ious.append(iou_nat)
            native_dices.append(dice_nat)

            gt_256 = resize_mask_nearest(gt_union, (256, 256))
            pred_256 = resize_mask_nearest(pred_union, (256, 256))
            iou_256, dice_256 = binary_iou_and_dice(gt_256 > 0, pred_256 > 0)
            ious_256.append(iou_256)

            if collect_masks_256:
                masks_256_list.append(pred_256)

            per_image.append(
                {
                    "image_id": img_name,
                    "num_detections_kept": int(keep.sum()),
                    "top_score": float(scores_np[0]) if scores_np.size > 0 else 0.0,
                    "instance_pet_iou_native": round(iou_nat, 6),
                    "instance_pet_dice_native": round(dice_nat, 6),
                    "instance_pet_iou_256": round(iou_256, 6),
                    "instance_pet_dice_256": round(dice_256, 6),
                }
            )

    coco_gt = COCO(
        {
            "images": coco_images,
            "categories": [{"id": 1, "name": "pet"}],
            "annotations": coco_annotations,
        }
    )
    ap_dict = {
        "box_ap_50_95": 0.0,
        "box_ap_50": 0.0,
        "box_ap_75": 0.0,
        "mask_ap_50_95": 0.0,
        "mask_ap_50": 0.0,
        "mask_ap_75": 0.0,
    }
    if coco_detections and coco_annotations:
        coco_dt = coco_gt.loadRes(coco_detections)
        for iou_type, prefix in (("bbox", "box"), ("segm", "mask")):
            ev = COCOeval_faster(coco_gt, coco_dt, iou_type, print_function=lambda *a, **k: None)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            ap_dict[f"{prefix}_ap_50_95"] = max(float(ev.stats[0]), 0.0)
            ap_dict[f"{prefix}_ap_50"] = max(float(ev.stats[1]), 0.0)
            ap_dict[f"{prefix}_ap_75"] = max(float(ev.stats[2]), 0.0)

    wall_elapsed = time.perf_counter() - wall_t0

    result: dict[str, Any] = {
        "num_samples": total_imgs,
        "box_ap_50": round(ap_dict["box_ap_50"], 6),
        "box_ap_50_95": round(ap_dict["box_ap_50_95"], 6),
        "box_ap_75": round(ap_dict["box_ap_75"], 6),
        "mask_ap_50": round(ap_dict["mask_ap_50"], 6),
        "mask_ap_50_95": round(ap_dict["mask_ap_50_95"], 6),
        "mask_ap_75": round(ap_dict["mask_ap_75"], 6),
        "pet_iou_native": round(float(np.mean(native_ious)), 6),
        "pet_dice_native": round(float(np.mean(native_dices)), 6),
        "pet_iou_256": round(float(np.mean(ious_256)), 6),
        "inference_ms_per_image": round((pure_infer_sec * 1000.0) / max(total_imgs, 1), 4),
        "eval_wall_time_sec": round(wall_elapsed, 2),
        "per_image": per_image,
    }
    if collect_masks_256:
        result["pred_masks_256"] = np.stack(masks_256_list, axis=0).astype(np.uint8)
        result["image_ids"] = np.array(image_ids, dtype="<U40")
    return result


def compare_with_semantic_on_test(
    instance_pred_masks_256: np.ndarray,
    instance_image_ids: np.ndarray,
    semantic_npz_path: str | Path = "models/semantic/test_pred_masks.npz",
    test_csv_path: str | Path = "data/splits/test.csv",
    trimaps_dir: str | Path = DEFAULT_TRIMAPS_DIR,
    include_border: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare Mask R-CNN vs. Member 1's ResNet34-UNet on the exact same 3,669 TEST images.

    Guarantees:
      1. Exact per-image `image_id` verification across `test.csv`, instance masks, and semantic masks.
      2. Identical foreground definition (`include_border=True`: `raw_trimap in {1, 3}` <->
         Member 1 semantic `(pred == 0) | (pred == 2)`), plus interior-only (`raw_trimap == 1`,
         with ambiguous border `raw_trimap == 3` ignored vs. strict) reference metrics.
    """
    test_df = pd.read_csv(test_csv_path).reset_index(drop=True)
    sem_npz = np.load(semantic_npz_path, allow_pickle=True)
    sem_masks_all = sem_npz["pred_masks"]  # (N, 256, 256) uint8 in {0: pet, 1: bg, 2: border}
    sem_ids_all = np.asarray(sem_npz["image_ids"], dtype=str)
    inst_ids_all = np.asarray(instance_image_ids, dtype=str)

    sem_index_map = {img_id: i for i, img_id in enumerate(sem_ids_all)}
    inst_index_map = {img_id: i for i, img_id in enumerate(inst_ids_all)}

    tdir = Path(trimaps_dir)
    rows: list[dict[str, Any]] = []

    for idx, r in test_df.iterrows():
        img_id = str(r["image_id"])
        if img_id not in sem_index_map or img_id not in inst_index_map:
            raise ValueError(f"Missing aligned predictions for TEST image_id={img_id}")

        sem_3cls = sem_masks_all[sem_index_map[img_id]]
        inst_bin = instance_pred_masks_256[inst_index_map[img_id]] > 0

        raw_tm = np.array(Image.open(tdir / f"{img_id}.png"))
        if raw_tm.ndim == 3:
            raw_tm = raw_tm[..., 0]
        tm_256 = resize_mask_nearest(raw_tm, (256, 256))

        # Matched foreground policy (default include_border=True -> pet silhouette = trimap 1 | 3)
        gt_fg = trimap_to_pet_mask(tm_256, include_border=include_border) > 0
        sem_fg = semantic_pred_to_pet_mask(sem_3cls, include_border=include_border) > 0

        inst_iou_fg, inst_dice_fg = binary_iou_and_dice(gt_fg, inst_bin)
        sem_iou_fg, sem_dice_fg = binary_iou_and_dice(gt_fg, sem_fg)

        # Also record Member 1's native 3-class interior-only Pet IoU (trimap == 1 vs sem == 0)
        # and interior IoU excluding ambiguous border pixels (trimap != 3)
        gt_interior = tm_256 == 1
        sem_interior = sem_3cls == 0
        sem_iou_interior, _ = binary_iou_and_dice(gt_interior, sem_interior)

        non_border = tm_256 != 3
        inst_iou_no_border, _ = binary_iou_and_dice(gt_interior[non_border], inst_bin[non_border])
        sem_iou_no_border, _ = binary_iou_and_dice(gt_interior[non_border], sem_interior[non_border])

        rows.append(
            {
                "index": int(idx),
                "image_id": img_id,
                "breed_name": str(r.get("breed_name", "")),
                "species": str(r.get("species", "")),
                "instance_pet_iou": round(inst_iou_fg, 6),
                "semantic_pet_iou": round(sem_iou_fg, 6),
                "iou_diff_instance_minus_semantic": round(inst_iou_fg - sem_iou_fg, 6),
                "instance_pet_dice": round(inst_dice_fg, 6),
                "semantic_pet_dice": round(sem_dice_fg, 6),
                "semantic_interior_only_iou": round(sem_iou_interior, 6),
                "instance_nonborder_core_iou": round(inst_iou_no_border, 6),
                "semantic_nonborder_core_iou": round(sem_iou_no_border, 6),
            }
        )

    comp_df = pd.DataFrame(rows)
    inst_arr = comp_df["instance_pet_iou"].to_numpy(dtype=np.float64)
    sem_arr = comp_df["semantic_pet_iou"].to_numpy(dtype=np.float64)
    diff_arr = inst_arr - sem_arr

    summary = {
        "num_aligned_test_images": int(len(comp_df)),
        "exact_id_order_verified": bool(np.array_equal(test_df["image_id"].to_numpy(dtype=str), inst_ids_all)),
        "foreground_policy": (
            "Merged pet + border (raw trimap in {1, 3}; semantic class in {0, 2}) at 256x256 NN"
            if include_border
            else "Strict interior pet only (raw trimap == 1; semantic class == 0) at 256x256 NN"
        ),
        "instance_mean_pet_iou": round(float(inst_arr.mean()), 6),
        "semantic_mean_pet_iou_matched_fg": round(float(sem_arr.mean()), 6),
        "delta_instance_minus_semantic_iou": round(float(diff_arr.mean()), 6),
        "instance_median_pet_iou": round(float(np.median(inst_arr)), 6),
        "semantic_median_pet_iou_matched_fg": round(float(np.median(sem_arr)), 6),
        "instance_mean_pet_dice": round(float(comp_df["instance_pet_dice"].mean()), 6),
        "semantic_mean_pet_dice_matched_fg": round(float(comp_df["semantic_pet_dice"].mean()), 6),
        "instance_win_rate_pct": round(float((diff_arr > 0).mean() * 100.0), 2),
        "semantic_interior_only_pet_iou_ref": round(float(comp_df["semantic_interior_only_iou"].mean()), 6),
        "instance_nonborder_core_iou": round(float(comp_df["instance_nonborder_core_iou"].mean()), 6),
        "semantic_nonborder_core_iou": round(float(comp_df["semantic_nonborder_core_iou"].mean()), 6),
        "by_species": {
            sp: {
                "count": int(len(gdf)),
                "instance_pet_iou": round(float(gdf["instance_pet_iou"].mean()), 6),
                "semantic_pet_iou": round(float(gdf["semantic_pet_iou"].mean()), 6),
            }
            for sp, gdf in comp_df.groupby("species")
        },
    }
    return summary, comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved Mask R-CNN checkpoint on VAL/TEST.")
    parser.add_argument("--split-csv", default="data/splits/test.csv")
    parser.add_argument("--images-dir", default=str(DEFAULT_IMAGES_DIR))
    parser.add_argument("--trimaps-dir", default=str(DEFAULT_TRIMAPS_DIR))
    parser.add_argument("--checkpoint", default="models/maskrcnn/best_maskrcnn_pet.pt")
    parser.add_argument("--semantic-npz", default="models/semantic/test_pred_masks.npz")
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--include-border", action="store_true", default=True)
    parser.add_argument("--no-border", dest="include_border", action="store_false")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--output-json", default="results/tables/instance_mrcnn_test_metrics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PetInstanceDataset(
        args.split_csv,
        args.images_dir,
        args.trimaps_dir,
        include_border=args.include_border,
        horizontal_flip_prob=0.0,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_instance_batch,
        num_workers=args.num_workers,
    )

    model, ckpt = load_instance_checkpoint(args.checkpoint, device=device)
    is_test = Path(args.split_csv).stem.lower() == "test"
    eval_res = evaluate_instance_split(
        model,
        loader,
        device=device,
        score_thresh=args.score_thresh,
        collect_masks_256=is_test,
    )

    out: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "split": Path(args.split_csv).stem.upper(),
        "num_samples": eval_res["num_samples"],
        "box_ap_50": eval_res["box_ap_50"],
        "box_ap_50_95": eval_res["box_ap_50_95"],
        "mask_ap_50": eval_res["mask_ap_50"],
        "mask_ap_50_95": eval_res["mask_ap_50_95"],
        "pet_iou_native": eval_res["pet_iou_native"],
        "pet_dice_native": eval_res["pet_dice_native"],
        "pet_iou_256": eval_res["pet_iou_256"],
        "inference_ms_per_image": eval_res["inference_ms_per_image"],
    }

    if is_test and Path(args.semantic_npz).exists():
        comp_summary, comp_df = compare_with_semantic_on_test(
            instance_pred_masks_256=eval_res["pred_masks_256"],
            instance_image_ids=eval_res["image_ids"],
            semantic_npz_path=args.semantic_npz,
            test_csv_path=args.split_csv,
            trimaps_dir=args.trimaps_dir,
            include_border=args.include_border,
        )
        out["semantic_comparison"] = comp_summary
        comp_csv = Path("results/tables/instance_vs_semantic_test_per_image.csv")
        comp_csv.parent.mkdir(parents=True, exist_ok=True)
        comp_df.to_csv(comp_csv, index=False)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
