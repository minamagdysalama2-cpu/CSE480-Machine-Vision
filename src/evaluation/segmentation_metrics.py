"""Shared binary and multi-class segmentation metrics for semantic vs. instance comparison."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_binary_segmentation_metrics(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> dict[str, float]:
    """Compute exact pixel-level IoU, Dice, precision, recall, and pixel accuracy on binary masks."""
    gt = np.asarray(gt_mask) > 0
    pr = np.asarray(pred_mask) > 0
    if gt.shape != pr.shape:
        raise ValueError(f"Mask shape mismatch: gt={gt.shape} vs pred={pr.shape}")

    tp = float(np.logical_and(gt, pr).sum())
    fp = float(np.logical_and(~gt, pr).sum())
    fn = float(np.logical_and(gt, ~pr).sum())
    tn = float(np.logical_and(~gt, ~pr).sum())

    union = tp + fp + fn
    total = union + tn

    iou = tp / union if union > 0.0 else 1.0
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0.0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0.0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else 1.0
    pixel_acc = (tp + tn) / total if total > 0.0 else 1.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "pixel_accuracy": float(pixel_acc),
    }


def summarize_paired_iou_series(
    instance_ious: np.ndarray,
    semantic_ious: np.ndarray,
) -> dict[str, Any]:
    """Summarize paired per-image IoU arrays across identical TEST images."""
    inst = np.asarray(instance_ious, dtype=np.float64)
    sem = np.asarray(semantic_ious, dtype=np.float64)
    if inst.shape != sem.shape:
        raise ValueError(f"Paired IoU arrays must have identical length, got {inst.shape} vs {sem.shape}")

    diff = inst - sem
    return {
        "count": int(inst.size),
        "instance_mean_iou": float(inst.mean()),
        "semantic_mean_iou": float(sem.mean()),
        "mean_diff_instance_minus_semantic": float(diff.mean()),
        "instance_median_iou": float(np.median(inst)),
        "semantic_median_iou": float(np.median(sem)),
        "instance_std_iou": float(inst.std()),
        "semantic_std_iou": float(sem.std()),
        "instance_higher_fraction": float((diff > 0).mean()),
    }
