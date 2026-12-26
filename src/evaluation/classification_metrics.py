"""Shared classification metrics for Milestone 2 evaluators."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    """Compute standard 37-class classification metrics without a loop over samples."""
    if num_classes < 1:
        raise ValueError("num_classes must be positive")

    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if len(y_true_arr) == 0:
        raise ValueError("y_true and y_pred must contain at least one label")
    if np.any(y_true_arr < 0) or np.any(y_true_arr >= num_classes):
        raise ValueError("y_true contains an out-of-range class label")
    if np.any(y_pred_arr < 0) or np.any(y_pred_arr >= num_classes):
        raise ValueError("y_pred contains an out-of-range class label")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_true_arr, y_pred_arr), 1)

    tp = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros(num_classes, dtype=np.float64),
        where=predicted > 0,
    )
    recall = np.divide(
        tp,
        actual,
        out=np.zeros(num_classes, dtype=np.float64),
        where=actual > 0,
    )
    per_class_f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=np.float64),
        where=(precision + recall) > 0,
    )

    accuracy = float(tp.sum() / len(y_true_arr))
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(per_class_f1))
    weighted_f1 = float(
        np.average(per_class_f1, weights=actual)
        if actual.sum() > 0
        else 0.0
    )

    metrics: dict[str, Any] = {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_precision": precision,
        "per_class_recall": recall,
        "per_class_f1": per_class_f1,
        "confusion_matrix": confusion,
    }
    if elapsed_seconds is not None:
        metrics["elapsed_seconds"] = float(elapsed_seconds)
    return metrics
