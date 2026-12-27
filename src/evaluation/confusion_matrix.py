"""Confusion matrix computation, normalization, and error-pair analysis utilities.

Member 4 — Shared evaluation utilities (`src/evaluation/confusion_matrix.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
    normalize: str | None = None,
) -> np.ndarray:
    """Compute a ``(num_classes, num_classes)`` confusion matrix in pure NumPy.

    Parameters
    ----------
    y_true, y_pred:
        1D integer arrays of ground-truth and predicted labels in ``[0, num_classes - 1]``.
    num_classes:
        Number of classes (37 for Oxford-IIIT Pet).
    normalize:
        ``None`` for raw counts, ``"true"`` for row-normalized recall rates,
        ``"pred"`` for column-normalized precision rates, or ``"all"`` for joint ratios.
    """
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot compute confusion matrix on empty arrays.")
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")
    if yt.min() < 0 or yt.max() >= num_classes or yp.min() < 0 or yp.max() >= num_classes:
        raise ValueError(f"Labels must fall in [0, {num_classes - 1}].")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)

    if normalize is None:
        return cm

    cm_f = cm.astype(np.float64)
    if normalize == "true":
        denom = cm_f.sum(axis=1, keepdims=True)
        return np.divide(cm_f, denom, out=np.zeros_like(cm_f), where=denom > 0)
    if normalize == "pred":
        denom = cm_f.sum(axis=0, keepdims=True)
        return np.divide(cm_f, denom, out=np.zeros_like(cm_f), where=denom > 0)
    if normalize == "all":
        total = float(cm_f.sum())
        return cm_f / total if total > 0 else np.zeros_like(cm_f)
    raise ValueError(f"Unsupported normalize mode '{normalize}'. Expected None, 'true', 'pred', or 'all'.")


def top_confused_pairs(
    cm: np.ndarray,
    class_names: Sequence[str] | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Return the ``top_k`` most frequent off-diagonal confusions (true -> predicted)."""
    mat = np.asarray(cm, dtype=np.int64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square 2D confusion matrix, got shape {mat.shape}.")
    n = mat.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(n)]
    if len(names) != n:
        raise ValueError(f"Expected {n} class names, got {len(names)}.")

    row_totals = mat.sum(axis=1)
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(n):
            if i == j or mat[i, j] <= 0:
                continue
            pairs.append(
                {
                    "true_idx": int(i),
                    "pred_idx": int(j),
                    "true_breed": str(names[i]),
                    "pred_breed": str(names[j]),
                    "count": int(mat[i, j]),
                    "true_row_rate": float(mat[i, j] / row_totals[i]) if row_totals[i] > 0 else 0.0,
                }
            )
    pairs.sort(key=lambda item: (-item["count"], -item["true_row_rate"], item["true_breed"]))
    return pairs[: int(top_k)]


def per_class_summary(
    cm: np.ndarray,
    class_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-class support, precision, recall, and F1 directly from a confusion matrix."""
    mat = np.asarray(cm, dtype=np.int64)
    n = mat.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(n)]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        tp = int(mat[i, i])
        support = int(mat[i, :].sum())
        pred_total = int(mat[:, i].sum())
        recall = float(tp / support) if support > 0 else 0.0
        precision = float(tp / pred_total) if pred_total > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        rows.append(
            {
                "class_idx": int(i),
                "class_name": str(names[i]),
                "support": support,
                "correct": tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def save_confusion_matrix_npz(
    output_path: str | Path,
    matrices: dict[str, np.ndarray],
    class_names: Sequence[str] | None = None,
) -> Path:
    """Save one or more named confusion matrices into a compressed ``.npz`` archive."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {k: np.asarray(v, dtype=np.int64) for k, v in matrices.items()}
    if class_names is not None:
        payload["class_names"] = np.asarray(list(class_names), dtype=str)
    np.savez_compressed(out, **payload)
    return out
