from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).reshape(-1)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true_arr.shape} and y_pred {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")

    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)
    )
    macro_precision = float(
        precision_score(
            y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
        )
    )
    macro_recall = float(
        recall_score(
            y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
        )
    )
    per_class_f1 = [
        float(val)
        for val in f1_score(
            y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
        )
    ]
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()

    result: dict[str, Any] = {
        "num_samples": int(y_true_arr.size),
        "num_classes": int(num_classes),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }

    if elapsed_seconds is not None:
        if elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be non-negative.")
        n = int(y_true_arr.size)
        result["timing"] = {
            "elapsed_seconds": float(elapsed_seconds),
            "ms_per_sample": float((elapsed_seconds * 1000.0) / n),
            "samples_per_second": float(n / elapsed_seconds) if elapsed_seconds > 0 else None,
        }

    return result


def save_metrics_json(metrics: dict[str, Any], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return out


def format_metrics_summary(metrics: dict[str, Any], name: str = "model") -> str:
    line = (
        f"[{name}] n={metrics['num_samples']} | "
        f"acc={metrics['accuracy']:.4f} | "
        f"macro_f1={metrics['macro_f1']:.4f} | "
        f"weighted_f1={metrics['weighted_f1']:.4f}"
    )
    if "timing" in metrics and metrics["timing"].get("ms_per_sample") is not None:
        line += f" | {metrics['timing']['ms_per_sample']:.3f} ms/sample"
    return line


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sample_y_true = rng.integers(0, 37, size=736)
    sample_y_pred = sample_y_true.copy()
    sample_y_pred[:70] = rng.integers(0, 37, size=70)
    m = compute_classification_metrics(
        sample_y_true, sample_y_pred, num_classes=37, elapsed_seconds=0.45
    )
    print(format_metrics_summary(m, name="sanity_check"))
