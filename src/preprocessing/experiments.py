"""Controlled one-change-at-a-time preprocessing & resolution study (Milestone 1, Table 1.1).

Evaluates resolutions (128x128, 96x96, 64x64) and individual preprocessing
operations one at a time while keeping BOTH the handcrafted feature descriptor
and the from-scratch NumPy 1-NN classifier strictly fixed.

Rules enforced:
- Fits feature standardization and 1-NN exclusively on TRAIN.
- Evaluates strictly on VAL to select the final preprocessing configuration.
- Never touches TEST during preprocessing selection.
- Computes Euclidean distances in a vectorized NumPy matrix operation (no loop
  over pairs, no ``scikit-learn`` neighbours).
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    OxfordPetDataset,
    load_split_metadata,
)
from src.preprocessing.filters import gaussian_filter, mean_filter, median_filter
from src.preprocessing.histogram import (
    compute_histogram,
    contrast_stretching,
    histogram_equalization,
)
from src.preprocessing.normalization import normalized_to_uint8
from src.preprocessing.resizing import (
    SUPPORTED_RESOLUTIONS,
    PreprocessingConfig,
    preprocess_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

DESCRIPTOR_NAME = "fixed_color_hist_grid_grad_216d"
CLASSIFIER_NAME = "numpy_1nn_euclidean_train_zscore"


# ---------------------------------------------------------------------------
# Fixed Handcrafted Descriptor (216-D, from scratch in NumPy)
# ---------------------------------------------------------------------------


def _channel_moments(channel: np.ndarray) -> np.ndarray:
    """Compute [mean, std, skewness, excess_kurtosis] for a single 2D channel."""
    flat = channel.astype(np.float64, copy=False).ravel()
    mean = float(np.mean(flat))
    diff = flat - mean
    var = float(np.mean(diff * diff))
    std = float(np.sqrt(var))
    if std < 1e-8:
        return np.array([mean, 0.0, 0.0, 0.0], dtype=np.float32)
    z = diff / std
    skew = float(np.mean(z * z * z))
    kurt = float(np.mean(z * z * z * z) - 3.0)
    return np.array([mean, std, skew, kurt], dtype=np.float32)


def extract_fixed_handcrafted_descriptor(image: np.ndarray) -> np.ndarray:
    """Extract a fixed 216-dimensional handcrafted descriptor from a preprocessed RGB image.

    Components (always 216 dimensions regardless of input spatial resolution):
    1. RGB channel moments (mean, std, skewness, kurtosis x 3 channels) -> 12
    2. RGB per-channel normalized histograms (16 bins x 3 channels)     -> 48
    3. HSV channel moments (mean, std, skewness, kurtosis x 3 channels) -> 12
    4. HSV Hue normalized histogram (16 bins)                           -> 16
    5. Spatial 4x4 grid gradient-orientation histogram (8 unsigned bins)-> 128
       Total = 216 features.

    Supports both ``uint8`` images in ``[0, 255]`` and float normalized images
    (from ``minmax_norm`` or ``zscore_norm``).
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {arr.shape}.")

    if arr.dtype == np.uint8:
        rgb_float = arr.astype(np.float32) / 255.0
        rgb_u8 = arr
    else:
        rgb_float = arr.astype(np.float32, copy=False)
        rgb_u8 = normalized_to_uint8(rgb_float, method="auto", clip_std=3.0)

    # 1. RGB moments (12) on the exact preprocessed numeric values
    rgb_moments = np.concatenate(
        [_channel_moments(rgb_float[:, :, c]) for c in range(3)]
    )

    # 2. RGB 16-bin normalized histograms (48) using our from-scratch compute_histogram
    rgb_hists = []
    n_pix = float(rgb_u8.shape[0] * rgb_u8.shape[1])
    for c in range(3):
        h_counts, _ = compute_histogram(rgb_u8[:, :, c], num_bins=16, value_range=(0.0, 255.0))
        rgb_hists.append(h_counts.astype(np.float32) / max(n_pix, 1.0))
    rgb_hist_vec = np.concatenate(rgb_hists)

    # 3 & 4. HSV moments (12) + Hue 16-bin histogram (16)
    hsv_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    hsv_float = hsv_u8.astype(np.float32)
    hsv_float[:, :, 0] /= 179.0
    hsv_float[:, :, 1] /= 255.0
    hsv_float[:, :, 2] /= 255.0
    hsv_moments = np.concatenate(
        [_channel_moments(hsv_float[:, :, c]) for c in range(3)]
    )
    hue_counts, _ = compute_histogram(hsv_u8[:, :, 0], num_bins=16, value_range=(0.0, 179.0))
    hue_hist = hue_counts.astype(np.float32) / max(n_pix, 1.0)

    # 5. Spatial 4x4 grid gradient orientation histogram (128) on grayscale intensity
    gray = (
        0.299 * rgb_float[:, :, 0]
        + 0.587 * rgb_float[:, :, 1]
        + 0.114 * rgb_float[:, :, 2]
    ).astype(np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)  # unsigned [0, 180)

    h, w = gray.shape
    grid_rows, grid_cols, n_bins = 4, 4, 8
    bin_idx = np.clip((ang / (180.0 / n_bins)).astype(np.int32), 0, n_bins - 1)
    row_edges = np.linspace(0, h, grid_rows + 1, dtype=np.int32)
    col_edges = np.linspace(0, w, grid_cols + 1, dtype=np.int32)

    grad_cells = []
    for r in range(grid_rows):
        r0, r1 = row_edges[r], row_edges[r + 1]
        for c in range(grid_cols):
            c0, c1 = col_edges[c], col_edges[c + 1]
            cell_bins = bin_idx[r0:r1, c0:c1].ravel()
            cell_mags = mag[r0:r1, c0:c1].ravel()
            cell_hist = np.bincount(cell_bins, weights=cell_mags, minlength=n_bins).astype(
                np.float32
            )
            grad_cells.append(cell_hist)
    grad_vec = np.concatenate(grad_cells)
    grad_norm = float(np.linalg.norm(grad_vec))
    if grad_norm > 1e-8:
        grad_vec = grad_vec / grad_norm

    feat = np.concatenate(
        [rgb_moments, rgb_hist_vec, hsv_moments, hue_hist, grad_vec]
    ).astype(np.float32)
    assert feat.shape == (216,), f"Expected 216-D vector, got {feat.shape}"
    return feat


# ---------------------------------------------------------------------------
# Fixed From-Scratch NumPy 1-NN Classifier (TRAIN-standardized Euclidean)
# ---------------------------------------------------------------------------


def evaluate_numpy_1nn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> tuple[float, float, np.ndarray]:
    """Fit z-score standardization on TRAIN and evaluate vectorized NumPy 1-NN on VAL.

    Uses only NumPy matrix operations (no scikit-learn neighbours, no loop over pairs).

    Returns
    -------
    accuracy : float
        Top-1 classification accuracy on VAL.
    macro_f1 : float
        Macro-averaged F1 across all ``num_classes`` breeds on VAL.
    y_pred : np.ndarray
        Predicted breed labels on VAL.
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_va = np.asarray(x_val, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_va = np.asarray(y_val, dtype=np.int64)

    # Fit standardization strictly on TRAIN
    mean = np.mean(x_tr, axis=0, keepdims=True)
    std = np.std(x_tr, axis=0, keepdims=True)
    std_safe = np.where(std < 1e-8, 1.0, std)

    x_tr_s = (x_tr - mean) / std_safe
    x_va_s = (x_va - mean) / std_safe

    # Vectorized squared Euclidean distance matrix: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a b^T
    tr_sq = np.sum(x_tr_s * x_tr_s, axis=1)  # (N_train,)
    va_sq = np.sum(x_va_s * x_va_s, axis=1, keepdims=True)  # (N_val, 1)
    dists_sq = va_sq + tr_sq[None, :] - 2.0 * (x_va_s @ x_tr_s.T)
    nearest_idx = np.argmin(dists_sq, axis=1)
    y_pred = y_tr[nearest_idx]

    accuracy = float(np.mean(y_pred == y_va))

    # Macro-F1 from confusion counts
    f1s = np.zeros(num_classes, dtype=np.float64)
    for cls in range(num_classes):
        tp = int(np.sum((y_va == cls) & (y_pred == cls)))
        fp = int(np.sum((y_va != cls) & (y_pred == cls)))
        fn = int(np.sum((y_va == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s[cls] = (2.0 * tp / denom) if denom > 0 else 0.0
    macro_f1 = float(np.mean(f1s))
    return accuracy, macro_f1, y_pred


# ---------------------------------------------------------------------------
# Controlled Study Runner
# ---------------------------------------------------------------------------


def _extract_split_features(
    raw_images: list[np.ndarray],
    config: PreprocessingConfig,
) -> tuple[np.ndarray, float, float]:
    """Preprocess images and extract fixed handcrafted features, returning timings (ms/img)."""
    n = len(raw_images)
    feats = np.empty((n, 216), dtype=np.float32)
    t_pre = 0.0
    t_feat = 0.0
    for i, img in enumerate(raw_images):
        t0 = time.perf_counter()
        proc = preprocess_image(img, config)
        t1 = time.perf_counter()
        feats[i] = extract_fixed_handcrafted_descriptor(proc)
        t2 = time.perf_counter()
        t_pre += t1 - t0
        t_feat += t2 - t1
    pre_ms = (t_pre / max(n, 1)) * 1000.0
    feat_ms = (t_feat / max(n, 1)) * 1000.0
    return feats, pre_ms, feat_ms


def run_preprocessing_study(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    limit_train: int | None = None,
    limit_val: int | None = None,
) -> tuple[pd.DataFrame, PreprocessingConfig]:
    """Run the full resolution + one-change-at-a-time preprocessing study on TRAIN/VAL.

    Saves:
    - ``results/tables/table_1_1_preprocessing.csv``
    - ``results/tables/selected_preprocessing_config.json``
    - ``data/splits/preprocessing_config.json``
    - ``results/tables/member1_experiment_log.json``
    """
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    splits_path = Path(splits_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    # Load raw TRAIN and VAL images into memory once (avoids repeated disk I/O variance)
    t_load0 = time.perf_counter()
    train_ds = OxfordPetDataset("train", raw_dir=raw_dir, splits_dir=splits_dir)
    val_ds = OxfordPetDataset("val", raw_dir=raw_dir, splits_dir=splits_dir)

    n_train = len(train_ds) if limit_train is None else min(len(train_ds), limit_train)
    n_val = len(val_ds) if limit_val is None else min(len(val_ds), limit_val)

    train_images = [train_ds[i].image for i in range(n_train)]
    train_labels = train_ds.get_labels()[:n_train]
    val_images = [val_ds[i].image for i in range(n_val)]
    val_labels = val_ds.get_labels()[:n_val]
    load_sec = time.perf_counter() - t_load0

    records: list[dict[str, Any]] = []
    configs: list[PreprocessingConfig] = []

    def _run_one(exp_id: str, phase: str, cfg: PreprocessingConfig) -> dict[str, Any]:
        t0 = time.perf_counter()
        x_tr, pre_ms_tr, feat_ms_tr = _extract_split_features(train_images, cfg)
        x_va, pre_ms_va, feat_ms_va = _extract_split_features(val_images, cfg)
        val_acc, val_f1, _ = evaluate_numpy_1nn(x_tr, train_labels, x_va, val_labels)
        elapsed = time.perf_counter() - t0

        total_n = n_train + n_val
        pre_ms = (pre_ms_tr * n_train + pre_ms_va * n_val) / max(total_n, 1)
        feat_ms = (feat_ms_tr * n_train + feat_ms_va * n_val) / max(total_n, 1)

        row = {
            "experiment_id": exp_id,
            "phase": phase,
            "operation": cfg.operation,
            "parameters": json.dumps(cfg.params, sort_keys=True),
            "resolution": f"{cfg.resolution[0]}x{cfg.resolution[1]}" if cfg.resolution else "original",
            "descriptor": DESCRIPTOR_NAME,
            "classifier": CLASSIFIER_NAME,
            "feature_count": int(x_tr.shape[1]),
            "val_accuracy": round(val_acc, 6),
            "val_macro_f1": round(val_f1, 6),
            "preprocess_ms_per_image": round(pre_ms, 4),
            "feature_ms_per_image": round(feat_ms, 4),
            "total_ms_per_image": round(pre_ms + feat_ms, 4),
            "total_elapsed_sec": round(elapsed, 3),
            "is_selected": False,
        }
        records.append(row)
        configs.append(cfg)
        print(
            f"[{exp_id}] {phase:10s} | res={row['resolution']:7s} | op={cfg.operation:17s} "
            f"| params={row['parameters']:42s} | VAL acc={val_acc*100:5.2f}% | F1={val_f1*100:5.2f}% "
            f"| {row['total_ms_per_image']:.2f} ms/img"
        )
        return row

    # Phase 1: Resolution comparison (no filtering/contrast/norm change)
    res_rows = []
    for idx, res in enumerate(SUPPORTED_RESOLUTIONS, start=1):
        cfg = PreprocessingConfig(resolution=res, interpolation="auto", operation="none", params={})
        res_rows.append((res, _run_one(f"R{idx}", "resolution", cfg)))

    # Select baseline resolution strictly by highest VAL accuracy (tie-break: fastest ms/img)
    best_res, _ = max(
        res_rows,
        key=lambda item: (item[1]["val_accuracy"], -item[1]["total_ms_per_image"]),
    )

    # Phase 2: One preprocessing operation at a time at best_res
    op_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("P01", "mean_filter", {"kernel_size": 3, "border_mode": "reflect"}),
        ("P02", "mean_filter", {"kernel_size": 5, "border_mode": "reflect"}),
        ("P03", "gaussian_filter", {"kernel_size": 3, "sigma": 0.8, "border_mode": "reflect"}),
        ("P04", "gaussian_filter", {"kernel_size": 5, "sigma": 1.0, "border_mode": "reflect"}),
        ("P05", "median_filter", {"kernel_size": 3, "border_mode": "reflect"}),
        ("P06", "hist_eq", {"mode": "hsv_v"}),
        ("P07", "hist_eq", {"mode": "per_channel"}),
        ("P08", "contrast_stretch", {"lower_percentile": 2.0, "upper_percentile": 98.0, "mode": "hsv_v"}),
        ("P09", "contrast_stretch", {"lower_percentile": 2.0, "upper_percentile": 98.0, "mode": "per_channel"}),
        ("P10", "minmax_norm", {"per_channel": False}),
        ("P11", "minmax_norm", {"per_channel": True}),
        ("P12", "zscore_norm", {"per_channel": False}),
        ("P13", "zscore_norm", {"per_channel": True}),
    ]
    for exp_id, op_name, params in op_specs:
        cfg = PreprocessingConfig(
            resolution=best_res,
            interpolation="auto",
            operation=op_name,
            params=params,
        )
        _run_one(exp_id, "operation", cfg)

    # Pick overall winning configuration strictly by VAL accuracy (tie-break: faster total_ms_per_image)
    best_idx = max(
        range(len(records)),
        key=lambda i: (records[i]["val_accuracy"], -records[i]["total_ms_per_image"]),
    )
    records[best_idx]["is_selected"] = True
    selected_cfg = configs[best_idx]
    selected_row = records[best_idx]

    df = pd.DataFrame(records)
    csv_path = tables_path / "table_1_1_preprocessing.csv"
    df.to_csv(csv_path, index=False)

    # Persist selected preprocessing config both in results/tables and data/splits
    selected_payload = {
        **selected_cfg.to_dict(),
        "selection_criterion": "Highest 1-NN VAL accuracy (tie-break: lowest ms/image)",
        "selected_experiment_id": selected_row["experiment_id"],
        "val_accuracy": selected_row["val_accuracy"],
        "val_macro_f1": selected_row["val_macro_f1"],
        "descriptor": DESCRIPTOR_NAME,
        "classifier": CLASSIFIER_NAME,
    }
    for out_json in (
        tables_path / "selected_preprocessing_config.json",
        splits_path / "preprocessing_config.json",
    ):
        out_json.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    # Save experiment reproducibility & cost log
    split_meta = load_split_metadata(splits_dir)
    exp_log = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "member": "Member 1 — Dataset & Preprocessing",
        "milestone": "Milestone 1",
        "split_seed": split_meta["random_seed"],
        "n_train": n_train,
        "n_val": n_val,
        "test_used_for_selection": False,
        "image_load_elapsed_sec": round(load_sec, 3),
        "baseline_resolution_selected": list(best_res),
        "selected_configuration": selected_payload,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        },
        "total_experiments": len(records),
    }
    (tables_path / "member1_experiment_log.json").write_text(
        json.dumps(exp_log, indent=2), encoding="utf-8"
    )

    # Generate visual figures
    generate_all_member1_figures(
        results_df=df,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        figures_dir=figures_path,
        best_res=best_res,
    )

    return df, selected_cfg


# ---------------------------------------------------------------------------
# Required Figures Generation
# ---------------------------------------------------------------------------


def generate_all_member1_figures(
    results_df: pd.DataFrame,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    best_res: tuple[int, int] = (128, 128),
) -> list[Path]:
    """Generate all required Milestone 1 Member 1 figures under ``results/figures/``."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    train_ds = OxfordPetDataset("train", raw_dir=raw_dir, splits_dir=splits_dir, include_mask=True)
    split_meta = load_split_metadata(splits_dir)

    # 1. Dataset exploration: diverse cat & dog samples with trimap masks
    sample_indices = []
    seen_breeds: set[str] = set()
    # Pick 3 cats and 3 dogs from different breeds
    for target_species in ("cat", "dog"):
        picked = 0
        for i in range(len(train_ds.manifest)):
            row = train_ds.manifest.iloc[i]
            if row["species"] == target_species and row["breed_name"] not in seen_breeds:
                seen_breeds.add(str(row["breed_name"]))
                sample_indices.append(i)
                picked += 1
                if picked == 3:
                    break

    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    trimap_cmap = matplotlib.colors.ListedColormap(["#2ca02c", "#1f2937", "#f59e0b"])
    for col, idx in enumerate(sample_indices):
        rec = train_ds[idx]
        axes[0, col].imshow(rec.image)
        axes[0, col].set_title(f"{rec.image_id}\n({rec.species}, y={rec.label})", fontsize=8)
        axes[0, col].axis("off")

        axes[1, col].imshow(rec.trimap_mask, cmap=trimap_cmap, vmin=0, vmax=2)
        axes[1, col].set_title(f"Trimap {rec.mask_path.name}\n{rec.trimap_mask.shape}", fontsize=8)
        axes[1, col].axis("off")
    fig.suptitle(
        "Oxford-IIIT Pet Samples & Aligned Trimap Masks (Green=0:Pet, Dark=1:Background, Amber=2:Border)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    p1 = out_dir / "fig_01_dataset_samples_trimaps.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Split class distribution across all 37 breeds
    per_breed = split_meta["per_breed_counts"]
    breeds = list(per_breed.keys())
    tr_counts = [per_breed[b]["train"] for b in breeds]
    va_counts = [per_breed[b]["val"] for b in breeds]
    te_counts = [per_breed[b]["test"] for b in breeds]

    fig, ax = plt.subplots(figsize=(15, 5))
    x = np.arange(len(breeds))
    ax.bar(x, tr_counts, label=f"TRAIN ({sum(tr_counts)})", color="#2563eb")
    ax.bar(x, va_counts, bottom=tr_counts, label=f"VAL ({sum(va_counts)})", color="#10b981")
    ax.bar(
        x,
        te_counts,
        bottom=np.array(tr_counts) + np.array(va_counts),
        label=f"TEST ({sum(te_counts)})",
        color="#f59e0b",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(breeds, rotation=75, ha="right", fontsize=7.5)
    ax.set_ylabel("Number of Images")
    ax.set_title("Oxford-IIIT Pet Stratified TRAIN / VAL and Official TEST Counts Across 37 Breeds")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    p2 = out_dir / "fig_02_split_class_distribution.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Synthetic impulse/step verification figure for spatial filters (Step 4)
    rng = np.random.default_rng(42)
    synth = np.zeros((48, 48), dtype=np.uint8)
    synth[:, 24:] = 180
    salt_mask = rng.random(synth.shape) < 0.04
    pepper_mask = rng.random(synth.shape) < 0.04
    noisy = synth.copy()
    noisy[salt_mask] = 255
    noisy[pepper_mask] = 0

    synth_panels = [
        ("Clean Step Edge", synth),
        ("Impulse Noise (Salt & Pepper)", noisy),
        ("Mean Filter (3x3)", mean_filter(noisy, kernel_size=3)),
        ("Gaussian Filter (5x5, s=1.0)", gaussian_filter(noisy, kernel_size=5, sigma=1.0)),
        ("Median Filter (3x3)", median_filter(noisy, kernel_size=3)),
    ]
    fig, axes = plt.subplots(1, len(synth_panels), figsize=(15, 3.2))
    for ax, (title, im) in zip(axes, synth_panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("From-Scratch Spatial Filtering Verification on Synthetic Step + Impulse Noise", fontsize=11, fontweight="bold")
    plt.tight_layout()
    p3 = out_dir / "fig_03_synthetic_filter_verification.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Before & After images and histograms for every preprocessing operation (Required figure!)
    demo_rec = train_ds[sample_indices[0]]
    base_img = preprocess_image(
        demo_rec.image, PreprocessingConfig(resolution=best_res, operation="none")
    )
    ops_to_show = [
        ("Original (Resized)", base_img),
        ("Mean Filter (3x3)", preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="mean_filter", params={"kernel_size": 3}))),
        ("Gaussian (5x5, s=1.0)", preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="gaussian_filter", params={"kernel_size": 5, "sigma": 1.0}))),
        ("Median Filter (3x3)", preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="median_filter", params={"kernel_size": 3}))),
        ("Hist Eq (HSV-V)", preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="hist_eq", params={"mode": "hsv_v"}))),
        ("Contrast Stretch (2-98%)", preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="contrast_stretch", params={"lower_percentile": 2.0, "upper_percentile": 98.0, "mode": "hsv_v"}))),
        ("Min-Max Norm", normalized_to_uint8(preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="minmax_norm", params={"per_channel": False})), method="minmax")),
        ("Z-Score Norm (±3σ)", normalized_to_uint8(preprocess_image(demo_rec.image, PreprocessingConfig(best_res, operation="zscore_norm", params={"per_channel": False})), method="zscore")),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    colors = ("#ef4444", "#22c55e", "#3b82f6")
    for idx, (label, img_u8) in enumerate(ops_to_show):
        row_img = (idx // 4) * 2
        col = idx % 4
        ax_im = axes[row_img, col]
        ax_hist = axes[row_img + 1, col]

        ax_im.imshow(img_u8)
        ax_im.set_title(label, fontsize=10, fontweight="bold")
        ax_im.axis("off")

        for c, col_hex in enumerate(colors):
            counts, _ = compute_histogram(img_u8[:, :, c], num_bins=64, value_range=(0.0, 255.0))
            centers = np.linspace(0, 255, 64)
            ax_hist.plot(centers, counts, color=col_hex, linewidth=1.2, alpha=0.85)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Intensity", fontsize=8)
        ax_hist.set_ylabel("Pixels", fontsize=8)
        ax_hist.tick_params(labelsize=7)
        ax_hist.grid(alpha=0.25)

    fig.suptitle(
        f"Before & After Preprocessing Examples and RGB Histograms ({demo_rec.image_id} @ {best_res[0]}x{best_res[1]})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    p4 = out_dir / "fig_04_preprocessing_before_after_histograms.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 4b. Low-contrast and constant-image edge-case verification for histogram methods (Step 5)
    low_gray = np.clip(
        (cv2.cvtColor(base_img, cv2.COLOR_RGB2GRAY).astype(np.float32) * 0.25 + 95.0),
        0,
        255,
    ).astype(np.uint8)
    const_gray = np.full_like(low_gray, 128)
    edge_panels = [
        ("Low-Contrast Original", low_gray),
        ("Low-Contrast + Hist Eq", histogram_equalization(low_gray)),
        ("Low-Contrast + Stretch (2-98%)", contrast_stretching(low_gray, 2.0, 98.0)),
        ("Constant (128) Original", const_gray),
        ("Constant + Hist Eq (Safe)", histogram_equalization(const_gray)),
        ("Constant + Stretch (Safe)", contrast_stretching(const_gray, 2.0, 98.0)),
    ]
    fig, axes = plt.subplots(2, 6, figsize=(18, 5.5))
    for col, (title, im_g) in enumerate(edge_panels):
        axes[0, col].imshow(im_g, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(title, fontsize=8.5, fontweight="bold")
        axes[0, col].axis("off")

        counts, _ = compute_histogram(im_g, num_bins=64, value_range=(0.0, 255.0))
        axes[1, col].bar(np.linspace(0, 255, 64), counts, width=3.8, color="#334155")
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("Intensity", fontsize=8)
        axes[1, col].tick_params(labelsize=7)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("Pixel Count", fontsize=8)
    fig.suptitle(
        "Step 5 Edge-Case Verification: Low-Contrast Expansion & Constant-Image Divide-by-Zero Safety",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    p4b = out_dir / "fig_04b_histogram_edge_cases.png"
    fig.savefig(p4b, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4b)

    # 5. 1-NN VAL Accuracy for each preprocessing change (Required figure!)
    labels = []
    for row in results_df.itertuples(index=False):
        if row.phase == "resolution":
            labels.append(f"{row.experiment_id}: none ({row.resolution})")
        else:
            params_dict = json.loads(row.parameters)
            short_p = ", ".join(f"{k}={v}" for k, v in params_dict.items() if k != "border_mode")
            labels.append(f"{row.experiment_id}: {row.operation}({short_p})")

    accs = results_df["val_accuracy"].to_numpy() * 100.0
    bar_colors = [
        "#10b981" if sel else ("#2563eb" if ph == "resolution" else "#64748b")
        for sel, ph in zip(results_df["is_selected"], results_df["phase"])
    ]

    fig, ax = plt.subplots(figsize=(13, 6.5))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, accs, color=bar_colors, edgecolor="#1e293b", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("1-NN Validation Accuracy (%)")
    ax.set_title(
        "Milestone 1 — Table 1.1: 1-NN VAL Accuracy Across Resolutions and Single Preprocessing Changes\n"
        "(Blue = Resolution Baseline, Gray = Single Preprocessing Operation, Green = Selected Best)"
    )
    ax.grid(axis="x", alpha=0.3)
    for bar, acc, ms in zip(bars, accs, results_df["total_ms_per_image"]):
        ax.text(
            bar.get_width() + 0.25,
            bar.get_y() + bar.get_height() / 2.0,
            f"{acc:.2f}% ({ms:.2f} ms/img)",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, max(accs) * 1.22 + 2.0)
    plt.tight_layout()
    p5 = out_dir / "fig_05_preprocessing_val_accuracy.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    return saved


def main() -> None:
    df, cfg = run_preprocessing_study()
    print("\n=== Selected Final Preprocessing Configuration (by VAL accuracy) ===")
    print(json.dumps(cfg.to_dict(), indent=2))
    print(f"\nSaved Table 1.1 ({len(df)} experiments) to {DEFAULT_TABLES_DIR / 'table_1_1_preprocessing.csv'}")


if __name__ == "__main__":
    main()
