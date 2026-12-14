"""End-to-end Milestone 1 experiments for Member 4 (mRMR, 1-NN/K-NN, Cost, Figures).

Protocol strictly enforced:
- All scalers, mRMR selectors, and K-NN references are fitted on TRAIN only.
- K, distance metric, and mRMR k* are selected strictly on VAL.
- TEST is evaluated ONCE per frozen configuration when `--run-test` is passed.
- Generates Tables 1.2, 1.3, 1.4, 1.5, confusion matrices, audit JSON, and Figures 09-11a.

CLI usage:
    python -m src.classifiers.experiments --run-test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classifiers.knn import KNNClassifier, predict_from_distances
from src.evaluation.classification_metrics import compute_classification_metrics
from src.selection.feature_selection import (
    fit_mrmr_on_train,
    get_mrmr_package_info,
    load_feature_dictionary,
    select_columns,
)

NUM_CLASSES = 37
K_GRID: tuple[int, ...] = (3, 5, 9, 15)
COST_K_VALUES: tuple[int, ...] = (1, 3, 5, 9, 15)
DISTANCE_METRICS: tuple[str, ...] = ("euclidean", "cosine")
MRMR_K_CANDIDATES: tuple[int, ...] = (20, 50, 100)

# Exact 0-based slices inside features/combined/*_all_features.npy (2,968 dims)
FEATURE_SET_SLICES: list[tuple[str, int, int]] = [
    ("color", 0, 108),
    ("lbp", 108, 278),
    ("glcm", 278, 318),
    ("hog", 318, 2082),
    ("pooled_hog", 2082, 2100),
    ("all_handcrafted", 0, 2100),
    ("bovw", 2100, 2200),
    ("backbone", 2200, 2968),
    ("ALL", 0, 2968),
]


def get_hardware_summary() -> dict[str, Any]:
    """Collect reproducible hardware and software metadata for Table 1.5."""
    cpu_model = platform.processor() or "unknown"
    if (not cpu_model or cpu_model == "x86_64") and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if "model name" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break

    ram_gb: float | None = None
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = round(kb / (1024.0 * 1024.0), 2)
                break

    pkg_info = get_mrmr_package_info()
    return {
        "os": platform.platform(),
        "cpu": cpu_model,
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "mrmr_package": f"{pkg_info['package']}=={pkg_info['version']}",
        "short_label": f"{cpu_model} ({os.cpu_count()} vCPUs, {ram_gb} GB RAM)",
    }


def load_upstream_extraction_timings(
    features_root: Path,
    tables_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Read upstream per-image extraction times recorded by Members 2 and 3."""
    timings: dict[str, dict[str, Any]] = {}

    hc_csv = tables_dir / "handcrafted_extraction_timing.csv"
    if hc_csv.is_file():
        df_hc = pd.read_csv(hc_csv)
        # Weighted average across splits (train+val+test) for each descriptor
        for desc, grp in df_hc.groupby("descriptor"):
            total_imgs = float(grp["num_images"].sum())
            weighted_ms = float((grp["ms_per_image"] * grp["num_images"]).sum() / total_imgs)
            timings[str(desc)] = {
                "ms_per_image": weighted_ms,
                "source": str(hc_csv),
                "note": "Member 2 recorded extraction time",
            }
        # hog_block and pooled_hog are computed jointly in extract_hog_components
        if "hog" in timings:
            timings["pooled_hog"] = {
                "ms_per_image": timings["hog"]["ms_per_image"],
                "source": str(hc_csv),
                "note": "Computed jointly with block HOG in extract_hog_components",
            }

    bovw_meta_path = features_root / "bovw" / "bovw_metadata.json"
    if bovw_meta_path.is_file():
        bmeta = json.loads(bovw_meta_path.read_text(encoding="utf-8"))
        # Use split_timings weighted average for per-image histogram encoding, or overall
        split_t = bmeta.get("split_timings", {})
        if split_t:
            total_s = sum(float(v["elapsed_seconds"]) for v in split_t.values())
            ms_img = (total_s / 7349.0) * 1000.0
        else:
            ms_img = float(bmeta.get("seconds_per_image", 0.0)) * 1000.0
        timings["bovw"] = {
            "ms_per_image": ms_img,
            "source": str(bovw_meta_path),
            "note": f"Member 3 SIFT+BoVW encoding (total fit+encode={bmeta.get('elapsed_seconds', 0):.1f}s)",
        }

    vit_total_s = 0.0
    vit_found = False
    for sp in ("train", "val", "test"):
        p = features_root / "transformer" / f"{sp}_metadata.json"
        if p.is_file():
            vmeta = json.loads(p.read_text(encoding="utf-8"))
            vit_total_s += float(vmeta.get("elapsed_seconds", 0.0))
            vit_found = True
    if vit_found:
        timings["backbone"] = {
            "ms_per_image": (vit_total_s / 7349.0) * 1000.0,
            "source": "features/transformer/*_metadata.json",
            "note": "Member 3 frozen ViT-B/16 extraction (batch_size=16)",
        }

    if all(k in timings for k in ("all_handcrafted", "bovw", "backbone")):
        timings["ALL"] = {
            "ms_per_image": (
                timings["all_handcrafted"]["ms_per_image"]
                + timings["bovw"]["ms_per_image"]
                + timings["backbone"]["ms_per_image"]
            ),
            "source": "sum(all_handcrafted + bovw + backbone)",
            "note": "Combined extraction cost across all three methods",
        }

    return timings


def _measure_predict_time_and_peak_mb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_q: np.ndarray,
    k: int,
    metric: str,
    batch_size: int = 256,
) -> tuple[np.ndarray, float, float, float]:
    """Fit on TRAIN, time clean predict(X_q) WITHOUT tracemalloc overhead,
    then measure peak traced Python memory on a separate pass.
    Returns (y_pred, total_seconds, ms_per_image, peak_python_mb).
    """
    clf = KNNClassifier(
        k=k, metric=metric, standardize=True, batch_size=batch_size
    ).fit(X_tr, y_tr)

    # 1) Clean wall-clock timing
    t0 = time.perf_counter()
    y_pred = clf.predict(X_q)
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed * 1000.0) / float(X_q.shape[0])

    # 2) Peak traced memory (separate call so tracemalloc does not distort latency)
    tracemalloc.start()
    _ = clf.predict(X_q[: min(batch_size, X_q.shape[0])])
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)

    return y_pred, elapsed, ms_per_img, peak_mb


def plot_val_accuracy_vs_k_knn(
    df_grid: pd.DataFrame,
    df_1nn: pd.DataFrame,
    df_best: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 09: VAL accuracy vs K (Euclidean & Cosine) across all 9 feature sets."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    axes_flat = axes.ravel()

    title_map = {
        "color": "Color (108-D)",
        "lbp": "Uniform LBP (170-D)",
        "glcm": "GLCM (40-D)",
        "hog": "Block HOG (1,764-D)",
        "pooled_hog": "Pooled HOG (18-D)",
        "all_handcrafted": "All Handcrafted (2,100-D)",
        "bovw": "BoVW SIFT K=100 (100-D)",
        "backbone": "Frozen ViT-B/16 (768-D)",
        "ALL": "ALL Combined (2,968-D)",
    }

    for ax, (fs_name, _, _) in zip(axes_flat, FEATURE_SET_SLICES):
        sub = df_grid[df_grid["feature_set"] == fs_name]
        for metric, style, color in (
            ("euclidean", "-o", "#1f77b4"),
            ("cosine", "-s", "#d62728"),
        ):
            m_sub = sub[sub["metric"] == metric].sort_values("K")
            ax.plot(
                m_sub["K"],
                m_sub["val_accuracy"] * 100.0,
                style,
                color=color,
                linewidth=2.0,
                markersize=6,
                label=metric.capitalize(),
            )

        acc_1nn = float(
            df_1nn.loc[df_1nn["feature_set"] == fs_name, "val_1nn_acc"].iloc[0]
        ) * 100.0
        ax.axhline(
            acc_1nn,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            label=f"1-NN Euc ({acc_1nn:.1f}%)",
        )

        best_row = df_best[df_best["feature_set"] == fs_name].iloc[0]
        ax.scatter(
            [best_row["K"]],
            [best_row["val_accuracy"] * 100.0],
            s=140,
            marker="*",
            color="#2ca02c",
            zorder=5,
            label=f"Best: K={int(best_row['K'])}, {best_row['metric'][:3]}",
        )

        ax.set_title(title_map.get(fs_name, fs_name), fontsize=11, fontweight="bold")
        ax.set_xticks(list(K_GRID))
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="best")

    for ax in axes[-1, :]:
        ax.set_xlabel("K (Number of Nearest Neighbours)", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("VAL Accuracy (%)", fontsize=10)

    fig.suptitle(
        "Milestone 1 — K-NN Validation Accuracy vs. K (Euclidean vs. Cosine Distance)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_val_accuracy_vs_k_mrmr(
    df_mrmr: pd.DataFrame,
    val_acc_all: float,
    val_acc_backbone: float,
    out_path: Path,
) -> None:
    """Figure 10: VAL accuracy vs mRMR k + selected feature family breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ks = df_mrmr["k"].to_numpy()
    val_accs = df_mrmr["val_accuracy"].to_numpy() * 100.0
    val_f1s = df_mrmr["val_macro_f1"].to_numpy() * 100.0

    ax1.plot(ks, val_accs, "-o", color="#1f77b4", linewidth=2.4, markersize=8, label="mRMR VAL Accuracy")
    ax1.plot(ks, val_f1s, "--s", color="#ff7f0e", linewidth=2.0, markersize=7, label="mRMR VAL Macro-F1")
    ax1.axhline(
        val_acc_all * 100.0,
        color="#d62728",
        linestyle=":",
        linewidth=1.8,
        label=f"ALL (2,968-D, K=15 cos): {val_acc_all * 100:.2f}%",
    )
    ax1.axhline(
        val_acc_backbone * 100.0,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"Backbone (768-D, K=9 cos): {val_acc_backbone * 100:.2f}%",
    )

    for k_val, acc_val in zip(ks, val_accs):
        ax1.annotate(
            f"{acc_val:.2f}%",
            (k_val, acc_val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    ax1.set_title("mRMR on ALL (K=15, Cosine): VAL Score vs. k", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Selected Feature Count (k)", fontsize=10)
    ax1.set_ylabel("Validation Score (%)", fontsize=10)
    ax1.set_xticks(ks)
    ax1.set_ylim(75, 96)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Right panel: stacked bar chart of selected features per top-level family
    x_pos = np.arange(len(ks))
    hc_cnt = df_mrmr["selected_handcrafted"].to_numpy()
    bovw_cnt = df_mrmr["selected_bovw"].to_numpy()
    vit_cnt = df_mrmr["selected_transformer"].to_numpy()

    ax2.bar(x_pos, hc_cnt, width=0.5, label="Handcrafted (2,100 avail.)", color="#1f77b4")
    ax2.bar(x_pos, bovw_cnt, width=0.5, bottom=hc_cnt, label="BoVW (100 avail.)", color="#ff7f0e")
    ax2.bar(
        x_pos,
        vit_cnt,
        width=0.5,
        bottom=hc_cnt + bovw_cnt,
        label="Frozen ViT-B/16 (768 avail.)",
        color="#2ca02c",
    )
    for idx_bar, total in enumerate(ks):
        ax2.text(idx_bar, total + 2.0, f"{int(vit_cnt[idx_bar])}/{int(total)} ViT", ha="center", fontsize=9, fontweight="bold")

    ax2.set_title("Selected Features by Method Family (TRAIN-only mRMR)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Selected Feature Count (k)", fontsize=10)
    ax2.set_ylabel("Number of Selected Features", fontsize=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"k={int(k)}" for k in ks])
    ax2.set_ylim(0, max(ks) * 1.15)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Milestone 1 — mRMR Feature Selection on ALL (mrmr-selection FCQ Ratio)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_confusion_matrices(
    cms: dict[str, tuple[np.ndarray, str]],
    breed_names: list[str],
    out_grid_path: Path,
    out_best_path: Path,
) -> None:
    """Figures 11 & 11a: 2x2 overview of TEST confusion matrices + readable full-breed best CM."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    order = ["all_handcrafted", "ALL", "mrmr_k100", "backbone"]
    for ax, key in zip(axes.ravel(), order):
        cm, title = cms[key]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Class ID (0–36)", fontsize=9)
        ax.set_ylabel("True Class ID (0–36)", fontsize=9)
        ticks = np.arange(0, len(breed_names), 5)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Milestone 1 — Row-Normalized TEST Confusion Matrices (37 Oxford-IIIT Pet Breeds)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_grid_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_grid_path, dpi=220)
    plt.close(fig)

    # Standalone detailed confusion matrix for the top Milestone 1 model (backbone)
    cm_best, title_best = cms["backbone"]
    row_sums = np.maximum(cm_best.sum(axis=1, keepdims=True), 1)
    cm_norm = cm_best / row_sums
    fig2, ax2 = plt.subplots(figsize=(15, 13))
    im2 = ax2.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    ax2.set_title(f"Best Milestone 1 Classifier — {title_best}", fontsize=13, fontweight="bold", pad=14)
    ax2.set_xlabel("Predicted Breed", fontsize=11)
    ax2.set_ylabel("True Breed", fontsize=11)
    ax2.set_xticks(np.arange(len(breed_names)))
    ax2.set_yticks(np.arange(len(breed_names)))
    ax2.set_xticklabels(breed_names, rotation=90, fontsize=8)
    ax2.set_yticklabels(breed_names, fontsize=8)
    fig2.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03, label="Recall (Row-Normalized)")
    fig2.tight_layout()
    fig2.savefig(out_best_path, dpi=220)
    plt.close(fig2)


def run_milestone1_experiments(
    features_root: Path = Path("features"),
    splits_root: Path = Path("data/splits"),
    tables_dir: Path = Path("results/tables"),
    figures_dir: Path = Path("results/figures"),
    run_test: bool = False,
    recompute_mrmr: bool = False,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Execute complete Member 4 Milestone 1 pipeline and export tables/figures."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    hw = get_hardware_summary()

    # Load TRAIN and VAL matrices (TEST is only loaded if run_test=True after VAL freeze)
    combined_dir = features_root / "combined"
    X_train_all = np.load(combined_dir / "train_all_features.npy")
    y_train = np.load(combined_dir / "train_labels.npy")
    X_val_all = np.load(combined_dir / "val_all_features.npy")
    y_val = np.load(combined_dir / "val_labels.npy")
    fdict = load_feature_dictionary(combined_dir / "feature_dictionary.json")

    breed_map = json.loads((splits_root / "breed_mapping.json").read_text(encoding="utf-8"))
    breed_names = [breed_map["label_to_breed"][str(i)] for i in range(NUM_CLASSES)]

    # ------------------------------------------------------------------
    # PHASE 1: VAL-ONLY 1-NN Baseline + K-NN Grid Search (Tables 1.2/1.3)
    # ------------------------------------------------------------------
    val_1nn_rows: list[dict[str, Any]] = []
    val_grid_rows: list[dict[str, Any]] = []

    for fs_name, start, end in FEATURE_SET_SLICES:
        X_tr = X_train_all[:, start:end]
        X_va = X_val_all[:, start:end]
        dim = end - start

        clf_euc = KNNClassifier(k=1, metric="euclidean", standardize=True, batch_size=batch_size).fit(X_tr, y_train)
        d_euc = clf_euc.compute_distances(X_va)
        y_va_1nn = predict_from_distances(d_euc, y_train, k=1)
        m_1nn = compute_classification_metrics(y_val, y_va_1nn, num_classes=NUM_CLASSES)
        val_1nn_rows.append(
            {
                "feature_set": fs_name,
                "feature_count": dim,
                "val_1nn_acc": m_1nn["accuracy"],
                "val_1nn_macro_f1": m_1nn["macro_f1"],
            }
        )

        clf_cos = KNNClassifier(k=1, metric="cosine", standardize=True, batch_size=batch_size).fit(X_tr, y_train)
        d_cos = clf_cos.compute_distances(X_va)
        dist_map = {"euclidean": d_euc, "cosine": d_cos}

        for metric in DISTANCE_METRICS:
            D = dist_map[metric]
            for k in K_GRID:
                y_pred = predict_from_distances(D, y_train, k=k)
                m = compute_classification_metrics(y_val, y_pred, num_classes=NUM_CLASSES)
                val_grid_rows.append(
                    {
                        "feature_set": fs_name,
                        "feature_count": dim,
                        "metric": metric,
                        "K": k,
                        "val_accuracy": m["accuracy"],
                        "val_macro_f1": m["macro_f1"],
                    }
                )

    df_1nn_val = pd.DataFrame(val_1nn_rows)
    df_grid_val = pd.DataFrame(val_grid_rows)

    best_by_fs: dict[str, dict[str, Any]] = {}
    best_rows_list: list[pd.Series] = []
    for fs_name, _, _ in FEATURE_SET_SLICES:
        sub = df_grid_val[df_grid_val["feature_set"] == fs_name].sort_values(
            by=["val_accuracy", "val_macro_f1", "K"],
            ascending=[False, False, True],
        )
        top = sub.iloc[0]
        best_rows_list.append(top)
        best_by_fs[fs_name] = {
            "metric": str(top["metric"]),
            "K": int(top["K"]),
            "val_accuracy": float(top["val_accuracy"]),
            "val_macro_f1": float(top["val_macro_f1"]),
        }
    df_best_val = pd.DataFrame(best_rows_list).reset_index(drop=True)

    # ------------------------------------------------------------------
    # PHASE 2: TRAIN-ONLY mRMR on ALL + VAL selection of k* (Table 1.4)
    # ------------------------------------------------------------------
    all_best_k = best_by_fs["ALL"]["K"]
    all_best_metric = best_by_fs["ALL"]["metric"]

    cached_mrmr_path = tables_dir / "m4_mrmr_val_results.json"
    mrmr_runs: dict[str, dict[str, Any]] = {}
    if cached_mrmr_path.is_file() and not recompute_mrmr:
        cached_payload = json.loads(cached_mrmr_path.read_text(encoding="utf-8"))
        mrmr_runs = cached_payload["runs"]
    else:
        for k in MRMR_K_CANDIDATES:
            mrmr_runs[str(k)] = fit_mrmr_on_train(
                X_train=X_train_all,
                y_train=y_train,
                k=k,
                relevance="f",
                redundancy="c",
                denominator="mean",
                feature_dict=fdict,
                n_jobs=-1,
                show_progress=False,
            )

    mrmr_rows: list[dict[str, Any]] = []
    for k in MRMR_K_CANDIDATES:
        rec = mrmr_runs[str(k)]
        sel_idx = rec["selected_indices"]
        X_tr_k = select_columns(X_train_all, sel_idx)
        X_va_k = select_columns(X_val_all, sel_idx)
        clf_k = KNNClassifier(
            k=all_best_k, metric=all_best_metric, standardize=True, batch_size=batch_size
        ).fit(X_tr_k, y_train)
        y_va_k = clf_k.predict(X_va_k)
        m_va = compute_classification_metrics(y_val, y_va_k, num_classes=NUM_CLASSES)

        fam = rec["counts_by_family"]
        mrmr_rows.append(
            {
                "k": int(k),
                "knn_K": all_best_k,
                "knn_metric": all_best_metric,
                "val_accuracy": m_va["accuracy"],
                "val_macro_f1": m_va["macro_f1"],
                "test_accuracy": np.nan,
                "test_macro_f1": np.nan,
                "selection_time_s": float(rec["selection_time_seconds"]),
                "selected_handcrafted": int(fam.get("handcrafted", 0)),
                "selected_bovw": int(fam.get("bovw", 0)),
                "selected_transformer": int(fam.get("transformer", 0)),
                "selected_by_method": json.dumps(rec["counts_by_method"]),
            }
        )

    df_mrmr = pd.DataFrame(mrmr_rows)
    chosen_k_star = int(
        df_mrmr.sort_values(
            by=["val_accuracy", "val_macro_f1", "k"], ascending=[False, False, True]
        ).iloc[0]["k"]
    )
    df_mrmr.insert(1, "selected_on_val", df_mrmr["k"] == chosen_k_star)

    # Generate VAL figures immediately (strictly from VAL results)
    plot_val_accuracy_vs_k_knn(
        df_grid=df_grid_val,
        df_1nn=df_1nn_val,
        df_best=df_best_val,
        out_path=figures_dir / "fig_09_val_accuracy_vs_k_knn.png",
    )
    plot_val_accuracy_vs_k_mrmr(
        df_mrmr=df_mrmr,
        val_acc_all=best_by_fs["ALL"]["val_accuracy"],
        val_acc_backbone=best_by_fs["backbone"]["val_accuracy"],
        out_path=figures_dir / "fig_10_val_accuracy_vs_k_mrmr.png",
    )

    # ------------------------------------------------------------------
    # PHASE 3: FROZEN SINGLE TEST EVALUATION + COST TABLE (Table 1.5)
    # ------------------------------------------------------------------
    if not run_test:
        df_grid_val.to_csv(tables_dir / "table_1_3_knn_grid_val_only.csv", index=False)
        df_mrmr.to_csv(tables_dir / "table_1_4_feature_selection_val_only.csv", index=False)
        return {
            "status": "VAL_ONLY_COMPLETE",
            "chosen_k_star": chosen_k_star,
            "best_by_feature_set": best_by_fs,
        }

    # Load TEST split ONCE now that all VAL selections are frozen
    X_test_all = np.load(combined_dir / "test_all_features.npy")
    y_test = np.load(combined_dir / "test_labels.npy")

    upstream_ext = load_upstream_extraction_timings(features_root, tables_dir)
    table_1_2_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    cm_store: dict[str, np.ndarray] = {}
    cm_plot_bundle: dict[str, tuple[np.ndarray, str]] = {}

    # 3A. Evaluate each of the 9 feature sets ONCE on TEST (1-NN + VAL-chosen K-NN)
    for fs_name, start, end in FEATURE_SET_SLICES:
        X_tr = X_train_all[:, start:end]
        X_va = X_val_all[:, start:end]
        X_te = X_test_all[:, start:end]
        dim = end - start

        # Matrix RAM across TRAIN + VAL + TEST (float32 as stored)
        mat_mb = (X_tr.nbytes + X_va.nbytes + X_te.nbytes) / (1024.0 * 1024.0)

        # 1-NN Euclidean on TEST (once)
        y_te_1nn, t_te_1nn, ms_1nn, peak_1nn_mb = _measure_predict_time_and_peak_mb(
            X_tr, y_train, X_te, k=1, metric="euclidean", batch_size=batch_size
        )
        m_te_1nn = compute_classification_metrics(
            y_test, y_te_1nn, num_classes=NUM_CLASSES, elapsed_seconds=t_te_1nn
        )
        cm_store[f"{fs_name}_1nn_test"] = np.asarray(m_te_1nn["confusion_matrix"], dtype=np.int64)

        # VAL-chosen tuned K-NN on TEST (once)
        chosen = best_by_fs[fs_name]
        y_te_knn, t_te_knn, ms_knn, peak_knn_mb = _measure_predict_time_and_peak_mb(
            X_tr, y_train, X_te, k=chosen["K"], metric=chosen["metric"], batch_size=batch_size
        )
        m_te_knn = compute_classification_metrics(
            y_test, y_te_knn, num_classes=NUM_CLASSES, elapsed_seconds=t_te_knn
        )
        cm_knn = np.asarray(m_te_knn["confusion_matrix"], dtype=np.int64)
        cm_store[f"{fs_name}_knn_test"] = cm_knn

        if fs_name in ("all_handcrafted", "ALL", "backbone"):
            cm_plot_bundle[fs_name] = (
                cm_knn,
                f"{fs_name} (K={chosen['K']}, {chosen['metric']}) — TEST Acc: {m_te_knn['accuracy']*100:.2f}%",
            )

        v1_row = df_1nn_val[df_1nn_val["feature_set"] == fs_name].iloc[0]
        table_1_2_rows.append(
            {
                "feature_set": fs_name,
                "feature_count": dim,
                "val_1nn_acc": float(v1_row["val_1nn_acc"]),
                "val_1nn_macro_f1": float(v1_row["val_1nn_macro_f1"]),
                "test_1nn_acc": m_te_1nn["accuracy"],
                "test_1nn_macro_f1": m_te_1nn["macro_f1"],
                "chosen_metric": chosen["metric"],
                "chosen_K": chosen["K"],
                "val_knn_acc": chosen["val_accuracy"],
                "val_knn_macro_f1": chosen["val_macro_f1"],
                "test_knn_acc": m_te_knn["accuracy"],
                "test_knn_macro_f1": m_te_knn["macro_f1"],
            }
        )

        ext_ms = upstream_ext.get(fs_name, {}).get("ms_per_image", np.nan)
        cost_rows.append(
            {
                "category": "feature_set",
                "item": f"{fs_name} (K={chosen['K']}, {chosen['metric']})",
                "dim": dim,
                "extraction_ms_per_image": ext_ms,
                "matrix_memory_mb": round(mat_mb, 3),
                "selection_time_s": np.nan,
                "prediction_ms_per_image": round(ms_knn, 4),
                "peak_python_memory_mb": round(peak_knn_mb, 3),
                "hardware": hw["short_label"],
            }
        )

    df_table_1_2 = pd.DataFrame(table_1_2_rows)

    # 3B. Table 1.3: full VAL grid + chosen flag + TEST accuracy ONLY on chosen row
    chosen_test_acc_map = {
        r["feature_set"]: (r["chosen_metric"], r["chosen_K"], r["test_knn_acc"])
        for r in table_1_2_rows
    }
    df_table_1_3 = df_grid_val.copy()
    df_table_1_3["is_chosen"] = [
        (row.metric == chosen_test_acc_map[row.feature_set][0])
        and (int(row.K) == int(chosen_test_acc_map[row.feature_set][1]))
        for row in df_table_1_3.itertuples(index=False)
    ]
    df_table_1_3["test_accuracy_once"] = [
        chosen_test_acc_map[row.feature_set][2] if row.is_chosen else np.nan
        for row in df_table_1_3.itertuples(index=False)
    ]

    # 3C. Table 1.4: Evaluate mRMR k in {20, 50, 100} ONCE on TEST with ALL's Table 1.3 K-NN setting
    all_ext_ms = upstream_ext.get("ALL", {}).get("ms_per_image", np.nan)
    for idx_row, row in df_mrmr.iterrows():
        k = int(row["k"])
        sel_idx = mrmr_runs[str(k)]["selected_indices"]
        X_tr_k = select_columns(X_train_all, sel_idx)
        X_va_k = select_columns(X_val_all, sel_idx)
        X_te_k = select_columns(X_test_all, sel_idx)

        y_te_k, t_te_k, ms_k, peak_k_mb = _measure_predict_time_and_peak_mb(
            X_tr_k, y_train, X_te_k, k=all_best_k, metric=all_best_metric, batch_size=batch_size
        )
        m_te_k = compute_classification_metrics(
            y_test, y_te_k, num_classes=NUM_CLASSES, elapsed_seconds=t_te_k
        )
        df_mrmr.at[idx_row, "test_accuracy"] = m_te_k["accuracy"]
        df_mrmr.at[idx_row, "test_macro_f1"] = m_te_k["macro_f1"]

        cm_k = np.asarray(m_te_k["confusion_matrix"], dtype=np.int64)
        cm_store[f"mrmr_k{k}_test"] = cm_k
        if k == chosen_k_star:
            cm_plot_bundle["mrmr_k100"] = (
                cm_k,
                f"mRMR on ALL (k*={k}, K={all_best_k}, {all_best_metric}) — TEST Acc: {m_te_k['accuracy']*100:.2f}%",
            )

        mat_k_mb = (X_tr_k.nbytes + X_va_k.nbytes + X_te_k.nbytes) / (1024.0 * 1024.0)
        cost_rows.append(
            {
                "category": "mrmr",
                "item": f"mRMR on ALL (k={k}, K={all_best_k}, {all_best_metric})",
                "dim": k,
                "extraction_ms_per_image": all_ext_ms,
                "matrix_memory_mb": round(mat_k_mb, 3),
                "selection_time_s": round(float(row["selection_time_s"]), 4),
                "prediction_ms_per_image": round(ms_k, 4),
                "peak_python_memory_mb": round(peak_k_mb, 3),
                "hardware": hw["short_label"],
            }
        )

    # 3D. Table 1.5 K-NN sweep across K in {1, 3, 5, 9, 15} on ALL (2,968-D)
    all_mat_mb = (X_train_all.nbytes + X_val_all.nbytes + X_test_all.nbytes) / (1024.0 * 1024.0)
    for k_cost in COST_K_VALUES:
        metric_cost = "euclidean" if k_cost == 1 else all_best_metric
        _, _, ms_kc, peak_kc_mb = _measure_predict_time_and_peak_mb(
            X_train_all, y_train, X_test_all, k=k_cost, metric=metric_cost, batch_size=batch_size
        )
        cost_rows.append(
            {
                "category": "knn_by_K",
                "item": f"K-NN on ALL (K={k_cost}, {metric_cost})",
                "dim": int(X_train_all.shape[1]),
                "extraction_ms_per_image": all_ext_ms,
                "matrix_memory_mb": round(all_mat_mb, 3),
                "selection_time_s": np.nan,
                "prediction_ms_per_image": round(ms_kc, 4),
                "peak_python_memory_mb": round(peak_kc_mb, 3),
                "hardware": hw["short_label"],
            }
        )

    df_table_1_5 = pd.DataFrame(cost_rows)

    # Save all required tables, confusion matrices, and audit log
    df_table_1_2.to_csv(tables_dir / "table_1_2_feature_sets.csv", index=False)
    df_table_1_3.to_csv(tables_dir / "table_1_3_knn_grid.csv", index=False)
    df_mrmr.to_csv(tables_dir / "table_1_4_feature_selection.csv", index=False)
    df_table_1_5.to_csv(tables_dir / "table_1_5_cost.csv", index=False)
    np.savez_compressed(tables_dir / "member4_confusion_matrices.npz", **cm_store)

    # Plot TEST confusion matrices
    plot_confusion_matrices(
        cms=cm_plot_bundle,
        breed_names=breed_names,
        out_grid_path=figures_dir / "fig_11_confusion_matrices_m1.png",
        out_best_path=figures_dir / "fig_11a_cm_backbone_test.png",
    )

    # Top-5 most confused breed pairs for the best model (backbone) on TEST
    cm_bb = cm_store["backbone_knn_test"].copy()
    np.fill_diagonal(cm_bb, 0)
    flat_top = np.argsort(cm_bb.ravel())[::-1][:5]
    top_confusions = []
    for idx_flat in flat_top:
        r_i, c_i = divmod(int(idx_flat), NUM_CLASSES)
        top_confusions.append(
            {
                "true_breed": breed_names[r_i],
                "predicted_breed": breed_names[c_i],
                "count": int(cm_bb[r_i, c_i]),
            }
        )

    audit_log = {
        "member": "Member 4 (Roger)",
        "milestone": "Milestone 1",
        "protocol": {
            "standardization": "TRAIN-only z-score (TrainStandardizer, float64, ddof=0)",
            "knn_implementation": "From-scratch NumPy only (vectorized GEMM, batched, stable sort, nearest-neighbour tie-break)",
            "mrmr": {
                **get_mrmr_package_info(),
                "relevance": "ANOVA F-statistic (relevance='f')",
                "redundancy": "mean absolute Pearson correlation (redundancy='c')",
                "formulation": "ratio (FCQ: relevance / mean_redundancy)",
                "fitted_on": "TRAIN only",
                "chosen_k_star_on_val": chosen_k_star,
            },
            "test_policy": "Evaluated ONCE per VAL-frozen configuration; zero post-TEST tuning.",
        },
        "hardware": hw,
        "upstream_extraction_timings": upstream_ext,
        "best_by_feature_set_val": best_by_fs,
        "top_5_confused_pairs_backbone_test": top_confusions,
        "outputs": {
            "table_1_2": str(tables_dir / "table_1_2_feature_sets.csv"),
            "table_1_3": str(tables_dir / "table_1_3_knn_grid.csv"),
            "table_1_4": str(tables_dir / "table_1_4_feature_selection.csv"),
            "table_1_5": str(tables_dir / "table_1_5_cost.csv"),
            "confusion_matrices": str(tables_dir / "member4_confusion_matrices.npz"),
            "figures": [
                str(figures_dir / "fig_09_val_accuracy_vs_k_knn.png"),
                str(figures_dir / "fig_10_val_accuracy_vs_k_mrmr.png"),
                str(figures_dir / "fig_11_confusion_matrices_m1.png"),
                str(figures_dir / "fig_11a_cm_backbone_test.png"),
            ],
        },
    }
    (tables_dir / "member4_m1_experiment_log.json").write_text(
        json.dumps(audit_log, indent=2), encoding="utf-8"
    )
    return audit_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Member 4 Milestone 1 experiments.")
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="Evaluate frozen VAL-selected settings ONCE on TEST and export all final tables/figures.",
    )
    parser.add_argument(
        "--recompute-mrmr",
        action="store_true",
        help="Recompute mRMR from scratch instead of reusing results/tables/m4_mrmr_val_results.json.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    log = run_milestone1_experiments(
        run_test=args.run_test,
        recompute_mrmr=args.recompute_mrmr,
        batch_size=args.batch_size,
    )
    print("Finished Member 4 M1 experiments.")
    if args.run_test:
        print("\n=== TABLE 1.2 (FEATURE SETS: VAL & SINGLE TEST) ===")
        print(pd.read_csv("results/tables/table_1_2_feature_sets.csv").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\n=== TABLE 1.4 (mRMR ON ALL: VAL & SINGLE TEST) ===")
        df14 = pd.read_csv("results/tables/table_1_4_feature_selection.csv")
        print(df14.drop(columns=["selected_by_method"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\n=== TABLE 1.5 (COST) ===")
        print(pd.read_csv("results/tables/table_1_5_cost.csv").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\n=== TOP 5 CONFUSED BREED PAIRS (BACKBONE TEST) ===")
        for item in log["top_5_confused_pairs_backbone_test"]:
            print(f"  True: {item['true_breed']:28s} -> Pred: {item['predicted_breed']:28s} ({item['count']} imgs)")


if __name__ == "__main__":
    main()
    
