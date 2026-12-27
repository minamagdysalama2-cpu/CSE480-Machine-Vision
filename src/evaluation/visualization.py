"""Publication-grade visualization utilities for Milestone 2 classification & tuning.

Member 4 — Shared evaluation figures (`src/evaluation/visualization.py`):
- Architecture block diagram (ConvNeXt-Tiny)
- Training & validation loss / accuracy / macro-F1 curves
- 37-breed normalized confusion matrix heatmap
- Sample TEST predictions next to ground truth (correct & misclassified)
- VAL accuracy vs. each tuned hyperparameter (required Milestone 2 figure)
- Accuracy vs. cost comparison across Milestone 1 and Milestone 2
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot_convnext_architecture_diagram(
    model_summary: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render an annotated block diagram of ConvNeXt-Tiny with tensor shapes & param breakdown."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    frozen_set = set(model_summary.get("frozen_layers", []))
    total_m = model_summary.get("total_params", 0) / 1e6
    trainable_m = model_summary.get("trainable_params", 0) / 1e6
    frozen_m = model_summary.get("frozen_params", 0) / 1e6
    size_mb = model_summary.get("estimated_fp32_size_mb", 0.0)
    dropout = model_summary.get("dropout", 0.2)

    blocks = [
        ("Input RGB\nImage", "[B, 3, 224, 224]", "input", "ImageNet Norm"),
        ("Stem\n4x4 Conv s=4 + LN", "[B, 96, 56, 56]", "stem", "Patchify"),
        ("Stage 1\n3x CNBlock (7x7 DW)", "[B, 96, 56, 56]", "stage1", "Stride 4"),
        ("Stage 2\nDS + 3x CNBlock", "[B, 192, 28, 28]", "stage2", "Stride 8"),
        ("Stage 3\nDS + 9x CNBlock", "[B, 384, 14, 14]", "stage3", "Stride 16"),
        ("Stage 4\nDS + 3x CNBlock", "[B, 768, 7, 7]", "stage4", "Stride 32"),
        ("GAP + LN\nFlatten", "[B, 768]", "pool", "Pretrained LN"),
        (f"New 37-Breed Head\nDrop({dropout}) -> FC", "[B, 37]", "head", "37 Logits"),
    ]

    fig, ax = plt.subplots(figsize=(16, 4.6), dpi=180)
    ax.set_xlim(0, len(blocks) * 2.15 + 0.3)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    palette = {
        "input": ("#E8EEF5", "#355C7D"),
        "frozen": ("#D9E2EC", "#486581"),
        "finetuned": ("#D3F9D8", "#2B8A3E"),
        "pool": ("#FFF3BF", "#E67700"),
        "head": ("#FFE3E3", "#C92A2A"),
    }

    x_pos = 0.25
    box_w = 1.75
    box_h = 1.95
    y_bot = 1.25

    for idx, (label, shape_txt, key, note) in enumerate(blocks):
        if key in ("input", "pool", "head"):
            face, edge = palette[key]
            status_tag = (
                "Input" if key == "input" else ("Pooling" if key == "pool" else "New Head")
            )
        elif key in frozen_set:
            face, edge = palette["frozen"]
            status_tag = "Frozen"
        else:
            face, edge = palette["finetuned"]
            status_tag = "Fine-Tuned"

        rect = mpatches.FancyBboxPatch(
            (x_pos, y_bot),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=face,
            edgecolor=edge,
            linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(
            x_pos + box_w / 2,
            y_bot + box_h * 0.72,
            label,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#102A43",
        )
        ax.text(
            x_pos + box_w / 2,
            y_bot + box_h * 0.32,
            shape_txt,
            ha="center",
            va="center",
            fontsize=8.0,
            family="monospace",
            color="#243B53",
        )
        ax.text(
            x_pos + box_w / 2,
            y_bot + box_h * 0.11,
            f"{note} | {status_tag}",
            ha="center",
            va="center",
            fontsize=7.2,
            color=edge,
            fontweight="bold",
        )

        if idx < len(blocks) - 1:
            ax.annotate(
                "",
                xy=(x_pos + box_w + 0.33, y_bot + box_h / 2),
                xytext=(x_pos + box_w + 0.04, y_bot + box_h / 2),
                arrowprops={"arrowstyle": "->", "color": "#486581", "lw": 1.8},
            )
        x_pos += 2.15

    ax.text(
        (len(blocks) * 2.15 + 0.3) / 2,
        3.80,
        "Classifier 3 Architecture: ImageNet-Pretrained ConvNeXt-Tiny (37 Oxford-IIIT Pet Breeds)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#102A43",
    )
    ax.text(
        (len(blocks) * 2.15 + 0.3) / 2,
        0.55,
        (
            f"Weights: {model_summary.get('pretrained_weights', 'ConvNeXt_Tiny_Weights.IMAGENET1K_V1')}  |  "
            f"Total Params: {total_m:.2f}M ({size_mb:.1f} MB FP32)  |  "
            f"Trainable: {trainable_m:.2f}M  |  Frozen: {frozen_m:.2f}M  |  "
            f"freeze_stages={model_summary.get('freeze_stages', 0)}"
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color="#334E68",
    )

    legend_handles = [
        mpatches.Patch(facecolor=palette["frozen"][0], edgecolor=palette["frozen"][1], label="Frozen Pretrained"),
        mpatches.Patch(facecolor=palette["finetuned"][0], edgecolor=palette["finetuned"][1], label="Fine-Tuned Pretrained"),
        mpatches.Patch(facecolor=palette["head"][0], edgecolor=palette["head"][1], label="New 37-Class Head"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=8.8,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(
    history_records: Sequence[dict[str, Any]],
    title: str,
    output_path: str | Path,
    best_epoch: int | None = None,
) -> Path:
    """Plot TRAIN/VAL loss and VAL accuracy/macro-F1 learning curves."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    epochs = [int(r["epoch"]) for r in history_records]
    train_loss = [float(r["train_loss"]) for r in history_records]
    val_loss = [float(r["val_loss"]) for r in history_records]
    train_acc = [float(r["train_accuracy"]) * 100.0 for r in history_records]
    val_acc = [float(r["val_accuracy"]) * 100.0 for r in history_records]
    val_f1 = [float(r.get("val_macro_f1", r["val_accuracy"])) * 100.0 for r in history_records]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)

    ax = axes[0]
    ax.plot(epochs, train_loss, marker="o", lw=2.0, label="TRAIN Loss", color="#1D4ED8")
    ax.plot(epochs, val_loss, marker="s", lw=2.0, label="VAL Loss", color="#DC2626")
    if best_epoch is not None:
        ax.axvline(best_epoch, ls="--", lw=1.4, color="#15803D", label=f"Best Epoch ({best_epoch})")
    ax.set_title("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    ax = axes[1]
    ax.plot(epochs, train_acc, marker="o", lw=2.0, label="TRAIN Accuracy", color="#1D4ED8")
    ax.plot(epochs, val_acc, marker="s", lw=2.0, label="VAL Accuracy", color="#DC2626")
    ax.plot(epochs, val_f1, marker="^", lw=1.8, ls="--", label="VAL Macro-F1", color="#7C3AED")
    if best_epoch is not None:
        ax.axvline(best_epoch, ls="--", lw=1.4, color="#15803D", label=f"Best Epoch ({best_epoch})")
    ax.set_title("Accuracy & Macro-F1 (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="lower right")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str,
    output_path: str | Path,
    normalize: bool = True,
) -> Path:
    """Plot a 37-class confusion matrix heatmap (row-normalized by default)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mat = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        display = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0) * 100.0
        cbar_label = "Row-Normalized Recall (%)"
        vmax = 100.0
    else:
        display = mat
        cbar_label = "Image Count"
        vmax = float(display.max()) if display.size else 1.0

    fig, ax = plt.subplots(figsize=(13.5, 11.5), dpi=180)
    im = ax.imshow(display, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label(cbar_label, fontsize=10)

    n = len(class_names)
    short_names = [name.replace("_", " ") for name in class_names]
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(short_names, rotation=90, fontsize=7.2)
    ax.set_yticklabels(short_names, fontsize=7.2)
    ax.set_xlabel("Predicted Breed", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Breed", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)

    # Annotate diagonal values (recall % or count) for readability
    for i in range(n):
        val = display[i, i]
        txt = f"{val:.0f}" if normalize else f"{int(val)}"
        color = "white" if val > vmax * 0.55 else "#102A43"
        ax.text(i, i, txt, ha="center", va="center", fontsize=5.8, color=color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_predictions_vs_ground_truth(
    image_paths: Sequence[str | Path],
    image_ids: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float],
    class_names: Sequence[str],
    title: str,
    output_path: str | Path,
    num_correct: int = 6,
    num_incorrect: int = 6,
) -> Path:
    """Plot a grid of correct and misclassified TEST examples next to ground-truth labels."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    confs = np.asarray(confidences, dtype=np.float64)

    correct_idx = np.where(yt == yp)[0]
    wrong_idx = np.where(yt != yp)[0]

    # Pick evenly spaced high-confidence correct predictions and highest-confidence mistakes
    sel_correct: list[int] = []
    if len(correct_idx) > 0:
        order = correct_idx[np.argsort(-confs[correct_idx])]
        stride = max(1, len(order) // max(num_correct, 1))
        sel_correct = [int(i) for i in order[::stride][:num_correct]]

    sel_wrong: list[int] = []
    if len(wrong_idx) > 0:
        order = wrong_idx[np.argsort(-confs[wrong_idx])]
        sel_wrong = [int(i) for i in order[:num_incorrect]]

    selected = sel_correct + sel_wrong
    if not selected:
        raise ValueError("No prediction samples available to plot.")

    ncols = min(6, max(len(sel_correct), len(sel_wrong), 1))
    nrows = math.ceil(len(selected) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.4 * nrows), dpi=160)
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)

    for ax_idx, ax in enumerate(axes_arr.flat):
        if ax_idx >= len(selected):
            ax.axis("off")
            continue
        i = selected[ax_idx]
        with Image.open(image_paths[i]) as img:
            rgb = np.asarray(img.convert("RGB"))
        ax.imshow(rgb)
        ax.set_xticks([])
        ax.set_yticks([])

        is_ok = int(yt[i]) == int(yp[i])
        border_color = "#15803D" if is_ok else "#DC2626"
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.5)

        true_name = class_names[int(yt[i])].replace("_", " ")
        pred_name = class_names[int(yp[i])].replace("_", " ")
        tag = "CORRECT" if is_ok else "WRONG"
        ax.set_title(
            f"[{tag}] {image_ids[i]}\nGT: {true_name}\nPred: {pred_name} ({confs[i]*100:.1f}%)",
            fontsize=7.8,
            color=border_color,
            fontweight="bold",
            pad=4,
        )

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_val_vs_hyperparameters(
    trial_records: Sequence[dict[str, Any]],
    hp_specs: Sequence[tuple[str, str, str]],
    output_path: str | Path,
    best_trial_id: str | None = None,
    title: str = "Random Search: VAL Accuracy & Macro-F1 vs. Each Tuned Hyperparameter",
) -> Path:
    """Plot VAL accuracy (and macro-F1) against each tuned hyperparameter across all trials.

    Parameters
    ----------
    trial_records:
        Sequence of trial dictionaries with ``status == 'completed'`` (failed trials skipped cleanly).
    hp_specs:
        List of ``(column_name, display_label, scale_type)`` where ``scale_type`` is one of
        ``"log"``, ``"linear"``, or ``"categorical"``.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    valid = [r for r in trial_records if str(r.get("status", "completed")) == "completed"]
    if not valid:
        raise ValueError("No completed random-search trials available to plot.")

    n_hp = len(hp_specs)
    ncols = min(3, n_hp)
    nrows = math.ceil(n_hp / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), dpi=180)
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)

    val_accs = np.array([float(r["val_accuracy"]) * 100.0 for r in valid], dtype=np.float64)
    val_f1s = np.array(
        [float(r.get("val_macro_f1", r["val_accuracy"])) * 100.0 for r in valid],
        dtype=np.float64,
    )
    is_best = np.array([str(r.get("trial_id")) == str(best_trial_id) for r in valid], dtype=bool)
    if not is_best.any():
        is_best[int(np.argmax(val_f1s))] = True

    y_min = max(0.0, float(min(val_accs.min(), val_f1s.min())) - 1.5)
    y_max = min(100.5, float(max(val_accs.max(), val_f1s.max())) + 1.0)

    for idx, ax in enumerate(axes_arr.flat):
        if idx >= n_hp:
            ax.axis("off")
            continue
        col, label, scale = hp_specs[idx]
        raw_vals = [r[col] for r in valid]

        if scale == "categorical":
            # Preserve logical order if strings or sorted numeric values
            unique_vals = list(dict.fromkeys(raw_vals))
            if all(isinstance(v, (int, float)) for v in unique_vals):
                unique_vals = sorted(unique_vals)
            elif set(unique_vals).issubset({"light", "medium", "strong", "default"}):
                order_map = {"light": 0, "default": 1, "medium": 1, "strong": 2}
                unique_vals = sorted(unique_vals, key=lambda v: order_map.get(str(v), 99))

            x_map = {v: i for i, v in enumerate(unique_vals)}
            xs = np.array([x_map[v] for v in raw_vals], dtype=np.float64)
            # Slight deterministic jitter so overlapping points are visible
            rng = np.random.default_rng(100 + idx)
            jitter = rng.uniform(-0.12, 0.12, size=len(xs))
            ax.scatter(
                xs[~is_best] + jitter[~is_best],
                val_accs[~is_best],
                s=52,
                alpha=0.80,
                color="#2563EB",
                edgecolors="white",
                linewidths=0.6,
                label="VAL Acc",
            )
            ax.scatter(
                xs[is_best],
                val_accs[is_best],
                s=130,
                marker="*",
                color="#DC2626",
                edgecolors="#111827",
                linewidths=0.8,
                zorder=5,
                label="Best Trial",
            )
            # Plot category mean bar
            for v, xi in x_map.items():
                mask = np.array([rv == v for rv in raw_vals])
                mean_acc = float(val_accs[mask].mean())
                ax.hlines(mean_acc, xi - 0.25, xi + 0.25, colors="#0F766E", lw=2.2, label="Mean" if xi == 0 else None)
            ax.set_xticks(range(len(unique_vals)))
            ax.set_xticklabels([str(v) for v in unique_vals], fontsize=9)
        else:
            xs = np.array([float(v) for v in raw_vals], dtype=np.float64)
            ax.scatter(
                xs[~is_best],
                val_accs[~is_best],
                s=52,
                alpha=0.80,
                color="#2563EB",
                edgecolors="white",
                linewidths=0.6,
                label="VAL Acc",
            )
            ax.scatter(
                xs[is_best],
                val_accs[is_best],
                s=130,
                marker="*",
                color="#DC2626",
                edgecolors="#111827",
                linewidths=0.8,
                zorder=5,
                label="Best Trial",
            )
            if scale == "log":
                ax.set_xscale("log")

        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("VAL Accuracy (%)", fontsize=9)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc="lower right", frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_accuracy_vs_cost(
    cost_records: Sequence[dict[str, Any]],
    output_path: str | Path,
    title: str = "Accuracy vs. Computational Cost Across Milestones 1 & 2",
) -> Path:
    """Plot TEST accuracy vs. inference latency (ms/img) and vs. model size (MB)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    milestone_colors = {
        "Milestone 1": "#2563EB",
        "Milestone 2 (Initial)": "#D97706",
        "Milestone 2 (Tuned)": "#DC2626",
    }
    milestone_markers = {
        "Milestone 1": "o",
        "Milestone 2 (Initial)": "s",
        "Milestone 2 (Tuned)": "*",
    }

    for ax, x_key, x_label in [
        (axes[0], "inference_ms_per_image", "Inference / Prediction Latency (ms / image, log scale)"),
        (axes[1], "model_or_matrix_size_mb", "Model / Matrix Memory Footprint (MB, log scale)"),
    ]:
        plotted_groups: set[str] = set()
        for rec in cost_records:
            x_val = float(rec.get(x_key, 0.0))
            y_val = float(rec.get("test_accuracy", 0.0)) * 100.0
            if x_val <= 0:
                continue
            grp = str(rec.get("group", "Milestone 1"))
            color = milestone_colors.get(grp, "#475569")
            marker = milestone_markers.get(grp, "o")
            size = 170 if marker == "*" else 85
            lbl = grp if grp not in plotted_groups else None
            plotted_groups.add(grp)
            ax.scatter(x_val, y_val, s=size, color=color, marker=marker, edgecolors="#111827", linewidths=0.7, label=lbl, zorder=4)
            ax.annotate(
                str(rec["label"]),
                xy=(x_val, y_val),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.6,
                color="#1E293B",
            )
        ax.set_xscale("log")
        ax.set_xlabel(x_label, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("TEST Accuracy (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 102)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
