"""Publication-quality visualization utilities for Member 5 instance segmentation,
semantic-vs-instance TEST comparison, and cross-milestone accuracy-vs-cost analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.segmentation.instance.dataset import (
    DEFAULT_IMAGES_DIR,
    DEFAULT_TRIMAPS_DIR,
    mask_to_box_xyxy,
    semantic_pred_to_pet_mask,
    trimap_to_pet_mask,
)
from src.segmentation.instance.predict import (
    binary_iou_and_dice,
    load_instance_checkpoint,
    predict_instance_image,
    resize_mask_nearest,
)


def plot_maskrcnn_architecture(
    train_log_path: str | Path = "results/tables/instance_mrcnn_train_log.json",
    out_path: str | Path = "results/figures/fig_m2_instance_architecture.png",
) -> Path:
    """Render a clean architectural block diagram of COCO-pretrained Mask R-CNN (`maskrcnn_resnet50_fpn_v2`)."""
    log_data = json.loads(Path(train_log_path).read_text(encoding="utf-8"))
    ms = log_data["model_summary"]
    sel = log_data["selected_trial"]

    fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=220)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color="#102A43")
        ax.text(x + w / 2, y + (h - 0.35) / 2, body, ha="center", va="center", fontsize=8.3, color="#243B53", linespacing=1.32)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.7, color="#334E68"),
        )

    ax.text(
        7.25,
        5.88,
        "COCO-Pretrained Mask R-CNN Architecture (maskrcnn_resnet50_fpn_v2 — Single-Class Pet + Background)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#102A43",
    )

    frozen_str = ", ".join(ms["frozen_backbone_stages"]) or "None"
    ft_str = ", ".join(ms["fine_tuned_backbone_stages"]) or "None (All Frozen)"

    draw_box(
        0.20,
        2.15,
        2.20,
        2.35,
        "1. Input & Transform",
        "RGB Pet Image\n[3, H, W] in [0, 1]\n\nGeneralizedRCNNTransform\nmin=480, max=640\nImageNet Mean/Std",
        "#EBF8FF",
        "#2B6CB0",
    )
    draw_box(
        2.70,
        2.15,
        2.55,
        2.35,
        "2. ResNet-50 Backbone",
        f"COCO_V1 Pretrained\n\nFrozen:\n{frozen_str}\n\nFine-Tuned:\n{ft_str}",
        "#EDF2F7" if not ms["fine_tuned_backbone_stages"] else "#E6FFFA",
        "#2C7A7B",
    )
    draw_box(
        5.55,
        2.15,
        2.15,
        2.35,
        "3. FPN v2 + RPN",
        "Multi-Scale Pyramid\nP2..P6 (256-ch)\n\nRPN Head:\nObjectness + Anchor\nDeltas -> NMS Proposals",
        "#FEFCBF",
        "#B7791F",
    )
    draw_box(
        8.00,
        2.15,
        2.25,
        2.35,
        "4. RoIAlign Pooling",
        "Sub-pixel Bilinear\nMulti-Scale Pooling\n\nBox RoIs: 7x7x256\nMask RoIs: 14x14x256",
        "#FAF5FF",
        "#6B46C1",
    )
    draw_box(
        10.55,
        3.50,
        3.65,
        1.75,
        "5a. Replaced Box Head (New)",
        "FastRCNNTwoMLPHead (1024-D)\nFastRCNNPredictor:\nLinear(1024 -> 2) [bg, pet]\nLinear(1024 -> 8) [xyxy deltas]",
        "#FFF5F5",
        "#C53030",
    )
    draw_box(
        10.55,
        1.35,
        3.65,
        1.85,
        "5b. Replaced Mask Head (New)",
        "MaskRCNNHeads (4x Conv 3x3, 256-ch)\nMaskRCNNPredictor:\nConvTranspose2d 2x2 (14->28)\nConv2d 1x1 (256 -> 2) -> Paste [H, W]",
        "#F0FFF4",
        "#2F855A",
    )

    arrow(2.40, 3.32, 2.70, 3.32)
    arrow(5.25, 3.32, 5.55, 3.32)
    arrow(7.70, 3.32, 8.00, 3.32)
    arrow(10.25, 3.75, 10.55, 4.30)
    arrow(10.25, 2.85, 10.55, 2.30)

    footer = (
        f"Selected Configuration ({sel['trial_id']}): trainable_backbone_layers={sel['trainable_backbone_layers']}/5  |  "
        f"Total Params: {ms['total_params']:,}  |  Trainable: {ms['trainable_params']:,}  |  "
        f"Frozen: {ms['frozen_params']:,}  |  FP32 Size: {ms['estimated_fp32_size_mb']:.2f} MB  |  "
        f"Multi-Task Loss: L_rpn_cls + L_rpn_box + L_cls + L_box + L_mask"
    )
    ax.text(
        7.25,
        0.55,
        footer,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#1A365D",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F7FAFC", edgecolor="#CBD5E0", lw=1.3),
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_trimap_to_instance_targets(
    selected_ids_json: str | Path = "results/tables/semantic_selected_test_ids.json",
    images_dir: str | Path = DEFAULT_IMAGES_DIR,
    trimaps_dir: str | Path = DEFAULT_TRIMAPS_DIR,
    out_path: str | Path = "results/figures/fig_m2_instance_trimap_targets.png",
) -> Path:
    """Visualize raw trimap `{1, 2, 3}` conversion into binary pet mask `1|3` and tight `xyxy` box."""
    items = json.loads(Path(selected_ids_json).read_text(encoding="utf-8"))[:4]
    img_root = Path(images_dir)
    tri_root = Path(trimaps_dir)

    fig, axes = plt.subplots(len(items), 4, figsize=(13.5, 3.0 * len(items)), dpi=200)
    col_titles = [
        "Original RGB Image",
        "Raw Trimap (1=Pet, 2=BG, 3=Border)",
        "Binary Instance Mask (1 U 3 -> Pet)",
        "Derived Tight xyxy Box + Silhouette",
    ]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=10.2, fontweight="bold", pad=8)

    trimap_palette = np.array(
        [
            [0, 0, 0],
            [46, 134, 193],   # 1: Pet interior (blue)
            [236, 240, 241],  # 2: Background (light gray)
            [243, 156, 18],   # 3: Border collar (amber)
        ],
        dtype=np.uint8,
    )

    for r, item in enumerate(items):
        img_id = item["image_id"]
        rgb = np.array(Image.open(img_root / f"{img_id}.jpg").convert("RGB"))
        tm = np.array(Image.open(tri_root / f"{img_id}.png"))
        if tm.ndim == 3:
            tm = tm[..., 0]
        if tm.shape[:2] != rgb.shape[:2]:
            tm = resize_mask_nearest(tm, rgb.shape[:2])

        pet_mask = trimap_to_pet_mask(tm, include_border=True)
        box = mask_to_box_xyxy(pet_mask)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{img_id}\n({item['species']})", fontsize=9.2, fontweight="bold")

        tm_clipped = np.clip(tm, 0, 3)
        axes[r, 1].imshow(trimap_palette[tm_clipped])

        axes[r, 2].imshow(pet_mask, cmap="Greens", vmin=0, vmax=1)

        overlay = rgb.copy().astype(np.float32)
        fg = pet_mask > 0
        overlay[fg] = 0.62 * overlay[fg] + 0.38 * np.array([39, 174, 96], dtype=np.float32)
        axes[r, 3].imshow(overlay.astype(np.uint8))
        if box is not None:
            x1, y1, x2, y2 = box
            rect = mpatches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="#E53E3E",
                linewidth=2.2,
            )
            axes[r, 3].add_patch(rect)
            axes[r, 3].text(
                x1 + 4,
                max(y1 + 16, 16),
                f"[{int(x1)},{int(y1)},{int(x2)},{int(y2)}]",
                fontsize=7.8,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#C53030", alpha=0.85, lw=0),
            )

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Trimap-to-Instance Target Policy: Merging Pet Interior (1) + Fur Border Collar (3) into Single Pet Instance Class",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_maskrcnn_training_curves(
    history_csv: str | Path = "results/tables/instance_mrcnn_training_history.csv",
    train_log_json: str | Path = "results/tables/instance_mrcnn_train_log.json",
    out_path: str | Path = "results/figures/fig_m2_instance_training_curves.png",
) -> Path:
    """Plot Mask R-CNN multi-trial training multi-task loss, VAL Mask AP, and VAL Box AP curves."""
    df = pd.read_csv(history_csv)
    log_data = json.loads(Path(train_log_json).read_text(encoding="utf-8"))
    sel_id = log_data["selected_trial_id"]
    sel_ep = int(log_data["selected_trial"]["best_epoch"])

    palette = {"I1": "#2B6CB0", "I2": "#D69E2E", "I3": "#2F855A"}
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), dpi=220)

    for tid, gdf in df.groupby("trial_id", sort=False):
        color = palette.get(str(tid), "#4A5568")
        lw = 2.5 if tid == sel_id else 1.7
        marker = "o" if tid == sel_id else "s"
        short_lbl = f"{tid} ({'Selected' if tid == sel_id else 'VAL Trial'})"

        axes[0].plot(gdf["epoch"], gdf["train_loss"], marker=marker, lw=lw, color=color, label=short_lbl)
        axes[1].plot(
            gdf["epoch"],
            gdf["val_mask_ap_50_95"] * 100.0,
            marker=marker,
            lw=lw,
            color=color,
            label=f"{tid} Mask AP@[.5:.95]",
        )
        axes[1].plot(
            gdf["epoch"],
            gdf["val_mask_ap_50"] * 100.0,
            linestyle="--",
            lw=1.3,
            color=color,
            alpha=0.75,
            label=f"{tid} Mask AP@0.5",
        )
        axes[2].plot(
            gdf["epoch"],
            gdf["val_box_ap_50_95"] * 100.0,
            marker=marker,
            lw=lw,
            color=color,
            label=f"{tid} Box AP@[.5:.95]",
        )
        axes[2].plot(
            gdf["epoch"],
            gdf["val_box_ap_50"] * 100.0,
            linestyle="--",
            lw=1.3,
            color=color,
            alpha=0.75,
            label=f"{tid} Box AP@0.5",
        )

    sel_row = df[(df["trial_id"] == sel_id) & (df["epoch"] == sel_ep)]
    if not sel_row.empty:
        r0 = sel_row.iloc[0]
        axes[1].scatter(
            [sel_ep],
            [r0["val_mask_ap_50_95"] * 100.0],
            s=130,
            marker="*",
            color="#E53E3E",
            zorder=6,
            label=f"Selected ({sel_id} Ep {sel_ep})",
        )
        axes[2].scatter(
            [sel_ep],
            [r0["val_box_ap_50_95"] * 100.0],
            s=130,
            marker="*",
            color="#E53E3E",
            zorder=6,
            label=f"Selected ({sel_id} Ep {sel_ep})",
        )

    axes[0].set_title("Multi-Task Training Loss (5-Term Sum)", fontsize=10.8, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean Training Loss")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.3)

    axes[1].set_title("Validation Mask AP (@0.5 & @[0.5:0.95])", fontsize=10.8, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("VAL Mask AP (%)")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=7.6, ncol=1)

    axes[2].set_title("Validation Box AP (@0.5 & @[0.5:0.95])", fontsize=10.8, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("VAL Box AP (%)")
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend(fontsize=7.6, ncol=1)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Mask R-CNN Controlled VAL Freezing & Learning-Rate Trials (TRAIN = 2,944, VAL = 736)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_instance_predictions_vs_gt(
    checkpoint_path: str | Path = "models/maskrcnn/best_maskrcnn_pet.pt",
    selected_ids_json: str | Path = "results/tables/semantic_selected_test_ids.json",
    images_dir: str | Path = DEFAULT_IMAGES_DIR,
    trimaps_dir: str | Path = DEFAULT_TRIMAPS_DIR,
    out_path: str | Path = "results/figures/fig_m2_instance_predictions_vs_gt.png",
) -> Path:
    """Plot Mask R-CNN TEST predictions (boxes + scores + binary instance masks) next to ground truth."""
    items = json.loads(Path(selected_ids_json).read_text(encoding="utf-8"))
    model, _ = load_instance_checkpoint(checkpoint_path)
    img_root = Path(images_dir)
    tri_root = Path(trimaps_dir)

    fig, axes = plt.subplots(len(items), 3, figsize=(12.2, 2.55 * len(items)), dpi=200)
    headers = [
        "TEST RGB + GT Box (Green Dashed)",
        "Ground-Truth Pet Mask (1 U 3)",
        "Mask R-CNN Predicted Box + Score + Mask",
    ]
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, fontsize=10.3, fontweight="bold", pad=8)

    for r, item in enumerate(items):
        img_id = item["image_id"]
        rgb = np.array(Image.open(img_root / f"{img_id}.jpg").convert("RGB"))
        tm = np.array(Image.open(tri_root / f"{img_id}.png"))
        if tm.ndim == 3:
            tm = tm[..., 0]
        if tm.shape[:2] != rgb.shape[:2]:
            tm = resize_mask_nearest(tm, rgb.shape[:2])

        gt_mask = trimap_to_pet_mask(tm, include_border=True)
        gt_box = mask_to_box_xyxy(gt_mask)

        pred = predict_instance_image(model, rgb, score_thresh=0.5)
        pred_mask = pred["combined_pet_mask"]
        iou, dice = binary_iou_and_dice(gt_mask > 0, pred_mask > 0)

        axes[r, 0].imshow(rgb)
        if gt_box is not None:
            gx1, gy1, gx2, gy2 = gt_box
            axes[r, 0].add_patch(
                mpatches.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, fill=False, edgecolor="#38A169", lw=2.0, ls="--")
            )
        axes[r, 0].set_ylabel(f"{img_id}\n[{item['category']}]", fontsize=8.8, fontweight="bold")

        axes[r, 1].imshow(gt_mask, cmap="Blues", vmin=0, vmax=1)

        ov = rgb.copy().astype(np.float32)
        pm = pred_mask > 0
        ov[pm] = 0.58 * ov[pm] + 0.42 * np.array([229, 62, 62], dtype=np.float32)
        axes[r, 2].imshow(ov.astype(np.uint8))
        for b_idx in range(min(2, len(pred["boxes"]))):
            bx1, by1, bx2, by2 = pred["boxes"][b_idx]
            sc = pred["scores"][b_idx]
            axes[r, 2].add_patch(
                mpatches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1, fill=False, edgecolor="#FFFAF0", lw=2.0)
            )
            axes[r, 2].text(
                bx1 + 4,
                max(by1 + 16, 16),
                f"pet {sc:.2f} | IoU={iou*100:.1f}%",
                fontsize=8.0,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#9B2C2C", alpha=0.88, lw=0),
            )

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Mask R-CNN Single-Evaluation TEST Detections & Instance Masks Next to Ground Truth",
        fontsize=11.8,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout()
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_semantic_vs_instance_comparison(
    selected_ids_json: str | Path = "results/tables/semantic_selected_test_ids.json",
    semantic_npz_path: str | Path = "models/semantic/test_pred_masks.npz",
    instance_npz_path: str | Path = "models/maskrcnn/test_pred_masks_256.npz",
    per_image_csv: str | Path = "results/tables/instance_vs_semantic_test_per_image.csv",
    images_dir: str | Path = DEFAULT_IMAGES_DIR,
    trimaps_dir: str | Path = DEFAULT_TRIMAPS_DIR,
    out_path: str | Path = "results/figures/fig_m2_semantic_vs_instance_comparison.png",
) -> Path:
    """Create side-by-side Semantic U-Net vs. Instance Mask R-CNN comparison on identical TEST images."""
    items = json.loads(Path(selected_ids_json).read_text(encoding="utf-8"))
    sem_npz = np.load(semantic_npz_path, allow_pickle=True)
    inst_npz = np.load(instance_npz_path, allow_pickle=True)
    comp_df = pd.read_csv(per_image_csv)

    sem_map = {str(k): i for i, k in enumerate(sem_npz["image_ids"])}
    inst_map = {str(k): i for i, k in enumerate(inst_npz["image_ids"])}

    img_root = Path(images_dir)
    tri_root = Path(trimaps_dir)

    fig = plt.figure(figsize=(14.8, 16.8), dpi=200)
    gs = fig.add_gridspec(len(items) + 1, 4, height_ratios=[1.0] * len(items) + [1.28], hspace=0.30, wspace=0.22)

    col_titles = [
        "Original TEST RGB (256x256)",
        "Ground-Truth Pet Mask (1 U 3)",
        "Member 1: Semantic U-Net",
        "Member 5: Instance Mask R-CNN",
    ]

    for r, item in enumerate(items):
        img_id = item["image_id"]
        rgb_256 = np.array(
            Image.open(img_root / f"{img_id}.jpg").convert("RGB").resize((256, 256), Image.BILINEAR),
            dtype=np.uint8,
        )
        raw_tm = np.array(Image.open(tri_root / f"{img_id}.png"))
        if raw_tm.ndim == 3:
            raw_tm = raw_tm[..., 0]
        tm_256 = resize_mask_nearest(raw_tm, (256, 256))
        gt_fg = trimap_to_pet_mask(tm_256, include_border=True) > 0

        sem_3cls = sem_npz["pred_masks"][sem_map[img_id]]
        sem_fg = semantic_pred_to_pet_mask(sem_3cls, include_border=True) > 0
        inst_fg = inst_npz["pred_masks"][inst_map[img_id]] > 0

        sem_iou, _ = binary_iou_and_dice(gt_fg, sem_fg)
        inst_iou, _ = binary_iou_and_dice(gt_fg, inst_fg)

        axes_row = [fig.add_subplot(gs[r, c]) for c in range(4)]
        if r == 0:
            for c, ct in enumerate(col_titles):
                axes_row[c].set_title(ct, fontsize=10.2, fontweight="bold", pad=7)

        axes_row[0].imshow(rgb_256)
        axes_row[0].set_ylabel(f"{img_id}\n({item['category']})", fontsize=8.5, fontweight="bold")

        gt_ov = rgb_256.astype(np.float32).copy()
        gt_ov[gt_fg] = 0.50 * gt_ov[gt_fg] + 0.50 * np.array([46, 204, 113], dtype=np.float32)
        axes_row[1].imshow(gt_ov.astype(np.uint8))

        sem_ov = rgb_256.astype(np.float32).copy()
        sem_ov[sem_fg] = 0.50 * sem_ov[sem_fg] + 0.50 * np.array([52, 152, 219], dtype=np.float32)
        axes_row[2].imshow(sem_ov.astype(np.uint8))
        axes_row[2].text(
            6,
            22,
            f"Pet IoU = {sem_iou*100:.2f}%",
            fontsize=8.2,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#1F618D", alpha=0.88, lw=0),
        )

        inst_ov = rgb_256.astype(np.float32).copy()
        inst_ov[inst_fg] = 0.50 * inst_ov[inst_fg] + 0.50 * np.array([231, 76, 60], dtype=np.float32)
        axes_row[3].imshow(inst_ov.astype(np.uint8))
        axes_row[3].text(
            6,
            22,
            f"Pet IoU = {inst_iou*100:.2f}%",
            fontsize=8.2,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#922B21", alpha=0.88, lw=0),
        )

        for ax in axes_row:
            ax.set_xticks([])
            ax.set_yticks([])

    # Bottom row: quantitative distribution & species breakdown across all 3,669 aligned TEST images
    ax_hist = fig.add_subplot(gs[len(items), 0:2])
    ax_bar = fig.add_subplot(gs[len(items), 2:4])

    bins = np.linspace(0.4, 1.0, 45)
    ax_hist.hist(
        comp_df["semantic_pet_iou"] * 100.0,
        bins=bins * 100.0,
        alpha=0.58,
        color="#2B6CB0",
        label=f"Semantic U-Net (Mean = {comp_df['semantic_pet_iou'].mean()*100:.2f}%)",
    )
    ax_hist.hist(
        comp_df["instance_pet_iou"] * 100.0,
        bins=bins * 100.0,
        alpha=0.58,
        color="#C53030",
        label=f"Instance Mask R-CNN (Mean = {comp_df['instance_pet_iou'].mean()*100:.2f}%)",
    )
    ax_hist.set_title("Per-Image Pet IoU Distribution Across All 3,669 TEST Images", fontsize=10.0, fontweight="bold")
    ax_hist.set_xlabel("Pet Foreground IoU (%)")
    ax_hist.set_ylabel("TEST Image Count")
    ax_hist.grid(True, linestyle=":", alpha=0.6)
    ax_hist.legend(fontsize=8.5)

    groups = ["All TEST (3,669)", "Cats", "Dogs"]
    sem_means = [
        comp_df["semantic_pet_iou"].mean() * 100.0,
        comp_df[comp_df["species"] == "cat"]["semantic_pet_iou"].mean() * 100.0,
        comp_df[comp_df["species"] == "dog"]["semantic_pet_iou"].mean() * 100.0,
    ]
    inst_means = [
        comp_df["instance_pet_iou"].mean() * 100.0,
        comp_df[comp_df["species"] == "cat"]["instance_pet_iou"].mean() * 100.0,
        comp_df[comp_df["species"] == "dog"]["instance_pet_iou"].mean() * 100.0,
    ]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax_bar.bar(x - w / 2, sem_means, width=w, color="#2B6CB0", label="Member 1: ResNet34-UNet")
    b2 = ax_bar.bar(x + w / 2, inst_means, width=w, color="#C53030", label="Member 5: Mask R-CNN")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(groups, fontsize=9.2, fontweight="bold")
    ax_bar.set_ylim(80, 98)
    ax_bar.set_ylabel("Mean Pet IoU (%)")
    ax_bar.set_title("Matched-Foreground Pet IoU by Species on Official TEST", fontsize=10.0, fontweight="bold")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_bar.legend(fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Same-Image TEST Comparison: Semantic ResNet34-UNet vs. Instance Mask R-CNN (Matched Foreground: Pet U Border)",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_cross_milestone_accuracy_vs_cost(
    out_path: str | Path = "results/figures/fig_m2_accuracy_vs_cost_all.png",
) -> Path:
    """Plot cross-milestone accuracy/IoU vs. total per-image inference latency across M1 & M2."""
    t12 = pd.read_csv("results/tables/table_1_2_feature_sets.csv")
    t15 = pd.read_csv("results/tables/table_1_5_cost.csv")
    cnn = pd.read_csv("results/tables/cnn_trials_summary.csv")
    vit = pd.read_csv("results/tables/transformer_classifier_trials.csv")
    sem = pd.read_csv("results/tables/table_2_2_semantic_segmentation.csv")
    inst = pd.read_csv("results/tables/table_2_3_instance_segmentation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=220)

    # Panel 1: 37-Breed Classification (Milestone 1 K-NN vs. Milestone 2 Deep Classifiers)
    m1_cost_map = {}
    for _, r in t15[t15["category"] == "feature_set"].iterrows():
        key = str(r["item"]).split(" ")[0]
        m1_cost_map[key] = float(r["extraction_ms_per_image"]) + float(r["prediction_ms_per_image"])

    for _, r in t12.iterrows():
        fs = str(r["feature_set"])
        if fs in m1_cost_map:
            ms_total = m1_cost_map[fs]
            acc = float(r["test_knn_acc"]) * 100.0
            ax1.scatter(ms_total, acc, s=75, color="#4A5568", marker="o", alpha=0.85)
            ax1.annotate(f"M1:{fs}", (ms_total, acc), xytext=(4, 4), textcoords="offset points", fontsize=7.6)

    cnn_test = cnn[cnn["split"] == "TEST"].iloc[0]
    ax1.scatter(float(cnn_test["inference_ms_per_image"]), float(cnn_test["accuracy"]) * 100.0, s=150, color="#2B6CB0", marker="^", label="M2 ResNet-50 (TEST)")
    ax1.annotate(
        f"M2 ResNet-50 ({float(cnn_test['accuracy'])*100:.2f}%)",
        (float(cnn_test["inference_ms_per_image"]), float(cnn_test["accuracy"]) * 100.0),
        xytext=(6, -10),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#2B6CB0",
    )

    vit_test = vit[vit["split"] == "TEST"]
    vit_ft = vit_test[vit_test["trial_id"].str.contains("T4")].iloc[0]
    ax1.scatter(float(vit_ft["inference_ms_per_image"]), float(vit_ft["accuracy"]) * 100.0, s=170, color="#2F855A", marker="*", label="M2 ViT-B/16 Fine-Tuned (TEST)")
    ax1.annotate(
        f"M2 ViT-B/16 ({float(vit_ft['accuracy'])*100:.2f}%)",
        (float(vit_ft["inference_ms_per_image"]), float(vit_ft["accuracy"]) * 100.0),
        xytext=(6, -4),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#2F855A",
    )

    ax1.scatter([], [], s=75, color="#4A5568", marker="o", label="M1 Frozen Features + Tuned K-NN (CPU ms)")
    ax1.set_xscale("log")
    ax1.set_xlabel("End-to-End Inference Latency per Image (ms, log scale)")
    ax1.set_ylabel("37-Breed Official TEST Accuracy (%)")
    ax1.set_title("Classification: Accuracy vs. Latency (Milestone 1 & Milestone 2)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.2, loc="lower left")

    # Panel 2: Segmentation (Semantic U-Net Trials S1-S3 + TEST vs. Instance Mask R-CNN Trials I1-I3 + TEST)
    for _, r in sem.iterrows():
        is_t = str(r["split"]) == "TEST"
        ax2.scatter(
            float(r["inference_ms_per_image"]),
            float(r["iou_pet"]) * 100.0,
            s=155 if is_t else 90,
            marker="*" if is_t else "o",
            color="#2B6CB0",
            alpha=1.0 if is_t else 0.72,
        )
        ax2.annotate(
            f"{r['trial_id']} ({float(r['iou_pet'])*100:.1f}%)",
            (float(r["inference_ms_per_image"]), float(r["iou_pet"]) * 100.0),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if is_t else "normal",
            color="#1A365D",
        )

    for _, r in inst.iterrows():
        is_t = str(r["split"]) == "TEST"
        ax2.scatter(
            float(r["inference_ms_per_image"]),
            float(r["pet_iou"]) * 100.0,
            s=165 if is_t else 95,
            marker="*" if is_t else "D",
            color="#C53030",
            alpha=1.0 if is_t else 0.72,
        )
        ax2.annotate(
            f"{r['trial_id']} (PetIoU={float(r['pet_iou'])*100:.1f}%, MaskAP={float(r['mask_ap_50_95'])*100:.1f}%)",
            (float(r["inference_ms_per_image"]), float(r["pet_iou"]) * 100.0),
            xytext=(5, -10 if is_t else 4),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if is_t else "normal",
            color="#822727",
        )

    ax2.scatter([], [], s=100, color="#2B6CB0", marker="o", label="Member 1: ResNet34-UNet Semantic (★ = TEST)")
    ax2.scatter([], [], s=100, color="#C53030", marker="D", label="Member 5: Mask R-CNN Instance (★ = TEST)")
    ax2.set_xlabel("GPU Inference Latency per Image (ms)")
    ax2.set_ylabel("Pet Foreground IoU (%)")
    ax2.set_title("Segmentation: Pet IoU & Mask AP vs. Inference Cost (M2)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.2, loc="lower right")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Cross-Milestone Accuracy & Segmentation Quality vs. Computational Cost",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_p


def generate_all_member5_figures() -> list[Path]:
    """Generate all 6 required Member 5 Milestone 2 and cross-milestone figures."""
    generated = [
        plot_maskrcnn_architecture(),
        plot_trimap_to_instance_targets(),
        plot_maskrcnn_training_curves(),
        plot_instance_predictions_vs_gt(),
        plot_semantic_vs_instance_comparison(),
        plot_cross_milestone_accuracy_vs_cost(),
    ]
    for p in generated:
        print(f"Generated figure: {p}")
    return generated


if __name__ == "__main__":
    generate_all_member5_figures()


# ===========================================================================
# Member 4 — Milestone 2 Classification & Hyperparameter Tuning Figures
# ===========================================================================

"""Publication-grade visualization utilities for Milestone 2 classification & tuning.

Member 4 — Shared evaluation figures (`src/evaluation/visualization.py`):
- Architecture block diagram (ConvNeXt-Tiny)
- Training & validation loss / accuracy / macro-F1 curves
- 37-breed normalized confusion matrix heatmap
- Sample TEST predictions next to ground truth (correct & misclassified)
- VAL accuracy vs. each tuned hyperparameter (required Milestone 2 figure)
- Accuracy vs. cost comparison across Milestone 1 and Milestone 2
"""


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
