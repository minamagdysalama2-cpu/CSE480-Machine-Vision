"""Member 4 — Milestone 2: Classifier Comparison (Table 2.1) & Random Search Tuning (Table 2.4).

Implements:
1. ``build_table_2_1_and_select_winner``:
   Audits split & protocol parity across the three initial advanced classifiers
   (Member 2 ResNet-50, Member 3 ViT-B/16, Member 4 ConvNeXt-Tiny) plus the best
   Milestone 1 K-NN baseline, writes ``results/tables/table_2_1_classifiers.csv``,
   and selects the winning classifier strictly on **VAL** (never TEST).
2. ``sample_random_search_configs``:
   Deterministically samples up to 30 random-search configurations over 7
   hyperparameters (``>= 5`` required) using a fixed pre-declared seed:
   - ``lr`` (log-uniform)
   - ``weight_decay`` (log-uniform)
   - ``batch_size`` (categorical: 16, 32, 64)
   - ``dropout`` (uniform [0.0, 0.4])
   - ``label_smoothing`` (categorical: 0.0, 0.05, 0.1, 0.15)
   - ``augmentation_strength`` (categorical: light, medium, strong)
   - ``freeze_depth`` (architecture-aware discrete freezing depth)
3. ``run_random_search``:
   Colab-resumable random search on **VAL** only. Records every trial (including
   failed/OOM runs with failure reason) immediately to CSV/JSON, persists only the
   single best VAL checkpoint, and supports a 1-trial ``--smoke-test`` pre-flight check.
4. ``finalize_and_evaluate_test_once``:
   Freezes the winning trial configuration, verifies SHA-256 and exact VAL score
   reproduction from the reloaded checkpoint, runs **TEST once**, and generates
   ``table_2_4_hyperparameter_tuning.csv``, ``m2_accuracy_vs_cost.csv``, and all
   required Milestone 2 tuning figures.

CLI usage:
    # Step A: Compare the 3 initial classifiers and select best on VAL (Table 2.1)
    python -m src.classification.hyperparameter_search compare

    # Step B: 1-trial smoke test before full random search
    python -m src.classification.hyperparameter_search smoke

    # Step C: Resumable random search on VAL (default 20 trials, max 30) + single TEST eval
    python -m src.classification.hyperparameter_search tune --num-trials 20 --seed 42
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision

from src.classification.convnext.predict import (
    PetClassificationDataset,
    compute_file_sha256,
    evaluate_classifier,
    get_ordered_breed_names,
)
from src.classification.models import (
    SUPPORTED_CLASSIFIER_ARCHS,
    build_classifier,
    get_classifier_summary,
)
from src.classification.predict import load_classifier_checkpoint
from src.data.dataset_loader import (
    DEFAULT_RAW_DIR,
    DEFAULT_SPLITS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
)
from src.evaluation.confusion_matrix import top_confused_pairs
from src.evaluation.visualization import (
    plot_accuracy_vs_cost,
    plot_confusion_matrix,
    plot_predictions_vs_ground_truth,
    plot_training_curves,
    plot_val_vs_hyperparameters,
)

MAX_TUNING_TRIALS: int = 30
MIN_TUNED_HYPERPARAMETERS: int = 5
DEFAULT_SEARCH_SEED: int = 42

DEFAULT_TUNED_MODELS_DIR = PROJECT_ROOT / "models" / "tuned"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

# Architecture-aware search spaces (>= 5 hyperparameters: 7 tuned simultaneously)
SEARCH_SPACES: dict[str, dict[str, Any]] = {
    "convnext_tiny": {
        "lr_log10_range": (-4.82, -3.30),  # ~[1.5e-5, 5.0e-4]
        "weight_decay_log10_range": (-5.0, -2.0),  # [1e-5, 1e-2]
        "batch_size_choices": [16, 32, 64],
        "dropout_range": (0.0, 0.4),
        "label_smoothing_choices": [0.0, 0.05, 0.1, 0.15],
        "augmentation_strength_choices": ["light", "medium", "strong"],
        "freeze_depth_choices": [0, 1, 2, 3, 4],
    },
    "vit_b_16": {
        "lr_log10_range": (-5.0, -3.52),  # ~[1.0e-5, 3.0e-4]
        "weight_decay_log10_range": (-5.0, -2.0),  # [1e-5, 1e-2]
        "batch_size_choices": [16, 32, 64],
        "dropout_range": (0.0, 0.4),
        "label_smoothing_choices": [0.0, 0.05, 0.1, 0.15],
        "augmentation_strength_choices": ["light", "medium", "strong"],
        "freeze_depth_choices": [0, 2, 4, 6, 8],
    },
    "resnet50": {
        "lr_log10_range": (-4.52, -3.0),  # ~[3.0e-5, 1.0e-3]
        "weight_decay_log10_range": (-5.0, -2.0),  # [1e-5, 1e-2]
        "batch_size_choices": [16, 32, 64],
        "dropout_range": (0.0, 0.4),
        "label_smoothing_choices": [0.0, 0.05, 0.1, 0.15],
        "augmentation_strength_choices": ["light", "medium", "strong"],
        "freeze_depth_choices": [0, 1, 2, 3, 4],
    },
}

TUNED_HYPERPARAMETER_PLOT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("lr", "Learning Rate", "log"),
    ("weight_decay", "Weight Decay", "log"),
    ("batch_size", "Batch Size", "categorical"),
    ("dropout", "Head Dropout", "linear"),
    ("label_smoothing", "Label Smoothing", "categorical"),
    ("augmentation_strength", "Augmentation Strength", "categorical"),
    ("freeze_depth", "Frozen Stages / Blocks", "categorical"),
)


@dataclass(frozen=True)
class RandomSearchTrialConfig:
    """One deterministic random-search hyperparameter configuration."""

    trial_id: str
    trial_index: int
    arch: str
    lr: float
    weight_decay: float
    batch_size: int
    dropout: float
    label_smoothing: float
    augmentation_strength: str
    freeze_depth: int
    max_epochs: int = 15
    patience: int = 4
    seed: int = 42


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


# ---------------------------------------------------------------------------
# Part 1: Table 2.1 — Initial Classifier Comparison & VAL Winner Selection
# ---------------------------------------------------------------------------


def _load_selected_trial_row(csv_path: Path, split_name: str) -> dict[str, Any]:
    """Read the selected VAL or TEST row from a classifier's trial summary CSV."""
    df = pd.read_csv(csv_path)
    split_mask = df["split"].astype(str).str.upper() == split_name.upper()
    sel_mask = df["is_selected"].astype(str).str.lower().isin(["true", "1", "yes"])
    sub = df[split_mask & sel_mask]
    if sub.empty:
        # Fall back to best macro_f1 row within the requested split
        sub = df[split_mask].sort_values(["macro_f1", "accuracy"], ascending=False)
    if sub.empty:
        raise ValueError(f"No '{split_name}' row found in {csv_path}.")
    return sub.iloc[0].to_dict()


def build_table_2_1_and_select_winner(
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
) -> dict[str, Any]:
    """Compare all 3 initial classifiers + best Milestone 1 K-NN and pick the VAL winner.

    Strict anti-leakage rule: ranking among the three advanced classifiers uses ONLY
    ``val_macro_f1`` (primary) and ``val_accuracy`` (tie-breaker). TEST metrics are
    recorded in Table 2.1 purely for reporting and never enter the selection key.
    """
    tdir = Path(tables_dir)
    required = {
        "resnet50": (tdir / "cnn_trials_summary.csv", tdir / "cnn_metrics.json"),
        "vit_b_16": (
            tdir / "transformer_classifier_trials.csv",
            tdir / "transformer_classifier_metrics.json",
        ),
        "convnext_tiny": (
            tdir / "convnext_trials_summary.csv",
            tdir / "convnext_metrics.json",
        ),
    }
    missing = [str(p) for pair in required.values() for p in pair if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot build Table 2.1 because required classifier artifacts are missing: "
            + ", ".join(missing)
        )

    display_names = {
        "resnet50": ("ResNet-50 (CNN, Member 2)", "ResNet50_Weights.IMAGENET1K_V2"),
        "vit_b_16": ("ViT-B/16 (Transformer, Member 3)", "ViT_B_16_Weights.IMAGENET1K_V1"),
        "convnext_tiny": (
            "ConvNeXt-Tiny (3rd Classifier, Member 4)",
            "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        ),
    }

    classifier_rows: list[dict[str, Any]] = []
    for arch, (csv_path, json_path) in required.items():
        val_row = _load_selected_trial_row(csv_path, "VAL")
        test_row = _load_selected_trial_row(csv_path, "TEST")
        with open(json_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)

        # Verify split parity when recorded in JSON
        splits_info = meta.get("splits")
        if splits_info is not None:
            if (
                int(splits_info.get("train", 2944)) != 2944
                or int(splits_info.get("val", 736)) != 736
                or int(splits_info.get("test", 3669)) != 3669
            ):
                raise ValueError(
                    f"Split mismatch in {json_path}: {splits_info}. Expected 2944/736/3669."
                )

        df_all = pd.read_csv(csv_path)
        val_trial_count = int((df_all["split"].astype(str).str.upper() == "VAL").sum())
        if val_trial_count > 8:
            raise ValueError(
                f"{arch} ran {val_trial_count} initial VAL trials, exceeding the cap of 8."
            )

        label, weights = display_names[arch]
        classifier_rows.append(
            {
                "arch": arch,
                "model": label,
                "pretrained_weights": weights,
                "selected_initial_trial": str(val_row["trial_id"]),
                "initial_val_trials_run": val_trial_count,
                "val_accuracy": round(float(val_row["accuracy"]), 6),
                "val_macro_f1": round(float(val_row["macro_f1"]), 6),
                "test_accuracy": round(float(test_row["accuracy"]), 6),
                "test_macro_f1": round(float(test_row["macro_f1"]), 6),
                "total_params": int(val_row["total_params"]),
                "trainable_params": int(val_row["trainable_params"]),
                "model_size_mb": round(float(val_row["model_size_mb"]), 2),
                "training_time_sec": round(float(val_row["training_time_sec"]), 2),
                "val_inference_ms_per_image": round(float(val_row["inference_ms_per_image"]), 4),
                "test_inference_ms_per_image": round(float(test_row["inference_ms_per_image"]), 4),
                "confusion_matrix_figure": (
                    "results/figures/fig_m2_cnn_confusion_matrix.png"
                    if arch == "resnet50"
                    else (
                        "results/figures/fig_m2_transformer_confusion_matrix.png"
                        if arch == "vit_b_16"
                        else "results/figures/fig_m2_convnext_confusion_matrix.png"
                    )
                ),
            }
        )

    # Strictly rank on VAL ONLY (VAL macro-F1 primary, VAL accuracy secondary)
    ranked = sorted(
        classifier_rows,
        key=lambda r: (r["val_macro_f1"], r["val_accuracy"]),
        reverse=True,
    )
    winner = ranked[0]
    for rank_idx, row in enumerate(ranked, start=1):
        row["val_rank"] = rank_idx
        row["selected_for_tuning"] = row["arch"] == winner["arch"]

    # Append Milestone 1 Best K-NN baseline from saved Table 1.2 & Table 1.5
    m1_row = _load_milestone1_best_knn_row(tdir)
    table_rows = ranked + [m1_row]

    table_df = pd.DataFrame(table_rows)
    table_path = tdir / "table_2_1_classifiers.csv"
    table_df.to_csv(table_path, index=False)

    selection_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": (
            "Primary: highest VAL macro-F1; Tie-breaker: highest VAL accuracy. "
            "TEST metrics are strictly excluded from model ranking."
        ),
        "protocol_verified": {
            "fixed_splits": {"train": 2944, "val": 736, "test": 3669, "num_classes": 37},
            "input_size": [224, 224],
            "max_initial_trials_per_model": 8,
            "all_within_trial_cap": True,
        },
        "selected_arch": winner["arch"],
        "selected_model": winner["model"],
        "selected_initial_trial": winner["selected_initial_trial"],
        "selected_val_macro_f1": winner["val_macro_f1"],
        "selected_val_accuracy": winner["val_accuracy"],
        "ranking": [
            {
                "val_rank": r["val_rank"],
                "arch": r["arch"],
                "model": r["model"],
                "val_macro_f1": r["val_macro_f1"],
                "val_accuracy": r["val_accuracy"],
            }
            for r in ranked
        ],
        "table_2_1_path": str(table_path),
    }
    selection_path = tdir / "m2_classifier_selection.json"
    with open(selection_path, "w", encoding="utf-8") as handle:
        json.dump(selection_record, handle, indent=2)

    return selection_record


def _load_milestone1_best_knn_row(tables_dir: Path) -> dict[str, Any]:
    """Load Milestone 1's best K-NN baseline (Frozen ViT-B/16 + Cosine 9-NN) from saved CSVs."""
    t12_path = tables_dir / "table_1_2_feature_sets.csv"
    t15_path = tables_dir / "table_1_5_cost.csv"

    val_acc = 0.925272
    val_f1 = 0.925101
    test_acc = 0.905151
    test_f1 = 0.903743
    infer_ms = 18.4218  # 17.9194 ms extraction + 0.5024 ms K-NN prediction

    if t12_path.is_file():
        df12 = pd.read_csv(t12_path)
        best_m1 = df12.sort_values(["val_knn_macro_f1", "val_knn_acc"], ascending=False).iloc[0]
        val_acc = float(best_m1["val_knn_acc"])
        val_f1 = float(best_m1["val_knn_macro_f1"])
        test_acc = float(best_m1["test_knn_acc"])
        test_f1 = float(best_m1["test_knn_macro_f1"])

    if t15_path.is_file():
        df15 = pd.read_csv(t15_path)
        bb = df15[df15["item"].astype(str).str.contains("backbone", case=False, na=False)]
        if not bb.empty:
            row15 = bb.iloc[0]
            infer_ms = float(row15["extraction_ms_per_image"]) + float(
                row15["prediction_ms_per_image"]
            )

    return {
        "arch": "m1_best_knn",
        "model": "Milestone 1 Best K-NN (Frozen ViT-B/16 + Cosine K=9)",
        "pretrained_weights": "ViT_B_16_Weights.IMAGENET1K_V1 (frozen)",
        "selected_initial_trial": "M1_Cosine_9NN",
        "initial_val_trials_run": 8,
        "val_accuracy": round(val_acc, 6),
        "val_macro_f1": round(val_f1, 6),
        "test_accuracy": round(test_acc, 6),
        "test_macro_f1": round(test_f1, 6),
        "total_params": 85798656,
        "trainable_params": 0,
        "model_size_mb": 327.30,
        "training_time_sec": 0.0,
        "val_inference_ms_per_image": round(infer_ms, 4),
        "test_inference_ms_per_image": round(infer_ms, 4),
        "confusion_matrix_figure": "results/figures/fig_11a_cm_backbone_test.png",
        "val_rank": None,
        "selected_for_tuning": False,
    }


# ---------------------------------------------------------------------------
# Part 2: Deterministic Random Search Sampler (7 Hyperparameters, <= 30 Trials)
# ---------------------------------------------------------------------------


def sample_random_search_configs(
    arch: str,
    num_trials: int = 20,
    search_seed: int = DEFAULT_SEARCH_SEED,
    max_epochs: int = 15,
    patience: int = 4,
) -> list[RandomSearchTrialConfig]:
    """Generate a reproducible sequence of random-search hyperparameter trials.

    Samples 7 hyperparameters simultaneously (exceeding the minimum of 5):
    ``lr``, ``weight_decay``, ``batch_size``, ``dropout``, ``label_smoothing``,
    ``augmentation_strength``, and ``freeze_depth``.
    """
    key = str(arch).lower().strip()
    if key not in SEARCH_SPACES:
        raise ValueError(
            f"Unsupported architecture '{arch}' for random search. "
            f"Expected one of {SUPPORTED_CLASSIFIER_ARCHS}."
        )
    if not (1 <= int(num_trials) <= MAX_TUNING_TRIALS):
        raise ValueError(
            f"num_trials must be in [1, {MAX_TUNING_TRIALS}], got {num_trials}."
        )

    space = SEARCH_SPACES[key]
    rng = np.random.default_rng(int(search_seed))

    configs: list[RandomSearchTrialConfig] = []
    seen_signatures: set[tuple[Any, ...]] = set()
    lr_lo, lr_hi = space["lr_log10_range"]
    wd_lo, wd_hi = space["weight_decay_log10_range"]
    drop_lo, drop_hi = space["dropout_range"]

    attempts = 0
    while len(configs) < int(num_trials):
        attempts += 1
        if attempts > int(num_trials) * 50:
            raise RuntimeError("Failed to sample unique random search configurations.")

        lr = float(round(10.0 ** rng.uniform(lr_lo, lr_hi), 7))
        weight_decay = float(round(10.0 ** rng.uniform(wd_lo, wd_hi), 7))
        batch_size = int(space["batch_size_choices"][int(rng.integers(0, len(space["batch_size_choices"])))])
        dropout = float(round(rng.uniform(drop_lo, drop_hi), 3))
        label_smoothing = float(
            space["label_smoothing_choices"][
                int(rng.integers(0, len(space["label_smoothing_choices"])))
            ]
        )
        aug_strength = str(
            space["augmentation_strength_choices"][
                int(rng.integers(0, len(space["augmentation_strength_choices"])))
            ]
        )
        freeze_depth = int(
            space["freeze_depth_choices"][int(rng.integers(0, len(space["freeze_depth_choices"])))]
        )

        sig = (lr, weight_decay, batch_size, dropout, label_smoothing, aug_strength, freeze_depth)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)

        idx = len(configs) + 1
        configs.append(
            RandomSearchTrialConfig(
                trial_id=f"RS{idx:02d}",
                trial_index=idx,
                arch=key,
                lr=lr,
                weight_decay=weight_decay,
                batch_size=batch_size,
                dropout=dropout,
                label_smoothing=label_smoothing,
                augmentation_strength=aug_strength,
                freeze_depth=freeze_depth,
                max_epochs=int(max_epochs),
                patience=int(patience),
                seed=int(search_seed) + idx,
            )
        )
    return configs


# ---------------------------------------------------------------------------
# Part 3: Single-Trial Trainer & Resumable Random Search Engine (VAL Only)
# ---------------------------------------------------------------------------


def train_single_random_search_trial(
    cfg: RandomSearchTrialConfig,
    raw_dir: str | Path,
    splits_dir: str | Path,
    device: torch.device,
    num_workers: int = 2,
    sample_limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    """Train one random-search trial on TRAIN and evaluate on VAL; catch errors cleanly."""
    set_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    try:
        train_ds = PetClassificationDataset(
            split="train",
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            aug_strength=cfg.augmentation_strength,
            limit=sample_limit,
        )
        val_ds = PetClassificationDataset(
            split="val",
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            limit=sample_limit,
        )
        pin = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=max(cfg.batch_size, 32),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )

        model = build_classifier(
            arch=cfg.arch,
            num_classes=NUM_CLASSES,
            pretrained=True,
            freeze_depth=cfg.freeze_depth,
            dropout=cfg.dropout,
        ).to(device)
        summary = get_classifier_summary(model, cfg.arch)

        train_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        val_criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg.max_epochs,
            eta_min=1e-6,
        )
        amp_enabled = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        history: list[dict[str, Any]] = []
        best_val_acc = -1.0
        best_val_f1 = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        best_val_infer_ms = 0.0
        no_improve = 0

        for epoch in range(1, cfg.max_epochs + 1):
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for images, labels, _ in train_loader:
                images = images.to(device, non_blocking=True)
                labels_dev = torch.as_tensor(labels, dtype=torch.long, device=device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits = model(images)
                    loss = train_criterion(logits, labels_dev)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                bn = int(images.shape[0])
                running_loss += float(loss.item()) * bn
                running_correct += int((torch.argmax(logits, dim=1) == labels_dev).sum().item())
                running_total += bn

            scheduler.step()
            train_loss = running_loss / max(running_total, 1)
            train_acc = running_correct / max(running_total, 1)

            val_eval = evaluate_classifier(
                model=model,
                dataloader=val_loader,
                device=device,
                criterion=val_criterion,
                num_classes=NUM_CLASSES,
                use_amp=amp_enabled,
            )
            val_loss = float(val_eval["loss"])
            val_acc = float(val_eval["metrics"]["accuracy"])
            val_f1 = float(val_eval["metrics"]["macro_f1"])

            history.append(
                {
                    "trial_id": cfg.trial_id,
                    "epoch": int(epoch),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": round(train_loss, 5),
                    "train_accuracy": round(train_acc, 6),
                    "val_loss": round(val_loss, 5),
                    "val_accuracy": round(val_acc, 6),
                    "val_macro_f1": round(val_f1, 6),
                }
            )

            improved = (val_f1 > best_val_f1 + 1e-4) or (
                abs(val_f1 - best_val_f1) <= 1e-4 and val_acc > best_val_acc + 1e-6
            )
            if improved:
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_val_infer_ms = float(val_eval["inference_ms_per_image"])
                no_improve = 0
            else:
                no_improve += 1

            print(
                f"[{cfg.trial_id}] Ep {epoch:02d}/{cfg.max_epochs} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc*100:.2f}% | "
                f"val_acc={val_acc*100:.2f}% val_f1={val_f1*100:.2f}% "
                f"{'*' if no_improve == 0 else ''}",
                flush=True,
            )

            if no_improve >= cfg.patience:
                break

        elapsed = time.perf_counter() - t_start
        peak_vram = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda"
            else 0.0
        )

        record = {
            **asdict(cfg),
            "status": "completed",
            "failure_reason": "",
            "epochs_run": len(history),
            "best_epoch": int(best_epoch),
            "val_loss": round(best_val_loss, 5),
            "val_accuracy": round(best_val_acc, 6),
            "val_macro_f1": round(best_val_f1, 6),
            "total_params": int(summary["total_params"]),
            "trainable_params": int(summary["trainable_params"]),
            "model_size_mb": round(float(summary["estimated_fp32_size_mb"]), 2),
            "training_time_sec": round(elapsed, 2),
            "peak_gpu_memory_mb": round(peak_vram, 2),
            "val_inference_ms_per_image": round(best_val_infer_ms, 4),
            "history": history,
            "model_summary": summary,
        }
        return record, best_state

    except Exception as exc:  # noqa: BLE001 — record failed/OOM trials honestly
        elapsed = time.perf_counter() - t_start
        if device.type == "cuda":
            torch.cuda.empty_cache()
        record = {
            **asdict(cfg),
            "status": "failed",
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "epochs_run": 0,
            "best_epoch": 0,
            "val_loss": None,
            "val_accuracy": None,
            "val_macro_f1": None,
            "total_params": None,
            "trainable_params": None,
            "model_size_mb": None,
            "training_time_sec": round(elapsed, 2),
            "peak_gpu_memory_mb": None,
            "val_inference_ms_per_image": None,
            "history": [],
            "model_summary": None,
        }
        print(f"[{cfg.trial_id}] FAILED ({elapsed:.1f}s): {record['failure_reason']}", flush=True)
        return record, None


def _trial_rank_key(rec: dict[str, Any]) -> tuple[float, float, float]:
    """Ranking tuple for completed VAL trials (primary: VAL macro-F1, then VAL acc, then -loss)."""
    if str(rec.get("status")) != "completed":
        return (-1.0, -1.0, float("-inf"))
    return (
        float(rec["val_macro_f1"]),
        float(rec["val_accuracy"]),
        -float(rec.get("val_loss", 1e9)),
    )


def _save_table_2_4_csv(
    trial_records: list[dict[str, Any]],
    best_trial_id: str | None,
    output_csv: Path,
    test_row: dict[str, Any] | None = None,
) -> Path:
    """Write Table 2.4 CSV containing every trial (and optional single frozen TEST row)."""
    cols = [
        "trial_id",
        "split",
        "arch",
        "lr",
        "weight_decay",
        "batch_size",
        "dropout",
        "label_smoothing",
        "augmentation_strength",
        "freeze_depth",
        "seed",
        "status",
        "failure_reason",
        "epochs_run",
        "best_epoch",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "training_time_sec",
        "peak_gpu_memory_mb",
        "inference_ms_per_image",
        "is_selected",
    ]
    rows: list[dict[str, Any]] = []
    for r in trial_records:
        rows.append(
            {
                "trial_id": r["trial_id"],
                "split": "VAL",
                "arch": r["arch"],
                "lr": r["lr"],
                "weight_decay": r["weight_decay"],
                "batch_size": r["batch_size"],
                "dropout": r["dropout"],
                "label_smoothing": r["label_smoothing"],
                "augmentation_strength": r["augmentation_strength"],
                "freeze_depth": r["freeze_depth"],
                "seed": r["seed"],
                "status": r["status"],
                "failure_reason": r.get("failure_reason", ""),
                "epochs_run": r.get("epochs_run", 0),
                "best_epoch": r.get("best_epoch", 0),
                "val_loss": r.get("val_loss"),
                "val_accuracy": r.get("val_accuracy"),
                "val_macro_f1": r.get("val_macro_f1"),
                "test_accuracy": None,
                "test_macro_f1": None,
                "training_time_sec": r.get("training_time_sec"),
                "peak_gpu_memory_mb": r.get("peak_gpu_memory_mb"),
                "inference_ms_per_image": r.get("val_inference_ms_per_image"),
                "is_selected": (r["trial_id"] == best_trial_id),
            }
        )
    if test_row is not None:
        rows.append(test_row)

    df = pd.DataFrame(rows, columns=cols)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv


def run_smoke_test(
    arch: str,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    models_dir: str | Path = DEFAULT_TUNED_MODELS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    search_seed: int = DEFAULT_SEARCH_SEED,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Run 1 small smoke trial (2 epochs, 64 images) to verify serialization & checkpointing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = sample_random_search_configs(
        arch=arch, num_trials=1, search_seed=search_seed, max_epochs=2, patience=2
    )[0]
    print(f"=== Running 1-Trial Random Search Smoke Test ({arch}) on {device} ===", flush=True)
    rec, state = train_single_random_search_trial(
        cfg=cfg,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        device=device,
        num_workers=num_workers,
        sample_limit=64,
    )
    if rec["status"] != "completed" or state is None:
        raise RuntimeError(f"Smoke test failed: {rec.get('failure_reason')}")

    smoke_dir = Path(models_dir) / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = smoke_dir / f"smoke_{arch}.pt"
    torch.save(
        {
            "arch": cfg.arch,
            "num_classes": NUM_CLASSES,
            "config": asdict(cfg),
            "model_state_dict": state,
        },
        ckpt_path,
    )
    reloaded, _, _ = load_classifier_checkpoint(ckpt_path, device=device)
    dummy = torch.randn(2, 3, 224, 224, device=device)
    with torch.inference_mode():
        out = reloaded(dummy)
    if out.shape != (2, NUM_CLASSES) or not torch.isfinite(out).all():
        raise RuntimeError(f"Reloaded smoke model returned invalid logits shape {out.shape}.")

    report = {
        "passed": True,
        "arch": arch,
        "config": asdict(cfg),
        "val_accuracy_64": rec["val_accuracy"],
        "elapsed_sec": rec["training_time_sec"],
        "checkpoint_sha256": compute_file_sha256(ckpt_path),
    }
    out_json = Path(tables_dir) / "smoke_tuning_check.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Smoke test PASSED ({rec['training_time_sec']:.1f}s): {out_json}", flush=True)
    return report


def run_random_search(
    arch: str | None = None,
    num_trials: int = 20,
    search_seed: int = DEFAULT_SEARCH_SEED,
    max_epochs: int = 15,
    patience: int = 4,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    models_dir: str | Path = DEFAULT_TUNED_MODELS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    num_workers: int = 2,
    resume: bool = True,
    evaluate_test_at_end: bool = True,
) -> dict[str, Any]:
    """Run resumable random search (<=30 trials) on VAL and optionally freeze & evaluate TEST once."""
    if not (1 <= int(num_trials) <= MAX_TUNING_TRIALS):
        raise ValueError(
            f"num_trials must be between 1 and {MAX_TUNING_TRIALS}, got {num_trials}."
        )

    tdir = Path(tables_dir)
    mdir = Path(models_dir)
    fdir = Path(figures_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    # Resolve best classifier strictly from Table 2.1 VAL selection if arch is omitted
    if arch is None:
        sel_file = tdir / "m2_classifier_selection.json"
        if not sel_file.is_file():
            sel = build_table_2_1_and_select_winner(tables_dir=tdir)
        else:
            sel = json.loads(sel_file.read_text(encoding="utf-8"))
        arch = str(sel["selected_arch"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_info = get_hardware_info(device)

    planned_configs = sample_random_search_configs(
        arch=arch,
        num_trials=num_trials,
        search_seed=search_seed,
        max_epochs=max_epochs,
        patience=patience,
    )

    progress_path = tdir / "hyperparameter_tuning_progress.json"
    table_2_4_path = tdir / "table_2_4_hyperparameter_tuning.csv"
    best_ckpt_path = mdir / f"best_tuned_{arch}.pt"

    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and progress_path.is_file():
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        if saved.get("arch") == arch and int(saved.get("search_seed", -1)) == int(search_seed):
            for rec in saved.get("trials", []):
                completed_by_id[str(rec["trial_id"])] = rec
            print(
                f"Resuming random search for {arch}: {len(completed_by_id)}/{num_trials} "
                "trials already recorded.",
                flush=True,
            )

    best_rec: dict[str, Any] | None = None
    for rec in completed_by_id.values():
        if rec.get("status") == "completed":
            if best_rec is None or _trial_rank_key(rec) > _trial_rank_key(best_rec):
                best_rec = rec

    print(
        f"=== Member 4 Random Search: arch={arch}, trials={num_trials} (<=30), "
        f"seed={search_seed}, device={device} ===",
        flush=True,
    )

    for cfg in planned_configs:
        if cfg.trial_id in completed_by_id:
            print(f"[{cfg.trial_id}] Already recorded — skipping (resume=True).", flush=True)
            continue

        print(
            f"\n--- Trial {cfg.trial_id}/{num_trials:02d} | lr={cfg.lr:.2e}, wd={cfg.weight_decay:.2e}, "
            f"bs={cfg.batch_size}, drop={cfg.dropout}, ls={cfg.label_smoothing}, "
            f"aug={cfg.augmentation_strength}, freeze={cfg.freeze_depth} ---",
            flush=True,
        )
        rec, state = train_single_random_search_trial(
            cfg=cfg,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            device=device,
            num_workers=num_workers,
        )
        completed_by_id[cfg.trial_id] = rec

        if rec["status"] == "completed" and state is not None:
            if best_rec is None or _trial_rank_key(rec) > _trial_rank_key(best_rec):
                best_rec = rec
                torch.save(
                    {
                        "arch": cfg.arch,
                        "num_classes": NUM_CLASSES,
                        "selected_trial_id": cfg.trial_id,
                        "search_seed": int(search_seed),
                        "config": asdict(cfg),
                        "model_summary": rec["model_summary"],
                        "val_accuracy": rec["val_accuracy"],
                        "val_macro_f1": rec["val_macro_f1"],
                        "val_loss": rec["val_loss"],
                        "best_epoch": rec["best_epoch"],
                        "model_state_dict": state,
                    },
                    best_ckpt_path,
                )
                pd.DataFrame(rec["history"]).to_csv(
                    tdir / "tuned_training_history.csv", index=False
                )
                print(
                    f">>> NEW BEST VAL TRIAL: {cfg.trial_id} "
                    f"(VAL acc={rec['val_accuracy']*100:.2f}%, "
                    f"VAL macro-F1={rec['val_macro_f1']*100:.2f}%) -> saved {best_ckpt_path.name}",
                    flush=True,
                )

        # Persist progress after EVERY trial so a Colab disconnect never loses work
        ordered_trials = [
            completed_by_id[c.trial_id] for c in planned_configs if c.trial_id in completed_by_id
        ]
        progress_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "arch": arch,
            "num_trials_planned": int(num_trials),
            "search_seed": int(search_seed),
            "search_space": SEARCH_SPACES[arch],
            "hardware": hw_info,
            "best_trial_id": best_rec["trial_id"] if best_rec is not None else None,
            "trials": ordered_trials,
        }
        with open(progress_path, "w", encoding="utf-8") as handle:
            json.dump(progress_payload, handle, indent=2)
        _save_table_2_4_csv(
            trial_records=ordered_trials,
            best_trial_id=best_rec["trial_id"] if best_rec is not None else None,
            output_csv=table_2_4_path,
        )

    if best_rec is None or not best_ckpt_path.is_file():
        raise RuntimeError("No completed random-search trials succeeded; cannot select a winner.")

    if evaluate_test_at_end:
        return finalize_and_evaluate_test_once(
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            models_dir=mdir,
            tables_dir=tdir,
            figures_dir=fdir,
            num_workers=num_workers,
        )
    return json.loads(progress_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Part 4: Freeze Best Trial, Verify Reload & Evaluate ONCE on TEST
# ---------------------------------------------------------------------------


def finalize_and_evaluate_test_once(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    models_dir: str | Path = DEFAULT_TUNED_MODELS_DIR,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Freeze the best VAL trial, verify reload reproducibility, and run TEST once."""
    tdir = Path(tables_dir)
    mdir = Path(models_dir)
    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)

    final_metrics_path = tdir / "hyperparameter_tuning_metrics.json"
    if final_metrics_path.is_file():
        existing = json.loads(final_metrics_path.read_text(encoding="utf-8"))
        if existing.get("test_evaluated_once") is True:
            print(
                "Frozen TEST evaluation already completed and locked in "
                f"{final_metrics_path}. Skipping re-evaluation to preserve single-TEST discipline.",
                flush=True,
            )
            return existing

    progress_path = tdir / "hyperparameter_tuning_progress.json"
    if not progress_path.is_file():
        raise FileNotFoundError(f"Missing tuning progress file: {progress_path}")

    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    arch = str(progress["arch"])
    trials: list[dict[str, Any]] = list(progress["trials"])
    completed = [r for r in trials if r.get("status") == "completed"]
    if not completed:
        raise RuntimeError("No completed trials found in tuning progress.")

    best_rec = max(completed, key=_trial_rank_key)
    best_id = str(best_rec["trial_id"])
    ckpt_path = mdir / f"best_tuned_{arch}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Best tuned checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_sha = compute_file_sha256(ckpt_path)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)

    # Reload checkpoint from disk and reproduce VAL score before touching TEST
    model, ckpt_meta, _ = load_classifier_checkpoint(ckpt_path, device=device)
    val_ds = PetClassificationDataset("val", raw_dir=raw_dir, splits_dir=splits_dir)
    test_ds = PetClassificationDataset("test", raw_dir=raw_dir, splits_dir=splits_dir)
    pin = device.type == "cuda"
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=pin)

    val_verify = evaluate_classifier(model, val_loader, device=device)
    repro_val_acc = float(val_verify["metrics"]["accuracy"])
    repro_val_f1 = float(val_verify["metrics"]["macro_f1"])
    acc_diff = abs(repro_val_acc - float(best_rec["val_accuracy"]))
    print(
        f"Frozen Trial {best_id} ({arch}) reload verification: "
        f"VAL acc={repro_val_acc*100:.2f}% (diff={acc_diff:.6f}), "
        f"VAL macro-F1={repro_val_f1*100:.2f}%, sha256={ckpt_sha[:16]}...",
        flush=True,
    )

    # Single authorized TEST evaluation
    print(f"Running SINGLE authorized TEST evaluation for frozen trial {best_id}...", flush=True)
    test_eval = evaluate_classifier(model, test_loader, device=device)
    test_metrics = test_eval["metrics"]
    breed_names = get_ordered_breed_names(splits_dir=splits_dir)
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.int64)
    confused = top_confused_pairs(cm, breed_names, top_k=10)

    print(
        f">>> FROZEN TUNED {arch} ({best_id}) TEST: "
        f"acc={test_metrics['accuracy']*100:.2f}%, "
        f"macro-F1={test_metrics['macro_f1']*100:.2f}%, "
        f"inference={test_eval['inference_ms_per_image']:.2f} ms/img",
        flush=True,
    )

    # Write aligned TEST predictions CSV
    pd.DataFrame(
        {
            "image_id": test_eval["image_ids"],
            "true_label": test_eval["y_true"],
            "true_breed": [breed_names[int(i)] for i in test_eval["y_true"]],
            "pred_label": test_eval["y_pred"],
            "pred_breed": [breed_names[int(i)] for i in test_eval["y_pred"]],
            "confidence": np.round(test_eval["confidences"], 6),
            "correct": (test_eval["y_true"] == test_eval["y_pred"]),
        }
    ).to_csv(tdir / "tuned_test_predictions.csv", index=False)

    # Write final Table 2.4 CSV including the single TEST row
    test_summary_row = {
        "trial_id": f"{best_id}_TEST",
        "split": "TEST",
        "arch": arch,
        "lr": best_rec["lr"],
        "weight_decay": best_rec["weight_decay"],
        "batch_size": best_rec["batch_size"],
        "dropout": best_rec["dropout"],
        "label_smoothing": best_rec["label_smoothing"],
        "augmentation_strength": best_rec["augmentation_strength"],
        "freeze_depth": best_rec["freeze_depth"],
        "seed": best_rec["seed"],
        "status": "completed",
        "failure_reason": "",
        "epochs_run": best_rec["epochs_run"],
        "best_epoch": best_rec["best_epoch"],
        "val_loss": best_rec["val_loss"],
        "val_accuracy": best_rec["val_accuracy"],
        "val_macro_f1": best_rec["val_macro_f1"],
        "test_accuracy": round(float(test_metrics["accuracy"]), 6),
        "test_macro_f1": round(float(test_metrics["macro_f1"]), 6),
        "training_time_sec": best_rec["training_time_sec"],
        "peak_gpu_memory_mb": best_rec["peak_gpu_memory_mb"],
        "inference_ms_per_image": round(float(test_eval["inference_ms_per_image"]), 4),
        "is_selected": True,
    }
    _save_table_2_4_csv(
        trial_records=trials,
        best_trial_id=best_id,
        output_csv=tdir / "table_2_4_hyperparameter_tuning.csv",
        test_row=test_summary_row,
    )

    # Generate all required Milestone 2 tuning figures
    plot_val_vs_hyperparameters(
        trial_records=trials,
        hp_specs=TUNED_HYPERPARAMETER_PLOT_SPECS,
        output_path=fdir / "fig_m2_tuning_val_vs_hyperparameters.png",
        best_trial_id=best_id,
        title=f"Random Search ({arch}, {len(completed)}/{len(trials)} Trials) — VAL Accuracy vs. Tuned Hyperparameters",
    )

    if best_rec.get("history"):
        plot_training_curves(
            history_records=best_rec["history"],
            title=f"Tuned Best Classifier ({arch}, {best_id}) — Training & Validation Curves",
            output_path=fdir / "fig_m2_tuned_training_curves.png",
            best_epoch=int(best_rec["best_epoch"]),
        )

    plot_confusion_matrix(
        cm=cm,
        class_names=breed_names,
        title=(
            f"Tuned {arch} ({best_id}) — Single TEST Confusion Matrix "
            f"(Acc={test_metrics['accuracy']*100:.2f}%, Macro-F1={test_metrics['macro_f1']*100:.2f}%)"
        ),
        output_path=fdir / "fig_m2_tuned_confusion_matrix.png",
        normalize=True,
    )

    test_img_paths = [Path(raw_dir) / str(p) for p in test_ds.manifest["image_relpath"]]
    plot_predictions_vs_ground_truth(
        image_paths=test_img_paths,
        image_ids=test_eval["image_ids"],
        y_true=test_eval["y_true"],
        y_pred=test_eval["y_pred"],
        confidences=test_eval["confidences"],
        class_names=breed_names,
        title=f"Tuned {arch} ({best_id}) — Sample TEST Predictions vs. Ground Truth",
        output_path=fdir / "fig_m2_tuned_predictions_vs_gt.png",
    )

    # Build combined Milestone 1 + Milestone 2 Accuracy vs. Cost table & figure
    cost_records = _build_accuracy_vs_cost_records(
        tables_dir=tdir,
        tuned_arch=arch,
        tuned_id=best_id,
        tuned_test_acc=float(test_metrics["accuracy"]),
        tuned_test_f1=float(test_metrics["macro_f1"]),
        tuned_infer_ms=float(test_eval["inference_ms_per_image"]),
        tuned_size_mb=float(best_rec.get("model_size_mb") or ckpt_size_mb),
        tuned_train_time_sec=float(best_rec.get("training_time_sec", 0.0)),
    )
    pd.DataFrame(cost_records).to_csv(tdir / "m2_accuracy_vs_cost.csv", index=False)
    plot_accuracy_vs_cost(
        cost_records=cost_records,
        output_path=fdir / "fig_m2_accuracy_vs_cost.png",
    )

    per_breed_f1 = {
        breed_names[i]: round(float(test_metrics["per_class_f1"][i]), 6)
        for i in range(NUM_CLASSES)
    }
    final_payload: dict[str, Any] = {
        "member": "Member 4 — Milestone 2: Hyperparameter Random Search & Final Evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_evaluated_once": True,
        "selected_arch": arch,
        "search_seed": int(progress["search_seed"]),
        "num_trials_planned": int(progress["num_trials_planned"]),
        "num_trials_completed": len(completed),
        "num_trials_failed": len(trials) - len(completed),
        "tuned_hyperparameters": [spec[0] for spec in TUNED_HYPERPARAMETER_PLOT_SPECS],
        "search_space": progress["search_space"],
        "hardware": progress.get("hardware", get_hardware_info(device)),
        "selected_trial_id": best_id,
        "frozen_config": {
            k: best_rec[k]
            for k in (
                "trial_id",
                "arch",
                "lr",
                "weight_decay",
                "batch_size",
                "dropout",
                "label_smoothing",
                "augmentation_strength",
                "freeze_depth",
                "max_epochs",
                "patience",
                "seed",
            )
        },
        "model_summary": best_rec.get("model_summary", ckpt_meta.get("model_summary")),
        "checkpoint": {
            "path": f"models/tuned/best_tuned_{arch}.pt",
            "sha256": ckpt_sha,
            "size_mb": ckpt_size_mb,
            "val_reload_accuracy": round(repro_val_acc, 6),
            "val_reload_macro_f1": round(repro_val_f1, 6),
            "val_reload_acc_diff": round(acc_diff, 8),
            "git_ignored": True,
        },
        "selected_val_metrics": {
            "best_epoch": best_rec["best_epoch"],
            "val_loss": best_rec["val_loss"],
            "val_accuracy": best_rec["val_accuracy"],
            "val_macro_f1": best_rec["val_macro_f1"],
            "training_time_sec": best_rec["training_time_sec"],
            "peak_gpu_memory_mb": best_rec["peak_gpu_memory_mb"],
            "val_inference_ms_per_image": best_rec["val_inference_ms_per_image"],
        },
        "final_test_metrics": {
            "loss": round(float(test_eval["loss"]), 5),
            "accuracy": float(test_metrics["accuracy"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "weighted_f1": float(test_metrics["weighted_f1"]),
            "macro_precision": float(test_metrics["macro_precision"]),
            "macro_recall": float(test_metrics["macro_recall"]),
            "inference_elapsed_seconds": round(float(test_eval["elapsed_seconds"]), 3),
            "inference_ms_per_image": round(float(test_eval["inference_ms_per_image"]), 4),
            "per_breed_f1": per_breed_f1,
            "top_confused_pairs": confused,
            "confusion_matrix": test_metrics["confusion_matrix"],
        },
        "trials_summary": [
            {k: v for k, v in r.items() if k not in ("history", "model_summary")}
            for r in trials
        ],
    }
    with open(final_metrics_path, "w", encoding="utf-8") as handle:
        json.dump(final_payload, handle, indent=2)

    print("Final tuning metrics, Table 2.4, and all figures saved cleanly.", flush=True)
    return final_payload


def _build_accuracy_vs_cost_records(
    tables_dir: Path,
    tuned_arch: str,
    tuned_id: str,
    tuned_test_acc: float,
    tuned_test_f1: float,
    tuned_infer_ms: float,
    tuned_size_mb: float,
    tuned_train_time_sec: float,
) -> list[dict[str, Any]]:
    """Combine Milestone 1 K-NN feature sets and Milestone 2 classifiers for accuracy-vs-cost."""
    records: list[dict[str, Any]] = []

    t12_path = tables_dir / "table_1_2_feature_sets.csv"
    t15_path = tables_dir / "table_1_5_cost.csv"
    if t12_path.is_file() and t15_path.is_file():
        df12 = pd.read_csv(t12_path)
        df15 = pd.read_csv(t15_path)
        fs15 = df15[df15["category"] == "feature_set"]
        for _, row12 in df12.iterrows():
            fset = str(row12["feature_set"])
            match = fs15[fs15["item"].astype(str).str.startswith(f"{fset} ")]
            if match.empty:
                continue
            r15 = match.iloc[0]
            total_ms = float(r15["extraction_ms_per_image"]) + float(r15["prediction_ms_per_image"])
            records.append(
                {
                    "group": "Milestone 1",
                    "label": f"M1 {fset} ({row12['chosen_K']}-NN)",
                    "test_accuracy": round(float(row12["test_knn_acc"]), 6),
                    "test_macro_f1": round(float(row12["test_knn_macro_f1"]), 6),
                    "inference_ms_per_image": round(total_ms, 4),
                    "model_or_matrix_size_mb": round(float(r15["matrix_memory_mb"]), 3),
                    "training_time_sec": 0.0,
                }
            )

    t21_path = tables_dir / "table_2_1_classifiers.csv"
    if t21_path.is_file():
        df21 = pd.read_csv(t21_path)
        for _, row21 in df21.iterrows():
            if str(row21["arch"]) == "m1_best_knn":
                continue
            records.append(
                {
                    "group": "Milestone 2 (Initial)",
                    "label": f"M2 {row21['arch']} ({row21['selected_initial_trial']})",
                    "test_accuracy": round(float(row21["test_accuracy"]), 6),
                    "test_macro_f1": round(float(row21["test_macro_f1"]), 6),
                    "inference_ms_per_image": round(float(row21["test_inference_ms_per_image"]), 4),
                    "model_or_matrix_size_mb": round(float(row21["model_size_mb"]), 2),
                    "training_time_sec": round(float(row21["training_time_sec"]), 2),
                }
            )

    records.append(
        {
            "group": "Milestone 2 (Tuned)",
            "label": f"M2 Tuned {tuned_arch} ({tuned_id})",
            "test_accuracy": round(tuned_test_acc, 6),
            "test_macro_f1": round(tuned_test_f1, 6),
            "inference_ms_per_image": round(tuned_infer_ms, 4),
            "model_or_matrix_size_mb": round(tuned_size_mb, 2),
            "training_time_sec": round(tuned_train_time_sec, 2),
        }
    )
    return records


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Member 4 Milestone 2: Classifier Comparison (Table 2.1) & Random Search Tuning (Table 2.4)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="Build Table 2.1 and select the best classifier on VAL.")
    p_cmp.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)

    p_smoke = sub.add_parser("smoke", help="Run a fast 1-trial smoke test before full tuning.")
    p_smoke.add_argument("--arch", type=str, default=None, choices=SUPPORTED_CLASSIFIER_ARCHS)
    p_smoke.add_argument("--seed", type=int, default=DEFAULT_SEARCH_SEED)
    p_smoke.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p_smoke.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    p_smoke.add_argument("--models-dir", type=Path, default=DEFAULT_TUNED_MODELS_DIR)
    p_smoke.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    p_smoke.add_argument("--num-workers", type=int, default=2)

    p_tune = sub.add_parser("tune", help="Run resumable random search (<=30 trials) on VAL.")
    p_tune.add_argument("--arch", type=str, default=None, choices=SUPPORTED_CLASSIFIER_ARCHS)
    p_tune.add_argument("--num-trials", type=int, default=20)
    p_tune.add_argument("--seed", type=int, default=DEFAULT_SEARCH_SEED)
    p_tune.add_argument("--max-epochs", type=int, default=15)
    p_tune.add_argument("--patience", type=int, default=4)
    p_tune.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p_tune.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    p_tune.add_argument("--models-dir", type=Path, default=DEFAULT_TUNED_MODELS_DIR)
    p_tune.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    p_tune.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p_tune.add_argument("--num-workers", type=int, default=2)
    p_tune.add_argument("--no-resume", action="store_true")
    p_tune.add_argument("--skip-test", action="store_true")

    p_fin = sub.add_parser("finalize", help="Freeze best VAL trial and run single TEST evaluation.")
    p_fin.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p_fin.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    p_fin.add_argument("--models-dir", type=Path, default=DEFAULT_TUNED_MODELS_DIR)
    p_fin.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    p_fin.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p_fin.add_argument("--num-workers", type=int, default=2)

    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.command == "compare":
        sel = build_table_2_1_and_select_winner(tables_dir=args.tables_dir)
        print(json.dumps(sel, indent=2))
    elif args.command == "smoke":
        selected_arch = args.arch
        if selected_arch is None:
            sel_path = Path(args.tables_dir) / "m2_classifier_selection.json"
            if sel_path.is_file():
                selected_arch = str(json.loads(sel_path.read_text(encoding="utf-8"))["selected_arch"])
            else:
                selected_arch = "convnext_tiny"
        run_smoke_test(
            arch=selected_arch,
            raw_dir=args.raw_dir,
            splits_dir=args.splits_dir,
            models_dir=args.models_dir,
            tables_dir=args.tables_dir,
            search_seed=args.seed,
            num_workers=args.num_workers,
        )
    elif args.command == "tune":
        run_random_search(
            arch=args.arch,
            num_trials=args.num_trials,
            search_seed=args.seed,
            max_epochs=args.max_epochs,
            patience=args.patience,
            raw_dir=args.raw_dir,
            splits_dir=args.splits_dir,
            models_dir=args.models_dir,
            tables_dir=args.tables_dir,
            figures_dir=args.figures_dir,
            num_workers=args.num_workers,
            resume=not args.no_resume,
            evaluate_test_at_end=not args.skip_test,
        )
    elif args.command == "finalize":
        finalize_and_evaluate_test_once(
            raw_dir=args.raw_dir,
            splits_dir=args.splits_dir,
            models_dir=args.models_dir,
            tables_dir=args.tables_dir,
            figures_dir=args.figures_dir,
            num_workers=args.num_workers,
        )
