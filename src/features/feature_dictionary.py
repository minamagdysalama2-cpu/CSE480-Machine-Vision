from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.features.feature_matrix import EXPECTED_COUNTS, EXPECTED_DIMS, SPLITS

# Detailed sub-feature breakdown within handcrafted (2,100 dims)
# Color (108) + LBP (170) + GLCM (40) + HOG block (1,764) + HOG pooled (18) = 2,100
HANDCRAFTED_SUBGROUPS: list[dict[str, Any]] = [
    {
        "name": "color",
        "dim": 108,
        "description": "Handcrafted color features (RGB/HSV moments, RGB histograms, Hue histogram).",
    },
    {
        "name": "lbp",
        "dim": 170,
        "description": "Uniform Local Binary Patterns (LBP, R=1, P=8) global + 4x4 grid histograms.",
    },
    {
        "name": "glcm",
        "dim": 40,
        "description": "Gray-Level Co-occurrence Matrix (GLCM) texture statistics (d=1,2; angles=0,45,90,135).",
    },
    {
        "name": "hog_block",
        "dim": 1764,
        "description": "L2-Hys block-normalized Histogram of Oriented Gradients (16x16 cells, 2x2 blocks, 9 bins).",
    },
    {
        "name": "hog_pooled",
        "dim": 18,
        "description": "Global spatial mean- and max-pooled L2-normalized cell HOG orientation bins.",
    },
]


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def build_feature_dictionary(
    features_root: str | Path = "features",
    splits_root: str | Path = "data/splits",
    output_path: str | Path = "features/combined/feature_dictionary.json",
) -> dict[str, Any]:
    f_root = Path(features_root)
    s_root = Path(splits_root)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    split_meta = _safe_load_json(s_root / "split_metadata.json")
    prep_cfg = _safe_load_json(s_root / "preprocessing_config.json")
    combined_meta = _safe_load_json(out_file.parent / "combined_metadata.json")
    hc_meta = _safe_load_json(f_root / "handcrafted" / "metadata.json")
    bovw_meta = _safe_load_json(f_root / "bovw" / "bovw_metadata.json")
    vit_meta = _safe_load_json(f_root / "transformer" / "train_metadata.json")

    entries: list[dict[str, Any]] = []
    cursor = 0

    # 1. Handcrafted sub-blocks
    hc_total_check = sum(item["dim"] for item in HANDCRAFTED_SUBGROUPS)
    if hc_total_check != EXPECTED_DIMS["handcrafted"]:
        raise ValueError(
            f"Handcrafted subgroup sum ({hc_total_check}) != {EXPECTED_DIMS['handcrafted']}."
        )

    for sub in HANDCRAFTED_SUBGROUPS:
        start = cursor
        end = start + int(sub["dim"])
        entries.append(
            {
                "id": f"handcrafted.{sub['name']}",
                "family": "handcrafted",
                "subgroup": sub["name"],
                "start_idx": start,
                "end_idx": end,
                "dim": int(sub["dim"]),
                "description": sub["description"],
                "source_files": {
                    split: f"features/handcrafted/{split}_all.npy" for split in SPLITS
                },
            }
        )
        cursor = end

    # 2. BoVW block
    bovw_start = cursor
    bovw_end = bovw_start + EXPECTED_DIMS["bovw"]
    entries.append(
        {
            "id": "bovw.histogram",
            "family": "bovw",
            "subgroup": "visual_word_histogram",
            "start_idx": bovw_start,
            "end_idx": bovw_end,
            "dim": EXPECTED_DIMS["bovw"],
            "description": "Bag of Visual Words (BoVW) L1-normalized visual word histogram (K=100, MiniBatchKMeans on SIFT).",
            "source_files": {
                split: f"features/bovw/{split}_histograms.npy" for split in SPLITS
            },
        }
    )
    cursor = bovw_end

    # 3. Transformer block
    vit_start = cursor
    vit_end = vit_start + EXPECTED_DIMS["transformer"]
    entries.append(
        {
            "id": "transformer.vit_b_16_embedding",
            "family": "transformer",
            "subgroup": "encoder_output",
            "start_idx": vit_start,
            "end_idx": vit_end,
            "dim": EXPECTED_DIMS["transformer"],
            "description": "Pretrained ViT-B/16 (IMAGENET1K_V1) encoder representation before classification head (224x224).",
            "source_files": {
                split: f"features/transformer/{split}_features.npy" for split in SPLITS
            },
        }
    )
    cursor = vit_end

    total_dims = sum(EXPECTED_DIMS.values())
    if cursor != total_dims:
        raise ValueError(f"Final cursor ({cursor}) != total_dims ({total_dims}).")

    # Build per-column feature dictionary (all 2,968 columns, 0-indexed)
    columns: list[dict[str, Any]] = []
    if hc_meta and isinstance(hc_meta.get("features"), list) and len(hc_meta["features"]) == EXPECTED_DIMS["handcrafted"]:
        for idx, item in enumerate(hc_meta["features"]):
            columns.append(
                {
                    "index": idx,
                    "name": str(item["name"]),
                    "method": str(item["method"]),
                    "computation": str(item["computation"]),
                    "preprocessing": item["preprocessing"],
                    "resolution": item["resolution"],
                }
            )
    else:
        hc_cursor = 0
        for sub in HANDCRAFTED_SUBGROUPS:
            for local_i in range(int(sub["dim"])):
                columns.append(
                    {
                        "index": hc_cursor,
                        "name": f"handcrafted_{sub['name']}_{local_i:04d}",
                        "method": f"handcrafted_{sub['name']}",
                        "computation": sub["description"],
                        "preprocessing": prep_cfg if prep_cfg else {"resolution": [128, 128], "operation": "contrast_stretch"},
                        "resolution": [128, 128],
                    }
                )
                hc_cursor += 1

    bovw_preproc = {
        "resize": [224, 224],
        "color": "RGB->grayscale",
        "descriptor": "OpenCV SIFT (128-D, max 200/image for TRAIN vocab fitting)",
        "normalization": "L1-normalized histogram",
    }
    bovw_k = EXPECTED_DIMS["bovw"]
    bovw_algo = bovw_meta.get("kmeans_algorithm", "MiniBatchKMeans") if bovw_meta else "MiniBatchKMeans"
    bovw_seed = bovw_meta.get("seed", 42) if bovw_meta else 42
    for word_idx in range(bovw_k):
        columns.append(
            {
                "index": bovw_start + word_idx,
                "name": f"bovw_sift_word_{word_idx:03d}",
                "method": "bovw_sift",
                "computation": (
                    f"L1-normalized BoVW histogram frequency for visual word {word_idx}/{bovw_k} "
                    f"({bovw_algo} on TRAIN SIFT descriptors, K={bovw_k}, seed={bovw_seed})"
                ),
                "preprocessing": bovw_preproc,
                "resolution": [224, 224],
            }
        )

    vit_preproc = {
        "resize": [224, 224],
        "normalization": "ImageNet ViT_B_16_Weights.IMAGENET1K_V1.transforms()",
    }
    vit_dim = EXPECTED_DIMS["transformer"]
    vit_model = vit_meta.get("model", "vit_b_16") if vit_meta else "vit_b_16"
    vit_weights = vit_meta.get("weights", "IMAGENET1K_V1") if vit_meta else "IMAGENET1K_V1"
    for dim_idx in range(vit_dim):
        columns.append(
            {
                "index": vit_start + dim_idx,
                "name": f"transformer_{vit_model}_dim_{dim_idx:03d}",
                "method": f"frozen_{vit_model}",
                "computation": (
                    f"Frozen {vit_model} ({vit_weights}) encoder embedding dimension "
                    f"{dim_idx}/{vit_dim} before classification head"
                ),
                "preprocessing": vit_preproc,
                "resolution": [224, 224],
            }
        )

    if len(columns) != total_dims:
        raise ValueError(f"Column dictionary count ({len(columns)}) != total_dims ({total_dims}).")

    dictionary: dict[str, Any] = {
        "schema_version": "1.1",
        "index_convention": "0-based (0 to total_dimensions - 1)",
        "dataset": {
            "name": "Oxford-IIIT Pet",
            "num_classes": 37,
            "split_counts": EXPECTED_COUNTS,
            "random_seed": split_meta.get("random_seed") if split_meta else 42,
        },
        "preprocessing": prep_cfg
        if prep_cfg
        else {
            "resolution": [128, 128],
            "operation": "contrast_stretch",
        },
        "combined_matrix": {
            "total_dimensions": total_dims,
            "dtype": "float32",
            "family_slices": combined_meta.get("slices")
            if combined_meta
            else {
                "handcrafted": [0, 2100],
                "bovw": [2100, 2200],
                "transformer": [2200, 2968],
            },
            "split_files": {
                split: {
                    "features": f"features/combined/{split}_all_features.npy",
                    "labels": f"features/combined/{split}_labels.npy",
                    "image_ids": f"features/combined/{split}_image_ids.npy",
                }
                for split in SPLITS
            },
        },
        "entries": entries,
        "columns": columns,
        "upstream_metadata_present": {
            "split_metadata": split_meta is not None,
            "preprocessing_config": prep_cfg is not None,
            "combined_metadata": combined_meta is not None,
            "handcrafted_metadata": hc_meta is not None,
            "bovw_metadata": bovw_meta is not None,
            "transformer_train_metadata": vit_meta is not None,
        },
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(dictionary, f, indent=2)

    return dictionary


if __name__ == "__main__":
    d = build_feature_dictionary()
    print(f"Saved feature dictionary with {len(d['entries'])} entries; total_dims={d['combined_matrix']['total_dimensions']}.")
    for item in d["entries"]:
        print(f"  - {item['id']:32s} [{item['start_idx']:4d} : {item['end_idx']:4d}] (dim={item['dim']})")
