from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.features.feature_matrix import EXPECTED_COUNTS, EXPECTED_DIMS, SPLITS

# Detailed sub-feature breakdown within handcrafted (2,100 dims)
# Color (108) + LBP (170) + GLCM (40) + HOG (1,782) = 2,100
HANDCRAFTED_SUBGROUPS: list[dict[str, Any]] = [
    {
        "name": "color",
        "dim": 108,
        "description": "Handcrafted color features (color histogram / grid / color descriptors).",
    },
    {
        "name": "lbp",
        "dim": 170,
        "description": "Local Binary Patterns (LBP) texture features.",
    },
    {
        "name": "glcm",
        "dim": 40,
        "description": "Gray-Level Co-occurrence Matrix (GLCM) texture statistics.",
    },
    {
        "name": "hog",
        "dim": 1782,
        "description": "Histogram of Oriented Gradients (HOG) shape/edge descriptors.",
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

    dictionary: dict[str, Any] = {
        "schema_version": "1.0",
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
