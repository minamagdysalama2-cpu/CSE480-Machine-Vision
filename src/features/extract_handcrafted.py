import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from src.data.dataset_loader import OxfordPetDataset
from src.preprocessing import PreprocessingConfig, preprocess_image
from src.features.color_features import extract_color_features, get_color_feature_names
from src.features.lbp_features import extract_lbp_features, get_lbp_feature_names
from src.features.glcm_features import extract_glcm_features, get_glcm_feature_names
from src.features.hog_features import extract_hog_components, get_hog_feature_names


def extract_split(
    dataset: OxfordPetDataset,
    preproc_cfg: PreprocessingConfig,
) -> Dict[str, np.ndarray]:
    n = len(dataset)
    color_list, lbp_list, glcm_list, hog_block_list, hog_pooled_list = [], [], [], [], []
    labels = np.empty(n, dtype=np.int64)
    image_ids: List[str] = []

    t_color = t_lbp = t_glcm = t_hog = 0.0

    for idx in range(n):
        sample = dataset[idx]
        if hasattr(sample, "image"):
            raw_img = sample.image
            label = int(sample.label)
            img_id = str(getattr(sample, "image_id", idx))
        elif isinstance(sample, dict):
            raw_img = sample["image"]
            label = int(sample["label"])
            img_id = str(sample.get("image_id", idx))
        else:
            raw_img, label = sample[0], int(sample[1])
            img_id = str(sample[2]) if len(sample) > 2 else str(idx)

        img_np = np.asarray(raw_img)
        proc_img = preprocess_image(img_np, preproc_cfg)

        t0 = time.perf_counter()
        c_vec = extract_color_features(proc_img)
        t_color += time.perf_counter() - t0

        t0 = time.perf_counter()
        l_vec = extract_lbp_features(proc_img)
        t_lbp += time.perf_counter() - t0

        t0 = time.perf_counter()
        g_vec = extract_glcm_features(proc_img)
        t_glcm += time.perf_counter() - t0

        t0 = time.perf_counter()
        h_dict = extract_hog_components(proc_img)
        t_hog += time.perf_counter() - t0

        color_list.append(c_vec)
        lbp_list.append(l_vec)
        glcm_list.append(g_vec)
        hog_block_list.append(h_dict["hog_block"])
        hog_pooled_list.append(h_dict["hog_pooled"])
        labels[idx] = label
        image_ids.append(img_id)

    X_color = np.vstack(color_list).astype(np.float32)
    X_lbp = np.vstack(lbp_list).astype(np.float32)
    X_glcm = np.vstack(glcm_list).astype(np.float32)
    X_hog_block = np.vstack(hog_block_list).astype(np.float32)
    X_hog_pooled = np.vstack(hog_pooled_list).astype(np.float32)
    X_hog_all = np.hstack([X_hog_block, X_hog_pooled]).astype(np.float32)
    X_all = np.hstack([X_color, X_lbp, X_glcm, X_hog_all]).astype(np.float32)

    timings_ms = {
        "color": (t_color / n) * 1000.0,
        "lbp": (t_lbp / n) * 1000.0,
        "glcm": (t_glcm / n) * 1000.0,
        "hog": (t_hog / n) * 1000.0,
        "all_handcrafted": ((t_color + t_lbp + t_glcm + t_hog) / n) * 1000.0,
    }

    return {
        "color": X_color,
        "lbp": X_lbp,
        "glcm": X_glcm,
        "hog_block": X_hog_block,
        "hog_pooled": X_hog_pooled,
        "hog": X_hog_all,
        "all": X_all,
        "labels": labels,
        "image_ids": np.array(image_ids, dtype=object),
        "timings_ms": timings_ms,
    }


def main() -> None:
    out_dir = Path("features/handcrafted")
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    preproc_cfg = PreprocessingConfig.load_json("data/splits/preprocessing_config.json")
    preproc_summary = {
        "resize": [128, 128],
        "contrast": "contrast_stretch (2-98%, per_channel)",
        "config_path": "data/splits/preprocessing_config.json",
    }

    timing_rows = []
    for split in ["train", "val", "test"]:
        ds = OxfordPetDataset(split=split, transform=None)
        res = extract_split(ds, preproc_cfg)

        for key in ["color", "lbp", "glcm", "hog_block", "hog_pooled", "hog", "all"]:
            arr = res[key]
            assert np.all(np.isfinite(arr)), f"Non-finite values found in {split}/{key}"
            np.save(out_dir / f"{split}_{key}.npy", arr)

        np.save(out_dir / f"{split}_labels.npy", res["labels"])
        np.save(out_dir / f"{split}_image_ids.npy", res["image_ids"])

        for desc_name, ms_per_img in res["timings_ms"].items():
            timing_rows.append({
                "split": split,
                "num_images": len(ds),
                "descriptor": desc_name,
                "ms_per_image": round(ms_per_img, 4),
            })
        print(f"[{split.upper()}] Extracted {len(ds)} images -> X_all shape = {res['all'].shape}")

    pd.DataFrame(timing_rows).to_csv(tables_dir / "handcrafted_extraction_timing.csv", index=False)

    feature_entries = []
    blocks = [
        ("handcrafted_color", get_color_feature_names()),
        ("handcrafted_lbp", get_lbp_feature_names()),
        ("handcrafted_glcm", get_glcm_feature_names()),
        ("handcrafted_hog", get_hog_feature_names(image_size=(128, 128))),
    ]
    col_idx = 0
    for method_name, items in blocks:
        for fname, formula in items:
            feature_entries.append({
                "index": col_idx,
                "name": fname,
                "method": method_name,
                "computation": formula,
                "preprocessing": preproc_summary,
                "resolution": [128, 128],
            })
            col_idx += 1

    metadata = {
        "total_features": col_idx,
        "splits": {"train": 2944, "val": 736, "test": 3669},
        "families": {
            "color": {"start": 0, "end": 108, "dim": 108},
            "lbp": {"start": 108, "end": 278, "dim": 170},
            "glcm": {"start": 278, "end": 318, "dim": 40},
            "hog_block": {"start": 318, "end": 2082, "dim": 1764},
            "hog_pooled": {"start": 2082, "end": 2100, "dim": 18},
            "hog": {"start": 318, "end": 2100, "dim": 1782},
        },
        "features": feature_entries,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata.json with {col_idx} documented features.")


if __name__ == "__main__":
    main()
