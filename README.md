# CSE480 — Machine Vision Project

Image recognition, classification, and segmentation on the **Oxford-IIIT Pet** dataset (37 cat and dog breeds, 7,349 images with trimap segmentation masks).

---

## Project Structure

- `data/` — Raw dataset (`data/raw/`, git-ignored) and official team split manifests (`data/splits/`)
- `src/` — Reusable Python implementation
  - `src/data/` — Shared dataset contract, manifest loader (`dataset_loader.py`), and split generator (`split_dataset.py`)
  - `src/preprocessing/` — From-scratch spatial filters (`filters.py`), histogram/contrast methods (`histogram.py`), intensity normalization (`normalization.py`), resizing & unified config (`resizing.py`), and Table 1.1 study (`experiments.py`)
  - `src/features/`, `src/selection/`, `src/classifiers/`, `src/classification/`, `src/segmentation/`, `src/evaluation/`
- `tests/` — Automated pytest checks (`test_data_loader.py`, `test_preprocessing.py`, etc.)
- `features/` — Cached feature matrices (`.npy`) and feature dictionary JSON
- `results/` — Experimental CSV tables (`results/tables/`) and figures (`results/figures/`)
- `notebooks/` — Exploration, preprocessing experiments, and milestone demonstrations
- `report/` — Milestone 1 & Milestone 2 reports

---

## Shared Team Contract (Environment, Dataset & Splits)

### 1. Software Environment & Hardware
Tested environment (Milestone 1):
- **Python:** `3.13.5`
- **Core packages:** `numpy 2.5.5`, `opencv-python 5.1.0.95`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `scikit-image 0.26.0`, `Pillow 13.0.0`, `matplotlib 3.11.2`, `pytest 9.2.0`
- **Hardware:** Windows 64-bit, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, CUDA 13.2 driver)

Install Milestone 1 dependencies:
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
```

Verify environment and dataset interface (batch-of-four check):
```bash
python -m src.data.dataset_loader
```

### 2. Shared Dataset Conventions (`src/data/dataset_loader.py`)
All team members must import constants and manifests from `src.data` rather than redefining local mappings:
- **Raw dataset location:** `data/raw/oxford-iiit-pet/` (`images/` and `annotations/`) — kept out of Git.
- **Image format:** 3-channel **RGB**, `np.uint8` in `[0, 255]` (`H × W × 3`), loaded via `PIL.Image.open(...).convert("RGB")`.
- **Image ID convention:** Exact official stem without extension (e.g., `Abyssinian_100`, `yorkshire_terrier_98`).
- **Breed labels:** 37 classes, 0-indexed `0..36` (`official_class_id - 1`), stored canonically in `data/splits/breed_mapping.json`.
- **Trimap masks:** Raw PNG values `{1: pet, 2: background, 3: border}` mapped to 0-indexed `uint8` `{0: pet, 1: background, 2: border}` via `zero_indexed_mask = raw_mask - 1`. Mask resizing always uses nearest-neighbour (`resize_mask`, `cv2.INTER_NEAREST`).

### 3. Official TRAIN / VAL / TEST Split (`data/splits/`)
Generated once from official Oxford-IIIT Pet `annotations/trainval.txt` and `annotations/test.txt` using breed-stratified splitting (`val_ratio=0.20`, `seed=42`) while keeping official `test.txt` **100% untouched** as `TEST`:

| Split | Samples | Classes | Ordering & Policy | Manifest Files |
|---|---:|---:|---|---|
| **TRAIN** | 2,944 | 37 | Relative order of `trainval.txt` (80% stratified) | `data/splits/train.csv`, `train_ids.txt` |
| **VAL** | 736 | 37 | Relative order of `trainval.txt` (20% stratified) | `data/splits/val.csv`, `val_ids.txt` |
| **TEST** | 3,669 | 37 | Exact official `test.txt` order (untouched during dev) | `data/splits/test.csv`, `test_ids.txt` |
| **Total** | **7,349** | **37** | **Zero overlap across all splits** | `breed_mapping.json`, `split_metadata.json` |

> **Rule:** Never create a separate train/val split. Fit all scalers, vocabularies, mRMR selectors, and classifiers on `TRAIN` only; tune/select on `VAL`; evaluate once on `TEST`.

---

## Member 1 — Milestone 1 Handoff (Dataset & Preprocessing)

### Agreed Preprocessing Configuration (Frozen for Milestone 1)
Selected strictly by **1-NN VAL accuracy** in the controlled one-change-at-a-time study (`results/tables/table_1_1_preprocessing.csv`, 16 experiments, fixed 216-D handcrafted descriptor + from-scratch NumPy Euclidean 1-NN standardized on `TRAIN`):

- **Resolution:** `128 × 128` (`interpolation="auto"`: `INTER_AREA` downscale / `INTER_LINEAR` upscale)
- **Operation:** `contrast_stretch` (`lower_percentile=2.0`, `upper_percentile=98.0`, `mode="per_channel"`)
- **Validation Performance:** **14.95% VAL accuracy** (vs. 13.86% unpreprocessed baseline at `128×128`, 13.45% at `96×96`, 12.50% at `64×64`; random chance = 2.70%) and **14.25% VAL macro-F1**, at **3.07 ms/image** total preprocessing + descriptor time.
- **Saved Config:** `data/splits/preprocessing_config.json` (also mirrored in `results/tables/selected_preprocessing_config.json`).

### How Teammates (Members 2, 3, 4, 5) Use Member 1's Interface
```python
from src.data import OxfordPetDataset, load_breed_mapping
from src.preprocessing import PreprocessingConfig, preprocess_image

cfg = PreprocessingConfig.load_json("data/splits/preprocessing_config.json")

train_ds = OxfordPetDataset("train", transform=lambda img: preprocess_image(img, cfg))
val_ds   = OxfordPetDataset("val",   transform=lambda img: preprocess_image(img, cfg))
test_ds  = OxfordPetDataset("test",  transform=lambda img: preprocess_image(img, cfg))

sample = train_ds[0]
# sample.index, sample.image_id, sample.breed_name, sample.label (0..36),
# sample.species ("cat"/"dog"), sample.image (128, 128, 3) uint8 RGB
```

### Reproducibility & Verification Commands
```bash
# 1. Regenerate official split manifests (requires extracted data/raw/oxford-iiit-pet/)
python -m src.data.split_dataset

# 2. Run environment & batch-of-four interface check
python -m src.data.dataset_loader

# 3. Run full Table 1.1 preprocessing & resolution study + generate all figures
python -m src.preprocessing.experiments

# 4. Run Member 1 automated test suite
pytest -v tests/test_data_loader.py tests/test_preprocessing.py
```

### Generated Member 1 Outputs
- **Splits & Config (`data/splits/`):** `train.csv`, `val.csv`, `test.csv`, `train_ids.txt`, `val_ids.txt`, `test_ids.txt`, `breed_mapping.json`, `split_metadata.json`, `preprocessing_config.json`
- **Tables (`results/tables/`):** `table_1_1_preprocessing.csv`, `selected_preprocessing_config.json`, `member1_experiment_log.json`
- **Figures (`results/figures/`):**
  - `fig_01_dataset_samples_trimaps.png`
  - `fig_02_split_class_distribution.png`
  - `fig_03_synthetic_filter_verification.png`
  - `fig_04_preprocessing_before_after_histograms.png`
  - `fig_04b_histogram_edge_cases.png`
  - `fig_05_preprocessing_val_accuracy.png`
- **Notebooks (`notebooks/`):** `01_dataset_exploration.ipynb`, `02_preprocessing_experiments.ipynb` (executed with outputs embedded)

---

## Member 3 — Milestone 1 Handoff (Transformer Features & BoVW)

### Frozen Transformer Configuration
- **Backbone:** torchvision ViT-B/16 with the pinned `ViT_B_16_Weights.IMAGENET1K_V1` weights.
- **Input:** 224 × 224 with the ImageNet normalization supplied by the selected weights.
- **Feature:** The original classification head is removed; the frozen backbone runs in evaluation mode and returns one 768-dimensional vector per image.
- **Efficiency:** Reuse one initialized backbone across splits and process images in batches; feature matrices are preallocated to avoid retaining and concatenating duplicate batches.
- **Implementation:** `src/features/transformer_features.py` (`build_transformer_backbone`, `extract_image_feature`, `extract_transformer_features`).

### SIFT Bag-of-Visual-Words Configuration
- **Descriptors:** RGB images are resized to 224 × 224, converted to grayscale, and processed with OpenCV SIFT. At most 200 descriptors per TRAIN image are used to fit the vocabulary; all descriptors are used to create each split's histograms.
- **Vocabulary:** K-means is fitted on TRAIN only (`seed=42`, `n_init=10`, `max_iter=300` by default). `select_bovw_vocabulary_size_from_paths(...)` compares sizes `100`, `200`, and `500` using a caller-supplied TRAIN/VAL classifier scorer without loading all images into memory; it can save the scores as JSON and CSV.
- **Efficiency:** Candidate scoring makes one full-descriptor pass over TRAIN and VAL, reusing each image's descriptors across all vocabulary sizes instead of rescanning the splits for every candidate.
- **Histograms:** Assign descriptors from TRAIN, VAL, and TEST to the fixed vocabulary and L1-normalize each nonempty histogram. An image without descriptors receives an all-zero histogram.
- **Visualization:** `visualize_sift_keypoints(...)` returns an RGB 224 × 224 image with detected keypoints.
- **Implementation:** `src/features/bovw_features.py` (`sift_descriptors`, `fit_bovw_vocabulary`, `select_bovw_vocabulary_size_from_paths`, `compute_bovw_histogram`, `extract_bovw_features_from_paths`).

### How Teammates Use Member 3's Interface
Use the shared split manifests and preserve their image order. The transformer extractor takes image paths, image IDs, and labels for one split:
```python
from src.data import OxfordPetDataset
from src.features.transformer_features import extract_transformer_features

split = "train"
dataset = OxfordPetDataset(split)
image_paths = [
    dataset.raw_dir / relpath
    for relpath in dataset.manifest["image_relpath"]
]
metadata = extract_transformer_features(
    image_paths=image_paths,
    image_ids=dataset.get_image_ids(),
    labels=dataset.get_labels(),
    split=split,
    cache_dir="features/transformer",
)
```

For BoVW, pass aligned image-path, ID, and label dictionaries to `extract_bovw_features_from_paths(...)`. It fits the vocabulary on `TRAIN` and uses that unchanged vocabulary to create all three histogram matrices. Call `select_bovw_vocabulary_size_from_paths(...)` first when comparing the candidate sizes, then pass its selected size into the extractor. Supply the team's agreed classifier-based scorer; the selector does not prescribe or duplicate a classifier implementation. The Member 3 workflow is appended as a separate section in `notebooks/03_feature_extraction.ipynb`.

### Reproducibility & Verification Commands
Run the focused Member 3 tests from the repository root:
```bash
python -m pytest tests/test_features.py -k "bovw or transformer or sift" -q
```
The tests use small synthetic images and a lightweight test backbone; they do not download pretrained weights or process the full dataset.

### Generated Member 3 Outputs
When the extractors are run, the requested cache directories contain:
- **Transformer cache:** `<split>_features.npy`, `<split>_labels.npy`, `<split>_image_ids.npy`, and `<split>_metadata.json`.
- **BoVW cache:** `bovw_vocabulary.npy`, `train_sift_descriptors.npz` (TRAIN descriptors, source image IDs, per-image counts, and split provenance), `<split>_histograms.npy`, `<split>_labels.npy`, `<split>_image_ids.npy`, and `bovw_metadata.json`.
- **Vocabulary comparison:** JSON with the selected vocabulary size and each candidate's validation score, when a results path is supplied to the selector.
- **Member 3 experiment outputs:** `results/tables/member3_bovw_vocabulary_selection.csv`, `results/tables/member3_bovw_vocabulary_selection.json`, `results/tables/member3_extraction_timing.csv`, and `results/figures/fig_08_sift_keypoints.png`. The large `features/bovw/train_sift_descriptors.npz` file is excluded from Git.

Never fit the vocabulary on VAL or TEST. Run the separate Member 3 notebook section after the raw Oxford-IIIT Pet images and pretrained weights are available; it validates split counts and cached IDs/shapes before saving outputs.
