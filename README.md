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

---

## Member 1 — Milestone 2 Handoff (Semantic Segmentation)

### Model Architecture & Protocol (`src/segmentation/semantic/`)
- **Architecture:** `ResNet34UNet` (`src/segmentation/semantic/model.py`) — ImageNet-pretrained `torchvision.models.resnet34` (`ResNet34_Weights.IMAGENET1K_V1`) encoder + custom 4-stage U-Net bilinear upsampling decoder with skip connections at strides 16, 8, 4, 2 and a `1×1` conv segmentation head.
- **Input / Output:** `[B, 3, 256, 256]` RGB ImageNet-normalized tensors → `[B, 3, 256, 256]` pixel logits for `{0: pet, 1: background, 2: border}`. Trimap masks are resized strictly with nearest-neighbour (`cv2.INTER_NEAREST`).
- **Parameters:** `24,512,483` total (`24.51M`, ~`93.58 MB` FP32; `3.23M` trainable in frozen-encoder mode, `24.51M` in full fine-tuning).
- **Training & Selection:** Pixel-wise Cross-Entropy (`AdamW` + `CosineAnnealingLR`, AMP FP16, paired horizontal flip + mild crop augmentation on `TRAIN` only). Verified with an 8-image overfit sanity check (`loss 1.3271 → 0.3226`, `92.51%` mIoU), followed by 3 controlled `VAL` trials (`seed=42`, early stopping `patience=4`).

### Table 2.2 — Semantic Segmentation Results (`results/tables/table_2_2_semantic_segmentation.csv`)

| Trial | Setting | Split | Best Epoch | Mean IoU | Pet IoU | Background IoU | Border IoU | Pixel Acc | Train Time | Inference |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | Frozen Encoder (`lr=1e-3`) | VAL | 12/12 | 80.46% | 88.97% | 94.42% | 57.98% | 93.66% | 797.8s | 13.84 ms/img |
| S2 | Full Fine-Tune (`lr=3e-4`) | VAL | 12/15 | 81.25% | 89.44% | 94.89% | 59.42% | 93.98% | 1073.9s | 17.30 ms/img |
| **S3** | **Full Fine-Tune (`lr=1e-4`) (Selected)** | **VAL** | **13/15** | **81.61%** | **90.00%** | **95.01%** | **59.82%** | **94.15%** | **1443.7s** | **18.95 ms/img** |
| **S3_TEST** | **Selected Model (Single TEST Eval)** | **TEST** | **13/15** | **81.75%** | **89.22%** | **94.29%** | **61.74%** | **93.80%** | **—** | **22.83 ms/img** |

### Member 5 Handoff (Semantic-vs-Instance TEST Comparison)
- **Per-image TEST Pet IoU (all 3,669 images in exact `data/splits/test.csv` order):** `results/tables/semantic_test_per_image_metrics.csv`
- **Curated comparison TEST image IDs (shown in `fig_m2_semantic_predictions_vs_gt.png`):** `results/tables/semantic_selected_test_ids.json` (`Siamese_84`, `Birman_192`, `miniature_pinscher_54`, `great_pyrenees_64`, `beagle_198`, `British_Shorthair_91`)
- **Checkpoint & compressed TEST masks (local, git-ignored):** `models/semantic/best_resnet34_unet.pt` (`sha256: 85288d4c7f78...`) and `models/semantic/test_pred_masks.npz`
- **Reproducible inference API:**
```python
from src.segmentation.semantic.predict import load_semantic_checkpoint, predict_image

model, meta, device = load_semantic_checkpoint("models/semantic/best_resnet34_unet.pt")
pred_mask = predict_image(model, rgb_image, device=device)  # (256, 256) uint8 in {0, 1, 2}
```
- **Commands:**
```bash
python -m src.segmentation.semantic.train
pytest -v tests/test_semantic_segmentation.py
```
- **Generated Outputs:**
  - Tables (`results/tables/`): `table_2_2_semantic_segmentation.csv`, `semantic_training_history.csv`, `semantic_metrics.json`, `semantic_test_per_image_metrics.csv`, `semantic_selected_test_ids.json`
  - Figures (`results/figures/`): `fig_m2_semantic_architecture.png`, `fig_m2_semantic_training_curves.png`, `fig_m2_semantic_predictions_vs_gt.png`, `fig_m2_semantic_confusion_matrix.png`
  - Notebook: Section 1 of `notebooks/05_deep_learning.ipynb` (executed with outputs; placeholder sections preserved for Members 2–5).

---

## Member 2 — Milestone 2 Handoff (Pretrained CNN Classifier — ResNet-50)

### Shared Milestone 2 Classifier Training Protocol (Members 2, 3 & 4)
- **Splits:** Fixed Milestone 1 splits (`TRAIN=2,944`, `VAL=736`, `TEST=3,669`), 37 breeds (`data/splits/`).
- **Input & Normalization:** `224 × 224` RGB with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- **TRAIN Augmentation:** `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `ColorJitter(0.2, 0.2, 0.2, 0.05)`.
- **VAL / TEST Transform:** `Resize(256)` → `CenterCrop(224)`.
- **Loss / Optimizer / Scheduler:** `CrossEntropyLoss(label_smoothing=0.0)`, `AdamW`, `CosineAnnealingLR(T_max=15, eta_min=1e-6)`, `batch_size=32`, `max_epochs=15`, early stopping `patience=4` on `VAL accuracy` (`min_delta=1e-4`), `seed=42`, AMP FP16.

### Model Architecture & Selection (`src/classification/cnn/`)
- **Architecture:** `ResNet50BreedClassifier` (`torchvision.models.resnet50`, `ResNet50_Weights.IMAGENET1K_V2`) with new head `Dropout(p) -> Linear(2048, 37)`.
- **Parameters & Size:** `23,583,845` total (`23.58M`, `90.17 MB` FP32). In the selected `C2` configuration (`freeze_stages=4`: `stem` + `layer1..3` frozen, `layer4` + `fc` trainable): `15,040,549` trainable / `8,543,296` frozen.
- **Sanity Checks:** All 6 unit tests in `tests/test_cnn.py` pass; 8-image TRAIN overfit check passed (`loss 3.49825 → 0.00018`, `100%` accuracy in 35 steps).
- **Hardware:** Kaggle NVIDIA Tesla T4 (14.56 GB VRAM, PyTorch `2.11.0+cu130`).

### ResNet-50 Trial Results (`results/tables/cnn_trials_summary.csv`)

| Trial | Setting | Split | Best Epoch | Accuracy | Macro-F1 | Trainable Params | Train Time | Inference |
|---|---|---|---:|---:|---:|---:|---:|---:|
| C1 | Head Only (`freeze=5`, `lr=1e-3`) | VAL | 5/9 | 94.97% | 95.02% | 75,813 | 173.0s | 3.58 ms/img |
| **C2** | **Unfreeze L4 (`freeze=4`, `lr=3e-4`, `drop=0.2`) (Selected)** | **VAL** | **7/11** | **95.24%** | **95.29%** | **15,040,549** | **214.4s** | **3.57 ms/img** |
| C3 | Unfreeze L3+L4 (`freeze=3`, `lr=3e-4`) | VAL | 14/15 | 93.75% | 93.84% | 22,138,917 | 297.9s | 3.52 ms/img |
| C4 | Unfreeze L3+L4 (`freeze=3`, `lr=1e-4`) | VAL | 6/10 | 94.97% | 94.98% | 22,138,917 | 198.8s | 3.65 ms/img |
| C5 | Full Fine-Tune (`freeze=0`, `lr=1e-4`) | VAL | 7/11 | 94.16% | 94.18% | 23,583,845 | 230.0s | 3.53 ms/img |
| C6 | Full Fine-Tune (`freeze=0`, `lr=5e-5`, `wd=5e-4`, `drop=0.3`) | VAL | 7/11 | 94.84% | 94.87% | 23,583,845 | 228.4s | 3.71 ms/img |
| **C2_TEST** | **Selected Model (Single TEST Eval)** | **TEST** | **7/11** | **91.71%** | **91.60%** | **15,040,549** | **—** | **3.47 ms/img** |

- **Checkpoint (git-ignored, saved in Kaggle Output):** `models/cnn/best_resnet50.pt` (`sha256: 57ab43e73480...`, `90.26 MB`)
- **Commands:**
```bash
python -m src.classification.cnn.train
pytest -v tests/test_cnn.py
```
- **Generated Outputs:**
  - Tables (`results/tables/`): `cnn_trials_summary.csv`, `cnn_training_history.csv`, `cnn_metrics.json`, `cnn_test_predictions.csv`
  - Figures (`results/figures/`): `fig_m2_cnn_architecture.png`, `fig_m2_cnn_training_curves.png`, `fig_m2_cnn_confusion_matrix.png`, `fig_m2_cnn_predictions_vs_gt.png`
  - Notebook: Section 2 of `notebooks/05_deep_learning.ipynb`

---

## Member 5 — Milestone 1 Handoff (Feature Integration & Evaluation)

### Combined Feature Matrices & Per-Column Feature Dictionary (`features/combined/`)
All three Milestone 1 feature families are validated, aligned by `image_id` against `data/splits/*.csv`, and concatenated into `float32` matrices (`2,968` total dimensions) by `src/features/feature_matrix.py` and `src/features/feature_dictionary.py`:

| Split | Features File | Shape | Dtype | Labels & IDs |
|---|---|---|---:|---|
| **TRAIN** | `features/combined/train_all_features.npy` | `(2944, 2968)` | `float32` | `train_labels.npy`, `train_image_ids.npy` |
| **VAL** | `features/combined/val_all_features.npy` | `(736, 2968)` | `float32` | `val_labels.npy`, `val_image_ids.npy` |
| **TEST** | `features/combined/test_all_features.npy` | `(3669, 2968)` | `float32` | `test_labels.npy`, `test_image_ids.npy` |

- **Zero-based family & subgroup column slices (`[start:end]`):**
  - `handcrafted` (`[0 : 2100]`, 2,100 dims):
    - `color`: `[0 : 108]` (108 dims)
    - `lbp`: `[108 : 278]` (170 dims)
    - `glcm`: `[278 : 318]` (40 dims)
    - `hog_block`: `[318 : 2082]` (1,764 dims)
    - `hog_pooled`: `[2082 : 2100]` (18 dims)
  - `bovw` (`[2100 : 2200]`, 100 dims)
  - `transformer` (`[2200 : 2968]`, 768 dims)
- **Feature Dictionary (`features/combined/feature_dictionary.json`):** Contains all **2,968** 0-indexed column entries (`columns[0..2967]`) with `index`, `name`, `method`, `computation`, `preprocessing`, and `resolution`.

### Shared Evaluation & Reproducibility Commands
```bash
# Build combined feature matrices & 2,968-column feature dictionary
python -m src.features.feature_matrix
python -m src.features.feature_dictionary
python -m src.evaluation.m1_demo

# Run integration & metric tests
pytest -v tests/test_feature_matrix.py
```
- **Reusable classification metrics (`src/evaluation/classification_metrics.py`):** `compute_classification_metrics(y_true, y_pred, num_classes=37, elapsed_seconds=...)` returns accuracy, macro-F1, weighted-F1, macro precision/recall, per-class F1, 37×37 confusion matrix, and timing.

---

## Member 4 — Milestone 1 Handoff (mRMR Feature Selection & NumPy 1-NN / K-NN)

### From-Scratch NumPy Classifiers & TRAIN-Only Standardization (`src/classifiers/`, `src/selection/`)
- **Standardization (`src/classifiers/standardization.py`):** `TrainStandardizer` fits `float64` per-feature mean and population std (`ddof=0`) strictly on `TRAIN` (`zero_var_eps=1e-12`).
- **Vectorized Distances & K-NN (`src/classifiers/distance_metrics.py`, `src/classifiers/knn.py`):** Pure NumPy BLAS-backed Euclidean and Cosine distances (zero `scikit-learn` neighbors usage), stable neighbour sorting, uniform majority voting, and tie-breaking by the nearest neighbour among tied top-voted classes.
- **mRMR Feature Selection (`src/selection/feature_selection.py`):** `mrmr-selection` (`mrmr_classif`, ANOVA F-statistic relevance / mean absolute Pearson redundancy, FCQ ratio formulation) fitted strictly on `TRAIN` over `ALL` (`2,968` dims) and evaluated on `VAL` across $k \in \{20, 50, 100\}$ using original feature values fed into the `ALL` K-NN setting (`K=15`, `cosine`).

### Milestone 1 Classification & Selection Highlights (`results/tables/table_1_2_feature_sets.csv` – `table_1_5_cost.csv`)
- **Best Milestone 1 Feature Set (`Table 1.2` & `Table 1.3`):** Frozen `ViT-B/16` (`backbone`, 768 dims) with `Cosine 9-NN` achieves **`92.53%` VAL accuracy** (`92.51%` Macro-F1) and **`90.52%` TEST accuracy** (`90.37%` Macro-F1), vs. `84.38%` VAL / `82.45%` TEST on unreduced `ALL` (`2,968` dims, `Cosine 15-NN`) and `16.44%` VAL / `11.50%` TEST on `all_handcrafted` (`2,100` dims, `Cosine 9-NN`).
- **mRMR Selection on `ALL` (`Table 1.4`):** Selecting $k=100$ features (`VAL`-chosen from $\{20, 50, 100\}$) boosts `ALL` `TEST` accuracy from **`82.45%` (`2,968` dims) → `89.07%` (`100` dims)** (`+6.62 pp`) while cutting matrix memory `30×` (`83.2 MB → 2.8 MB`) and K-NN prediction latency `3.5×` (`1.19 → 0.34 ms/img`).
- **Commands & Generated Outputs:**
```bash
python -m src.classifiers.experiments
pytest -v tests/test_classifiers.py
```
  - Tables (`results/tables/`): `table_1_2_feature_sets.csv`, `table_1_3_knn_grid.csv`, `table_1_4_feature_selection.csv`, `table_1_5_cost.csv`, `m4_mrmr_val_results.json`, `member4_m1_experiment_log.json`, `member4_confusion_matrices.npz`
  - Figures (`results/figures/`): `fig_09_val_accuracy_vs_k_knn.png`, `fig_10_val_accuracy_vs_k_mrmr.png`, `fig_11_confusion_matrices_m1.png`, `fig_11a_cm_backbone_test.png`
  - Notebook: `notebooks/04_classification_results.ipynb`

---

## Member 3 — Milestone 2 Handoff (Pretrained Transformer Classifier — ViT-B/16)

### Model Architecture & Common Classification Protocol (`src/classification/transformer/`)
- **Architecture:** `TransformerClassifier` (`src/classification/transformer/model.py`) — ImageNet-pretrained `torchvision.models.vit_b_16` (`ViT_B_16_Weights.IMAGENET1K_V1`) with `16×16` patch projection (`196` tokens + `[CLS]` + learnable positional embedding), `12` Transformer encoder blocks (`hidden_dim=768`, `12` heads, `mlp_dim=3072`), final `encoder.ln`, and a newly attached 37-breed head (`Dropout(p=0.1) -> Linear(768, 37)`). Also supports `arch="swin_t"` (`Swin_T_Weights.IMAGENET1K_V1`).
- **Input / Output:** `[B, 3, 224, 224]` ImageNet-normalized RGB tensors → `[B, 37]` unnormalized breed logits (`0..36`).
- **Parameters & Size:** `85,827,109` total (`85.83M`, `327.40 MB` FP32; `29,989` trainable in linear-probe mode, `28.38M` in top-4 block partial fine-tuning, `42.56M` in top-6 block partial fine-tuning, `85.83M` in full fine-tuning).
- **Training & Selection (`COMMON_CLASSIFICATION_PROTOCOL`):** Verified with an 8-image overfit sanity check (`loss 3.7554 → 0.0011`, `100.0%` accuracy), followed by 4 controlled `VAL` trials (`seed=42`, `CrossEntropyLoss`, `AdamW` + `CosineAnnealingLR`, `batch_size=32`, `max_epochs=15`, early stopping `patience=4` on `VAL` accuracy, AMP FP16).

### ViT-B/16 Trial Results & Milestone 1 Comparison (`results/tables/transformer_classifier_trials.csv`)

| Trial | Setting | Split | Best Epoch | Accuracy | Macro-F1 | Trainable Params | Train Time | Peak VRAM | Inference |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| T1 | Frozen Backbone Linear Probe (`freeze=12/12`, `lr=1e-3`) | VAL | 10/14 | 94.84% | 94.87% | 0.03M | 931.2s | 733 MB | 6.00 ms/img |
| T2 | Partial Fine-Tune Top-4 Blocks (`freeze=8/12`, `lr=1e-4`) | VAL | 6/10 | 95.92% | 95.98% | 28.38M | 486.9s | 1,435 MB | 7.87 ms/img |
| T3 | Partial Fine-Tune Top-6 Blocks (`freeze=6/12`, `lr=1e-4`) | VAL | 7/11 | 95.24% | 95.33% | 42.56M | 575.4s | 1,923 MB | 7.76 ms/img |
| **T4** | **Full Fine-Tune All 12 Blocks (`freeze=0/12`, `lr=3e-5`) (Selected)** | **VAL** | **7/11** | **96.20%** | **96.25%** | **85.83M** | **1,215.4s** | **3,406 MB** | **8.55 ms/img** |
| **T4_TEST** | **Selected `ViT-B/16` (`T4`) — Single Authorized TEST Eval** | **TEST** | **7/11** | **93.84%** | **93.79%** | **85.83M** | **—** | **—** | **9.04 ms/img** |
| M1_BEST_KNN | Milestone 1 Best K-NN (Frozen `ViT-B/16` + Cosine `K=9`) | TEST | — | 90.52% | 90.37% | 0 | 0.0s | — | — |

- **Comparison vs. Milestone 1 Best K-NN & ResNet-50:** Fine-tuned `ViT-B/16` improves over Milestone 1's best frozen `ViT-B/16` `9-NN` by **`+3.67 pp` on `VAL` (`92.53% → 96.20%`)** and **`+3.33 pp` on `TEST` (`90.52% → 93.84%`)**, and outperforms `ResNet-50` (`C2`: `95.24%` VAL / `91.71%` TEST) by **`+0.96 pp` on `VAL`** and **`+2.13 pp` on `TEST`**.
- **Checkpoint & Aligned TEST Predictions:** `models/transformer/best_vit_b_16.pt` (`sha256: f3759a46efe21db2...`, `327.46 MB`, git-ignored) and `results/tables/transformer_test_predictions.csv` (`3,669` rows aligned to `data/splits/test.csv`).
- **Commands & Generated Outputs:**
```bash
python -m src.classification.transformer.train
pytest -v tests/test_transformer_classifier.py
```
  - Tables (`results/tables/`): `transformer_classifier_trials.csv`, `transformer_training_history.csv`, `transformer_classifier_metrics.json`, `transformer_test_predictions.csv`
  - Figures (`results/figures/`): `fig_m2_transformer_architecture.png`, `fig_m2_transformer_training_curves.png`, `fig_m2_transformer_confusion_matrix.png`, `fig_m2_transformer_predictions_vs_gt.png`
  - Notebook: Section 3 of `notebooks/05_deep_learning.ipynb`

---

## Member 5 — Milestone 2 Handoff (COCO-Pretrained Mask R-CNN Instance Segmentation, Semantic Comparison & Demonstration)

### Architecture, Trimap Target Policy & Training Protocol (`src/segmentation/instance/`)
- **Documented Trimap-to-Instance Policy (`include_border=True`):** Raw Oxford-IIIT Pet trimaps encode `{1: pet interior, 2: background, 3: fur border collar}`. `PetInstanceDataset` (`src/segmentation/instance/dataset.py`) merges `1 | 3 -> 1` (`pet` single foreground class) and maps `2 -> 0` (`background`), deriving a tight half-open `[x1, y1, x2, y2]` `float32` bounding box around the complete physical pet silhouette.
- **Model (`src/segmentation/instance/model.py`):** COCO-pretrained `torchvision.models.detection.maskrcnn_resnet50_fpn_v2` (`MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT` / `COCO_V1`, `min_size=480`, `max_size=640`) with replaced 2-class `FastRCNNPredictor` (`1024 -> 2` classes + `8` box deltas) and 2-class `MaskRCNNPredictor` (`256 -> 256` `ConvTranspose2d` + `1×1` `Conv2d -> 2` classes). Total parameters: `45,880,411` (`175.02 MB` FP32).
- **Training & VAL Selection (`src/segmentation/instance/train.py`):** Verified with an 8-image multi-task loss overfit sanity check (`loss 2.0511 -> 0.1299` in `4.98s`), followed by 3 controlled `VAL` freezing/LR trials (`seed=42`, built-in 5-component Mask R-CNN multi-task loss, `AdamW`, `CosineAnnealingLR`, `batch_size=4`, AMP FP16). Selected strictly on `VAL Mask AP@[0.5:0.95]` (`faster-coco-eval` streaming RLE COCO evaluator) and evaluated **once** on `TEST` (`3,669` images).

### Table 2.3 — Mask R-CNN VAL Trials & Single TEST Evaluation (`results/tables/table_2_3_instance_segmentation.csv`)

| Trial | Setting | Split | Best Epoch | Box AP@0.5 | Box AP@[.5:.95] | Mask AP@0.5 | Mask AP@[.5:.95] | Pet IoU | Trainable Params | Train Time | Inference |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I1 | Frozen ResNet Backbone + FPN/Heads (`trainable_layers=0`, `lr=3e-4`) | VAL | 3/4 | 98.68% | 71.99% | 99.93% | 83.20% | 90.86% | 22.37M | 1,120.8s | 42.12 ms/img |
| I2 | Fine-Tune Top-2 Stages `L3–L4` (`trainable_layers=2`, `lr=2e-4`) | VAL | 4/4 | 98.09% | 72.06% | 98.87% | 83.73% | 91.10% | 44.44M | 1,061.8s | 42.12 ms/img |
| **I3** | **Fine-Tune Top-3 Stages `L2–L4` (`trainable_layers=3`, `lr=1e-4`) (Selected)** | **VAL** | **5/5** | **98.37%** | **74.62%** | **99.81%** | **85.16%** | **91.51%** | **45.66M** | **1,611.8s** | **42.12 ms/img** |
| **I3_TEST** | **Selected `Mask R-CNN` (`I3`) — Single Authorized TEST Eval** | **TEST** | **5/5** | **98.44%** | **81.10%** | **98.60%** | **85.16%** | **91.74%** | **45.66M** | **—** | **40.78 ms/img** |

### Aligned TEST Comparison Against Member 1 Semantic Segmentation (`results/tables/instance_vs_semantic_test_per_image.csv`)
- Across all **`3,669` official `TEST` images** (`exact_id_order_verified = true`) under the identical `256×256` nearest-neighbour foreground definition (`pet ∪ border`, i.e., raw trimap `{1, 3}` vs. Member 1 semantic classes `{0, 2}`):
  - **Member 5 Instance Mask R-CNN:** **`91.72%` Mean Pet IoU** (`93.47%` Median IoU, `95.43%` Mean Dice; Cats `91.38%`, Dogs `91.88%`).
  - **Member 1 Semantic ResNet34-UNet:** **`91.62%` Mean Pet IoU** (`93.29%` Median IoU, `95.40%` Mean Dice; Cats `91.54%`, Dogs `91.66%`).
  - **Trade-Off:** Both models achieve nearly identical pixel-level foreground overlap (`+0.10 pp` for Mask R-CNN), while Mask R-CNN additionally provides instance bounding boxes (`98.44%` Box AP@0.5) at `1.79×` higher latency (`40.78` vs. `22.83 ms/img`) and `1.87×` larger parameter count (`45.88M` vs. `24.51M`), whereas ResNet34-UNet explicitly separates the 3rd `border` trimap class (`61.74%` border IoU, `89.22%` strict interior-only Pet IoU).
- **Commands & Generated Outputs:**
```bash
python -m src.segmentation.instance.train
python -m src.segmentation.instance.predict --split-csv data/splits/test.csv --checkpoint models/maskrcnn/best_maskrcnn_pet.pt
python -m src.evaluation.visualization
pytest -v tests/test_segmentation.py
```
  - Checkpoint (git-ignored): `models/maskrcnn/best_maskrcnn_pet.pt` (`175.40 MB`), `models/maskrcnn/test_pred_masks_256.npz`
  - Tables (`results/tables/`): `table_2_3_instance_segmentation.csv`, `instance_mrcnn_training_history.csv`, `instance_mrcnn_train_log.json`, `instance_mrcnn_test_metrics.json`, `instance_vs_semantic_test_per_image.csv`
  - Figures (`results/figures/`): `fig_m2_instance_architecture.png`, `fig_m2_instance_trimap_targets.png`, `fig_m2_instance_training_curves.png`, `fig_m2_instance_predictions_vs_gt.png`, `fig_m2_semantic_vs_instance_comparison.png`, `fig_m2_accuracy_vs_cost_all.png`
  - Notebooks: Section 5 of `notebooks/05_deep_learning.ipynb` and `notebooks/06_demonstration.ipynb`

---

## Member 4 — Milestone 2 Handoff (ConvNeXt-Tiny 3rd Classifier, Table 2.1 & Random Search Tuning)

### Classifier 3 Architecture & Protocol (`src/classification/convnext/`)
- **Architecture:** `ConvNeXtTinyBreedClassifier` (`src/classification/convnext/model.py`) — ImageNet-pretrained `torchvision.models.convnext_tiny` (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`) with a `4×4` patchify stem, 4 hierarchical ConvNeXt stages (`96 -> 192 -> 384 -> 768` channels, `[3, 3, 9, 3]` blocks), global average pooling, pretrained `LayerNorm2d(768)`, and a new 37-breed head (`Dropout(p) -> Linear(768, 37)`).
- **Input / Output:** `[B, 3, 224, 224]` ImageNet-normalized RGB tensors → `[B, 37]` unnormalized breed logits (`0..36`).
- **Parameters & Size:** `27,848,581` total (`27.85M`, `106.23 MB` FP32; `29,989` trainable in head-only mode, `15,500,581` trainable in Stage-4 fine-tuning `N2`, `27,848,581` in full fine-tuning).
- **Protocol & Sanity Check:** Verified with an 8-image TRAIN overfit check (`loss 3.84644 → 0.00028`, `100.0%` accuracy in `6.14s`) and 23/23 unit tests (`python -m pytest -v tests/test_classification.py tests/test_cnn.py tests/test_transformer_classifier.py`), followed by 5 controlled VAL trials (`N1`–`N5`, `<= 8` cap) under the exact shared classification protocol on Google Colab NVIDIA L4 (`22.03 GB` VRAM, PyTorch `2.14.1+cu130`, AMP FP16).

### ConvNeXt-Tiny Trial Results (`results/tables/convnext_trials_summary.csv`)

| Trial | Setting | Split | Best Epoch | Accuracy | Macro-F1 | Trainable Params | Train Time | Peak VRAM | Inference |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| N1 | Head Only (`freeze=5`, `lr=1e-3`) | VAL | 7/11 | 95.79% | 95.80% | 0.03M | 202.2s | 490 MB | 3.32 ms/img |
| **N2** | **Unfreeze Stage 4 (`freeze=4`, `lr=3e-4`, `drop=0.2`) (Selected)** | **VAL** | **7/11** | **96.20%** | **96.22%** | **15.50M** | **202.0s** | **776 MB** | **3.27 ms/img** |
| N3 | Unfreeze Stages 3+4 (`freeze=3`, `lr=1e-4`) | VAL | 3/7 | 96.20% | 96.20% | 26.61M | 128.6s | 1,334 MB | 3.24 ms/img |
| N4 | Full Fine-Tune (`freeze=0`, `lr=1e-4`) | VAL | 7/11 | 95.65% | 95.69% | 27.85M | 207.7s | 2,635 MB | 3.34 ms/img |
| N5 | Full Fine-Tune Conservative (`freeze=0`, `lr=5e-5`) | VAL | 7/11 | 96.06% | 96.10% | 27.85M | 203.0s | 2,636 MB | 3.27 ms/img |
| **N2_TEST** | **Selected `ConvNeXt-Tiny` (`N2`) — Single Authorized TEST Eval** | **TEST** | **7/11** | **94.28%** | **94.21%** | **15.50M** | **—** | **—** | **3.15 ms/img** |

- **Checkpoint (git-ignored, stored on Google Drive):** `models/convnext/best_convnext_tiny.pt` (`sha256: 90aac1543f88989a...`, `106.30 MB`, VAL reload diff `4.8e-7`).

### Table 2.1 — Initial Classifier Comparison & Strict VAL-Only Selection (`results/tables/table_2_1_classifiers.csv`)

| VAL Rank | Classifier | Initial Trial | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Params | Size | Train Time | TEST Latency | Selected |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **ViT-B/16 (Transformer, Member 3)** | `T4` | **96.20%** | **96.25%** | 93.84% | 93.79% | 85.83M | 327.4 MB | 1,215.4s | 9.04 ms/img | **Yes** |
| 2 | ConvNeXt-Tiny (3rd Classifier, Member 4) | `N2` | 96.20% | 96.22% | **94.28%** | **94.21%** | 27.85M | 106.2 MB | 202.0s | **3.15 ms/img** | No |
| 3 | ResNet-50 (CNN, Member 2) | `C2` | 95.24% | 95.29% | 91.71% | 91.60% | 23.58M | 90.2 MB | 214.4s | 3.47 ms/img | No |
| Ref | M1 Best K-NN (Frozen ViT-B/16 + Cosine 9-NN) | `9-NN` | 92.53% | 92.51% | 90.52% | 90.37% | 85.80M | 327.3 MB | 0.0s | 18.42 ms/img | No |

- **Zero-Leakage Selection Rule:** Ranked strictly by **VAL macro-F1** (primary) and **VAL accuracy** (tie-breaker). `ViT-B/16` (`96.25%` VAL F1) edged out `ConvNeXt-Tiny` (`96.22%` VAL F1) by `0.03 pp` on VAL and was selected for hyperparameter tuning without inspecting TEST metrics.

### Table 2.4 — Random Search Hyperparameter Tuning (`src/classification/hyperparameter_search.py`)
- **Search Protocol:** Tuned **7 hyperparameters** (`lr`, `weight_decay`, `batch_size`, `dropout`, `label_smoothing`, `augmentation_strength`, `freeze_depth`) on `ViT-B/16` via deterministic random search (`search_seed=42`, **20/20 trials completed**, `0` failures, `<= 30` budget cap, total tuning wall time `4,233.0s` / `70.5 min` on NVIDIA L4). Passed 1-trial smoke check (`smoke_tuning_check.json`, `8.1s`) beforehand.
- **Frozen Best Trial (`RS16`, VAL-selected):** `lr=2.61e-5`, `weight_decay=7.60e-5`, `batch_size=32`, `dropout=0.223`, `label_smoothing=0.1`, `augmentation_strength=medium`, `freeze_depth=6` (`42.56M` trainable / `43.27M` frozen params, best epoch `5/9`, `166.1s` train time, `2,554 MB` peak VRAM).
  - **VAL Performance:** **`97.15%` accuracy / `97.18%` macro-F1** (`+0.95 pp` VAL acc and `+0.93 pp` VAL macro-F1 over initial `ViT-B/16` `T4`; reload verification diff `3.9e-7`).
  - **Single Frozen TEST Evaluation (`RS16_TEST`):** **`93.51%` accuracy / `93.42%` macro-F1** at **`3.14 ms/img`** (NVIDIA L4 AMP FP16), `sha256: c4a9bce4aa5a1512...` (`models/tuned/best_tuned_vit_b_16.pt`, `327.47 MB`, git-ignored).
- **Commands & Generated Outputs:**
```bash
python -m pytest -v tests/test_classification.py
python -m src.classification.convnext.train
python -m src.classification.hyperparameter_search compare
python -m src.classification.hyperparameter_search smoke
python -m src.classification.hyperparameter_search tune --num-trials 20 --seed 42
```
  - Tables (`results/tables/`): `convnext_trials_summary.csv`, `convnext_training_history.csv`, `convnext_metrics.json`, `convnext_test_predictions.csv`, `table_2_1_classifiers.csv`, `m2_classifier_selection.json`, `smoke_tuning_check.json`, `table_2_4_hyperparameter_tuning.csv`, `hyperparameter_tuning_metrics.json`, `hyperparameter_tuning_progress.json`, `tuned_training_history.csv`, `tuned_test_predictions.csv`, `m2_accuracy_vs_cost.csv`
  - Figures (`results/figures/`): `fig_m2_convnext_architecture.png`, `fig_m2_convnext_training_curves.png`, `fig_m2_convnext_confusion_matrix.png`, `fig_m2_convnext_predictions_vs_gt.png`, `fig_m2_tuning_val_vs_hyperparameters.png`, `fig_m2_tuned_training_curves.png`, `fig_m2_tuned_confusion_matrix.png`, `fig_m2_tuned_predictions_vs_gt.png`, `fig_m2_accuracy_vs_cost.png`
  - Notebooks: Section 4 of `notebooks/05_deep_learning.ipynb`, `notebooks/member4_m2_colab_runner.ipynb`
