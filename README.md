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

## Member 3 — Milestone 2 Handoff (Pretrained Transformer Classifier)

### Model Architecture & Common Classification Protocol (`src/classification/transformer/`)
- **Architecture:** `TransformerClassifier` (`src/classification/transformer/model.py`) — ImageNet-pretrained `torchvision.models.vit_b_16` (`ViT_B_16_Weights.IMAGENET1K_V1`) with `16×16` patch projection (`196` tokens + `[CLS]` + learnable positional embedding), `12` Transformer encoder blocks (`hidden_dim=768`, `12` heads, `mlp_dim=3072`), final `encoder.ln`, and a newly attached 37-breed head (`Dropout(p=0.1) -> Linear(768, 37)`). Also supports `arch="swin_t"` (`Swin_T_Weights.IMAGENET1K_V1`).
- **Input / Output:** `[B, 3, 224, 224]` ImageNet-normalized RGB tensors → `[B, 37]` unnormalized breed logits (`0..36`).
- **Parameters & Size:** `85,827,109` total (`85.83M`, `327.40 MB` FP32; `29,989` trainable in linear-probe mode, `28.38M` in top-4 block partial fine-tuning, `42.56M` in top-6 block partial fine-tuning, `85.83M` in full fine-tuning).
- **Common Classification Protocol (`COMMON_CLASSIFICATION_PROTOCOL`):**
  - **TRAIN augmentation:** `RandomResizedCrop(224, scale=(0.80, 1.0))` + `RandomHorizontalFlip(p=0.5)` + `ColorJitter(0.15, 0.15, 0.15, 0.03)` + ImageNet normalization.
  - **VAL / TEST preprocessing:** Deterministic `Resize(256, bilinear)` + `CenterCrop(224)` + ImageNet normalization.
  - **Optimization & Selection:** `CrossEntropyLoss`, `AdamW (weight_decay=1e-4)` + `CosineAnnealingLR`, `batch_size=32`, `max_epochs=15`, early stopping `patience=4` on `VAL` accuracy (`seed=42`, AMP FP16). Verified first with an 8-image overfit sanity check (`loss 3.7554 → 0.0011`, `100.0%` accuracy).

### Transformer Classifier VAL Trials & Single TEST Evaluation (`results/tables/transformer_classifier_trials.csv`)

| Trial | Setting | Split | Best Epoch | Accuracy | Macro-F1 | Trainable Params | Train Time | Peak VRAM | Inference |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| T1 | Frozen Backbone Linear Probe (`freeze=12/12`, `lr=1e-3`) | VAL | 10/14 | 94.84% | 94.87% | 0.03M | 931.2s | 733 MB | 6.00 ms/img |
| T2 | Partial Fine-Tune Top-4 Blocks (`freeze=8/12`, `lr=1e-4`) | VAL | 6/10 | 95.92% | 95.98% | 28.38M | 486.9s | 1,435 MB | 7.87 ms/img |
| T3 | Partial Fine-Tune Top-6 Blocks (`freeze=6/12`, `lr=1e-4`) | VAL | 7/11 | 95.24% | 95.33% | 42.56M | 575.4s | 1,923 MB | 7.76 ms/img |
| **T4** | **Full Fine-Tune All 12 Blocks (`freeze=0/12`, `lr=3e-5`) (Selected)** | **VAL** | **7/11** | **96.20%** | **96.25%** | **85.83M** | **1,215.4s** | **3,406 MB** | **8.55 ms/img** |
| **T4_TEST** | **Selected `ViT-B/16` (`T4`) — Single Authorized TEST Eval** | **TEST** | **7/11** | **93.84%** | **93.79%** | **85.83M** | **—** | **—** | **9.04 ms/img** |
| M1_BEST_KNN | Milestone 1 Best K-NN (Frozen `ViT-B/16` + Cosine `K=9`) | TEST | — | 90.52% | 90.37% | 0 | 0.0s | — | — |

- **Gain over Milestone 1 Best K-NN:** Fine-tuning `ViT-B/16` improves `VAL` accuracy from `92.53%` to **`96.20%`** (`+3.67 pp`) and `TEST` accuracy from `90.52%` to **`93.84%`** (`+3.33 pp`, Macro-F1 `+3.42 pp`). Notably, partial fine-tuning of only the top 4 blocks (`T2`, `28.38M` trainable params, `486.9s`) already achieves `95.92%` `VAL` accuracy at `2.5×` faster training time and `42%` of the VRAM of full fine-tuning.

### Team Handoff & Reproducible Inference API
- **Checkpoint & Provenance (local, git-ignored):** `models/transformer/best_vit_b_16.pt` (`sha256: f3759a46efe21db2c4f4f08f069d76e7547f1015253083fb0ddb53854c74e146`, `327.46 MB`) and `models/transformer/test_predictions.npz`.
- **Aligned TEST Predictions (all 3,669 TEST images in `data/splits/test.csv` order):** `results/tables/transformer_test_predictions.csv`
- **Inference usage:**
```python
from src.classification.transformer.predict import load_transformer_checkpoint, predict_image

model, meta, device = load_transformer_checkpoint("models/transformer/best_vit_b_16.pt")
pred = predict_image(model, rgb_image, device=device)
# pred["pred_label"] (0..36), pred["pred_breed"], pred["confidence"], pred["logits"] (37,)
```
- **Commands:**
```bash
python -m src.classification.transformer.train
pytest -v tests/test_transformer_classifier.py
```
- **Generated Outputs:**
  - Tables (`results/tables/`): `transformer_classifier_trials.csv`, `transformer_training_history.csv`, `transformer_classifier_metrics.json`, `transformer_test_predictions.csv`
  - Figures (`results/figures/`): `fig_m2_transformer_architecture.png`, `fig_m2_transformer_training_curves.png`, `fig_m2_transformer_confusion_matrix.png`, `fig_m2_transformer_predictions_vs_gt.png`
  - Notebook: Section 3 of `notebooks/05_deep_learning.ipynb` (executed with embedded outputs; Sections 1, 2, 4, and 5 preserved).
