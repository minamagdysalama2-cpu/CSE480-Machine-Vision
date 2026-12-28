# CSE480 — Machine Vision Project
## Final Consolidated Report: Milestone 1 & Milestone 2

**Course:** CSE480 — Machine Vision (Fall 2026, Ain Shams University)  
**Dataset:** Oxford-IIIT Pet Dataset (37 Cat & Dog Breeds, 7,349 Images with Trimap Segmentation Masks)  
**Repository:** `minamagdysalama2-cpu/CSE480-Machine-Vision` (`main` @ `8eda955`)  
**Team Members:** Member 1 (Dataset, Preprocessing & Semantic Segmentation) • Member 2 (Handcrafted Features & ResNet-50 CNN) • Member 3 (ViT-B/16 & BoVW Features, ViT-B/16 Classifier) • Member 4 / Roger (mRMR, NumPy K-NN, ConvNeXt-Tiny & Random Search Tuning) • Member 5 (Feature Integration, Mask R-CNN Instance Segmentation & Comparison)

---

## Executive Summary

This report consolidates the complete experimental methodology, results, and engineering trade-offs across **Milestone 1 (Classical Computer Vision)** and **Milestone 2 (Deep Learning Classification & Segmentation)** on the **Oxford-IIIT Pet** benchmark under a single zero-leakage split contract (`TRAIN=2,944`, `VAL=736`, `TEST=3,669`).

- **Milestone 1 Key Result:** Combining handcrafted descriptors (`2,100-D`), SIFT BoVW (`100-D`), and frozen ViT-B/16 embeddings (`768-D`) yields a `2,968-D` feature matrix. Pure NumPy Cosine `9-NN` on frozen `ViT-B/16` achieves **`92.53%` VAL / `90.52%` TEST** accuracy (`90.37%` Macro-F1). Applying TRAIN-only **mRMR** (`k=100`) on `ALL` (`2,968-D`) boosts TEST accuracy from **`82.45%` → `89.07%` (`+6.62 pp`)** while cutting memory **`30×`** and latency **`3.5×`**.
- **Milestone 2 Classification Key Result:** Under a unified training protocol (`AdamW`, `CosineAnnealingLR`, AMP FP16, early stopping), all three deep classifiers surpass Milestone 1's best K-NN baseline:
  - **ViT-B/16 (Member 3, `T4`):** `96.20%` VAL / `93.84%` TEST (selected on VAL Macro-F1 `96.25%` for hyperparameter tuning).
  - **ConvNeXt-Tiny (Member 4, `N2`):** `96.20%` VAL / **`94.28%` TEST** (highest TEST accuracy and fastest inference at `3.15 ms/img`).
  - **ResNet-50 (Member 2, `C2`):** `95.24%` VAL / `91.71%` TEST (`3.47 ms/img`, smallest model at `90.2 MB`).
  - **Tuned ViT-B/16 (Member 4, `RS16` — 20-trial Random Search):** `97.15%` VAL (`+0.95 pp`) / `93.51%` TEST at `3.14 ms/img`.
- **Milestone 2 Segmentation Key Result:** **ResNet34-UNet** (Member 1) achieves **`81.75%` TEST Mean IoU** across all 3 trimap classes (`93.80%` Pixel Acc, `22.83 ms/img`), while **Mask R-CNN** (Member 5) achieves **`98.44%` Box AP@0.5** and **`85.16%` Mask AP@[.5:.95]** (`40.78 ms/img`). On aligned foreground evaluation (`pet ∪ border` across all 3,669 TEST images), both models achieve nearly identical Pet IoU (`91.72%` vs. `91.62%`).

---

## 1. Shared Dataset Contract & Experimental Discipline

All team members operated on identical manifests (`data/splits/`) generated once from official `trainval.txt` and `test.txt` (`val_ratio=0.20`, `seed=42`, breed-stratified, zero overlap):

| Split | Samples | Classes | Policy |
|---|---:|---:|---|
| **TRAIN** | 2,944 | 37 | All scalers, vocabularies, mRMR selectors, and model weights fitted strictly here |
| **VAL** | 736 | 37 | All preprocessing, K-NN, architecture, checkpoint, and hyperparameter selections made strictly here |
| **TEST** | 3,669 | 37 | Official `test.txt` kept 100% untouched during development; evaluated **once** per selected model |
| **Total** | **7,349** | **37** | **Zero overlap across splits** |

---

## 2. Milestone 1 — Classical Machine Vision Pipeline

### 2.1 Preprocessing & Resolution Study (Member 1 — Table 1.1)
Using a controlled one-change-at-a-time study (16 experiments, fixed 216-D descriptor + from-scratch NumPy Euclidean 1-NN):
- **Selected Configuration:** `128 × 128` RGB (`INTER_AREA` downscale / `INTER_LINEAR` upscale) + per-channel **`contrast_stretch`** (`2.0%`–`98.0%` percentiles).
- **Performance:** **`14.95%` VAL accuracy** (`14.25%` VAL Macro-F1) vs. `13.86%` unpreprocessed `128×128` baseline, `13.45%` at `96×96`, `12.50%` at `64×64`, and `2.70%` random chance, at **`3.07 ms/img`**.

### 2.2 Feature Extraction (Members 2, 3 & 5)
All three feature families were extracted on aligned split orders and integrated by Member 5 into `features/combined/` (`2,968` total `float32` dimensions) with a complete 2,968-entry `feature_dictionary.json`:

| Family | Owner | Subgroups & Dimensions | Slice `[start:end]` | Key Implementation Details |
|---|---|---|---:|---|
| **Handcrafted** | Member 2 | Color (`108`), Uniform LBP (`170`), GLCM (`40`), HOG Block (`1,764`), HOG Pooled (`18`) — **2,100-D** | `[0 : 2100]` | From-scratch NumPy/OpenCV; ~`28.4 ms/img` (`color: 10.09`, `lbp: 10.49`, `glcm: 2.83`, `hog: 4.98 ms/img`) |
| **SIFT BoVW** | Member 3 | L1-normalized visual-word histograms — **100-D** | `[2100 : 2200]` | OpenCV SIFT on `224×224` gray; TRAIN-only K-means (`seed=42`); `k=100` selected on VAL from `{100, 200, 500}` |
| **Transformer** | Member 3 | Frozen `ViT-B/16` (`IMAGENET1K_V1`) — **768-D** | `[2200 : 2968]` | `224×224` ImageNet-normalized; classification head removed |

### 2.3 From-Scratch NumPy K-NN & mRMR Feature Selection (Member 4 — Tables 1.2–1.5)
Standardization (`TrainStandardizer`, `ddof=0`) and vectorized Euclidean/Cosine K-NN were implemented purely in NumPy (zero `scikit-learn` neighbors):

| Feature Set | Dims | Best K-NN (VAL-selected) | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Notes |
|---|---:|---|---:|---:|---:|---:|---|
| `all_handcrafted` | 2,100 | Cosine `9-NN` | 16.44% | — | 11.50% | — | Low-level texture/color/edges alone struggle on 37 fine-grained breeds |
| `ALL` (Unreduced) | 2,968 | Cosine `15-NN` | 84.38% | — | 82.45% | — | High-dim noisy handcrafted dims dilute transformer signal (`83.2 MB`, `1.19 ms/img`) |
| `ALL` + **mRMR (`k=100`)** | 100 | Cosine `15-NN` | — | — | **89.07%** | — | **`+6.62 pp` over unreduced `ALL`**, **`30×` less memory** (`2.8 MB`), **`3.5×` faster** (`0.34 ms/img`) |
| **Frozen `ViT-B/16` (`backbone`)** | **768** | **Cosine `9-NN`** | **92.53%** | **92.51%** | **90.52%** | **90.37%** | **Best Milestone 1 baseline** |

---

## 3. Milestone 2 — Deep Learning Classification

### 3.1 Shared Classification Training Protocol (Members 2, 3 & 4)
All three initial deep classifiers shared the exact same pipeline: `224×224` RGB ImageNet-normalized inputs; TRAIN augmentations (`RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(0.5)`, `ColorJitter(0.2, 0.2, 0.2, 0.05)`); VAL/TEST `Resize(256) → CenterCrop(224)`; `CrossEntropyLoss`, `AdamW`, `CosineAnnealingLR(T_max=15, eta_min=1e-6)`, `batch_size=32`, `max_epochs=15`, early stopping `patience=4` on VAL accuracy, `seed=42`, AMP FP16, and an 8-image `100%` overfit sanity check.

### 3.2 Initial Classifier Comparison — Table 2.1

| VAL Rank | Classifier | Owner & Selected Trial | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Params | Size | Train Time | TEST Latency | Selected for Tuning |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **ViT-B/16** | Member 3 (`T4`, Full FT, `lr=3e-5`) | **96.20%** | **96.25%** | 93.84% | 93.79% | 85.83M | 327.4 MB | 1,215.4s | 9.04 ms/img | **Yes** |
| 2 | **ConvNeXt-Tiny** | Member 4 (`N2`, Unfreeze S4, `lr=3e-4`) | 96.20% | 96.22% | **94.28%** | **94.21%** | 27.85M | 106.2 MB | **202.0s** | **3.15 ms/img** | No |
| 3 | **ResNet-50** | Member 2 (`C2`, Unfreeze L4, `lr=3e-4`) | 95.24% | 95.29% | 91.71% | 91.60% | **23.58M** | **90.2 MB** | 214.4s | 3.47 ms/img | No |
| Ref | M1 Best K-NN | Member 4 (`ViT-B/16` + Cosine `9-NN`) | 92.53% | 92.51% | 90.52% | 90.37% | 85.80M | 327.3 MB | 0.0s | 18.42 ms/img | — |

**Key Observations:**
- **ResNet-50 (Member 2, 6 trials `C1`–`C6`):** Unfreezing `Layer 4` + head (`C2`, `15.04M` trainable) achieved the best balance (`95.24%` VAL / `91.71%` TEST), outperforming head-only (`C1`: `94.97%` VAL) and full fine-tuning (`C5`: `94.16%`, `C6`: `94.84%` VAL), which overfit on 2,944 training images.
- **ViT-B/16 (Member 3, 4 trials `T1`–`T4`):** Full fine-tuning with a low learning rate (`3e-5`, `T4`) edged out `ConvNeXt-Tiny` by `0.03 pp` on VAL Macro-F1 (`96.25%` vs. `96.22%`) and was strictly selected for tuning without inspecting TEST.
- **ConvNeXt-Tiny (Member 4, 5 trials `N1`–`N5`):** Stage-4 fine-tuning (`N2`, `15.50M` trainable) delivered the strongest generalization on TEST (**`94.28%` Acc / `94.21%` Macro-F1**) at `3×` fewer parameters and `2.9×` faster inference than ViT-B/16.

### 3.3 Random Search Hyperparameter Tuning — Table 2.4 (Member 4)
- **Protocol:** 20/20 deterministic random-search trials (`seed=42`, `70.5 min` on NVIDIA L4) tuning **7 hyperparameters** (`lr`, `weight_decay`, `batch_size`, `dropout`, `label_smoothing`, `augmentation_strength`, `freeze_depth`) on `ViT-B/16`.
- **Best Trial (`RS16`, VAL-selected):** `lr=2.61e-5`, `wd=7.60e-5`, `bs=32`, `dropout=0.223`, `label_smoothing=0.1`, `aug=medium`, `freeze_depth=6` (`42.56M` trainable, best epoch `5/9`, `166.1s`).
- **Results:** **`97.15%` VAL Acc / `97.18%` VAL Macro-F1** (`+0.95 pp` VAL over `T4`) and **`93.51%` TEST Acc / `93.42%` TEST Macro-F1** at **`3.14 ms/img`**.

---

## 4. Milestone 2 — Deep Learning Segmentation

### 4.1 Semantic Segmentation: ResNet34-UNet (Member 1 — Table 2.2)
- **Architecture:** ImageNet-pretrained `ResNet-34` encoder + 4-stage U-Net bilinear decoder (`24.51M` params, `93.58 MB`), `[B, 3, 256, 256] → [B, 3, 256, 256]` logits for `{0: pet, 1: background, 2: border}` (nearest-neighbour mask resizing).
- **Selected Trial (`S3`, Full Fine-Tune `lr=1e-4`, Epoch 13/15):**
  - **VAL:** `81.61%` Mean IoU (`90.00%` Pet, `95.01%` Background, `59.82%` Border, `94.15%` Pixel Acc).
  - **TEST:** **`81.75%` Mean IoU** (`89.22%` Pet, `94.29%` Background, `61.74%` Border, `93.80%` Pixel Acc) at **`22.83 ms/img`**.

### 4.2 Instance Segmentation: Mask R-CNN (Member 5 — Table 2.3)
- **Architecture:** COCO-pretrained `maskrcnn_resnet50_fpn_v2` (`45.88M` params, `175.02 MB`), 2-class policy (`pet ∪ border → 1`, `background → 0`).
- **Selected Trial (`I3`, Fine-Tune Top-3 Stages `L2–L4`, `lr=1e-4`, Epoch 5/5):**
  - **VAL:** `98.37%` Box AP@0.5, `74.62%` Box AP@[.5:.95], `99.81%` Mask AP@0.5, `85.16%` Mask AP@[.5:.95], `91.51%` Pet IoU.
  - **TEST:** **`98.44%` Box AP@0.5**, **`81.10%` Box AP@[.5:.95]**, **`98.60%` Mask AP@0.5**, **`85.16%` Mask AP@[.5:.95]**, **`91.74%` Pet IoU** at **`40.78 ms/img`**.

### 4.3 Aligned Semantic vs. Instance TEST Comparison (3,669 Images)
Evaluated on identical `256×256` foreground (`pet ∪ border`) masks:
- **Mask R-CNN (Instance):** `91.72%` Mean Pet IoU (`95.43%` Dice) • provides bounding boxes & instance separation • `45.88M` params, `40.78 ms/img`.
- **ResNet34-UNet (Semantic):** `91.62%` Mean Pet IoU (`95.40%` Dice) • explicitly models the 3rd `border` trimap class (`61.74%` IoU) • `1.87×` smaller (`24.51M`), `1.79×` faster (`22.83 ms/img`).

---

## 5. Conclusions & Accuracy-vs-Cost Trade-Offs

1. **Classical vs. Deep Learning:** Fine-tuned deep backbones beat the best Milestone 1 K-NN (`90.52%` TEST) by `+1.19 pp` (`ResNet-50`) to `+3.76 pp` (`ConvNeXt-Tiny`) while cutting inference latency from `18.42 ms/img` down to `3.15–3.47 ms/img`.
2. **Best Practical Classifier:** **`ConvNeXt-Tiny` (`N2`)** offers the strongest overall deployment trade-off (`94.28%` TEST Acc, `3.15 ms/img`, `106.2 MB`), while **`ResNet-50` (`C2`)** is the most compact (`90.2 MB`, `23.58M` params) and **`ViT-B/16` (`RS16`)** achieves the highest VAL accuracy (`97.15%`).
3. **Segmentation Choice:** Use **`ResNet34-UNet`** when speed, low memory, or explicit trimap border delineation is required; use **`Mask R-CNN`** when object-level bounding boxes and multi-instance separation are needed.
