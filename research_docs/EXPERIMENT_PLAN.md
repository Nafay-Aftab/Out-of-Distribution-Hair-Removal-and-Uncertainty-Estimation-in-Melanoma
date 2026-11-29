# Experiment Plan

**Project:** Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Framework:** PyTorch (CUDA) with AMP (`torch.cuda.amp`)

---

## 1. Datasets & Splitting Protocol
1. **Primary Dataset (ID):** ISIC 2019 Challenge Training (`Collection 65`, 25,331 images).
   - Binary target mapping: `MEL` = 1 (Melanoma), all other 7 classes (`NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`) = 0 (Non-Melanoma).
   - Multi-class labels retained in metadata CSV for subgroup analysis (especially `BCC`/`SCC` non-melanoma malignant lesions).
   - **Grouping & Leakage Prevention:** Group by `lesion_id` where available (and verify near-duplicate perceptual hashes across images without `lesion_id`) using `StratifiedGroupKFold` / grouped stratified splitting into **80% Train / 10% Validation / 10% Test**.
2. **External Acquisition-Domain Shift Cohort:** ISIC 2020 Challenge Training (`Collection 70`, 33,126 images) — **strictly deduplicated** against ISIC 2019 by `isic_id`, `lesion_id`, and perceptual hash, with a stratified/representative evaluation cohort (e.g., all melanomas + matched/stratified benign sample or full cohort inference) preserving patient-level metadata (`patient_id`, `attribution`).
3. **Covariate Artifact Shift:**
   - Natural hair-density stratification (Clean/Low, Moderate, Heavy hair based on DullRazor mask area fraction $\rho_{\text{hair}}$).
   - Controlled synthetic hair-occlusion stress test applied to Clean ID test images (zero, light, medium, heavy synthetic curved hairs).
4. **Semantic OOD Benchmark:** Non-dermoscopic natural images (e.g., CIFAR-10 test subset / standard non-skin natural images resized to $224 \times 224$) so true semantic OOD separation is measured cleanly without conflating with dermatology domain shift.

## 2. Preprocessing & Augmentation
- **Image Size:** $224 \times 224$ (ImageNet RGB normalization).
- **DullRazor Pipeline (`src/preprocessing/dullrazor.py`):**
  - Grayscale morphological Black-Hat closing along 4 orientations ($0^\circ, 45^\circ, 90^\circ, 135^\circ$) with linear kernels.
  - Adaptive/calibrated thresholding + connected-component elongation/area filtering (to reduce false detection of compact pigmented globules) + morphological dilation.
  - Telea fast-marching inpainting (`cv2.INPAINT_TELEA`, radius 3).
  - Precompute and save hair-removed images (`data/processed/`) and binary hair masks (`data/hair_masks/`) alongside original resized images (`data/raw/`).
- **Training-Only Augmentations:** Random horizontal/vertical flip, random rotation ($\pm 25^\circ$), mild brightness/contrast/hue jitter ($\le 0.1$), random affine scale/shift. Never applied to validation/test/OOD.

## 3. Experimental Configurations (Factorial 2×2 + Ablations)
All configurations share the exact same ResNet-50 + MC Dropout head architecture, 80/10/10 split, optimizer (`AdamW`), learning rate schedule, class-weighted BCE loss, and **3 random seeds (`42`, `101`, `2026`)**:
- **Exp A (Baseline):** Trained on Original ISIC 2019 → Deterministic inference ($T=1$).
- **Exp B (DullRazor Only):** Trained on DullRazor ISIC 2019 → Deterministic inference ($T=1$).
- **Exp C (MC Dropout Only):** Trained on Original ISIC 2019 → MC Dropout inference ($T=50$; ablation $T \in \{10, 30, 50, 100\}$).
- **Exp D (Proposed Combined):** Trained on DullRazor ISIC 2019 → MC Dropout inference ($T=50$).
- **Cross-Condition Stress Tests:** Original-trained model tested on DullRazor inputs and vice versa; Natural & Synthetic hair-occlusion curves; External ISIC 2020 domain shift; Semantic OOD detection.

## 4. Evaluation, Calibration & Statistical Testing
- **Classification:** Accuracy, Precision, Recall/Sensitivity, Specificity, F1-score (validation-tuned optimal threshold via Youden's $J$ / F1), ROC-AUC, PR-AUC, Confusion Matrix.
- **Calibration & Uncertainty:** NLL, Brier Score, Expected Calibration Error (ECE, 15 bins), Reliability Diagrams, Predictive Entropy, Expected Entropy (aleatoric), Mutual Information (epistemic), Predictive STD.
- **OOD Detection:** AUROC, AUPR, FPR@95TPR comparing MSP, Predictive Entropy, Mutual Information, and Predictive STD.
- **Statistics:** 3-seed Mean $\pm$ SD, DeLong test for correlated ROC-AUC ($p$-values), paired bootstrap 95% CIs (1,000 resamples), Wilcoxon signed-rank test on paired uncertainty shifts.
- **Explainability:** Grad-CAM heatmaps comparing Original vs. DullRazor attention on TP, FP, FN, and heavy-hair cases.
