# Methodology, Research Gap, and Initial Introduction & Related Work

**Project:** Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma  
**Document Status:** Phase 2 Complete (2026-11-29)

---

## 1. Research Gap Analysis

Based on our structured review of 10 core 2024–2026 peer-reviewed studies (`LITERATURE_REVIEW_MATRIX.xlsx`) and 36 verified references (`REFERENCE_VERIFICATION.xlsx`), including our primary reference paper (Mohammed & Hassan, *Results in Engineering*, 2026 [1]), the literature splits into three largely disconnected research silos:

1. **Dermoscopic Hair Removal Without Uncertainty or OOD Analysis:** Recent hair-removal studies—including classical/morphological refinements like SharpRazor (Kasmi et al., 2023) and deep learning inpainting frameworks (Jütte et al., 2024; Shahzaib et al., 2025; Hammouda et al., 2026)—demonstrate that removing hair improves pixel reconstruction (SSIM/PSNR) and in-distribution classification accuracy. However, they treat hair removal as an unconditionally beneficial deterministic step, rarely quantifying whether morphological hair removal (e.g., DullRazor) alters predictive confidence, degrades performance on hair-free lesions by erasing fine pigmented structures, or generalizes across external acquisition domains.
2. **Uncertainty Quantification Without Artifact-Aware Preprocessing:** Uncertainty-aware melanoma frameworks—such as EG-3PEF (Mohammed & Hassan, 2026), Conformal Prediction comparisons (Fayyad et al., 2024), DermFusion (Yogesh et al., 2026), DINOv2+MCD (Kumar et al., 2026), and Evidential ViT triage (Mahin & Li, 2026)—use Monte Carlo (MC) Dropout, ensembles, or evidential heads to measure predictive entropy, variance, or calibration. Yet they operate on **unfiltered dermoscopic inputs**, leaving unexamined whether elevated predictive uncertainty stems from genuine diagnostic ambiguity/domain shift or simply from removable hair occlusions.
3. **Distribution Shift Detection Without Preprocessing Attribution:** Recent dermatology shift studies—such as SAGE (Schreyer et al., 2026) and clinical generalization analyses (Rikhye et al., 2025; Stutz et al., 2025)—highlight substantial performance drops under cross-center acquisition shifts and image artifacts. However, no prior study systematically isolates the **2×2 interaction between morphological hair removal (Original vs. DullRazor) and Bayesian uncertainty inference (Deterministic vs. MC Dropout)** across **in-distribution test data, hair-occlusion severity strata, deduplicated cross-dataset acquisition shift (ISIC 2019 → ISIC 2020), and semantic OOD benchmarks**.

### Why This Gap Matters
If hair artifacts inflate MC Dropout entropy or distort softmax probabilities, an uncertainty-aware screening system may either reject cleanable lesions unnecessarily or fail to distinguish artifact-induced uncertainty from true epistemic novelty under external distribution shift. Conversely, if DullRazor over-inpaints dark melanoma structures (pigment networks, globules, blue-white veils), it may suppress diagnostic signal and produce overconfident errors. Jointly evaluating morphological hair removal and MC Dropout uncertainty across ID, artifact-shifted, and external-domain cohorts directly tests these competing hypotheses.

---

## 2. Finalized Research Questions & Hypotheses

- **RQ1 (Artifact Mitigation vs. Lesion Preservation):** Does DullRazor morphological hair removal improve binary melanoma classification (Sensitivity, Specificity, F1, ROC-AUC, PR-AUC) on ISIC 2019 compared with unprocessed images, and how does the effect differ across Low, Moderate, and Heavy hair-occlusion strata?
  - *Hypothesis H1:* DullRazor improves sensitivity and reduces hair-spurious false negatives/positives in heavily hair-occluded lesions, while having neutral or slightly negative effect on hair-free lesions if aggressive masking removes fine pigment structures.
- **RQ2 (Cross-Dataset Generalization Under Acquisition Shift):** Does training and evaluating with DullRazor preprocessing improve generalization from ISIC 2019 to a strictly deduplicated external ISIC 2020 cohort?
  - *Hypothesis H2:* Removing acquisition-specific hair clutter reduces spurious shortcut features, though cross-dataset shifts (resolution, color balance, ~1.8% vs. ~17.8% melanoma prevalence) still require probability recalibration and uncertainty estimation.
- **RQ3 (Calibration & Error Separation via MC Dropout):** Does Test-Time MC Dropout ($T$ stochastic forward passes) yield better probability calibration (NLL, Brier Score, ECE) and stronger error separation (predictive entropy and mutual information of misclassified vs. correct predictions) than deterministic softmax inference?
  - *Hypothesis H3:* MC Dropout predictive averaging smooths overconfident logits and produces significantly higher predictive entropy and mutual information on misclassified borderline lesions.
- **RQ4 (OOD & Distribution-Shift Detection):** Can MC Dropout uncertainty scores—Predictive Entropy $H(\bar{p})$, Mutual Information $I(y; \theta | x)$, and Predictive Variance $\sigma^2$—distinguish ID test samples from (a) heavy hair-corrupted covariate shift, (b) external ISIC 2020 acquisition shift, and (c) semantic OOD inputs (non-dermoscopic / unseen categories), as measured by OOD AUROC, AUPR, and FPR@95TPR?
  - *Hypothesis H4:* Mutual information (epistemic uncertainty) provides stronger separation for semantic OOD and unfamiliar acquisition shifts than deterministic maximum softmax probability, whereas predictive entropy captures both aleatoric ambiguity and shift.
- **RQ5 (Joint Preprocessing × Uncertainty Interaction):** How does DullRazor preprocessing alter MC Dropout predictive entropy and Grad-CAM spatial attribution?
  - *Hypothesis H5:* DullRazor shifts Grad-CAM saliency away from peripheral hair strands toward the central lesion and lowers spurious aleatoric uncertainty on hair-occluded ID lesions while preserving high epistemic uncertainty on OOD inputs.

---

## 3. Precise Out-of-Distribution (OOD) Taxonomy

To ensure scientific rigor and avoid conflating ordinary test difficulty with OOD detection, we define four distinct evaluation regimes:

1. **In-Distribution (ID) Test Set:** Stratified, lesion/patient-grouped 10% held-out split from ISIC 2019 Training (`MEL` = 1 vs. Non-Melanoma = 0). No lesion or near-duplicate image appears in train/val.
2. **Covariate Artifact Shift (Hair-Occlusion Strata & Synthetic Hair Stress Test):**
   - *Natural Hair Strata:* Partitioning ID and external test images by DullRazor-detected hair area fraction $\rho_{\text{hair}}$ into Clean/Low, Moderate, and Heavy hair strata.
   - *Controlled Synthetic Hair Perturbation:* Overlaying physically realistic synthetic curved hairs (varying thickness, density, and contrast) onto clean ID test lesions to measure exact paired $\Delta$ metrics ($\Delta$AUC, $\Delta$Entropy, $\Delta$MI) with and without DullRazor.
3. **External Acquisition-Domain Shift (Cross-Dataset ISIC 2019 → ISIC 2020):**
   - Because ISIC 2019 and ISIC 2020 share contributing centers (e.g., MSKCC, Barcelona, Vienna, Queensland), we perform strict multi-stage deduplication (`isic_id`, `lesion_id`, and perceptual hash pHash/dHash distance checks) to eliminate all overlapping lesions/images.
   - Furthermore, using ISIC 2020 `attribution` metadata, we analyze both the full deduplicated ISIC 2020 cohort and an **institution-disjoint subset** where available, framing this rigorously as **acquisition-domain and class-prior shift** (not semantic OOD).
4. **Semantic OOD Benchmark:**
   - Truly out-of-distribution inputs containing neither melanocytic nor dermoscopic skin lesions (e.g., an external non-dermoscopic natural/medical image dataset such as CIFAR-10 / ImageNet-subset or non-lesion skin/texture images) PLUS an auxiliary **unseen-lesion-type sensitivity check** (e.g., evaluating how the binary classifier behaves on rare non-melanoma vascular/dermatofibroma lesions).

---

## 4. Proposed Methodology & Experimental Design

### 4.1 Model Architecture & MC Dropout Integration
To isolate preprocessing and uncertainty effects without multi-backbone ensemble bloat (and compatible with 4 GB VRAM reproducibility), we adopt a single strong transfer-learning backbone: **ResNet-50** (and optionally validate consistency against **EfficientNet-B0** if time/compute permits, or keep ResNet-50 as the single clean benchmark backbone per Section 6.1 guidance).
- **Classifier Head with MC Dropout:** Replace the backbone's final fully connected layer with:
  $$\text{GAP}(f_{\text{enc}}(x)) \rightarrow \text{Dropout}(p) \rightarrow \text{Linear}(d, 256) \rightarrow \text{ReLU} \rightarrow \text{Dropout}(p) \rightarrow \text{Linear}(256, 1)$$
  with dropout probability $p = 0.3$ (or $0.5$, tuned on validation calibration/AUC) and an optional mid-stage spatial dropout block before the final pooling stage so stochasticity affects high-level spatial representations as well as classification weights.
- **Class Imbalance Handling:** Positive class weighting $w_{\text{pos}} = N_{\text{neg}} / N_{\text{pos}}$ in `BCEWithLogitsLoss` computed **strictly from the training split** (never validation/test).
- **Test-Time MC Dropout Inference:** Keep `Dropout` layers in `.train()` mode while keeping `BatchNorm` layers strictly in `.eval()` mode across $T$ stochastic forward passes ($T=30$ or $T=50$, with sensitivity check up to $T=100$ matching Mohammed & Hassan [1]).

### 4.2 Mathematical Formulations
1. **DullRazor Hair Mask & Inpainting:**
   - Convert RGB image $I$ to grayscale $G$ (or luminance channel / min-max channel projection).
   - Apply directional morphological closing along $K$ orientations $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ (or $0^\circ, 30^\circ, \dots$) with linear structuring elements $B_\theta$ of length $L$:
     $$M_{\text{bh}}(x,y) = \max_{\theta} \left( (G \bullet B_\theta)(x,y) - G(x,y) \right)$$
   - Threshold $M_{\text{bh}} > \tau_{\text{hair}}$ (adaptive/Otsu or fixed calibrated threshold), apply morphological dilation/area-filtering to remove isolated pigment specks while retaining elongated hair filaments, producing binary hair mask $\Omega_H$.
   - Reconstruct masked pixels $(x,y) \in \Omega_H$ using Fast Marching (Telea) or Navier-Stokes PDE inpainting from boundary neighborhoods $\partial \Omega_H$, yielding hair-removed image $\tilde{I} = \mathcal{R}_{\text{DR}}(I)$.
2. **MC Dropout Predictive Distribution & Uncertainty Decomposition:**
   - Given $T$ stochastic forward passes $\{p^{(t)}(y=1 \mid x)\}_{t=1}^T$ where $p^{(t)} = \sigma(z^{(t)})$:
     $$\bar{p}(y \mid x) = \frac{1}{T} \sum_{t=1}^T p^{(t)}(y \mid x)$$
   - **Predictive Entropy (Total Uncertainty):**
     $$H[\bar{p}(y \mid x)] = -\sum_{c \in \{0,1\}} \bar{p}(y=c \mid x) \log \bar{p}(y=c \mid x)$$
   - **Expected Entropy (Aleatoric Uncertainty):**
     $$\mathbb{E}_{q(\theta)}[H(y \mid x, \theta)] = -\frac{1}{T} \sum_{t=1}^T \sum_{c \in \{0,1\}} p^{(t)}(y=c \mid x) \log p^{(t)}(y=c \mid x)$$
   - **Mutual Information / BALD (Epistemic Uncertainty):**
     $$I(y; \theta \mid x, \mathcal{D}) = H[\bar{p}(y \mid x)] - \mathbb{E}_{q(\theta)}[H(y \mid x, \theta)]$$
   - **Predictive Standard Deviation:**
     $$\sigma(x) = \sqrt{\frac{1}{T}\sum_{t=1}^T \left(p^{(t)}(y=1 \mid x) - \bar{p}(y=1 \mid x)\right)^2}$$
   - **Deterministic Confidence Baseline:** Maximum Softmax Probability $\text{MSP}(x) = \max_c p(y=c \mid x)$ (or $1 - \text{MSP}(x)$ as uncertainty score).

### 4.3 Factorial 2×2 Experimental Matrix (Same Architecture, Splits, Seeds)
- **Experiment A (Baseline):** Original images + Deterministic inference ($T=1$, dropout off).
- **Experiment B (Hair Removal Only):** DullRazor-processed images + Deterministic inference.
- **Experiment C (MC Dropout Only):** Original images + MC Dropout inference ($T=50$, sensitivity check $T \in \{10, 30, 50, 100\}$).
- **Experiment D (Proposed Combined):** DullRazor-processed images + MC Dropout inference.
- **Cross-Validation / Multi-Seed Protocol:** Repeat training across **3 independent random seeds** (e.g., seeds `42`, `101`, `2026`) on the exact same leakage-free 80/10/10 ISIC 2019 split. Report mean $\pm$ SD, **DeLong test** ($p$-value) for correlated ROC-AUC comparisons, **paired bootstrap 95% CIs** for F1/PR-AUC/ECE/NLL, and **Wilcoxon signed-rank test** for paired uncertainty shifts before/after DullRazor.

---

## 5. Initial 1-Page Introduction & Related Work Draft (Task 1 Deliverable 3)

### I. Introduction
Melanoma is the deadliest form of skin cancer, accounting for the majority of skin cancer-related mortality despite representing a smaller fraction of cutaneous malignancies [1], [2]. Early dermoscopic screening substantially improves patient survival, motivating widespread adoption of convolutional neural networks (CNNs) and vision transformers for automated melanoma classification [3], [4]. Nevertheless, translating dermoscopic classifiers from curated benchmarks into clinical workflows remains hindered by three coupled challenges: (i) **dermoscopic imaging artifacts**, particularly body hair occluding lesion borders and pigment networks [5], [6]; (ii) **acquisition and domain distribution shifts** across clinics, dermatoscopes, and patient cohorts [7], [8]; and (iii) **overconfident predictions** on ambiguous or out-of-distribution (OOD) inputs [9], [10].

Classical morphological hair-removal algorithms, pioneered by Lee et al.'s DullRazor [11] and extended by SharpRazor [12] and recent deep inpainting networks [6], [13], suppress dark linear hair structures before classification. Yet morphological filtering is imperfect: aggressive masks can inadvertently erode genuine melanoma structures such as atypical pigment networks or streaks, and its downstream impact on predictive uncertainty remains poorly understood. Conversely, recent uncertainty-aware frameworks—notably Mohammed and Hassan's Entropy-Guided Three-Phase Ensemble Framework (EG-3PEF) [1]—demonstrate that predictive entropy and Monte Carlo (MC) Dropout [14] separate straightforward lesions from borderline cases, while multi-criterion OOD detectors such as SAGE [7] and conformal predictors [15] flag distribution shifts. Crucially, however, EG-3PEF and related uncertainty pipelines operate on unfiltered images and treat MC Dropout solely as a post-hoc check on in-distribution splits, without investigating how hair removal interacts with uncertainty calibration or OOD detection.

To bridge this gap, we present a systematic empirical study of **DullRazor morphological hair removal combined with Test-Time MC Dropout uncertainty estimation** across in-distribution (ISIC 2019), hair-occlusion covariate shift, deduplicated cross-dataset acquisition shift (ISIC 2019 $\rightarrow$ ISIC 2020), and semantic OOD benchmarks.

### II. Related Work
**Dermoscopic Hair Removal:** Lee et al. [11] introduced DullRazor using grayscale morphological closing across multiple orientations followed by bilinear interpolation. Kasmi et al. [12] proposed SharpRazor with tri-directional gradients and adaptive thresholding for dark/white hair and ruler marks. Recently, deep generative and segmentation-based hair-removal methods—including EBAT [16], synthetic-hair CNN benchmarks by Jütte et al. [17], Residual U-Net + TELEA pipelines by Shahzaib et al. [13], and U-Net artifact removal by Hammouda et al. [6]—reported gains in SSIM/PSNR and in-domain accuracy. Wang et al. [5] further quantified how hair presence degrades AI lesion diagnosis. Unlike these studies, we evaluate classical DullRazor specifically with respect to **epistemic/aleatoric uncertainty shifts and cross-dataset generalization**, explicitly auditing cases where hair removal aids versus harms clinical saliency.

**Uncertainty Estimation & OOD Detection in Dermatology:** Gal and Ghahramani [14] established MC Dropout as a tractable Bayesian approximation, while Kendall and Gal [18] and Hüllermeier and Waegeman [19] formalized the decomposition into aleatoric and epistemic uncertainty via expected entropy and mutual information. In dermoscopy, Guo et al. [20] and Ovadia et al. [21] highlighted miscalibration under dataset shift; Fayyad et al. [15] benchmarked Conformal Prediction, MC Dropout, and Evidential Deep Learning under domain shift; Kumar et al. [22] paired DINOv2 with MC Dropout; Yogesh et al. [23] combined ResNet-50/ViT with MC Dropout and temperature scaling; and Schreyer et al. [7] introduced SAGE for multi-center dermatology shift detection. Most recently, Mohammed and Hassan [1] embedded Shannon entropy routing into EG-3PEF with $T=100$ MC Dropout verification on ISIC 2019. However, **no prior work jointly evaluates morphological hair removal and MC Dropout uncertainty decomposition under unified ID, artifact-shift, acquisition-shift, and semantic-OOD protocols**, which constitutes the explicit contribution of this work.

*(Note: Citation indices in this standalone draft will be harmonized to match sequential order of first appearance in the final `paper/main.tex` manuscript.)*
