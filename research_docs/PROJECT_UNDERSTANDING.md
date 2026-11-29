# Project Understanding: Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma

**Document Status:** Phase 1 Complete (2026-11-29)  
**Project Root:** `d:\Computer Vision Paper`  
**Target GitHub Repository:** `https://github.com/Nafay-Aftab/Out-of-Distribution-Hair-Removal-and-Uncertainty-Estimation-in-Melanoma`

---

## 1. Research Topic & Objectives

- **Paper Title:** *Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma* (preserved as specified in `Paper Topics.pdf`, Topic 7).
- **Primary Objective:** Develop, experimentally validate, and document an academically rigorous, reproducible computer vision pipeline investigating how **DullRazor morphological hair removal** and **Test-Time Monte Carlo (MC) Dropout uncertainty estimation** interact under **in-distribution (ID)**, **hair-artifact covariate shift**, **cross-dataset acquisition-domain shift (ISIC 2019 → ISIC 2020)**, and **semantic out-of-distribution (OOD)** conditions in binary melanoma classification.
- **Core Technical Focus:**
  1. DullRazor morphological filtering for dermoscopic hair detection and inpainting.
  2. Test-Time MC Dropout for predictive uncertainty quantification (predictive entropy, expected entropy, mutual information / epistemic uncertainty, predictive variance, maximum softmax probability).
  3. Principled OOD and domain-shift evaluation separating acquisition shift, hair-artifact severity shift, and semantic OOD.
  4. Comparative ablation across preprocessing (Original vs. DullRazor) and inference (Deterministic vs. MC Dropout), paired with statistical significance testing and Grad-CAM explainability.

---

## 2. Assignment Requirements (`Paper Topics.pdf`)

Extracted directly from `d:\Computer Vision Paper\Paper Topics.pdf` (Pages 1–8):

- **Topic 7 (Dermatological & Histopathology AI):**
  - Title: *Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma*
  - Datasets: ISIC 2019 / ISIC 2020
  - Focus: DullRazor morphological filtering combined with Test-Time Monte Carlo (MC) Dropout.
- **Task 1 — Problem Formulation & Literature Matrix:**
  - Identify **10 core reference papers** (IEEE/Springer/Elsevier/Scopus-indexed) related to the topic published within the last 3 years (2024–2026).
  - Create a Literature Review Matrix (`Author/Year`, `Proposed Method`, `Dataset Used`, `Key Results`, `Limitations/Gaps`).
  - Draft a 1-page Introduction & Related Work section detailing the explicit research gap.
- **Task 2 — Dataset Pipeline & Exploratory Preprocessing:**
  - Structure assigned dataset with an **80/10/10 split** (Train / Validation / Test), stratified and leakage-free (grouped by lesion/patient ID where available).
  - Implement domain-specific preprocessing (DullRazor hair detection, morphological operations, mask refinement, inpainting, normalization) and training-only domain data augmentation.
  - Submit Python scripts / Jupyter Notebook + a **Data Summary Grid** displaying at least **5 preprocessed sample images** alongside hair masks and ground-truth labels.
- **Task 3 — Baseline Model & Proposed Architecture Design:**
  - Train a standard baseline classifier (e.g., ResNet-50 or EfficientNet-B0/B3) on the dataset.
  - Implement the proposed pipeline (DullRazor + MC Dropout uncertainty-aware classification and OOD scoring).
  - Submit clean PyTorch code and a detailed **Architectural Block Diagram**.
- **Task 4 — Empirical Evaluation, Ablation Study & Explainability:**
  - Compute quantitative classification, calibration, and OOD metrics with **statistical significance ($p$-values, confidence intervals)**.
  - Conduct a structured **Ablation Study** isolating DullRazor and MC Dropout contributions.
  - Generate **Grad-CAM explainability visualizations** comparing model attention on original vs. hair-removed images.
- **Task 5 — Final IEEE Paper Drafting & Camera-Ready Submission:**
  - Format full paper in **official IEEE 2-column conference LaTeX** (`\documentclass[conference]{IEEEtran}`) with BibTeX (`.bib`).
  - Minimum **3–4 high-resolution figures** (all referenced in text).
  - Numbered mathematical equations cited explicitly in text.
  - Minimum **2 structured tables** (Literature comparison table + Quantitative ablation table, plus supporting dataset/OOD/calibration tables).
  - **Strict Reference Distribution Requirements:**
    - Total peer-reviewed references: **$\ge 30$**
    - Recent literature ($\ge 2020$): **$\ge 70\%$ ($\ge 21$)**
    - Last 3 years (2024–2026): **$\ge 30\%$ ($\ge 9$)**
    - Current year (2026): **$\ge 15\%$ ($\ge 5$)**
    - Sequential IEEE numeric citations (`[1]`, `[2]–[4]`).
  - Public/clean GitHub repository containing `src/`, `weights/` (with checkpoint download link if files are large), `notebooks/`, `requirements.txt`, and `README.md`.

---

## 3. Primary Reference Paper Analysis

**Citation:** A. J. Mohammed and M. M. Hassan, *"Uncertainty-aware skin cancer classification using entropy-guided multi-phase ensemble learning,"* *Results in Engineering*, vol. 32, p. 111988, 2026, doi: `10.1016/j.rineng.2026.111988` (read from `1-s2.0-S2590123026030100-main.pdf`).

### 3.1 Key Methodological Elements of EG-3PEF
- **Problem Addressed:** Most skin lesion classifiers apply a single CNN or static ensemble uniformly to all samples and treat uncertainty solely as a post-hoc diagnostic readout rather than integrating it into the decision process.
- **Three-Stage Architecture:**
  1. **Base Stage (L1):** A trained routing backbone computes Shannon predictive entropy $H(x) = -\sum_{k=1}^K p_k(x)\log p_k(x)$ in a single forward pass. Samples are routed via a validation-derived median entropy threshold $\tau$: $H(x) \le \tau \rightarrow$ Certain Phase (L2); $H(x) > \tau \rightarrow$ Uncertain Phase (L3).
  2. **Certain Phase (L2):** High-confidence samples classified without retraining/augmentation using either soft voting or **Entropy-Filtered Soft Voting (EFSV)** (selecting top-$k$ lowest-entropy models per sample).
  3. **Uncertain Phase (L3):** Ambiguous boundary samples; training samples with $H(x) > \tau$ receive targeted **MixUp–CutMix** oversampling, and L3 candidate backbones are retrained from scratch on the merged set.
- **MC Dropout Role in EG-3PEF:** Used with $T = 100$ stochastic forward passes **only for post-hoc uncertainty verification (Mean STD)** to confirm phase-specific model selection; explicitly noted as *not* influencing routing decisions, classifications, or OOD detection.
- **Experimental Setup & Results:** TensorFlow/Keras on Kaggle P100, $256 \times 256$ inputs, 4 candidate backbones (DenseNet201, EfficientNetB4, ResNet152V2, InceptionResNetV2), BCE with label smoothing ($0.05$) and L2 regularization ($10^{-4}$). Reported 97.60% ACC / 0.9969 AUC on ISIC 2019 (11,879 train / 2,000 test) and 97.42% ACC / 0.9944 AUC on a Kaggle Skin Cancer dataset (2,637 train / 660 test).

### 3.2 Reported Limitations & Direct Relevance to Our Study
1. **Hair & Dermoscopic Artifacts Unaddressed:** Mohammed and Hassan explicitly cite hair, illumination variation, and noise in Section 1 as major clinical challenges, yet their pipeline applies no morphological hair removal and does not evaluate how hair artifacts inflate predictive entropy or degrade decision boundaries.
2. **Post-Hoc MC Dropout Only (No Calibration or OOD Detection):** They report only Mean STD of softmax probabilities on in-distribution test splits, without decomposing **epistemic vs. aleatoric uncertainty** (Mutual Information vs. Expected Entropy), without **calibration metrics** (NLL, Brier Score, ECE), and without **OOD detection benchmarks** (AUROC, AUPR, FPR@95TPR).
3. **Lack of External Multi-Center / Cross-Dataset Validation:** Both datasets in EG-3PEF were trained and tested independently in-domain; Section 5 explicitly acknowledges the lack of external validation across differing acquisition protocols, devices, and distributions.
4. **Heavy Multi-Backbone Complexity:** EG-3PEF requires 4+ large CNN backbones plus L3 retraining and $T=100$ MC passes. Our study deliberately avoids multi-backbone ensemble bloat, focusing on a **single reproducible backbone** with controlled preprocessing (DullRazor) and MC Dropout inference so every effect is cleanly isolated.

---

## 4. Existing Implementation & Environment Status

- **Local Workspace (`d:\Computer Vision Paper`):** Contains only `Paper Topics.pdf` and `1-s2.0-S2590123026030100-main.pdf`. No source code, notebooks, data, or `.git` directory exist locally yet.
- **GitHub Repository Inspection:**
  - `Invoke-RestMethod` to public GitHub API returned `404` (private or not public).
  - `git ls-remote` with `GIT_TERMINAL_PROMPT=0` exited with code `0` and empty output, whereas a non-existent repository returned exit code `128` (`Repository not found`). This confirms the target repository exists, is **private** (accessible via configured local Git credentials), and is currently **empty** (no commits or branches yet).
  - No remote pushes will be performed without explicit user approval.
- **Hardware & Software Environment:**
  - OS: Windows
  - GPU: **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** — dictates lightweight/efficient architecture selection (e.g., ResNet-50 or EfficientNet-B0/B2 at $224 \times 224$ or $256 \times 256$ with AMP FP16 mixed precision) and disciplined dataset sizing/caching.
  - Disk space: **~176.8 GB free on `D:`**, **~9.1 GB free on `C:`** → Virtual environment (`.venv`), `uv` cache, PyTorch/timm weights, and ISIC data MUST reside on `D:\` to avoid exhausting `C:`.
  - Tools: Python 3.10.10, `uv 0.11.32`. LaTeX compiler (`pdflatex`/`tectonic`) not yet installed locally (will address in Phase 8 via local TeX installation or portable `tectonic` if needed).

---

## 5. Dataset Investigation (Verified via ISIC Archive API v2)

Live inspection of `https://api.isic-archive.com/api/v2/` confirmed:
- **ISIC 2019 Challenge Training (Collection ID `65`):** 25,331 dermoscopic images (public, CC-0 / CC-BY-NC depending on source), sourced from HAM10000, BCN20000, and MSK. Includes `diagnosis_1` (`Benign` / `Malignant` / `Indeterminate`), `diagnosis_2`, `diagnosis_3` (8-class diagnoses: `MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`), and partial `lesion_id` / `attribution` metadata.
- **ISIC 2019 Challenge Test (Collection ID `72`):** 8,238 images (note: ISIC Archive v2 exposes updated clinical diagnosis fields for Challenge 2019 test entries where available, though original challenge labels were withheld).
- **ISIC 2020 Challenge Training / SIIM-ISIC (Collection ID `70`):** 33,126 images, rich metadata including `patient_id`, `lesion_id`, `attribution` (contributing institution), `age_approx`, `sex`, `anatom_site_1`, and `diagnosis_1`/`diagnosis_3` (binary melanoma target; notably highly imbalanced ~1.76% melanoma vs. ~17.8% in ISIC 2019).
- **ISIC 2020 Challenge Test (Collection ID `68`):** 10,982 images.

### Critical Leakage & OOD Design Consideration
ISIC 2019 and ISIC 2020 share several contributing institutions (e.g., MSKCC, Hospital Clinic de Barcelona, Medical University of Vienna, University of Queensland). Therefore, **ISIC 2020 cannot be blindly declared OOD without checking overlap**. Our pipeline will:
1. Check and strip any duplicate `isic_id`, `lesion_id`, or near-duplicate image perceptual hashes between ISIC 2019 and ISIC 2020.
2. Separate **in-distribution (ID)** evaluation (lesion-grouped 80/10/10 split of ISIC 2019) from **external acquisition-domain shift** evaluation (deduplicated ISIC 2020, and institution-disjoint subsets), **covariate hair-artifact shift** (natural heavy-hair stratum + controlled synthetic hair occlusion), and **semantic OOD** (unseen diagnostic categories / non-dermoscopic natural image OOD benchmark).

---

## 6. Research Questions (Initial Formulation)

1. **RQ1 (Artifact Mitigation vs. Information Loss):** Does DullRazor morphological hair removal improve binary melanoma classification sensitivity, specificity, and PR-AUC on ISIC 2019 compared with unprocessed images, and how does this effect vary across low-, moderate-, and heavy-hair occlusion strata?
2. **RQ2 (Preprocessing Under Domain Shift):** Does a model trained on DullRazor-preprocessed ISIC 2019 generalize better or worse to external acquisition-shifted ISIC 2020 images than a model trained on raw dermoscopic images?
3. **RQ3 (Uncertainty Calibration & Error Correlation):** Does Test-Time MC Dropout provide better-calibrated probability estimates (NLL, Brier Score, ECE) and stronger separation between correct and misclassified lesions via predictive entropy and mutual information than deterministic softmax inference?
4. **RQ4 (OOD & Artifact-Shift Detection):** Can MC Dropout epistemic uncertainty (mutual information) and predictive entropy reliably distinguish ID test lesions from (a) heavy hair-corrupted inputs, (b) external-domain ISIC 2020 cohorts, and (c) semantic OOD inputs?
5. **RQ5 (Interaction of Hair Removal and Uncertainty):** Does morphological hair removal reduce spurious artifact-driven predictive uncertainty on hair-occluded lesions while preserving high epistemic uncertainty on genuinely ambiguous or out-of-distribution samples?

---

## 7. Technical Challenges & Assumptions

- **Hardware Constraints (4 GB VRAM):** Using ResNet-50 / EfficientNet-B0 with PyTorch AMP (`torch.amp.autocast`), batch size 16–32, image size $224 \times 224$, and local SSD storage on `D:` keeps full 80/10/10 training and $T$-pass MC Dropout inference feasible within reasonable runtime.
- **Label Mapping Consistency:** ISIC 2019 multi-class labels will be mapped cleanly and transparently to binary Melanoma (`MEL` = 1) vs. Non-Melanoma (`NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC` = 0)—Wait: we will verify whether `BCC` and `SCC` (malignant non-melanoma) should be treated as Non-Melanoma (strict *Melanoma vs. Non-Melanoma* task, matching our title and ISIC 2020's melanoma target!) vs. Benign vs. Malignant. **Decision to verify in Phase 2/3:** Because ISIC 2020's target is specifically **Melanoma vs. Benign/Non-Melanoma** (1 vs. 0), mapping ISIC 2019 to **Melanoma (`MEL` = 1) vs. Non-Melanoma (0)** ensures **exact semantic label alignment** between ISIC 2019 and ISIC 2020! We will also explicitly analyze non-melanoma malignant lesions (`BCC`/`SCC`) as a hard clinically relevant subgroup / semantic shift sensitivity check.
- **DullRazor False Positives on Pigmented Structures:** Classical DullRazor can mistakenly flag dark pigment networks, streaks, or regression structures as hair. We will tune morphological structuring element lengths, grayscale closing thresholds, and Telea/Navier-Stokes inpainting radii, and inspect failure cases visually + via Grad-CAM.

---

## 8. Expected Deliverables & Roadmap

1. **Phase 1 (Done):** Workspace, PDF, GitHub, and ISIC API inspection; `PROJECT_UNDERSTANDING.md` and `phase_execution_log.md`.
2. **Phase 2:** Verified 30+ peer-reviewed literature search ($\ge 21$ from $\ge 2020$, $\ge 9$ from 2024–2026, $\ge 5$ from 2026), `LITERATURE_REVIEW_MATRIX.xlsx` (10 core 2024–2026 papers), `REFERENCE_VERIFICATION.xlsx`, `METHODOLOGY_AND_RESEARCH_GAP.md`, and 1-page Introduction & Related Work draft.
3. **Phase 3:** Reproducible ISIC 2019 & ISIC 2020 downloader/loader, deduplication & leakage audit, 80/10/10 grouped stratified split, DullRazor implementation + validation, augmentation pipeline, EDA & Data Summary Grid ($\ge 5$ samples).
4. **Phase 4–5:** Baseline classifier + MC Dropout uncertainty & OOD pipeline + architectural block diagram.
5. **Phase 6–7:** Comparative experiments (A/B/C/D + OOD + hair-severity + multi-seed statistical significance + Grad-CAM explainability), plots, and tables.
6. **Phase 8–10:** Complete IEEE LaTeX manuscript + BibTeX + compiled PDF + clean GitHub-ready repository + final QA checklist.
