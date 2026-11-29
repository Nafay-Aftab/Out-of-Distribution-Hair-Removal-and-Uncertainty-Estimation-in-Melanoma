# Phase Execution & Research Decision Log

This log tracks every phase, experimental milestone, architectural/methodological decision, verification result, and error encountered throughout the project. Entries are append-only and reflect actual observed outputs.

---

## Log Entry 001 — Phase 1: Project Inspection & Environment Verification
- **Date:** 2026-11-29
- **Phase:** Phase 1 — Project inspection and requirement extraction
- **Objective:** Inspect root directory, read assignment and reference paper PDFs completely, verify GitHub repository accessibility, verify local compute/tools, and inspect ISIC 2019/2020 dataset metadata via ISIC Archive API v2.
- **Work Completed:**
  - Listed workspace root (`d:\Computer Vision Paper`): found `Paper Topics.pdf` (8 pages) and `1-s2.0-S2590123026030100-main.pdf` (15 pages). No `.git`, source code, or data files exist locally yet.
  - Read all 8 pages of `Paper Topics.pdf` and extracted Topic 7 requirements, Tasks 1–5 deliverables, formatting rules, and strict reference distribution thresholds ($\ge 30$ peer-reviewed refs, $\ge 21$ from $\ge 2020$, $\ge 9$ from 2024–2026, $\ge 5$ from 2026).
  - Read all 15 pages of `1-s2.0-S2590123026030100-main.pdf` (Mohammed & Hassan, *Results in Engineering*, 2026, DOI: `10.1016/j.rineng.2026.111988`) and documented EG-3PEF methodology, EFSV, targeted MixUp-CutMix, post-hoc MC Dropout ($T=100$), datasets, ablations, and reported limitations.
  - Verified GitHub repository `https://github.com/Nafay-Aftab/Out-of-Distribution-Hair-Removal-and-Uncertainty-Estimation-in-Melanoma`: public REST API returned `404`, while authenticated `git ls-remote` with `GIT_TERMINAL_PROMPT=0` exited `0` with empty refs (confirming the repository exists, is private, and currently has no commits).
  - Verified local hardware/software: Windows OS, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), Python 3.10.10, `uv 0.11.32`, ~176.8 GB free on `D:`, ~9.1 GB free on `C:`. `pdflatex`/`tectonic` not currently installed. PyTorch/OpenCV not yet installed in global Python (will create an isolated `.venv` on `D:`).
  - Verified ISIC Archive API v2 accessibility and collection counts: Collection 65 (Challenge 2019 Training: 25,331 images), Collection 72 (Challenge 2019 Test: 8,238 images), Collection 70 (Challenge 2020 Training: 33,126 images), Collection 68 (Challenge 2020 Test: 10,982 images).
- **Files Created:**
  - `research_docs/PROJECT_UNDERSTANDING.md`
  - `research_docs/phase_execution_log.md`
- **Decisions Made:**
  1. All virtual environments, package caches, pretrained weights, and ISIC datasets will be stored on `D:\` (`d:\Computer Vision Paper\.venv`, `d:\Computer Vision Paper\data`, etc.) to protect `C:` (~9.1 GB free).
  2. Binary label alignment between ISIC 2019 and ISIC 2020 will use **Melanoma (1) vs. Non-Melanoma (0)** so both datasets share the exact same clinical target definition, while analyzing non-melanoma malignancies (`BCC`/`SCC`) carefully in subgroup/OOD diagnostics.
  3. Because ISIC 2019 and ISIC 2020 share contributing institutions (e.g., MSKCC, Barcelona, Vienna, Queensland), ISIC 2020 will undergo strict `isic_id`, `lesion_id`, and perceptual-hash deduplication and be framed rigorously as **external acquisition-domain shift**, distinct from **hair-artifact covariate shift** and **semantic OOD**.
- **Errors / Blockers Encountered:**
  - `pdflatex` is not installed locally (non-blocking until Phase 8; can install `tectonic` or MiKTeX when compiling the LaTeX manuscript).
  - Global Python lacks `torch`, `cv2`, `timm`, etc. (will initialize a dedicated CUDA-enabled `uv` `.venv` in Phase 3).
- **Remaining Tasks:** Proceed to Phase 2 — Literature Review, Reference Verification ($\ge 30$ verified peer-reviewed papers), Research Gap, and Methodology Design.

---

## Log Entry 002 — Phase 2: Literature Review, Reference Verification & Methodology Design
- **Date:** 2026-11-29
- **Phase:** Phase 2 — Literature review and methodology
- **Objective:** Identify and verify $\ge 30$ peer-reviewed references meeting strict recency thresholds, compile the 10-paper core literature matrix (2024–2026), define the research gap, OOD taxonomy, mathematical formulations, and experimental plan, and draft the 1-page Introduction & Related Work section.
- **Work Completed:**
  - Queried OpenAlex and web bibliographic records across dermoscopic hair removal, melanoma classification, Bayesian uncertainty estimation (MC Dropout), calibration, and dermatology distribution shifts.
  - Verified 36 peer-reviewed references with exact DOIs, authors, venues, and publication years (`research_docs/verified_refs_raw.json` + `research_docs/REFERENCE_VERIFICATION.xlsx`):
    - Total verified peer-reviewed references: **36** (requirement $\ge 30$)
    - Published $\ge 2020$: **29 (80.6%)** (requirement $\ge 21$ / $70\%$)
    - Published $2024\text{--}2026$: **22 (61.1%)** (requirement $\ge 9$ / $30\%$)
    - Published $2026$: **9 (25.0%)** (requirement $\ge 5$ / $15\%$)
    - Core 2024–2026 literature matrix papers: **10** (`research_docs/LITERATURE_REVIEW_MATRIX.xlsx`)
  - Finalized research gap, 5 testable research questions & hypotheses, 4-regime OOD taxonomy (ID, hair-artifact covariate shift, deduplicated ISIC 2019→2020 acquisition shift, semantic OOD), and 2×2 factorial methodology in `research_docs/METHODOLOGY_AND_RESEARCH_GAP.md`.
- **Files Created:**
  - `research_docs/verified_refs_raw.json`
  - `research_docs/LITERATURE_REVIEW_MATRIX.xlsx`
  - `research_docs/REFERENCE_VERIFICATION.xlsx`
  - `research_docs/METHODOLOGY_AND_RESEARCH_GAP.md`
- **Decisions Made:**
  1. Use **ResNet-50** (with custom MC Dropout classification head) as the single controlled backbone across all 2×2 configurations (Original vs. DullRazor × Deterministic vs. MC Dropout) so causal attribution is clean and GPU compute on RTX 3050 4 GB VRAM remains rigorous and multi-seed reproducible.
  2. Explicitly separate **hair-covariate shift**, **external acquisition-domain shift (deduplicated ISIC 2020)**, and **semantic OOD** so claims never overreach experimental evidence.
- **Remaining Tasks:** Phase 3 — Set up CUDA PyTorch `.venv` on `D:`, build ISIC 2019/2020 metadata & image downloader, run leakage/deduplication checks, create 80/10/10 split, implement DullRazor preprocessing & Data Summary Grid.

---

## Log Entry 003 — Phase 3: Dataset Acquisition, Deduplication, Splitting & DullRazor Preprocessing
- **Date:** 2026-11-29
- **Phase:** Phase 3 — Dataset and preprocessing
- **Objective:** Build reproducible ISIC 2019 & 2020 loaders, create zero-leakage lesion-grouped 80/10/10 splits, deduplicate ISIC 2020 against ISIC 2019, calibrate and run DullRazor hair removal, and generate EDA visualizations.
- **Work Completed:**
  - Downloaded official ISIC 2019 & 2020 ground-truth, metadata, and duplicates CSVs.
  - Built lesion-grouped 80/10/10 stratified split (`data/isic2019_splits.csv`): Train `20,338` (`16,651` Non-MEL / `3,687` MEL), Val `2,510` (`2,103` / `407`), Test `2,483` (`2,055` / `428`); verified 0 `lesion_id` leakage across splits.
  - Identified and resolved `_downsampled` suffix on `2,074` ISIC 2019 IDs so all `25,331` images downloaded with `0` missing files.
  - Deduplicated ISIC 2020 (`33,126` total $\rightarrow$ `425` internal duplicates removed $\rightarrow$ `32,701` $\rightarrow$ `2,981` sampled cohort $\rightarrow$ `54` exact `dHash` perceptual collisions against ISIC 2019 removed $\rightarrow$ **`2,927`** final external cohort: `571` MEL / `2,356` Non-MEL).
  - Visually tuned DullRazor (`kernel_length=13`, `blackhat_threshold=22`, `min_component_area=14`, `min_aspect_ratio=2.4`, `max_fill_ratio=0.35`, `vignette_gray_threshold=30`, `border_margin=8`, Telea radius `3`) after observing over-masking of pigment networks at `thr=15` and vignette borders at `thr_fov=15`.
  - Preprocessed all `25,331` ISIC 2019 (`low`: `13,262`, `moderate`: `6,652`, `heavy`: `5,417`) and `2,927` ISIC 2020 images.
  - Generated `paper/figures/fig1_architecture.png`, `paper/figures/fig2_dullrazor_summary_grid.png`, `results/figures/eda_distributions.png`, and `results/figures/augmentation_samples.png`.
- **Files Created / Updated:**
  - `src/data/download_isic.py`, `src/data/prepare_splits.py`, `src/data/dataset.py`, `src/preprocessing/dullrazor.py`, `src/evaluation/visualize.py`
  - `data/isic2019_splits.csv`, `data/isic2020_dedup.csv`, `data/isic2020_eval_cohort.csv`, `data/dedup_audit.json`
- **Decisions Made:**
  1. Standardized DullRazor on `256x256` RGB thumbnails with strict FOV border exclusion and component elongation/fill filtering to balance hair removal against pigment-network preservation.
  2. Retained perceptual `dHash` cross-dataset collision removal (`54` images dropped) as an explicit leakage safeguard.
- **Remaining Tasks:** Phase 4–6 — Train ResNet-50 models (Original vs. DullRazor across 3 seeds `42, 101, 2026`), run MC Dropout inference, OOD evaluations, synthetic hair stress tests, statistical significance tests, and Grad-CAM.


---

## Log Entry 004 — Phase 4 & 5: Backbone Selection Pilot & Seed-42 Baseline/DullRazor Training
- **Date:** 2026-11-29
- **Phase:** Phase 4 & 5 — Architecture benchmarking and model training (Seed 42)
- **Objective:** Benchmark training throughput and VRAM behavior on the local RTX 3050 Laptop GPU (4 GB VRAM), resolve Windows `DataLoader` multiprocessing issues, finalize the backbone + MC Dropout architecture, and complete Seed-42 training for both Original and DullRazor branches.
- **Work Completed:**
  - Ran a controlled 1-epoch pilot comparing `resnet50` (`9m 01s/epoch`, `val_AUC=0.8597`) vs. `efficientnet_b0` (`3m 37s/epoch` with single-process threaded prefetching, `val_AUC=0.8621`, ~2.5× faster with comparable/higher initial validation AUC and lower VRAM pressure on the 18 W-throttled RTX 3050 Laptop GPU).
  - Resolved Windows `WinError 1455` (`DataLoader` `num_workers > 0` pagefile exhaustion from PyTorch CUDA DLL duplication) by enforcing `num_workers=0` paired with a single-process threaded `iter_prefetched` pipeline in `src/training/train.py`.
  - Updated `src/models/classifier.py` and `paper/figures/fig1_architecture.png` to document `EfficientNet-B0` (`1280-d` pooled representation $\rightarrow$ `Dropout(p=0.3)` $\rightarrow$ `Linear(1280, 256)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(p=0.3)` $\rightarrow$ `Linear(256, 1)`).
  - Extracted `1,000` CIFAR-10 semantic OOD PNGs from `data/ood_cifar10/cifar10_test.parquet` into `data/ood_cifar10/images/` with `data/ood_cifar10/manifest.csv`.
  - Trained Seed-42 models with `--epochs 12 --batch-size 48 --lr 2e-4 --patience 5`:
    - `weights/efficientnet_b0_original_seed42.pt`: early stopped at Epoch 10, best Epoch 5, `best_val_auc = 0.8733`.
    - `weights/efficientnet_b0_dullrazor_seed42.pt`: early stopped at Epoch 12, best Epoch 7, `best_val_auc = 0.8701`.
  - Added paired bootstrap 95% confidence intervals (`roc_auc`, `pr_auc`, `f1`, `ece`) into `src/evaluation/run_experiments.py` alongside DeLong ROC tests and Wilcoxon signed-rank uncertainty tests.
- **Decisions Made:**
  1. Standardized on `efficientnet_b0` as the single controlled backbone across all $2\times 2$ conditions and 3 seeds (`42, 101, 2026`), preserving exact experimental parity between Original and DullRazor branches.
  2. Validated the full Phase 6/7 evaluation pipeline on Seed 42 first before launching remaining Seed `101` and `2026` training runs.
- **Remaining Tasks:** Complete Seed-42 evaluation verification, train Seeds `101` and `2026` (Original & DullRazor), execute full 3-seed evaluation, complete notebooks, draft/compile the IEEE LaTeX manuscript, and finalize repository documentation.


---

## Log Entry 005 — Phase 6–10: Full 3-Seed Training & Evaluation, Notebooks, IEEE Manuscript & Repository Finalization
- **Date:** 2026-11-29
- **Phase:** Phases 6, 7, 8, 9, and 10 — Multi-seed evaluation, explainability, manuscript compilation, notebooks, and GitHub preparation
- **Objective:** Train remaining Seeds `101` and `2026` (Original & DullRazor), fix any evaluation numerical/runtime bottlenecks, execute all 3-seed evaluations and statistical tests, run all 7 Jupyter notebooks, compile the complete IEEEtran LaTeX manuscript, and finalize repository documentation.
- **Work Completed:**
  - **Inference Optimization & Precision Fix:** Cached deterministic `EfficientNet-B0` encoder features once per batch inside `MelanomaMCDropoutNet.predict_mc` / `predict_det_and_mc` (`src/models/classifier.py`) because dropout layers reside exclusively in the classification head (`BatchNorm` frozen in `eval()`), reducing $T=50$ inference latency from ~10 s/batch to `3.90 ms/image` (`9.68 s` across $2{,}483$ test images). Cast logits to `float32` prior to `sigmoid` and inputs to `float64` inside `src/uncertainty/metrics.py` (`binary_entropy`) to prevent `float16` `autocast` underflow `NaN`s.
  - **Multi-Seed Training (`Seeds 101 & 2026`):**
    - `efficientnet_b0_original_seed101`: best Epoch 6 (`val_AUC=0.8808`), early stopped Epoch 11.
    - `efficientnet_b0_dullrazor_seed101`: best Epoch 6 (`val_AUC=0.8834`), early stopped Epoch 11.
    - `efficientnet_b0_original_seed2026`: best Epoch 3 (`val_AUC=0.8793`), early stopped Epoch 8.
    - `efficientnet_b0_dullrazor_seed2026`: best Epoch 6 (`val_AUC=0.8843`), early stopped Epoch 11.
  - **Full 3-Seed Empirical Findings (`results/metrics/summary_mean_std.json`):**
    - **ID ISIC 2019 ($N=2{,}483$):** `Exp A (Orig+Det)` AUC `0.8920 +/- 0.0066`, `Exp B (DR+Det)` AUC `0.8896 +/- 0.0056`, `Exp C (Orig+MCD)` AUC `0.8921 +/- 0.0065` (ECE `0.0587 +/- 0.0188`), `Exp D (DR+MCD)` AUC `0.8896 +/- 0.0055` (Sensitivity improved from `0.7905` to `0.8396`).
    - **External ISIC 2020 Shift ($N=2{,}927$):** DullRazor + MC Dropout improved ROC-AUC from `0.7208 +/- 0.0320` (`Exp C`) to `0.7602 +/- 0.0164` (`Exp D`, `+3.94%`, cutting cross-seed SD by `49%`), PR-AUC from `0.5115` to `0.5320`, Sensitivity from `0.4787` to `0.5423`, and Brier from `0.1542` to `0.1428` (DeLong `p = 6.80e-11` on Seed 42, `p = 4.85e-7` on Seed 2026, `p = 0.219` positive trend on Seed 101).
    - **OOD Detection & Hair Strata:** Epistemic `mc_mutual_info` achieved `0.7806 +/- 0.0515` (Orig) and `0.7901 +/- 0.1746` (DullRazor) AUROC on CIFAR-10 semantic OOD vs. `0.6319`/`0.6514` deterministic `1 - MSP`, whereas near-OOD external ISIC 2020 scored `0.55–0.58`. DullRazor significantly reduced predictive entropy on heavy-hair ID lesions (`Wilcoxon p = 4.37e-4`).
  - **Notebooks & IEEE Manuscript:** Executed all 7 notebooks (`01`–`07`) in place; completed Sections VII–XI, Abstract metrics, Tables II–III, Figs. 2–4, and 40/40 verified BibTeX citations in `paper/main.tex`; compiled `paper/manuscript.pdf` cleanly with portable `Tectonic 0.17.0` (`0` Overfull hboxes, visually inspected all 10 pages).
- **Remaining Tasks:** Initialize clean local Git commit without raw datasets/weights/caches and present complete final summary (without pushing to private remote GitHub without explicit user approval).
