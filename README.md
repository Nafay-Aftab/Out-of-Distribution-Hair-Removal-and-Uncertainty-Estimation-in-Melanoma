# Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma

Reproducible PyTorch research implementation investigating the interaction between **DullRazor morphological hair removal**, **Test-Time Monte Carlo (MC) Dropout uncertainty estimation**, and **out-of-distribution (OOD) / domain-shift robustness** on ISIC 2019 and ISIC 2020 dermoscopic cohorts.

## Repository Structure

```text
├── research_docs/          # Project understanding, literature matrix, verified refs, methodology & logs
├── data/                   # Download instructions, metadata CSVs, and leakage-free splits
├── src/
│   ├── data/               # ISIC Archive v2 downloader, deduplication, 80/10/10 splitter, PyTorch Datasets
│   ├── preprocessing/      # DullRazor morphological hair detection, inpainting & synthetic hair stress tests
│   ├── models/             # ResNet-50 / EfficientNet-B0 with MC Dropout inference head
│   ├── training/           # Reproducible AMP training & validation-threshold selection
│   ├── uncertainty/        # Predictive entropy, expected entropy, mutual info, ECE, NLL, Brier, OOD metrics
│   ├── evaluation/         # Factorial ablation runner, DeLong/Wilcoxon/bootstrap tests, figures
│   ├── explainability/     # Grad-CAM visual attribution comparison
│   └── utils/              # Seeding, device, and JSON utilities
├── notebooks/              # End-to-end exploratory, preprocessing, training, OOD, and explainability notebooks
├── weights/                # Model checkpoint documentation & download link
├── results/                # Metrics CSVs, high-res figures, prediction logs
└── paper/                  # IEEEtran LaTeX manuscript, BibTeX references, figures, compiled PDF
```

## Environment Setup

```bash
uv venv .venv --python 3.10
.venv\Scripts\activate
uv pip install -r requirements.txt
```

## Reproducing the End-to-End Pipeline

1. **Fetch ISIC 2019 & 2020 Metadata + Images:**
   ```bash
   python -m src.data.download_isic --target-size 256 --workers 16
   ```
2. **Prepare Lesion-Grouped 80/10/10 Splits, Deduplicate ISIC 2020 & Run DullRazor:**
   ```bash
   python -m src.data.prepare_splits
   ```
3. **Train Paired Models (`EfficientNet-B0`, Original vs. DullRazor across 3 seeds):**
   ```bash
   python -m src.training.train --backbone efficientnet_b0 --preprocessing original --seed 42 --epochs 12 --batch-size 48 --lr 2e-4 --patience 5
   python -m src.training.train --backbone efficientnet_b0 --preprocessing dullrazor --seed 42 --epochs 12 --batch-size 48 --lr 2e-4 --patience 5
   # Repeat for --seed 101 and --seed 2026
   ```
4. **Run Factorial Evaluation, OOD Benchmarks, Statistical Tests & Figures:**
   ```bash
   python -m src.evaluation.run_experiments --seeds 42 101 2026 --mc-passes 50 --batch-size 48
   ```

## Summary of 3-Seed Empirical Findings (EfficientNet-B0)

| Evaluation Regime | Metric | Original + Det | DullRazor + Det | Original + MCD ($T=50$) | DullRazor + MCD ($T=50$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ID ISIC 2019** ($N=2{,}483$) | ROC-AUC | $0.8920 \pm 0.0066$ | $0.8896 \pm 0.0056$ | $\mathbf{0.8921 \pm 0.0065}$ | $0.8896 \pm 0.0055$ |
| **ID ISIC 2019** ($N=2{,}483$) | Sensitivity | $0.7936 \pm 0.0459$ | $0.8388 \pm 0.0293$ | $0.7905 \pm 0.0496$ | $\mathbf{0.8396 \pm 0.0250}$ |
| **Ext. ISIC 2020** ($N=2{,}927$) | ROC-AUC | $0.7206 \pm 0.0316$ | $0.7600 \pm 0.0161$ | $0.7208 \pm 0.0320$ | $\mathbf{0.7602 \pm 0.0164}$ |
| **Ext. ISIC 2020** ($N=2{,}927$) | PR-AUC | $0.5109 \pm 0.0478$ | $0.5314 \pm 0.0316$ | $0.5115 \pm 0.0476$ | $\mathbf{0.5320 \pm 0.0315}$ |
| **Semantic CIFAR-10 OOD** | AUROC ($1-\mathrm{MSP}$ / MI) | $0.6319 \pm 0.0497$ | $0.6514 \pm 0.1438$ | $0.7806 \pm 0.0515$ | $\mathbf{0.7901 \pm 0.1746}$ |

- **Compiled IEEE Manuscript:** [paper/manuscript.pdf](paper/manuscript.pdf) ([paper/main.tex](paper/main.tex))
- **Pretrained Model Checkpoints (`weights/`):** [Google Drive Folder (`.pt` files)](https://drive.google.com/drive/folders/1i-3IpanhqQGvNATHKj2dOcLLqkdmztte) — see [weights/README.md](weights/README.md)

## Dataset Licensing & Attribution
All images are retrieved directly from the official [ISIC Archive](https://challenge.isic-archive.com/data/) and remain subject to their respective CC-0 / CC-BY / CC-BY-NC attributions.
