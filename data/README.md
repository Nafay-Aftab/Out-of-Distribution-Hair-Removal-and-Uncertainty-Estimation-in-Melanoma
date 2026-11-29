# Dataset Provenance, Access, and Licensing

Raw dermoscopic images are **not** committed to this Git repository due to dataset size and ISIC redistribution rules.

## Datasets Used
1. **ISIC 2019 Challenge Training (`Collection 65`, 25,331 images)**
   - Portal: https://challenge.isic-archive.com/data/
   - API v2: `https://api.isic-archive.com/api/v2/images/search/?collections=65`
   - Composition: HAM10000, BCN20000, and MSK dermoscopic cohorts across 8 diagnostic classes (`MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`).
   - Binary target mapping: `MEL` = 1 (Melanoma), non-melanoma classes = 0.
   - Split: Strict lesion-grouped stratified 80% Train / 10% Validation / 10% Test (`data/isic2019_splits.csv`).

2. **ISIC 2020 Challenge Training / SIIM-ISIC (`Collection 70`, 33,126 images)**
   - Portal: https://challenge.isic-archive.com/data/
   - API v2: `https://api.isic-archive.com/api/v2/images/search/?collections=70`
   - Reference: V. M. Rotemberg et al., *Scientific Data*, 2021, DOI: `10.1038/s41597-021-00815-z`.
   - Role: External acquisition-domain shift evaluation cohort after strict `isic_id`, `lesion_id`, and perceptual-hash deduplication against ISIC 2019.

## Licensing & Attribution
- Images follow individual ISIC Archive licenses (`CC-0`, `CC-BY`, or `CC-BY-NC`, recorded per image in metadata CSVs).
- Reproduce the local dataset download and preprocessing via:
  ```bash
  python -m src.data.download_isic
  python -m src.data.prepare_splits
  ```
