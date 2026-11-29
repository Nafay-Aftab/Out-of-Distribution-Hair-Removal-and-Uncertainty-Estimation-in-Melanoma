# Model Checkpoints (`weights/`)

Trained model checkpoints (`.pt`) are excluded from Git tracking via `.gitignore` to keep the repository lightweight.

## Expected Checkpoint Files
- `weights/efficientnet_b0_original_seed42.pt`, `seed101.pt`, `seed2026.pt` (Best val ROC-AUC: `0.8733`, `0.8808`, `0.8793`)
- `weights/efficientnet_b0_dullrazor_seed42.pt`, `seed101.pt`, `seed2026.pt` (Best val ROC-AUC: `0.8701`, `0.8834`, `0.8843`)

## External Download & Reproduction
- Re-train all checkpoints reproducibly from scratch using:
  ```bash
  python -m src.training.train --backbone efficientnet_b0 --preprocessing original --seed 42 --epochs 12 --batch-size 48 --lr 2e-4 --patience 5
  python -m src.training.train --backbone efficientnet_b0 --preprocessing dullrazor --seed 42 --epochs 12 --batch-size 48 --lr 2e-4 --patience 5
  # Repeat for --seed 101 and --seed 2026
  ```
- Note: `.pt` checkpoint binaries are excluded from Git tracking via `.gitignore`; upload/share the `weights/*.pt` files externally (e.g., Google Drive / Releases) if distributing pretrained weights separately from source code.
