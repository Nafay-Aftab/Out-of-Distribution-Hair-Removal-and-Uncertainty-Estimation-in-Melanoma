"""Fast offline smoke tests for DullRazor, MC Dropout, metrics, statistics, and Grad-CAM."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.statistics import compute_classification_metrics, delong_roc_test, wilcoxon_paired_test
from src.explainability.gradcam import GradCAM
from src.models.classifier import MelanomaMCDropoutNet
from src.preprocessing.dullrazor import add_synthetic_hairs, apply_dullrazor
from src.uncertainty.metrics import compute_calibration_metrics, compute_ood_metrics, decompose_mc_uncertainty


def run_smoke_tests() -> None:
    # 1. DullRazor + synthetic hair test
    img = np.full((224, 224, 3), 180, dtype=np.uint8)
    img[60:160, 60:160] = [110, 75, 65]
    occluded, gt_mask = add_synthetic_hairs(img, num_hairs=15, seed=42)
    cleaned, pred_mask, frac = apply_dullrazor(occluded)
    assert cleaned.shape == (224, 224, 3) and cleaned.dtype == np.uint8
    assert pred_mask.shape == (224, 224) and frac > 0.0
    print(f"[PASS] DullRazor detected hair fraction: {frac:.4f}")

    # 2. Model + MC Dropout + Grad-CAM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelanomaMCDropoutNet(backbone="resnet50", pretrained=False, dropout_p=0.3).to(device)
    x = torch.randn(4, 3, 224, 224, device=device)
    p_det = model.predict_deterministic(x)
    p_mc = model.predict_mc(x, num_passes=10)
    assert p_det.shape == (4,)
    assert p_mc.shape == (10, 4)

    cam = GradCAM(model, model.target_layer)
    heatmap, prob = cam.generate(x[:1])
    cam.remove_hooks()
    assert heatmap.shape == (224, 224) and 0.0 <= prob <= 1.0
    print(f"[PASS] Model & Grad-CAM on {device}: det={p_det.shape}, mc={p_mc.shape}")

    # 3. Uncertainty, Calibration, OOD, Statistics
    unc = decompose_mc_uncertainty(p_mc.cpu().numpy())
    assert np.all(unc["mutual_information"] >= 0.0)
    y = np.array([0, 1, 0, 1] * 25)
    rng = np.random.default_rng(42)
    pa = np.clip(y * 0.6 + rng.normal(0.2, 0.15, size=100), 0.01, 0.99)
    pb = np.clip(y * 0.75 + rng.normal(0.12, 0.12, size=100), 0.01, 0.99)
    cm = compute_classification_metrics(y, pb, threshold=0.5)
    cal = compute_calibration_metrics(y, pb)
    dl = delong_roc_test(y, pa, pb)
    wx = wilcoxon_paired_test(pa, pb)
    ood = compute_ood_metrics(unc["mutual_information"], unc["mutual_information"] + 0.05)
    print(f"[PASS] Metrics & Stats: AUC={cm['roc_auc']:.3f}, ECE={cal['ece']:.3f}, DeLong p={dl['p_value']:.4f}, OOD AUROC={ood['ood_auroc']:.3f}")


if __name__ == "__main__":
    run_smoke_tests()
