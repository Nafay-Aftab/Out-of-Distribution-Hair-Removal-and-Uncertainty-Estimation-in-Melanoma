"""End-to-end empirical evaluation, MC Dropout, OOD, statistical tests, and Grad-CAM."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import DermoscopyDataset, SemanticOODDataset, get_transforms
from src.evaluation.statistics import (
    compute_classification_metrics,
    delong_roc_test,
    paired_bootstrap_ci,
    wilcoxon_paired_test,
)
from src.explainability.gradcam import GradCAM, overlay_gradcam
from src.models.classifier import MelanomaMCDropoutNet
from src.preprocessing.dullrazor import DullRazorConfig, add_synthetic_hairs, apply_dullrazor
from src.training.train import iter_prefetched
from src.uncertainty.metrics import (
    binary_entropy,
    compute_calibration_metrics,
    compute_ood_metrics,
    decompose_mc_uncertainty,
)
from src.utils.reproducibility import get_device, save_json, set_seed


def load_trained_model(ckpt_path: Path, device: torch.device) -> tuple[MelanomaMCDropoutNet, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MelanomaMCDropoutNet(
        backbone=ckpt["backbone"],
        pretrained=False,
        dropout_p=ckpt["dropout_p"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def infer_dataset(
    model: MelanomaMCDropoutNet,
    loader: DataLoader,
    device: torch.device,
    mc_passes: int = 50,
) -> Dict[str, object]:
    """Run both deterministic (T=1) and MC Dropout (T=mc_passes) inference."""
    det_probs_list, mc_probs_list, labels_list, ids_list = [], [], [], []
    for x, y, item_ids in tqdm(iter_prefetched(loader), total=len(loader), desc="Inference", leave=False):
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p_det_t, p_mc_t = model.predict_det_and_mc(x, num_passes=mc_passes)
            p_det = p_det_t.detach().cpu().numpy()
            p_mc = p_mc_t.detach().cpu().numpy()  # (T, B)
        det_probs_list.append(p_det)
        mc_probs_list.append(p_mc)
        labels_list.append(y.numpy())
        ids_list.extend(list(item_ids))

    det_probs = np.concatenate(det_probs_list, axis=0)
    mc_probs = np.concatenate(mc_probs_list, axis=1)  # (T, N)
    y_true = np.concatenate(labels_list, axis=0)

    unc = decompose_mc_uncertainty(mc_probs)
    det_entropy = binary_entropy(det_probs)
    det_msp_unc = 1.0 - np.maximum(det_probs, 1.0 - det_probs)

    return {
        "isic_id": ids_list,
        "y_true": y_true,
        "det_prob": det_probs,
        "det_entropy": det_entropy,
        "det_msp_unc": det_msp_unc,
        "mc_mean_prob": unc["mean_prob"],
        "mc_pred_entropy": unc["predictive_entropy"],
        "mc_exp_entropy": unc["expected_entropy"],
        "mc_mutual_info": unc["mutual_information"],
        "mc_std": unc["predictive_std"],
        "mc_msp_unc": unc["msp_uncertainty"],
    }


def save_predictions_df(res: Dict[str, object], out_csv: Path) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "isic_id": res["isic_id"],
            "y_true": res["y_true"],
            "det_prob": res["det_prob"],
            "det_entropy": res["det_entropy"],
            "det_msp_unc": res["det_msp_unc"],
            "mc_mean_prob": res["mc_mean_prob"],
            "mc_pred_entropy": res["mc_pred_entropy"],
            "mc_exp_entropy": res["mc_exp_entropy"],
            "mc_mutual_info": res["mc_mutual_info"],
            "mc_std": res["mc_std"],
            "mc_msp_unc": res["mc_msp_unc"],
        }
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def run_synthetic_hair_stress_test(
    model_orig: MelanomaMCDropoutNet,
    model_dr: MelanomaMCDropoutNet,
    clean_test_df: pd.DataFrame,
    raw_dir: Path,
    device: torch.device,
    thr_orig: float,
    thr_dr: float,
    mc_passes: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply controlled synthetic hair densities to clean ID test lesions."""
    tf = get_transforms(224, is_train=False)
    cfg = DullRazorConfig()
    rows = []

    for hair_count in [0, 10, 25, 50]:
        orig_imgs, dr_imgs, labels = [], [], []
        for idx, row in clean_test_df.iterrows():
            isic_id = str(row["isic_id"])
            with Image.open(raw_dir / f"{isic_id}.jpg") as im:
                rgb = np.array(im.convert("RGB"))
            if hair_count > 0:
                rgb_occ, _ = add_synthetic_hairs(rgb, num_hairs=hair_count, seed=seed + int(idx))
            else:
                rgb_occ = rgb
            rgb_dr, _, _ = apply_dullrazor(rgb_occ, config=cfg)

            orig_imgs.append(tf(Image.fromarray(rgb_occ)))
            dr_imgs.append(tf(Image.fromarray(rgb_dr)))
            labels.append(int(row["melanoma_label"]))

        y_arr = np.asarray(labels, dtype=np.int64)
        for tag, model, imgs, thr in [
            ("original", model_orig, orig_imgs, thr_orig),
            ("dullrazor", model_dr, dr_imgs, thr_dr),
        ]:
            mc_all = []
            det_all = []
            for start in range(0, len(imgs), 32):
                batch = torch.stack(imgs[start : start + 32]).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    det_all.append(model.predict_deterministic(batch).cpu().numpy())
                    mc_all.append(model.predict_mc(batch, num_passes=mc_passes).cpu().numpy())
            det_p = np.concatenate(det_all, axis=0)
            mc_p = np.concatenate(mc_all, axis=1)
            unc = decompose_mc_uncertainty(mc_p)

            m_det = compute_classification_metrics(y_arr, det_p, threshold=thr)
            m_mc = compute_classification_metrics(y_arr, unc["mean_prob"], threshold=thr)
            rows.append(
                {
                    "hair_count": hair_count,
                    "preprocessing": tag,
                    "det_roc_auc": m_det["roc_auc"],
                    "det_f1": m_det["f1"],
                    "det_sens": m_det["sensitivity"],
                    "mc_roc_auc": m_mc["roc_auc"],
                    "mc_f1": m_mc["f1"],
                    "mc_sens": m_mc["sensitivity"],
                    "mean_pred_entropy": float(np.mean(unc["predictive_entropy"])),
                    "mean_mutual_info": float(np.mean(unc["mutual_information"])),
                }
            )
    return pd.DataFrame(rows)
