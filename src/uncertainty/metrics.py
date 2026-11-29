"""Uncertainty quantification, calibration, and OOD detection metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

EPS = 1e-12


def binary_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy H(p) in nats for binary probabilities p in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def decompose_mc_uncertainty(mc_probs: np.ndarray) -> Dict[str, np.ndarray]:
    """Decompose T stochastic forward pass probabilities into uncertainty measures.

    Args:
        mc_probs: Array of shape (T, N) containing P(y=1 | x, w_t) for T passes.

    Returns:
        Dictionary with keys:
            - mean_prob: Predictive mean probability (N,)
            - predictive_entropy: Total uncertainty H[E[p]] (N,)
            - expected_entropy: Aleatoric uncertainty E[H[p]] (N,)
            - mutual_information: Epistemic uncertainty H[E[p]] - E[H[p]] (N,)
            - predictive_std: Standard deviation across T passes (N,)
            - msp_uncertainty: 1 - max(p, 1-p) (N,)
    """
    mc_probs = np.asarray(mc_probs, dtype=np.float64)
    if mc_probs.ndim != 2:
        raise ValueError(f"Expected 2D array (T, N), got shape {mc_probs.shape}")

    mean_prob = np.mean(mc_probs, axis=0)
    pred_entropy = binary_entropy(mean_prob)
    exp_entropy = np.mean(binary_entropy(mc_probs), axis=0)
    mutual_info = np.maximum(pred_entropy - exp_entropy, 0.0)
    pred_std = np.std(mc_probs, axis=0)
    msp_unc = 1.0 - np.maximum(mean_prob, 1.0 - mean_prob)

    return {
        "mean_prob": mean_prob,
        "predictive_entropy": pred_entropy,
        "expected_entropy": exp_entropy,
        "mutual_information": mutual_info,
        "predictive_std": pred_std,
        "msp_uncertainty": msp_unc,
    }


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, object]:
    """Compute NLL, Brier score, Expected Calibration Error (ECE), and bin statistics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), EPS, 1.0 - EPS)

    nll = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    brier = float(np.mean((p - y_true) ** 2))

    # Confidence and correctness for binary prediction
    confidences = np.maximum(p, 1.0 - p)
    predictions = (p >= 0.5).astype(np.float64)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs, bin_accs, bin_counts = [], [], []
    n = len(y_true)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        cnt = int(np.sum(mask))
        bin_counts.append(cnt)
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bin_confs.append(avg_conf)
            bin_accs.append(avg_acc)
        else:
            bin_confs.append(float(0.5 * (low + high)))
            bin_accs.append(0.0)

    return {
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "bin_edges": bin_edges.tolist(),
        "bin_confs": bin_confs,
        "bin_accs": bin_accs,
        "bin_counts": bin_counts,
    }


def compute_ood_metrics(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> Dict[str, float]:
    """Compute OOD detection metrics treating OOD=1 and ID=0.

    Higher uncertainty score is expected for OOD samples.
    Returns OOD AUROC, OOD AUPR, and FPR@95TPR.
    """
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)

    labels = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
    scores = np.concatenate([id_s, ood_s])

    auroc = float(roc_auc_score(labels, scores))
    aupr = float(average_precision_score(labels, scores))

    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(tpr, 0.95, side="left")
    if idx >= len(fpr):
        fpr95 = float(fpr[-1])
    else:
        fpr95 = float(fpr[idx])

    return {
        "ood_auroc": auroc,
        "ood_aupr": aupr,
        "fpr95": fpr95,
        "id_mean": float(np.mean(id_s)),
        "id_std": float(np.std(id_s)),
        "ood_mean": float(np.mean(ood_s)),
        "ood_std": float(np.std(ood_s)),
    }
