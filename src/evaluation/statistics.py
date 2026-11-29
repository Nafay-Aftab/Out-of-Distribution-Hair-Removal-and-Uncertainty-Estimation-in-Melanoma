"""Classification metrics, validation thresholding, DeLong test, bootstrap CIs, and Wilcoxon test."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    criterion: str = "youden",
) -> float:
    """Select binary decision threshold strictly on validation predictions."""
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thr = 0.5
    best_score = -np.inf

    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(np.int64)
        if criterion == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif criterion == "youden":
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            score = sens + spec - 1.0
        else:
            raise ValueError(f"Unknown criterion: {criterion}")
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute binary melanoma classification metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def paired_bootstrap_ci(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% confidence interval for metric(B) - metric(A)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    prob_a = np.asarray(prob_a)
    prob_b = np.asarray(prob_b)
    n = len(y_true)

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(float(metric_fn(yt, prob_b[idx]) - metric_fn(yt, prob_a[idx])))

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    obs_diff = float(metric_fn(y_true, prob_b) - metric_fn(y_true, prob_a))
    ci_low, ci_high = np.percentile(diffs_arr, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_val = float(2.0 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0)))
    return {
        "diff": obs_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": min(p_val, 1.0),
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(preds_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong covariance implementation."""
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    positive_examples = preds_sorted_transposed[:, :m]
    negative_examples = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_roc_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> Dict[str, float]:
    """Two-sided DeLong test comparing two correlated ROC-AUC scores."""
    y_true = np.asarray(y_true, dtype=np.int64)
    order = np.argsort(-y_true, kind="mergesort")
    y_sorted = y_true[order]
    m = int(np.sum(y_sorted == 1))
    preds = np.vstack([np.asarray(prob_a, dtype=np.float64), np.asarray(prob_b, dtype=np.float64)])[:, order]

    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[1] - aucs[0])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / np.sqrt(var)
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "z_stat": float(z_stat),
        "p_value": p_val,
    }


def wilcoxon_paired_test(values_a: np.ndarray, values_b: np.ndarray) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    diff = b - a
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "median_diff": 0.0}
    stat, p_val = stats.wilcoxon(a, b, alternative="two-sided")
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "median_diff": float(np.median(diff)),
    }
