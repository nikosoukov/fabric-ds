"""Model evaluation metrics for the credit-risk demo."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score, roc_curve


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov statistic: the maximum gap between the cumulative score distributions
    of positives and negatives. Perfect separation gives 1.0.
    """
    fpr, tpr, _ = roc_curve(np.asarray(y_true), np.asarray(y_score))
    return float(np.max(tpr - fpr))


def calibration_gap(y_true, y_score) -> float:
    """Absolute gap between the mean predicted probability and the observed rate (calibration in the large)."""
    return float(abs(np.mean(np.asarray(y_score, dtype=float)) - np.mean(np.asarray(y_true, dtype=float))))


def evaluate_binary(y_true, y_score) -> dict:
    """AUC, PR-AUC, log loss, KS, calibration gap and sizes for a binary classifier on a held-out set."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_score, dtype=float), 1e-15, 1 - 1e-15)
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ks": ks_statistic(y, p),
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "calibration_gap": calibration_gap(y, p),
    }


def auc_by_group(y_true, y_score, groups, min_n: int = 2000) -> dict[str, float]:
    """AUC per group (for example province). Groups with fewer than `min_n` rows or a single class are skipped."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_score, dtype=float)
    g = np.asarray(groups)
    out: dict[str, float] = {}
    for name in sorted({str(v) for v in g}):
        mask = g.astype(str) == name
        if mask.sum() >= min_n and len(np.unique(y[mask])) == 2:
            out[name] = float(roc_auc_score(y[mask], p[mask]))
    return out
