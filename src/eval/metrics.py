"""Classification metrics and patient-level bootstrap confidence intervals.

Implements Section 3.4.1 and 3.4.4 of the paper:
  - 5-grade DR metrics: QWK, macro-F1, accuracy, 5x5 confusion matrix.
  - Binary referable DR (grades >= 2): sensitivity, specificity, precision,
    F1, accuracy, AUROC, AUPRC, confusion matrix at a frozen threshold.
  - Patient-level (or image-level when patient_id is absent) bootstrap 95% CIs
    and paired bootstrap comparison between two models.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def referable_targets(grades: np.ndarray, threshold_grade: int = 2) -> np.ndarray:
    """Convert 5-grade DR labels {0..4} into binary referable DR {0, 1}."""
    return (np.asarray(grades) >= threshold_grade).astype(np.int64)


def referable_probs(probs: np.ndarray, threshold_grade: int = 2) -> np.ndarray:
    """Sum class probabilities for grades >= threshold_grade (default: 2..4)."""
    p = np.asarray(probs, dtype=np.float64)
    return p[:, threshold_grade:].sum(axis=1)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute binary referable-DR metrics at a frozen probability threshold."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2.0 * precision * sensitivity, precision + sensitivity)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)

    has_both = len(np.unique(y_true)) == 2
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    auprc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")

    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "negatives": int((1 - y_true).sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "accuracy": accuracy,
        "auroc": auroc,
        "auprc": auprc,
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5,
) -> dict:
    """Compute 5-grade DR metrics (QWK, macro-F1, accuracy, confusion matrix)."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    try:
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except TypeError:  # pragma: no cover
        f1 = float(f1_score(y_true, y_pred, average="macro"))

    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist()
    return {
        "n": int(len(y_true)),
        "qwk": qwk,
        "macro_f1": f1,
        "accuracy": acc,
        "confusion_matrix": cm,
    }


def _cluster_indices(groups: np.ndarray | None, n: int) -> list[np.ndarray]:
    if groups is None:
        return [np.array([i], dtype=np.int64) for i in range(n)]
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError(f"groups length {len(groups)} != n {n}")
    clusters: dict[object, list[int]] = {}
    for idx, g in enumerate(groups):
        clusters.setdefault(g, []).append(idx)
    return [np.asarray(v, dtype=np.int64) for v in clusters.values()]


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray], float],
    n: int,
    groups: np.ndarray | None = None,
    n_reps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Patient-level (clustered) bootstrap confidence interval for a scalar metric."""
    rng = np.random.default_rng(seed)
    clusters = _cluster_indices(groups, n)
    m = len(clusters)
    point = float(metric_fn(np.arange(n, dtype=np.int64)))

    vals = []
    for _ in range(n_reps):
        chosen = rng.integers(0, m, size=m)
        idx = np.concatenate([clusters[c] for c in chosen])
        v = float(metric_fn(idx))
        if np.isfinite(v):
            vals.append(v)

    if not vals:
        return {"point": point, "low": float("nan"), "high": float("nan"), "n_valid": 0}

    alpha = (1.0 - ci_level) / 2.0
    low = float(np.quantile(vals, alpha))
    high = float(np.quantile(vals, 1.0 - alpha))
    return {"point": point, "low": low, "high": high, "n_valid": len(vals)}


def paired_bootstrap_diff(
    metric_fn_a: Callable[[np.ndarray], float],
    metric_fn_b: Callable[[np.ndarray], float],
    n: int,
    groups: np.ndarray | None = None,
    n_reps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Paired patient-level bootstrap difference (A - B) and two-sided p-value."""
    rng = np.random.default_rng(seed)
    clusters = _cluster_indices(groups, n)
    m = len(clusters)
    idx_all = np.arange(n, dtype=np.int64)
    diff_point = float(metric_fn_a(idx_all) - metric_fn_b(idx_all))

    diffs = []
    for _ in range(n_reps):
        chosen = rng.integers(0, m, size=m)
        idx = np.concatenate([clusters[c] for c in chosen])
        d = float(metric_fn_a(idx) - metric_fn_b(idx))
        if np.isfinite(d):
            diffs.append(d)

    if not diffs:
        return {"diff": diff_point, "low": float("nan"), "high": float("nan"), "p_value": float("nan")}

    arr = np.asarray(diffs, dtype=np.float64)
    alpha = (1.0 - ci_level) / 2.0
    low = float(np.quantile(arr, alpha))
    high = float(np.quantile(arr, 1.0 - alpha))
    p_le = float((arr <= 0.0).mean())
    p_ge = float((arr >= 0.0).mean())
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {"diff": diff_point, "low": low, "high": high, "p_value": p_val}
