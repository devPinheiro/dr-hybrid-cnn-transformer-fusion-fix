"""Validation-only probability calibration and operating-threshold selection.

Implements Algorithm 1 (Step 6) of the paper:
  - Temperature scaling (fit scalar T > 0 on validation logits only).
  - Operating threshold tau_DR selection on validation referable-DR probabilities
    (maximizing Youden's J = sensitivity + specificity - 1, or F1).
"""
from __future__ import annotations

import numpy as np


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over the last axis with temperature scaling."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL.

    Uses 1D bounded Brent search (no scipy dependency required: golden-section
    search over log(T) in [log(0.05), log(10.0)]).
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    if len(logits) == 0:
        return 1.0

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        probs = softmax_numpy(logits, temperature=t)
        p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.log(p_true).mean())

    # Golden-section search on log(T) in [log(0.05), log(10.0)]
    a, b = float(np.log(0.05)), float(np.log(10.0))
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = nll(d)
    best_log_t = 0.5 * (a + b)
    return float(np.exp(best_log_t))


def select_referable_threshold(
    val_y_true: np.ndarray,
    val_y_prob: np.ndarray,
    criterion: str = "youden",
) -> float:
    """Select referable-DR operating threshold tau_DR strictly on validation data.

    Parameters
    ----------
    val_y_true : binary labels {0, 1} (1 = referable DR, grades >= 2).
    val_y_prob : calibrated referable DR probabilities in [0, 1].
    criterion  : 'youden' (maximize sensitivity + specificity - 1) or 'f1'.
    """
    y_true = np.asarray(val_y_true, dtype=np.int64)
    y_prob = np.asarray(val_y_prob, dtype=np.float64)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5

    candidates = np.unique(np.round(y_prob, 6))
    best_thr, best_score = 0.5, -1.0
    pos = max(1, int(y_true.sum()))
    neg = max(1, int((1 - y_true).sum()))

    for thr in candidates:
        pred = (y_prob >= thr).astype(np.int64)
        tp = int(((y_true == 1) & (pred == 1)).sum())
        tn = int(((y_true == 0) & (pred == 0)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        fn = int(((y_true == 1) & (pred == 0)).sum())
        sens = tp / pos
        spec = tn / neg
        if criterion == "youden":
            score = sens + spec - 1.0
        elif criterion == "f1":
            denom = 2 * tp + fp + fn
            score = (2.0 * tp / denom) if denom > 0 else 0.0
        else:
            raise ValueError(f"Unknown criterion: {criterion!r}")
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Binary Expected Calibration Error (ECE) for referable DR probabilities."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
    return float(ece)
