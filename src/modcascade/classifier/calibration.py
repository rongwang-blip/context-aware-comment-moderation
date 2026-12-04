"""Temperature scaling (Guo et al., 2017) and expected calibration error.

Routing compares confidences against thresholds, so they must mean what they say: a 0.9 should be right about 90% of
the time.
"""

from __future__ import annotations

import numpy as np


def softmax_positive(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """P(class 1) from (n, 2) logits."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    p = np.clip(softmax_positive(logits, temperature), 1e-12, 1 - 1e-12)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """The temperature minimizing negative log-likelihood on held-out data.

    A one-parameter convex problem in log T, so a bounded golden-section search is exact enough and needs no torch.
    """
    labels = np.asarray(labels, dtype=float)
    lo, hi = np.log(0.05), np.log(20.0)
    ratio = (np.sqrt(5) - 1) / 2
    a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fa, fb = _nll(logits, labels, np.exp(a)), _nll(logits, labels, np.exp(b))
    for _ in range(100):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - ratio * (hi - lo)
            fa = _nll(logits, labels, np.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + ratio * (hi - lo)
            fb = _nll(logits, labels, np.exp(b))
    return float(np.exp((lo + hi) / 2))


def expected_calibration_error(p_positive: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """ECE over the predicted class's confidence, with equal-width bins."""
    p_positive = np.asarray(p_positive, dtype=float)
    labels = np.asarray(labels)
    predicted = (p_positive >= 0.5).astype(int)
    confidence = np.where(predicted == 1, p_positive, 1 - p_positive)
    correct = (predicted == labels).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        upper = confidence <= edges[i + 1] if i == bins - 1 else confidence < edges[i + 1]
        in_bin = (confidence >= edges[i]) & upper
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)
