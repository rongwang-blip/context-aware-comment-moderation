"""Metrics shared by the routing sweep and the frontier plots. Numpy only."""

from __future__ import annotations

import numpy as np


def f1(labels: np.ndarray, predicted: np.ndarray, positive: int = 1) -> float:
    labels, predicted = np.asarray(labels), np.asarray(predicted)
    tp = np.sum((predicted == positive) & (labels == positive))
    fp = np.sum((predicted == positive) & (labels != positive))
    fn = np.sum((predicted != positive) & (labels == positive))
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 1.0


def macro_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    """Mean F1 over both classes. A class absent from both labels and predictions counts as perfect."""
    return (f1(labels, predicted, 1) + f1(labels, predicted, 0)) / 2


def captured(mask: np.ndarray, among: np.ndarray) -> float:
    """The share of `among` (a boolean selection, e.g. errors) that `mask` (e.g. escalated) covers. NaN if none."""
    among = np.asarray(among, dtype=bool)
    return float(np.asarray(mask, dtype=bool)[among].mean()) if among.any() else float("nan")
