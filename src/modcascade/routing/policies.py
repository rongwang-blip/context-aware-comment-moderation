"""Escalation policies: which comments the fast tier should hand to the LLM.

Every function here works on numpy arrays, so the live service (one comment at a time) and the offline sweep (a whole
test set) apply literally the same rule. A higher escalation score means "more worth escalating".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def confidence(p_violation: np.ndarray | float) -> np.ndarray:
    """The confidence of the predicted class, in [0.5, 1]."""
    p = np.asarray(p_violation, dtype=float)
    return np.maximum(p, 1.0 - p)


def _sensitivity(context_sensitivity, shape) -> np.ndarray:
    """None, or NaN for a comment without a parent, counts as no context dependence."""
    if context_sensitivity is None:
        return np.zeros(shape)
    cs = np.asarray(context_sensitivity, dtype=float)
    return np.nan_to_num(cs, nan=0.0)


class EscalationPolicy(Protocol):
    name: str

    def score(self, p_violation, context_sensitivity=None) -> np.ndarray: ...


@dataclass(frozen=True)
class ConfidenceOnly:
    """The model-cascade baseline (FrugalGPT): escalate what the classifier is least sure of."""

    name: str = "confidence_only"

    def score(self, p_violation, context_sensitivity=None) -> np.ndarray:
        return 1.0 - confidence(p_violation)


@dataclass(frozen=True)
class ConfidencePlusContext:
    """Also escalate comments whose verdict likely depends on the parent, which a comment-only classifier can't see,
    however confident it is. `weight` trades the two off; 0 is ConfidenceOnly."""

    weight: float
    name: str = "confidence_plus_context"

    def score(self, p_violation, context_sensitivity=None) -> np.ndarray:
        uncertainty = 1.0 - confidence(p_violation)
        return uncertainty + self.weight * _sensitivity(context_sensitivity, uncertainty.shape)


def make_policy(name: str, context_weight: float = 0.0) -> EscalationPolicy:
    if name == "confidence_only":
        return ConfidenceOnly()
    if name == "confidence_plus_context":
        return ConfidencePlusContext(context_weight)
    raise ValueError(f"Unknown routing policy {name!r}")


def threshold_for_budget(scores: np.ndarray, budget: float) -> float:
    """The escalation threshold that escalates about `budget` (a fraction) of comments like these.

    Fit on dev scores, used live: escalate when score >= threshold.
    """
    scores = np.asarray(scores, dtype=float)
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget is a fraction in [0, 1]")
    if budget == 0.0 or len(scores) == 0:
        return float("inf")
    k = max(1, int(round(budget * len(scores))))
    return float(np.sort(scores)[::-1][k - 1])


def top_k_mask(scores: np.ndarray, budget: float) -> np.ndarray:
    """Exactly round(budget * n) highest-scoring comments, for comparing policies at equal budgets offline."""
    scores = np.asarray(scores, dtype=float)
    k = int(round(budget * len(scores)))
    mask = np.zeros(len(scores), dtype=bool)
    if k:
        mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def llm_uncertainty(p_violation: float | None, agreement: float | None) -> float:
    """How unsure an LLM verdict is, in [0, 0.5]: from its label probability, else from sample agreement, else 0.

    Ranks escalated comments for the human tier.
    """
    if p_violation is not None:
        return float(1.0 - confidence(p_violation))
    if agreement is not None:
        return float(min(0.5, 1.0 - agreement))
    return 0.0
