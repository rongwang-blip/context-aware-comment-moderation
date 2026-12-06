"""The human-tier curve on a tiny synthetic split: LLM labels, review order, and the curve's guarantees."""

import numpy as np
import pytest

from modcascade.eval.human_tier import build_cascade, curve, ranking_auc, review_order


class TinySplit:
    """Shaped like routing.sweep.Split: 10 comments; the 4 least confident get escalated at a 40% budget."""

    def __init__(self):
        self.ids = [str(i) for i in range(10)]
        self.labels = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
        self.flip = np.array([True, False, False, True, False, False, False, False, False, False])
        self.p = np.array([0.45, 0.55, 0.40, 0.60, 0.05, 0.02, 0.97, 0.01, 0.03, 0.04])
        self.cs = np.zeros(10)
        self.predicted = (self.p >= 0.5).astype(int)
        self.errors = self.predicted != self.labels

    def scores(self, policy):
        return policy.score(self.p, self.cs)


LLM = {
    "0": {"label": 1, "p_positive": 0.95},  # right, sure
    "1": {"label": 1, "p_positive": 0.55},  # wrong, unsure: should be reviewed first
    # "2" missing: the LLM didn't answer
    "3": {"label": 0, "p_positive": 0.10},  # right, sure
}


def test_llm_mode():
    split = TinySplit()
    c = build_cascade(split, "confidence_only", 0.0, 0.4, LLM)
    assert c.mode == "llm" and set(np.flatnonzero(c.escalated)) == {0, 1, 2, 3}
    assert c.llm_unanswered == 1
    assert list(c.before[:4]) == [1, 1, 0, 0]  # the LLM's labels; the unanswered one keeps the classifier's
    assert list(review_order(c, "model", np.random.default_rng(0))[:2]) == [2, 1]  # unanswered, then least sure
    assert ranking_auc(c) == 1.0  # here uncertainty marks exactly the errors

    points = curve(c, [0.0, 0.1, 0.2, 0.4])
    model, oracle, random = (points[k] for k in ("model", "oracle", "random"))
    assert [p["errors_left"] for p in model] == [2, 1, 0, 0]
    assert model[-1]["macro_f1"] == oracle[-1]["macro_f1"] == random[-1]["macro_f1"]  # everything escalated reviewed
    for m, o, r in zip(model, oracle, random, strict=True):
        assert o["macro_f1"] >= m["macro_f1"] - 1e-9 and o["macro_f1"] >= r["macro_f1"] - 1e-9


def test_no_llm_mode_and_review_limits():
    split = TinySplit()
    c = build_cascade(split, "confidence_only", 0.0, 0.4, None)
    assert c.mode == "no-llm" and (c.before == split.predicted).all()
    points = curve(c, [0.0, 0.4, 0.9])
    assert [p["reviewed"] for p in points["model"]] == [0, 4, 4]  # moderators only see escalated comments
    assert points["model"][0]["errors_left"] == int(split.errors.sum())
    assert points["model"][-1]["errors_left"] == int((split.errors & ~c.escalated).sum())


def test_ranking_auc_is_none_without_both_classes():
    split = TinySplit()
    c = build_cascade(split, "confidence_only", 0.0, 0.4, {i: {"label": int(split.labels[int(i)]), "p_positive": 0.9} for i in "0123"})
    assert ranking_auc(c) is None  # the LLM got every escalated comment right: nothing to rank
    with pytest.raises(ValueError):
        review_order(c, "alphabetical", np.random.default_rng(0))
