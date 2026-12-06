"""The RQ1 frontier on a tiny synthetic split: second-tier labels, costs, and the Pareto envelope."""

import numpy as np
import pytest

from modcascade.eval.frontier import pareto, parse_price, second_tier, sweep_policy, usd_per_1k
from modcascade.routing.policies import ConfidenceOnly, top_k_mask
from tests.test_human_tier import TinySplit

LLM = {str(i): {"label": int(lab), "prompt_tokens": 200, "completion_tokens": 1}
       for i, lab in enumerate([1, 0, 0, 0, 0, 0, 1, 0, 0, 0])}  # wrong only on comment 2


def test_ideal_and_llm_second_tiers():
    split = TinySplit()
    ideal, tokens, mode = second_tier(split, None)
    assert mode == "ideal" and (ideal == split.labels).all() and not tokens.any()
    labels, tokens, mode = second_tier(split, LLM)
    assert mode == "llm" and labels[2] == 0 and tokens[0] == 201
    with pytest.raises(SystemExit):
        second_tier(split, {k: v for k, v in LLM.items() if k != "5"})  # must cover the whole split


def test_sweep_costs_and_endpoints():
    split = TinySplit()
    second, tokens, _ = second_tier(split, LLM)
    scores = split.scores(ConfidenceOnly())
    points = sweep_policy(split, lambda b: top_k_mask(scores, b), second, tokens, [0.0, 0.4, 1.0], with_ci=True)
    assert points[0]["errors"] == int(split.errors.sum()) and points[0]["tokens_per_comment"] == 0
    assert points[-1]["errors"] == 1  # 100% escalated = the LLM alone, wrong only on comment 2
    assert points[1]["tokens_per_comment"] == pytest.approx(0.4 * 201)
    assert points[1]["ci"][0] <= points[1]["macro_f1"] <= points[1]["ci"][1]

    price = parse_price(["tiny-model=1.0,10.0"])["tiny-model"]
    all_escalated = np.ones(10, dtype=bool)
    assert usd_per_1k(split, LLM, all_escalated, price) == pytest.approx((200 * 1.0 + 1 * 10.0) / 1e6 * 1000)


def test_pareto_keeps_only_undominated_points():
    points = [{"escalated": 0.0, "macro_f1": 0.6}, {"escalated": 0.1, "macro_f1": 0.8}, {"escalated": 0.1, "macro_f1": 0.7},
              {"escalated": 0.2, "macro_f1": 0.75}, {"escalated": 0.3, "macro_f1": 0.9}]
    assert [(p["escalated"], p["macro_f1"]) for p in pareto(points)] == [(0.0, 0.6), (0.1, 0.8), (0.3, 0.9)]
