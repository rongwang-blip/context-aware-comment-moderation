from modcascade.common.contract import Action, Route, Tier
from modcascade.routing.audit import JsonlDecisionSink
from tests.conftest import FakeFast, FakeLLM, make_pipeline, request

# p_toxicity, context sensitivity. With ConfidenceOnly and threshold 0.2, escalation means 0.3 < p < 0.7.
FAST = {
    "you are an idiot": (0.97, 0.1),
    "nice article": (0.02, 0.0),
    "well, that's one way to put it": (0.5, 0.9),
    "confident but context-dependent": (0.05, 0.9),
}


async def test_confident_fast_tier_decides_alone():
    pipeline = make_pipeline(FakeFast(FAST), FakeLLM({}))
    removed, allowed = await pipeline.moderate([request("you are an idiot"), request("nice article")])

    assert (removed.action, removed.decided_by, removed.reason) == (Action.REMOVE, Tier.FAST, "harassment")
    assert removed.scores[0].route == Route.REMOVE
    assert (allowed.action, allowed.decided_by, allowed.reason) == (Action.ALLOW, Tier.FAST, None)


async def test_escalation_without_llm_goes_to_review():
    decision = await make_pipeline(FakeFast(FAST)).moderate_one(request("well, that's one way to put it"))

    assert (decision.action, decision.decided_by) == (Action.REVIEW, Tier.HUMAN)
    assert "unavailable" in decision.explanation


async def test_escalation_without_llm_can_be_allowed():
    pipeline = make_pipeline(FakeFast(FAST), on_unavailable="allow")
    decision = await pipeline.moderate_one(request("well, that's one way to put it"))

    assert (decision.action, decision.decided_by) == (Action.ALLOW, Tier.FAST)


async def test_confident_llm_decides():
    text = "well, that's one way to put it"
    removed = await make_pipeline(FakeFast(FAST), FakeLLM({text: (True, 0.95)})).moderate_one(request(text))
    allowed = await make_pipeline(FakeFast(FAST), FakeLLM({text: (False, 0.05)})).moderate_one(request(text))

    assert (removed.action, removed.decided_by, removed.explanation) == (Action.REMOVE, Tier.LLM, "llm says True")
    assert (allowed.action, allowed.decided_by) == (Action.ALLOW, Tier.LLM)
    assert removed.llm[0].p_violation == 0.95


async def test_unsure_llm_goes_to_review():
    text = "well, that's one way to put it"
    decision = await make_pipeline(FakeFast(FAST), FakeLLM({text: (True, 0.6)})).moderate_one(request(text))

    assert (decision.action, decision.decided_by) == (Action.REVIEW, Tier.HUMAN)
    assert "unsure" in decision.explanation


async def test_llm_failure_and_timeout_never_remove():
    text = "well, that's one way to put it"
    for answer in ("raise", "hang"):
        decision = await make_pipeline(FakeFast(FAST), FakeLLM({text: answer})).moderate_one(request(text))
        assert (decision.action, decision.decided_by) == (Action.REVIEW, Tier.HUMAN)
        assert decision.llm[0].error


async def test_context_policy_escalates_a_confident_but_context_dependent_comment(context_policy):
    text = "confident but context-dependent"
    plain = await make_pipeline(FakeFast(FAST)).moderate_one(request(text))
    aware = await make_pipeline(FakeFast(FAST), policy=context_policy).moderate_one(request(text))

    assert plain.action == Action.ALLOW
    assert aware.action == Action.REVIEW
    assert aware.scores[0].escalation_score > plain.scores[0].escalation_score


async def test_comment_with_no_text_is_not_scored():
    fast = FakeFast(FAST)
    decision = await make_pipeline(fast).moderate_one(request("  ", has_media=True))

    assert (decision.action, decision.decided_by) == (Action.ALLOW, Tier.RULE)
    assert "media" in decision.explanation
    assert fast.calls == []


async def test_reason_falls_back_to_other_when_the_community_lacks_it():
    decision = await make_pipeline(FakeFast(FAST)).moderate_one(
        request("you are an idiot", allowed_reasons=["spam", "other"])
    )
    assert decision.reason == "other"


async def test_batch_is_scored_in_one_call_and_logged(tmp_path):
    fast = FakeFast(FAST)
    sink = JsonlDecisionSink(tmp_path / "decisions.jsonl")
    decisions = await make_pipeline(fast, sink=sink).moderate([request(t) for t in FAST])

    assert fast.calls == [len(FAST)]
    assert [d.comment_id for d in decisions] == [t[:20] for t in FAST]
    assert len((tmp_path / "decisions.jsonl").read_text().splitlines()) == len(FAST)
