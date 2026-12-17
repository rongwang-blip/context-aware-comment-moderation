"""The LLM-tier contract: the checker, the fake tier in the cascade, and the vLLM skeleton's plumbing (mocked server)."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from modcascade.common.contract import Action, LLMVerdict, ModerationRequest, Tier
from modcascade.common.settings import Settings
from modcascade.routing.fake_llm import FakeLLMTier
from modcascade.routing.llm_tier import check_tier, load_llm_tier, verdict_problems
from tests.conftest import TOXICITY, FakeFast, make_pipeline


def settings(**llm) -> Settings:
    return Settings.model_validate({
        "tasks": [{"name": "toxicity", "model": "m", "reason": "harassment", "escalation_threshold": 0.2,
                   "llm_policy": str(Path(__file__).parent.parent / "llm" / "policies" / "toxicity-v2.md")}],
        "llm": llm,
    })


def test_verdict_problems():
    good = LLMVerdict(task="toxicity", violates=True, p_violation=0.9, reasoning="insult", model="m", prompt_tokens=10)
    assert verdict_problems(good, TOXICITY) == []
    assert verdict_problems({"violates": True}, TOXICITY) == ["judge returned dict, not LLMVerdict"]
    problems = verdict_problems(LLMVerdict(task="other", violates=False, p_violation=0.9), TOXICITY)
    assert any("task is" in p for p in problems)
    assert any("disagrees" in p for p in problems)
    assert any("reasoning is empty" in p for p in problems)
    assert any("prompt_tokens" in p for p in problems)
    assert any("neither p_violation" in p for p in verdict_problems(LLMVerdict(task="toxicity", violates=True), TOXICITY))


def test_options_reach_the_factory_and_the_fake_tier_passes_the_check():
    tier = load_llm_tier(settings(enabled=True, factory="modcascade.routing.fake_llm:create", options={"latency_ms": 0}))
    assert isinstance(tier, FakeLLMTier) and tier.latency_s == 0
    results = asyncio.run(check_tier(tier, TOXICITY))
    assert all(not r.problems for r in results)
    assert results[0].verdict.violates  # "idiot"

    failing = FakeLLMTier(latency_ms=0, fail=True)
    assert all("raised" in r.problems[0] for r in asyncio.run(check_tier(failing, TOXICITY)))


async def test_fake_tier_in_the_cascade():
    fast = FakeFast({"you idiot": (0.5, None), "fine point": (0.5, None)})  # both escalated
    removed, other = await make_pipeline(fast, FakeLLMTier(latency_ms=0)).moderate(
        [ModerationRequest(comment_id="1", text="you idiot"), ModerationRequest(comment_id="2", text="fine point")]
    )
    assert (removed.action, removed.decided_by) == (Action.REMOVE, Tier.LLM)
    assert other.decided_by in (Tier.LLM, Tier.HUMAN) and other.action != Action.REMOVE

    down = await make_pipeline(fast, FakeLLMTier(latency_ms=0, fail=True)).moderate_one(
        ModerationRequest(comment_id="3", text="you idiot"))
    assert (down.action, down.decided_by) == (Action.REVIEW, Tier.HUMAN)


def test_vllm_tier_plumbing(monkeypatch):
    """The skeleton's HTTP side against a mocked vLLM, with the two TODO functions stubbed."""
    import llm.tier as tier_module

    seen = {}

    def vllm(request: httpx.Request) -> httpx.Response:
        seen["path"], seen["body"] = request.url.path, json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "1"}}],
                                         "usage": {"prompt_tokens": 321, "completion_tokens": 45}})

    monkeypatch.setattr(tier_module, "build_messages", lambda policy, request, context: [
        {"role": "system", "content": policy[:20]}, {"role": "user", "content": f"{context}: {request.text}"}])
    monkeypatch.setattr(tier_module, "parse_response", lambda body: (True, 0.88, "it insults the reader"))

    tier = tier_module.create(settings(enabled=True, factory="llm.tier:create",
                                       options={"base_url": "http://vllm/v1", "model": "gpt-oss", "context": "comment"}))
    tier.http = httpx.AsyncClient(base_url="http://vllm/v1", transport=httpx.MockTransport(vllm))
    results = asyncio.run(check_tier(tier, settings().tasks[0]))
    asyncio.run(tier.aclose())

    assert all(not r.problems for r in results), results[0].problems
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "gpt-oss" and seen["body"]["logprobs"] is True
    assert seen["body"]["messages"][1]["content"].startswith("comment: ")
    assert results[0].verdict.prompt_tokens == 321 and results[0].verdict.model == "gpt-oss"


@pytest.mark.parametrize(
    "scenario, probability, expected_action, expected_tier",
    [
        ("toxic", 0.95, Action.REMOVE, Tier.LLM),
        ("non_toxic", 0.05, Action.ALLOW, Tier.LLM),
        ("uncertain", 0.45, Action.REVIEW, Tier.HUMAN),
        ("missing_probability", 0.95, Action.REVIEW, Tier.HUMAN),
        ("invalid_label", 0.95, Action.REVIEW, Tier.HUMAN),
        ("connection_failure", 0.95, Action.REVIEW, Tier.HUMAN),
    ],
)
async def test_implemented_llm_in_cascade(
    scenario, probability, expected_action, expected_tier
):
    import math
    import llm.tier as tier_module

    seen = []

    def mock_api(request):
        seen.append(json.loads(request.content))

        if scenario == "connection_failure":
            raise httpx.ConnectError(
                "Simulated failure", request=request
            )

        p = probability
        label = "1" if p >= 0.5 else "0"

        logprobs = {
            "content": [{
                "token": label,
                "logprob": math.log(max(p, 1 - p)),
                "top_logprobs": [
                    {"token": "0", "logprob": math.log(1 - p)},
                    {"token": "1", "logprob": math.log(p)},
                ],
            }]
        }

        if scenario == "missing_probability":
            logprobs = None

        if scenario == "invalid_label":
            label = "invalid"

        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": label},
                "logprobs": logprobs,
            }],
            "usage": {
                "prompt_tokens": 63,
                "completion_tokens": 1,
            },
        })

    tier = tier_module.create(settings(
        enabled=True,
        factory="llm.tier:create",
        options={
            "base_url": "http://mock-llm/v1",
            "model": "mock-model",
            "context": "parent",
            "max_tokens": 1,
            "require_label_probabilities": True,
        },
    ))

    await tier.http.aclose()

    tier.http = httpx.AsyncClient(
        base_url="http://mock-llm/v1",
        transport=httpx.MockTransport(mock_api),
    )

    policy = (
        Path(__file__).resolve().parents[1]
        / "llm" / "policies" / "toxicity-pilot.md"
    )

    original_judge = tier.judge

    async def judge_with_policy(request, task):
        return await original_judge(
            request,
            task.model_copy(update={"llm_policy": policy}),
        )

    tier.judge = judge_with_policy

    fast = FakeFast({"hmm": (0.5, None)})

    try:
        result = await make_pipeline(fast, tier).moderate_one(
            ModerationRequest(
                comment_id="test-1",
                text="hmm",
                parent_text="Synthetic parent comment.",
            )
        )

        assert (result.action, result.decided_by) == (
            expected_action, expected_tier
        )

        assert len(seen) == 1

        assert seen[0]["messages"] == [
            {
                "role": "system",
                "content": policy.read_text(encoding="utf-8"),
            },
            {
                "role": "user",
                "content": (
                    "Parent comment: Synthetic parent comment.\n"
                    "Target comment: hmm"
                ),
            },
        ]

        if scenario in (
            "missing_probability",
            "invalid_label",
            "connection_failure",
        ):
            assert result.llm[0].error
        else:
            assert result.llm[0].prompt_tokens == 63
            assert result.llm[0].completion_tokens == 1
            assert result.llm[0].p_violation == pytest.approx(probability)

    finally:
        await tier.aclose()
