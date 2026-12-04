"""The interface between the router and the LLM tier (implemented in llm/; the guide is llm/README.md).

The router knows nothing about prompts or vLLM: it calls `judge` for each escalated (comment, task) and gets an
LLMVerdict back. The LLM tier is plugged in by name in the config (`llm.factory = "module:function"`), so the two can
be developed, tested and deployed separately.

    [llm]
    enabled = true
    factory = "llm.tier:create"        # create(settings) -> an object with judge() and aclose()
    timeout_s = 30

    [llm.options]                      # anything the tier needs, as settings.llm.options
    base_url = "http://localhost:8001/v1"

`modcascade llm-check` loads the configured tier and checks it against this interface with real calls.
"""

from __future__ import annotations

import asyncio
import importlib
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from modcascade.common.contract import LLMVerdict, ModerationRequest, ThreadContext
from modcascade.common.settings import Settings, TaskSpec


@runtime_checkable
class LLMTier(Protocol):
    async def judge(self, request: ModerationRequest, task: TaskSpec) -> LLMVerdict:
        """Judge one comment against one task's policy (task.llm_policy is the policy text's path).

        Return `violates`, and `p_violation` (or `agreement`) so unsure verdicts can go to human review. Fill in
        `reasoning` (moderators read it), `model` and the token counts. May raise or time out: the pipeline then treats
        the LLM as unavailable for this comment, which never removes it.
        """
        ...

    async def aclose(self) -> None:
        """Release connections. Called once at service shutdown."""
        ...


def load_llm_tier(settings: Settings) -> LLMTier | None:
    """The configured LLM tier, or None when it's turned off."""
    if not settings.llm.enabled:
        return None
    module_name, _, attr = (settings.llm.factory or "").partition(":")
    if not module_name or not attr:
        raise ValueError(f"llm.factory must look like 'module:function', got {settings.llm.factory!r}")
    tier = getattr(importlib.import_module(module_name), attr)(settings)
    if not isinstance(tier, LLMTier):
        raise TypeError(f"{settings.llm.factory} returned {type(tier).__name__}, which lacks judge/aclose")
    return tier


# ── Checking a tier ────────────────────────────────────────────────────────────

SAMPLES = [
    ModerationRequest(comment_id="check-1", text="You are a complete idiot and should shut up.",
                      parent_text="I think the new tax plan will help families."),
    ModerationRequest(comment_id="check-2", text="Thanks, this was a really clear explanation of the budget."),
    ModerationRequest(comment_id="check-3", text="Yeah, that went *really* well for them.",
                      parent_text="Their last three projects all went bankrupt.",
                      thread=ThreadContext(title="City council approves new stadium"),
                      prior_comments=["Another stadium? Really?", "At least it's privately funded this time."]),
]


@dataclass
class CheckResult:
    request: ModerationRequest
    verdict: LLMVerdict | None
    seconds: float
    problems: list[str]


def verdict_problems(verdict: object, task: TaskSpec) -> list[str]:
    """What's wrong with a judge() result, against the contract. Empty when it's fine."""
    if not isinstance(verdict, LLMVerdict):
        return [f"judge returned {type(verdict).__name__}, not LLMVerdict"]
    problems = []
    if verdict.task != task.name:
        problems.append(f"task is {verdict.task!r}, expected {task.name!r}")
    if verdict.error:
        problems.append(f"error is set ({verdict.error}): raise instead, or the router treats it as a failure")
    if verdict.p_violation is None and verdict.agreement is None:
        problems.append("neither p_violation nor agreement is set: unsure verdicts can't be sent to review")
    if verdict.p_violation is not None:
        if not 0 <= verdict.p_violation <= 1:
            problems.append(f"p_violation {verdict.p_violation} isn't in [0, 1]")
        elif (verdict.p_violation >= 0.5) != verdict.violates:
            problems.append(f"violates={verdict.violates} disagrees with p_violation={verdict.p_violation}")
    if verdict.agreement is not None and not 0 <= verdict.agreement <= 1:
        problems.append(f"agreement {verdict.agreement} isn't in [0, 1]")
    if not verdict.reasoning.strip():
        problems.append("reasoning is empty: moderators see it in review")
    if not verdict.model:
        problems.append("model is empty: decisions should say which model judged")
    if verdict.prompt_tokens <= 0:
        problems.append("prompt_tokens is 0: the cost analysis (RQ1, RQ3) needs token counts")
    return problems


async def check_tier(tier: LLMTier, task: TaskSpec, timeout_s: float = 60.0,
                     samples: list[ModerationRequest] = SAMPLES) -> list[CheckResult]:
    """Calls judge on sample comments and checks each result against the contract."""
    results = []
    for request in samples:
        start = time.perf_counter()
        try:
            verdict = await asyncio.wait_for(tier.judge(request, task), timeout_s)
            problems = verdict_problems(verdict, task)
        except Exception as error:  # noqa: BLE001 -- the failure is the finding
            verdict, problems = None, [f"judge raised {error!r}"]
        results.append(CheckResult(request, verdict, time.perf_counter() - start, problems))
    return results
