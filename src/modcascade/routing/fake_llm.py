"""A stand-in LLM tier: no model, just a word list. For trying the whole cascade (and the UI's LLM step) before the real
tier exists, and for tests. Never for results.

    [llm]
    enabled = true
    factory = "modcascade.routing.fake_llm:create"

    [llm.options]
    latency_ms = 300     # pretend to think
    fail = false         # true: every call fails, to see the fallback to human review
    model = "fake-llm"   # the name it reports, to tell profiles apart
"""

from __future__ import annotations

import asyncio
import hashlib
import re

from modcascade.common.contract import LLMVerdict, ModerationRequest
from modcascade.common.settings import Settings, TaskSpec

INSULTS = re.compile(r"\b(idiot|stupid|moron|dumb|loser|shut up|pathetic|fool|scum|trash|disgusting)\b", re.I)


class FakeLLMTier:
    def __init__(self, latency_ms: float = 300, fail: bool = False, model: str = "fake-llm"):
        self.latency_s = latency_ms / 1000
        self.fail = fail
        self.model = model

    async def judge(self, request: ModerationRequest, task: TaskSpec) -> LLMVerdict:
        await asyncio.sleep(self.latency_s)
        if self.fail:
            raise ConnectionError("fake LLM tier set to fail (llm.options.fail)")
        match = INSULTS.search(request.text)
        if match:
            p = 0.93
            reasoning = f'Fake LLM tier (not a model): the comment contains "{match.group(0)}".'
        else:
            # Stable per comment, spread so that some verdicts are unsure and go to review
            p = 0.05 + 0.4 * (int(hashlib.sha256(request.text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
            reasoning = "Fake LLM tier (not a model): no insult from its word list."
        if request.parent_text:
            reasoning += " It saw the parent comment."
        return LLMVerdict(
            task=task.name, violates=p >= 0.5, p_violation=round(p, 3), reasoning=reasoning, model=self.model,
            prompt_tokens=len(request.text.split()) + len((request.parent_text or "").split()), completion_tokens=12,
        )

    async def aclose(self) -> None:
        return None


def create(settings: Settings) -> FakeLLMTier:
    options = settings.llm.options
    return FakeLLMTier(
        latency_ms=float(options.get("latency_ms", 300)),
        fail=bool(options.get("fail", False)),
        model=str(options.get("model", "fake-llm")),
    )
