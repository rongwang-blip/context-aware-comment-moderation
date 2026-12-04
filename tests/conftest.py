"""Fakes for the tiers, so routing and the service are tested without models."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from modcascade.classifier.tier import FastScores
from modcascade.common.contract import LLMVerdict, ModerationRequest
from modcascade.common.settings import HumanSettings, TaskSpec
from modcascade.routing.pipeline import ModerationPipeline
from modcascade.routing.policies import ConfidenceOnly, ConfidencePlusContext


class FakeFast:
    """Scores from a table keyed by comment text: {text: (p_toxicity, context_sensitivity)}."""

    def __init__(self, table: dict[str, tuple[float, float | None]]):
        self.table = table
        self.calls: list[int] = []

    @property
    def versions(self) -> dict[str, str]:
        return {"toxicity": "fake"}

    def score_sync(self, requests: Sequence[ModerationRequest]) -> list[FastScores]:
        self.calls.append(len(requests))
        return [FastScores({"toxicity": self.table[r.text][0]}, self.table[r.text][1]) for r in requests]

    async def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]:
        return self.score_sync(requests)


class FakeLLM:
    """Answers from a table keyed by comment text; "raise" fails and "hang" never answers."""

    def __init__(self, table: dict[str, object]):
        self.table = table
        self.closed = False

    async def judge(self, request, task) -> LLMVerdict:
        answer = self.table[request.text]
        if answer == "raise":
            raise RuntimeError("vLLM is down")
        if answer == "hang":
            await asyncio.sleep(60)
        violates, p = answer
        return LLMVerdict(task=task.name, violates=violates, p_violation=p, reasoning=f"llm says {violates}")

    async def aclose(self) -> None:
        self.closed = True


TOXICITY = TaskSpec(name="toxicity", model=Path("unused"), reason="harassment", escalation_threshold=0.2)


def make_pipeline(fast, llm=None, *, policy=None, on_unavailable="review", sink=None) -> ModerationPipeline:
    return ModerationPipeline(
        fast=fast,
        tasks=[TOXICITY],
        policy=policy or ConfidenceOnly(),
        human=HumanSettings(uncertainty_threshold=0.2, on_llm_unavailable=on_unavailable),
        llm=llm,
        llm_timeout_s=0.2,
        sink=sink,
    )


def request(text: str, **fields) -> ModerationRequest:
    return ModerationRequest(comment_id=fields.pop("comment_id", text[:20] or "empty"), text=text, **fields)


@pytest.fixture
def context_policy():
    return ConfidencePlusContext(weight=0.5)
