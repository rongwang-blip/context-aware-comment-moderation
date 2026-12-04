"""The moderation cascade: fast tier, then the LLM for escalated comments, then human review for what the LLM is
unsure of.

Order of precedence for one comment, across tasks: a confident violation (REMOVE) beats a doubt (REVIEW), which beats
ALLOW. The pipeline never removes a comment on a failure: when the LLM tier is off, fails or times out, escalated
comments go to review (or are allowed, if configured so).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from modcascade.classifier.tier import FastScores, FastTierProtocol
from modcascade.common.contract import Action, Decision, LLMVerdict, ModerationRequest, Route, TaskScore, Tier
from modcascade.common.settings import HumanSettings, Settings, TaskSpec
from modcascade.common.text import normalize
from modcascade.routing.audit import DecisionSink, NullSink
from modcascade.routing.llm_tier import LLMTier
from modcascade.routing.policies import EscalationPolicy, llm_uncertainty, make_policy
from modcascade.routing.router import resolve_reason, route_task

logger = logging.getLogger(__name__)


class AsyncFastScorer(Protocol):
    async def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]: ...

    @property
    def versions(self) -> dict[str, str]: ...


class ThreadedFastScorer:
    """Runs a blocking fast tier on one worker thread, so the event loop stays free and the model sees one call at a
    time."""

    def __init__(self, tier: FastTierProtocol):
        self.tier = tier
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast-tier")

    @property
    def versions(self) -> dict[str, str]:
        return self.tier.versions

    async def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]:
        return await asyncio.get_running_loop().run_in_executor(self._executor, self.tier.score, list(requests))

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def _summary(score: TaskScore) -> str:
    text = f"{score.task}: p={score.p_violation:.2f}"
    if score.context_sensitivity is not None:
        text += f", context sensitivity={score.context_sensitivity:.2f}"
    return text


class ModerationPipeline:
    def __init__(
        self,
        *,
        fast: AsyncFastScorer,
        tasks: Sequence[TaskSpec],
        policy: EscalationPolicy,
        human: HumanSettings,
        llm: LLMTier | None = None,
        llm_timeout_s: float = 30.0,
        llm_max_concurrency: int = 8,
        sink: DecisionSink | None = None,
    ):
        self.fast = fast
        self.tasks = list(tasks)
        self.policy = policy
        self.human = human
        self.llm = llm
        self.llm_timeout_s = llm_timeout_s
        self._llm_slots = asyncio.Semaphore(llm_max_concurrency)
        self.sink = sink or NullSink()

    @classmethod
    def from_settings(
        cls, settings: Settings, fast: AsyncFastScorer, llm: LLMTier | None, sink: DecisionSink | None = None
    ) -> ModerationPipeline:
        return cls(
            fast=fast,
            tasks=settings.tasks,
            policy=make_policy(settings.routing.policy, settings.routing.context_weight),
            human=settings.human,
            llm=llm,
            llm_timeout_s=settings.llm.timeout_s,
            llm_max_concurrency=settings.llm.max_concurrency,
            sink=sink,
        )

    @property
    def versions(self) -> dict[str, str]:
        versions = dict(self.fast.versions)
        versions["routing"] = self.policy.name
        return versions

    async def moderate(self, requests: Sequence[ModerationRequest]) -> list[Decision]:
        start = time.perf_counter()
        to_score = [i for i, request in enumerate(requests) if normalize(request.text)]
        scored = await self.fast.score([requests[i] for i in to_score]) if to_score else []
        by_index = dict(zip(to_score, scored, strict=True))
        decisions = list(
            await asyncio.gather(*(self._decide(r, by_index.get(i), start) for i, r in enumerate(requests)))
        )
        await self.sink.record(requests, decisions)
        return decisions

    async def moderate_one(self, request: ModerationRequest) -> Decision:
        return (await self.moderate([request]))[0]

    # ── One comment ──────────────────────────────────────────────────────────────

    async def _decide(self, request: ModerationRequest, fast: FastScores | None, start: float) -> Decision:
        def decision(action: Action, tier: Tier, **fields) -> Decision:
            return Decision(
                comment_id=request.comment_id,
                action=action,
                decided_by=tier,
                latency_ms=(time.perf_counter() - start) * 1000,
                model_versions=self.versions,
                **fields,
            )

        if fast is None:
            note = "No text to classify" + ("; its media wasn't checked" if request.has_media else "")
            return decision(Action.ALLOW, Tier.RULE, explanation=note)

        scores = [
            route_task(task, fast.p_violation[task.name], fast.context_sensitivity, self.policy) for task in self.tasks
        ]
        specs = {task.name: task for task in self.tasks}

        def reason(score: TaskScore) -> str:
            return resolve_reason(specs[score.task].reason, request.allowed_reasons)

        removals = sorted((s for s in scores if s.route == Route.REMOVE), key=lambda s: -s.p_violation)
        if removals:
            top = removals[0]
            return decision(Action.REMOVE, Tier.FAST, reason=reason(top), explanation=_summary(top), scores=scores)

        escalated = [s for s in scores if s.route == Route.ESCALATE]
        if not escalated:
            return decision(Action.ALLOW, Tier.FAST, scores=scores)

        verdicts = await self._ask_llm(request, [specs[s.task] for s in escalated])
        violations: list[tuple[TaskScore, LLMVerdict]] = []
        doubts: list[tuple[TaskScore, LLMVerdict | None]] = []
        answered = False
        for score, verdict in zip(escalated, verdicts, strict=True):
            if verdict is None or verdict.error:
                if self.human.on_llm_unavailable == "review":
                    doubts.append((score, verdict))
            else:
                answered = True
                if llm_uncertainty(verdict.p_violation, verdict.agreement) >= self.human.uncertainty_threshold:
                    doubts.append((score, verdict))
                elif verdict.violates:
                    violations.append((score, verdict))
        llm = [v for v in verdicts if v is not None]

        if violations:
            score, verdict = max(violations, key=lambda sv: sv[1].p_violation or 1.0)
            return decision(
                Action.REMOVE, Tier.LLM, reason=reason(score), explanation=verdict.reasoning or _summary(score),
                scores=scores, llm=llm,
            )
        if doubts:
            score, verdict = max(doubts, key=lambda sv: sv[0].p_violation)
            if verdict is None or verdict.error:
                note = f"Escalated ({_summary(score)}); the LLM tier was unavailable"
            else:
                note = f"Escalated ({_summary(score)}); the LLM was unsure: {verdict.reasoning}".rstrip(": ")
            return decision(Action.REVIEW, Tier.HUMAN, reason=reason(score), explanation=note, scores=scores, llm=llm)
        return decision(Action.ALLOW, Tier.LLM if answered else Tier.FAST, scores=scores, llm=llm)

    async def _ask_llm(self, request: ModerationRequest, tasks: list[TaskSpec]) -> list[LLMVerdict | None]:
        if self.llm is None:
            return [None] * len(tasks)
        return list(await asyncio.gather(*(self._judge(request, task) for task in tasks)))

    async def _judge(self, request: ModerationRequest, task: TaskSpec) -> LLMVerdict:
        try:
            async with self._llm_slots:
                return await asyncio.wait_for(self.llm.judge(request, task), self.llm_timeout_s)
        except Exception as error:  # noqa: BLE001: any LLM failure falls back to review
            logger.warning("LLM tier failed on comment %s (%s): %r", request.comment_id, task.name, error)
            return LLMVerdict(task=task.name, violates=False, error=repr(error) or type(error).__name__)
