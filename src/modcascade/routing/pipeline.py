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
from dataclasses import dataclass
from typing import Protocol

from modcascade.classifier.tier import FastScores, FastTierProtocol
from modcascade.common.contract import Action, Decision, LLMVerdict, ModerationRequest, Route, TaskScore, Tier
from modcascade.common.settings import (
    DEFAULT_PROFILE,
    DISABLED,
    HumanSettings,
    LLMSettings,
    RuntimeConfig,
    Settings,
    TaskSpec,
)
from modcascade.common.text import normalize
from modcascade.routing.audit import DecisionSink, NullSink
from modcascade.routing.llm_tier import LLMProfile, LLMTier, TierHandle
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


@dataclass(frozen=True)
class PipelineConfig:
    """The routing settings one batch is decided with. Swapped whole, so a decision never mixes old and new values."""

    tasks: tuple[TaskSpec, ...]
    policy: EscalationPolicy
    human: HumanSettings
    revision: str = ""
    llm: TierHandle | None = None  # the LLM tier this batch uses, or None (disabled)


class ModerationPipeline:
    def __init__(
        self,
        *,
        fast: AsyncFastScorer,
        tasks: Sequence[TaskSpec],
        policy: EscalationPolicy,
        human: HumanSettings,
        llm: LLMTier | TierHandle | None = None,
        llm_timeout_s: float = 30.0,
        llm_max_concurrency: int = 8,
        sink: DecisionSink | None = None,
        revision: str = "",
    ):
        self.fast = fast
        if llm is not None and not isinstance(llm, TierHandle):
            # A bare tier (tests, simple setups): its own unnamed profile
            limits = LLMSettings(timeout_s=llm_timeout_s, max_concurrency=llm_max_concurrency)
            model = str(getattr(llm, "model", "") or DEFAULT_PROFILE)
            llm = TierHandle(LLMProfile(DEFAULT_PROFILE, model, limits), llm)
        self._config = PipelineConfig(tuple(tasks), policy, human, revision, llm)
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
            revision=RuntimeConfig.from_settings(settings).revision,
        )

    def configure(self, settings: Settings, llm: TierHandle | None | object = ...) -> None:
        """Switches to new thresholds, routing and (if given) LLM tier for the next batch.

        Batches already running finish with what they started with. A replaced LLM tier is retired: it's closed once
        its last batch is done.
        """
        previous = self._config.llm
        handle = previous if llm is ... else llm
        self._config = PipelineConfig(
            tuple(settings.tasks),
            make_policy(settings.routing.policy, settings.routing.context_weight),
            settings.human,
            RuntimeConfig.from_settings(settings).revision,
            handle,
        )
        if previous is not None and previous is not handle:
            previous.retire()

    @property
    def llm(self) -> LLMTier | None:
        return self._config.llm.tier if self._config.llm else None

    @property
    def llm_handle(self) -> TierHandle | None:
        return self._config.llm

    @property
    def tasks(self) -> tuple[TaskSpec, ...]:
        return self._config.tasks

    @property
    def policy(self) -> EscalationPolicy:
        return self._config.policy

    @property
    def human(self) -> HumanSettings:
        return self._config.human

    def _versions(self, config: PipelineConfig) -> dict[str, str]:
        versions = dict(self.fast.versions)
        versions["routing"] = config.policy.name
        if config.revision:
            versions["config"] = config.revision
        # Which LLM judged (or would have judged) this decision's escalations
        versions["llm"] = config.llm.model if config.llm else DISABLED
        versions["llm_profile"] = config.llm.profile.name if config.llm else DISABLED
        return versions

    @property
    def versions(self) -> dict[str, str]:
        return self._versions(self._config)

    async def moderate(self, requests: Sequence[ModerationRequest], *, record: bool = True) -> list[Decision]:
        """Decisions for a batch. `record=False` skips the decision sinks, e.g. for evaluation runs."""
        start = time.perf_counter()
        config = self._config
        if config.llm:
            config.llm.acquire()  # a model switch now waits for this batch before closing this tier
        try:
            to_score = [i for i, request in enumerate(requests) if normalize(request.text)]
            scored = await self.fast.score([requests[i] for i in to_score]) if to_score else []
            by_index = dict(zip(to_score, scored, strict=True))
            decisions = list(
                await asyncio.gather(*(self._decide(r, by_index.get(i), start, config) for i, r in enumerate(requests)))
            )
        finally:
            if config.llm:
                config.llm.release()
        if record:
            await self.sink.record(requests, decisions)
        return decisions

    async def moderate_one(self, request: ModerationRequest) -> Decision:
        return (await self.moderate([request]))[0]

    # ── One comment ──────────────────────────────────────────────────────────────

    async def _decide(
        self, request: ModerationRequest, fast: FastScores | None, start: float, config: PipelineConfig
    ) -> Decision:
        def decision(action: Action, tier: Tier, **fields) -> Decision:
            return Decision(
                comment_id=request.comment_id,
                action=action,
                decided_by=tier,
                latency_ms=(time.perf_counter() - start) * 1000,
                model_versions=self._versions(config),
                **fields,
            )

        if fast is None:
            note = "No text to classify" + ("; its media wasn't checked" if request.has_media else "")
            return decision(Action.ALLOW, Tier.RULE, explanation=note)

        scores = [
            route_task(task, fast.p_violation[task.name], fast.context_sensitivity, config.policy)
            for task in config.tasks
        ]
        specs = {task.name: task for task in config.tasks}

        def reason(score: TaskScore) -> str:
            return resolve_reason(specs[score.task].reason, request.allowed_reasons)

        removals = sorted((s for s in scores if s.route == Route.REMOVE), key=lambda s: -s.p_violation)
        if removals:
            top = removals[0]
            return decision(Action.REMOVE, Tier.FAST, reason=reason(top), explanation=_summary(top), scores=scores)

        escalated = [s for s in scores if s.route == Route.ESCALATE]
        if not escalated:
            return decision(Action.ALLOW, Tier.FAST, scores=scores)

        verdicts = await self._ask_llm(request, [specs[s.task] for s in escalated], config.llm)
        violations: list[tuple[TaskScore, LLMVerdict]] = []
        doubts: list[tuple[TaskScore, LLMVerdict | None]] = []
        answered = False
        for score, verdict in zip(escalated, verdicts, strict=True):
            if verdict is None or verdict.error:
                if config.human.on_llm_unavailable == "review":
                    doubts.append((score, verdict))
            else:
                answered = True
                if llm_uncertainty(verdict.p_violation, verdict.agreement) >= config.human.uncertainty_threshold:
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

    async def _ask_llm(
        self, request: ModerationRequest, tasks: list[TaskSpec], llm: TierHandle | None
    ) -> list[LLMVerdict | None]:
        if llm is None:
            return [None] * len(tasks)
        return list(await asyncio.gather(*(self._judge(request, task, llm) for task in tasks)))

    async def _judge(self, request: ModerationRequest, task: TaskSpec, llm: TierHandle) -> LLMVerdict:
        try:
            async with llm.slots:
                verdict = await asyncio.wait_for(llm.tier.judge(request, task), llm.timeout_s)
            # Every verdict says which model gave it, whatever the tier wrote
            return verdict if verdict.model else verdict.model_copy(update={"model": llm.model})
        except Exception as error:  # noqa: BLE001 -- any LLM failure falls back to review
            logger.warning("LLM tier failed on comment %s (%s): %r", request.comment_id, task.name, error)
            return LLMVerdict(task=task.name, violates=False, model=llm.model, error=repr(error) or type(error).__name__)
