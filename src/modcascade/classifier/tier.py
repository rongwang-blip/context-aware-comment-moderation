"""The fast tier: every task's classifier, plus the context-sensitivity estimator, over a batch of requests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from modcascade.common.contract import ModerationRequest


@dataclass(frozen=True)
class FastScores:
    p_violation: dict[str, float]  # task -> calibrated P(violation)
    # How much the parent may change the verdict, in [0, 1]. None when there's no estimator or no parent.
    context_sensitivity: float | None = None


class FastTierProtocol(Protocol):
    """What the pipeline needs from a fast tier: a blocking batch call, run off the event loop by the service."""

    def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]: ...

    @property
    def versions(self) -> dict[str, str]: ...


class FastTier:
    def __init__(
        self,
        task_models: dict[str, str | Path],
        context_model: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 32,
    ):
        from modcascade.classifier.model import Scorer  # torch only when a real tier is built

        self.scorers = {task: Scorer(path, device, batch_size) for task, path in task_models.items()}
        for task, scorer in self.scorers.items():
            if scorer.card.kind != "classification":
                raise ValueError(f"{task}: {scorer.model_dir} is a {scorer.card.kind} model, not a classifier")
        self.context = Scorer(context_model, device, batch_size) if context_model else None
        if self.context and self.context.card.inputs != "parent_comment":
            raise ValueError(f"{context_model} doesn't take the parent comment, so it can't estimate context")

    @property
    def versions(self) -> dict[str, str]:
        versions = {task: scorer.version for task, scorer in self.scorers.items()}
        if self.context:
            versions["context_sensitivity"] = self.context.version
        return versions

    def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]:
        texts = [r.text for r in requests]
        per_task = {task: scorer.score(texts) for task, scorer in self.scorers.items()}

        sensitivity: list[float | None] = [None] * len(requests)
        with_parent = [i for i, r in enumerate(requests) if r.parent_text]
        if self.context and with_parent:
            scores = self.context.score([texts[i] for i in with_parent], [requests[i].parent_text for i in with_parent])
            for i, s in zip(with_parent, scores, strict=True):
                sensitivity[i] = float(s)

        return [
            FastScores({task: float(p[i]) for task, p in per_task.items()}, sensitivity[i])
            for i in range(len(requests))
        ]
