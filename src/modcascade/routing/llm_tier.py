"""The interface between the router and the LLM tier (owned by llm/).

The router knows nothing about prompts or vLLM: it calls `judge` for each escalated (comment, task) and gets an
LLMVerdict back. The LLM tier is plugged in by name in the config (`llm.factory = "module:function"`), so the two can
be developed, tested and deployed separately.
"""

from __future__ import annotations

import importlib
from typing import Protocol, runtime_checkable

from modcascade.common.contract import LLMVerdict, ModerationRequest
from modcascade.common.settings import Settings, TaskSpec


@runtime_checkable
class LLMTier(Protocol):
    async def judge(self, request: ModerationRequest, task: TaskSpec) -> LLMVerdict:
        """Judge one comment against one task's policy. May raise; the pipeline treats errors as "LLM unavailable"."""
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
