"""Service configuration, read from a TOML file (see config/moderation.example.toml).

Relative paths in the file are resolved against the file's own folder, so a deployment can ship the config next to its
models.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

CONFIG_ENV = "MODERATION_CONFIG"


class TaskSpec(BaseModel):
    """One policy the system enforces, with its own fast-tier classifier."""

    name: str  # e.g. "toxicity", "off_topic"
    model: Path  # a classifier artifact folder (modcascade.classifier.artifacts)
    # The community reason key a removal or report uses, e.g. "harassment"
    reason: str
    # p_violation at or above this is a violation when the fast tier decides
    decision_threshold: float = Field(default=0.5, ge=0, le=1)
    # Escalate when the routing policy's score is at or above this. Fit for a target escalation rate with
    # `python -m modcascade.routing.sweep`.
    escalation_threshold: float
    # Natural-language policy for the LLM tier
    llm_policy: Path | None = None


class RoutingSettings(BaseModel):
    policy: Literal["confidence_only", "confidence_plus_context"] = "confidence_only"
    context_model: Path | None = None  # a context-sensitivity artifact; required by confidence_plus_context
    context_weight: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _context_model_present(self) -> RoutingSettings:
        if self.policy == "confidence_plus_context" and self.context_model is None:
            raise ValueError("routing.policy = confidence_plus_context needs routing.context_model")
        return self


class LLMSettings(BaseModel):
    enabled: bool = False
    # "module:function" returning an object with the modcascade.routing.llm_tier.LLMTier interface, e.g. "llm.tier:create"
    factory: str | None = None
    timeout_s: float = Field(default=30.0, gt=0)
    max_concurrency: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def _factory_present(self) -> LLMSettings:
        if self.enabled and not self.factory:
            raise ValueError("llm.enabled needs llm.factory")
        return self


class HumanSettings(BaseModel):
    # An LLM verdict whose uncertainty is at or above this goes to review instead of being applied
    uncertainty_threshold: float = Field(default=0.2, ge=0, le=0.5)
    # When the LLM tier is off, fails or times out, escalated comments are reviewed (default) or allowed
    on_llm_unavailable: Literal["review", "allow"] = "review"


class ServiceSettings(BaseModel):
    device: str = "auto"  # "auto", "cpu", "cuda", "cuda:1", ...
    max_batch_size: int = Field(default=32, ge=1)
    max_wait_ms: float = Field(default=5.0, ge=0)
    # The env var holding the bearer token clients must send. Unset env var means no auth (development only).
    api_key_env: str = "MODERATION_API_KEY"
    # Append every decision as JSON lines here, for audit and offline evaluation
    decision_log: Path | None = None
    # SQLite file holding decisions with their comments, for the moderator UI; None keeps the last few in memory
    store: Path | None = None
    store_max_rows: int = Field(default=10_000, ge=1)
    # Let the UI stream dataset comments through the cascade ("Load demo comments"). For local use, not production.
    demo_replay: bool = False


class Settings(BaseModel):
    service: ServiceSettings = Field(default_factory=ServiceSettings)
    tasks: list[TaskSpec] = Field(min_length=1)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    human: HumanSettings = Field(default_factory=HumanSettings)

    @model_validator(mode="after")
    def _unique_tasks(self) -> Settings:
        names = [task.name for task in self.tasks]
        if len(names) != len(set(names)):
            raise ValueError(f"task names must be unique: {names}")
        return self


def _resolve(value: Path | None, base: Path) -> Path | None:
    if value is None or value.is_absolute():
        return value
    return (base / value).resolve()


def load_settings(path: str | Path | None = None) -> Settings:
    """Reads the config at `path`, or at $MODERATION_CONFIG."""
    path = Path(path or os.environ.get(CONFIG_ENV) or "")
    if not path.is_file():
        raise FileNotFoundError(f"No moderation config at {path!s:?}: pass a path or set {CONFIG_ENV}")
    with open(path, "rb") as f:
        settings = Settings.model_validate(tomllib.load(f))

    base = path.resolve().parent
    for task in settings.tasks:
        task.model = _resolve(task.model, base)
        task.llm_policy = _resolve(task.llm_policy, base)
    settings.routing.context_model = _resolve(settings.routing.context_model, base)
    settings.service.decision_log = _resolve(settings.service.decision_log, base)
    settings.service.store = _resolve(settings.service.store, base)
    return settings
