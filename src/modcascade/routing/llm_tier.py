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
import logging
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

from pydantic import ValidationError

from modcascade.common.contract import LLMVerdict, ModerationRequest, ThreadContext
from modcascade.common.settings import DEFAULT_PROFILE, LLMSettings, Settings, TaskSpec

logger = logging.getLogger(__name__)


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


# ── Selectable models (profiles) ───────────────────────────────────────────────

_SECRET_WORDS = ("key", "apikey", "token", "secret", "password", "authorization", "bearer")


def is_secret(name: str) -> bool:
    """A credential-looking option: api_key, access_token, client_secret… but not max_tokens or api_key_env."""
    name = name.lower()
    if name.endswith("_env"):
        return False  # the name of an environment variable, not its value
    return name in _SECRET_WORDS or any(name.endswith(f"_{w}") or name.endswith(w) and w == "apikey" for w in _SECRET_WORDS)


def public_options(options: dict[str, Any]) -> dict[str, Any]:
    """Options safe to show in the UI: credential values are hidden; env var names and inference settings aren't."""
    return {k: ("•••" if is_secret(k) else v) for k, v in options.items()}


def is_external(options: dict[str, Any]) -> bool:
    """Whether calls go to a hosted API rather than this machine."""
    host = urlparse(str(options.get("base_url", ""))).hostname
    return bool(host) and host not in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


@dataclass
class LLMProfile:
    name: str
    label: str
    settings: LLMSettings | None  # the profile file's [llm] table, as written; None if it couldn't be loaded
    file: Path | None = None
    external: bool = False
    error: str | None = None

    @property
    def model(self) -> str:
        return str(self.settings.options.get("model", "")) if self.settings else ""

    @property
    def available(self) -> bool:
        return self.settings is not None

    def public(self) -> dict[str, Any]:
        """What the UI may see: never credentials."""
        return {
            "name": self.name, "label": self.label, "model": self.model, "external": self.external,
            "available": self.available, "error": self.error, "file": str(self.file) if self.file else None,
            "factory": self.settings.factory if self.settings else None,
            "options": public_options(self.settings.options) if self.settings else {},
        }


def load_profile_file(path: Path) -> LLMSettings:
    """A profile file's [llm] table, taken as is: every model-specific parameter in it reaches the tier unchanged."""
    with open(path, "rb") as f:
        table = dict(tomllib.load(f).get("llm") or {})
    if not table:
        raise ValueError(f"{path} has no [llm] table")
    table.pop("profiles", None)  # a profile file's own profile list, if any, means nothing here
    table.pop("profile", None)
    table["enabled"] = True  # selecting the profile is what turns it on
    settings = LLMSettings.model_validate(table)
    if not settings.factory:
        raise ValueError(f"{path}: [llm] has no factory")
    return settings


def load_profiles(llm: LLMSettings) -> dict[str, LLMProfile]:
    """The selectable models. A profile whose file is missing or invalid is listed as unavailable, not fatal."""
    if not llm.profiles:
        if not llm.enabled:
            return {}
        base = llm.model_copy(update={"profiles": [], "profile": None})
        label = str(llm.options.get("model") or llm.factory)
        return {DEFAULT_PROFILE: LLMProfile(DEFAULT_PROFILE, label, base, external=is_external(llm.options))}
    profiles = {}
    for spec in llm.profiles:
        try:
            settings = load_profile_file(spec.file)
            external = spec.external if spec.external is not None else is_external(settings.options)
            profiles[spec.name] = LLMProfile(spec.name, spec.label, settings, spec.file, external)
        except (OSError, ValueError, ValidationError, tomllib.TOMLDecodeError) as error:
            logger.warning("LLM profile %s unavailable: %s", spec.name, error)
            profiles[spec.name] = LLMProfile(spec.name, spec.label, None, spec.file, bool(spec.external),
                                             f"{type(error).__name__}: {error}")
    return profiles


class TierHandle:
    """A loaded LLM tier for one profile, with that profile's timeout and concurrency.

    Each batch holds the handle it started with, so switching models never changes the model under a comment that's
    already being judged. A replaced handle is retired, and its tier closed once its last batch has finished.
    """

    def __init__(self, profile: LLMProfile, tier: LLMTier):
        assert profile.settings is not None
        self.profile = profile
        self.tier = tier
        self.timeout_s = profile.settings.timeout_s
        self.slots = asyncio.Semaphore(profile.settings.max_concurrency)
        self.in_flight = 0
        self.retired = False
        self.closed = False

    @property
    def model(self) -> str:
        return self.profile.model or self.profile.name

    def acquire(self) -> None:
        self.in_flight += 1

    def release(self) -> None:
        self.in_flight -= 1
        if self.retired and self.in_flight == 0:
            self._close_soon()

    def retire(self) -> None:
        self.retired = True
        if self.in_flight == 0:
            self._close_soon()

    def _close_soon(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            asyncio.get_running_loop().create_task(self.tier.aclose())
        except RuntimeError:  # no event loop (e.g. at startup or in a sync test): nothing is open yet
            pass

    async def aclose(self) -> None:
        if not self.closed:
            self.closed = True
            await self.tier.aclose()


def build_tier(profile: LLMProfile, settings: Settings) -> TierHandle:
    """Loads a profile's tier, calling its factory with the service settings and the profile's [llm] table."""
    if profile.settings is None:
        raise ValueError(f"LLM profile {profile.name} is unavailable: {profile.error}")
    scoped = settings.model_copy(deep=True)
    scoped.llm = profile.settings.model_copy(deep=True)
    tier = load_llm_tier(scoped)
    assert tier is not None
    return TierHandle(profile, tier)
