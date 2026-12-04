"""The moderation system's domain types, which are also its HTTP wire format.

Pydantic only, so anything that talks to the service (e.g. a comment platform's client) can import this
without torch. Every tier, the router and the service exchange these, never framework objects.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

# Bounds on what one request may carry, so a single call can't tie up the GPU
MAX_TEXT_CHARS = 20_000
MAX_PRIOR_COMMENTS = 20
MAX_BATCH = 256


class Action(StrEnum):
    """What should happen to the comment."""

    ALLOW = "allow"
    REMOVE = "remove"
    REVIEW = "review"  # a human moderator should look at it


class Tier(StrEnum):
    """Which part of the cascade made the decision."""

    RULE = "rule"  # nothing to classify, e.g. a comment that is only a GIF
    FAST = "fast"  # the calibrated classifier was confident enough
    LLM = "llm"  # escalated, and the LLM was confident enough
    HUMAN = "human"  # sent to the review queue


class Route(StrEnum):
    """The fast tier's verdict for one task."""

    ALLOW = "allow"
    REMOVE = "remove"
    ESCALATE = "escalate"


class ThreadContext(BaseModel):
    """The page a discussion is attached to."""

    title: str | None = Field(default=None, max_length=2048)
    url: str | None = Field(default=None, max_length=2048)


class ModerationRequest(BaseModel):
    """One comment to moderate, with whatever context the host has."""

    comment_id: str = Field(min_length=1, max_length=128)
    community_id: str | None = Field(default=None, max_length=128)
    # Raw comment text; markdown is fine (it's normalized before scoring)
    text: str = Field(max_length=MAX_TEXT_CHARS)
    # The comment carries a GIF or image, which the text models can't judge
    has_media: bool = False
    parent_text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    thread: ThreadContext | None = None
    # Earlier comments in the thread, oldest first (used by the LLM tier only)
    prior_comments: list[str] = Field(default_factory=list, max_length=MAX_PRIOR_COMMENTS)
    # The community's reason keys. A decision's reason is always one of these when given; "other" otherwise.
    allowed_reasons: list[str] | None = None


class TaskScore(BaseModel):
    """The fast tier's view of one task (e.g. toxicity) for one comment."""

    task: str
    p_violation: float
    confidence: float
    context_sensitivity: float | None = None
    escalation_score: float
    route: Route
    # The settings this score was routed with, so a decision stays explainable after the config changes
    decision_threshold: float | None = None
    escalation_threshold: float | None = None
    context_weight: float | None = None  # set under confidence_plus_context


class LLMVerdict(BaseModel):
    """What the LLM tier said about one task, for an escalated comment."""

    task: str
    violates: bool
    p_violation: float | None = None
    agreement: float | None = None  # share of samples agreeing with `violates`
    reasoning: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None  # set when the call failed; the verdict is then ignored


class Decision(BaseModel):
    decision_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    comment_id: str
    action: Action
    # A community reason key for REMOVE and REVIEW, None for ALLOW
    reason: str | None = None
    decided_by: Tier
    # Shown to moderators: the LLM's reasoning or a summary of the scores
    explanation: str | None = None
    scores: list[TaskScore] = Field(default_factory=list)
    llm: list[LLMVerdict] = Field(default_factory=list)
    latency_ms: float = 0.0
    model_versions: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class BatchRequest(BaseModel):
    items: list[ModerationRequest] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    decisions: list[Decision]
