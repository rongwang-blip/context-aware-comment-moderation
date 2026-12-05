"""Prompt construction and response parsing for the LLM tier."""

from __future__ import annotations

import math
from typing import Any, Literal

from modcascade.common.contract import ModerationRequest

Context = Literal["comment", "parent", "thread"]
CONTEXTS: tuple[Context, ...] = ("comment", "parent", "thread")


def build_messages(
    policy: str,
    request: ModerationRequest,
    context: Context,
) -> list[dict[str, str]]:
    """Construct messages using the supplied frozen policy."""

    if context not in CONTEXTS:
        raise ValueError(f"Unsupported context: {context}")

    if context == "thread":
        raise ValueError("Thread context is not implemented yet.")

    user_prompt = f"Target comment: {request.text}"

    if context == "parent" and request.parent_text is not None:
        user_prompt = (
            f"Parent comment: {request.parent_text}\n"
            + user_prompt
        )

    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": user_prompt},
    ]


def parse_response(
    body: dict[str, Any],
) -> tuple[bool, float | None, str]:
    """Extract the binary label and normalized label probability."""

    choices = body.get("choices") or []

    if not choices:
        raise ValueError("No choices returned by the LLM.")

    choice = choices[0]
    message = choice.get("message") or {}
    raw = message.get("content")

    if not isinstance(raw, str):
        raise ValueError("Missing classification output.")

    label = raw.strip()

    if label not in ("0", "1"):
        raise ValueError("Invalid binary classification output.")

    violates = label == "1"
    probability = None

    tokens = (
        (choice.get("logprobs") or {}).get("content") or []
    )

    for entry in tokens:

        if entry.get("token") != label:
            continue

        candidates = {
            item["token"]: item["logprob"]
            for item in entry.get("top_logprobs", [])
            if "token" in item and "logprob" in item
        }

        candidates[label] = entry.get("logprob")

        l0 = candidates.get("0")
        l1 = candidates.get("1")

        if not isinstance(l0, (int, float)):
            continue

        if not isinstance(l1, (int, float)):
            continue

        if not math.isfinite(l0) or not math.isfinite(l1):
            continue

        m = max(l0, l1)

        p0 = math.exp(l0 - m)
        p1 = math.exp(l1 - m)

        probability = p1 / (p0 + p1)
        break

    reasoning = message.get("reasoning")

    if not isinstance(reasoning, str):
        reasoning = ""

    return violates, probability, reasoning
