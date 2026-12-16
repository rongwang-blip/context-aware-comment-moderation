"""Prompt construction and response parsing for the LLM tier."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from modcascade.common.contract import ModerationRequest

Context = Literal["comment", "parent", "thread"]
CONTEXTS: tuple[Context, ...] = ("comment", "parent", "thread")


def user_content(text: str, parent_text: str | None, context: Context) -> str:
    user_prompt = f"Target comment: {text}"
    if context == "parent" and parent_text is not None:
        user_prompt = f"Parent comment: {parent_text}\n" + user_prompt
    return user_prompt


def example_answer(example: dict, scale: int = 1) -> str:
    """What the assistant answered for a few-shot example: the label, or on a 0..scale rating, the annotators' toxic
    share scaled (so the LLM sees how many annotators found a comment toxic, not just the majority)."""
    if scale == 1:
        return str(int(example["label"]))
    share = example.get("share")
    return str(round(scale * share)) if share is not None else str(scale * int(example["label"]))


def parse_rating(body: dict[str, Any], scale: int) -> tuple[bool, float | None, str]:
    """A 0..scale rating (scale <= 9, one digit): p = expected rating / scale from the digits' top log-probabilities,
    so it's graded even when the top digit is 0; violates when p >= 0.5."""
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    raw = (message.get("content") or "").strip()
    if not (len(raw) == 1 and raw.isdigit() and int(raw) <= scale):
        raise ValueError("Invalid rating output.")
    probability = int(raw) / scale
    for entry in (choice.get("logprobs") or {}).get("content") or []:
        if entry.get("token", "").strip() != raw:
            continue
        cands = {item["token"].strip(): item["logprob"] for item in entry.get("top_logprobs", []) if "token" in item}
        cands[raw] = entry.get("logprob")
        digits = {int(t): lp for t, lp in cands.items() if t.isdigit() and len(t) == 1 and int(t) <= scale
                  and isinstance(lp, (int, float)) and math.isfinite(lp)}
        m = max(digits.values())
        weights = {d: math.exp(lp - m) for d, lp in digits.items()}
        probability = sum(d * w for d, w in weights.items()) / sum(weights.values()) / scale
        break
    reasoning = message.get("reasoning") if isinstance(message.get("reasoning"), str) else ""
    return probability >= 0.5, probability, reasoning


def build_messages(
    policy: str,
    request: ModerationRequest,
    context: Context,
    examples: Sequence[dict] = (),
    scale: int = 1,
) -> list[dict[str, str]]:
    """Construct messages using the supplied policy, optionally after labelled examples (few-shot): each a dict with
    text, parent_text and label, shown as earlier turns in the same format as the target, answered 0 or 1."""

    if context not in CONTEXTS:
        raise ValueError(f"Unsupported context: {context}")

    if context == "thread":
        raise ValueError("Thread context is not implemented yet.")

    messages = [{"role": "system", "content": policy}]
    for example in examples:
        messages.append({"role": "user", "content": user_content(example["text"], example.get("parent_text"), context)})
        messages.append({"role": "assistant", "content": example_answer(example, scale)})
    messages.append({"role": "user", "content": user_content(request.text, request.parent_text, context)})
    return messages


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
