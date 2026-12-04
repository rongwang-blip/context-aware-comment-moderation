"""Prompts and output parsing for the LLM tier: the research decisions (decision log D13). Owner: Member A.

Both the live tier (tier.py) and the offline runs (run.py) use these two functions, so the experiments measure exactly
what the service does.
"""

from __future__ import annotations

from typing import Any, Literal

from modcascade.common.contract import ModerationRequest

# How much conversational context the model sees (RQ3). CCC has parents only; "thread" also uses the thread title
# and prior comments where a dataset has them.
Context = Literal["comment", "parent", "thread"]
CONTEXTS: tuple[Context, ...] = ("comment", "parent", "thread")


def build_messages(policy: str, request: ModerationRequest, context: Context) -> list[dict[str, str]]:
    """The chat messages for one comment, in the OpenAI format vLLM serves:
    [{"role": "system", "content": ...}, {"role": "user", "content": ...}].

    - policy: the policy text (the task's llm_policy file, e.g. llm/policies/toxicity.md).
    - request.text: the comment. Markdown is possible; the classifier normalizes it, the LLM can read it as is.
    - context: what else to include.
        "comment": the comment alone.
        "parent":  plus request.parent_text, if any.
        "thread":  plus request.thread.title and request.prior_comments (oldest first), if any.
    Never include gold labels or annotation scores (decision log D07, D13). The request doesn't carry them anyway.

    gpt-oss-safeguard takes the policy as the system message and the content to judge as the user message, and
    answers with its reasoning and a final label: say in the policy what the final answer must look like (e.g. a
    single 0 or 1), so parse_response can find it.
    """
    raise NotImplementedError("TODO (Member A): write the prompt; see the docstring")


def parse_response(body: dict[str, Any]) -> tuple[bool, float | None, str]:
    """(violates, p_violation, reasoning) from a /v1/chat/completions response body.

    - violates: the final label.
    - p_violation: the probability of a violation, from the log-probabilities of the label token in the final answer
      (not the reasoning). The request asks for logprobs (tier.py), so they're in
      body["choices"][0]["logprobs"]["content"]: one entry per output token, each with "token", "logprob" and
      "top_logprobs". Find the final answer's label token; p = exp(logprob of "1") / (exp(lp("0")) + exp(lp("1"))),
      using top_logprobs for whichever wasn't chosen. Return None if it can't be found: the router then can't tell
      unsure verdicts apart, so prefer to find it.
    - reasoning: what moderators should read in the review queue (the model's reasoning, trimmed).

    Raise ValueError if the output has no usable label: the router then treats the call as failed (human review).
    """
    raise NotImplementedError("TODO (Member A): parse the model's answer; see the docstring")
