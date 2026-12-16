"""The live LLM tier: judges escalated comments with a policy-following LLM served by vLLM's OpenAI-compatible API.

The service loads it from the config:

    [llm]
    enabled = true
    factory = "llm.tier:create"

    [llm.options]
    base_url = "http://localhost:8001/v1"   # the vLLM server (llm/serve.sh, maybe through an SSH tunnel)
    model = "openai/gpt-oss-safeguard-20b"
    context = "parent"                      # comment | parent | thread (RQ3)

The interface it implements is modcascade.routing.llm_tier.LLMTier. The prompt and the parsing are in prompts.py.
Check it with `modcascade llm-check`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from modcascade.common.contract import LLMVerdict, ModerationRequest
from modcascade.common.settings import Settings, TaskSpec

from llm.prompts import CONTEXTS, Context, build_messages, parse_rating, parse_response


@lru_cache(maxsize=16)
def load_policy(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


class VLLMTier:
    def __init__(
        self,
        base_url: str,
        model: str,
        context: Context = "parent",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_logprobs: int = 5,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        extra_body: dict[str, Any] | None = None,
        require_label_probabilities: bool = False,
        scale: int = 1,
    ):
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
        self.model = model
        self.require_label_probabilities = require_label_probabilities
        self.scale = scale  # 1: answer 0/1; e.g. 9: rate 0-9 (prompts.parse_rating)
        self.context = context
        self.params = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            **(extra_body or {}),  # anything else vLLM accepts, e.g. {"reasoning_effort": "low"}
        }
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout_s)

    async def judge(self, request: ModerationRequest, task: TaskSpec, examples: tuple[dict, ...] = ()) -> LLMVerdict:
        if task.llm_policy is None:
            raise ValueError(f"Task {task.name!r} has no llm_policy file in the config")
        policy = load_policy(str(task.llm_policy))
        if examples or self.scale != 1:
            messages = build_messages(policy, request, self.context, examples, self.scale)
        else:
            messages = build_messages(policy, request, self.context)
        response = await self.http.post("/chat/completions", json={"model": self.model, "messages": messages, **self.params})
        response.raise_for_status()
        body = response.json()
        violates, p_violation, reasoning = parse_response(body) if self.scale == 1 else parse_rating(body, self.scale)
        if self.require_label_probabilities and p_violation is None:
            raise ValueError("LLM label probabilities unavailable")
        usage = body.get("usage") or {}
        return LLMVerdict(
            task=task.name,
            violates=violates,
            p_violation=p_violation,
            reasoning=reasoning,
            model=self.model,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    async def aclose(self) -> None:
        await self.http.aclose()


def create(settings: Settings, **overrides: Any) -> VLLMTier:
    """The factory the service calls with its settings ([llm.options] → settings.llm.options)."""
    options = {**settings.llm.options, **overrides}
    return VLLMTier(
        base_url=options.get("base_url", "http://localhost:8001/v1"),
        model=options.get("model", "openai/gpt-oss-safeguard-20b"),
        context=options.get("context", "parent"),
        temperature=float(options.get("temperature", 0.0)),
        max_tokens=int(options.get("max_tokens", 1024)),
        top_logprobs=int(options.get("top_logprobs", 5)),
        api_key=os.environ.get(options["api_key_env"]) if options.get("api_key_env") else None,
        timeout_s=settings.llm.timeout_s,
        extra_body=options.get("extra_body"),
        require_label_probabilities=options.get(
            "require_label_probabilities", False
        ),
        scale=int(options.get("scale", 1)),
    )
