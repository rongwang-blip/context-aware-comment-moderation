"""The offline LLM runner: retries on rate limits, skips what retrying can't fix, and resumes."""

import argparse
import asyncio
import json

import httpx
import pytest

import llm.run as run_module
from llm.run import retry_delay
from modcascade.common import schema
from modcascade.common.contract import LLMVerdict

REQ = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


def http_error(status, headers=None, body=None):
    return httpx.HTTPStatusError("e", request=REQ, response=httpx.Response(status, headers=headers or {}, json=body, request=REQ))


def test_retry_delay():
    assert retry_delay(http_error(429, {"Retry-After": "7"}), 0) == 7
    assert retry_delay(http_error(429, body={"error": {"metadata": {"retry_after_seconds": 180}}}), 0) == 180
    assert retry_delay(http_error(503), 2) == 8
    assert retry_delay(httpx.ReadTimeout("t", request=REQ), 1) == 4
    assert retry_delay(http_error(400), 0) is None and retry_delay(http_error(401), 0) is None
    assert retry_delay(ValueError("Invalid binary classification output."), 0) is None


class FlakyTier:
    """Rate-limited once per comment, then answers; comment "3" gives an unusable answer."""

    model = "vendor/flaky-model"

    def __init__(self):
        self.calls = {}

    async def judge(self, request, task):
        self.calls[request.comment_id] = self.calls.get(request.comment_id, 0) + 1
        if request.comment_id == "3":
            raise ValueError("Invalid binary classification output.")
        if self.calls[request.comment_id] == 1:
            raise http_error(429, {"Retry-After": "0"})
        return LLMVerdict(task=task.name, violates=True, p_violation=0.9, model=self.model, prompt_tokens=90, completion_tokens=1)

    async def aclose(self):
        pass


def test_run_retries_skips_and_resumes(tmp_path, monkeypatch):
    tier = FlakyTier()
    examples = [{"id": str(i), "text": f"comment {i}", "parent_text": None, "label": 0} for i in range(5)]
    monkeypatch.setattr(schema, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(schema, "iter_examples", lambda dataset, split: iter(examples))
    monkeypatch.setattr(run_module, "create", lambda settings, context: tier)
    monkeypatch.setattr(run_module, "load_settings", lambda path: argparse.Namespace(
        tasks=[argparse.Namespace(name="toxicity")]))
    args = argparse.Namespace(config="x", condition="parent", dataset="ccc", split="validation", task="toxicity",
                              concurrency=2, limit=None, retries=2, policy=None, rpm=None)

    out = asyncio.run(run_module.run(args))
    assert out == tmp_path / "llm" / "flaky-model" / "ccc" / "validation" / "parent.jsonl"
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["0", "1", "2", "4"]  # "3" can't be fixed by retrying: skipped
    assert tier.calls["0"] == 2 and tier.calls["3"] == 1  # one rate limit then success; no retry on bad output
    assert set(rows[0]) == set(schema.LLM_PRED_FIELDS)

    asyncio.run(run_module.run(args))  # rerun: only the missing comment is tried again
    assert tier.calls["0"] == 2 and tier.calls["3"] == 2


def test_pacer_spaces_requests():
    import time

    from llm.run import Pacer

    async def go():
        pacer = Pacer(rpm=600)  # one every 0.1 s
        start = time.monotonic()
        await asyncio.gather(*(pacer.wait() for _ in range(5)))
        return time.monotonic() - start

    assert 0.38 < asyncio.run(go()) < 1.0
    assert asyncio.run(_no_limit()) < 0.05


async def _no_limit():
    import time

    from llm.run import Pacer

    pacer, start = Pacer(None), time.monotonic()
    await asyncio.gather(*(pacer.wait() for _ in range(50)))
    return time.monotonic() - start
