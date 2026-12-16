"""Offline LLM runs for the experiments: every comment of a split, under one context condition (RQ1, RQ3).

    uv run python -m llm.run --condition parent --split test
    uv run python -m llm.run --condition comment --split test

Uses the live tier's code (tier.py, prompts.py) with the service config's [llm.options], so the experiments measure
what the service does. Writes results/llm/<model>/<dataset>/<split>/<condition>.jsonl, in modcascade.common.schema's
LLM_PRED_FIELDS, which `python -m modcascade.routing.sweep --llm <file>` and the frontier plots read.
Rerunning skips comments already in the file, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from modcascade.common import schema
from modcascade.common.settings import load_settings
from modcascade.service.replay import to_request

from llm.prompts import CONTEXTS
from llm.tier import create


RETRYABLE = {408, 429, 500, 502, 503, 504}


def describe(error: Exception) -> str:
    """The status and the provider's own message, for the log."""
    import httpx

    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.json().get("error", {})
            raw = (body.get("metadata") or {}).get("raw") or body.get("message") or ""
        except ValueError:
            raw = error.response.text
        return f"HTTP {error.response.status_code}: {str(raw)[:160]}"
    return f"{type(error).__name__}: {str(error)[:160]}"


def retry_delay(error: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying a throttled or failed call, or None when retrying can't help (e.g. the model
    gave no usable label: at temperature 0 it would answer the same). Honors the provider's Retry-After."""
    import httpx

    backoff = min(2.0 * 2**attempt, 120.0)
    if isinstance(error, httpx.HTTPStatusError):
        if error.response.status_code not in RETRYABLE:
            return None
        after = error.response.headers.get("Retry-After")
        if after is None:
            try:  # OpenRouter puts the upstream provider's wait in the error body
                after = error.response.json()["error"]["metadata"]["retry_after_seconds"]
            except (ValueError, KeyError, TypeError):
                after = None
        try:
            return min(float(after), 300.0) if after is not None else backoff
        except ValueError:
            return backoff
    if isinstance(error, (httpx.TimeoutException, httpx.TransportError, TimeoutError)):
        return backoff
    return None


class Pacer:
    """Spaces requests evenly to stay under a provider's requests-per-minute limit (e.g. OpenRouter limits new
    accounts to 20 a minute for some models). Bursting and backing off wastes far more time."""

    def __init__(self, rpm: float | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next_at = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval
        await asyncio.sleep(delay)


async def run(args: argparse.Namespace) -> Path:
    settings = load_settings(args.config)
    tier = create(settings, context=args.condition)
    if getattr(args, "provider", None):
        tier.params["provider"] = {**tier.params.get("provider", {}), "only": [args.provider]}
    if getattr(args, "reasoning", False):
        # The model thinks first, then answers 0 or 1; the answer token's probability comes after the reasoning
        tier.params["reasoning"] = {"enabled": True}
        tier.params["max_tokens"] = 4096
        tier.require_label_probabilities = False
    if getattr(args, "scale", None):
        tier.scale = args.scale
    retriever = None
    if getattr(args, "examples", 0):
        from llm.examples import Retriever

        retriever = Retriever(args.dataset)
    task = next(t for t in settings.tasks if t.name == args.task)
    if args.policy:
        task = task.model_copy(update={"llm_policy": Path(args.policy).resolve()})
    policy = Path(task.llm_policy).stem if getattr(task, "llm_policy", None) else None
    variant = "".join([
        f"+knn{args.examples}{'b' if args.balanced else ''}" if getattr(args, "examples", 0) else "",
        "+reasoning" if getattr(args, "reasoning", False) else "",
        f"+scale{args.scale}" if getattr(args, "scale", None) else "",
        f"+{args.tag}" if getattr(args, "tag", None) else "",
    ])
    policy = f"{policy}{variant}" if policy else variant.lstrip("+") or None
    model_name = tier.model.rsplit("/", 1)[-1]
    out = schema.llm_pred_path(model_name, args.dataset, args.condition, args.split, policy)
    print(f"policy: {policy}")
    out.parent.mkdir(parents=True, exist_ok=True)

    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    wanted = set(Path(args.ids).read_text().split()) if getattr(args, "ids", None) else None
    examples = [e for e in schema.iter_examples(args.dataset, args.split)
                if e["id"] not in done and (wanted is None or e["id"] in wanted)][: args.limit]
    print(f"{len(examples)} comments to judge ({len(done)} already in {out})")
    if not examples:
        await tier.aclose()
        return out

    slots = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    failed: list[str] = []
    pace = Pacer(getattr(args, "rpm", None))

    async def one(example: dict, f) -> None:
        async with slots:
            for attempt in range(args.retries + 1):
                await pace.wait()
                start = time.perf_counter()
                try:
                    shots = retriever.nearest(example, args.examples, args.balanced) if retriever else ()
                    v = await (tier.judge(to_request(example), task, shots) if shots else tier.judge(to_request(example), task))
                    break
                except Exception as error:  # noqa: BLE001 -- retried if it can help, else recorded and skipped
                    delay = retry_delay(error, attempt) if attempt < args.retries else None
                    if delay is None:
                        print(f"  {example['id']}: {str(error)[:160]!r}")
                        failed.append(example["id"])
                        return
                    print(f"  {example['id']}: {describe(error)}, retrying in {delay:.0f}s")
                    await asyncio.sleep(delay)
            row = {
                "id": example["id"],
                "label": int(v.violates),
                "p_positive": v.p_violation,
                "agreement": v.agreement,
                "reasoning": v.reasoning,
                "prompt_tokens": v.prompt_tokens,
                "completion_tokens": v.completion_tokens,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            }
            assert set(row) == set(schema.LLM_PRED_FIELDS)
            async with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

    try:
        with out.open("a", encoding="utf-8") as f:
            await asyncio.gather(*(one(e, f) for e in examples))
    finally:
        await tier.aclose()
    print(f"judged {len(examples) - len(failed)}, failed {len(failed)}" + (" (rerun the same command to retry them)" if failed else ""))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LLM tier over a dataset split")
    parser.add_argument("--config", default=str(schema.REPO_ROOT / "config" / "moderation.toml"))
    parser.add_argument("--condition", choices=CONTEXTS, required=True)
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="test", choices=schema.SPLITS)
    parser.add_argument("--task", default="toxicity")
    parser.add_argument("--concurrency", type=int, default=16, help="requests in flight; vLLM batches them")
    parser.add_argument("--limit", type=int, help="only this many comments (to try a prompt)")
    parser.add_argument("--retries", type=int, default=5, help="retries per comment on rate limits, timeouts and 5xx")
    parser.add_argument("--rpm", type=float, help="at most this many requests per minute (e.g. 19 for a 20/min limit)")
    parser.add_argument("--policy", help="policy text to use instead of the config's llm_policy (results are tagged by it)")
    parser.add_argument("--examples", type=int, default=0, help="show the k most similar training comments first (few-shot)")
    parser.add_argument("--balanced", action="store_true", help="take half the examples from each class")
    parser.add_argument("--reasoning", action="store_true", help="let the model reason before answering")
    parser.add_argument("--provider", help="OpenRouter provider to use instead of the config's")
    parser.add_argument("--ids", help="file of comment ids: judge only these (e.g. a tuning subset)")
    parser.add_argument("--tag", help="extra tag for the results directory")
    parser.add_argument("--scale", type=int, help="ask for a 0..SCALE toxicity rating instead of 0/1 (the policy must say so)")
    args = parser.parse_args()
    print(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
