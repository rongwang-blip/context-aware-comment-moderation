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


async def run(args: argparse.Namespace) -> Path:
    settings = load_settings(args.config)
    tier = create(settings, context=args.condition)
    task = next(t for t in settings.tasks if t.name == args.task)
    model_name = tier.model.rsplit("/", 1)[-1]
    out = schema.llm_pred_path(model_name, args.dataset, args.condition, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    examples = [e for e in schema.iter_examples(args.dataset, args.split) if e["id"] not in done][: args.limit]
    print(f"{len(examples)} comments to judge ({len(done)} already in {out})")
    if not examples:
        await tier.aclose()
        return out

    slots = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()

    async def one(example: dict, f) -> None:
        async with slots:
            start = time.perf_counter()
            try:
                v = await tier.judge(to_request(example), task)
            except Exception as error:  # noqa: BLE001 -- recorded and skipped; a rerun retries it
                print(f"  {example['id']}: {error!r}")
                return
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
    args = parser.parse_args()
    print(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
