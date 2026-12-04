"""Stream comments from a dataset split through a running moderation service, e.g. to fill the moderator UI for a demo.

    modcascade replay --n 100       # or: python -m modcascade.service.replay --url http://localhost:8000 --n 100

The UI's "Load demo comments" button does the same inside the service (service.demo_replay = true).

Sends each comment with its parent, a few at a time. Gold labels are never sent: the service sees what a live site
would.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
from collections import Counter

import httpx

from modcascade.common import schema
from modcascade.common.contract import ModerationRequest


def demo_examples(dataset: str = "ccc", split: str = "validation", n: int = 100, seed: int | None = None) -> list[dict]:
    """`n` comments from a processed split, shuffled. Raises FileNotFoundError if the split hasn't been prepared."""
    path = schema.processed_path(dataset, split)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `modcascade setup` (or python -m modcascade.data.ccc)")
    examples = list(schema.iter_examples(dataset, split))
    random.Random(seed).shuffle(examples)
    return examples[:n]


def to_request(example: dict) -> ModerationRequest:
    """What a live site would send: the comment and its context, never the gold labels."""
    return ModerationRequest(
        comment_id=str(example["id"]),
        text=example["text"],
        parent_text=example.get("parent_text"),
        prior_comments=example.get("prior_comments") or [],
    )


async def replay(url: str, api_key: str | None, examples: list[dict], batch: int, delay: float) -> Counter:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    actions: Counter = Counter()
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=60) as client:
        for start in range(0, len(examples), batch):
            items = [to_request(e).model_dump(mode="json") for e in examples[start : start + batch]]
            response = await client.post("/v1/moderate/batch", json={"items": items})
            response.raise_for_status()
            actions.update(d["action"] for d in response.json()["decisions"])
            await asyncio.sleep(delay)
    return actions


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay dataset comments through the moderation service")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--api-key", default=os.environ.get("MODERATION_API_KEY"))
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="validation", choices=schema.SPLITS)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between batches, so the UI fills live")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    examples = demo_examples(args.dataset, args.split, args.n, args.seed)
    actions = asyncio.run(replay(args.url, args.api_key, examples, args.batch, args.delay))
    print(dict(actions))


if __name__ == "__main__":
    main()
