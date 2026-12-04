"""Stream comments from a dataset split through a running moderation service, e.g. to fill the moderator UI for a demo.

    python -m modcascade.service.replay --url http://localhost:8000 --split validation --n 100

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


async def replay(url: str, api_key: str | None, examples: list[dict], batch: int, delay: float) -> Counter:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    actions: Counter = Counter()
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=60) as client:
        for start in range(0, len(examples), batch):
            items = [
                {"comment_id": f"{e['id']}", "text": e["text"], "parent_text": e.get("parent_text"),
                 "prior_comments": e.get("prior_comments") or []}
                for e in examples[start : start + batch]
            ]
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

    examples = list(schema.iter_examples(args.dataset, args.split))
    random.Random(args.seed).shuffle(examples)
    actions = asyncio.run(replay(args.url, args.api_key, examples[: args.n], args.batch, args.delay))
    print(dict(actions))


if __name__ == "__main__":
    main()
