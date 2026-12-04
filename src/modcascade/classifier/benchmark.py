"""Fast-tier throughput, for the accuracy-cost frontier (RQ1).

    python -m modcascade.classifier.benchmark --model models/toxicity --dataset ccc --batch-sizes 1 16 64

Writes results/benchmarks/fast_tier_{task}.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from modcascade.classifier.model import Scorer
from modcascade.common import schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure fast-tier throughput")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="test", choices=schema.SPLITS)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--n", type=int, default=1000, help="comments per measurement")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    examples = list(schema.iter_examples(args.dataset, args.split))
    texts = [e["text"] for e in examples]
    texts = (texts * (args.n // max(1, len(texts)) + 1))[: args.n]
    parents = [e.get("parent_text") for e in examples]
    parents = (parents * (args.n // max(1, len(parents)) + 1))[: args.n]

    scorer = Scorer(args.model, args.device)
    device = str(scorer.device)
    result = {
        "model": scorer.version,
        "device": torch.cuda.get_device_name(scorer.device) if scorer.device.type == "cuda" else platform.processor(),
        "n": len(texts),
        "runs": [],
    }
    for batch_size in args.batch_sizes:
        scorer.batch_size = batch_size
        scorer.score(texts[: batch_size * 2], parents[: batch_size * 2])  # warm-up
        if scorer.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        scorer.score(texts, parents)
        if scorer.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        run = {"batch_size": batch_size, "comments_per_s": len(texts) / elapsed, "ms_per_comment": elapsed * 1000 / len(texts)}
        result["runs"].append(run)
        print(f"{device} batch={batch_size}: {run['comments_per_s']:.1f} comments/s")

    out = schema.RESULTS_DIR / "benchmarks" / f"fast_tier_{scorer.card.task}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
