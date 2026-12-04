"""Write the fast tier's predictions for the offline experiments (routing sweep, frontier plots).

    python -m modcascade.classifier.predict --model models/toxicity --context-model models/context_sensitivity \
        --dataset ccc --splits validation test

Writes results/classifier/{dataset}_{split}.jsonl in common/schema.py's CLASSIFIER_PRED_FIELDS.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from modcascade.classifier.model import Scorer
from modcascade.common import schema
from modcascade.routing.policies import confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Write fast-tier predictions")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--context-model", type=Path)
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--splits", nargs="+", default=["validation", "test"], choices=schema.SPLITS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    scorer = Scorer(args.model, args.device, args.batch_size)
    context = Scorer(args.context_model, args.device, args.batch_size) if args.context_model else None
    for split in args.splits:
        examples = list(schema.iter_examples(args.dataset, split))
        texts = [e["text"] for e in examples]
        parents = [e.get("parent_text") for e in examples]

        start = time.perf_counter()
        p = scorer.score(texts)
        elapsed = time.perf_counter() - start
        sensitivity = np.full(len(examples), np.nan)
        if context:
            has_parent = [i for i, parent in enumerate(parents) if parent]
            sensitivity[has_parent] = context.score([texts[i] for i in has_parent], [parents[i] for i in has_parent])

        latency_ms = elapsed * 1000 / max(1, len(examples))  # amortized over batches
        rows = (
            {
                "id": e["id"],
                "p_positive": round(float(p[i]), 6),
                "confidence": round(float(confidence(p[i])), 6),
                "context_sensitivity": None if np.isnan(sensitivity[i]) else round(float(sensitivity[i]), 6),
                "latency_ms": round(latency_ms, 4),
            }
            for i, e in enumerate(examples)
        )
        path = schema.classifier_pred_path(args.dataset, split)
        schema.write_jsonl(path, rows, schema.CLASSIFIER_PRED_FIELDS)
        print(f"{path}: {len(examples)} comments, {len(examples) / elapsed:.0f} comments/s")


if __name__ == "__main__":
    main()
