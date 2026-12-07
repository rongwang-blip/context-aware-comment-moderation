"""What the UI's Experiments page shows: the offline LLM runs (progress and LLM-only scores against the gold labels as
each file fills in) and the result figures. Read-only: it scans results/, and never calls a model."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from modcascade.common import schema
from modcascade.eval.metrics import f1, macro_f1

RUNNING_WITHIN_S = 90  # a run file written to this recently counts as running


@lru_cache(maxsize=16)
def _gold(dataset: str, split: str, mtime: float) -> tuple[dict[str, int], dict[str, bool]]:
    """Gold labels and context flips by comment id (cached until the processed file changes)."""
    labels, flips = {}, {}
    for e in schema.iter_examples(dataset, split):
        labels[e["id"]], flips[e["id"]] = int(e["label"]), bool(e.get("context_flip"))
    return labels, flips


def gold(dataset: str, split: str) -> tuple[dict[str, int], dict[str, bool]] | None:
    path = schema.processed_path(dataset, split)
    return _gold(dataset, split, path.stat().st_mtime) if path.is_file() else None


def run_summary(path: Path, results_dir: Path) -> dict | None:
    """One LLM run file (results/llm/<model>/<dataset>/<split>/<condition>.jsonl), scored on what's done so far."""
    try:
        model, dataset, split = path.relative_to(results_dir / "llm").parts[:3]
    except ValueError:
        return None
    if split not in schema.SPLITS:
        return None
    labels = gold(dataset, split)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line being written right now
    age = time.time() - path.stat().st_mtime
    summary = {
        "model": model, "dataset": dataset, "split": split, "condition": path.stem,
        "done": len(rows), "total": len(labels[0]) if labels else None,
        "running": age < RUNNING_WITHIN_S, "updated_seconds_ago": round(age),
    }
    if not rows or labels is None:
        return summary
    gold_labels, flips = labels
    rows = [r for r in rows if r["id"] in gold_labels]
    y = np.array([gold_labels[r["id"]] for r in rows])
    pred = np.array([int(r["label"]) for r in rows])
    flip = np.array([flips[r["id"]] for r in rows])
    summary.update({
        "macro_f1": macro_f1(y, pred),
        "toxic_f1": f1(y, pred),
        "accuracy": float((y == pred).mean()),
        "toxic_seen": int(y.sum()),
        "toxic_recall": float(pred[y == 1].mean()) if y.any() else None,
        "false_positives": int(((pred == 1) & (y == 0)).sum()),
        "flip_macro_f1": macro_f1(y[flip], pred[flip]) if flip.any() else None,
        "p_missing": sum(r.get("p_positive") is None for r in rows),
        "tokens_per_comment": float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in rows])),
        "latency_ms_median": float(np.median([r["latency_ms"] for r in rows])),
    })
    return summary


def experiments_view(results_dir: Path | None = None) -> dict:
    results_dir = results_dir or schema.RESULTS_DIR
    runs = []
    for path in sorted((results_dir / "llm").glob("*/*/*/*.jsonl")):
        summary = run_summary(path, results_dir)
        if summary:
            runs.append(summary)
    figures = [
        {"name": p.stem, "file": p.name, "updated": p.stat().st_mtime}
        for p in sorted((results_dir / "figures").glob("*.png"), key=lambda p: -p.stat().st_mtime)
    ]
    return {"llm_runs": runs, "figures": figures}
