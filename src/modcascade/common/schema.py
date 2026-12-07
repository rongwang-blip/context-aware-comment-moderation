"""Shared data contract between the classifier, LLM, routing and eval code.

Changing a field here changes the contract for both team members: agree first.
See the top-level README for field descriptions.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

# The checkout this package lives in (src/modcascade/common/ → repo root); MODCASCADE_ROOT overrides it, e.g. when
# the package is installed elsewhere and the data and results live in a project folder
REPO_ROOT = Path(os.environ.get("MODCASCADE_ROOT") or Path(__file__).resolve().parents[3])
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"

DATASETS = ("ccc", "ynacc")
# The names in data/splits/split_manifest.csv
SPLITS = ("train", "validation", "test")
CONDITIONS = {
    "ccc": ("comment", "parent"),
    "ynacc": ("comment", "headline", "thread"),
}

EXAMPLE_FIELDS = (
    "id",
    "text",
    "label",
    "parent_text",
    "headline",
    "prior_comments",
    "label_with_context",
    "label_without_context",
    "context_flip",
    "tox_frac_with_context",
    "tox_frac_without_context",
)
CLASSIFIER_PRED_FIELDS = (
    "id",
    "p_positive",
    "confidence",
    "context_sensitivity",
    "latency_ms",
)
LLM_PRED_FIELDS = (
    "id",
    "label",
    "p_positive",
    "agreement",
    "reasoning",
    "prompt_tokens",
    "completion_tokens",
    "latency_ms",
)


def processed_path(dataset: str, split: str) -> Path:
    return PROCESSED_DIR / dataset / f"{split}.jsonl"


def classifier_pred_path(dataset: str, split: str) -> Path:
    return RESULTS_DIR / "classifier" / f"{dataset}_{split}.jsonl"


def llm_pred_path(model: str, dataset: str, condition: str, split: str = "test", policy: str | None = None) -> Path:
    """results/llm/<model>@<policy>/<dataset>/<split>/<condition>.jsonl: one file per model, policy, split and context
    condition, so runs with different policy texts never mix."""
    run = f"{model}@{policy}" if policy else model
    return RESULTS_DIR / "llm" / run / dataset / split / f"{condition}.jsonl"


def llm_file_model(path: Path) -> str:
    """The run directory of an LLM prediction file: model@policy (see llm_pred_path)."""
    return path.parents[2].name


def llm_file_base_model(path: Path) -> str:
    """The model alone, without the policy tag: what prices are keyed by."""
    return llm_file_model(path).split("@", 1)[0]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict], fields: tuple[str, ...]) -> None:
    """Write rows, checking each has exactly the contract's fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = set(fields)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            if set(row) != expected:
                missing, extra = expected - set(row), set(row) - expected
                raise ValueError(f"{path}: row {row.get('id')!r} missing={missing} extra={extra}")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def by_id(rows: Iterable[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows}


def iter_examples(dataset: str, split: str) -> Iterator[dict]:
    yield from read_jsonl(processed_path(dataset, split))
