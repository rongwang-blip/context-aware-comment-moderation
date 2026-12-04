"""Civil Comments in Context (Xenos et al., 2021) → data/processed/ccc/{train,validation,test}.jsonl.

    python -m modcascade.data.ccc

Follows the team's frozen data decisions (decision log D04–D10) rather than making its own:
  - the split is data/splits/split_manifest.csv (grouped, jointly stratified, seed 42; data/split_data.py);
  - comments with a 50/50 without-context vote are excluded (D04): exactly the ids missing from the manifest;
  - labels are strict majorities, toxic when more than half the annotators said so (D05);
  - `label` is the with-context label, the moderation reference (D06).
This only converts that split to the schema the classifier, routing and LLM code read (modcascade.common.schema), and
checks the result against the split's recorded counts.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

from modcascade.common import schema

URL = "https://raw.githubusercontent.com/ipavlopoulos/context_toxicity/master/data/CCC.csv"
RAW = schema.REPO_ROOT / "data" / "raw" / "CCC.csv"
MANIFEST = schema.REPO_ROOT / "data" / "splits" / "split_manifest.csv"
# Comments and with-context toxic comments per split, from the verified split (decision log D10)
EXPECTED = {"train": (5584, 63), "validation": (1950, 22), "test": (2216, 25)}


def download(path: Path = RAW) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}", file=sys.stderr)
        urllib.request.urlretrieve(URL, path)
    return path


def _fraction(codes: str) -> float:
    votes = ast.literal_eval(codes)
    if not votes:
        raise ValueError("A comment with no votes")
    return float(np.mean(votes))


def to_example(row: dict) -> dict:
    with_context = _fraction(row["tox_codes_ic"])
    without_context = _fraction(row["tox_codes_oc"])
    if without_context == 0.5:
        raise ValueError(f"Comment {row['id']} has a tied vote, which the split excludes (D04)")
    label_ic = int(with_context > 0.5)
    label_oc = int(without_context > 0.5)
    return {
        "id": row["id"],
        "text": row["text"],
        "label": label_ic,
        "parent_text": row["parent"] or None,
        "headline": None,
        "prior_comments": [],
        "label_with_context": label_ic,
        "label_without_context": label_oc,
        "context_flip": label_ic != label_oc,
        "tox_frac_with_context": round(with_context, 4),
        "tox_frac_without_context": round(without_context, 4),
    }


def read_manifest(path: Path = MANIFEST) -> dict[str, str]:
    """Comment id → split."""
    if not path.is_file():
        raise SystemExit(f"{path} is missing: it comes from data/split_data.py and is committed with the repo")
    with open(path, encoding="utf-8", newline="") as f:
        manifest = {row["id"]: row["split"] for row in csv.DictReader(f)}
    unknown = set(manifest.values()) - set(schema.SPLITS)
    if unknown:
        raise SystemExit(f"Unknown split names in {path}: {unknown}")
    return manifest


def build(rows: list[dict], manifest: dict[str, str]) -> dict[str, list[dict]]:
    by_id = {row["id"]: row for row in rows}
    missing = [i for i in manifest if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} manifest ids aren't in the raw CSV, e.g. {missing[:3]}")
    splits: dict[str, list[dict]] = {name: [] for name in schema.SPLITS}
    for comment_id, split in manifest.items():
        splits[split].append(to_example(by_id[comment_id]))
    for items in splits.values():
        items.sort(key=lambda e: int(e["id"]))
    return splits


def check(splits: dict[str, list[dict]]) -> None:
    for name, (n, toxic) in EXPECTED.items():
        got = (len(splits[name]), sum(e["label"] for e in splits[name]))
        if got != (n, toxic):
            raise SystemExit(f"{name}: {got[0]} comments, {got[1]} toxic; the frozen split has {n} and {toxic}")


def prepare(raw: Path = RAW, manifest: Path = MANIFEST) -> dict:
    """Downloads CCC if needed and writes the processed splits; returns their stats."""
    path = download(raw)
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    splits = build(rows, read_manifest(manifest))
    check(splits)

    stats = {
        "source": URL,
        "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "splits": {},
    }
    for name, items in splits.items():
        schema.write_jsonl(schema.processed_path("ccc", name), items, schema.EXAMPLE_FIELDS)
        stats["splits"][name] = {
            "n": len(items),
            "toxic": sum(e["label"] for e in items),
            "context_flip": sum(e["context_flip"] for e in items),
        }
    (schema.PROCESSED_DIR / "ccc" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw, args.manifest)["splits"], indent=2))


if __name__ == "__main__":
    main()
