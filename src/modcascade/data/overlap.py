"""Which CCC comments a model trained on Civil Comments has already seen.

    python -m modcascade.data.overlap

CCC was sampled from Civil Comments (CC), and its without-context labels are CC's labels. A model fine-tuned on CC
(e.g. Detoxify's unbiased model, or anything trained on Jigsaw 2019) may have been trained on CCC's test comments
with their labels. This matches CCC's comments and parents against each CC split by normalized text (the same
normalization as data/split_data.py) and writes results/data/ccc_civil_comments_overlap.json.

Needs google/civil_comments as parquet in data/raw/civil_comments/ (train_0, train_1, validation_0, test_0), from
https://huggingface.co/api/datasets/google/civil_comments/parquet
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from modcascade.common import schema

CC_DIR = schema.REPO_ROOT / "data" / "raw" / "civil_comments"
CC_FILES = {"train": ["train_0", "train_1"], "validation": ["validation_0"], "test": ["test_0"]}
_SPACE = re.compile(r"\s+")


def normalize(text: str | None) -> str:
    """NFKC, case-folded, whitespace collapsed: as data/split_data.py groups comments."""
    return _SPACE.sub(" ", unicodedata.normalize("NFKC", text or "").casefold()).strip()


def load_civil_comments(directory: Path = CC_DIR) -> dict[str, dict[str, float]]:
    """CC split → {normalized text: toxicity}."""
    import pyarrow.parquet as pq

    splits: dict[str, dict[str, float]] = {}
    for split, names in CC_FILES.items():
        texts: dict[str, float] = {}
        for name in names:
            path = directory / f"{name}.parquet"
            if not path.is_file():
                raise SystemExit(f"{path} is missing: download it from {__doc__.split('from ')[-1].strip()}")
            table = pq.read_table(path, columns=["text", "toxicity"]).to_pydict()
            for text, toxicity in zip(table["text"], table["toxicity"], strict=True):
                texts[normalize(text)] = toxicity
        splits[split] = texts
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Check CCC's overlap with Civil Comments")
    parser.add_argument("--cc-dir", type=Path, default=CC_DIR)
    args = parser.parse_args()

    cc = load_civil_comments(args.cc_dir)
    report: dict = {"civil_comments_sizes": {split: len(texts) for split, texts in cc.items()}, "ccc": {}}
    for ccc_split in schema.SPLITS:
        examples = list(schema.iter_examples("ccc", ccc_split))
        row: dict = {"n": len(examples)}
        for cc_split, texts in cc.items():
            matched = [e for e in examples if normalize(e["text"]) in texts]
            parents = sum(normalize(e["parent_text"]) in texts for e in examples if e["parent_text"])
            row[f"in_cc_{cc_split}"] = len(matched)
            row[f"parents_in_cc_{cc_split}"] = int(parents)
            if matched:
                # Do CC's labels match CCC's without-context fractions? Then CC's label is this comment's OOC label.
                cc_tox = np.array([texts[normalize(e["text"])] for e in matched])
                ccc_oc = np.array([e["tox_frac_without_context"] for e in matched])
                row[f"label_match_cc_{cc_split}"] = round(float(np.mean(np.abs(cc_tox - ccc_oc) < 0.01)), 4)
        row["in_any_cc"] = sum(any(normalize(e["text"]) in t for t in cc.values()) for e in examples)
        report["ccc"][ccc_split] = row

    out = schema.RESULTS_DIR / "data" / "ccc_civil_comments_overlap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(out)


if __name__ == "__main__":
    main()
