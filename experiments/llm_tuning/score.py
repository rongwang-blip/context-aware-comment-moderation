"""Score every LLM variant on the training tuning set, reweighted to estimate macro-F1 on the full train split.

    python experiments/llm_tuning/score.py

Reads toxic-bert's train predictions (results/classifier/ccc_train.jsonl), every LLM run on the train split
(results/llm/*/ccc/train/*.jsonl, from `llm.run --split train --ids experiments/llm_tuning/tuning_train_ids.txt`)
and the moderation-tuned models (results/llm_tuning/*.jsonl, from moderation_models.py).
"""
import collections
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from modcascade.common import schema

R = schema.RESULTS_DIR
IDS = (Path(__file__).parent / "tuning_train_ids.txt").read_text().split()
EXAMPLES = {e["id"]: e for e in schema.iter_examples("ccc", "train")}
Y = np.array([EXAMPLES[i]["label"] for i in IDS])
NEG_WEIGHT = 5521 / 437  # the 437 sampled non-toxic comments stand for all 5,521
W = np.where(Y == 1, 1.0, NEG_WEIGHT)


def weighted_macro_f1(y, pred, w):
    scores = []
    for c in (1, 0):
        tp = (w * ((pred == c) & (y == c))).sum()
        fp = (w * ((pred == c) & (y != c))).sum()
        fn = (w * ((pred != c) & (y == c))).sum()
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(scores))


def report(name, label, p=None, mask=None):
    mask = np.ones(len(IDS), bool) if mask is None else mask
    y, w, label = Y[mask], W[mask], label[mask]
    line = (f"{name:60s} n={mask.sum():3d}  macro-F1 {weighted_macro_f1(y, label, w):.3f}"
            f"  TP {int(((label == 1) & (y == 1)).sum()):2d}/{int(y.sum())}"
            f"  FP(weighted) {((label == 1) & (y == 0)).sum() * NEG_WEIGHT:5.0f}")
    if p is not None:
        p = p[mask]
        ok = ~np.isnan(p)
        line += f"  AUC {roc_auc_score(y[ok], p[ok], sample_weight=w[ok]):.3f}"
    print(line)


def rows(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


bert = rows(R / "classifier/ccc_train.jsonl")
p = np.array([bert[i]["p_positive"] for i in IDS])
report("toxic-bert", (p >= 0.5).astype(int), p)

for path in sorted(R.glob("llm/*/ccc/train/*.jsonl")):
    run = rows(path)
    mask = np.array([i in run for i in IDS])
    label = np.array([run[i]["label"] if i in run else 0 for i in IDS])
    p = np.array([run[i]["p_positive"] if i in run and run[i]["p_positive"] is not None else np.nan
                  for i in IDS], float)
    tokens = np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in run.values()])
    report(f"{path.parent.parent.parent.name} {path.stem} ({tokens:.0f} tok)", label, p, mask)

for path in sorted(R.glob("llm_tuning/*.jsonl")):
    run = rows(path)
    report(path.stem, np.array([run[i]["label"] for i in IDS]))
    if "llama-guard" in path.stem:
        flagged = collections.Counter(r["raw"].strip().split("\n")[-1] for r in run.values() if r["label"] == 1)
        print("    hazard categories flagged:", flagged.most_common(8))
