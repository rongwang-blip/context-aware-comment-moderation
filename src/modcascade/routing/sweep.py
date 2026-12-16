"""RQ2: at equal escalation budgets, which routing policy sends more of the classifier's context-dependent errors to
the LLM?

    python -m modcascade.routing.sweep --dataset ccc
    python -m modcascade.routing.sweep --dataset ccc --llm results/llm/gpt-oss-safeguard-20b/ccc/test/parent.jsonl

Reads results/classifier/{dataset}_{dev,test}.jsonl (modcascade.classifier.predict) and, if given, an LLM prediction file. The
context weight is tuned on dev and everything is reported on test. Uses modcascade.routing.policies, the same code the service
routes with. Writes results/routing/{dataset}_sweep.jsonl and prints the config lines for a chosen budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modcascade.common import schema
from modcascade.eval.metrics import captured, macro_f1
from modcascade.routing.policies import ConfidenceOnly, ConfidencePlusContext, EscalationPolicy, threshold_for_budget, top_k_mask

BUDGETS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)
ALLOW_MISSING = 10  # escalated comments an LLM run may have left unanswered (e.g. no label probabilities)
WEIGHTS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0)


class Split:
    """A split's gold labels and fast-tier predictions, aligned by id."""

    def __init__(self, dataset: str, split: str, decision_threshold: float):
        examples = list(schema.iter_examples(dataset, split))
        preds = schema.by_id(schema.read_jsonl(schema.classifier_pred_path(dataset, split)))
        missing = [e["id"] for e in examples if e["id"] not in preds]
        if missing:
            raise SystemExit(f"{len(missing)} {split} comments have no classifier prediction, e.g. {missing[:3]}")
        self.ids = [e["id"] for e in examples]
        self.labels = np.array([e["label"] for e in examples])
        self.flip = np.array([bool(e.get("context_flip")) for e in examples])
        self.p = np.array([preds[i]["p_positive"] for i in self.ids])
        cs = [preds[i]["context_sensitivity"] for i in self.ids]
        self.cs = np.array([np.nan if c is None else c for c in cs], dtype=float)
        self.predicted = (self.p >= decision_threshold).astype(int)
        self.errors = self.predicted != self.labels

    def scores(self, policy: EscalationPolicy) -> np.ndarray:
        return policy.score(self.p, self.cs)


def evaluate(split: Split, mask: np.ndarray, llm: dict | None) -> dict:
    """What escalating `mask` buys: errors sent to the LLM, and final quality with an oracle or the real LLM."""
    row = {
        "escalation_rate": float(mask.mean()),
        "errors_captured": captured(mask, split.errors),
        "context_errors_captured": captured(mask, split.errors & split.flip),
        "flips_escalated": captured(mask, split.flip),
        "macro_f1_classifier": macro_f1(split.labels, split.predicted),
        # The fast tier's errors that nobody looks at again: not escalated (escalated ones get a second judgment)
        "false_positives_left": int((split.errors & (split.predicted == 1) & ~mask).sum()),
        "false_negatives_left": int((split.errors & (split.predicted == 0) & ~mask).sum()),
        # An upper bound: every escalated comment gets its gold label
        "macro_f1_oracle": macro_f1(split.labels, np.where(mask, split.labels, split.predicted)),
    }
    if split.flip.any():
        row["flip_macro_f1_oracle"] = macro_f1(
            split.labels[split.flip], np.where(mask, split.labels, split.predicted)[split.flip]
        )
    if llm is not None:
        llm_label = np.array([int(llm[i]["label"]) if i in llm else -1 for i in split.ids])
        missing = int((llm_label[mask] < 0).sum())
        if missing > ALLOW_MISSING:
            raise SystemExit("The LLM file lacks predictions for some escalated comments: run it on the full split")
        # A few comments the LLM couldn't answer keep the classifier's label (as in eval.frontier --allow-missing)
        llm_label = np.where(llm_label < 0, split.predicted, llm_label)
        final = np.where(mask, llm_label, split.predicted)
        tokens = np.array([llm[i]["prompt_tokens"] + llm[i]["completion_tokens"] if i in llm else 0 for i in split.ids])
        row["macro_f1_llm"] = macro_f1(split.labels, final)
        if split.flip.any():
            row["flip_macro_f1_llm"] = macro_f1(split.labels[split.flip], final[split.flip])
        row["llm_tokens_per_comment"] = float((tokens * mask).sum() / len(mask))
    return row


def paired_gain(split: Split, mask: np.ndarray, baseline: np.ndarray, resamples: int = 2000, seed: int = 0) -> dict:
    """How much `mask` beats `baseline` on the same comments, with 95% paired-bootstrap intervals.

    Both escalation sets are fixed; the comments are resampled, and each metric's difference is recomputed on the same
    resample for both policies. An interval above zero means the gain is more than resampling noise.
    """
    from modcascade.service.evaluation import _macro_f1_rows

    rng = np.random.default_rng(seed)
    n = len(split.labels)
    idx = rng.integers(0, n, size=(resamples, n))
    context_errors = (split.errors & split.flip)[idx]

    def share(escalated: np.ndarray) -> np.ndarray:
        hit = (escalated[idx] & context_errors).sum(1)
        total = context_errors.sum(1)
        return np.where(total > 0, hit / np.maximum(total, 1), np.nan)

    def oracle_f1(escalated: np.ndarray) -> np.ndarray:
        final = np.where(escalated, split.labels, split.predicted)
        return _macro_f1_rows(split.labels[idx], final[idx])

    def summary(a: np.ndarray, b: np.ndarray, point: float) -> dict:
        diff = (a - b)[~np.isnan(a - b)]
        return {"gain": point, "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}

    def left(escalated: np.ndarray) -> np.ndarray:
        return (split.errors & ~escalated)[idx].sum(1).astype(float)

    errors = split.errors & split.flip
    return {
        "errors_left": summary(left(mask), left(baseline), float((split.errors & ~mask).sum() - (split.errors & ~baseline).sum())),
        "context_errors_captured": summary(share(mask), share(baseline), captured(mask, errors) - captured(baseline, errors)),
        "macro_f1_oracle": summary(
            oracle_f1(mask), oracle_f1(baseline),
            macro_f1(split.labels, np.where(mask, split.labels, split.predicted))
            - macro_f1(split.labels, np.where(baseline, split.labels, split.predicted)),
        ),
    }


def tune_weight(dev: Split, budgets, weights) -> float:
    """The context weight that captures the most context-dependent errors on dev, averaged over budgets."""
    if np.isnan(dev.cs).all():
        return 0.0
    best, best_value = 0.0, -1.0
    for weight in weights:
        scores = dev.scores(ConfidencePlusContext(weight))
        values = [captured(top_k_mask(scores, b), dev.errors & dev.flip) for b in budgets if 0 < b < 1]
        value = float(np.nanmean(values)) if values and not np.isnan(values).all() else -1.0
        if value > best_value:
            best, best_value = weight, value
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare routing policies at fixed escalation budgets")
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--llm", type=Path, help="an LLM prediction file for the test split")
    parser.add_argument("--budgets", type=float, nargs="+", default=list(BUDGETS))
    parser.add_argument("--weights", type=float, nargs="+", default=list(WEIGHTS))
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--deploy-budget", type=float, default=0.1, help="print config for this escalation rate")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    dev = Split(args.dataset, "validation", args.decision_threshold)
    test = Split(args.dataset, "test", args.decision_threshold)
    llm = schema.by_id(schema.read_jsonl(args.llm)) if args.llm else None

    weight = tune_weight(dev, args.budgets, args.weights)
    policies: list[EscalationPolicy] = [ConfidenceOnly()]
    if not np.isnan(test.cs).all():
        policies.append(ConfidencePlusContext(weight))
    rng = np.random.default_rng(args.seed)

    rows = []
    for budget in args.budgets:
        random_mask = np.zeros(len(test.ids), dtype=bool)
        random_mask[rng.permutation(len(test.ids))[: int(round(budget * len(test.ids)))]] = True
        rows.append({"policy": "random", "budget": budget, **evaluate(test, random_mask, llm)})
        for policy in policies:
            row = {"policy": policy.name, "budget": budget, **evaluate(test, top_k_mask(test.scores(policy), budget), llm)}
            # The live threshold for this budget, fit on dev, and the escalation rate it actually gives on test
            threshold = threshold_for_budget(dev.scores(policy), budget)
            row["dev_threshold"] = threshold
            row["test_rate_at_threshold"] = float((test.scores(policy) >= threshold).mean())
            if isinstance(policy, ConfidencePlusContext):
                row["context_weight"] = policy.weight
                baseline = top_k_mask(test.scores(ConfidenceOnly()), budget)
                row["vs_confidence_only"] = paired_gain(test, top_k_mask(test.scores(policy), budget), baseline)
            rows.append(row)

    out = schema.RESULTS_DIR / "routing" / f"{args.dataset}_sweep.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    columns = ["errors_captured", "context_errors_captured", "macro_f1_oracle"] + (["macro_f1_llm"] if llm else [])
    print(f"{'policy':<24} {'budget':>6} " + " ".join(f"{c:>24}" for c in columns))
    for row in rows:
        print(f"{row['policy']:<24} {row['budget']:>6.2f} " + " ".join(f"{row.get(c, float('nan')):>24.3f}" for c in columns))
    gains = [r for r in rows if "vs_confidence_only" in r]
    if gains:
        print("\nconfidence + context vs. confidence only, same budget (paired bootstrap, 95% CI):")
        print(f"{'budget':>6}  {'context errors escalated':>32}  {'errors left unreviewed':>32}  {'macro-F1 (oracle review)':>32}")
        for r in gains:
            g = r["vs_confidence_only"]
            cell = lambda m: f"{g[m]['gain']:+.3f} [{g[m]['ci'][0]:+.3f}, {g[m]['ci'][1]:+.3f}]"  # noqa: E731
            print(f"{r['budget']:>6.2f}  {cell('context_errors_captured'):>32}  {cell('errors_left'):>32}  {cell('macro_f1_oracle'):>32}")
    print(f"\n{out}\ncontext weight tuned on dev: {weight}")

    deploy = policies[-1]
    threshold = threshold_for_budget(dev.scores(deploy), args.deploy_budget)
    print(f"\n# config for ~{args.deploy_budget:.0%} escalation, fit on dev")
    print(f'[routing]\npolicy = "{deploy.name}"\ncontext_weight = {weight if deploy.name != "confidence_only" else 0.0}')
    print(f"# and in the task's [[tasks]] entry:\nescalation_threshold = {threshold:.6f}")


if __name__ == "__main__":
    main()
