"""The human-tier curve: how good moderation gets as moderators review more of the cascade's least certain decisions.

    python -m modcascade.eval.human_tier --split test --llm results/llm/<model>/ccc/test/parent.jsonl
    python -m modcascade.eval.human_tier --split test            # no LLM yet: moderators review the escalated comments

The cascade: the fast tier decides every comment; the router escalates a budget of them (the same policy the service
uses); with an LLM file, escalated comments take the LLM's label. Moderators then review k% of all comments, picked
from the escalated ones in priority order, and give them the gold label: an idealized oracle (decision log D16), so the
curve is an upper bound on what human review adds.

Three priority orders are compared:
  - model: what a real system would do. With an LLM, the LLM's uncertainty (from its label probability, else sample
    agreement); comments the LLM couldn't answer come first. Without an LLM, the router's escalation score.
  - random: the floor; any useful uncertainty must beat it.
  - oracle: the best possible review set for each budget, knowing the gold labels: the mix of false negatives and
    false positives that maximizes macro-F1 (fixing a rare missed toxic comment is worth more than a false removal,
    so "any error first" is not enough). No ranking can do better.
Writes results/human_tier/<name>.json and results/figures/human_tier_<name>.png.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modcascade.common import schema
from modcascade.eval.metrics import macro_f1
from modcascade.routing.policies import llm_uncertainty, make_policy, top_k_mask

ORDERS = ("model", "random", "oracle")
RANDOM_REPEATS = 50


@dataclass
class Cascade:
    """One split's decisions before human review, and the order moderators would review them in."""

    labels: np.ndarray
    flip: np.ndarray
    escalated: np.ndarray
    before: np.ndarray  # final labels without human review
    priority: np.ndarray  # higher = reviewed sooner; only escalated comments can be reviewed
    mode: str  # "llm" or "no-llm"
    llm_unanswered: int = 0

    @property
    def errors(self) -> np.ndarray:
        return self.before != self.labels


def build_cascade(split, policy_name: str, weight: float, budget: float, llm: dict | None) -> Cascade:
    """The cascade's decisions on a split (a routing.sweep.Split), before any human review."""
    policy = make_policy(policy_name, weight)
    escalated = top_k_mask(split.scores(policy), budget)
    if llm is None:
        # No LLM: escalated comments wait for a moderator; until one looks, the fast tier's label stands
        priority = np.where(escalated, split.scores(policy), -np.inf)
        return Cascade(split.labels, split.flip, escalated, split.predicted.copy(), priority, "no-llm")

    before = split.predicted.copy()
    priority = np.full(len(split.ids), -np.inf)
    unanswered = 0
    for i, comment_id in enumerate(split.ids):
        if not escalated[i]:
            continue
        verdict = llm.get(comment_id)
        if verdict is None:
            # The LLM couldn't answer (llm.run skips failures): the service sends these to review first
            priority[i] = np.inf
            unanswered += 1
            continue
        before[i] = int(verdict["label"])
        priority[i] = llm_uncertainty(verdict.get("p_positive"), verdict.get("agreement"))
    return Cascade(split.labels, split.flip, escalated, before, priority, "llm", unanswered)


def review_order(c: Cascade, order: str, rng: np.random.Generator) -> np.ndarray:
    """Indices of the escalated comments, in the order moderators would review them."""
    candidates = np.flatnonzero(c.escalated)
    if order == "model":
        return candidates[np.argsort(-c.priority[candidates], kind="stable")]
    if order == "random":
        return rng.permutation(candidates)
    if order == "oracle":
        wrong = c.errors[candidates]
        return np.concatenate([candidates[wrong], candidates[~wrong]])
    raise ValueError(order)


def oracle_review(c: Cascade, k: int) -> np.ndarray:
    """The k escalated comments whose review maximizes macro-F1: an exact search over how many of the fixed errors
    are false negatives versus false positives (errors of one type are interchangeable for macro-F1)."""
    candidates = np.flatnonzero(c.escalated)
    wrong = c.errors[candidates]
    fn = candidates[wrong & (c.before[candidates] == 0)]
    fp = candidates[wrong & (c.before[candidates] == 1)]
    right = candidates[~wrong]
    best, best_f1 = None, -1.0
    for n_fn in range(min(k, len(fn)) + 1):
        n_fp = min(k - n_fn, len(fp))
        chosen = np.concatenate([fn[:n_fn], fp[:n_fp], right[: k - n_fn - n_fp]])
        f1 = macro_f1(c.labels, after_review(c, chosen))
        if f1 > best_f1 + 1e-12:
            best, best_f1 = chosen, f1
    return best


def after_review(c: Cascade, reviewed: np.ndarray) -> np.ndarray:
    final = c.before.copy()
    final[reviewed] = c.labels[reviewed]
    return final


def point(c: Cascade, final: np.ndarray) -> dict:
    wrong = final != c.labels
    return {
        "macro_f1": macro_f1(c.labels, final),
        "flip_macro_f1": macro_f1(c.labels[c.flip], final[c.flip]) if c.flip.any() else None,
        "errors_left": int(wrong.sum()),
        "false_positives_left": int((wrong & (final == 1)).sum()),
        "false_negatives_left": int((wrong & (final == 0)).sum()),
    }


def ranking_auc(c: Cascade) -> float | None:
    """How well the model's priority separates the cascade's wrong decisions from its right ones, among escalated
    comments (0.5 = no better than random). None when there's nothing to separate."""
    candidates = np.flatnonzero(c.escalated & np.isfinite(c.priority))
    wrong = c.errors[candidates]
    if wrong.all() or not wrong.any():
        return None
    ranks = np.argsort(np.argsort(c.priority[candidates], kind="stable"), kind="stable") + 1.0
    n_wrong, n_right = wrong.sum(), (~wrong).sum()
    return float((ranks[wrong].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right))


def curve(c: Cascade, review_shares: list[float], seed: int = 0) -> dict:
    """Quality after moderators review each share of all comments, under each priority order."""
    n = len(c.labels)
    rng = np.random.default_rng(seed)
    out: dict = {order: [] for order in ORDERS}
    model = review_order(c, "model", rng)
    randoms = [review_order(c, "random", rng) for _ in range(RANDOM_REPEATS)]
    for share in review_shares:
        k = min(int(round(share * n)), int(c.escalated.sum()))
        out["model"].append({"share": share, "reviewed": k, **point(c, after_review(c, model[:k]))})
        out["oracle"].append({"share": share, "reviewed": k, **point(c, after_review(c, oracle_review(c, k)))})
        samples = [point(c, after_review(c, r[:k])) for r in randoms]
        out["random"].append({
            "share": share, "reviewed": k,
            **{key: float(np.mean([s[key] for s in samples if s[key] is not None])) for key in samples[0]},
        })
    return out


def bootstrap_gain(c: Cascade, k: int, resamples: int = 2000, seed: int = 0) -> dict:
    """Macro-F1 with the model's top k reviewed vs. no review, paired 95% bootstrap interval."""
    from modcascade.service.evaluation import _macro_f1_rows

    rng = np.random.default_rng(seed)
    reviewed = after_review(c, review_order(c, "model", rng)[:k])
    idx = rng.integers(0, len(c.labels), size=(resamples, len(c.labels)))
    gold = c.labels[idx]
    diff = _macro_f1_rows(gold, reviewed[idx]) - _macro_f1_rows(gold, c.before[idx])
    return {"gain": macro_f1(c.labels, reviewed) - macro_f1(c.labels, c.before),
            "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}


def plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    styles = {"oracle": ("#9aa0a6", "--", "oracle (best possible review set)"),
              "model": ("#2563eb", "-", "model's uncertainty"),
              "random": ("#d97706", ":", "random order")}
    for order in ("oracle", "model", "random"):
        color, line, label = styles[order]
        xs = [100 * p["share"] for p in result["curve"][order]]
        ys = [p["macro_f1"] for p in result["curve"][order]]
        ax.plot(xs, ys, line, color=color, label=label, linewidth=2 if order == "model" else 1.5, marker="o", markersize=3)
    ax.axhline(result["fast_tier_only"]["macro_f1"], color="#6b7280", linewidth=0.8)
    ax.annotate("fast tier alone", (0, result["fast_tier_only"]["macro_f1"]), textcoords="offset points",
                xytext=(4, 4), fontsize=8, color="#6b7280")
    s = result["setup"]
    title = "Fast tier → LLM → human review" if s["mode"] == "llm" else "Fast tier → human review (no LLM)"
    ax.set_title(f"{title}\n{s['split']}, {s['policy']} routing, {s['budget']:.0%} escalated", fontsize=10)
    ax.set_xlabel("Comments reviewed by moderators (% of all comments)")
    ax.set_ylabel("Macro-F1 (with-context gold labels)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    from modcascade.routing.sweep import Split

    parser = argparse.ArgumentParser(description="Human-tier curve: quality vs. share of comments moderators review")
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="test", choices=schema.SPLITS)
    parser.add_argument("--llm", type=Path, help="an LLM prediction file for this split (llm.run); omit for no LLM")
    parser.add_argument("--policy", default="confidence_plus_context", choices=["confidence_only", "confidence_plus_context"])
    parser.add_argument("--weight", type=float, default=1.5, help="context weight, for confidence_plus_context")
    parser.add_argument("--budget", type=float, default=0.10, help="share of comments the router escalates")
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--name", help="output name (default: from the settings)")
    args = parser.parse_args()

    split = Split(args.dataset, args.split, args.decision_threshold)
    llm = schema.by_id(schema.read_jsonl(args.llm)) if args.llm else None
    c = build_cascade(split, args.policy, args.weight, args.budget, llm)

    shares = sorted({round(x, 4) for x in np.linspace(0, args.budget, 11)})
    result = {
        "setup": {"dataset": args.dataset, "split": args.split, "policy": args.policy, "weight": args.weight,
                  "budget": args.budget, "mode": c.mode, "llm_file": str(args.llm) if args.llm else None,
                  "comments": int(len(c.labels)), "toxic": int(c.labels.sum()), "escalated": int(c.escalated.sum()),
                  "llm_unanswered": c.llm_unanswered},
        "fast_tier_only": point(c, split.predicted),
        "before_review": point(c, c.before),
        "ranking_auc": ranking_auc(c),
        "curve": curve(c, shares),
    }
    half = int(round(args.budget / 2 * len(c.labels)))
    result["gain_reviewing_half_the_escalated"] = {"reviewed": half, **bootstrap_gain(c, half)}

    name = args.name or f"{args.split}_{args.policy}_{int(round(args.budget * 100))}pct_{c.mode}" + (
        f"_{schema.llm_file_model(args.llm)}_{args.llm.stem}" if args.llm else "")
    out = schema.RESULTS_DIR / "human_tier" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    figure = schema.RESULTS_DIR / "figures" / f"human_tier_{name}.png"
    plot(result, figure)

    s = result["setup"]
    print(f"{s['split']}: {s['comments']} comments ({s['toxic']} toxic), {s['escalated']} escalated "
          f"({s['policy']}, {s['budget']:.0%}); mode: {s['mode']}"
          + (f", {s['llm_unanswered']} escalated comments the LLM didn't answer" if s["mode"] == "llm" else ""))
    print(f"fast tier alone: macro-F1 {result['fast_tier_only']['macro_f1']:.3f}; "
          f"cascade before review: {result['before_review']['macro_f1']:.3f} ({result['before_review']['errors_left']} errors)")
    auc = result["ranking_auc"]
    print(f"how well the {'LLM' if s['mode'] == 'llm' else 'router'}'s uncertainty ranks the cascade's errors (AUC): "
          f"{'–' if auc is None else f'{auc:.3f}'}  (0.5 = random)\n")
    print(f"{'reviewed':>14} {'model order':>12} {'random':>9} {'oracle':>9}   errors left (model order)")
    for m, r, o in zip(*(result["curve"][k] for k in ("model", "random", "oracle")), strict=True):
        print(f"{100 * m['share']:>6.1f}% ({m['reviewed']:>4}) {m['macro_f1']:>12.3f} {r['macro_f1']:>9.3f} {o['macro_f1']:>9.3f}"
              f"   {m['errors_left']:>3} (FP {m['false_positives_left']}, FN {m['false_negatives_left']})")
    g = result["gain_reviewing_half_the_escalated"]
    print(f"\nreviewing {g['reviewed']} comments by model order: macro-F1 {g['gain']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    print(f"\n{out}\n{figure}")


if __name__ == "__main__":
    main()
