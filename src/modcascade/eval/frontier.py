"""RQ1: the accuracy-cost frontier of the fast tier alone, the LLM alone, and the cascade between them.

    python -m modcascade.eval.frontier --split test
    python -m modcascade.eval.frontier --split test \\
        --llm results/llm/deepseek-v4.1-flash-1017/ccc/test/parent.jsonl --llm results/llm/qwen4-max/ccc/test/parent.jsonl \\
        --price deepseek-v4.1-flash-1017=0.02,0.20 --price qwen4-max=1.425,4.275

Each routing policy is swept over escalation budgets from 0% (the fast tier alone) to 100% (every comment goes to the
second tier: with an LLM file, that's the LLM alone). At each budget the escalated comments take the second tier's
label: the LLM's, or, without an LLM file, the gold label (an ideal second tier: an upper bound on what escalation can
buy, the same idea as idealized human review). Cost is the share of comments sent to the LLM, and with LLM files also
its tokens and dollars per 1,000 comments.

The frontier is the upper envelope: for each cost, the best accuracy any system reaches.
Writes results/frontier/<name>.json and results/figures/frontier_<name>.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modcascade.common import schema
from modcascade.eval.metrics import macro_f1
from modcascade.routing.policies import ConfidenceOnly, ConfidencePlusContext, top_k_mask

BUDGETS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
RANDOM_REPEATS = 30


def second_tier(split, llm: dict | None, allow_missing: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
    """The label each comment would get if escalated, and its LLM tokens. Without an LLM: the gold label.

    Up to `allow_missing` comments the LLM couldn't answer (e.g. no label probabilities) keep the classifier's label,
    as when the LLM is unavailable; more than that means the run is incomplete.
    """
    if llm is None:
        return split.labels.copy(), np.zeros(len(split.ids)), "ideal"
    missing = [i for i in split.ids if i not in llm]
    if len(missing) > allow_missing:
        raise SystemExit(f"The LLM file has no prediction for {len(missing)} comments, e.g. {missing[:3]}: run it on the "
                         "whole split (llm.run resumes where it stopped), or allow a few with --allow-missing")
    if missing:
        print(f"{len(missing)} comments the LLM didn't answer keep the classifier's label")
    labels = np.array([int(llm[i]["label"]) if i in llm else int(p) for i, p in zip(split.ids, split.predicted, strict=True)])
    tokens = np.array([llm[i]["prompt_tokens"] + llm[i]["completion_tokens"] if i in llm else 0.0 for i in split.ids])
    return labels, tokens, "llm"


def bootstrap_ci(gold: np.ndarray, pred: np.ndarray, resamples: int = 1000, seed: int = 0) -> list[float]:
    from modcascade.service.evaluation import _macro_f1_rows

    idx = np.random.default_rng(seed).integers(0, len(gold), size=(resamples, len(gold)))
    return [float(x) for x in np.percentile(_macro_f1_rows(gold[idx], pred[idx]), [2.5, 97.5])]


def sweep_policy(split, mask_for, second: np.ndarray, tokens: np.ndarray, budgets, with_ci: bool) -> list[dict]:
    """One point per budget: escalated comments take the second tier's label."""
    points = []
    for budget in budgets:
        mask = mask_for(budget)
        final = np.where(mask, second, split.predicted)
        point = {
            "budget": budget,
            "escalated": float(mask.mean()),
            "macro_f1": macro_f1(split.labels, final),
            "flip_macro_f1": macro_f1(split.labels[split.flip], final[split.flip]),
            "errors": int((final != split.labels).sum()),
            "tokens_per_comment": float((tokens * mask).sum() / len(mask)),
        }
        if with_ci:
            point["ci"] = bootstrap_ci(split.labels, final)
        points.append(point)
    return points


def usd_per_1k(split, llm: dict, mask: np.ndarray, price: tuple[float, float]) -> float:
    prompt = sum(llm[i]["prompt_tokens"] for i, m in zip(split.ids, mask, strict=True) if m and i in llm)
    completion = sum(llm[i]["completion_tokens"] for i, m in zip(split.ids, mask, strict=True) if m and i in llm)
    return (prompt * price[0] + completion * price[1]) / 1e6 / len(mask) * 1000


def pareto(points: list[dict], cost: str = "escalated") -> list[dict]:
    """The points no other point beats on both cost (lower) and macro-F1 (higher)."""
    best, front = -1.0, []
    for p in sorted(points, key=lambda p: (round(p[cost], 6), -p["macro_f1"])):
        if p["macro_f1"] > best + 1e-12:
            front.append(p)
            best = p["macro_f1"]
    return front


def plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    priced = any(c.get("priced") for c in result["curves"])
    fig, axes = plt.subplots(1, 2 if priced else 1, figsize=(11 if priced else 6.6, 4.4), dpi=150, squeeze=False)
    colors = {"confidence_plus_context": "#2563eb", "confidence_only": "#16a34a", "random": "#d97706"}
    models = {c["source"].split(" / ")[0] for c in result["curves"]}

    def label(c: dict) -> str:
        """Routing policy, plus the LLM run when there is one (the model only if several are plotted)."""
        if c["source"] == "ideal":
            return c["policy"].replace("_", " ")
        model, condition = c["source"].split(" / ")
        where = ("with parent" if condition == "parent" else "comment only") if condition in ("parent", "comment") else condition
        return f"{c['policy'].replace('_', ' ')} · " + (f"{model.split('@')[0]} · " if len(models) > 1 else "") + where
    dashes = ["-", "--", "-.", ":"]
    for ax, cost in zip(axes[0], ["escalated", "usd_per_1k_comments"] if priced else ["escalated"], strict=False):
        for n, c in enumerate(result["curves"]):
            pts = [p for p in c["points"] if p.get(cost) is not None]
            if not pts:
                continue
            xs = [100 * p[cost] if cost == "escalated" else p[cost] for p in pts]
            ys = [p["macro_f1"] for p in pts]
            style = dashes[c["source_index"] % len(dashes)]
            ax.plot(xs, ys, style, color=colors[c["policy"]], label=label(c), marker="o", markersize=2.5,
                    linewidth=2 if c["policy"] == "confidence_plus_context" else 1.4)
            if "ci" in pts[0] and cost == "escalated":
                ax.fill_between(xs, [p["ci"][0] for p in pts], [p["ci"][1] for p in pts], color=colors[c["policy"]], alpha=0.12, linewidth=0)
        ax.axhline(result["fast_tier_only"]["macro_f1"], color="#6b7280", linewidth=0.8)
        ax.annotate("fast tier alone", (0.99, result["fast_tier_only"]["macro_f1"]), xycoords=("axes fraction", "data"),
                    ha="right", va="bottom", fontsize=8, color="#6b7280")
        if cost == "escalated":
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xticks([0, 2, 5, 10, 20, 30, 50, 100])
            ax.set_xticklabels(["0", "2", "5", "10", "20", "30", "50", "100"])
            ax.set_xlim(-0.3, 110)
            ax.set_xlabel("Comments sent to the second tier (% of all)" + ("" if priced else "\n100% = every comment to the LLM"))
        else:
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_xlabel("LLM cost, US$ per 1,000 comments")
        ax.set_ylabel("Macro-F1 (with-context gold labels)")
        ax.grid(alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    if result["setup"]["mode"] == "ideal":
        axes[0][0].legend(frameon=False, fontsize=7.5, loc="upper left")
    else:
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    s = result["setup"]
    llm = sorted(models - {"ideal"})
    title = ("Accuracy vs. cost with an ideal second tier (upper bound: no LLM results yet)" if s["mode"] == "ideal"
             else "Accuracy vs. cost: fast tier → LLM cascade" + (f" ({llm[0]})" if len(llm) == 1 else ""))
    fig.suptitle(f"{title}\n{s['split']} · {s['comments']} comments, {s['toxic']} toxic · band: 95% bootstrap CI", fontsize=10)
    fig.tight_layout(rect=(0, 0.1 if result["setup"]["mode"] != "ideal" else 0, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def parse_price(values: list[str]) -> dict[str, tuple[float, float]]:
    prices = {}
    for value in values:
        name, _, rates = value.partition("=")
        prompt, _, completion = rates.partition(",")
        prices[name] = (float(prompt), float(completion))
    return prices


def main() -> None:
    from modcascade.routing.sweep import Split

    parser = argparse.ArgumentParser(description="RQ1: accuracy vs. cost of the fast tier, the LLM and the cascade")
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="test", choices=schema.SPLITS)
    parser.add_argument("--llm", type=Path, action="append", default=[], help="LLM prediction file(s) for this split")
    parser.add_argument("--price", action="append", default=[],
                        help="MODEL_DIR=PROMPT,COMPLETION in US$ per million tokens, e.g. qwen4-max=1.425,4.275")
    parser.add_argument("--weight", type=float, default=1.5, help="context weight for confidence + context routing")
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--name", default=None)
    parser.add_argument("--allow-missing", type=int, default=0,
                        help="comments the LLM may have left unanswered (they keep the classifier's label)")
    args = parser.parse_args()

    split = Split(args.dataset, args.split, args.decision_threshold)
    prices = parse_price(args.price)
    policies = {"confidence_only": ConfidenceOnly(), "confidence_plus_context": ConfidencePlusContext(args.weight)}
    sources = [(None, None)] if not args.llm else [(path, schema.by_id(schema.read_jsonl(path))) for path in args.llm]

    curves = []
    for n, (path, llm) in enumerate(sources):
        second, tokens, mode = second_tier(split, llm, args.allow_missing)
        source = "ideal" if path is None else f"{schema.llm_file_model(path)} / {path.stem}"
        price = prices.get(schema.llm_file_base_model(path)) if path is not None else None
        for name, policy in policies.items():
            scores = split.scores(policy)
            points = sweep_policy(split, lambda b, s=scores: top_k_mask(s, b), second, tokens, BUDGETS,
                                  with_ci=name == "confidence_plus_context")
            if price is not None:
                for p in points:
                    p["usd_per_1k_comments"] = usd_per_1k(split, llm, top_k_mask(scores, p["budget"]), price)
            curves.append({"policy": name, "source": source, "source_index": n, "priced": price is not None, "points": points})
        # Random routing: the floor, averaged over random escalation sets
        rng = np.random.default_rng(0)
        perms = [rng.permutation(len(split.ids)) for _ in range(RANDOM_REPEATS)]

        def random_mask(budget, perm):
            mask = np.zeros(len(split.ids), dtype=bool)
            mask[perm[: int(round(budget * len(split.ids)))]] = True
            return mask

        runs = [sweep_policy(split, lambda b, p=perm: random_mask(b, p), second, tokens, BUDGETS, False) for perm in perms]
        averaged = [{key: (float(np.mean([r[i][key] for r in runs])) if key != "budget" else runs[0][i]["budget"])
                     for key in ("budget", "escalated", "macro_f1", "flip_macro_f1", "errors", "tokens_per_comment")}
                    for i in range(len(BUDGETS))]
        if price is not None:
            for i, p in enumerate(averaged):
                p["usd_per_1k_comments"] = float(np.mean([usd_per_1k(split, llm, random_mask(p["budget"], perm), price) for perm in perms[:5]]))
        curves.append({"policy": "random", "source": source, "source_index": n, "priced": price is not None, "points": averaged})

    all_points = [dict(p, policy=c["policy"], source=c["source"]) for c in curves for p in c["points"]]
    result = {
        "setup": {"dataset": args.dataset, "split": args.split, "mode": "ideal" if not args.llm else "llm",
                  "weight": args.weight, "comments": len(split.ids), "toxic": int(split.labels.sum()),
                  "llm_files": [str(p) for p in args.llm], "prices": prices},
        "fast_tier_only": {"macro_f1": macro_f1(split.labels, split.predicted),
                           "ci": bootstrap_ci(split.labels, split.predicted)},
        "curves": curves,
        "frontier": pareto(all_points),
    }
    name = args.name or f"{args.split}_" + ("ideal" if not args.llm else "_".join(f"{schema.llm_file_model(p)}-{p.stem}" for p in args.llm))
    out = schema.RESULTS_DIR / "frontier" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    figure = schema.RESULTS_DIR / "figures" / f"frontier_{name}.png"
    plot(result, figure)

    s = result["setup"]
    f = result["fast_tier_only"]
    print(f"{s['split']}: {s['comments']} comments, {s['toxic']} toxic; second tier: {s['mode']}")
    print(f"fast tier alone: macro-F1 {f['macro_f1']:.3f} [{f['ci'][0]:.3f}, {f['ci'][1]:.3f}]\n")
    header = f"{'to 2nd tier':>11}" + "".join(f"{c['policy'][:22]:>24}" for c in curves)
    print(header)
    for i, budget in enumerate(BUDGETS):
        print(f"{budget:>10.1%} " + "".join(f"{c['points'][i]['macro_f1']:>24.3f}" for c in curves))
    print("\nfrontier (cheapest way to each accuracy):")
    for p in result["frontier"]:
        print(f"  {p['escalated']:>6.1%} to 2nd tier  macro-F1 {p['macro_f1']:.3f}  ({p['policy']}, {p['source']})")
    print(f"\n{out}\n{figure}")


if __name__ == "__main__":
    main()
