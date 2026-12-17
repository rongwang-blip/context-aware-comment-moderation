"""Rebuild the validation analyses offline, writing only under results/ccc_validation."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
DS = "deepseek-v4.1-flash-1017@"
TAGS = {
    "minimal_off": DS + "minimal-no-system-reasoning-off",
    "minimal_on": DS + "minimal-no-system-reasoning-on",
    "v2_off": DS + "toxicity-v2-reasoning-off-2048",
    "v2_on": DS + "toxicity-v2-reasoning-on",
    "four_shot": DS + "toxicity-v2-reasoning-off-2048-4shot-seed42",
    "qwen_off": "qwen4-max@toxicity-v2",
    "qwen_on": "qwen4-max@toxicity-v2-reasoning-on",
    "astra_low": "gpt-6.3-astra@toxicity-v2-api-low",
}
FIELDS = ["cost_usd", "latency_ms", "prompt_tokens", "completion_tokens", "reasoning_tokens"]


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        data = pd.DataFrame(json.loads(line) for line in stream if line.strip())
    data["id"] = data["id"].astype(str)
    return data.set_index("id", verify_integrity=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["paired", "cascade", "shotstudy", "audit", "all"])
    args = parser.parse_args()
    gold = read(Path("data/processed/ccc/validation.jsonl"))
    manifest = pd.read_csv("data/splits/split_manifest.csv", dtype=str)
    groups = manifest[manifest.split == "validation"].set_index("id", verify_integrity=True)
    if set(gold.index) != set(groups.index) or len(gold) != 1950 or gold.label_with_context.sum() != 22:
        raise ValueError("Expected the frozen CCC validation split")
    base = pd.DataFrame(dict(group_id=groups.loc[gold.index, "group_id"],
                             gold=gold.label_with_context, context_flip=gold.context_flip.astype(int),
                             with_context_vote_fraction=gold.tox_frac_with_context,
                             without_context_label=gold.label_without_context))

    def arm(name):
        path = Path("results/llm") / TAGS[name] / "ccc/validation/parent.jsonl"
        table = read(path)
        if not table.index.isin(base.index).all() or not table.label.isin([0, 1]).all():
            raise ValueError(f"Invalid IDs or labels in {path}")
        return table.reindex(base.index)

    def run(study, frame, filename, *scripts):
        out = Path("results/ccc_validation") / study
        out.mkdir(exist_ok=True, parents=True)
        frame.to_csv(out / filename)
        for script in scripts:
            target = out / script
            shutil.copyfile(HERE / study / script, target)
            subprocess.run([sys.executable, str(target)], check=True)
        print("Rebuilt", out)

    if args.study in ("paired", "all"):
        tab = base.copy()
        names = ["minimal_off", "minimal_on", "v2_off", "v2_on"]
        for name in names:
            a = arm(name)
            tab[name] = a.label
            tab = tab.join(a[FIELDS].add_prefix(name + "_"))
        tab["shared"] = tab[names].notna().all(axis=1).astype(int)
        run("paired", tab, "aligned.csv", "analyze.py", "plot.py")

    if args.study in ("cascade", "shotstudy", "all"):
        bert = read(Path("results/classifier/ccc_validation.jsonl"))
        if set(bert.index) != set(base.index):
            raise ValueError("Classifier IDs differ from validation")
        tab = bert[["p_positive", "confidence", "latency_ms"]].join(base)
        zero = arm("v2_off")
        tab["v2_off"] = zero.label
        tab = tab.join(zero[FIELDS].add_prefix("v2_off_"))
        if args.study != "shotstudy":
            run("cascade", tab, "inputs.csv", "replay.py", "figure.py")
        if args.study != "cascade":
            tab.rename(columns=lambda k: k.replace("v2_off", "zero_shot"), inplace=True)
            tab.rename(columns={"latency_ms": "bert_ms", "with_context_vote_fraction": "vote_fraction"}, inplace=True)
            four = arm("four_shot")
            tab["four_shot"] = four.label
            tab = tab.join(four[FIELDS].add_prefix("four_shot_"))
            run("shotstudy", tab, "paired.csv", "replay.py", "plot.py")

    if args.study in ("audit", "all"):
        tab = base.copy()
        for name in ("astra_low", "qwen_on", "qwen_off", "deepseek_on"):
            a = arm("v2_on" if name == "deepseek_on" else name)
            tab = tab.join(a.reindex(columns=FIELDS + ["label"]).add_prefix(name + "_"))
            tab[name + "_label"] = tab[name + "_label"].astype("Int64")
        run("audit", tab, "aligned.csv", "reproduce.py")


if __name__ == "__main__":
    main()
