"""Create a reproducible, text-grouped, jointly stratified CCC split."""
from pathlib import Path
from collections import defaultdict
import hashlib
import random
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
SEED = 42
SPLITS = ("train", "validation", "test")
STRATA = ((0, 0), (0, 1), (1, 0), (1, 1))
# Rows are splits; columns are (label_oc, label_ic) in STRATA order.
QUOTAS = {
    "train": [5254, 24, 267, 39],
    "validation": [1835, 8, 93, 14],
    "test": [2084, 9, 107, 16],
}


def normalize(series):
    return (series.str.normalize("NFKC").str.casefold()
            .str.replace(r"\s+", " ", regex=True).str.strip())


def make_groups(text, parent):
    roots = list(range(len(text)))

    def find(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            roots[max(a, b)] = min(a, b)

    seen = {}
    for i, pair in enumerate(zip(text, parent)):
        for value in pair:
            if value in seen:
                union(i, seen[value])
            else:
                seen[value] = i
    groups = defaultdict(list)
    for i in range(len(text)):
        groups[find(i)].append(i)
    return list(groups.values())


def allocate(groups, strata):
    rng = random.Random(SEED)
    singles = [[] for _ in STRATA]
    multi = []
    for g in groups:
        counts = [0] * len(STRATA)
        for i in g:
            counts[strata[i]] += 1
        if len(g) == 1:
            singles[strata[g[0]]].append(g[0])
        else:
            multi.append((g, counts))
    # Place indivisible multi-row groups first, then fill exact quotas
    # with randomly shuffled singleton groups. Fail rather than relax quotas.
    for _ in range(256):
        remaining = {s: QUOTAS[s].copy() for s in SPLITS}
        assignment = {}
        order = multi.copy()
        rng.shuffle(order)
        order.sort(key=lambda item: -len(item[0]))
        for g, counts in order:
            feasible = [s for s in SPLITS if all(
                a >= b for a, b in zip(remaining[s], counts))]
            if not feasible:
                break
            weights = [min(remaining[s][k] / n for k, n in enumerate(counts) if n)
                       for s in feasible]
            chosen = rng.choices(feasible, weights=weights, k=1)[0]
            for i in g:
                assignment[i] = chosen
            remaining[chosen] = [a - b for a, b in zip(remaining[chosen], counts)]
        else:
            for k, indices in enumerate(singles):
                indices = indices.copy()
                rng.shuffle(indices)
                cursor = 0
                for s in SPLITS:
                    end = cursor + remaining[s][k]
                    for i in indices[cursor:end]:
                        assignment[i] = s
                    cursor = end
                if cursor != len(indices):
                    raise RuntimeError("Singleton allocation does not match quotas.")
            return assignment
    raise RuntimeError("No exact grouped allocation found in 256 attempts. Review constraints; no files written.")


def main():
    path = DATA_DIR / "processed" / "CCC_clean.csv"
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    required = ["id", "text", "parent", "label_oc", "label_ic"]
    if df[required].isna().any().any() or not df["id"].is_unique:
        raise ValueError("Missing required values or duplicate IDs.")
    text, parent = normalize(df["text"]), normalize(df["parent"])
    if text.eq("").any() or parent.eq("").any():
        raise ValueError("Empty normalized text or parent; review grouping.")
    pairs = list(zip(df["label_oc"], df["label_ic"]))
    if any(p not in STRATA for p in pairs):
        raise ValueError("Labels must be binary.")
    strata = [STRATA.index(p) for p in pairs]
    expected = [sum(QUOTAS[s][k] for s in SPLITS) for k in range(4)]
    if [strata.count(k) for k in range(4)] != expected:
        raise ValueError("Input distribution differs from the approved CCC snapshot.")
    groups = make_groups(text, parent)
    assignment = allocate(groups, strata)
    if len(assignment) != len(df):
        raise RuntimeError("Incomplete allocation.")
    df["split"] = [assignment[i] for i in range(len(df))]
    group_id = {}
    for g in groups:
        if len({assignment[i] for i in g}) != 1:
            raise RuntimeError("Group crosses splits.")
        stable_id = int(df.loc[min(g), "id"])
        for i in g:
            group_id[i] = stable_id
    df["group_id"] = [group_id[i] for i in range(len(df))]
    observed = pd.crosstab(df["split"], [df["label_oc"], df["label_ic"]])
    for s in SPLITS:
        counts = [int(observed.loc[s, p]) for p in STRATA]
        if counts != QUOTAS[s]:
            raise RuntimeError(f"Quota mismatch in {s}: {counts}")
    tokens = {}
    for s in SPLITS:
        mask = df["split"].eq(s)
        tokens[s] = set(text[mask]) | set(parent[mask])
    for i, s in enumerate(SPLITS):
        for t in SPLITS[i + 1:]:
            if tokens[s] & tokens[t]:
                raise RuntimeError(f"Text overlap between {s} and {t}.")
    test_positive = int(df.loc[df["split"].eq("test"), "label_ic"].sum())
    if test_positive < 25:
        raise RuntimeError("Test recall resolution exceeds 4 pp.")
    print("=== Split Validation ===")
    print("Input SHA-256:", hashlib.sha256(path.read_bytes()).hexdigest())
    print("Seed:", SEED)
    print("Groups:", len(groups))
    print("Multi-comment groups:", sum(len(g) > 1 for g in groups))
    print("Largest group:", max(map(len, groups)))
    print(observed.reindex(SPLITS))
    for s in SPLITS:
        subset = df[df["split"].eq(s)]
        p = int(subset["label_ic"].sum())
        flips = int((subset["label_oc"] != subset["label_ic"]).sum())
        print(f"{s}: N={len(subset)}, IC-toxic={p}, flips={flips}, prevalence={p/len(subset):.2%}")
    print(f"Test recall resolution: {100/test_positive:.2f} pp")
    print("Cross-split normalized text overlap: 0")
    print("Cross-split group overlap: 0")
    out = DATA_DIR / "splits"
    out.mkdir(parents=True, exist_ok=True)
    df[["id", "group_id", "split"]].to_csv(out / "split_manifest.csv", index=False)
    for s in SPLITS:
        df.loc[df["split"].eq(s)].to_csv(out / f"{s}.csv", index=False)
    print("Saved split files to:", out)


if __name__ == "__main__":
    main()
