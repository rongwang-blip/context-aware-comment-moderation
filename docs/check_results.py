"""Recount the validation results in the README using only the published CSVs."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median

TABLES = Path(__file__).resolve().parents[1] / "experiments/ccc_validation/h3/tables"


def rows(name):
    with (TABLES / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compare(repeats, variant):
    # The paper's broad review band has a minimum width of 0.20.
    sample = [r for r in repeats if r["variant"] == variant and float(r["min_width"]) == 0.2]
    if len(sample) != 20 or {int(r["seed"]) for r in sample} != set(range(595, 615)):
        raise ValueError(f"Incomplete or duplicated repeats for {variant}")
    changes = Counter()
    for row in sample:
        tp, fp, fn, tn = (int(row[k]) for k in ("tp", "fp", "fn", "tn"))
        if tp + fn != 22 or tp + fp + fn + tn != 1950:
            raise ValueError(f"Unexpected validation counts for seed {row['seed']}")
        score = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
        delta = score - float(row["base_macro"])
        if abs(delta - float(row["delta"])) > 1e-8:
            raise ValueError(f"Score mismatch for seed {row['seed']}")
        changes["tie" if abs(delta) < 1e-8 else "win" if delta > 0 else "loss"] += 1
    before = median(float(r["base_macro"]) for r in sample)
    after = median(float(r["macro_f1"]) for r in sample)
    print(f"{variant:7}  {changes['win']:2} wins  {changes['tie']} ties  "
          f"{changes['loss']:2} losses    median macro-F1 {before:.5f} -> {after:.5f}")


if __name__ == "__main__":
    coverage = rows("coverage.csv")
    for key in ("valid", "excluded", "deferred"):
        print(f"{key}: {sum(int(r[key]) for r in coverage):,}")
    repeats = rows("stability.csv")
    for baseline in ("default", "refit"):
        compare(repeats, baseline)
