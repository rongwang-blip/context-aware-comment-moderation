"""Refit a classifier's temperature on a held-out split and save it in its card.

    python -m modcascade.classifier.calibrate --model models/toxicity --dataset ccc --split validation

modcascade.classifier.train already does this on dev; run it again after changing the data or to calibrate on another split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modcascade.classifier.artifacts import save_card
from modcascade.classifier.calibration import expected_calibration_error, fit_temperature, probability
from modcascade.classifier.model import Scorer
from modcascade.common import schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit temperature scaling")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="validation", choices=schema.SPLITS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    scorer = Scorer(args.model, args.device)
    if scorer.card.kind != "classification":
        raise SystemExit(f"{args.model} is a {scorer.card.kind} model: only classifiers are calibrated")
    examples = list(schema.iter_examples(args.dataset, args.split))
    labels = np.array([e["label"] for e in examples])
    margin = scorer.margin(scorer.logits([e["text"] for e in examples], [e.get("parent_text") for e in examples]))

    before = expected_calibration_error(probability(margin, scorer.card.temperature), labels)
    scorer.card.temperature = fit_temperature(margin, labels)
    after = expected_calibration_error(probability(margin, scorer.card.temperature), labels)
    scorer.card.metrics[f"{args.split}_ece"] = round(after, 4)
    save_card(args.model, scorer.card)
    print(json.dumps({"temperature": scorer.card.temperature, "ece_before": before, "ece_after": after}, indent=2))


if __name__ == "__main__":
    main()
