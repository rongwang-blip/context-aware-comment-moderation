"""Use an existing toxicity classifier from the Hugging Face Hub as a fast-tier model, as is or calibrated.

    python -m modcascade.classifier.pretrained --model unitary/toxic-bert --label toxic --out models/toxic-bert

Saves the model with a moderation card, fits its temperature on the validation split and records validation
metrics, so prediction, the routing sweep and the service use it like a model from modcascade.classifier.train.

Check where a model was trained before evaluating it on CCC: every CCC comment is in Civil Comments' training data
(python -m modcascade.data.overlap), so a model trained on Civil Comments / Jigsaw 2019 has seen the test set.
unitary/toxic-bert (Jigsaw 2018, Wikipedia comments) has not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PretrainedConfig

from modcascade.classifier.artifacts import ModelCard, save_card
from modcascade.classifier.calibration import expected_calibration_error, fit_temperature, probability
from modcascade.classifier.model import Scorer
from modcascade.common import schema


def head_spec(config: PretrainedConfig, label: str) -> tuple[str, int, dict[str, int]]:
    """(output, positive_index, labels) for a classifier head: multi-label heads are sigmoid, others softmax."""
    labels = {name.lower(): int(i) for i, name in config.id2label.items()}
    if label.lower() not in labels:
        raise SystemExit(f"No label {label!r} in this model; it has {sorted(labels)}")
    sigmoid = config.problem_type == "multi_label_classification" or config.num_labels > 2
    return ("sigmoid" if sigmoid else "softmax"), labels[label.lower()], labels


def evaluate(scorer: Scorer, dataset: str, split: str) -> dict[str, float]:
    """Fits the scorer's temperature on `split` and returns metrics before and after."""
    from modcascade.classifier.train import classification_metrics

    examples = list(schema.iter_examples(dataset, split))
    labels = np.array([e["label"] for e in examples])
    margin = scorer.margin(scorer.logits([e["text"] for e in examples]))
    raw = classification_metrics(probability(margin), labels)
    scorer.card.temperature = fit_temperature(margin, labels)
    metrics = classification_metrics(probability(margin, scorer.card.temperature), labels)
    metrics["ece_uncalibrated"] = expected_calibration_error(probability(margin), labels)
    metrics["macro_f1_uncalibrated"] = raw["macro_f1"]
    return {f"{split}_{k}": round(v, 4) for k, v in metrics.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a pretrained Hub classifier as a fast-tier model")
    parser.add_argument("--model", required=True, help="a Hub id, e.g. unitary/toxic-bert")
    parser.add_argument("--label", default="toxic", help="the label that means a violation")
    parser.add_argument("--task", default="toxicity")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--split", default="validation", choices=schema.SPLITS, help="calibrate on this split")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    card = import_model(args.model, args.out, args.label, args.task, args.max_length, args.dataset, args.split, args.device)
    print(json.dumps({"out": str(args.out), "output": card.output, "label": args.label,
                      "temperature": card.temperature, **card.metrics}, indent=2))


def import_model(
    model_id: str, out: Path, label: str = "toxic", task: str = "toxicity", max_length: int = 256,
    dataset: str = "ccc", split: str = "validation", device: str = "auto",
) -> ModelCard:
    """Saves a Hub classifier as a model folder, calibrated on `split`."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=torch.float32)
    output, index, labels = head_spec(model.config, label)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    save_card(out, ModelCard(
        task=task, kind="classification", inputs="comment", base_model=model_id, max_length=max_length,
        output=output, positive_index=index, labels=labels, dataset="pretrained (not fine-tuned)",
    ))
    scorer = Scorer(out, device)
    scorer.card.metrics = evaluate(scorer, dataset, split)
    save_card(out, scorer.card)
    return scorer.card


if __name__ == "__main__":
    main()
