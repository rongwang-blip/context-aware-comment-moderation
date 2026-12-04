"""Fine-tune a fast-tier model, calibrate it on dev, and save it with its card.

    python -m modcascade.classifier.train --task toxicity --dataset ccc --out models/toxicity
    python -m modcascade.classifier.train --task context_sensitivity --dataset ccc --out models/context_sensitivity

Tasks:
  toxicity             comment only → toxic (with-context majority label)
  toxicity_without_context   comment only → toxic (majority of annotators who also saw only the comment)
  off_topic            comment only → off-topic
  context_sensitivity  (parent, comment) → |toxic share with context − without| (Xenos et al., 2021), a regression
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from modcascade.classifier.artifacts import ModelCard, save_card
from modcascade.classifier.calibration import expected_calibration_error, fit_temperature, probability, violation_margin
from modcascade.classifier.model import model_inputs
from modcascade.common import schema


@dataclass(frozen=True)
class TaskDef:
    kind: str  # classification | regression
    inputs: str  # comment | parent_comment
    target: Callable[[dict], float]


TASKS = {
    "toxicity": TaskDef("classification", "comment", lambda e: e["label"]),
    # The label from annotators who, like the classifier, saw only the comment
    "toxicity_without_context": TaskDef("classification", "comment", lambda e: e["label_without_context"]),
    "off_topic": TaskDef("classification", "comment", lambda e: e["label"]),
    "context_sensitivity": TaskDef(
        "regression",
        "parent_comment",
        lambda e: abs(e["tox_frac_with_context"] - e["tox_frac_without_context"]),
    ),
}


class Encoded(Dataset):
    def __init__(self, encodings: dict, labels: list):
        self.encodings, self.labels = encodings, labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        item = {key: values[i] for key, values in self.encodings.items()}
        item["labels"] = self.labels[i]
        return item


def encode(tokenizer, card: ModelCard, task: TaskDef, examples: list[dict]) -> Encoded:
    texts, pairs = model_inputs(card, [e["text"] for e in examples], [e.get("parent_text") for e in examples])
    encodings = tokenizer(texts, pairs, truncation=True, max_length=card.max_length)
    targets = [task.target(e) for e in examples]
    labels = [float(t) for t in targets] if task.kind == "regression" else [int(t) for t in targets]
    return Encoded(encodings, labels)


class WeightedTrainer(Trainer):
    """Cross-entropy with a weight on the positive class, for rare violations. Calibration afterwards undoes the
    overconfidence this causes only partly, so keep the weight modest.

    For a multi-label sigmoid head kept from a pretrained model (e.g. toxic-bert), trains only the violation label's
    logit with binary cross-entropy, so the other labels' heads are left as they were."""

    def __init__(self, *args, positive_weight: float = 1.0, sigmoid_index: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.positive_weight = positive_weight
        self.sigmoid_index = sigmoid_index

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.sigmoid_index is not None:
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logit = outputs.logits[:, self.sigmoid_index].float()
            weight = torch.tensor(self.positive_weight, device=logit.device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, labels.float(), pos_weight=weight)
            return (loss, outputs) if return_outputs else loss
        if self.positive_weight == 1.0 or model.config.num_labels != 2:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = torch.tensor([1.0, self.positive_weight], device=outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits.float(), labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def classification_metrics(p: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    predicted = (p >= 0.5).astype(int)
    metrics = {
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "ece": expected_calibration_error(p, labels),
    }
    if 0 < labels.sum() < len(labels):
        metrics["average_precision"] = float(average_precision_score(labels, p))
        metrics["roc_auc"] = float(roc_auc_score(labels, p))
    return metrics


def compute_metrics_for(card: ModelCard):
    def compute(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        if card.kind == "regression":
            pred = np.clip(logits.reshape(-1), 0, 1)
            corr = np.corrcoef(pred, labels)[0, 1] if np.std(pred) > 0 else 0.0
            return {"mse": float(np.mean((pred - labels) ** 2)), "pearson": float(corr)}
        return classification_metrics(probability(violation_margin(logits, card.output, card.positive_index)), labels)

    return compute


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a fast-tier model")
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--dataset", default="ccc", choices=schema.DATASETS)
    parser.add_argument("--base-model", default="microsoft/deberta-v3-base")
    parser.add_argument("--keep-head", metavar="LABEL",
                        help="fine-tune a pretrained classifier's own head on this label, e.g. --base-model "
                             "unitary/toxic-bert --keep-head toxic, instead of a new 2-way head")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--positive-weight", type=float, default=1.0, help="loss weight on violations")
    parser.add_argument("--limit", type=int, help="use only this many train/dev examples (smoke tests)")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16",
                        help="bf16 mixed precision (weights stay fp32) where the GPU supports it")
    args = parser.parse_args()

    set_seed(args.seed)
    task = TASKS[args.task]
    train = list(schema.iter_examples(args.dataset, "train"))[: args.limit]
    dev = list(schema.iter_examples(args.dataset, "validation"))[: args.limit]
    if task.inputs == "parent_comment":
        train, dev = [e for e in train if e["parent_text"]], [e for e in dev if e["parent_text"]]

    card = ModelCard(
        task=args.task, kind=task.kind, inputs=task.inputs, base_model=args.base_model,
        max_length=args.max_length, dataset=args.dataset,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    # dtype: transformers 5 otherwise keeps the checkpoint's dtype (fp16 for deberta-v3), and fp16 weights diverge
    if args.keep_head:
        if task.kind != "classification":
            raise SystemExit("--keep-head is for classification tasks")
        from modcascade.classifier.pretrained import head_spec

        model = AutoModelForSequenceClassification.from_pretrained(args.base_model, dtype=torch.float32)
        card.output, card.positive_index, card.labels = head_spec(model.config, args.keep_head)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.base_model,
            num_labels=1 if task.kind == "regression" else 2,
            problem_type="regression" if task.kind == "regression" else "single_label_classification",
            dtype=torch.float32,
        )
    bf16 = args.precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    selection = "mse" if task.kind == "regression" else "average_precision"
    training_args = TrainingArguments(
        output_dir=str(schema.REPO_ROOT / "checkpoints" / args.out.name),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=0.1,  # a fraction of all steps (transformers 5)
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=selection,
        greater_is_better=task.kind != "regression",
        bf16=bf16,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=encode(tokenizer, card, task, train),
        eval_dataset=encode(tokenizer, card, task, dev),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics_for(card),
        positive_weight=args.positive_weight,
        sigmoid_index=card.positive_index if card.output == "sigmoid" else None,
    )
    trainer.train()

    # Calibrate on dev with the best checkpoint, then record dev metrics at the chosen temperature
    prediction = trainer.predict(encode(tokenizer, card, task, dev))
    labels = np.asarray(prediction.label_ids)
    if task.kind == "classification":
        margin = violation_margin(prediction.predictions, card.output, card.positive_index)
        before = expected_calibration_error(probability(margin), labels)
        card.temperature = fit_temperature(margin, labels)
        card.metrics = classification_metrics(probability(margin, card.temperature), labels)
        card.metrics["ece_uncalibrated"] = before
    else:
        card.metrics = compute_metrics_for(card)((prediction.predictions, labels))
    card.metrics = {f"dev_{k}": round(v, 4) for k, v in card.metrics.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    save_card(args.out, card)
    print(json.dumps({"out": str(args.out), "temperature": card.temperature, **card.metrics}, indent=2))


if __name__ == "__main__":
    main()
