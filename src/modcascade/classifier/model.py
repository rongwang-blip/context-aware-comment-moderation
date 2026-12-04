"""Inference for one trained model folder: used by prediction, calibration, benchmarks and the service alike."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from modcascade.classifier.artifacts import ModelCard, load_card
from modcascade.classifier.calibration import probability, violation_margin
from modcascade.common.text import normalize


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def model_inputs(
    card: ModelCard, comments: Sequence[str], parents: Sequence[str | None] | None = None
) -> tuple[list[str], list[str] | None]:
    """The tokenizer's (text, text_pair) for a model, the same in training and serving."""
    comments = [normalize(c) for c in comments]
    if card.inputs == "comment":
        return comments, None
    parents = parents if parents is not None else [None] * len(comments)
    return [normalize(p) for p in parents], comments


class Scorer:
    """A model folder loaded for inference. Not thread-safe: call from one thread (the service's batcher does)."""

    def __init__(self, model_dir: str | Path, device: str = "auto", batch_size: int = 32):
        self.model_dir = Path(model_dir)
        self.card = load_card(model_dir)
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).to(self.device).eval()

    @property
    def version(self) -> str:
        return self.card.version

    @torch.inference_mode()
    def logits(self, comments: Sequence[str], parents: Sequence[str | None] | None = None) -> np.ndarray:
        """Raw logits, (n, 2) for classification or (n, 1) for regression, in input order."""
        texts, pairs = model_inputs(self.card, comments, parents)
        n = len(texts)
        out = np.zeros((n, self.model.config.num_labels), dtype=np.float32)
        if n == 0:
            return out
        # Batches of similar length waste less padding
        lengths = [len(t) + (len(pairs[i]) if pairs else 0) for i, t in enumerate(texts)]
        order = np.argsort(lengths, kind="stable")
        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer(
                [texts[i] for i in idx],
                [pairs[i] for i in idx] if pairs else None,
                truncation=True,
                max_length=self.card.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                result = self.model(**batch).logits
            out[idx] = result.float().cpu().numpy()
        return out

    def score(self, comments: Sequence[str], parents: Sequence[str | None] | None = None) -> np.ndarray:
        """Calibrated P(violation) for a classifier, or a [0, 1] score for a regressor."""
        logits = self.logits(comments, parents)
        if self.card.kind == "classification":
            return probability(self.margin(logits), self.card.temperature)
        return np.clip(logits[:, 0], 0.0, 1.0)

    def margin(self, logits: np.ndarray) -> np.ndarray:
        """A classifier's violation log-odds before temperature scaling."""
        return violation_margin(logits, self.card.output, self.card.positive_index)
