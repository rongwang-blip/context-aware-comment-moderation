"""A trained model folder: the Hugging Face weights and tokenizer, plus `moderation_card.json`, which says how to use
them. Training writes the card, calibration updates it, and serving reads it, so all three agree on the inputs and the
temperature."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CARD_FILE = "moderation_card.json"


class ModelCard(BaseModel):
    task: str  # e.g. "toxicity", or "context_sensitivity"
    # classification: a calibrated P(violation); regression: a score clipped to [0, 1]
    kind: Literal["classification", "regression"]
    # How a classifier's logits give P(violation) (modcascade.classifier.calibration.violation_margin):
    # softmax: a 2-way head, violation at `positive_index`; sigmoid: a multi-label head (e.g. Detoxify's toxic-bert),
    # one independent label per logit, violation at `positive_index`
    output: Literal["softmax", "sigmoid"] = "softmax"
    positive_index: int = 1
    # For multi-label heads: every label's index, e.g. {"toxic": 0, "insult": 4}, so other labels can be read later
    labels: dict[str, int] = Field(default_factory=dict)
    # comment: the comment alone; parent_comment: (parent, comment) as a text pair
    inputs: Literal["comment", "parent_comment"] = "comment"
    base_model: str
    max_length: int = 256
    temperature: float = 1.0  # classification only, from modcascade.classifier.calibrate
    dataset: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def version(self) -> str:
        """Identifies this artifact in decisions and logs."""
        return f"{self.task}:{self.base_model.rsplit('/', 1)[-1]}:{self.created_at}:T={self.temperature:.3f}"


def load_card(model_dir: str | Path) -> ModelCard:
    path = Path(model_dir) / CARD_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: is {model_dir} a model trained by modcascade.classifier.train?")
    return ModelCard.model_validate_json(path.read_text())


def save_card(model_dir: str | Path, card: ModelCard) -> None:
    path = Path(model_dir) / CARD_FILE
    path.write_text(json.dumps(card.model_dump(), indent=2) + "\n")
