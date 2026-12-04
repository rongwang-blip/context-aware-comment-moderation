"""Text normalization, policies, calibration, settings and CCC preprocessing."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from modcascade.classifier.calibration import (
    expected_calibration_error,
    fit_temperature,
    probability,
    softmax_positive,
    violation_margin,
)
from modcascade.common.settings import Settings, load_settings
from modcascade.common.text import normalize
from modcascade.data.ccc import build, to_example
from modcascade.eval.metrics import captured, macro_f1
from modcascade.routing.policies import (
    ConfidenceOnly,
    ConfidencePlusContext,
    llm_uncertainty,
    threshold_for_budget,
    top_k_mask,
)

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "markdown, plain",
    [
        ("**bold** and *italic* and `code`", "bold and italic and code"),
        ("what the f*** is this", "what the f*** is this"),
        ("see [this](https://x.y/z) and ![cat](https://i.img/c.png)", "see this and cat"),
        ("go to https://example.com/a?b=c now", "go to [url] now"),
        ("> quoted\n# Heading\n- item", "quoted Heading item"),
        ("```py\nprint('hi')\n```", "print('hi')"),
        ("a &amp; b", "a & b"),
        (None, ""),
    ],
)
def test_normalize(markdown, plain):
    assert normalize(markdown) == plain


def test_policies():
    p = np.array([0.5, 0.9, 0.05])
    cs = np.array([0.0, 1.0, np.nan])
    np.testing.assert_allclose(ConfidenceOnly().score(p), [0.5, 0.1, 0.05])
    np.testing.assert_allclose(ConfidencePlusContext(0.5).score(p, cs), [0.5, 0.6, 0.05])
    # Weight 0 is the baseline; no estimator is no context
    np.testing.assert_allclose(ConfidencePlusContext(0).score(p, cs), ConfidenceOnly().score(p))
    np.testing.assert_allclose(ConfidencePlusContext(0.5).score(p, None), ConfidenceOnly().score(p))


def test_budget_threshold_and_top_k():
    scores = np.arange(100) / 100
    assert (scores >= threshold_for_budget(scores, 0.1)).mean() == pytest.approx(0.1)
    assert threshold_for_budget(scores, 0) == float("inf")
    assert (scores >= threshold_for_budget(scores, 1)).all()
    assert top_k_mask(scores, 0.05).sum() == 5 and top_k_mask(scores, 0.05)[-5:].all()


def test_llm_uncertainty():
    assert llm_uncertainty(0.9, None) == pytest.approx(0.1)
    assert llm_uncertainty(None, 0.6) == pytest.approx(0.4)
    assert llm_uncertainty(None, None) == 0.0


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 5000)
    margin = (labels * 2 - 1) * 1.0 + rng.normal(0, 1.5, 5000)  # true log-odds
    logits = np.stack([np.zeros(5000), margin * 3], axis=1)  # 3x overconfident
    temperature = fit_temperature(logits, labels)
    assert temperature == pytest.approx(3, rel=0.2)
    before = expected_calibration_error(softmax_positive(logits), labels)
    after = expected_calibration_error(softmax_positive(logits, temperature), labels)
    assert after < before / 2


def test_violation_margin_for_softmax_and_sigmoid_heads():
    two_way = np.array([[0.5, 2.0], [3.0, -1.0]])
    np.testing.assert_allclose(violation_margin(two_way), [1.5, -4.0])
    e = np.exp(two_way / 2)
    np.testing.assert_allclose(probability(violation_margin(two_way), 2), e[:, 1] / e.sum(axis=1))
    multi_label = np.array([[2.0, -9.0, 0.3], [-1.0, 5.0, 0.0]])  # e.g. toxic, insult, threat
    np.testing.assert_allclose(violation_margin(multi_label, "sigmoid", 0), [2.0, -1.0])
    np.testing.assert_allclose(probability(np.array([0.0, 800.0, -800.0])), [0.5, 1.0, 0.0])


def test_metrics():
    assert macro_f1(np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0])) == 1.0
    assert macro_f1(np.array([0, 0]), np.array([0, 0])) == 1.0
    assert captured(np.array([1, 0, 1], bool), np.array([1, 1, 0], bool)) == 0.5
    assert np.isnan(captured(np.array([1], bool), np.array([0], bool)))


def test_example_config_loads_and_resolves_paths():
    settings = load_settings(REPO / "config" / "moderation.example.toml")
    assert settings.tasks[0].model == REPO / "models" / "toxic-bert"
    assert settings.routing.context_model == REPO / "models" / "context_sensitivity"


def test_config_keeps_absolute_paths(tmp_path):
    config = tmp_path / "moderation.toml"
    config.write_text(
        '[[tasks]]\nname = "toxicity"\nmodel = "/srv/models/toxicity"\nreason = "harassment"\n'
        'escalation_threshold = 0.2\n[routing]\npolicy = "confidence_plus_context"\n'
        'context_model = "rel/context"\n'
    )
    settings = load_settings(config)
    assert settings.tasks[0].model == Path("/srv/models/toxicity")
    assert settings.routing.context_model == tmp_path / "rel" / "context"


def test_config_rejects_context_policy_without_model():
    with pytest.raises(ValidationError):
        Settings.model_validate({
            "tasks": [{"name": "t", "model": "m", "reason": "r", "escalation_threshold": 0.2}],
            "routing": {"policy": "confidence_plus_context"},
        })


def _row(comment_id, ic="[1.0, 1.0, 1.0, 0.0, 0.0]", oc="[0, 0, 0, 1]", parent="p"):
    return {"id": comment_id, "text": "t", "parent": parent, "tox_codes_ic": ic, "tox_codes_oc": oc}


def test_ccc_rows_become_examples_with_strict_majority_labels():
    example = to_example(_row("7", parent=""))
    assert example["label"] == example["label_with_context"] == 1  # 3 of 5
    assert example["label_without_context"] == 0  # 1 of 4
    assert example["context_flip"] is True and example["parent_text"] is None
    assert example["tox_frac_with_context"] == 0.6
    with pytest.raises(ValueError):
        to_example(_row("8", oc="[0, 1, 0, 1]"))  # a tie, which the split excludes


def test_build_follows_the_manifest():
    rows = [_row("1"), _row("2"), _row("3"), _row("4", oc="[1, 0]")]  # 4 is a tie, absent from the manifest
    splits = build(rows, {"3": "test", "1": "train", "2": "validation"})
    assert {name: [e["id"] for e in items] for name, items in splits.items()} == {
        "train": ["1"], "validation": ["2"], "test": ["3"],
    }
    with pytest.raises(SystemExit):
        build(rows[:1], {"1": "train", "9": "test"})
