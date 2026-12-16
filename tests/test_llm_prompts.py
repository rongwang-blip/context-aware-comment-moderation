"""Few-shot messages and the 0..9 rating parser of the LLM tier (llm/src/llm/prompts.py)."""

import math

import pytest

from llm.prompts import build_messages, example_answer, parse_rating
from modcascade.common.contract import ModerationRequest


def test_few_shot_examples_come_before_the_target_in_the_same_format():
    request = ModerationRequest(comment_id="t", text="target", parent_text="its parent")
    shots = [{"text": "a", "parent_text": "pa", "label": 0, "share": 0.2}, {"text": "b", "parent_text": None, "label": 1, "share": 0.8}]
    messages = build_messages("POLICY", request, "parent", shots)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[1]["content"] == "Parent comment: pa\nTarget comment: a"
    assert messages[2]["content"] == "0" and messages[4]["content"] == "1"
    assert messages[-1]["content"] == "Parent comment: its parent\nTarget comment: target"
    # On a rating scale the examples show the annotators' toxic share
    rated = build_messages("POLICY", request, "comment", shots, scale=9)
    assert rated[2]["content"] == "2" and rated[4]["content"] == "7"
    assert rated[1]["content"] == "Target comment: a"  # comment only: no parent


def test_example_answer_without_a_share_falls_back_to_the_label():
    assert example_answer({"label": 1}, 9) == "9"
    assert example_answer({"label": 0, "share": None}, 9) == "0"


def body(content, top):
    return {"choices": [{"message": {"content": content},
                         "logprobs": {"content": [{"token": content, "logprob": top[content], "top_logprobs": [
                             {"token": t, "logprob": lp} for t, lp in top.items()]}]}}]}


def test_rating_probability_is_the_expected_rating():
    v, p, _ = parse_rating(body("0", {"0": math.log(0.5), "9": math.log(0.5)}), 9)
    assert p == pytest.approx(0.5) and v
    v, p, _ = parse_rating(body("2", {"2": 0.0}), 9)
    assert p == pytest.approx(2 / 9) and not v


def test_rating_rejects_non_digits():
    with pytest.raises(ValueError):
        parse_rating({"choices": [{"message": {"content": "toxic"}}]}, 9)
