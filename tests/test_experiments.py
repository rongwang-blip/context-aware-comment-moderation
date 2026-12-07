"""The Experiments page's data: LLM run progress and scores from result files, and the figure list."""

import json

from modcascade.common import schema
from modcascade.service import experiments


def test_experiments_view(tmp_path, monkeypatch):
    examples = [{"id": str(i), "label": int(i < 2), "context_flip": i == 0} for i in range(10)]
    monkeypatch.setattr(experiments, "gold", lambda dataset, split: (
        {e["id"]: e["label"] for e in examples}, {e["id"]: e["context_flip"] for e in examples}))
    run = tmp_path / "llm" / "some-model@toxicity-v2" / "ccc" / "test" / "parent.jsonl"
    run.parent.mkdir(parents=True)
    rows = [{"id": str(i), "label": int(i in (0, 5)), "p_positive": 0.9 if i in (0, 5) else 0.1, "agreement": None,
             "reasoning": "", "prompt_tokens": 100, "completion_tokens": 1, "latency_ms": 300.0} for i in range(6)]
    run.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"id": "6", "lab')  # a line still being written
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "frontier_test.png").write_bytes(b"png")

    view = experiments.experiments_view(tmp_path)
    [r] = view["llm_runs"]
    assert (r["model"], r["split"], r["condition"], r["done"], r["total"], r["running"]) == (
        "some-model@toxicity-v2", "test", "parent", 6, 10, True)
    assert r["toxic_seen"] == 2 and r["toxic_recall"] == 0.5 and r["false_positives"] == 1
    assert r["tokens_per_comment"] == 101 and r["p_missing"] == 0
    assert [f["file"] for f in view["figures"]] == ["frontier_test.png"]
    assert schema.llm_file_base_model(run) == "some-model"
