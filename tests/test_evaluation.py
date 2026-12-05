"""Evaluation runs: scoring, storage, and the endpoints (with a fake fast tier and a tiny dataset)."""

import time

import pytest

from modcascade.common.contract import Action, Decision, Route, TaskScore, Tier
from modcascade.routing.audit import DecisionStore
from modcascade.service.app import Runtime, create_app
from modcascade.service.evaluation import EvaluationStore, Scored, compute_metrics
from tests.conftest import FakeFast, FakeLLM, make_pipeline


def decision(action, tier, p, route=Route.ALLOW, llm=()):
    score = TaskScore(task="toxicity", p_violation=p, confidence=max(p, 1 - p), escalation_score=1 - max(p, 1 - p),
                      route=route, decision_threshold=0.5, escalation_threshold=0.2)
    return Decision(comment_id="x", action=action, decided_by=tier, scores=[score], llm=list(llm))


def test_metrics():
    items = [
        Scored(1, False, decision(Action.REMOVE, Tier.FAST, 0.9, Route.REMOVE)),    # right
        Scored(0, False, decision(Action.ALLOW, Tier.FAST, 0.1)),                   # right
        Scored(0, True, decision(Action.REMOVE, Tier.FAST, 0.8, Route.REMOVE)),     # false removal
        Scored(1, True, decision(Action.REVIEW, Tier.HUMAN, 0.45, Route.ESCALATE)),  # fast alone would miss it
        Scored(1, False, decision(Action.ALLOW, Tier.FAST, 0.2)),                   # missed
    ]
    m = compute_metrics(items)
    assert (m["n"], m["toxic"], m["escalated"], m["review"]) == (5, 3, 1, 1)
    assert m["decided_by"] == {"fast": 4, "human": 1}
    assert m["confusion"]["toxic"] == {"allow": 1, "remove": 1, "review": 1}
    assert m["confusion"]["not_toxic"] == {"allow": 1, "remove": 1, "review": 0}
    assert m["auto"]["coverage"] == pytest.approx(0.8) and m["auto"]["accuracy"] == pytest.approx(0.5)
    assert m["tiers"]["fast"] == {"n": 4, "accuracy": 0.5, "false_removes": 1, "missed": 1}
    assert m["fast_errors"] == 3 and m["fast_errors_escalated"] == pytest.approx(1 / 3)
    assert m["context_errors_escalated"] == pytest.approx(0.5)  # of the 2 flip errors, the review one
    assert m["macro_f1_oracle"] > m["macro_f1_fast_only"]
    assert m["flips"]["n"] == 2
    assert [i.error for i in items] == ["", "", "false_remove", "", "missed"]


def test_confidence_intervals():
    import numpy as np

    from modcascade.service.evaluation import Scored as S

    rng = np.random.default_rng(0)
    items = []
    for _ in range(400):
        gold = int(rng.random() < 0.2)
        p = float(np.clip(rng.normal(0.75 if gold else 0.2, 0.2), 0.01, 0.99))
        escalate = 0.35 < p < 0.65
        action = Action.REVIEW if escalate else (Action.REMOVE if p >= 0.5 else Action.ALLOW)
        tier = Tier.HUMAN if escalate else Tier.FAST
        items.append(S(gold, bool(rng.random() < 0.1), decision(action, tier, p, Route.ESCALATE if escalate else Route.ALLOW)))
    m = compute_metrics(items)
    ci = m["ci"]
    assert m["ci_level"] == 0.95 and m["bootstrap_resamples"] == 1000
    for key, point in [("macro_f1_oracle", m["macro_f1_oracle"]), ("macro_f1_fast_only", m["macro_f1_fast_only"]),
                       ("escalation_rate", m["escalation_rate"]), ("auto_accuracy", m["auto"]["accuracy"])]:
        lo, hi = ci[key]
        assert lo <= point <= hi and hi - lo < 0.3, key
    assert ci["macro_f1_gain"][0] > 0  # review fixes every escalated error here: a real gain
    assert compute_metrics(items)["ci"] == ci  # seeded: the same run gives the same intervals


def test_store_roundtrip_and_filters(tmp_path):
    from modcascade.common.contract import ModerationRequest

    store = EvaluationStore(tmp_path / "e.db")
    run = store.create("ccc", "validation", 2, "rev1", {"routing_policy": "confidence_only"})
    scored = [Scored(0, False, decision(Action.REMOVE, Tier.FAST, 0.9, Route.REMOVE)),
              Scored(1, True, decision(Action.REVIEW, Tier.HUMAN, 0.5, Route.ESCALATE))]
    store.add(run, 0, [ModerationRequest(comment_id="a", text="x"), ModerationRequest(comment_id="b", text="y")], scored)
    store.finish(run, "done", compute_metrics(store.scored(run)))
    store.close()

    store = EvaluationStore(tmp_path / "e.db")
    [summary] = store.runs()
    assert (summary["status"], summary["n_done"], summary["revision"]) == ("done", 2, "rev1")
    assert summary["metrics"]["review"] == 1
    assert store.items(run, "errors")[0] == 1 and store.items(run, "flips")[1][0]["request"]["comment_id"] == "b"
    assert store.delete(run) and store.runs() == []


FAST = {"you idiot": (0.95, None), "nice": (0.05, None), "hmm": (0.5, None)}
DATA = [
    {"id": "1", "text": "you idiot", "parent_text": None, "label": 1, "context_flip": False},
    {"id": "2", "text": "nice", "parent_text": None, "label": 0, "context_flip": False},
    {"id": "3", "text": "hmm", "parent_text": "p", "label": 1, "context_flip": True},
]


def _client(llm=None, enabled=True):
    store = DecisionStore(":memory:")
    pipeline = make_pipeline(FakeFast(FAST), llm, sink=store)
    rt = Runtime(pipeline=pipeline, store=store, evaluation=EvaluationStore(":memory:") if enabled else None)
    return create_app(rt)


def test_evaluation_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    import modcascade.service.app as app_module

    monkeypatch.setattr(app_module, "load_split", lambda dataset, split, limit: DATA[:limit])
    with TestClient(_client(FakeLLM({"hmm": (True, 0.9)}))) as client:
        assert client.get("/v1/info").json()["evaluation"] == {"enabled": True, "running": None}
        run = client.post("/v1/eval/runs", json={"split": "validation"}).json()
        assert run["n"] == 3
        for _ in range(100):
            body = client.get(f"/v1/eval/runs/{run['id']}").json()
            if body["status"] != "running":
                break
            time.sleep(0.02)
        assert body["status"] == "done" and body["n_done"] == 3
        m = body["metrics"]
        assert m["decided_by"] == {"fast": 2, "llm": 1} and m["escalated"] == 1 and m["llm_calls"] == 1
        assert m["macro_f1_oracle"] == 1.0

        # Evaluation doesn't touch the moderation view, and gold labels never reach the cascade
        assert client.get("/v1/recent").json()["total"] == 0
        items = client.get(f"/v1/eval/runs/{run['id']}/items?kind=all").json()["items"]
        assert [i["gold"] for i in items] == [1, 0, 1] and all("label" not in i["request"] for i in items)

        assert len(client.get("/v1/eval/runs").json()["items"]) == 1
        assert client.delete(f"/v1/eval/runs/{run['id']}").status_code == 200
        assert client.get(f"/v1/eval/runs/{run['id']}").status_code == 404


def test_evaluation_off_by_default():
    from fastapi.testclient import TestClient

    with TestClient(_client(enabled=False)) as client:
        assert client.post("/v1/eval/runs", json={}).status_code == 404
        assert client.get("/v1/info").json()["evaluation"]["enabled"] is False
