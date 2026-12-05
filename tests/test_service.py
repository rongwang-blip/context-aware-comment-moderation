"""The HTTP service and the micro-batcher."""

import asyncio
import time

import pytest

from modcascade.routing.audit import DecisionStore
from modcascade.service.app import Runtime, create_app
from modcascade.service.batching import BatchingFastScorer, MicroBatcher
from tests.conftest import FakeFast, make_pipeline

FAST = {"you are an idiot": (0.97, None), "nice article": (0.02, None), "hmm": (0.5, None), "I think the ending was rushed": (0.1, None)}


class _SyncFast(FakeFast):
    """A fast tier with the blocking interface, as FastTier has."""

    def score(self, requests):
        return self.score_sync(requests)


async def test_batcher_merges_concurrent_requests():
    batcher = MicroBatcher(lambda items: [x * 2 for x in items], max_batch=8, max_wait_ms=50)
    batcher.start()
    try:
        results = await asyncio.gather(*(batcher.submit_many([i, i + 100]) for i in range(4)))
    finally:
        await batcher.stop()
    assert results == [[0, 200], [2, 202], [4, 204], [6, 206]]


async def test_batcher_hands_errors_to_callers():
    def broken(items):
        raise ValueError("CUDA out of memory")

    batcher = MicroBatcher(broken, max_batch=4, max_wait_ms=1)
    batcher.start()
    try:
        with pytest.raises(ValueError):
            await batcher.submit_many([1, 2])
    finally:
        await batcher.stop()


async def test_batching_scorer_scores_in_shared_batches():
    fast = _SyncFast(FAST)
    scorer = BatchingFastScorer(fast, max_batch=32, max_wait_ms=50)
    scorer.batcher.start()
    pipeline = make_pipeline(scorer)
    try:
        await asyncio.gather(*(pipeline.moderate_one(_req(t, str(i))) for i, t in enumerate(FAST)))
    finally:
        await scorer.batcher.stop()
    assert fast.calls == [4]


def _req(text, comment_id="1"):
    from modcascade.common.contract import ModerationRequest

    return ModerationRequest(comment_id=comment_id, text=text)


def _client(api_key=None, pipeline=None, demo=False):
    store = DecisionStore(":memory:", max_rows=3)
    pipeline = pipeline or make_pipeline(FakeFast(FAST), sink=store)
    return create_app(Runtime(pipeline=pipeline, api_key=api_key, store=store, demo_replay=demo))


def test_service_endpoints():
    from fastapi.testclient import TestClient

    with TestClient(_client(api_key="s3cret")) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200
        body = {"comment_id": "1", "text": "you are an idiot"}
        assert client.post("/v1/moderate", json=body).status_code == 401
        assert client.post("/v1/moderate", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401

        auth = {"Authorization": "Bearer s3cret"}
        decision = client.post("/v1/moderate", json=body, headers=auth).json()
        assert (decision["action"], decision["decided_by"], decision["reason"]) == ("remove", "fast", "harassment")

        batch = {"items": [{"comment_id": str(i), "text": t} for i, t in enumerate(FAST)]}
        actions = [d["action"] for d in client.post("/v1/moderate/batch", json=batch, headers=auth).json()["decisions"]]
        assert actions == ["remove", "allow", "review", "allow"]

        assert client.post("/v1/moderate", json={"comment_id": "1"}, headers=auth).status_code == 422
        assert client.post("/v1/moderate/batch", json={"items": []}, headers=auth).status_code == 422
        info = client.get("/v1/info", headers=auth).json()
        assert info["tasks"] == [
            {"name": "toxicity", "reason": "harassment", "decision_threshold": 0.5, "escalation_threshold": 0.2}
        ]
        assert info["routing"] == {"policy": "confidence_only", "context_weight": 0.0}
        assert info["human"]["uncertainty_threshold"] == 0.2


def test_recent_decisions_and_ui():
    from fastapi.testclient import TestClient

    with TestClient(_client(api_key="k")) as client:
        auth = {"Authorization": "Bearer k"}
        assert client.get("/v1/recent").status_code == 401
        assert client.get("/v1/recent", headers=auth).json() == {"total": 0, "demo_running": False, "items": []}

        texts = list(FAST)  # 4 comments into a store that keeps 3
        client.post("/v1/moderate/batch", json={"items": [{"comment_id": str(i), "text": t} for i, t in enumerate(texts)]}, headers=auth)
        items = client.get("/v1/recent", headers=auth).json()["items"]
        assert [i["request"]["text"] for i in items] == texts[:0:-1]  # newest first, oldest dropped
        assert items[0]["decision"]["comment_id"] == "3"
        assert client.get("/v1/recent?limit=1", headers=auth).json()["items"][0]["request"]["comment_id"] == "3"

        assert client.delete("/v1/recent").status_code == 401
        assert client.delete("/v1/recent", headers=auth).json() == {"deleted": 3}
        assert client.get("/v1/recent", headers=auth).json()["total"] == 0

        page = client.get("/ui/")  # the built React app; it holds no data, so it needs no key
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert '<div id="root">' in page.text
        # Stable file names: browsers must revalidate, or they'd keep an old UI after an update
        assert page.headers["cache-control"] == "no-cache"
        asset = next(part.split('"')[0] for part in page.text.split('src="/ui/')[1:] if part.split('"')[0].endswith(".js"))
        script = client.get(f"/ui/{asset}")
        assert script.status_code == 200 and script.headers["cache-control"] == "no-cache"
        assert client.get(f"/ui/{asset}", headers={"If-None-Match": script.headers["etag"]}).status_code == 304
        assert client.get("/", follow_redirects=False).headers["location"] == "/ui/"


def test_service_answers_503_when_the_fast_tier_fails():
    from fastapi.testclient import TestClient

    class Broken(FakeFast):
        async def score(self, requests):
            raise RuntimeError("GPU fell off the bus")

    with TestClient(_client(pipeline=make_pipeline(Broken(FAST)))) as client:
        assert client.post("/v1/moderate", json={"comment_id": "1", "text": "hmm"}).status_code == 503


def test_store_survives_reopening_and_keeps_the_newest(tmp_path):
    path = tmp_path / "moderation.db"
    pipeline = make_pipeline(FakeFast(FAST))
    decisions = asyncio.run(pipeline.moderate([_req(t, str(i)) for i, t in enumerate(FAST)]))
    requests = [_req(t, str(i)) for i, t in enumerate(FAST)]

    store = DecisionStore(path, max_rows=3)
    asyncio.run(store.record(requests, decisions))
    store.close()

    reopened = DecisionStore(path, max_rows=3)
    latest = reopened.latest()
    assert reopened.count() == 3
    assert [r.comment_id for r, _ in latest] == ["3", "2", "1"]
    assert latest[0][1].decision_id == decisions[3].decision_id
    assert reopened.clear() == 3 and reopened.count() == 0


def test_demo_replay(monkeypatch):
    from fastapi.testclient import TestClient

    import modcascade.service.app as app_module
    import modcascade.service.replay as replay_module

    examples = [{"id": str(i), "text": t, "parent_text": None, "label": 1} for i, t in enumerate(FAST)]
    monkeypatch.setattr(replay_module, "demo_examples", lambda dataset, split, n: examples[:n])
    monkeypatch.setattr(app_module, "DEMO_DELAY_S", 0)

    with TestClient(_client(demo=False)) as client:
        assert client.post("/v1/demo/replay", json={"n": 2}).status_code == 404
        assert client.get("/v1/info").json()["demo"] == {"enabled": False, "running": False, "blocked": None}

    with TestClient(_client(demo=True)) as client:
        assert client.post("/v1/demo/replay", json={"n": 0}).status_code == 422
        assert client.post("/v1/demo/replay", json={"n": 2}).json() == {"queued": 2}
        for _ in range(50):
            body = client.get("/v1/recent").json()
            if not body["demo_running"]:
                break
            time.sleep(0.02)
        assert body["total"] == 2
        assert {i["request"]["comment_id"] for i in body["items"]} == {"0", "1"}
        assert "label" not in body["items"][0]["request"]  # gold labels never reach the service


def _config_client(tmp_path, *, has_context_model=True):
    """A service whose live config is managed like the real one's, persisted in a SQLite file."""
    from modcascade.common.settings import Settings
    from modcascade.service.config import ConfigManager, ConfigStore

    config = tmp_path / "moderation.toml"
    config.write_text(
        '[[tasks]]\nname = "toxicity"\nmodel = "m"\nreason = "harassment"\nescalation_threshold = 0.2\n'
        '[routing]\npolicy = "confidence_only"\n'
    )
    from modcascade.common.settings import load_settings

    settings = load_settings(config)
    store = DecisionStore(":memory:")
    pipeline = make_pipeline(FakeFast(FAST), sink=store)
    rt = Runtime(pipeline=pipeline, store=store, settings=settings)

    def apply(effective: Settings) -> None:
        pipeline.configure(effective)
        rt.demo_replay = effective.service.demo_replay

    rt.config = ConfigManager(settings, ConfigStore(tmp_path / "db.sqlite"), apply, config, has_context_model)
    return create_app(rt), config


def test_live_config_update_reset_and_reload(tmp_path):
    from fastapi.testclient import TestClient

    app, config_file = _config_client(tmp_path)
    with TestClient(app) as client:
        view = client.get("/v1/config").json()
        assert view["source"] == "file" and view["effective"] == view["file"]
        assert view["effective"]["tasks"]["toxicity"]["escalation_threshold"] == 0.2
        assert view["restart_only"]["api_key_required"] is False
        first = view["revision"]

        # "hmm" has p = 0.5: escalated (to review) at threshold 0.2, decided by the fast tier at 0.6
        assert client.post("/v1/moderate", json={"comment_id": "1", "text": "hmm"}).json()["action"] == "review"
        edited = {**view["effective"], "tasks": {"toxicity": {**view["effective"]["tasks"]["toxicity"], "escalation_threshold": 0.6}}}
        view = client.put("/v1/config", json=edited).json()
        assert view["source"] == "override" and view["revision"] != first
        decision = client.post("/v1/moderate", json={"comment_id": "2", "text": "hmm"}).json()
        assert (decision["action"], decision["decided_by"]) == ("remove", "fast")
        assert decision["model_versions"]["config"] == view["revision"]
        assert decision["scores"][0]["escalation_threshold"] == 0.6

        bad = {**edited, "tasks": {"other": edited["tasks"]["toxicity"]}}
        assert client.put("/v1/config", json=bad).status_code == 422
        assert client.put("/v1/config", json={**edited, "context_weight": -1}).status_code == 422
        assert client.put("/v1/config", json={**edited, "surprise": 1}).status_code == 422

        # Reload re-reads the file; the override still wins
        config_file.write_text(config_file.read_text().replace("escalation_threshold = 0.2", "escalation_threshold = 0.3"))
        view = client.post("/v1/config/reload").json()
        assert view["file"]["tasks"]["toxicity"]["escalation_threshold"] == 0.3
        assert view["effective"]["tasks"]["toxicity"]["escalation_threshold"] == 0.6

        view = client.post("/v1/config/reset").json()
        assert view["source"] == "file" and view["effective"]["tasks"]["toxicity"]["escalation_threshold"] == 0.3
        assert [h["action"] for h in client.get("/v1/config/history").json()["items"]] == ["reset", "reload", "update"]


def test_live_config_override_survives_restart(tmp_path):
    from fastapi.testclient import TestClient

    app, _ = _config_client(tmp_path)
    with TestClient(app) as client:
        edited = client.get("/v1/config").json()["effective"]
        edited["human"]["uncertainty_threshold"] = 0.1
        client.put("/v1/config", json=edited)

    app, _ = _config_client(tmp_path)  # a new service on the same database
    with TestClient(app) as client:
        view = client.get("/v1/config").json()
        assert view["source"] == "override" and view["effective"]["human"]["uncertainty_threshold"] == 0.1


def test_context_policy_needs_a_context_model(tmp_path):
    from fastapi.testclient import TestClient

    app, _ = _config_client(tmp_path, has_context_model=False)
    with TestClient(app) as client:
        edited = {**client.get("/v1/config").json()["effective"], "routing_policy": "confidence_plus_context"}
        response = client.put("/v1/config", json=edited)
        assert response.status_code == 422 and "context model" in response.json()["detail"]


def test_docs_pages():
    from fastapi.testclient import TestClient

    with TestClient(_client()) as client:
        names = [d["name"] for d in client.get("/v1/docs").json()["items"]]
        assert names[:3] == ["readme", "usage", "architecture"]
        assert client.get("/v1/docs").json()["items"][0]["title"] == "Overview"
        usage = client.get("/v1/docs/usage").json()
        assert usage["title"] == "Usage" and usage["markdown"].startswith("# Usage")
        assert client.get("/v1/docs/..%2Fpyproject").status_code == 404
        assert client.get("/v1/docs/nope").status_code == 404
        assert client.get("/docs-assets/images/moderator-ui.png").headers["content-type"] == "image/png"
