"""The HTTP service and the micro-batcher."""

import asyncio

import pytest

from modcascade.routing.audit import RecentDecisions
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


def _client(api_key=None, pipeline=None):
    recent = RecentDecisions(capacity=3)
    pipeline = pipeline or make_pipeline(FakeFast(FAST), sink=recent)
    return create_app(Runtime(pipeline=pipeline, api_key=api_key, recent=recent))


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
        assert client.get("/v1/recent", headers=auth).json() == {"items": []}

        texts = list(FAST)  # 4 comments into a store that keeps 3
        client.post("/v1/moderate/batch", json={"items": [{"comment_id": str(i), "text": t} for i, t in enumerate(texts)]}, headers=auth)
        items = client.get("/v1/recent", headers=auth).json()["items"]
        assert [i["request"]["text"] for i in items] == texts[:0:-1]  # newest first, oldest dropped
        assert items[0]["decision"]["comment_id"] == "3"
        assert client.get("/v1/recent?limit=1", headers=auth).json()["items"][0]["request"]["comment_id"] == "3"

        page = client.get("/ui")  # the page itself holds no data, so it needs no key
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert "innerHTML" not in page.text  # comment text is only ever set as text


def test_service_answers_503_when_the_fast_tier_fails():
    from fastapi.testclient import TestClient

    class Broken(FakeFast):
        async def score(self, requests):
            raise RuntimeError("GPU fell off the bus")

    with TestClient(_client(pipeline=make_pipeline(Broken(FAST)))) as client:
        assert client.post("/v1/moderate", json={"comment_id": "1", "text": "hmm"}).status_code == 503
