"""The moderation HTTP service.

    MODERATION_CONFIG=config/moderation.toml uvicorn modcascade.service.app:app --workers 1

One worker per GPU: each worker loads its own copy of the models, and the batcher already keeps the GPU busy.
The moderator UI is at /ui: it shows recent decisions and the path each comment took through the cascade.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.resources import files

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from modcascade.common.contract import BatchRequest, BatchResponse, Decision, ModerationRequest
from modcascade.common.settings import Settings, load_settings
from modcascade.routing.audit import FanOutSink, JsonlDecisionSink, RecentDecisions
from modcascade.routing.llm_tier import LLMTier, load_llm_tier
from modcascade.routing.pipeline import ModerationPipeline

logger = logging.getLogger("moderation.service")
_bearer = HTTPBearer(auto_error=False)


@dataclass
class Runtime:
    pipeline: ModerationPipeline
    settings: Settings | None = None
    api_key: str | None = None
    llm: LLMTier | None = None
    scorer: object | None = None  # a BatchingFastScorer, stopped at shutdown
    recent: RecentDecisions | None = None  # what the moderator UI shows


async def _build_runtime(settings: Settings) -> Runtime:
    from modcascade.classifier.tier import FastTier  # torch, only when serving for real
    from modcascade.service.batching import BatchingFastScorer

    task_models = {task.name: task.model for task in settings.tasks}
    tier = await asyncio.to_thread(
        FastTier, task_models, settings.routing.context_model, settings.service.device, settings.service.max_batch_size
    )
    scorer = BatchingFastScorer(tier, settings.service.max_batch_size, settings.service.max_wait_ms)
    scorer.batcher.start()
    llm = load_llm_tier(settings)
    recent = RecentDecisions(settings.service.recent_decisions) if settings.service.recent_decisions else None
    sinks = [s for s in (recent, settings.service.decision_log and JsonlDecisionSink(settings.service.decision_log)) if s]
    sink = FanOutSink(*sinks) if sinks else None
    api_key = os.environ.get(settings.service.api_key_env) or None
    if api_key is None:
        logger.warning("%s is unset: the API accepts unauthenticated requests", settings.service.api_key_env)
    pipeline = ModerationPipeline.from_settings(settings, scorer, llm, sink)
    logger.info("Ready: %s", pipeline.versions)
    return Runtime(pipeline=pipeline, settings=settings, api_key=api_key, llm=llm, scorer=scorer, recent=recent)


def create_app(runtime: Runtime | None = None) -> FastAPI:
    """With no runtime, one is built at startup from $MODERATION_CONFIG. Tests pass their own."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime or await _build_runtime(load_settings())
        try:
            yield
        finally:
            built: Runtime = app.state.runtime
            if built.scorer is not None:
                await built.scorer.batcher.stop()
            if built.llm is not None:
                await built.llm.aclose()

    app = FastAPI(title="Comment moderation", version="0.1.0", lifespan=lifespan)

    def get_runtime(request: Request) -> Runtime:
        return request.app.state.runtime

    def authorize(
        rt: Runtime = Depends(get_runtime), credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)
    ) -> Runtime:
        if rt.api_key is not None and (
            credentials is None or not hmac.compare_digest(credentials.credentials.encode(), rt.api_key.encode())
        ):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong API key")
        return rt

    async def run(rt: Runtime, requests: list[ModerationRequest]) -> list[Decision]:
        try:
            return await rt.pipeline.moderate(requests)
        except Exception:
            logger.exception("Moderation failed for %d comments", len(requests))
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Moderation is unavailable") from None

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(rt: Runtime = Depends(get_runtime)) -> dict:
        return {"status": "ready", "models": rt.pipeline.versions}

    @app.get("/v1/info")
    async def info(rt: Runtime = Depends(authorize)) -> dict:
        pipeline = rt.pipeline
        return {
            "versions": pipeline.versions,
            "tasks": [
                {
                    "name": t.name,
                    "reason": t.reason,
                    "decision_threshold": t.decision_threshold,
                    "escalation_threshold": t.escalation_threshold,
                }
                for t in pipeline.tasks
            ],
            "routing": {"policy": pipeline.policy.name, "context_weight": getattr(pipeline.policy, "weight", 0.0)},
            "human": pipeline.human.model_dump(),
            "llm_enabled": pipeline.llm is not None,
        }

    @app.get("/v1/recent")
    async def recent(limit: int = Query(200, ge=1, le=1000), rt: Runtime = Depends(authorize)) -> dict:
        """Recent decisions with the comments they were about, newest first (in memory, not the audit log)."""
        items = rt.recent.latest(limit) if rt.recent else []
        return {"items": [{"request": r.model_dump(mode="json"), "decision": d.model_dump(mode="json")} for r, d in items]}

    @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    async def ui() -> HTMLResponse:
        """The moderator UI. A static page: it fetches data with the API key the moderator enters."""
        return HTMLResponse(files("modcascade.service").joinpath("ui.html").read_text(encoding="utf-8"))

    @app.post("/v1/moderate", response_model=Decision)
    async def moderate(body: ModerationRequest, rt: Runtime = Depends(authorize)) -> Decision:
        return (await run(rt, [body]))[0]

    @app.post("/v1/moderate/batch", response_model=BatchResponse)
    async def moderate_batch(body: BatchRequest, rt: Runtime = Depends(authorize)) -> BatchResponse:
        return BatchResponse(decisions=await run(rt, body.items))

    return app


app = create_app()
