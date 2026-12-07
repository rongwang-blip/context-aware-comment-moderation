"""The moderation HTTP service.

    MODERATION_CONFIG=config/moderation.toml uvicorn modcascade.service.app:app --workers 1

One worker per GPU: each worker loads its own copy of the models, and the batcher already keeps the GPU busy.
The moderator UI is at /ui: it shows recent decisions and the path each comment took through the cascade.
"""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import Callable
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from modcascade.common.contract import BatchRequest, BatchResponse, Decision, ModerationRequest
from modcascade.common import schema
from modcascade.common.settings import CONFIG_ENV, DISABLED, RuntimeConfig, Settings, load_settings
from modcascade.routing.audit import DecisionStore, FanOutSink, JsonlDecisionSink
from modcascade.routing.llm_tier import LLMProfile, LLMTier, build_tier, load_profiles
from modcascade.routing.pipeline import ModerationPipeline
from modcascade.service.config import ConfigError, ConfigManager, ConfigStore
from modcascade.service.evaluation import EvaluationStore, load_split, run_evaluation

logger = logging.getLogger("moderation.service")
_bearer = HTTPBearer(auto_error=False)


@dataclass
class Runtime:
    pipeline: ModerationPipeline
    settings: Settings | None = None
    api_key: str | None = None
    llm: LLMTier | None = None
    scorer: object | None = None  # a BatchingFastScorer, stopped at shutdown
    store: DecisionStore | None = None  # what the moderator UI shows
    demo_replay: bool = False  # whether the UI may stream dataset comments through the cascade
    demo_task: asyncio.Task | None = None
    config: ConfigManager | None = None  # live configuration, for the UI's config page
    evaluation: EvaluationStore | None = None  # evaluation runs, for the UI's evaluation page
    eval_task: asyncio.Task | None = None
    eval_run: str | None = None


class EvalRequest(BaseModel):
    dataset: Literal["ccc"] = "ccc"
    split: Literal["train", "validation", "test"] = "validation"
    limit: int | None = Field(default=None, ge=1, le=50_000)


class DemoReplay(BaseModel):
    n: int = Field(default=50, ge=1, le=500)
    split: Literal["train", "validation", "test"] = "validation"

# How the demo replay feeds the cascade: a few comments at a time, so the UI fills visibly
DEMO_BATCH = 4
DEMO_DELAY_S = 0.15


STATIC_DIR = Path(__file__).parent / "static"  # the built React UI (ui/ → npm run build)


class RevalidatedStaticFiles(StaticFiles):
    """The UI's files keep stable names across builds, so browsers must check for a newer one on every load:
    no-cache means "revalidate" (a 304 when nothing changed), not "don't cache"."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response
DOCS_DIR = schema.REPO_ROOT / "docs"


async def _build_runtime(settings: Settings, config_path: Path | None = None) -> Runtime:
    from modcascade.classifier.tier import FastTier  # torch, only when serving for real
    from modcascade.service.batching import BatchingFastScorer

    task_models = {task.name: task.model for task in settings.tasks}
    tier = await asyncio.to_thread(
        FastTier, task_models, settings.routing.context_model, settings.service.device, settings.service.max_batch_size
    )
    scorer = BatchingFastScorer(tier, settings.service.max_batch_size, settings.service.max_wait_ms)
    scorer.batcher.start()
    service = settings.service
    llm_profiles = load_profiles(settings.llm)
    store = DecisionStore(service.store or ":memory:", service.store_max_rows if service.store else 1000)
    sink = FanOutSink(store, *([JsonlDecisionSink(service.decision_log)] if service.decision_log else []))
    api_key = os.environ.get(settings.service.api_key_env) or None
    if api_key is None:
        logger.warning("%s is unset: the API accepts unauthenticated requests", settings.service.api_key_env)
    pipeline = ModerationPipeline.from_settings(settings, scorer, None, sink)
    rt = Runtime(
        pipeline=pipeline, settings=settings, api_key=api_key, llm=None, scorer=scorer, store=store,
        demo_replay=service.demo_replay,
        evaluation=EvaluationStore(service.store or ":memory:") if service.evaluation else None,
    )

    rt.config = ConfigManager(
        settings, ConfigStore(service.store or ":memory:"), make_apply(rt, llm_profiles), config_path,
        has_context_model=settings.routing.context_model is not None, llm_profiles=llm_profiles,
    )
    logger.info("Ready: %s", pipeline.versions)
    return rt


def make_apply(rt: Runtime, llm_profiles: dict[str, LLMProfile]) -> Callable[[Settings], None]:
    """How live settings take effect: the pipeline's thresholds and routing, and the selected LLM profile's tier."""

    def apply(effective: Settings) -> None:
        name = RuntimeConfig.from_settings(effective).llm_profile
        current = rt.pipeline.llm_handle
        if name == DISABLED:
            handle = None
        elif current is not None and current.profile.name == name:
            handle = current
        else:
            handle = build_tier(llm_profiles[name], effective)  # may raise: then nothing changes
        rt.pipeline.configure(effective, handle)
        rt.demo_replay = effective.service.demo_replay
        logger.info("Configuration %s applied: LLM %s", RuntimeConfig.from_settings(effective).revision,
                    handle.model if handle else DISABLED)

    return apply


def llm_view(rt: Runtime) -> dict | None:
    """The active LLM model, for the header badge: never credentials."""
    handle = rt.pipeline.llm_handle
    if handle is None:
        return None
    return {"profile": handle.profile.name, "label": handle.profile.label, "model": handle.model,
            "external": handle.profile.external}


def demo_blocked(rt: Runtime) -> str | None:
    """Why the demo can't run now, if it can't: it would send dataset comments to a hosted API."""
    handle = rt.pipeline.llm_handle
    if handle is not None and handle.profile.external:
        return f"Demo comments are off while an external API model ({handle.profile.label}) is active"
    return None


async def _stream_demo(rt: Runtime, requests: list[ModerationRequest]) -> None:
    """Moderates dataset comments a few at a time, as if they were being posted, for the UI's demo button."""
    for start in range(0, len(requests), DEMO_BATCH):
        try:
            await rt.pipeline.moderate(requests[start : start + DEMO_BATCH])
        except Exception:  # noqa: BLE001 -- a failed batch is logged and the demo goes on
            logger.exception("Demo replay batch failed")
        await asyncio.sleep(DEMO_DELAY_S)


def create_app(runtime: Runtime | None = None) -> FastAPI:
    """With no runtime, one is built at startup from $MODERATION_CONFIG. Tests pass their own."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if runtime is None:
            path = Path(os.environ.get(CONFIG_ENV, "")).resolve()
            app.state.runtime = await _build_runtime(load_settings(path), path)
        else:
            app.state.runtime = runtime
        try:
            yield
        finally:
            built: Runtime = app.state.runtime
            for task in (built.demo_task, built.eval_task):
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            if built.scorer is not None:
                await built.scorer.batcher.stop()
            if built.pipeline.llm_handle is not None:
                await built.pipeline.llm_handle.aclose()
            if built.llm is not None:
                await built.llm.aclose()
            if built.store is not None and runtime is None:
                built.store.close()
                if built.config is not None:
                    built.config.store.close()
                if built.evaluation is not None:
                    built.evaluation.close()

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
            "llm": llm_view(rt),
            "store": {"persistent": bool(rt.settings and rt.settings.service.store), "count": rt.store.count() if rt.store else 0},
            "demo": {"enabled": rt.demo_replay, "running": bool(rt.demo_task and not rt.demo_task.done()),
                     "blocked": demo_blocked(rt)},
            "evaluation": {"enabled": rt.evaluation is not None, "running": eval_running(rt)},
        }

    @app.get("/v1/recent")
    async def recent(limit: int = Query(200, ge=1, le=1000), rt: Runtime = Depends(authorize)) -> dict:
        """Stored decisions with the comments they were about, newest first."""
        items = await asyncio.to_thread(rt.store.latest, limit) if rt.store else []
        return {
            "total": rt.store.count() if rt.store else 0,
            "demo_running": bool(rt.demo_task and not rt.demo_task.done()),
            "items": [{"request": r.model_dump(mode="json"), "decision": d.model_dump(mode="json")} for r, d in items],
        }

    @app.delete("/v1/recent")
    async def wipe(rt: Runtime = Depends(authorize)) -> dict:
        """Deletes every stored decision (the UI's "Clear all"). The JSONL audit log, if any, is kept."""
        return {"deleted": await asyncio.to_thread(rt.store.clear) if rt.store else 0}

    @app.post("/v1/demo/replay", status_code=status.HTTP_202_ACCEPTED)
    async def demo_replay(body: DemoReplay, rt: Runtime = Depends(authorize)) -> dict:
        """Streams `n` dataset comments through the cascade in the background (the UI's "Load demo comments")."""
        from modcascade.service.replay import demo_examples, to_request

        if not rt.demo_replay:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Demo replay is off: set service.demo_replay = true")
        if blocked := demo_blocked(rt):
            raise HTTPException(status.HTTP_409_CONFLICT, blocked)
        if rt.demo_task and not rt.demo_task.done():
            raise HTTPException(status.HTTP_409_CONFLICT, "A demo replay is already running")
        try:
            examples = await asyncio.to_thread(demo_examples, "ccc", body.split, body.n)
        except FileNotFoundError as error:
            raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None
        rt.demo_task = asyncio.create_task(_stream_demo(rt, [to_request(e) for e in examples]))
        return {"queued": len(examples)}

    # ── Evaluation ──────────────────────────────────────────────────────────────

    def eval_running(rt: Runtime) -> str | None:
        return rt.eval_run if rt.eval_task and not rt.eval_task.done() else None

    def eval_store(rt: Runtime) -> EvaluationStore:
        if rt.evaluation is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation is off: set service.evaluation = true and restart")
        return rt.evaluation

    @app.post("/v1/eval/runs", status_code=status.HTTP_202_ACCEPTED)
    async def start_eval(body: EvalRequest, rt: Runtime = Depends(authorize)) -> dict:
        """Runs a dataset split through the current cascade in the background and scores it against the gold labels.
        The labels are only used for scoring; the cascade sees each comment as a live site would send it."""
        store = eval_store(rt)
        if eval_running(rt):
            raise HTTPException(status.HTTP_409_CONFLICT, "An evaluation is already running")
        try:
            examples = await asyncio.to_thread(load_split, body.dataset, body.split, body.limit)
        except FileNotFoundError as error:
            raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None
        config = rt.config.effective.model_dump() if rt.config else {"routing_policy": rt.pipeline.policy.name}
        run_id = await asyncio.to_thread(
            store.create, body.dataset, body.split, len(examples), rt.pipeline.versions.get("config", ""), config
        )
        rt.eval_run = run_id
        rt.eval_task = asyncio.create_task(run_evaluation(rt.pipeline, store, run_id, examples))
        rt.eval_task.add_done_callback(lambda t: t.cancelled() or t.exception())  # failures are stored with the run
        return {"id": run_id, "n": len(examples)}

    @app.get("/v1/eval/runs")
    async def list_evals(rt: Runtime = Depends(authorize)) -> dict:
        return {"items": await asyncio.to_thread(eval_store(rt).runs), "running": eval_running(rt)}

    @app.get("/v1/eval/runs/{run_id}")
    async def get_eval(run_id: str, rt: Runtime = Depends(authorize)) -> dict:
        run = await asyncio.to_thread(eval_store(rt).run, run_id)
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such evaluation run")
        return run

    @app.get("/v1/eval/runs/{run_id}/items")
    async def eval_items(
        run_id: str,
        kind: Literal["all", "errors", "false_remove", "missed", "review", "escalated", "flips", "toxic"] = "errors",
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        rt: Runtime = Depends(authorize),
    ) -> dict:
        total, items = await asyncio.to_thread(eval_store(rt).items, run_id, kind, limit, offset)
        return {"total": total, "items": items}

    @app.delete("/v1/eval/runs/{run_id}")
    async def delete_eval(run_id: str, rt: Runtime = Depends(authorize)) -> dict:
        store = eval_store(rt)
        if eval_running(rt) == run_id:
            rt.eval_task.cancel()
            await asyncio.gather(rt.eval_task, return_exceptions=True)
        if not await asyncio.to_thread(store.delete, run_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such evaluation run")
        return {"deleted": run_id}

    # ── Offline experiments (read-only) ─────────────────────────────────────────

    @app.get("/v1/experiments")
    async def experiments(rt: Runtime = Depends(authorize)) -> dict:
        """LLM run progress with LLM-only scores so far, and the result figures. Research feature, like evaluation."""
        from modcascade.service.experiments import experiments_view

        eval_store(rt)  # same switch as the Evaluation page
        return await asyncio.to_thread(experiments_view)

    # ── Live configuration ──────────────────────────────────────────────────────

    def config_manager(rt: Runtime) -> ConfigManager:
        if rt.config is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Live configuration isn't available in this service")
        return rt.config

    def config_view(rt: Runtime, **extra) -> dict:
        view = config_manager(rt).view()
        view["restart_only"]["api_key_required"] = rt.api_key is not None
        return {**view, **extra}

    @app.get("/v1/config")
    async def get_config(rt: Runtime = Depends(authorize)) -> dict:
        """The live settings, the file's values, and the settings that need a restart."""
        return config_view(rt)

    @app.put("/v1/config")
    async def put_config(body: RuntimeConfig, rt: Runtime = Depends(authorize)) -> dict:
        """Saves new live settings as an override of the file's and applies them to the next batch."""
        try:
            config_manager(rt).update(body)
        except ConfigError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
        return config_view(rt)

    @app.post("/v1/config/reset")
    async def reset_config(rt: Runtime = Depends(authorize)) -> dict:
        """Drops the override: the config file's values apply again."""
        try:
            config_manager(rt).reset()
        except ConfigError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
        return config_view(rt)

    @app.post("/v1/config/reload")
    async def reload_config(rt: Runtime = Depends(authorize)) -> dict:
        """Re-reads the config file from disk. An override, if any, still wins."""
        try:
            restart = config_manager(rt).reload()
        except (ConfigError, ValueError, OSError) as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Couldn't reload the config file: {error}") from None
        return config_view(rt, restart_needed=restart)

    @app.get("/v1/config/history")
    async def config_history(limit: int = Query(20, ge=1, le=200), rt: Runtime = Depends(authorize)) -> dict:
        items = await asyncio.to_thread(config_manager(rt).store.history, limit)
        return {"items": [{**i, "runtime": i["runtime"].model_dump()} for i in items]}

    # ── Docs and the UI ─────────────────────────────────────────────────────────

    def doc_files() -> dict[str, Path]:
        """Name → file: the README, then docs/*.md (usage and architecture first)."""
        found = {"readme": schema.REPO_ROOT / "README.md"} if (schema.REPO_ROOT / "README.md").is_file() else {}
        order = {"usage": 0, "architecture": 1}
        for path in sorted(DOCS_DIR.glob("*.md"), key=lambda p: (order.get(p.stem, 9), p.stem)) if DOCS_DIR.is_dir() else []:
            found[path.stem] = path
        return found

    def title_of(path: Path) -> str:
        if path.name == "README.md":
            return "Overview"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return path.stem.replace("-", " ").title()

    @app.get("/v1/docs")
    async def list_docs() -> dict:
        """The project's documentation pages (no key needed: it's the repo's own docs)."""
        return {"items": [{"name": name, "title": title_of(path)} for name, path in doc_files().items()]}

    @app.get("/v1/docs/{name}")
    async def get_doc(name: str) -> dict:
        path = doc_files().get(name)  # only listed names: no paths from the request reach the filesystem
        if path is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such page")
        return {"name": name, "title": title_of(path), "markdown": path.read_text(encoding="utf-8")}

    if DOCS_DIR.is_dir():
        app.mount("/docs-assets", StaticFiles(directory=DOCS_DIR), name="docs-assets")
    # Result figures only (PNGs of aggregate results); created on demand, so the folder may not exist yet
    figures_dir = schema.RESULTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/results-figures", RevalidatedStaticFiles(directory=figures_dir), name="results-figures")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/ui/")

    if (STATIC_DIR / "index.html").is_file():
        app.mount("/ui", RevalidatedStaticFiles(directory=STATIC_DIR, html=True), name="ui")
    else:
        @app.get("/ui", include_in_schema=False)
        async def ui_missing() -> HTMLResponse:
            return HTMLResponse(
                "<p>The UI isn't built. Run <code>npm install && npm run build</code> in <code>ui/</code>.</p>",
                status_code=503,
            )

    @app.post("/v1/moderate", response_model=Decision)
    async def moderate(body: ModerationRequest, rt: Runtime = Depends(authorize)) -> Decision:
        return (await run(rt, [body]))[0]

    @app.post("/v1/moderate/batch", response_model=BatchResponse)
    async def moderate_batch(body: BatchRequest, rt: Runtime = Depends(authorize)) -> BatchResponse:
        return BatchResponse(decisions=await run(rt, body.items))

    return app


app = create_app()
