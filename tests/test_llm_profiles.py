"""Switching the LLM tier's model at runtime: profiles, model identification, in-flight requests, disabled mode, the
human-review fallback, and keeping credentials and demo comments away from external APIs.

The profile files here are synthetic stand-ins shaped like real ones (OpenRouter base URL, model IDs, an API-key env
var, inference parameters); their factory is a recording tier, so no network or key is needed.
"""

import asyncio
from pathlib import Path

import pytest

from modcascade.common.contract import Action, LLMVerdict, ModerationRequest, Tier
from modcascade.common.settings import DISABLED, Settings, load_settings
from modcascade.routing.audit import DecisionStore
from modcascade.routing.llm_tier import load_profiles
from modcascade.service.app import Runtime, create_app, make_apply
from modcascade.service.config import ConfigError, ConfigManager, ConfigStore
from tests.conftest import FakeFast, make_pipeline

DEEPSEEK = "deepseek/deepseek-v4.1-flash"
QWEN = "qwen/qwen4-max"

# Every tier the recording factory built, so tests can see what each profile's factory received
BUILT: list["RecordingTier"] = []


class RecordingTier:
    """A tier that answers from a word list and remembers the [llm] table its factory got."""

    def __init__(self, settings: Settings):
        self.llm = settings.llm.model_copy(deep=True)
        self.model = str(settings.llm.options["model"])
        self.latency_s = float(settings.llm.options.get("latency_ms", 0)) / 1000
        self.fail = bool(settings.llm.options.get("fail", False))
        self.calls = 0
        self.closed = False
        BUILT.append(self)

    async def judge(self, request: ModerationRequest, task) -> LLMVerdict:
        self.calls += 1
        await asyncio.sleep(self.latency_s)
        if self.fail:
            raise ConnectionError(f"{self.model}: 401 Unauthorized")
        violates = "idiot" in request.text
        return LLMVerdict(task=task.name, violates=violates, p_violation=0.95 if violates else 0.05,
                          reasoning=f"{self.model} judged it", model=self.model, prompt_tokens=42, completion_tokens=7)

    async def aclose(self) -> None:
        self.closed = True


def recording(settings: Settings) -> RecordingTier:
    return RecordingTier(settings)


PROFILE = """\
# Synthetic pilot profile: only its [llm] table is used
[service]
device = "cpu"

[llm]
enabled = true
factory = "tests.test_llm_profiles:recording"
timeout_s = {timeout}
max_concurrency = 4

[llm.options]
base_url = "https://openrouter.ai/api/v1"
model = "{model}"
api_key_env = "OPENROUTER_API_KEY"
api_key = "sk-or-v1-do-not-leak"
temperature = 0.0
max_tokens = 768
top_logprobs = 5
context = "parent"
latency_ms = {latency}
fail = {fail}
extra_body = {{ provider = {{ order = ["{provider}"] }}, reasoning = {{ effort = "low" }} }}
"""

MAIN = """\
[service]
demo_replay = true

[[tasks]]
name = "toxicity"
model = "m"
reason = "harassment"
escalation_threshold = 0.2

[llm]
profile = "{profile}"

[[llm.profiles]]
name = "deepseek-v4.1-flash"
label = "DeepSeek V4.1 Flash"
file = "moderation.deepseek-pilot.toml"

[[llm.profiles]]
name = "qwen4-max"
label = "Qwen4 Max"
file = "moderation.qwen4-pilot.toml"

[[llm.profiles]]
name = "broken"
label = "Broken"
file = "moderation.missing.toml"
"""

# Synthetic comments: p = 0.5 is escalated (threshold 0.2), p = 0.02 is decided by the fast tier
FAST = {"you idiot, honestly": (0.5, None), "a fair point, thanks": (0.5, None), "nice weather": (0.02, None)}


def write_configs(tmp: Path, profile: str = DISABLED, deepseek: dict | None = None, qwen: dict | None = None) -> Path:
    for name, model, provider, extra in (("deepseek", DEEPSEEK, "DeepSeek", deepseek), ("qwen4", QWEN, "Alibaba", qwen)):
        values = {"timeout": 20, "latency": 0, "fail": "false", **(extra or {})}
        (tmp / f"moderation.{name}-pilot.toml").write_text(PROFILE.format(model=model, provider=provider, **values))
    main = tmp / "moderation.toml"
    main.write_text(MAIN.format(profile=profile))
    return main


def runtime(config: Path, db: Path) -> Runtime:
    """The service's own wiring (make_apply, ConfigManager) around a fake fast tier."""
    BUILT.clear()
    settings = load_settings(config)
    profiles = load_profiles(settings.llm)
    store = DecisionStore(":memory:")
    rt = Runtime(pipeline=make_pipeline(FakeFast(FAST), sink=store), settings=settings, store=store, demo_replay=True)
    rt.config = ConfigManager(settings, ConfigStore(db), make_apply(rt, profiles), config, llm_profiles=profiles)
    return rt


def request(text: str) -> ModerationRequest:
    return ModerationRequest(comment_id=text[:12], text=text, parent_text="the parent")


def select(rt: Runtime, profile: str) -> None:
    rt.config.update(rt.config.effective.model_copy(update={"llm_profile": profile}))


def test_profiles_keep_every_inference_parameter(tmp_path):
    profiles = load_profiles(load_settings(write_configs(tmp_path)).llm)
    deepseek = profiles["deepseek-v4.1-flash"]
    assert (deepseek.label, deepseek.model, deepseek.external, deepseek.available) == ("DeepSeek V4.1 Flash", DEEPSEEK, True, True)
    assert deepseek.settings.timeout_s == 20 and deepseek.settings.max_concurrency == 4
    assert deepseek.settings.options["extra_body"] == {"provider": {"order": ["DeepSeek"]}, "reasoning": {"effort": "low"}}
    assert (deepseek.settings.options["temperature"], deepseek.settings.options["max_tokens"]) == (0.0, 768)
    assert profiles["qwen4-max"].model == QWEN
    assert not profiles["broken"].available and "moderation.missing.toml" in profiles["broken"].error

    shown = deepseek.public()["options"]
    assert shown["api_key"] == "•••" and shown["api_key_env"] == "OPENROUTER_API_KEY"
    assert (shown["max_tokens"], shown["top_logprobs"]) == (768, 5)  # inference settings stay visible

    from modcascade.routing.llm_tier import is_secret

    assert all(is_secret(k) for k in ("api_key", "API_KEY", "access_token", "client_secret", "password", "openrouter_apikey"))
    assert not any(is_secret(k) for k in ("max_tokens", "api_key_env", "top_logprobs", "model", "temperature", "keywords"))


async def test_switching_changes_the_backend_model(tmp_path):
    rt = runtime(write_configs(tmp_path), tmp_path / "db.sqlite")
    pipeline = rt.pipeline

    # Disabled: escalated comments go to human review, and decisions say no LLM was used
    off = await pipeline.moderate_one(request("you idiot, honestly"))
    assert (off.action, off.decided_by, off.llm) == (Action.REVIEW, Tier.HUMAN, [])
    assert off.model_versions["llm"] == DISABLED and BUILT == []

    select(rt, "deepseek-v4.1-flash")
    removed = await pipeline.moderate_one(request("you idiot, honestly"))
    assert (removed.action, removed.decided_by) == (Action.REMOVE, Tier.LLM)
    assert removed.llm[0].model == removed.model_versions["llm"] == DEEPSEEK
    assert removed.model_versions["llm_profile"] == "deepseek-v4.1-flash"
    assert removed.model_versions["config"] != off.model_versions["config"]
    # The profile's [llm] table reached its factory unchanged
    assert BUILT[0].llm.options["extra_body"]["provider"] == {"order": ["DeepSeek"]} and BUILT[0].llm.timeout_s == 20

    select(rt, "qwen4-max")
    allowed = await pipeline.moderate_one(request("a fair point, thanks"))
    assert (allowed.action, allowed.decided_by, allowed.llm[0].model) == (Action.ALLOW, Tier.LLM, QWEN)
    await asyncio.sleep(0)
    assert BUILT[0].closed and not BUILT[1].closed  # the replaced model's client is closed

    # Comments the fast tier decides alone never call the LLM, but still record which model was active
    calm = await pipeline.moderate_one(request("nice weather"))
    assert (calm.decided_by, calm.llm, calm.model_versions["llm"]) == (Tier.FAST, [], QWEN)

    select(rt, DISABLED)
    assert pipeline.llm_handle is None
    assert [h["runtime"].llm_profile for h in rt.config.store.history()] == [DISABLED, "qwen4-max", "deepseek-v4.1-flash"]


async def test_in_flight_comments_finish_on_the_model_they_started_with(tmp_path):
    rt = runtime(write_configs(tmp_path, deepseek={"latency": 200}), tmp_path / "db.sqlite")
    select(rt, "deepseek-v4.1-flash")
    deepseek = BUILT[-1]

    in_flight = asyncio.create_task(rt.pipeline.moderate_one(request("you idiot, honestly")))
    await asyncio.sleep(0.05)  # now waiting on DeepSeek
    select(rt, "qwen4-max")
    assert not deepseek.closed  # not closed under a running request

    after = await rt.pipeline.moderate_one(request("you idiot, honestly"))
    before = await in_flight
    assert before.llm[0].model == DEEPSEEK and before.model_versions["llm"] == DEEPSEEK
    assert after.llm[0].model == QWEN
    await asyncio.sleep(0)
    assert deepseek.closed  # closed once its last request finished


async def test_failing_model_falls_back_to_human_review(tmp_path):
    rt = runtime(write_configs(tmp_path, qwen={"fail": "true"}), tmp_path / "db.sqlite")
    select(rt, "qwen4-max")
    decision = await rt.pipeline.moderate_one(request("you idiot, honestly"))
    assert (decision.action, decision.decided_by) == (Action.REVIEW, Tier.HUMAN)
    assert decision.llm[0].error and "401" in decision.llm[0].error
    assert decision.llm[0].model == decision.model_versions["llm"] == QWEN


def test_unavailable_or_unknown_profiles_are_refused(tmp_path):
    rt = runtime(write_configs(tmp_path), tmp_path / "db.sqlite")
    for name in ("broken", "gpt-9"):
        with pytest.raises(ConfigError):
            select(rt, name)
    assert rt.pipeline.llm_handle is None and rt.config.effective.llm_profile == DISABLED


def test_a_profile_that_cannot_start_leaves_the_service_up_with_the_llm_off(tmp_path):
    rt = runtime(write_configs(tmp_path, profile="broken"), tmp_path / "db.sqlite")
    assert rt.pipeline.llm_handle is None and "broken" in rt.config.llm_problem


def test_selection_survives_a_restart(tmp_path):
    config, db = write_configs(tmp_path), tmp_path / "db.sqlite"
    select(runtime(config, db), "qwen4-max")
    restarted = runtime(config, db)
    assert restarted.pipeline.llm_handle.model == QWEN


def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import modcascade.service.replay as replay_module

    monkeypatch.setattr(replay_module, "demo_examples", lambda dataset, split, n: [])
    rt = runtime(write_configs(tmp_path), tmp_path / "db.sqlite")
    with TestClient(create_app(rt)) as client:
        assert client.get("/v1/info").json()["llm"] is None
        view = client.get("/v1/config").json()
        assert [p["label"] for p in view["llm_profiles"]] == ["DeepSeek V4.1 Flash", "Qwen4 Max", "Broken"]
        assert view["effective"]["llm_profile"] == DISABLED
        assert client.post("/v1/demo/replay", json={"n": 1}).status_code == 202  # no external model: fine

        edited = {**view["effective"], "llm_profile": "deepseek-v4.1-flash"}
        view = client.put("/v1/config", json=edited).json()
        assert view["effective"]["llm_profile"] == "deepseek-v4.1-flash"
        info = client.get("/v1/info").json()
        assert info["llm"] == {"profile": "deepseek-v4.1-flash", "label": "DeepSeek V4.1 Flash", "model": DEEPSEEK, "external": True}

        # External API model: no demo comments sent to it
        assert "external API" in info["demo"]["blocked"]
        blocked = client.post("/v1/demo/replay", json={"n": 1})
        assert blocked.status_code == 409 and "DeepSeek" in blocked.json()["detail"]

        decision = client.post("/v1/moderate", json={"comment_id": "s1", "text": "you idiot, honestly"}).json()
        assert decision["llm"][0]["model"] == DEEPSEEK
        stored = client.get("/v1/recent").json()["items"][0]["decision"]
        assert stored["model_versions"]["llm"] == DEEPSEEK  # kept in the history

        assert client.put("/v1/config", json={**edited, "llm_profile": "broken"}).status_code == 422

        # Credentials stay on the backend
        for path in ("/v1/config", "/v1/info", "/v1/config/history", "/v1/recent"):
            assert "sk-or-v1-do-not-leak" not in client.get(path).text, path
