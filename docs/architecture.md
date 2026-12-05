# Architecture

How a comment moves through the moderation cascade, what each tier's interface is, and where each part lives. The
research experiments and the live service share this code, so the routing rule the RQ2 sweep evaluates is the one the
service runs.

## The cascade

```mermaid
flowchart TD
    REQ["ModerationRequest<br/>comment · parent · thread title · prior comments"]

    subgraph FAST["Fast tier · modcascade.classifier"]
        CLS["Toxicity classifier<br/>comment → p_violation (calibrated)"]
        CS["Context-sensitivity estimator<br/>(parent, comment) → context_sensitivity"]
    end

    ROUTER{"Router · modcascade.routing<br/>score = (1 − confidence) + w × context_sensitivity<br/>score ≥ escalation_threshold?"}

    subgraph LLM["LLM tier · llm/ (plugs in through LLMTier)"]
        JUDGE["Policy text + comment + parent (+ thread)<br/>→ violates, p_violation, reasoning"]
    end

    UNSURE{"LLM uncertainty ≥<br/>uncertainty_threshold?"}

    REQ --> CLS
    REQ --> CS
    CLS --> ROUTER
    CS --> ROUTER
    ROUTER -- "no, p ≥ 0.5" --> REMOVE_FAST["REMOVE<br/>decided by: fast"]
    ROUTER -- "no, p < 0.5" --> ALLOW_FAST["ALLOW<br/>decided by: fast"]
    ROUTER -- "yes: escalate" --> JUDGE
    JUDGE --> UNSURE
    JUDGE -. "error, timeout,<br/>or LLM tier off" .-> REVIEW
    UNSURE -- "no, violates" --> REMOVE_LLM["REMOVE<br/>decided by: llm"]
    UNSURE -- "no, doesn't" --> ALLOW_LLM["ALLOW<br/>decided by: llm"]
    UNSURE -- yes --> REVIEW["REVIEW<br/>decided by: human<br/>(the platform's moderator queue)"]
```

A comment with no text, only a GIF or an image, is allowed without scoring, and the decision says its media wasn't
checked.

**The classifier scores; the router decides.** Models output probabilities, and the thresholds and the policy live
in the config. Changing how much is escalated needs no retraining.

**Escalation isn't only uncertainty.** With `confidence_plus_context`, a comment the classifier is confident about is
still escalated if its verdict probably depends on the parent, which a comment-only model can't see. Comparing this
with `confidence_only` at equal budgets is RQ2.

**Failures never remove a comment.** If the LLM tier errors, times out or is turned off, an escalated comment goes to
review (or is allowed, if `human.on_llm_unavailable = "allow"`).

**Several tasks.** Each task (toxicity now, off-topic later) has its own classifier and thresholds. Across tasks, a
confident violation (REMOVE) beats a doubt (REVIEW), which beats ALLOW.

## Tier interfaces

All types are in [src/modcascade/common/contract.py](../src/modcascade/common/contract.py) (pydantic, no torch).

### Fast tier — [classifier/tier.py](../src/modcascade/classifier/tier.py)

```python
class FastTier:
    def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]: ...   # blocking, batched
    versions: dict[str, str]                                                        # model ids for the audit log

@dataclass
class FastScores:
    p_violation: dict[str, float]        # task → calibrated P(violation)
    context_sensitivity: float | None    # None when there's no parent or no estimator
```

Each model is a folder from `modcascade.classifier.train` or `modcascade.classifier.pretrained` (a Hub model such as
`unitary/toxic-bert`, used as is), with `moderation_card.json` (task, input format, output head, temperature, metrics).
Two-way softmax heads and multi-label sigmoid heads both reduce to a violation log-odds that temperature scaling
calibrates ([calibration.py](../src/modcascade/classifier/calibration.py)). `Scorer` in [model.py](../src/modcascade/classifier/model.py) loads one folder and is also
used by prediction, calibration and the benchmark.

### Router — [routing/policies.py](../src/modcascade/routing/policies.py), [routing/router.py](../src/modcascade/routing/router.py)

```python
class EscalationPolicy(Protocol):
    def score(self, p_violation, context_sensitivity=None) -> np.ndarray: ...   # works on scalars and arrays

ConfidenceOnly()                         # 1 − max(p, 1 − p)
ConfidencePlusContext(weight)            # 1 − max(p, 1 − p) + weight × context_sensitivity

def route_task(task: TaskSpec, p_violation, context_sensitivity, policy) -> TaskScore  # route: allow | remove | escalate
def threshold_for_budget(scores, budget) -> float   # the live threshold that escalates ~budget of comments
```

### LLM tier — interface in [routing/llm_tier.py](../src/modcascade/routing/llm_tier.py), implemented in `llm/`

```python
class LLMTier(Protocol):
    async def judge(self, request: ModerationRequest, task: TaskSpec) -> LLMVerdict: ...
    async def aclose(self) -> None: ...

class LLMVerdict(BaseModel):
    task: str
    violates: bool
    p_violation: float | None      # from the label token's probability
    agreement: float | None        # share of samples agreeing, if sampled
    reasoning: str                 # shown to moderators
    model: str
    prompt_tokens: int
    completion_tokens: int
    error: str | None              # set when the call failed; the verdict is then ignored
```

The service loads it by name: `[llm] enabled = true, factory = "llm.tier:create"`, where `create(settings)` returns an
`LLMTier`; `[llm.options]` in the config reaches it as `settings.llm.options` (vLLM URL, model, context condition).
`llm/` is a uv workspace member, so the service's environment imports it; vLLM itself runs as a separate server.
Several models can be listed as **profiles** (`[[llm.profiles]]`, each a file whose `[llm]` table goes to the factory
unchanged). The live config's `llm_profile` picks one or `disabled`. Each batch holds the tier it started with
(`TierHandle`), so a switch never changes the model under a running request; the replaced tier closes once idle.
Decisions record the model in `model_versions.llm`. `modcascade llm-check` calls a tier on sample comments and checks
its answers against the contract, and
`modcascade.routing.fake_llm` is a stand-in tier for trying the cascade without a model. The implementation guide is
[llm/README.md](../llm/README.md). `task.llm_policy` is the path of the policy text to prompt with. Unsure verdicts go to review:
uncertainty is `1 − max(p, 1 − p)` from `p_violation`, else `1 − agreement` (`policies.llm_uncertainty`).

### Human tier

There is no human-tier code at runtime: a `Decision` with `action = review`, a reason key and an explanation is the
hand-off. The platform puts it in its moderator queue. For the experiments, `eval/human_tier.py` (to do) simulates
reviewers with gold labels: an upper bound, not measured human accuracy (decision log D16).

### Pipeline and service

```python
class ModerationPipeline:                       # routing/pipeline.py
    async def moderate(self, requests: Sequence[ModerationRequest]) -> list[Decision]: ...

class Decision(BaseModel):
    decision_id: str
    comment_id: str
    action: Action                 # allow | remove | review
    reason: str | None             # a community reason key, e.g. "harassment"; None for allow
    decided_by: Tier               # rule | fast | llm | human
    explanation: str | None        # LLM reasoning or a score summary
    scores: list[TaskScore]        # per task: p_violation, confidence, context_sensitivity, escalation_score, route
    llm: list[LLMVerdict]
    latency_ms: float
    model_versions: dict[str, str]
```

| Method | Path | Body → response |
|---|---|---|
| POST | `/v1/moderate` | `ModerationRequest` → `Decision` |
| POST | `/v1/moderate/batch` | `{"items": [ModerationRequest, ...]}` (up to 256) → `{"decisions": [...]}` |
| GET | `/v1/info` | model versions, tasks with their reason keys and thresholds, routing policy, human-tier settings |
| GET | `/v1/recent?limit=200` | stored decisions with their comments, newest first, and the total (for the UI) |
| DELETE | `/v1/recent` | deletes every stored decision (the UI's "Clear all"); the audit log is kept |
| POST | `/v1/demo/replay` | `{"n": 50, "split": "validation"}`: streams dataset comments through the cascade in the background (only with `service.demo_replay = true`) |
| GET | `/v1/config` | live settings, the config file's values, the revision, the settings that need a restart |
| PUT | `/v1/config` | saves new live settings (a `RuntimeConfig`) as an override and applies them to the next batch |
| POST | `/v1/config/reset`, `/v1/config/reload` | drop the override; re-read the config file from disk |
| GET | `/v1/config/history` | recent configuration changes |
| POST | `/v1/eval/runs` | `{"split": "validation"}`: runs the split through the cascade and scores it against gold labels (with `service.evaluation = true`) |
| GET | `/v1/eval/runs`, `/v1/eval/runs/{id}`, `/v1/eval/runs/{id}/items?kind=errors` | runs with their metrics; a run's decisions, filtered |
| DELETE | `/v1/eval/runs/{id}` | deletes a run, cancelling it if it's running |
| GET | `/v1/docs`, `/v1/docs/{name}` | the README and `docs/*.md`, for the UI's docs page (no key needed) |
| GET | `/ui/` | the moderator UI (`/` redirects there) |
| GET | `/healthz`, `/readyz` | liveness and readiness |

Clients send `Authorization: Bearer $MODERATION_API_KEY`. The service gathers comments from concurrent requests into
one GPU batch ([service/batching.py](../src/modcascade/service/batching.py)) and returns 503 if the fast tier fails.
Run one worker per GPU:

```bash
MODERATION_CONFIG=config/moderation.toml uvicorn modcascade.service.app:app --workers 1
```

## Moderator UI

The UI is a React + Tailwind + shadcn/ui app in `ui/`, built into `src/modcascade/service/static/` and served by the
service. It has four pages: Moderation, Evaluation, Configuration and Docs.

**Evaluation** ([service/evaluation.py](../src/modcascade/service/evaluation.py)): a run puts a whole split through the
pipeline with `record=False`, so nothing reaches the moderation store. It stores each decision with its gold label in
SQLite, then computes the metrics. Labels are joined only after the decision, so they can't influence it (decision log
D07). The same code backs `modcascade evaluate`.

**Live configuration** ([service/config.py](../src/modcascade/service/config.py)): `RuntimeConfig` holds the settings
that can change without reloading models. The config file is the base, and edits from the UI are stored in SQLite as an
override with a history of changes. The pipeline swaps its settings whole between batches, so no decision mixes old and
new values. Each decision records the revision it was made under (`model_versions.config`) and the thresholds its
scores were routed with.

`/ui` shows recent decisions and, for each comment, the path it took through the cascade: the fast tier's scores
against their thresholds, the router's escalation arithmetic, the LLM's verdict and reasoning, and which tier decided.
It's one static page ([service/ui.html](../src/modcascade/service/ui.html)) that reads `/v1/recent` with the API key the
moderator enters, if one is needed. Comment text is only ever rendered as text, never as HTML. Decisions and their
comments are kept in SQLite (`service.store`, [routing/audit.py](../src/modcascade/routing/audit.py)) and survive
restarts. **Load demo comments** streams validation comments through the cascade and **Clear all** empties the store;
the JSONL audit log is separate and append-only. How to run it: [usage.md](usage.md).

![Moderator UI](images/moderator-ui.png)

## Research and live paths

| | Research (offline) | Live (service) |
|---|---|---|
| Fast tier | `classifier.predict` writes `results/classifier/*.jsonl` | `FastTier.score` per batch |
| LLM tier | `llm/` runs each context condition over the whole test set once | `LLMTier.judge` per escalated comment |
| Routing | `routing.sweep` ranks the whole test set and escalates the top budget % | `route_task` with the threshold `routing.sweep` fit on validation |
| Human tier | oracle simulation with gold labels | `review` decisions go to the platform's queue |

Both paths call the same `EscalationPolicy.score`.

## Data flow for the experiments

```mermaid
flowchart LR
    RAW["data/raw/CCC.csv"] --> PRE["data/preprocess.py<br/>data/split_data.py"]
    PRE --> MAN["data/splits/split_manifest.csv<br/>(frozen, committed)"]
    RAW --> CONV["modcascade.data.ccc"]
    MAN --> CONV
    CONV --> JSONL["data/processed/ccc/<br/>{train,validation,test}.jsonl"]
    JSONL --> TRAIN["classifier.train"] --> MODELS["models/"]
    MODELS --> PRED["classifier.predict"] --> CPRED["results/classifier/"]
    JSONL --> LLMRUN["llm/ runs"] --> LPRED["results/llm/"]
    CPRED --> SWEEP["routing.sweep"]
    LPRED --> SWEEP
    SWEEP --> OUT["results/routing/ (RQ2)<br/>+ deploy threshold"]
```

## Code layout

| Path | What it is |
|---|---|
| `src/modcascade/common/` | `contract.py` (service types), `schema.py` (research file formats), `settings.py` (config), `text.py` (normalization) |
| `src/modcascade/classifier/` | the fast tier: training, calibration, inference, prediction files, benchmark |
| `src/modcascade/routing/` | policies, router, pipeline, LLM-tier interface, decision log, RQ2 sweep |
| `src/modcascade/service/` | the FastAPI service and the micro-batcher |
| `src/modcascade/eval/` | metrics; frontier plots and the human-tier simulation to come |
| `src/modcascade/data/` | converts the frozen CCC split to the shared JSONL schema |
| `llm/` | the LLM tier, its own uv project (`llm/src/llm`) |
| `data/` | data scripts (preprocessing, split, audit) and the split manifest; raw and processed data are gitignored |
| `config/` | service config example |
| `tests/` | `pytest` with fake tiers |
