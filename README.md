# context-aware-comment-moderation
Cost-efficient comment moderation through context-aware LLM routing.

A three-tier moderation cascade: a fast classifier handles most comments, an
LLM reads the thread for escalated ones, and the LLM's least certain cases go
to (simulated) human review.

- **RQ1 (Frontier):** accuracy vs. throughput for classifier-only, LLM-only, and hybrid systems.
- **RQ2 (Routing):** at fixed escalation budgets, does confidence + context-sensitivity routing catch more context-dependent errors than confidence-only routing?
- **RQ3 (Context):** how much conversational context does the LLM need, and when is it worth the tokens?

## Layout and owners

See [docs/architecture.md](docs/architecture.md) for the system diagram and each tier's interface.

| Path | Owner | Contents |
|---|---|---|
| [src/modcascade/common/](src/modcascade/common/) | joint | Shared data schema, service types ([contract.py](src/modcascade/common/contract.py)), text normalization, config. Change only by agreement. |
| [src/modcascade/classifier/](src/modcascade/classifier/) | Member B | DeBERTa-v3 fast tier, calibration, context-sensitivity estimator |
| [src/modcascade/routing/](src/modcascade/routing/) | Member B | Escalation policies, the live cascade, offline budget sweeps (RQ2) |
| [src/modcascade/service/](src/modcascade/service/) | Member B | The moderation HTTP service (FastAPI, dynamic batching) |
| [src/modcascade/data/](src/modcascade/data/) | Member B | Converts the frozen CCC split to the shared JSONL schema |
| [src/modcascade/eval/](src/modcascade/eval/) | joint | Metrics, frontier plots (RQ1), human-tier simulation, error analysis |
| [llm/](llm/) | Member A | LLM tier (its own uv project): vLLM serving, policy prompts, context conditions (RQ3); plugs into routing via [llm_tier.py](src/modcascade/routing/llm_tier.py) |
| [data/](data/) | Member A | Preprocessing, the grouped stratified split and its frozen manifest |
| [ui/](ui/) | Member B | The moderator UI (React, Tailwind, shadcn/ui); built into the package, so serving needs no Node |
| [docs/](docs/) | joint | [Usage](docs/usage.md) and [architecture](docs/architecture.md) |
| [config/](config/) | — | Service config example |
| [tests/](tests/) | — | `pytest`: routing, service, preprocessing |
| `models/`, `results/`, `checkpoints/` | — | Gitignored model folders and outputs |

## Quickstart

```bash
uv sync --extra ml --extra serve --extra eval
uv run modcascade doctor     # checks this machine and says how to fix what's missing
uv run modcascade setup      # data, the toxic-bert fast tier, config/moderation.toml
uv run modcascade serve      # backend + UI: open http://localhost:8000/ui/ and click "Load demo comments"
```

**[docs/usage.md](docs/usage.md)** covers everything you can run: the service and UI, the research workflow,
tests and troubleshooting.

## System

```text
Comment platform ──HTTP──▶ modcascade.service ──▶ modcascade.routing.pipeline
                                                    ├─ fast tier: calibrated classifiers + context estimator
                                                    ├─ escalate? routing.policies (the same rule the RQ2 sweep evaluates)
                                                    ├─ LLM tier for escalated comments (llm/, via routing/llm_tier.py)
                                                    └─ human review for unsure or failed LLM verdicts
                                                 ◀── Decision: allow | remove | review, reason key, explanation
```

The moderator UI at `/ui` shows each comment's path through the cascade
([docs/architecture.md](docs/architecture.md#moderator-ui)).

## Shared formats (the parallel-work contract)

Field names live in [schema.py](src/modcascade/common/schema.py). All files are JSONL, one row per comment, joined on `id`.

**Processed data:** `data/processed/{ccc,ynacc}/{train,validation,test}.jsonl`, from the frozen split in `data/splits/split_manifest.csv`

| field | type | notes |
|---|---|---|
| `id` | str | unique within dataset |
| `text` | str | the comment |
| `label` | int | gold label (1 = toxic / off-topic) |
| `parent_text` | str \| null | parent comment |
| `headline` | str \| null | article headline (YNACC) |
| `prior_comments` | list[str] | earlier comments in thread, oldest first |
| `label_with_context` | int \| null | CCC only: label from annotators who saw the parent |
| `label_without_context` | int \| null | CCC only: label from annotators who did not |
| `context_flip` | bool \| null | CCC only: the two labels differ |
| `tox_frac_with_context` | float \| null | CCC only: share of with-context annotators who said toxic |
| `tox_frac_without_context` | float \| null | CCC only: share of without-context annotators who said toxic |

**Classifier predictions:** `results/classifier/{dataset}_{split}.jsonl`

`id`, `p_positive` (calibrated), `confidence` (= max(p, 1-p)), `context_sensitivity` (CCC; null otherwise), `latency_ms`

**LLM predictions:** `results/llm/{model}/{dataset}/{split}/{condition}.jsonl`

`id`, `label`, `p_positive` (from label-token logprob), `agreement` (fraction of samples matching `label`; null if not sampled), `reasoning`, `prompt_tokens`, `completion_tokens`, `latency_ms`

Condition names: `comment`, `parent` (CCC), `headline`, `thread` (YNACC).

### Key design choice: routing is simulated offline

The LLM runs **once over the full test set per condition**. A routing policy
then just chooses, per comment, whether to use the classifier or the LLM
prediction, and cost is summed from the stored token/latency fields. Budget
and threshold sweeps for RQ1/RQ2 therefore cost no extra GPU time, and the
classifier and LLM tiers can be built independently.

## Schedule (compressed: presentation Dec 7/9, report Dec 16)

| Dates | Member A (LLM) | Member B (classifier / routing) |
|---|---|---|
| Dec 3–4 | YNACC go/no-go, vLLM smoke test, policy prompts | CCC preprocessing, DeBERTa training |
| Dec 5–6 | Full CCC test runs (`comment`, `parent`) | Calibration, context-sensitivity estimator, routing sweep |
| Dec 6–7 | **Joint:** first frontier plot + RQ2 result for slides | |
| Dec 8–12 | YNACC conditions, sampling/agreement, comparison model | Throughput benchmarks, human-tier simulation |
| Dec 12–16 | **Joint:** error analysis, report; demo only if time allows | |

**Cut order if behind:** (1) demo, (2) general instruction-tuned comparison
model, (3) full YNACC context grid (keep `comment` vs `headline`). CCC alone
answers all three RQs.
