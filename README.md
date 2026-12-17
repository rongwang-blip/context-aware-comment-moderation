# context-aware-comment-moderation
Cost-efficient comment moderation through context-aware LLM routing. CSE 595 (Fall 2026) project, team 22:
Rong Wang and Felix Shen.

A three-tier moderation cascade: a fast classifier handles most comments, an
LLM reads the thread for escalated ones, and the LLM's least certain cases go
to (simulated) human review.

- **RQ1 (Frontier):** accuracy vs. cost for classifier-only, LLM-only, and hybrid systems.
- **RQ2 (Routing):** at fixed escalation budgets, does confidence + context-sensitivity routing catch more context-dependent errors than confidence-only routing?
- **RQ3 (Context):** does the parent comment improve the LLM enough to justify its extra tokens?

Data: Civil Comments in Context (CCC; Xenos et al., 2021), with a frozen grouped split. **Results and how each
number is produced: [docs/experiments.md](docs/experiments.md).** Methodological decisions:
[docs/decision-log.md](docs/decision-log.md).

## Layout and owners

See [docs/architecture.md](docs/architecture.md) for the system diagram and each tier's interface.

| Path | Owner | Contents |
|---|---|---|
| [src/modcascade/common/](src/modcascade/common/) | joint | Shared data schema, service types ([contract.py](src/modcascade/common/contract.py)), text normalization, config. Change only by agreement. |
| [src/modcascade/classifier/](src/modcascade/classifier/) | Felix | Calibrated fast tier (`toxic-bert`), context-sensitivity estimator (DeBERTa-v3) |
| [src/modcascade/routing/](src/modcascade/routing/) | Felix | Escalation policies, the live cascade, offline budget sweeps (RQ2) |
| [src/modcascade/service/](src/modcascade/service/) | Felix | The moderation HTTP service (FastAPI, dynamic batching) |
| [src/modcascade/data/](src/modcascade/data/) | Felix | Converts the frozen CCC split to the shared JSONL schema |
| [src/modcascade/eval/](src/modcascade/eval/) | joint | Metrics, frontier plots (RQ1), human-tier simulation, error analysis |
| [llm/](llm/) | Rong | LLM tier (its own uv project): policies, prompts, OpenRouter/vLLM client, offline runner (RQ3); plugs into routing via [llm_tier.py](src/modcascade/routing/llm_tier.py) |
| [data/](data/) | Rong | Preprocessing, the grouped stratified split and its frozen manifest |
| [ui/](ui/) | Felix | The moderator UI (React, Tailwind, shadcn/ui); built into the package, so serving needs no Node |
| [experiments/](experiments/) | Rong; Felix | [Validation study](experiments/ccc_validation/) (reasoning, demonstrations, H3 prompt, matched recall); [LLM tuning study](experiments/llm_tuning/) on the train split |
| [docs/](docs/) | joint | [Experiments and results](docs/experiments.md), [usage](docs/usage.md), [architecture](docs/architecture.md), [decision log](docs/decision-log.md) |
| [config/](config/) | — | Service config example and the two OpenRouter LLM profiles |
| [tests/](tests/) | — | `pytest`: routing, service, LLM tier, evaluation |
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

**Processed data:** `data/processed/ccc/{train,validation,test}.jsonl`, from the frozen split in `data/splits/split_manifest.csv`

| field | type | notes |
|---|---|---|
| `id` | str | unique within dataset |
| `text` | str | the comment |
| `label` | int | gold label (1 = toxic) |
| `parent_text` | str \| null | parent comment |
| `headline` | str \| null | article headline (unused for CCC) |
| `prior_comments` | list[str] | earlier comments in thread, oldest first (empty for CCC) |
| `label_with_context` | int \| null | CCC only: label from annotators who saw the parent |
| `label_without_context` | int \| null | CCC only: label from annotators who did not |
| `context_flip` | bool \| null | CCC only: the two labels differ |
| `tox_frac_with_context` | float \| null | CCC only: share of with-context annotators who said toxic |
| `tox_frac_without_context` | float \| null | CCC only: share of without-context annotators who said toxic |

**Classifier predictions:** `results/classifier/{dataset}_{split}.jsonl`

`id`, `p_positive` (calibrated), `confidence` (= max(p, 1-p)), `context_sensitivity` (CCC; null otherwise), `latency_ms`

**LLM predictions:** `results/llm/{model}@{policy}/{dataset}/{split}/{condition}.jsonl`

`id`, `label`, `p_positive` (from label-token logprob), `agreement` (fraction of samples matching `label`; null if not sampled), `reasoning`, `prompt_tokens`, `completion_tokens`, `latency_ms`

Condition names: `comment` and `parent`.

### Key design choice: routing is simulated offline

The LLM runs **once over the full test set per condition**. A routing policy
then just chooses, per comment, whether to use the classifier or the LLM
prediction, and cost is summed from the stored token/latency fields. Budget
and threshold sweeps for RQ1/RQ2 therefore cost no extra GPU time, and the
classifier and LLM tiers can be built independently.
