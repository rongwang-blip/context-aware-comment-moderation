# Context-Aware Comment Moderation

**When should a moderation system ask a language model for a second opinion?** We built a working prototype that scores a reply, chooses whether to send it to an LLM, and routes uncertain cases to a moderator. We split 9,750 replies from *Civil Comments in Context* by conversation for training, validation and testing.

[**Full paper (PDF, 10 pages)**](docs/paper.pdf) · [Rong Wang’s contributions](#my-contributions) · [Results](#held-out-results) · [Demo](#moderator-demo) · [Code map](#layout-and-owners)

**Tuning the classifier changed the conclusion.** In our validation study, selective LLM review improved macro-F1 in 19 of 20 repeats against the default classifier. Once we tuned the classifier’s cutoff on the training folds, review improved the score only once.

![LLM review versus a classifier using the same replies. At a fixed cutoff it won 19 times and lost once. With a tuned cutoff it won once, tied twice and lost 17 times.](docs/images/review-stability.svg)

Each column pairs the same conversation split across the two baselines. We reused the validation set across repeats. [Study design](experiments/ccc_validation/h3/README.md#a-broad-band-is-sensitive-to-the-baseline) · [Source data](experiments/ccc_validation/h3/tables/stability.csv) · [Verify the counts](#verify-the-counts)

## My contributions

I’m **Rong Wang**. I led the data preparation, LLM integration and validation study.

- **Data quality.** I [prepared the dataset](data/README.md) and [split replies by conversation](data/split_data.py) so that replies from one thread stayed in the same split.
- **LLM integration.** I wrote the [prompts and response parser](llm/src/llm/prompts.py), connected DeepSeek and Qwen through an [OpenAI-compatible client](llm/src/llm/tier.py), and tested the [LLM interface](tests/test_llm_tier.py).
- **Evaluation.** I audited [six configurations](experiments/ccc_validation/h3/tables/coverage.csv) across 1,950 replies. Of 11,700 planned decisions, 44 outputs were invalid and 12 requests were deferred. I compared the six settings on the [1,898 replies all six labeled](experiments/ccc_validation/h3/README.md#why-the-denominator-matters), then checked how the choice of baseline affected the result.

**Team and authorship.** Felix Shen built the classifier, context model, router, service and moderator UI. We analyzed errors and wrote the [paper](docs/paper.pdf) together for Natural Language Processing at the University of Michigan (CSE 595, Fall 2026). [Detailed division of work](#layout-and-owners)

## Held-out results

On the separate **2,216-reply test set**, we sent the least confident 10% of decisions to DeepSeek. Letting it replace the classifier’s decision cleared **39 false alarms** and introduced **31 new ones**. We also tested a narrower rule selected on validation that only lets the LLM clear existing flags.

| Decision rule | Macro-F1 | 95% bootstrap interval |
|---|---:|---:|
| Calibrated Toxic-BERT alone | 0.612 | 0.562–0.660 |
| Let DeepSeek replace either decision | 0.614 | 0.565–0.664 |
| Let DeepSeek clear flags only | 0.640 | 0.579–0.703 |

Macro-F1 weights the two classes equally. Only 25 test replies carried a toxic label, so the higher score for clearing flags needs confirmation. Both LLM rows use the same 222 replies and the same comment-only prompt. [Full comparison, §4.3 and Table 2](docs/paper.pdf) · [Model and token costs](docs/experiments.md#results-with-real-llms-deepseek-v41-flash-and-qwen4-max)

**Did the parent comment help?** On the full test set, including the parent increased token use by 29% for DeepSeek and 26% for Qwen. Neither standalone model improved its macro-F1 under the final prompt.

**What would I test next?** We simulated perfect human review with dataset labels. I would ask moderators to try both workflows on archived comments and measure review time, corrections and missed violations.

## How the service works

```mermaid
flowchart TD
    A["Reply and optional parent"] --> B["Toxic-BERT scores the reply"]
    B --> C{"Escalate for review?"}
    C -->|No| D["Use classifier decision"]
    C -->|Yes| E{"LLM available and confident?"}
    E -->|Yes| F["Use LLM decision"]
    E -->|No| G["Moderator queue"]
```

The diagram shows the replacement rule with the default fallback. The router can also use a prediction of how much the parent changes the meaning of the reply. [Architecture and failure handling](docs/architecture.md) · [LLM configuration](llm/README.md) · [Experiment decisions](docs/decision-log.md)

## Moderator demo

<details>
<summary>View the dashboard screenshot (includes offensive sample comments)</summary>

This example uses a stand-in LLM to illustrate how a comment reaches the review queue. The model scores above come from separate experiments.

![Moderator dashboard with a selected reply and its path from classifier to human review](docs/images/moderator-ui.png)

</details>

From the repository root, use Python 3.12+ and [uv](https://docs.astral.sh/uv/). The first setup downloads the dataset and classifier. The bundled UI runs without Node.js or a paid model key.

```bash
uv sync --extra ml --extra serve --extra eval
uv run --no-sync modcascade setup --skip-context-model
uv run --no-sync modcascade serve
```

Open [the local dashboard](http://localhost:8000/ui/) and select **Load demo comments**. This quickstart skips context-model training. The LLM starts disabled, so escalated replies go to the moderator queue. [Full setup and troubleshooting](docs/usage.md)

## Verify the counts

Run these commands separately from the repository root. The first uses only the Python standard library and the checked-in aggregate tables. The second exercises the LLM integration with mocked responses.

```bash
python docs/check_results.py
uv run pytest tests/test_llm_tier.py
```

The [validation replay](experiments/ccc_validation/h3/README.md#reproduction) requires the original local prediction files. The [test protocol](docs/experiments.md) explains how to collect predictions and compare routing policies.

## Layout and owners

<details>
<summary>File ownership and code entry points</summary>

See [docs/architecture.md](docs/architecture.md) for the system diagram and the interfaces between stages.

| Path | Owner | Contents |
|---|---|---|
| [src/modcascade/common/](src/modcascade/common/) | joint | Shared data schema, service types ([contract.py](src/modcascade/common/contract.py)), text normalization, config. |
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

</details>

<details>
<summary>Data formats and offline evaluation</summary>

[The data guide](data/README.md) explains preprocessing. Field names live in [schema.py](src/modcascade/common/schema.py). All files are JSONL, one row per comment, joined on `id`.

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

### Offline routing

The LLM runs **once over the full test set per condition**. A routing policy
then just chooses, per comment, whether to use the classifier or the LLM
prediction, and cost is summed from the stored token/latency fields. Budget
and threshold sweeps for RQ1/RQ2 therefore cost no extra GPU time, and the
classifier and LLM tiers can be built independently.

</details>
