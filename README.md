# context-aware-comment-moderation
Cost-efficient comment moderation through context-aware LLM routing.

A three-tier moderation cascade: a fast classifier handles most comments, an
LLM reads the thread for escalated ones, and the LLM's least certain cases go
to (simulated) human review.

- **RQ1 (Frontier):** accuracy vs. throughput for classifier-only, LLM-only, and hybrid systems.
- **RQ2 (Routing):** at fixed escalation budgets, does confidence + context-sensitivity routing catch more context-dependent errors than confidence-only routing?
- **RQ3 (Context):** how much conversational context does the LLM need, and when is it worth the tokens?

## Layout and owners

| Folder | Owner | Contents |
|---|---|---|
| [common/](common/) | joint | Shared schema + JSONL I/O. Change only by agreement. |
| [data/](data/) | joint (B: CCC, A: YNACC) | Download + preprocessing into the shared schema |
| [classifier/](classifier/) | Member B | DeBERTa-v3 fast tier, calibration, context-sensitivity estimator |
| [llm/](llm/) | Member A | vLLM serving, policy prompts, context conditions (RQ3) |
| [routing/](routing/) | Member B | Offline routing policies + escalation-budget sweeps (RQ2) |
| [eval/](eval/) | joint | Metrics, frontier plots (RQ1), human-tier simulation, error analysis |
| [demo/](demo/) | joint | Moderator-view prototype (lowest priority) |
| `results/` | — | Gitignored model outputs |

Run everything from the repo root as modules, e.g. `python -m classifier.train`.

## Shared formats (the parallel-work contract)

Field names live in [common/schema.py](common/schema.py). All files are JSONL, one row per comment, joined on `id`.

**Processed data:** `data/processed/{ccc,ynacc}/{train,dev,test}.jsonl`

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

**Classifier predictions:** `results/classifier/{dataset}_{split}.jsonl`

`id`, `p_positive` (calibrated), `confidence` (= max(p, 1-p)), `context_sensitivity` (CCC; null otherwise), `latency_ms`

**LLM predictions:** `results/llm/{model}/{dataset}/{condition}.jsonl`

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
