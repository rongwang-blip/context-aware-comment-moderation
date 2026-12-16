# Action items: Member A (LLM tier)

Updated Dec 6. Presentation Dec 7/9; report Dec 16. Results so far and how the experiments work:
[experiments.md](experiments.md). All commands: [usage.md](usage.md).

## Where things stand

- **Done:**
  - the fast tier (`toxic-bert`, calibrated) and the context-sensitivity model;
  - routing, the service and the UI, including the LLM model selector with your DeepSeek and Qwen profiles;
  - evaluation runs, and RQ2 with confidence intervals;
  - the RQ1 frontier and the human-tier curve, so far with an *ideal* second tier;
  - fast-tier throughput.
- **Waiting on LLM results:** RQ1 with real accuracy and cost, RQ3, the human-tier curve with the LLM's uncertainty,
  and the final test evaluation. Your prompt, parser and profiles are merged into `main`.

## 1. Update your copy (do first)

Commit anything local in `llm/` first, then:

```bash
git pull
uv sync --extra ml --extra serve --extra eval
uv run modcascade setup --force
```

`setup --force` rewrites your `config/moderation.toml` (copy it first if you've changed it). With a GPU, it also trains
the context model (~15 minutes) and lists your DeepSeek and Qwen profiles in the model selector. Without one, it
prints the training command to run on Great Lakes.

## 2. OpenRouter key for the LLM runs

Member B can run the LLM experiments, so they don't wait on anyone. Please share an OpenRouter key safely:

- **Make a separate key for this, with a credit limit** (OpenRouter lets you set one per key). The full run costs
  about $3, so a $5–10 limit is plenty. It can be revoked afterwards without touching your own key.
- **Send it privately** (a direct message, not a group chat), and **never in a file in the repo or a commit.** It's used
  only as an environment variable: `export OPENROUTER_API_KEY=...`.
- **Say whether you've already started any runs,** so nothing runs twice. The runs and their order are in
  [experiments.md](experiments.md#running-the-llm-experiments): 2 models × {validation, test} × {comment, parent}.

If you'd rather run them yourself, follow that same section, then share the `results/llm/` folder (it's gitignored).

## Dec 16: for the report

The final test results (RQ1–3, human tier) and the LLM-improvement study are done; Felix has the numbers, figures and
a LaTeX draft. Please check these before using your validation results in the paper:

- **A tuned toxic-bert threshold doesn't transfer to test.** On validation 0.87–0.90 lifts macro-F1 to ~0.72 (your
  README too), but on test 0.9 gives 0.607 vs 0.612 at 0.5 (only 5 of 25 toxic caught). With 22 validation positives
  the gain was noise; the report keeps 0.5.
- **Missing LLM answers:** the test tables give DeepSeek's 4–5 unanswered comments (of 2,216) the classifier's label
  and say so in the paper. Scored on answered comments only, DeepSeek is 0.539 / 0.520 instead of 0.542 / 0.528.
- **The training split works as an LLM tuning set** (the LLM isn't trained on it; 63 positives vs 22 in validation).
  On it, few-shot retrieval, reasoning, a 0–9 rating, Llama Guard 4 and gpt-oss-safeguard all stayed below toxic-bert
  (0.571); best LLM 0.549. Your validation results (reasoning × prompt interaction, four-shot) agree.

Decision log entries to add (D13 onward), evidence in `docs/experiments.md` and the report:

| Topic | Decision |
|---|---|
| Policy | v2 replaces the one-line pilot (validation: 472 → 134 flags, macro-F1 0.465 → 0.533) |
| Providers | DeepSeek: Sail (down) → Together for the RQ runs (Dec 6); Together later dropped the model, Cohere fp8 for the Dec 15 tuning study. Qwen: Alibaba, 19 requests/min |
| RQ configuration | Zero-shot v2, one-token answer, reasoning off, for both models; no tuning variant beat toxic-bert |
| Cascade rule | Report "replace" and "veto" (the LLM may only clear a classifier flag); veto chosen on validation (0.606 → 0.649) |
| Context weight | 1.5 (tuned on validation); the sweep is run with `--weights 1.5` so budgets don't re-tune it |

## 3. Decision log entries (yours)

**New, please review first: the policy and provider changes (Dec 6).** The frozen one-line policy made both LLMs flag
about a third of comments. A defined policy (`llm/policies/toxicity-v2.md`) was compared with it on validation and
adopted; the profiles now point to it. DeepSeek's provider moved from Sail Research (down) to Together. The full
story and numbers are in [experiments.md](experiments.md#the-llms-policy-text-chosen-on-validation). Please record
both under D13.

Please add these to the decision log, with the evidence in [experiments.md](experiments.md):

| Topic | Decision to record |
|---|---|
| D12, fast-tier classifier | `unitary/toxic-bert` used as is, calibrated on validation. Validation ROC-AUC 0.936 and macro-F1 0.604, vs 0.744 / 0.497 for DeBERTa trained on CCC; fine-tuning `toxic-bert` on CCC didn't help. |
| Leakage | All 9,750 CCC comments and parents are in Civil Comments' training split, so models trained on Civil Comments / Jigsaw 2019 were excluded. `toxic-bert` (Jigsaw 2018, Wikipedia) is clean. |
| Context model | DeBERTa-v3-small on CCC train, target \|with − without context\| toxicity; Pearson 0.58 on validation. Context weight 1.5 and escalation threshold 0.494 (~10%) tuned on validation. |
| LLM settings | Your pilot profiles (single-token 0/1 answers, reasoning off, label probabilities required, pinned providers) are frozen as the RQ1/RQ3 configuration. |
| Evaluation protocol | Keep the frozen split; report on test once, with 95% bootstrap intervals (paired for comparisons). Cross-validation over all 9,750 comments was considered: decide whether to adopt it. |
| Human tier | Idealized oracle review (D16); the LLM uncertainty threshold is tuned on validation. |

## 4. Once the LLM results exist

| Item | Owner |
|---|---|
| RQ3: LLM accuracy and tokens, comment only vs with the parent; also on the context-flip subset | Member A |
| Check the LLM's label probabilities are sensible on validation (e.g. their spread, and how often `require_label_probabilities` failed) | Member A |
| Final frozen test evaluation: sweep, frontier and human-tier curve with the LLM files | Member B (run), both (read) |
| Error analysis: sarcasm, implicit insults, context dependence, using the Evaluation page's comment browser | split: Member B takes fast-tier errors, Member A takes LLM errors |

## 5. Presentation and report (split together)

- **Ready now:** the system and method slides, the RQ2 table, and the ideal-tier frontier and human-tier figures (in
  experiments.md and `results/figures/`).
- **After the LLM runs:** RQ1 and RQ3 figures, the human-tier curve with the LLM, and the final test table.
- **Suggested report split:** Member A writes the LLM tier, RQ3 and the decision log summary. Member B writes the fast
  tier, routing, RQ2 and the system. Both write RQ1, error analysis and discussion.
