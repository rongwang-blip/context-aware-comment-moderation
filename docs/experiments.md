# Experiments

What we compare, how each number is produced, and what has been run so far. The commands are in
[usage.md](usage.md); how the system works is in [architecture.md](architecture.md).

## Questions

- **RQ1 (frontier):** how do the fast tier alone, the LLM alone and the cascade compare on accuracy versus cost?
- **RQ2 (routing):** at the same escalation budget, does routing on confidence *plus* context sensitivity send more of
  the fast tier's context-dependent errors to the LLM than routing on confidence alone?
- **RQ3 (context):** how much does the LLM gain from seeing the parent comment, and is it worth the extra tokens?

## Data: what each split is for

The CCC split is frozen (decision log D10); every comment has a with-context gold label and a context-flip flag.

| Split | Comments | Toxic | Context flips | Used for |
|---|---:|---:|---:|---|
| train | 5,584 | 63 | 291 | training the context-sensitivity model (and the CCC-trained classifier baselines) |
| validation | 1,950 | 22 | 101 | everything that is tuned: calibration temperature, context weight, escalation threshold, LLM prompt, LLM uncertainty threshold |
| test | 2,216 | 25 | 116 | the reported numbers, run once with everything frozen |

With about 25 toxic comments per split, one comment moves recall by ~4 points. Every reported number has a 95%
bootstrap interval, and comparisons between systems use **paired** intervals (both scored on the same resamples).

## Systems compared

| System | Who decides | What it costs | Status |
|---|---|---|---|
| **Always allow** (trivial baseline) | nobody | nothing | macro-F1 0.497 on any split |
| **Fast tier only**: `toxic-bert`, calibrated | the classifier, at p ≥ 0.5 | one BERT-base forward pass | ✓ |
| Fast tier ablations: DeBERTa trained on CCC; `toxic-bert` fine-tuned on CCC | the classifier | same | ✓ (both worse; see results) |
| **LLM only**: every comment to the LLM, per model × context condition | the LLM | tokens for *every* comment | needs LLM runs |
| **Cascade, random routing**: escalate a random B% | fast tier, then LLM | tokens for B% | ✓ (the floor any policy must beat) |
| **Cascade, confidence routing**: escalate the B% the classifier is least sure of | fast tier, then LLM | tokens for B% | ✓ with ideal review; LLM pending |
| **Cascade, confidence + context routing** (RQ2) | fast tier, then LLM | tokens for B% | ✓ with ideal review; LLM pending |
| **Cascade + human review**: the LLM's least sure verdicts go to a moderator | fast tier, LLM, then human | tokens for B% + human time for k% | needs LLM runs |

Each cascade is run at several budgets B (5, 10, 15, 20, 30%). That traces a curve, not a single point, and those
curves are RQ1's frontier.

Two variants appear throughout:

- **with ideal review**: escalated comments get their gold label. This is an upper bound for what the second tier can
  add, and is what's reported while there are no LLM results.
- **with the real LLM**: escalated comments get the LLM's label.

Human review is always an *idealized* oracle (decision log D16): an upper bound, not measured human accuracy.

## Metrics

- **Quality:** macro-F1 (primary), toxic precision, recall and F1, false positives and false negatives. Each is
  reported on all comments and on the **context-flip** subset.
- **Routing (RQ2):** the share of the fast tier's errors that were escalated, and the same for its errors on
  context-flip comments (the main RQ2 measure). Also the errors left that nobody looks at again.
- **Cost:**
  - LLM calls per comment (= escalation rate) and tokens per comment
  - dollars per 1,000 comments, from OpenRouter prices: at the time of writing DeepSeek V4.1 Flash costs $0.02 / $0.20
    per million input / output tokens, and Qwen4 Max costs $1.43 / $4.28. With ~200 prompt tokens and a 1-token
    answer, a full test pass costs about $0.01 on DeepSeek and $0.65 on Qwen.
  - latency, and fast-tier throughput in comments/s per GPU (`modcascade.classifier.benchmark`).

## How the cascade numbers are computed

The LLM runs **once over the whole test set** for each model and context condition (`python -m llm.run`). Each run
writes one prediction per comment, with its tokens. Every routing policy at every budget is then a lookup:

- escalated comments take the LLM's label, the rest keep the classifier's label;
- cost is the stored tokens of the escalated comments.

So *LLM only* (B = 100%), every cascade, and all budgets come from the same few files, and comparisons at equal budget
are exact (`python -m modcascade.routing.sweep --llm <file>`). The live service applies the same routing code
(`routing/policies.py`); the Evaluation page re-runs a split through it end to end.

## Procedure

1. **Tune on validation:** calibration temperature, context weight (`routing.sweep` picks it), escalation threshold
   for the target budget, the LLM prompt (frozen by now), the LLM uncertainty threshold.
2. **Freeze** the configuration. Its revision id is recorded with every decision and evaluation run.
3. **Run test once:** `routing.sweep` (all systems and budgets) and the Evaluation page or `modcascade evaluate --split
   test` (the deployed configuration).
4. **Report** with paired 95% intervals, on all comments and on the context-flip subset.

## Results so far (test unless noted)

**Fast tier** (validation, with-context labels):

| Classifier | ROC-AUC | Avg. precision | Macro-F1 |
|---|---:|---:|---:|
| DeBERTa-v3-small trained on CCC | 0.744 | 0.040 | 0.497 |
| `toxic-bert` as is, calibrated | **0.936** | **0.340** | **0.604** |
| `toxic-bert` fine-tuned on CCC | 0.945 | 0.308 | 0.497 |

**Fast-tier cost** (`modcascade.classifier.benchmark`, laptop RTX A2000 4 GB, test comments):

| Model | 1 at a time | batch 16 | batch 64 |
|---|---:|---:|---:|
| `toxic-bert` | 63/s | 440/s | 455/s |
| context model (DeBERTa-v3-small, comment + parent) | 42/s | 357/s | 405/s |
| **fast tier (both, in sequence)** | 25/s | 197/s | **214/s** |

Every comment runs through both models, so the fast tier's throughput is the combination. The models have no
per-call price; their cost is the GPU time. A datacenter GPU would be several times faster.

**Where the fast tier goes wrong on test:** `toxic-bert` makes 95 false positives and 8 false negatives. 54 of the false
positives are context flips: comments that look toxic alone but that annotators judged fine once they saw the parent.

**RQ2: confidence + context (weight 1.5, tuned on validation) vs. confidence only, same budget.** Context model:
DeBERTa-v3-small, Pearson 0.58 with the human labels on validation.

| Budget | Context-flip errors escalated | Gain [95% CI] | Errors left unreviewed | Change [95% CI] |
|---:|---|---|---|---|
| 5% | 25% → 58% | **+32 pts [+19, +45]** | 59 → 54 | −5 [−18, +7] |
| 10% | 63% → 78% | +15 pts [0, +30] | 28 → 21 | −7 [−18, +4] |
| 15% | 81% → 90% | +8 pts [−2, +19] | — | −3 [−11, +5] |
| 20% | 93% → 95% | +2 pts [−5, +10] | — | −2 [−7, +2] |

At tight budgets, context-aware routing sends significantly more of the context-dependent errors to the second tier.
The total number of errors left falls at every budget (−25% at 10%), but with 25 toxic test comments those intervals
include zero. At 10% the cascade with ideal review reaches macro-F1 0.836, against 0.797 with confidence-only routing
and 0.612 for the fast tier alone.

## The RQ1 frontier

**Question:** for each amount spent on the LLM, what's the best accuracy, and which system gets it?

How it's computed (`python -m modcascade.eval.frontier`):

1. Each routing policy (confidence + context, confidence only, random) is swept over budgets from 0% to 100% of
   comments sent to the second tier.
   - 0% is the **fast tier alone**.
   - 100% is the **LLM alone**: every comment goes to it.
   - Everything in between is a **cascade**.
2. At each budget the escalated comments take the second tier's label and the rest keep the classifier's.
3. Cost is the share sent on (LLM calls per comment). With LLM files it's also tokens and dollars per 1,000 comments,
   from the stored token counts and OpenRouter prices (`--price model-dir=prompt,completion` in $ per million tokens).
4. The **frontier** is the upper envelope: for each cost, the best accuracy any system reaches. The cheapest point that
   reaches a given accuracy is the one to deploy.

**Now, without LLM results**, the second tier is *ideal*: escalated comments get their gold label. That's an upper
bound, like idealized human review. It shows how efficiently each routing policy spends its budget, but not yet what a
real LLM reaches. The band is the 95% bootstrap interval for confidence + context routing.

![Frontier with an ideal second tier](images/frontier-ideal.png)

- Context-aware routing gives the best accuracy per escalated comment through the useful range: macro-F1 0.707 at 5%,
  0.836 at 10% and 0.917 at 15%, against 0.689, 0.797 and 0.891 for confidence only. Random routing barely moves until
  most comments are sent.
- With a perfect second tier, escalating ~30% would fix every error. A real LLM won't be perfect, so its curve will sit
  lower and may never reach 1.0. Where that curve flattens is where more LLM spending stops paying.

With LLM files (one curve per model × context condition):

```bash
python -m modcascade.eval.frontier --split test \
    --llm results/llm/deepseek-v4.1-flash-1017/ccc/test/parent.jsonl --llm results/llm/qwen4-max/ccc/test/parent.jsonl \
    --price deepseek-v4.1-flash-1017=0.02,0.20 --price qwen4-max=1.425,4.275
```

## The human-tier curve

**Question:** if moderators can review k% of all comments, how good does moderation get? And is the model's own
uncertainty a good guide to which comments they should review?

How it's computed (`python -m modcascade.eval.human_tier`):

1. The cascade decides every comment of the split. The fast tier labels everything, the router escalates its budget
   (10% by default, with the deployed policy), and with an LLM file the escalated comments take the LLM's label.
2. Moderators review k% of all comments, chosen from the escalated ones, and give them the gold label: the idealized
   moderator of decision log D16. Everything else keeps the cascade's decision.
3. That gives one macro-F1 per k, and repeating it for k from 0 up to the escalation budget traces the curve.

The order moderators review in is what's being tested, so three orders are drawn:

| Order | Picks next | Meaning |
|---|---|---|
| **Model** | with an LLM: the verdict it's least sure of (comments it couldn't answer first); without: the highest escalation score | what a real system would do |
| **Random** | any escalated comment (averaged over 50 orders) | the floor: uncertainty that doesn't beat it is useless |
| **Oracle** | the best possible set for that k, knowing the labels | the ceiling. Not just "errors first": fixing a rare missed toxic comment raises macro-F1 more than fixing a false removal, so it searches the best mix. |

It also reports how well the model's uncertainty separates the cascade's wrong decisions from its right ones (an AUC:
0.5 is random, 1.0 is perfect), and the gain from reviewing half the escalated comments, with a paired interval.

**Now, without an LLM** (test, context-aware routing, 10% escalated; moderators review the escalated comments directly):

![Human-tier curve without an LLM](images/human-tier-no-llm.png)

- Reviewing all 222 escalated comments (10% of all comments) takes macro-F1 from 0.612 to 0.836. Reviewing half of
  them gains +0.094 [+0.062, +0.130].
- The router's score is a weak guide *within* the escalated set (AUC 0.61): the model curve is only a little above
  random. The oracle could fix every error in the set after 4%.
- With the LLM, the curve answers the real question: whether the LLM's uncertainty puts its own mistakes first. Run it
  for each LLM file: `python -m modcascade.eval.human_tier --split test --llm results/llm/<model>/ccc/test/parent.jsonl`.

## The LLM's policy text (chosen on validation)

The frozen pilot policy (`llm/policies/toxicity-pilot.md`) was one line and never said what "toxic" means. On test,
DeepSeek V4.1 Flash with it flagged 605–724 of 2,216 comments (gold: 25), mostly ordinary political opinions and
sarcasm that annotators unanimously called fine. Escalating to it *lowered* accuracy at every budget (LLM alone:
macro-F1 0.45 with the parent, below "always allow" at 0.50). Qwen4 Max over-flagged the same way (~19%).

`llm/policies/toxicity-v2.md` adds the definition CCC's annotators used (Jigsaw: rude, disrespectful or unreasonable,
likely to make someone leave a discussion), and spells out what isn't toxic (criticism of ideas, policies or public
figures' actions; sarcasm that insults no one; complaints). Both policies were compared **on validation only**
(DeepSeek, with the parent):

| Validation (1,947 comments) | Flagged | False pos. | Macro-F1 | Context-flip macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `toxic-bert` | 88 | 76 | 0.599 | 0.338 | 0.933 |
| DeepSeek, pilot policy | 472 | 456 | 0.465 | 0.308 | 0.832 |
| DeepSeek, v2 policy | 134 | 126 | 0.533 | 0.377 | 0.795 |

In the cascade, v2 beats the pilot policy at every budget, so both profiles now use v2. The pilot results are kept as
a comparison: a minimal policy versus a defined one. A stricter LLM threshold (p ≥ 0.8 … 0.999 instead of 0.5) gained
at most ~0.02 on validation, within noise, so the threshold stays at 0.5.

Two findings to carry into the report:

- **The LLM, not the routing, is the bottleneck.** With an ideal second tier the cascade reaches 0.84 at 10%; with
  DeepSeek and v2 it gains about +0.02 at 3–5% and nothing beyond. Agreement with the annotators' standard limits it.
- **Context-aware routing needs a context-competent second tier.** With an ideal tier it beats confidence-only
  routing; with the real LLM it does slightly worse. It sends the LLM the context-dependent comments, which the LLM
  over-flags too.

**Provider changes** (OpenRouter): DeepSeek's pinned provider (Sail Research) was down. DeepSeek's own API is
excluded by the account's no-training policy, so DeepSeek now runs on Together (same model version, top
log-probabilities). Qwen4 Max is only served by Alibaba, which limits new accounts to 20 requests per minute, so Qwen
runs are paced with `--rpm 19` (about 2 hours per test condition).

## Running the LLM experiments

The prompt, the parser and the two OpenRouter profiles are on `main`, so anyone with an OpenRouter key can run these.

1. **Get a key and keep it out of git.** Create one at openrouter.ai and export it in the shell that runs the
   commands: `export OPENROUTER_API_KEY=...`. Never put it in a config file; `llm/.env` is gitignored if you keep it
   there.
2. **Check each model once.** This makes one call per sample comment and confirms that the label probabilities come
   back:
   ```bash
   uv run modcascade llm-check --config config/moderation.deepseek-pilot.toml
   uv run modcascade llm-check --config config/moderation.qwen4-pilot.toml
   ```
   "reasoning is empty" is expected: these profiles answer with a single token.
3. **Run validation first, then test.** Each command covers one model, one split and one context condition, and an
   interrupted run resumes where it stopped:
   ```bash
   for profile in deepseek qwen4; do
     for split in validation test; do
       for condition in comment parent; do
         uv run python -m llm.run --config config/moderation.$profile-pilot.toml --split $split --condition $condition
       done
     done
   done
   ```
   Results are tagged by policy: `results/llm/<model>@<policy>/ccc/<split>/<condition>.jsonl`; `--policy FILE`
   overrides the config's. For Qwen, add `--rpm 19` (new accounts: 20 requests per minute).
   That's 8 runs, about 16,700 calls in all. At current prices it costs roughly $0.05 for DeepSeek and $3 for Qwen.
   Each run writes `results/llm/<model>/ccc/<split>/<condition>.jsonl`.
4. **Tune the human tier on validation:** `python -m modcascade.eval.human_tier --split validation --llm <validation
   file>`. Choose the LLM uncertainty threshold there, then freeze the config.
5. **Report on test:** the sweep, the frontier and the human-tier curve, each with the test files (commands above).

`results/` is gitignored. If one person runs these, share the `results/llm/` folder rather than rerunning.

## Still to run

| What | Gives | Needs |
|---|---|---|
| LLM runs on **validation** for each model × {comment, parent} | the LLM uncertainty threshold for the human tier; prompt sanity check | an OpenRouter key; ~2k calls each |
| LLM runs on **test**, same grid | LLM only, cascades with the real LLM, RQ3 | ~2.2k calls each (cheap, see costs) |
| `routing.sweep --llm` for each LLM file | RQ1 frontier points, RQ2 with the real LLM | the runs above |
| LLM latency from the run files | the LLM side of the cost axis (fast-tier throughput is done) | the LLM runs |
| Frontier **with the LLM** (`eval/frontier.py --llm`) | RQ1 with real LLM accuracy and dollar cost | the LLM test runs (the ideal-tier frontier is done) |
| Human-tier curve **with the LLM** (`eval/human_tier.py --llm`) | whether the LLM's uncertainty puts its own errors first | LLM runs with probabilities (the no-LLM curve is done) |
| Error analysis | sarcasm, implicit insults, context dependence | the Evaluation page's comment browser |
| Context model at full size (DeBERTa-v3-base, Great Lakes), then re-tune on validation | possibly stronger RQ2 | optional |
