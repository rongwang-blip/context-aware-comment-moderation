# Experiments

What we compare, how each number is produced, and the results. The commands are in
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
| **LLM only**: every comment to the LLM, per model × context condition | the LLM | tokens for *every* comment | ✓ |
| **Cascade, random routing**: escalate a random B% | fast tier, then LLM | tokens for B% | ✓ (the floor any policy must beat) |
| **Cascade, confidence routing**: escalate the B% the classifier is least sure of | fast tier, then LLM | tokens for B% | ✓ |
| **Cascade, confidence + context routing** (RQ2) | fast tier, then LLM | tokens for B% | ✓ |
| **Cascade + human review**: the LLM's least sure verdicts go to a moderator | fast tier, LLM, then human | tokens for B% + human time for k% | ✓ |

Each cascade is run at several budgets B (5, 10, 15, 20, 30%). That traces a curve, not a single point, and those
curves are RQ1's frontier.

Two variants appear throughout:

- **with ideal review**: escalated comments get their gold label. This is an upper bound for what the second tier can
  add.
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

## Results (test unless noted)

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

## Results with real LLMs: DeepSeek V4.1 Flash and Qwen4 Max

Test split, v2 policy, routing tuned on validation as before. DeepSeek runs on Together; 4–5 of 2,216 comments per
condition came back without usable label probabilities and keep the classifier's label (the live service would send
them to review). Qwen4 Max runs on Alibaba and answered all 2,216 in both conditions.

**The LLM alone (RQ3: how much context?)**

| System | Flagged | TP | FP | FN | Macro-F1 [95% CI] | Context flips | ROC-AUC | Tokens / comment |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `toxic-bert` alone | 112 | 17 | 95 | 8 | **0.612** [0.562, 0.660] | 0.381 | **0.946** | – |
| DeepSeek, pilot policy, comment only | 724 | 20 | 704 | 5 | 0.430 [0.416, 0.444] | 0.237 | 0.813 | 110 |
| DeepSeek, pilot policy, with parent | 605 | 18 | 587 | 7 | 0.450 [0.436, 0.465] | 0.267 | 0.802 | 188 |
| DeepSeek, v2 policy, comment only | 192 | 14 | 178 | 11 | 0.542 [0.511, 0.571] | **0.420** | 0.822 | 272 |
| DeepSeek, v2 policy, with parent | 190 | 11 | 179 | 14 | 0.528 [0.500, 0.557] | 0.356 | 0.823 | 350 |
| Qwen4 Max, v2 policy, comment only | 193 | 15 | 178 | 10 | 0.547 [0.516, 0.578] | 0.360 | 0.829 | 303 |
| Qwen4 Max, v2 policy, with parent | 228 | 13 | 215 | 12 | 0.524 [0.497, 0.551] | 0.355 | 0.807 | 382 |

- The defined policy matters most: it cuts the LLM's flags from ~650 to ~190 and lifts macro-F1 by ~0.1.
- **Showing the parent didn't help DeepSeek:** slightly lower macro-F1 overall, and lower on the context-flip comments
  (0.356 vs 0.420), for 29% more tokens.
- On context-flip comments, comment-only DeepSeek beats `toxic-bert` (0.420 vs 0.381). Everywhere else it's worse.
- **The much larger Qwen4 Max does no better.** Comment only it edges DeepSeek (0.547 vs 0.542, well inside each
  other's intervals) and still trails `toxic-bert` by 0.065. The parent hurts it too: 35 more flags, almost all false
  positives, for 26% more tokens. Both LLMs flag about 190 comments where 25 are toxic, so model size doesn't fix the
  over-flagging: the LLMs draw the line for "toxic" well below where these annotators do.

**The cascade (RQ1, and RQ2 with a real second tier)**

![Frontier with DeepSeek](images/frontier-deepseek-v2.png)

![Frontier with Qwen4 Max](images/frontier-qwen-v2.png)

| Escalated | Fast tier alone | DeepSeek comment only: conf. / + context | DeepSeek with parent: conf. / + context |
|---|---:|---:|---:|
| 3% | 0.612 | **0.615** / 0.592 | 0.601 / 0.578 |
| 5% | 0.612 | 0.612 / 0.593 | 0.585 / 0.570 |
| 10% | 0.612 | **0.614** / 0.591 | 0.573 / 0.572 |
| 100% (LLM alone) | – | 0.542 | 0.528 |

| Escalated | Fast tier alone | Qwen4 Max comment only: conf. / + context | Qwen4 Max with parent: conf. / + context | Random routing, comment only |
|---|---:|---:|---:|---:|
| 3% | 0.612 | 0.595 / 0.589 | 0.605 / 0.589 | 0.609 |
| 5% | 0.612 | 0.593 / 0.581 | 0.595 / 0.580 | 0.607 |
| 10% | 0.612 | 0.597 / 0.586 | 0.590 / 0.578 | 0.603 |
| 100% (LLM alone) | – | 0.547 | 0.524 | 0.547 |

- **Escalating to DeepSeek gives no measurable gain** over the fast tier: at best +0.003, far inside the fast tier's
  interval. The LLM's verdicts on escalated comments are about as accurate as the classifier's.
- **Escalating to Qwen4 Max loses accuracy** at every budget: 0.578–0.605 against 0.612. Even random routing does
  better than targeted routing, because the comments the router picks are exactly where Qwen disagrees with the
  annotators most; random picks are mostly easy comments that it gets right.
- **Cost is negligible for both:** under $0.01 per 1,000 comments at 10% escalation with DeepSeek (Together's price),
  about $0.04 with Qwen4 Max. Sending every comment to an LLM costs about $0.10 (DeepSeek) or $0.43–0.55 (Qwen) per
  1,000.
- **Context-aware routing loses to confidence-only routing with this LLM**, the reverse of the ideal-tier result. It
  sends the LLM the context-dependent comments, and the LLM doesn't resolve them better.

**The human tier: does the LLM know when it's wrong?**

![Human-tier curve with DeepSeek](images/human-tier-deepseek-v2.png)

- DeepSeek's confidence doesn't rank its own mistakes. The AUC for separating the cascade's errors is 0.47 with the
  parent (random) and 0.38 comment only (worse than random: confidently wrong). Reviewing its least sure verdicts
  first is no better than random order.
- Human review of the escalated comments is still where the quality comes from: macro-F1 0.572 → 0.836 when all 222
  escalated comments are reviewed (10% of all comments); +0.085 [+0.048, +0.125] for the first 111.
- Qwen4 Max's confidence is slightly more useful but still weak: AUC 0.52 with the parent and context routing, 0.59
  comment only with confidence routing. Reviewing its 111 least sure verdicts gains +0.093 [+0.057, +0.134] and
  +0.073 [+0.044, +0.108]; reviewing all 222 reaches 0.836 and 0.797, the same as without an LLM.

![Human-tier curve with Qwen4 Max](images/human-tier-qwen-v2.png)

**What this says.** For CCC's toxicity standard, neither a small, fast LLM nor a much larger one buys anything over a
well-calibrated classifier as the second tier: DeepSeek V4.1 Flash is neutral at best and Qwen4 Max slightly hurts.
The router does find the right comments: an ideal second tier would turn them into large gains (0.836 at 10%). So the
cascade's value depends on the second tier agreeing with the annotators' standard, and model size alone doesn't get
there. Zero-shot, single-token LLMs over-flag borderline comments that the annotators, having seen the parent, judged
fine. The [tuning study](#can-the-llm-beat-toxic-bert-tuning-study-on-the-train-split) tested whether more LLM
computation closes the gap; it doesn't.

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

## Can the LLM beat toxic-bert? Tuning study on the train split

To keep validation and test unseen, the LLM variants were compared on the **train split**, which no model here was
trained on: all 63 toxic comments plus 437 random non-toxic ones (seed 0, ids in [experiments/llm_tuning/](../experiments/llm_tuning/)), with non-toxic comments
weighted ×5521/437 to estimate macro-F1 on the full split. DeepSeek V4.1 Flash (Cohere fp8), comment only, v2 policy.

| Variant (`llm.run` flags) | Tokens / comment | Macro-F1 | TP / 63 | AUC |
|---|---:|---:|---:|---:|
| `toxic-bert` (reference) | — | **0.571** | 32 | **0.904** |
| zero-shot | 272 | 0.539 | 24 / 57 answered | 0.833 |
| 8 nearest training examples (`--examples 8`) | 832 | 0.524 | 34 | 0.828 |
| same, 4 toxic + 4 non-toxic (`--balanced`) | 842 | 0.528 | 32 | 0.838 |
| reasoning (`--reasoning`) | 474 | 0.504 | 42 | 0.775 |
| 0–9 rating (`--scale 9`, policy `toxicity-v2-rating.md`) | 303 | 0.504 | 42 | 0.856 |
| rating + 8 examples | 864 | 0.527 | 19 | 0.848 |
| rating + balanced examples | 874 | 0.549 | 22 | 0.848 |
| Llama Guard 4 12B (its own taxonomy) | — | 0.481 | 17 | — |
| gpt-oss-safeguard-20b (our policy) | — | 0.490 | 44 | — |

No variant reaches `toxic-bert`. Examples, reasoning and safety tuning mostly add false positives; the rating improves
ranking but not the decision. A three-model validation study with an annotation-informed prompt reaches the same
conclusion ([below](#validation-study-h3-and-matched-recall)).

## Notes for the report

- **A tuned toxic-bert threshold doesn't transfer to test.** On validation 0.87–0.90 lifts macro-F1 to about 0.72,
  but on test 0.9 gives 0.607 vs. 0.612 at 0.5 (5 of 25 toxic caught). With 22 validation positives the gain was
  noise; the reported results keep 0.5.
- **Missing LLM answers.** The test tables give DeepSeek's 4–5 unanswered comments (of 2,216) the classifier's label,
  as the live service does. Scored on answered comments only, DeepSeek is 0.539 / 0.520 (comment / parent) instead of
  0.542 / 0.528.
- **Cascade rule.** Both "replace" and "veto" (the LLM may only clear a classifier flag) are reported; veto was chosen
  on validation (0.606 → 0.649) and wins on test in all eight settings.
- **Context weight** 1.5, tuned on validation; the sweep runs with `--weights 1.5` so other budgets don't re-tune it.

The decisions behind these choices are in the [decision log](decision-log.md) (D28–D32).

## Validation study: H3 and matched recall

[experiments/ccc_validation/](../experiments/ccc_validation/) holds a separate study on the validation split: reasoning
× prompt ablations, few-shot demonstrations, and the **H3** prompt (majority judgment with training-split label
frequencies) on DeepSeek, Qwen4 Max and GPT-6.3 Astra with reasoning off and on. Its findings: no configuration beats
`toxic-bert` (Astra at low effort ties it), context-aware routing captures more context-dependent errors but the
reviewer corrects fewer errors overall, and at a fixed recall, LLM review of a narrow score band raises fewer false
alarms than any single threshold. See its [README](../experiments/ccc_validation/README.md) and
[suggested RQ answers](../experiments/ccc_validation/RQ_ANSWERS.md). These analyses select on validation, so they are
exploratory.
