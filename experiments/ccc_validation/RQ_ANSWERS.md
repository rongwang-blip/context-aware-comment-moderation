# Suggested answers to the research questions

**The router found more context-related errors than confidence alone. The review models often struggled to fix them.** That distinction explains why better routing did not consistently raise end-to-end Macro-F1.

[LaTeX draft for the discussion](rq_answers.tex) · [Held-out results](https://github.com/rongwang-blip/context-aware-comment-moderation/blob/1db58010103daba9f600b9bb0ba0855dc8cbdfdb/docs/experiments.md) · [H3 validation evidence](h3/README.md) · [Two-page brief](h3/CCC_H3_Brief.pdf)

Use the **2,216-reply test set** (25 toxic) for the main findings. The **1,950-reply validation set** (22 toxic) supports the H3, threshold and routing analyses. The three-window experiment used a separate Minimal prompt on 16 selected validation replies. All scores below are Macro-F1 unless labeled otherwise.

## RQ1 · How do classifier-only, LLM-only and hybrid systems compare on quality and cost?

> **Suggested answer.** Toxic-BERT offered the strongest default trade-off in our evaluation. A small amount of LLM review nearly matched or slightly improved its test score. Increasing the review budget did not consistently improve the result. When the goal was to maintain a specific recall, selective review showed promise for reducing false positives on validation.

### What the test results show

| System | Share sent to an LLM | Test Macro-F1 |
|---|---:|---:|
| Toxic-BERT at 0.50 | 0% | 0.612 |
| DeepSeek V2, reply only | 100% | 0.542 |
| Qwen4-Max V2, reply only | 100% | 0.547 |
| Confidence routing to DeepSeek V2, reply only | 3% | 0.615 |
| Same policy | 5% | 0.612 |
| Same policy | 10% | 0.614 |

The largest observed gain in this comparison was 0.003. The test protocol retained BERT's label for four or five unanswered DeepSeek calls per condition. The [test report](https://github.com/rongwang-blip/context-aware-comment-moderation/blob/1db58010103daba9f600b9bb0ba0855dc8cbdfdb/docs/experiments.md#results-with-real-llms-deepseek-v41-flash-and-qwen4-max) estimated DeepSeek API charges below USD 0.01 per 1,000 incoming comments at 10% review, compared with about USD 0.10 at full review. At batch size 64 on the project's laptop RTX A2000, BERT processed 455 comments/s and the two local models in sequence processed 214/s. Those measurements exclude remote inference. The H3 export lacks end-to-end timing and complete billing data.

### Why the comparison changes with the goal

On validation, we let Astra Low replace BERT's decision for the 42 replies scoring in [0.45, 0.65). BERT used 0.50 elsewhere.

| Policy | True positives | False positives | Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| BERT at 0.50 | 13 | 78 | 59.1% | 0.6036 |
| BERT at 0.467585 | 14 | 83 | 63.6% | 0.6056 |
| BERT with 42 Astra Low reviews | 14 | 57 | 63.6% | 0.6420 |
| BERT at 0.65 | 13 | 49 | 59.1% | 0.6472 |
| BERT at 0.87, tuned on validation | 11 | 15 | 50.0% | 0.7258 |

At **14 detections**, every [single cutoff](h3/tables/threshold_frontier.csv) incurred at least 83 false positives. Reviewing 2.15% of replies reduced that count by 26 (31.3%). The band contained only one toxic reply. That single case accounts for the extra detection over the default.

At **maximum Macro-F1**, tuning BERT was a strong alternative. In [20 repetitions of grouped five-fold cross-validation](h3/tables/stability.csv), selecting a reviewer and a band at least 0.20 wide beat the fixed 0.50 cutoff in 19 repetitions. When the training folds also selected the classifier cutoff, review won only once. These repetitions reuse the validation data. The [course notes](https://github.com/rongwang-blip/context-aware-comment-moderation/blob/1db58010103daba9f600b9bb0ba0855dc8cbdfdb/docs/action-items.md#dec-16-for-the-report) separately report a test score of 0.607 at **0.90**, below 0.612 at 0.50.

**Recommendation.** Decide how many missed toxic replies are acceptable before selecting a system. Compare false positives at that recall, include a tuned classifier and report the review rate, measured latency and cost on the same workload.

## RQ2 · Does context sensitivity find more errors at a fixed review budget?

> **Suggested answer.** Yes, especially at tight budgets. Adding predicted context sensitivity sent more classifier errors on context-flip replies to review. The gain in error capture did not consistently translate into better final decisions.

A context flip occurs when the human majority label changes after readers see the parent. The router uses a predicted sensitivity score. Human flip labels are reserved for evaluation.

| Test review budget | Confidence alone | Confidence + sensitivity | Reported 95% interval for gain |
|---|---:|---:|---:|
| 5% | 25% | 58% | +19 to +45 percentage points |
| 10% | 63% | 78% | 0 to +30 points |
| 15% | 81% | 90% | −2 to +19 points |
| 20% | 93% | 95% | −5 to +10 points |

The percentages are the shares of classifier errors on flip replies that reached review. The test report rounds each rate separately. With 5% review and reply-only DeepSeek V2, full-system Macro-F1 was 0.612 for confidence alone and 0.593 for combined routing.

### What happened after routing?

On validation, 101 replies flipped and BERT at 0.50 misclassified 54 of them. Each policy assigned exactly 98 review slots to Astra Low. The last two columns show changes across **all** reviews and the score across **all** 1,950 replies.

| Router | Flip errors sent | Flip errors fixed / introduced | All fixed / introduced | System Macro-F1 |
|---|---:|---:|---:|---:|
| Confidence alone | 22/54 | 16 / 4 | 37 / 11 | 0.6332 |
| Combined, weight 1.5 (course setting) | 41/54 | 29 / 6 | 35 / 11 | 0.6212 |
| Combined, weight 2.0 (exploratory) | 41/54 | 30 / 6 | 36 / 11 | 0.6228 |

With weight 1.5, review corrected **13 more** errors on flip replies but **15 fewer** on stable replies. Both policies introduced 11 errors overall. The paired difference in system Macro-F1 was −0.0120 (95% interval −0.0434 to +0.0148). All six H3 configurations had lower point estimates under combined routing at this budget with replacement. See [capture](h3/tables/capture.csv) and [review outcomes](h3/tables/routing.csv).

**Recommendation.** Estimate the probability that a particular reviewer will fix a classifier error and the probability that it will spoil a correct decision. Compare routing by expected net corrections with both existing policies at the same budget. Keep simulated perfect review separate from measured model performance.

## RQ3 · When is LLM review useful, and how much context is worth its cost?

> **Suggested answer.** The clearest validation benefit came from reducing false positives in selected score ranges. Supplying the full parent to every review used more tokens and lowered the observed test scores for both V2 models. The best context length remains open.

### Which replies benefited?

These [within-band scores](h3/tables/bands.csv) compare BERT at 0.50 with full-parent Astra Low on the same validation replies. The last column applies Astra only inside the band and BERT elsewhere.

| BERT score interval | Replies / toxic | BERT in band | Astra in band | Full hybrid |
|---|---:|---:|---:|---:|
| [0.30, 0.70) | 81 / 4 | 0.3448 | 0.4802 | 0.6360 |
| [0.35, 0.65) | 58 / 2 | 0.3176 | 0.5126 | 0.6369 |
| [0.40, 0.60) | 38 / 2 | 0.3091 | 0.5589 | 0.6290 |
| [0.45, 0.65) | 42 / 1 | 0.2222 | 0.5459 | 0.6420 |

On the 101 flip replies, Astra Low scored 0.4564 versus 0.3329 for default BERT. Both detected one of eight positives. Astra produced 20 false positives versus BERT's 47. BERT at 0.87 scored 0.4799 on this subset. On the 1,849 stable replies, Astra Low scored 0.6258 versus 0.7060 for default BERT. These small, overlapping bands and label-defined subsets are exploratory. They do not establish a universal escalation interval.

### Did reading the parent help?

| V2 test configuration | Reply only | With parent | Mean tokens per reply | Token increase |
|---|---:|---:|---:|---:|
| DeepSeek | 0.542 | 0.528 | 272 → 350 | 29% |
| Qwen4-Max | 0.547 | 0.524 | 303 → 382 | 26% |

A separate [DeepSeek Minimal validation study](h3/tables/context_minimal16.csv) reviewed 16 replies in [0.85, 0.95) and used BERT at 0.87 elsewhere. Full-system scores were 0.7308 for the reply alone, 0.7360 with the last 32 parent words and 0.7308 with the full parent. The corresponding mean input counts were 59.1, 97.6 and 128.7 tokens per review. One fewer false positive explains the entire short-window advantage. All H3 runs used the full parent, so H3 alone cannot answer the window question.

**Recommendation.** Compare the same replies under reply-only, short-parent and full-parent conditions, holding the prompt and decoding settings fixed. Test whether adding context selectively improves decisions enough to justify the extra tokens. Freeze the rule before evaluating it on fresh replies.

## Additional validation evidence · Prompt design and reasoning

The annotation-informed H3 prompt describes majority judgment and reports aggregate frequencies from the training set. On all 1,950 replies, Astra Low rose from 0.4948 with historical V2 to 0.5854 with H3. False positives fell from 291 to 46 and true positives fell from 12 to 7. The runs took place at different times. An experiment that varies only the annotation guidance would help isolate its effect.

| Within-model change | Paired replies | Change in Macro-F1 | 95% paired interval |
|---|---:|---:|---:|
| DeepSeek off → on | 1,908 | +0.0201 | [−0.0077, +0.0528] |
| Qwen off → on | 1,938 | +0.0084 | [−0.0048, +0.0274] |
| Astra Low → Medium | 1,950 | −0.0134 | [−0.0258, −0.0042] |

The first two intervals include zero. Qwen also changed its output cap and log-probability settings. Astra Medium added 11 false positives without detecting more toxic replies. Across the 1,898 replies with six usable answers, Astra Low narrowly led default BERT (0.5925 vs. 0.5892). On all 1,950 where both answered, BERT led (0.6036 vs. 0.5854). Of the four positives omitted from the common subset, BERT detected three and Astra Low detected none. The [paired validation intervals](h3/tables/paired.csv) resample conversation groups 50,000 times and do not adjust for multiple comparisons or policy selection.

## Suggested conclusion

> Context sensitivity helped identify which comments deserved a second look, especially when review capacity was limited. The value of that second look depended on whether the reviewer corrected more errors than it introduced and on the relative cost of false positives and missed toxicity. Future work should evaluate which reviewer to use for each comment and how much context to show, with a tuned classifier as the baseline and a fixed review budget.
