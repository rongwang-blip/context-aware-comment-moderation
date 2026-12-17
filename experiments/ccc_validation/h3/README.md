# H3 and selective review on CCC validation

[Suggested RQ1–RQ3 answers across the test and validation studies](../RQ_ANSWERS.md) · [LaTeX discussion draft](../rq_answers.tex)

**Report supplement · December 16, 2026**  
Can a model that reads the parent comment help a target-only classifier? The answer here depends on the operating goal. With a target of 14 toxic replies detected, selective Astra Low review produced **57 false positives**, compared with a minimum of **83** for a single Toxic-BERT cutoff. When maximizing Macro-F1, tuning the classifier alone was competitive. The additional hit that made the higher recall possible came from one reply.

This study uses 1,950 validation replies in 1,938 conversation groups. Only 22 replies (1.13%) were majority-toxic in context. Use the [frozen test results](https://github.com/rongwang-blip/context-aware-comment-moderation/blob/1db58010103daba9f600b9bb0ba0855dc8cbdfdb/docs/experiments.md#results-with-real-llms-deepseek-v41-flash-and-qwen4-max) for the main claims about generalization. The test study used V2 and a separate split of 2,216 replies.

[LaTeX text for the report](report.tex) · [Paired estimates and intervals](tables/paired.csv) · [Reproduction](#reproduction)

![The six H3 configurations compared with Toxic-BERT on shared replies, and a matched-recall example comparing selective review with the threshold frontier](comparison.png)

## RQ1 · Standalone performance and the cost of errors

[H3](tables/H3.txt) asks for the likely majority decision of five readers. It describes borderline cases and gives aggregate frequencies from 5,584 training replies, including 63 positives. All six settings read the target and its full parent. The classifier reads only the target.

### Why the denominator matters

The **1,898** replies with all six answers cover 1,887 groups and **18 positives**. All comparisons in this table use these exact same replies. Intervals are for each system's paired difference from Toxic-BERT at 0.50.

| System | TP | FP | FN | TN | Macro-F1 | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Toxic-BERT ≥ 0.50 | 10 | 72 | 8 | 1,808 | 0.58918 | Reference |
| Toxic-BERT ≥ 0.87 | 9 | 14 | 9 | 1,866 | 0.71645 | Validation-tuned |
| DeepSeek off | 3 | 78 | 15 | 1,802 | 0.51773 | −0.07145 [−0.12102, −0.02528] |
| DeepSeek on | 7 | 104 | 11 | 1,776 | 0.53858 | −0.05059 [−0.09437, −0.00974] |
| Qwen off | 6 | 96 | 12 | 1,784 | 0.53531 | −0.05387 [−0.09547, −0.01768] |
| Qwen on | 6 | 92 | 12 | 1,788 | 0.53759 | −0.05158 [−0.09287, −0.01546] |
| Astra Low | 7 | 45 | 11 | 1,835 | **0.59249** | +0.00331 [−0.05091, +0.05627] |
| Astra Medium | 7 | 54 | 11 | 1,826 | 0.57986 | −0.00931 [−0.05980, +0.03952] |

Astra Low and default BERT both had toxic-class F1 of 0.200 on this subset. Astra's small Macro-F1 lead came from the non-toxic class. Both systems answered **all 1,950**. On the full split, BERT caught 13 positives with 78 false positives (0.60356). Astra Low caught 7 with 46 false positives (0.58536). The difference was −0.01820 [−0.07607, +0.03843]. Among the [52 omitted replies](tables/omitted.csv), BERT caught three of four positives and Astra caught none. Filtering by other models' availability changed the ranking.

All runs ended with zero pending. Of 11,700 planned decisions, 11,644 were valid. DeepSeek on excluded 42 outputs. Qwen off held two. Qwen on excluded two and held ten. The twelve holds comprise eleven explicit content filters and one HTTP 400 of unknown cause. No standalone comparison assigns a default label to a missing answer. Even if every unavailable answer were correct, each H3 configuration would score below 0.60356 on this fixed split. That bound makes no claim about another sample.

[Coverage](tables/coverage.csv) · [All scoring sets and confusion matrices](tables/standalone.csv) · [Missing-answer bounds](tables/missing_bounds.csv) · [Hold reasons](tables/hold_summary.csv)

### Reasoning and the earlier prompt

Each row below uses its own largest paired set. Changes are higher minus lower effort. The first two intervals include zero.

| Comparison | Replies / positives | Lower → higher Macro-F1 | Change [95% interval] | Change in TP / FP |
|---|---:|---:|---:|---:|
| DeepSeek on vs. off | 1,908 / 19 | 0.51692 → 0.53702 | +0.02010 [−0.00774, +0.05285] | +4 / +27 |
| Qwen on vs. off | 1,938 / 20 | 0.53727 → 0.54571 | +0.00844 [−0.00478, +0.02741] | +1 / −2 |
| Astra Medium vs. Low | 1,950 / 22 | 0.58536 → 0.57196 | −0.01340 [−0.02584, −0.00416] | 0 / +11 |

DeepSeek V4.1 Flash 1017 used DeepInfra FP8 with a 2,048-token limit for both settings. Qwen4-Max used Alibaba. Qwen off requested one token and log probabilities, while on allowed 2,048 tokens without that request. The Qwen comparison therefore mixes effort and decoding changes. The separate OpenAI Astra effort study used low and medium settings with a 512-token cap. These are requested settings. The combined export lacks per-call usage, timing, final costs and observed reasoning-token counts. Review slots measure workload. No dollar or throughput estimate is inferred from them. See [OpenRouter settings](tables/settings.csv).

**Historical comparison.** Matching H3 with earlier V2 predictions gave changes of −0.02382 for DeepSeek off, +0.03354 for DeepSeek on, +0.01274 for Qwen off, +0.03157 for Qwen on and +0.09053 for Astra Low. On all 1,950 replies, Astra Low cut false positives from 291 to 46 but also cut true positives from 12 to 7. See the historical rows of [paired.csv](tables/paired.csv). These runs occurred at different times and the DeepSeek provider changed. The evidence cannot isolate how much of the change came from H3's annotation frequencies, wording or serving conditions.

## RQ2 · When does a second opinion help?

### Compare at the same recall

Leave the Toxic-BERT decision at 0.50 outside the interval and replace it with Astra Low inside. If the reviewer gives no usable answer, retain the classifier decision and count the slot. All Astra answers were available.

| BERT interval | Slots / toxic | Within-band BERT → Astra | System TP / FP | System Macro-F1 | Classifier at upper edge |
|---|---:|---:|---:|---:|---:|
| [0.30, 0.70) | 81 / 4 | 0.34476 → 0.48024 | 13 / 55 | 0.63605 | 0.65798 |
| [0.35, 0.65) | 58 / 2 | 0.31765 → 0.51261 | 14 / 60 | 0.63690 | 0.64716 |
| [0.40, 0.60) | 38 / 2 | 0.30909 → 0.55887 | 14 / 65 | 0.62901 | 0.62936 |
| [0.45, 0.65) | 42 / 1 | 0.22222 → 0.54595 | 14 / 57 | **0.64200** | 0.64716 |

For the 42-review example (2.15% of replies), the system corrected 25 errors and introduced three. The gain over 0.50 was +0.03844 [0.01712, 0.06471]. Moving the cutoff directly to 0.65 gave a slightly higher Macro-F1 with 13 hits and 49 false positives. The hybrid's difference from that control was −0.00516 [−0.02397, +0.01979]. To reach **14** hits, the best single-cutoff match (≥0.467585) required 83 false positives. The hybrid saved 26 false alarms at 14/22 recall. This retrospective comparison depends on one extra positive. Across all [observed H3 answers](tables/rescue.csv), only one distinct reply among the nine default classifier misses was recovered.

### A broad band is sensitive to the baseline

We evaluated 3,321 intervals per reviewer with endpoints every 0.01 and width at least 0.20. These are post-selection **validation maxima** using one replacement band per system. Choices optimize overall Macro-F1. Do not treat the winning edges as deployment recommendations.

| Reviewer | Best band with BERT 0.50 | Slots / unavailable | Full TP / FP | Full Macro-F1 |
|---|---|---:|---:|---:|
| DeepSeek off | [0.50, 0.84) | 63 / 0 | 11 / 29 | 0.67221 |
| DeepSeek on | [0.46, 0.87) | 76 / 7 | 13 / 38 | 0.67194 |
| Qwen off | [0.50, 0.84) | 63 / 1 | 12 / 32 | 0.67634 |
| Qwen on | [0.50, 0.87) | 65 / 1 | 12 / 33 | 0.67350 |
| Astra Low | [0.46, 0.87) | 76 / 0 | 12 / 29 | 0.68539 |
| Astra Medium | [0.46, 0.87) | 76 / 0 | 12 / 32 | 0.67634 |

At 0.87 the classifier alone scored 0.72579. **None of 19,926** broad band and reviewer combinations improved it. Even a narrow Qwen on example changed from 0.72958 to 0.71118 when the upper end moved from 0.94 to 0.95 at a lower end of 0.87.

To assess selection sensitivity, we repeated five-fold splits by conversation group 20 times. Each training portion selected a reviewer and band or chose no review. With the cutoff fixed at 0.50 the held-fold predictions beat their baseline in 19/20 repeats (median 0.64068 vs. 0.60356). When each training portion first tuned the classifier threshold, the reviewer won in only 1/20 repeats (median 0.68822 vs. 0.70470). These overlapping repeats test stability within validation. They provide no independent test of an already chosen policy.

[Fixed bands](tables/bands.csv) · [Threshold frontier](tables/threshold_frontier.csv) · [Search](tables/broad_scan.csv) · [Repeated group splits](tables/stability.csv) · [Fold choices](tables/fold_choices.csv)

### Equal review budgets

The confidence router ranks by min(p, 1−p). The combined router adds the predicted context-sensitivity score multiplied by a weight. The main study used 1.5, and the earlier validation analysis used 2.0. Ties preserve the original validation ordering. **Flip** means the human majority label changed when the parent was shown. This label is only used in evaluation.

| 98 slots, Astra Low replacement | Flip errors routed / 54 | All errors routed / 87 | All fixed / introduced | Flip fixed / introduced | Overall Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Confidence | 22 | 47 | 37 / 11 | 16 / 4 | 0.63318 |
| Combined, 1.5 | 41 | 49 | 35 / 11 | 29 / 6 | 0.62115 |
| Combined, 2.0 | 41 | 49 | 36 / 11 | 30 / 6 | 0.62283 |

The combined router sent 19 more flip errors to review. All six reviewers scored lower overall with either combined ranking than with confidence alone at this budget under replacement. With Astra Low and weight 2, the difference was −0.01035 [−0.04190, +0.01697]. On the 101 flip replies alone, Astra Low scored 0.45645 vs. default BERT's 0.33293, a difference of +0.12352 [0.03524, 0.22457]. Both caught one of eight positives, with 20 vs. 47 false positives. BERT at 0.87 scored 0.47987. On 1,849 stable replies, Astra Low scored 0.62578 vs. default BERT's 0.70599. These slices diagnose false positives. They cannot identify a routing policy before human annotation.

[Error capture](tables/capture.csv) · [Routing at 2%, 5% and 10%](tables/routing.csv). The veto variant only clears BERT flags and keeps the same review slots.

## RQ3 · How much of the parent?

H3 always included the full parent. A separate [DeepSeek Minimal off study](tables/context_minimal16.csv) varied the window on 16 replies in [0.85, 0.95), using BERT at 0.87 elsewhere. Mean input tokens per review were 59.1 for the reply, 97.6 with the parent's last 32 words and 128.7 with the full parent. System Macro-F1 was 0.73080, 0.73602 and 0.73080 respectively. The 32-word variant removed one false positive compared with the full parent. Its difference from the full parent was +0.00522 [0.00000, 0.01783]. Six positives in a selected set of 16 do not establish a universal context length.

## Reproduction

Run from this folder with Python 3.10+, NumPy, pandas and optionally matplotlib. The input files stay local. The optional three-window archive only supplies the separate context experiment.

```sh
python replay.py /path/to/CCC_H3_Dual_Results.zip /path/to/CCC.windows.zip/data --windows /path/to/RQ3_minimal16_deepinfra_3windows.zip --out tables
python plot.py
```

The second argument is the original extracted data directory with `score_only.csv` and `historical.csv`. The script matches IDs and checks the BERT score, group and gold label on every row, then reproduces all 36 source summary rows to rounding precision. It exports aggregates only. The artifact hashes and package versions are in [provenance.json](provenance.json).

Macro-F1 weights toxic and non-toxic F1 equally. Undefined class F1 is zero. Intervals use 50,000 paired percentile bootstrap samples of conversation groups, keeping replies together (seed 595). Equivalent group confusion matrices are counted for exact multinomial sampling. Retrieval intervals resample observed error groups with the original routing fixed. Intervals describe fixed contrasts without multiplicity or policy-selection correction. Band searches use replacement, both endpoints on a hundredth grid, lower inclusive and upper exclusive. Fold refitting searches classifier cutoffs from 0.01 to 1.00, then optimizes training Macro-F1 for each minimum width. Ties prefer no review, fewer slots, model order, then lower edges. Each seed from 595 through 614 stratifies groups by presence of a positive and pools held-fold predictions once per reply.
