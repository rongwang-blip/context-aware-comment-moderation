# CCC validation experiments

These experiments use the frozen CCC validation split from df2a892. The reference is the majority label with context. All 1,950 comments have a parent and 22 are positive. The classifier receives the target alone. Both DeepSeek prompt configurations include the parent. The results are exploratory because prompt, threshold and budget selection used validation.

## H3 validation plan for December 16, 2026

**Goal.** Which standalone LLM settings, if any, beat Toxic-BERT on the same replies? Compare each setting with both the default cutoff of 0.50 (Macro-F1 0.60356) and the validation-tuned cutoff of 0.87 (0.72579). At 0.87 the classifier removed 63 false positives but missed two additional toxic replies.

**Status.** Full H3 results are pending verification. Each condition targets all 1,950 validation replies, for 11,700 decisions in total. H3 asks for the majority judgment of five annotators and includes label frequencies from 5,584 training replies. Every condition receives the full parent and the target reply.

| Model | Reasoning settings | Target decisions | Full results |
|---|---|---:|---|
| DeepSeek V4.1 Flash (1017) | Off, on | 3,900 | Pending |
| Qwen4-Max | Off, on | 3,900 | Pending |
| GPT-6.3 Astra | Low, medium | 3,900 | Pending |

The initial 150 Astra pairs came from the union of five routing policies. They count toward the full run. Their standalone scores describe only that selected subset.

### Morning checks before drafting the paper

- [ ] After the local jobs stop, select `S` in `START_ASTRA.cmd` to refresh `Astra_Effort_Results.zip`. Then select `S` in `START_H3.cmd` and verify that it reads the refreshed archive. Both actions score saved responses offline.
- [ ] Inspect `coverage.csv` in `CCC_H3_Results.zip`. For each of the six settings check 1,950 unique IDs, 1,950 valid predictions, zero exclusions and zero pending calls. Report any gaps explicitly. Never fill missing predictions with a classifier label or a zero.
- [ ] For RQ1, use `metrics.csv` and `paired.csv` to report Macro-F1, precision, recall, TP, FP, FN, TN and paired differences against both cutoffs. Compare models on shared valid IDs and report the denominator and positive count. Record API usage and measured timing separately from estimated costs. Keep historical V2 comparisons exploratory when serving or decoding settings differ.
- [ ] For RQ2, give each routing policy 98 review slots (5% budget) and replay its selected replies with H3. Report errors routed, errors corrected, new errors and full-system Macro-F1 separately. For score bands [0.30, 0.70) and [0.40, 0.60), include a classifier-only control at each upper cutoff. Report subset and full-system scores separately.
- [ ] For RQ3, keep the paired context-window study separate. The full-parent H3 runs alone cannot establish the value of additional context.

### Findings to check against H3

**Routing.** At a 0.50 cutoff, adding twice the predicted context sensitivity to the uncertainty score routed 41 of 54 classifier errors on context-flip replies, up from 22. After DeepSeek V2 OFF review, overall Macro-F1 was 0.60610 versus 0.61745 for confidence alone. The paired 95% interval for the difference was [−0.03646, +0.00955]. In an exploratory replay centered at 0.87, ranking by proximity to 0.87 captured 16 of 22 such errors. Adding the same context weight captured 15. The cutoff changes which replies count as errors.

**Context.** In the DeepSeek minimal-prompt study, only 16 replies with scores in [0.85, 0.95) went to review. The cascade scored 0.73080 with the target alone, 0.73602 with the last 32 words of the parent and 0.73080 with the full parent. The short window removed one false positive relative to the full parent. Its difference from Toxic-BERT at 0.87 was +0.01022 (95% interval [−0.00841, +0.03167]). The optimal window remains open.

## What changed with reasoning?

| DeepSeek V4.1 Flash | Reasoning off | Reasoning on | Change in Macro-F1 |
|---|---:|---:|---:|
| Minimal | 0.4256 | 0.4690 | +0.0433 |
| V2 policy | 0.5387 | 0.5030 | −0.0357 |

The interaction was −0.0790 (95% paired interval [−0.1059, −0.0526]). Minimal used a single user message. V2 added a system policy and changed the instructions, so the comparison includes both role and wording changes. Four Minimal ON and two V2 ON generations reached the length limit. The [paired analysis](aggregate/paired_scores.csv) uses 1,944 shared IDs with 21 positives. The direction of the interaction holds across all 64 binary completions of those six missing labels.

![Reasoning by prompt and error type](DeepSeek_Interaction.svg)

## Does a second model recover classifier misses?

The full 1,950 rows are available for Toxic-BERT, V2 OFF and V2 OFF with four demonstrations. At a 0.50 classifier cutoff, both LLM prompts recovered just one of the same nine classifier misses. The two additional standalone four-shot hits had already been detected by Toxic-BERT. Four examples (one positive and three negatives from training, seed 42) increased false positives from 128 to 182. The [standalone change](aggregate/four_shot_vs_zero.csv) in Macro-F1 was −0.0128 with a 95% interval of [−0.0291, +0.0059].

| Validation policy | Calls | TP | FP | Recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Toxic-BERT at 0.50 | 0 | 13 | 78 | 59.1% | 0.6036 |
| Toxic-BERT at 0.65 | 0 | 13 | 49 | 59.1% | 0.6472 |
| Toxic-BERT at 0.90 | 0 | 10 | 12 | 45.5% | 0.7242 |
| V2 OFF | 1,950 | 9 | 128 | 40.9% | 0.5378 |
| V2 OFF, four-shot | 1,950 | 11 | 182 | 50.0% | 0.5250 |
| 2% to V2 OFF | 39 | 14 | 72 | 63.6% | 0.6191 |
| 2% to V2 OFF, four-shot | 39 | 14 | 75 | 63.6% | 0.6152 |

The cascade replaces the least confident classifier predictions with LLM labels. Both prompts receive the same cases at each budget. At 2% the zero-shot gain over default Toxic-BERT was +0.0155 (95% interval [−0.0008, +0.0373]). A [retrospective threshold sweep](aggregate/shotstudy_threshold_frontier.csv) needed at least 83 false positives to detect 14 positives with the classifier alone. The smaller false-positive count under routing deserves a held-out comparison at matched recall.

![Confidence routing and matched recall](CCC_4shot_routing.svg)

## How to interpret the tables

- [Classifier threshold and routing sweep](aggregate/cascade_policies.csv) and [confidence bands](aggregate/cascade_confidence_bands.csv) distinguish cumulative budgets from disjoint confidence ranks.
- [Four-shot routing](aggregate/shotstudy_policies.csv) covers 1%, 2%, 5%, 10%, 20% and 30%. Costs use saved successful API charges and exclude local hardware. Latencies are serial estimates. Four-shot used more input tokens despite lower recorded charges. New runs may differ.
- [Model audit](aggregate/audit_metrics.csv) compares Qwen, DeepSeek ON and Astra on 1,939 common IDs, with separate available-case rows. Qwen decoding limits and logprob settings changed alongside reasoning. Astra costs are estimates. See [resource totals](aggregate/audit_resources.csv).
- Intervals use 10,000 paired group bootstrap draws. They exclude selection and run-to-run uncertainty. Each additional positive changes full-set recall by 4.55 percentage points. Only one demonstration set was evaluated.
- Context flips are human label changes with and without the parent. The original routing runs used classifier confidence alone. The December 16 routing analysis uses the same classifier scores with a separate context sensitivity estimate. No held-out test or human review result is claimed.

## Offline reproduction

Run from the repository root with the existing processed validation data, split manifest and local predictions. The [entry point](reproduce.py) lists the exact run tags. It writes under the ignored results/ccc_validation/ directory. No API calls are made.

```sh
uv run --extra eval python experiments/ccc_validation/reproduce.py all
```

Replace all with one study to run only that analysis.

| Study | Local files required in addition to validation labels and manifest |
|---|---|
| paired | Four DeepSeek runs under results/llm, with the original six missing outputs |
| cascade | results/classifier/ccc_validation.jsonl and DeepSeek V2 OFF |
| shotstudy | Cascade inputs plus V2 OFF 4-shot seed 42 |
| audit | Qwen OFF and ON, DeepSeek V2 ON and Astra API low |

The repository keeps raw corpora, row predictions, model files and credentials local. The committed aggregate tables support inspection without these files. Use the original classifier and LLM JSONL outputs to regenerate the paired results.

## Inference scripts

The [runners](runners/) preserve the scripts for the original inference jobs. Run them from the repository root in a configured environment. Review their module descriptions and flags before use. Some launch paid pilots by default, including reasoning_on.py. The Astra validation continuation expects an existing pilot. The resume scripts are specific to the original jobs. To check existing DeepSeek results offline, use the following commands with the matching local manifests.

```sh
uv run python experiments/ccc_validation/runners/deepseek_v2_off.py --check
uv run python experiments/ccc_validation/runners/deepseek_nshot.py --shots 4 --seed 42 --check
```
