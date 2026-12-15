# CCC validation experiments

These experiments use the frozen CCC validation split from df2a892. The reference is the majority label with context. All 1,950 comments have a parent and 22 are positive. The classifier receives the target alone. Both DeepSeek prompt configurations include the parent. The results are exploratory because prompt, threshold and budget selection used validation.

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
- Context flips are human label changes with and without the parent. The classifier predictions had no context sensitivity scores. Comparing confidence plus context against confidence alone (RQ2) remains open. No held-out test or human review result is claimed.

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
