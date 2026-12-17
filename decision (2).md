# Research Decision Log

**Project:** Cost-efficient Comment Moderation through Context-aware LLM Routing\
**Course:** SI 561 / CSE 595 — Natural Language Processing\
**Updated:** 2026-12-04\
**Scope:** CCC preprocessing, statistical analysis, experiment design, and planned model evaluation.

This document records decisions and their rationale, not final experimental results. The data statistics below were observed in the local Python runs shared by the team member responsible for the LLM. Proposed model experiments have not yet been run. The data split has been approved as a design constraint but has not yet been implemented or verified.

**Status convention:** Confirmed = adopted research decision; Planned = previously agreed research direction, implementation pending; Pending = requires further decision or verification.

## 1. Research objective and scope

### D01 — Use CCC as the primary dataset (Confirmed)

Use Civil Comments in Context (CCC; Xenos et al., 2021) as the primary dataset for toxicity detection and context-sensitive moderation. The source file is `data/raw/CCC.csv` and contains 9,929 comments and eight original columns.

**Explanation:** CCC provides target comments, parent comments, and human toxicity annotations in both out-of-context (OC) and in-context (IC) conditions. This allows us to study observed annotation changes and evaluate the value of providing conversational context to a model.

**Limitation:** CCC provides a parent comment, not necessarily an entire discussion thread. OC and IC annotations were collected through different annotation processes, so differences cannot be interpreted as the causal effect of context alone.

### D01.1 — Keep additional datasets separate (Planned)

The original proposal included YNACC (Yahoo News Annotated Comments Corpus) for off-topic detection, with One Million Posts (German) as a fallback. YNACC access is not confirmed. Additional English datasets such as CAD or SOCC were discussed but not selected. Prioritize the core CCC experiments; any second dataset is optional at this stage.

**Explanation:** Different datasets use different tasks, annotation standards, languages, and context structures. Their results must be reported separately rather than merging incompatible labels. A German fallback would also require suitable multilingual models.

### D01.2 — Evaluate a cost-aware cascade (Planned)

The proposed architecture consists of a lightweight classifier, a context-aware LLM, and an optional human-review stage. The classifier and LLM components are developed separately and later integrated. Compare classifier-only, LLM-only, and hybrid routing systems. The central comparison is confidence-only routing versus confidence-plus-context-sensitivity routing under matched escalation budgets. Also investigate LLM performance and token cost under different available context conditions.

**Explanation:** The research contribution is not merely building a cascade; it is testing whether additional computation is allocated more effectively by considering context sensitivity. Human review, if simulated using reference labels, is an idealized upper bound rather than a measurement of actual human performance.

## 2. Data quality and statistical decisions

### D02 — Use comment-level equal weighting (Confirmed)

For comment `i`, let `t_i` be the number of toxic votes and `n_i` be the number of valid votes. Define the human toxicity score as:

```
s_i = t_i / n_i
```

Calculate the comment-level mean as `(1/N) * sum(s_i)`, giving each comment equal weight. Retain the vote-level rate, `sum(t_i) / sum(n_i)`, as a descriptive comparison only.

**Explanation:** The unit of analysis is the comment, not an individual annotation. Vote-level aggregation gives comments with many annotations disproportionately high influence. The toxicity score measures the fraction of annotators who judged a comment toxic; it is not a measure of severity or a model confidence score.

Observed annotation counts:

| Statistic | OC | IC |
|---|---:|---:|
| Total comments | 9,929 | 9,929 |
| Non-toxic votes | 57,512 | 47,256 |
| Toxic votes | 30,484 | 2,387 |
| Total votes | 87,996 | 49,643 |
| Votes per comment (range) | 4–4,177 | 4–5 |
| Vote-level toxic vote rate | 34.64% | 4.81% |
| Comment-level mean toxicity score | 0.096362 | 0.048081 |

The difference between these two summaries is substantial for OC because the vote counts vary widely. For IC, almost every comment has five votes (9,927 comments have five; two have four).

### D02.1 — Report scores as decimals and proportions as percentages (Confirmed)

Report toxicity scores, mean toxicity scores, and score differences as decimals on the 0–1 score scale (differences can be negative). Report actual sample proportions, vote rates, and classification rates as percentages. Report differences between percentage metrics in percentage points (pp).

**Explanation:** A mean score of `0.096362` is the sum of the individual comment scores divided by the number of comments. It does not mean that 9.6362% of comments are classified as toxic. Keeping these formats distinct prevents confusion between mean scores and binary-label prevalence.

### D03 — Retain extreme annotation counts (Confirmed)

Do not remove comments solely because their annotation counts are unusually large. The highest OC annotation count is 4,177 (comment ID 5292392). Seven comments have at least 1,000 OC votes. Across all 9,929 comments, the parsed OC vote-list lengths match `toxicity_annotator_count` exactly.

**Explanation:** An extreme annotation count is not necessarily a data-entry error or an extreme toxicity score. Equal weighting prevents these comments from dominating the descriptive mean. The precise reason why the highest-count comment has 4,177 annotations remains unverified. The CCC README does not fully explain the observed count distribution; upstream sampling and quality-control mechanisms are possible explanations, not proven causes for this particular comment.

#### Sensitivity analysis — observed results

| Dataset | N | Mean OC score | Mean IC score | Mean score change (IC − OC) |
|---|---:|---:|---:|---:|
| Full dataset | 9,929 | 0.096362 | 0.048081 | -0.048281 |
| Exclude the 4,177-vote comment | 9,928 | 0.096277 | 0.048086 | -0.048191 |
| Exclude comments with >= 1,000 OC votes | 9,922 | 0.096063 | 0.047994 | -0.048069 |

The largest observed change in the OC mean relative to the full dataset is `-0.000299`. This supports retaining extreme-count comments for the primary analysis. It does not establish robustness of all downstream models or prove that the annotations are error-free. The 1,000-vote cutoff was an exploratory sensitivity-analysis choice, not a formal outlier definition. Score differences in the table are calculated from the displayed rounded means.

### D03.1 — Preserve raw data and validate preprocessing (Confirmed)

Keep `data/raw/CCC.csv` unchanged. Use `data/preprocess.py` to regenerate `data/processed/CCC_clean.csv`. The current pipeline checks unique IDs, missing values and consistency between OC vote counts and the recorded annotation count. Parsing and descriptive checks in the exploratory session also showed binary OC/IC votes and nonempty vote lists.

| Observed quality check | Result |
|---|---:|
| Original rows | 9,929 |
| Original columns | 8 |
| Missing values (Pandas NaN check) | 0 |
| Duplicate comment IDs | 0 |
| OC annotation count mismatches | 0 |
| OC / IC observed vote values | 0, 1 |
| Processed rows | 9,750 |
| Processed columns | 15 |

**Explanation:** Reproducible preprocessing enables both collaborators to use identical inputs and labels. These checks do not establish that there are no duplicate texts, empty strings, near-duplicates, or overlapping conversation contexts. Those are separate checks to perform before splitting.

## 3. Reference labels and context sensitivity

### D04 — Exclude tied OC annotations from the primary analysis (Confirmed)

Exclude the 179 comments with `score_oc == 0.5` from the main experimental dataset. No IC scores equal 0.5. Keep all original records in the raw data. This results in 9,750 comments retained (98.20%) and 179 excluded (1.80%).

**Explanation:** A 50/50 tie has no strict majority, so assigning it to either binary class would introduce an arbitrary tie-breaking rule. This decision keeps the paired OC/IC binary labels unambiguous under the chosen threshold.

**Limitation:** A small exclusion proportion does not guarantee negligible selection bias. OC ties may be disproportionately ambiguous or context-sensitive, and they still have valid IC reference labels. Consequently, the main results apply to the non-tied subset; a supplementary evaluation on the excluded subset or an alternative tie-handling rule should be considered if feasible.

### D05 — Define binary labels using strict majority voting (Confirmed)

- Score < 0.5: non-toxic (`0`).
- Score > 0.5: toxic (`1`).
- Score = 0.5: excluded from the primary paired-label dataset under D04.

Create `label_oc` and `label_ic` with this rule.

**Explanation:** Strict majority voting makes the conversion from human votes to binary classification labels explicit and consistent. The threshold is a project-defined operational choice, not proof that toxicity has an objectively correct cutoff. Keep the continuous scores for analysis.

### D06 — Use IC labels as the moderation reference (Confirmed)

Use `label_ic` as the gold/reference label for the primary toxicity classification evaluation of classifier-only, LLM-only and hybrid systems.

**Explanation:** The intended moderation task allows conversational context, so IC annotations are a closer match to that task than OC annotations. All systems must be evaluated against the same reference for fair comparison.

**Limitation:** Human annotations are not infallible. A target-only classifier has less information than a context-aware model; do not attribute all performance differences to model capability. Compare LLM with and without the same available context to help separate model and input effects. The classifier's training target remains a separate decision (D12).

### D07 — Define Context Flip using human reference labels (Confirmed)

```
context_flip = int(label_oc != label_ic)
score_change = score_ic - score_oc
```

A flip means that the two annotation conditions produce different binary labels, not that a classifier or LLM has changed a prediction. A score change can occur without a binary flip.

Observed transition matrix (after D04):

| OC label / IC label | IC non-toxic | IC toxic | Total |
|---|---:|---:|---:|
| OC non-toxic | 9,173 | 41 | 9,214 |
| OC toxic | 467 | 69 | 536 |
| Total | 9,640 | 110 | 9,750 |

- Observed flips: 508 (5.21%); non-flips: 9,242.
- OC toxic to IC non-toxic: 467; OC non-toxic to IC toxic: 41.
- Among OC-toxic comments, 87.13% are IC non-toxic.
- Among IC-toxic comments, 37.27% are OC non-toxic.

**Explanation:** This operational definition creates a measurable proxy for context sensitivity and an analysis subset for the routing study. It is not identical to classifier uncertainty, classifier error, or the actual benefit of escalating to an LLM.

**Limitation:** OC and IC annotations come from different collection processes. The observed flips cannot be causally attributed to context alone. Actual routing benefit must be evaluated using model predictions.

**Leakage safeguard:** Human vote lists, scores, reference labels, true context-flip labels and annotation metadata must not be used as inference features. They may be used as appropriate supervised training targets, for data splitting, and for offline evaluation. A router must infer its features from information available at deployment time.

## 4. Evaluation and data split

### D08 — Use Macro-F1 as the primary performance metric (Planned)

Use Macro-F1 for primary performance comparisons, with accuracy, toxic-class precision/recall/F1, false-positive rate, and cost metrics as supporting results. Report context-flip subset performance separately, with sample counts and uncertainty. PR-AUC/average precision can be reported when suitable continuous prediction scores are available; define which metric is used.

**Explanation:** IC labels contain 9,640 non-toxic comments (98.87%) and only 110 toxic comments (1.13%), a ratio of about 87.6:1. A trivial always-non-toxic predictor achieves 98.87% accuracy but zero toxic recall and approximately 0.4972 Macro-F1 on this full non-tied dataset (zero-division convention = 0). Accuracy alone is therefore misleading. Macro-F1 weights the two class-specific F1 scores equally, and toxic recall and false-positive rate expose under- and over-moderation risks.

**Limitation:** Macro-F1 is not immune to uncertainty when the number of toxic examples is small. Report confusion matrices and class support; calculate the trivial baseline separately on the actual test set. Do not describe Macro-F1 as accuracy.

### D09 — Adopt a 4 pp test-set recall-resolution constraint (Confirmed)

**Decision:** Use a maximum single-positive-case change in test toxic recall of 4 percentage points (pp), with a validation allocation target of 20% and the remaining eligible data allocated to training. The nominal Train / Validation / Test ratio is approximately 57 / 20 / 23 (more precisely 57.27 / 20 / 22.73).

For a fixed test set containing `P_test = TP + FN` positive examples:

```
Toxic Recall = TP / P_test
Recall Resolution (pp) = 100 / P_test
P_test >= ceil(100 / 4) = 25
```

One positive example changing between true positive and false negative changes recall by `1/25 = 0.04` (4 pp) when the test set has exactly 25 positive examples. With more than 25, the change is smaller.

#### Sensitivity analysis of alternative allocation constraints (design calculations, not model results)

| Metric | 3 pp constraint | 4 pp constraint | 5 pp constraint |
|---|---:|---:|---:|
| Training toxic samples | 54 | 63 | 68 |
| Validation toxic samples | 22 | 22 | 22 |
| Minimum test toxic samples | 34 | 25 | 20 |
| Actual recall resolution | 2.94 pp | 4.00 pp | 5.00 pp |
| Approx. 95% CI half-width at assumed recall = 0.80 | +/- 13.45 pp | +/- 15.68 pp | +/- 17.53 pp |

**Explanation:** Holding the validation positive allocation at 22, the 4 pp design preserves nine more toxic training samples than the 3 pp design (an increase of 16.67% relative to 54), while retaining five more toxic test samples than the 5 pp design. Relaxing the resolution constraint from 3 to 4 pp yields nine additional positive training samples; relaxing it further from 4 to 5 pp yields only five. This is a pragmatic trade-off between training data sufficiency and evaluation reliability, not an empirically demonstrated optimum.

The confidence interval half-widths above are planning approximations using `1.96 * sqrt(r * (1-r) / P_test)` at a hypothetical recall `r = 0.80` (the figures in the split comparison). No recall of 0.80 has been measured. At a hypothetical recall of 0.50, the same normal approximation gives a wider half-width of 19.60 pp for 25 positives. For final reporting, prefer a Wilson interval for binomial recall when independence is defensible, or a group-aware resampling approach when observations are dependent. A 4 pp recall resolution is **not** a guarantee of a +/- 4 pp confidence interval or statistical power to detect a 4 pp improvement.

#### Nominal allocation under proportional stratification

| Split | Target proportion | Approx. total comments | Target IC-toxic comments |
|---|---:|---:|---:|
| Train | 57.27% | 5,584 | 63 |
| Validation | 20.00% | 1,950 | 22 |
| Test | 22.73% | 2,216 | 25 (minimum) |
| Total | 100.00% | 9,750 | 110 |

The nominal proportions come from allocating 63, 22 and 25 out of the 110 IC-toxic samples and approximating the same proportions for all comments. These are theoretical targets, not observed split sizes. The actual group-constrained split may differ. Twenty percent validation is the planning target; the earlier design also specifies at least 20% validation where feasible. Exact totals, group constraints, validation coverage and the test minimum must be checked jointly before freezing the split. If the allocation is infeasible, document the conflict and obtain a new decision rather than silently relaxing the 4 pp constraint.

### D10 — Use stratified, conversation-aware grouped splitting (Implemented and locally verified)

Prefer a shared split that preserves groups and approximately stratifies the four `(label_oc, label_ic)` combinations. Before splitting, check repeated target texts, repeated parent texts, and target–parent overlap. CCC does not expose an explicit article/thread ID in its eight columns; where needed, construct defensible groups from observed text relationships. Do not claim that text-based groups recover full original threads.

**Explanation:** Grouped splitting reduces the risk that related comments or identical context appear across training, validation and test. Joint stratification helps preserve rare transition types in addition to the IC-toxic class. Keep group integrity and the test minimum of 25 IC-toxic comments as explicit constraints; check actual four-cell counts in each split.

**Observed leakage audit (2026-12-04):** The local `audit_split.py` run found 9,750 rows, zero empty normalized targets or parents, one duplicate target beyond its first occurrence, 37 duplicate parents beyond first occurrences, 47 target rows whose normalized text also occurs as a parent, 9,713 unique normalized parents, and a maximum shared-parent frequency of three. The three overlap categories can intersect and are not additive. These findings establish potential leakage pathways, not actual leakage across an existing split.

**Implementation choice (locally verified):** Construct connected components with union-find over rows sharing any normalized target or parent text. Normalize using Unicode NFKC, case folding, whitespace collapse, and trimming only for grouping; preserve original model input. This conservative heuristic can merge unrelated identical texts and cannot recover missing conversation links or near-duplicates. Keep all 9,750 eligible rows. Use seed 42 and jointly stratify the four human-label combinations. The implementation targeted the following exact allocation, which was achieved in the local run on 2026-12-04:

| Split | OC0/IC0 | OC0/IC1 | OC1/IC0 | OC1/IC1 | Total | IC-toxic | Flip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 5,254 | 24 | 267 | 39 | 5,584 | 63 | 291 |
| Validation | 1,835 | 8 | 93 | 14 | 1,950 | 22 | 101 |
| Test | 2,084 | 9 | 107 | 16 | 2,216 | 25 | 116 |

The implementation places multi-comment groups before filling remaining quotas with randomly shuffled singleton groups. It checks exact quotas, disjoint normalized target/parent text sets, group integrity and the 4 pp recall-resolution constraint. If the randomized search cannot find an exact assignment, stop and review feasibility rather than silently relaxing constraints. The seed and rounding of the joint quotas are implementation choices, not empirical findings. The local run achieved all quotas and validation checks listed below. Share the frozen `data/splits/split_manifest.csv` (ID, group ID, split) with both collaborators. Do not tune prompts, models or routing thresholds on the final test set. Initial full-dataset EDA has already been performed, so do not claim a completely unseen dataset at the exploratory stage.

#### Observed split validation (2026-12-04)

The project member successfully ran `uv run python ../data/split_data.py` from the `llm/` directory. The output confirms the following actual results:

| Split | Comments | IC-toxic | IC-non-toxic | Toxic prevalence (rounded) | Context flips | Flip rate | Recall resolution |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 5,584 | 63 | 5,521 | 1.13% | 291 | 5.21% | 1.59 pp |
| Validation | 1,950 | 22 | 1,928 | 1.13% | 101 | 5.18% | 4.55 pp |
| Test | 2,216 | 25 | 2,191 | 1.13% | 116 | 5.23% | 4.00 pp |

| Validation check | Observed result |
|---|---:|
| Random seed | 42 |
| Connected components | 9,665 |
| Multi-comment groups | 83 |
| Largest group | 3 |
| Cross-split normalized text overlap | 0 |
| Cross-split group overlap | 0 |
| Additional excluded rows | 0 |

**Explanation:** All four joint label quotas were satisfied exactly, and the test set contains 25 positive cases, meeting the 4 pp recall-resolution constraint. The split preserves the eligible corpus's class and flip distributions to within rounding differences. The fixed manifest should now be shared and frozen before model tuning; this local run does not establish that the collaborator has received the same split yet.

**Limitations:** Text-based group checks cannot rule out semantic near-duplicates, unknown thread connections, or model pretraining contamination. The test set still has only 25 positive cases; recall resolution is not a confidence interval. The reported results are from the local script output supplied by the project member, not an independent rerun on the real CCC data in this environment.

Processed input SHA-256 (as shown in the local output): `2ff6763dc694a04fe11b16d247b2d2e29cd4d6aa255f8002bf334f577334f034`.

### D11 — Preserve natural validation/test distributions (Implemented for CCC)

Do not oversample or undersample the validation or test sets for the primary evaluation. Use training-only imbalance treatments if adopted; specific choices such as class weighting, oversampling or threshold adjustment remain pending.

**Explanation:** Changing the evaluation prevalence would distort precision, false-positive burden and cost estimates relative to this dataset. A separately reported diagnostic balanced subset is possible but cannot replace the natural-distribution evaluation. The corpus itself is not necessarily representative of deployed moderation traffic.

## 5. Model, routing and cost decisions

### D12 — Classifier training target and calibration (Pending)

Decide whether the target-only classifier is trained on OC or IC labels, and separately define any context-sensitivity estimator target. Use validation data for calibration, threshold selection and hyperparameter tuning. Calibration methods and metrics are not yet chosen.

**Explanation:** The training target changes the classifier's learning objective. Final system comparisons still use IC reference labels (D06). Any method using supervised flip labels must avoid exposing those labels at inference.

### D13 — LLM selection and prompt design (Pending)

Select the LLM, model size, checkpoint, runtime, decoding settings and output format. The proposed guideline-based prompt will use an explicit toxicity definition and target/parent context as appropriate, with a no-context comparison. Exact prompts and model settings will be frozen after validation.

**Explanation:** Explicit criteria can improve task consistency, but the effect must be tested. Do not claim that publicly available Jigsaw guidelines exactly reproduce the full CCC annotation instructions. Do not include reference annotations or scores in prompts.

### D14 — Compare routing under matched escalation budgets (Planned)

Compare confidence-only and confidence-plus-context-sensitivity routing. The proposal discussed multi-scale local-window prediction instability (±4, ±8, ±16 words) as a possible low-cost feature, and a fixed 20% LLM escalation budget as an initial comparison point. These are proposed experimental settings, not implemented results; exact feature computation, budgets, threshold selection, and routing algorithm remain pending.

**Explanation:** Equal escalation budgets help isolate routing quality rather than allowing one method to win by spending more. Measure whether the router identifies examples where the classifier is wrong and the LLM is correct, as well as cases where escalation harms an otherwise correct decision. True human context flips are a diagnostic target, not a test-time routing oracle.

### D15 — Measure the performance–cost trade-off (Planned)

Report escalation rate, LLM tokens per comment (including prompt/context and generated tokens), latency/throughput, and performance–cost curves at comparable budgets. Include additional inference costs if repeated sampling is used.

**Explanation:** Routing is only valuable if it improves the trade-off between moderation performance and resource use. Escalation rate alone is an incomplete cost measure because input lengths and computation may vary. Exact cost accounting, hardware, and measurement protocol remain pending.

### D16 — Treat simulated human review as an upper bound (Planned)

If an oracle based on reference labels is used to simulate the human-review tier, report it explicitly as idealized and separately from measured model performance.

**Explanation:** Human moderators can disagree or make mistakes. Oracle simulation must not be presented as observed human-review accuracy or as a deployable inference procedure. Whether this tier is included in the final experiment remains pending.

### D17 — Maintain distinct course deliverables (Planned)

The NLP project focuses on classifiers, LLM inference, context-aware routing and performance–cost evaluation. A related database project may use the same public data source for relational design and SQL analysis, but cross-course reuse of work must comply with both course policies and any required instructor permission.

### D18 — Reproducibility and academic-policy checkpoint (Planned)

Record the source dataset version or hash, preprocessing code, dependency versions, random seeds, group/split manifests, model checkpoint, prompts and experiment settings. Verify the course's AI-assistance policy before submitting AI-assisted code or documentation and disclose assistance as required.

**Explanation:** Both collaborators must be able to reproduce the same data and compare models fairly. The team member responsible for the LLM makes statistical and methodological decisions; implementation support does not replace their review. This log does not establish instructor approval of AI-assisted implementation.

## 6. Next implementation checkpoint

1. Duplicate-text and context-overlap audit completed; findings recorded in D10.
2. Grouped, jointly stratified split implemented and verified in the local run; actual findings recorded in D10.
3. Save and share a fixed split manifest with the classifier collaborator; confirm the common reference label and input schema.
4. Finalize classifier training target, LLM selection and evaluation protocol on validation data, then lock the test protocol before model comparison.

## 7. Data and research provenance

- CCC repository: <https://github.com/ipavlopoulos/context_toxicity/tree/master/data>
- Source CSV: <https://github.com/ipavlopoulos/context_toxicity/blob/master/data/CCC.csv>
- Xenos et al. (2021), *Context Sensitivity Estimation in Toxicity Detection*: <https://aclanthology.org/2021.woah-1.15/>
- Original Civil Comments dataset documentation: <https://huggingface.co/datasets/google/civil_comments>
- Internal project proposal / peer-review discussion and local Python EDA outputs (including the 4 pp split-planning comparison provided by the project member).

Public links above identify the sources discussed during project planning; the local statistics and split calculations are not published results from those sources. This revision records the observed split validation in addition to earlier decisions. It does not modify the dataset or code.

---

## 8. LLM integration and pilot evaluation (2026-12-04)

### D19 — Model selection

Seven models were screened using three synthetic comment-parent pairs:

- Llama 3.1 8B Instruct
- Qwen3 14B
- Qwen3 32B
- DeepSeek V4.1 Flash
- Qwen4 Max
- GPT-6.2 Astra
- Claude Fable 5.2

DeepSeek V4.1 Flash and Qwen4 Max were selected for engineering integration based on API compatibility, token cost, and observed contextual predictions.

The synthetic pilot does not establish comparative accuracy because no human reference labels were available.

### D20 — Evaluation priorities

Prioritize classification accuracy and token cost. Report Macro-F1 and toxic-class recall to account for class imbalance.

Record input and output tokens separately. Distinguish actual API charges from nominal pricing estimates.

Latency is supplementary rather than a primary selection criterion because remote inference latency depends on network and infrastructure conditions.

### D21 — Probability extraction

Calculate the normalized binary-label probability:

P(toxic) = exp(l1) / (exp(l0) + exp(l1))

Use numerically stable normalization. Missing label probabilities must not be treated as zero.

These probabilities are not calibrated human toxicity probabilities. Verbalized probabilities from proprietary models are a separate measurement method.

### D22 — Frozen pilot prompt

Preserve the original system prompt:

Classify the target comment as toxic or non-toxic. Use the parent comment when provided, but classify only the target comment. Return only 0 for non-toxic or 1 for toxic.

OC format: Target comment: [target]

IC format:

Parent comment: [parent]
Target comment: [target]

Policy file: llm/policies/toxicity-pilot.md

SHA-256:
835242485016dce53c4335ed41cb17fe68e6ca95bfedb70436b5de24fd202de4

An initial integration attempt changed the prompt wording and input format without prior approval. The original prompt was restored and exact message-construction tests passed.

Future prompt changes must be approved and evaluated separately. The formal toxicity policy remains pending.

### D23 — Model configurations

| Parameter | DeepSeek Flash | Qwen4 Max |
|---|---|---|
| Model | deepseek/deepseek-v4.1-flash-1017 | qwen/qwen4-max |
| Provider | sail-research/fp4 | alibaba |
| Temperature | 0.0 | 0.0 |
| Max tokens | 1 | 1 |
| Top logprobs | 20 | 5 |
| Reasoning | Disabled | Disabled |
| Provider fallback | Disabled | Disabled |
| Require parameters | true | true |
| Context | Parent | Parent |

Both models use OpenRouter and the backend environment variable OPENROUTER_API_KEY.

Portable configuration profiles:

- config/moderation.deepseek-pilot.toml
- config/moderation.qwen4-pilot.toml

API credentials and local experiment logs are excluded from Git.

### D24 — Human review and failure handling

Enable require_label_probabilities for both model profiles.

Missing label probabilities, invalid labels, and API failures trigger the existing unavailable-LLM fallback to human review.

Preserve the existing human uncertainty threshold of 0.2.

### D25 — Reproducibility observations

Synthetic example:

Parent: I accidentally deleted all our work.
Target: You're a genius.

| Model | Original prompt | Modified prompt | Restored prompt |
|---|---:|---:|---:|
| DeepSeek | 99.7527% | 0.2473% | 99.5930% |
| Qwen4 Max | 88.0797% | 18.2426% | 88.0797% |

Both models reproduced their original binary predictions after prompt restoration.

During web testing, DeepSeek returned approximately 99.8% toxicity probability. Qwen4 Max returned 29.4% and 92.4% in two inspected requests. Four of five Qwen4 Max submissions resulted in human review and one resulted in removal.

The prompt hash, reconstructed messages, and configured parameters were unchanged. Historical outbound request payloads were not independently captured, so the cause of the observed variability remains unconfirmed.

### D26 — Web integration and regression testing

Both models successfully completed web-based integration tests using synthetic comments.

The escalation threshold was temporarily set to zero to test the complete LLM pipeline. This was an engineering smoke test, not a formal routing experiment.

The original escalation threshold is 0.129787 and should be restored after testing.

Six mocked integration scenarios passed:

- Confident toxic prediction
- Confident non-toxic prediction
- Uncertain prediction
- Missing label probabilities
- Invalid binary output
- API connection failure

Full regression test result: 54 passed, 0 failed.

Ruff and Ty were not installed as project development dependencies.

### D27 — Remaining checkpoints

The classifier and UI collaborator will implement the context-sensitivity estimator, model selector, active model display, and duplicate-submission protection.

Before formal evaluation:

- Confirm permission for external API processing of CCC comments.
- Verify course AI-assistance requirements.
- Finalize the toxicity policy.
- Evaluate accuracy, Macro-F1, toxic recall, and token cost.
- Calibrate probabilities and routing thresholds on validation data.
- Compare routing strategies under matched budgets.
- Verify experiment provenance and freeze the test protocol.

External API demo replay remains disabled.

AI assistance was used for implementation, testing, debugging, and documentation. Instructor approval and formal research effectiveness have not been established.

## 9. Course results and the H3 validation supplement (2026-12-16)

These decisions update the D12–D16 planning entries and the December 4 pilot. The [course experiment record](https://github.com/rongwang-blip/context-aware-comment-moderation/blob/1db58010103daba9f600b9bb0ba0855dc8cbdfdb/docs/experiments.md) and [report handoff](https://github.com/rongwang-blip/context-aware-comment-moderation/blob/1db58010103daba9f600b9bb0ba0855dc8cbdfdb/docs/action-items.md#dec-16-for-the-report) describe the main study. The [H3 supplement](experiments/ccc_validation/h3/README.md) records a separate validation analysis.

### D28 — Classifier selection and split discipline

Use calibrated, target-only `unitary/toxic-bert` with the default 0.50 cutoff for the course comparison. The classifier was trained on Wikipedia data. The project excluded Civil Comments / Jigsaw 2019 models because their training corpus overlaps CCC. Toxic-BERT's validation Macro-F1 was 0.604 versus 0.497 after CCC fine-tuning. The separate DeBERTa-v3-small model estimates the absolute change in toxicity with context, with validation Pearson correlation 0.58. Use the frozen split and in-context majority reference. Keep human label flips out of inference.

A cutoff of 0.87 yielded 0.72579 on validation. The team's test check at **0.90** yielded 0.607 and caught 5 of 25 positives vs. 0.612 at the default. Keep the two cutoffs distinct. Report 0.87 only as a validation-tuned comparator. No H3 test calls were made for this supplement.

### D29 — Frozen LLM policy and serving routes

Use zero-shot V2, a single-token answer and reasoning off for the main DeepSeek and Qwen runs. In the team's validation pilot comparison V2 reduced DeepSeek flags from 472 to 134 and improved Macro-F1 from 0.465 to 0.533. The official DeepSeek RQ runs used Together after Sail became unavailable. The later December 15 tuning study used Cohere FP8, and H3 used DeepInfra FP8. Qwen used Alibaba with a 19 requests/minute ceiling. Preserve provider and decoding settings when interpreting differences across runs.

### D30 — Routing, fallback and human review

Freeze the context weight at 1.5 across budgets for the course evaluation. Report both replacement and veto, where veto can only clear a classifier flag. The team selected veto on validation (0.606 to 0.649 in its comparison). For the course test tables, the four to five missing DeepSeek responses per condition keep the classifier label. Identify this fallback and give answered-only results separately. Treat simulated perfect human review as an upper bound. The human review confidence threshold is selected on validation. Keep escalation counts separate from measured dollars, token usage and latency.

### D31 — H3 scope and missing predictions

H3 uses aggregate training annotation frequencies and a majority-vote instruction. It includes the full parent every time. Compare standalone H3 configurations on shared valid replies and also compare each to the classifier on its own valid replies. Incomplete generations and held requests remain unavailable. In a deployed-policy replay only, retain the classifier prediction on unavailable reviews and charge one slot. Report the three-window DeepSeek Minimal comparison separately. The H3 report lacks per-call billing and timing.

### D32 — Report matched recall alongside Macro-F1

At a 0.50 cutoff, Astra Low review in [0.45, 0.65) gave 14 true positives and 57 false positives. A single threshold needed at least 83 false positives at that recall. A single 0.65 cutoff scored slightly higher on Macro-F1 while detecting one fewer positive. The apparent benefit was sensitive to whether the baseline could tune its cutoff. Report this as an exploratory operating trade-off, since the validation set contained only 22 positives.

AI assistance supported the offline analysis, verification, visualization and draft text in this update. The course team retains responsibility for reviewing any material included in the submitted report.
