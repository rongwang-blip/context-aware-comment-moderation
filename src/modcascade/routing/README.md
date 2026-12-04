# routing/ (RQ2, and the live cascade)

**Owner: Member B.**

The routing rule lives in [policies.py](policies.py) and is the same code in both places it runs:

- **Live:** [pipeline.py](pipeline.py) moderates comments for the service. Fast tier → escalate if the policy's score
  reaches the task's threshold → LLM tier → human review if the LLM is unsure or unavailable.
- **Offline:** [sweep.py](sweep.py) compares policies at equal escalation budgets on the test set, and fits the live
  threshold for a chosen budget on validation.

## Files

| File | What it does |
|---|---|
| [policies.py](policies.py) | `ConfidenceOnly`, `ConfidencePlusContext(weight)`, budget → threshold, LLM uncertainty |
| [router.py](router.py) | one task's verdict for one comment: allow, remove or escalate |
| [pipeline.py](pipeline.py) | the cascade across tasks and tiers; never removes a comment because something failed |
| [llm_tier.py](llm_tier.py) | **the interface the LLM tier implements**, loaded by name from the config |
| [audit.py](audit.py) | the decision log (JSON lines) |
| [sweep.py](sweep.py) | the RQ2 experiment and the deploy threshold |

## Decision rules
For each task, with `p` the calibrated P(violation) and `cs` the context sensitivity (0 without a parent):

- `confidence_only`: score = 1 − max(p, 1 − p)
- `confidence_plus_context`: score = 1 − max(p, 1 − p) + weight × cs

If the score is at or above `escalation_threshold`, the comment goes to the LLM. Otherwise the classifier's label
stands: remove if `p ≥ decision_threshold`, allow if not. Across tasks, remove beats review, which beats allow.
An LLM verdict whose uncertainty is at or above `human.uncertainty_threshold` goes to review.

## RQ2 metrics (sweep output)
- `context_errors_captured`: share of the classifier's errors on context-flip comments that were escalated (the main RQ2 number)
- `errors_captured`: the same over all errors
- `macro_f1_oracle`: final macro-F1 if every escalated comment got its gold label (an upper bound)
- `macro_f1_llm`: final macro-F1 with real LLM labels (`--llm results/llm/...`)
- A `random` policy at each budget is the floor to beat.

## To do
- [ ] Rerun the sweep with the `deberta-v3-base` models.
- [ ] Add LLM predictions (`--llm`) once `llm/` has CCC runs.
- [ ] Human-tier simulation in `eval/human_tier.py`, using `policies.llm_uncertainty`.
