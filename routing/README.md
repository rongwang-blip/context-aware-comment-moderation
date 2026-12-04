# routing/ (RQ2)

**Owner: Member B.**

Routing is simulated offline. It joins the classifier and LLM prediction files
on `id` and decides, per comment, which tier's label to use. It never calls a model.

## Files
- [policies.py](policies.py): escalation scores.
  - `confidence_only`: escalate the lowest-`confidence` comments.
  - `confidence_plus_context`: (1 − confidence) + λ · context_sensitivity, with λ tuned on dev.
- [sweep.py](sweep.py): for escalation budgets of 0–100%, write accuracy, cost and context-dependent errors captured.

## Tasks
- [ ] Both policies, ranking comments by escalation score and escalating the top budget %.
- [ ] Metric: the share of the classifier's errors on `context_flip` cases that are escalated.
- [ ] Also report final macro-F1 after escalation, using the LLM `parent` condition.
- [ ] Tune λ on dev and report on test. Run on CCC only, since context-flip labels exist only there.
- [ ] Write the sweep to `results/routing/` for [eval/](../eval/) to plot.
