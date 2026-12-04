# eval/ (joint)

Reads everything in `results/` and produces the figures and tables for the report.

## Files
- [metrics.py](metrics.py): macro-F1 overall, macro-F1 on CCC context-flip cases, off-topic F1 on YNACC.
- [frontier.py](frontier.py): RQ1 accuracy vs. cost (LLM tokens per comment, comments/s per GPU) for classifier-only, LLM-only and hybrid at each budget.
- [human_tier.py](human_tier.py): rank escalated comments by LLM uncertainty, give the top k% their gold label, report final accuracy.

## Tasks
- [ ] Metrics module, used by everyone else (do this first).
- [ ] Frontier plot. A first version for the **Dec 7** slides needs only CCC + `parent` + confidence routing.
- [ ] Human-tier simulation: compare uncertainty from logprob, from sample agreement, and random ordering.
- [ ] Error analysis: sample about 50 errors per tier and tag them (sarcasm, implicit insult, context dependence, topic drift).
- [ ] Report figures and tables.
