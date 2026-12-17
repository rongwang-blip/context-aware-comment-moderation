# eval/

Reads everything in `results/` and produces the figures and tables for the report.

## Files
- [metrics.py](metrics.py): macro-F1 (overall and on CCC context-flip cases) and the share of errors escalated.
- [frontier.py](frontier.py): RQ1 accuracy vs. cost (LLM tokens per comment, comments/s per GPU) for classifier-only, LLM-only and hybrid at each budget.
- [human_tier.py](human_tier.py): rank escalated comments by LLM uncertainty, give the top k% their gold label, report final accuracy.
