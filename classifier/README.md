# classifier/ (fast tier)

**Owner: Member B.** Also owns [routing/](../routing/) and the throughput benchmarks.

Comment-only DeBERTa-v3 classifiers whose confidence is calibrated, plus the
context-sensitivity estimator used for routing in RQ2.

**Reads:** `data/processed/{dataset}/*.jsonl`
**Writes:** `results/classifier/{dataset}_{split}.jsonl` with
`id, p_positive, confidence, context_sensitivity, latency_ms` (see [common/schema.py](../common/schema.py)).

## Files
- [train.py](train.py): fine-tune DeBERTa-v3 on `text` only, one model per task.
- [calibrate.py](calibrate.py): fit a temperature on dev; report ECE before and after.
- [context_sensitivity.py](context_sensitivity.py): estimator trained on CCC's with/without-context labels.
- [predict.py](predict.py): write prediction files for dev and test, with per-comment latency.

## Tasks
- [ ] Toxicity classifier on CCC (`deberta-v3-base`; try `-large` if there's time).
- [ ] Off-topic classifier on YNACC (or mDeBERTa if using One Million Posts).
- [ ] Temperature scaling on dev, ECE plus a reliability diagram.
- [ ] Context-sensitivity estimator (Xenos et al. 2021): predict `context_flip`, or |with − without| if the labels are scores, from comment + parent.
- [ ] Prediction files for dev and test. Routing thresholds are tuned on dev and reported on test.
- [ ] Throughput: comments/s per GPU at a realistic batch size, on the same GPU type as the LLM runs.

## Deadlines
- Dec 4: CCC classifier trained.
- Dec 6: calibrated predictions and context-sensitivity scores in `results/` for the first frontier plot.
