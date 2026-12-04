# classifier/ (fast tier)

**Owner: Member B.** Also owns [routing/](../routing/), [service/](../service/) and the throughput benchmarks.

Comment-only DeBERTa-v3 classifiers whose confidence is calibrated, plus the context-sensitivity estimator used for
routing in RQ2.

**Reads:** `data/processed/{dataset}/*.jsonl`
**Writes:** model folders under `models/` (gitignored), and `results/classifier/{dataset}_{split}.jsonl` with
`id, p_positive, confidence, context_sensitivity, latency_ms` (see [common/schema.py](../common/schema.py)).

## Workflow

```bash
uv sync --extra ml --extra serve --extra eval     # or: pip install -e ".[ml,serve,eval]"
python -m modcascade.data.ccc
python -m modcascade.classifier.train --task toxicity --dataset ccc --out models/toxicity
python -m modcascade.classifier.train --task context_sensitivity --dataset ccc --out models/context_sensitivity
python -m modcascade.classifier.predict --model models/toxicity --context-model models/context_sensitivity --dataset ccc
python -m modcascade.classifier.benchmark --model models/toxicity --dataset ccc
python -m modcascade.routing.sweep --dataset ccc
```

`train` fits the temperature on validation at the end. Run `calibrate` again only to recalibrate on other data.

### Pretrained toxicity models
```bash
python -m modcascade.classifier.pretrained --model unitary/toxic-bert --label toxic --out models/toxic-bert
python -m modcascade.classifier.train --task toxicity --base-model unitary/toxic-bert --keep-head toxic \
    --out models/toxic-bert-ccc --lr 1e-5      # fine-tune its own "toxic" head on CCC
```

**Leakage:** every CCC comment (and parent) is in Civil Comments' training split, with matching labels
(`python -m modcascade.data.overlap`). Models trained on Civil Comments / Jigsaw 2019, such as
`unitary/unbiased-toxic-roberta`, `s-nlp/roberta_toxicity_classifier`, `martin-ha/toxic-comment-model` or Detoxify's
multilingual model, have seen the test set: don't evaluate them on CCC. `unitary/toxic-bert` (Jigsaw 2018, Wikipedia
comments) hasn't.

### Results so far (validation split, with-context labels, laptop smoke runs)

| Model | ROC-AUC | Avg. precision | Macro-F1 @ 0.5 |
|---|---:|---:|---:|
| `deberta-v3-small`, trained on CCC (2 epochs) | 0.744 | 0.040 | 0.497 |
| `unitary/toxic-bert`, as is (calibrated) | **0.936** | **0.340** | **0.604** |
| `unitary/toxic-bert`, fine-tuned on CCC (best of 2 epochs) | 0.945 | 0.308 | 0.497 |

With 63 toxic training comments, fine-tuning didn't help: the model learned to rarely say toxic. `toxic-bert` as is is
the fast tier to beat.

## Files

| File | What it does |
|---|---|
| [artifacts.py](artifacts.py) | `moderation_card.json` in each model folder: task, input format, temperature, dev metrics, version |
| [model.py](model.py) | `Scorer`: one model folder loaded for inference, with the same input handling as training |
| [tier.py](tier.py) | `FastTier`: every task's classifier plus the context estimator, run on a batch of requests |
| [calibration.py](calibration.py) | temperature scaling and expected calibration error (ECE) |
| [train.py](train.py) | fine-tunes with the HF Trainer, keeps the best dev epoch, calibrates, writes the card |
| [calibrate.py](calibrate.py) | refits the temperature on any split |
| [predict.py](predict.py) | writes prediction files for the offline experiments |
| [benchmark.py](benchmark.py) | measures comments/s per GPU at several batch sizes |
| [pretrained.py](pretrained.py) | imports a Hub classifier (e.g. `unitary/toxic-bert`) as a model folder and calibrates it |

## Models

| Task | Input | Target |
|---|---|---|
| `toxicity` | comment | with-context majority label |
| `off_topic` | comment | off-topic label (once a dataset is chosen) |
| `context_sensitivity` | (parent, comment) | \|toxic share with context − without\| (regression, Xenos et al. 2021) |

## Tasks
- [x] Training, calibration, prediction and benchmark code; smoke-tested with `deberta-v3-small`.
- [x] Pretrained `toxic-bert` support and the Civil Comments overlap check.
- [ ] **Decide the fast-tier model and training target with the team** (decision log D12; results above).
- [ ] Context-sensitivity model at full size (`deberta-v3-base`) on Great Lakes.
- [ ] Off-topic classifier once its dataset is decided (mDeBERTa if German).
- [ ] Reliability diagram for the report.
- [ ] Throughput on the same GPU type as the LLM runs.

### Note on CCC labels
Only 119 of 9,929 CCC comments (1.2%) are toxic by the with-context majority; without context it's 715. Each of dev and
test therefore has about 12 toxic comments, too few for a reliable toxicity F1 or to train on well. Options: train on
the full Civil Comments (about 1.8M comments, minus CCC's), and use CCC for evaluation and the context estimator; or
lower the toxic cutoff (≥ 0.4 gives 467 positives).

## Deadlines
- Dec 4: CCC classifier trained.
- Dec 6: calibrated predictions and context-sensitivity scores in `results/` for the first frontier plot.
