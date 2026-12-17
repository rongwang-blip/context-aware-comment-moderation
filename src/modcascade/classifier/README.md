# classifier/ (fast tier)

**Owner: Felix Shen.** Also owns [routing/](../routing/), [service/](../service/) and the throughput benchmarks.

Calibrated comment-only classifiers (the reported fast tier is `unitary/toxic-bert`, temperature-scaled), plus the context-sensitivity estimator used for
routing in RQ2.

**Reads:** `data/processed/{dataset}/*.jsonl`
**Writes:** model folders under `models/` (gitignored), and `results/classifier/{dataset}_{split}.jsonl` with
`id, p_positive, confidence, context_sensitivity, latency_ms` (see [common/schema.py](../common/schema.py)).

## Workflow

The commands are in [docs/usage.md](../../../docs/usage.md#4-research-workflow).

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

### Results (validation split, with-context labels)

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
| `context_sensitivity` | (parent, comment) | \|toxic share with context − without\| (regression, Xenos et al. 2021) |
