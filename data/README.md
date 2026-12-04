# data/

Preprocessing scripts write `processed/{dataset}/{train,dev,test}.jsonl` in the
schema defined in [common/schema.py](../common/schema.py) (see the top-level README).
`raw/` and `processed/` are gitignored: never commit data.

| Dataset | Owner | Script | Status |
|---|---|---|---|
| Civil Comments in Context (CCC), Xenos et al. 2021 | Member B | [scripts/prepare_ccc.py](scripts/prepare_ccc.py) | todo |
| YNACC, Napoles et al. 2017 (Yahoo Webscope request) | Member A | [scripts/prepare_ynacc.py](scripts/prepare_ynacc.py) | todo |
| Fallback: One Million Posts, Schabus et al. 2017 | Member A | — | only if YNACC unavailable by Dec 4 |

## Tasks
- [ ] CCC: download, map in-context / out-of-context labels to `label_with_context` / `label_without_context`, set `context_flip`, use `label_with_context` as `label`.
- [ ] CCC: fixed train/dev/test split with a seed; make sure the test set has enough context-flip cases to report on.
- [ ] YNACC: request access **now**; go/no-go decision by **Dec 4**.
- [ ] YNACC: off-topic labels (with article vs. with conversation), headline, prior comments in thread order.
- [ ] If falling back to One Million Posts: comments are German, so the classifier must switch to mDeBERTa-v3.
- [ ] Record dataset sizes and label balance here once processed.
