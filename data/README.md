# data/

Raw and processed data are gitignored: never commit data. The split manifest is the exception: it is committed so
both of us train and evaluate on the same comments.

## CCC pipeline

| Step | Script | Output |
|---|---|---|
| 1. Clean, label (strict majority), drop 50/50 ties | `preprocess.py` | `processed/CCC_clean.csv` |
| 2. Audit duplicates and overlaps | `audit_split.py` | printed report |
| 3. Grouped, jointly stratified split (seed 42) | `split_data.py` | `splits/split_manifest.csv` (committed), `splits/*.csv` |
| 4. Convert to the shared JSONL schema | `python -m modcascade.data.ccc` | `processed/ccc/{train,validation,test}.jsonl` |

Step 4 reads `raw/CCC.csv` and the manifest, applies the same label rules, and checks the counts against the frozen
split. The classifier, routing and LLM code read its JSONL ([schema.py](../src/modcascade/common/schema.py)).

| Split | Comments | Toxic (with context) | Context flips |
|---|---:|---:|---:|
| train | 5,584 | 63 | 291 |
| validation | 1,950 | 22 | 101 |
| test | 2,216 | 25 | 116 |

Rationale for these choices: the [decision log](../docs/decision-log.md) (D04–D11).

## Overlap with Civil Comments
CCC was sampled from Civil Comments: `python -m modcascade.data.overlap` finds all 9,750 CCC comments and their parents
in Civil Comments' **training** split, with matching labels (99.2–99.6%). Any model trained on Civil Comments has seen
CCC's test set; extra training data from Civil Comments must exclude CCC's comments and parents. Results:
`results/data/ccc_civil_comments_overlap.json`. Needs the parquet files in `raw/civil_comments/`.

## Other datasets
YNACC isn't available. Any second dataset (e.g. One Million Posts for off-topic) is optional and reported
separately (decision log D01.1).
