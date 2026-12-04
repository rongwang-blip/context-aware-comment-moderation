# Usage

Everything you run in this repo, in one place. How it works: [architecture.md](architecture.md).

## 1. Install

```bash
uv sync --extra ml --extra serve --extra eval     # or: pip install -e ".[ml,serve,eval]"
```

Prefix commands with `uv run` (e.g. `uv run modcascade serve`), or activate the environment first:
`source .venv/bin/activate`.

## 2. Set up (once)

```bash
modcascade setup
```

- Converts CCC to `data/processed/ccc/` using the frozen split in `data/splits/split_manifest.csv`.
- Imports `unitary/toxic-bert` as the fast tier (`models/toxic-bert`) and calibrates it on validation.
- Writes `config/moderation.toml` (gitignored), with an escalation threshold fitted to escalate about 10% of validation
  comments.

Each step is skipped when its output already exists. To use a context-sensitivity model for confidence + context
routing:

```bash
modcascade setup --force --context-model models/context_sensitivity --context-weight 0.5 --budget 0.1
```

## 3. Run the service and the moderator UI

```bash
modcascade serve
```

Open **http://localhost:8000/ui**. From Windows with WSL, `localhost` works too.

| In the UI | What it does |
|---|---|
| **Load demo comments** | Streams 50 random validation comments through the cascade. You watch them arrive; gold labels are never sent. |
| **+ Try a comment** | Moderates a comment you type, with an optional parent comment |
| **Clear all** | Deletes every stored decision, after you confirm. The audit log in `results/decisions.jsonl` is kept. |
| Click a comment | Its path through fast tier → router → LLM → human, with the scores against their thresholds |
| Filters, search, **Live** | Narrow the list; auto-refresh |

Decisions are stored in `results/moderation.db` (SQLite), so they survive restarts. Stop the service with Ctrl+C.

From another terminal, the same replay as the demo button: `modcascade replay --n 100`.

**API key.** Locally, no key is needed. To require one, start the service with `MODERATION_API_KEY=<key> modcascade
serve` and enter the key in the UI. The service checks `Authorization: Bearer <key>` on every API call.

## 4. Research workflow

| Step | Command | Output |
|---|---|---|
| Data | `python -m modcascade.data.ccc` | `data/processed/ccc/{train,validation,test}.jsonl` |
| Leakage check | `python -m modcascade.data.overlap` (needs Civil Comments parquet in `data/raw/civil_comments/`) | `results/data/ccc_civil_comments_overlap.json` |
| Fast tier, pretrained | `python -m modcascade.classifier.pretrained --model unitary/toxic-bert --label toxic --out models/toxic-bert` | model folder, calibrated |
| Fast tier, trained | `python -m modcascade.classifier.train --task toxicity --out models/toxicity` | model folder, calibrated |
| Context model | `python -m modcascade.classifier.train --task context_sensitivity --out models/context_sensitivity` | model folder |
| Predictions | `python -m modcascade.classifier.predict --model models/toxic-bert --context-model models/context_sensitivity` | `results/classifier/ccc_{validation,test}.jsonl` |
| Throughput | `python -m modcascade.classifier.benchmark --model models/toxic-bert` | `results/benchmarks/` |
| Routing (RQ2) | `python -m modcascade.routing.sweep` (add `--llm results/llm/<model>/ccc/parent.jsonl`) | `results/routing/ccc_sweep.jsonl`, plus config lines for a budget |

Every command takes `--help`. Training options worth knowing:

- `--base-model`: default `microsoft/deberta-v3-base`.
- `--keep-head toxic`: fine-tunes a pretrained classifier's own head.
- `--task toxicity_without_context`: trains on the without-context label.
- `--precision fp32`: turns off bf16.

On Great Lakes, run the same commands inside a GPU job.

## 5. Tests

```bash
pytest
```

The tests use fake tiers, so they need no models or GPU and run in about a second.

## Where things are

| Path | What |
|---|---|
| `config/moderation.toml` | your local service config (gitignored); every option is in `config/moderation.example.toml` |
| `models/` | model folders, each with a `moderation_card.json` (gitignored) |
| `results/` | predictions, sweeps, the decision store and audit log (gitignored) |
| `data/` | raw and processed data (gitignored), the split scripts and the frozen manifest (committed) |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No config at …` | Run `modcascade setup` |
| UI says "Wrong or missing API key" | The service was started with `MODERATION_API_KEY`: enter that key and click Connect |
| "Load demo comments" is missing | Set `demo_replay = true` under `[service]` in your config and restart |
| "Demo: … is missing" | The processed data isn't there: run `modcascade setup` |
| Slow on CPU | Set `device = "cuda"` in the config if you have a GPU; on CPU, toxic-bert scores about 20 comments/s |
| Port already in use | `modcascade serve --port 8001` |
