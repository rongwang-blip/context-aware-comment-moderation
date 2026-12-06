# Usage

Everything you run in this repo, in one place. How it works: [architecture.md](architecture.md).

## Commands at a glance

| What | Command |
|---|---|
| Install | `uv sync --extra ml --extra serve --extra eval` |
| Check this machine | `uv run modcascade doctor` |
| Set up once | `uv run modcascade setup` |
| **Run the backend and the UI** | `uv run modcascade serve`, then open http://localhost:8000/ui/ |
| Work on the UI (hot reload) | `uv run modcascade dev`, then open http://localhost:5173/ui/ |
| Check the LLM tier | `uv run modcascade llm-check` |
| Score the cascade on a split | `uv run modcascade evaluate --split validation`, or the UI's **Evaluation** page |
| Tests | `uv run pytest` |

The backend and frontend run as **one server**. `modcascade serve` serves the API and the built UI together; Node is
only needed to change the UI. Prefix commands with `uv run`, or activate the environment once with
`source .venv/bin/activate`.

## 1. Install and check

```bash
uv sync --extra ml --extra serve --extra eval     # or: pip install -e ".[ml,serve,eval]"
modcascade doctor
```

`doctor` checks Python, the packages, the GPU, the data, the models, the config, the UI build, Node (only for UI work)
and port 8000. For anything missing it prints the command that fixes it, and it exits non-zero if something won't run.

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
modcascade serve                 # --port 8001 if 8000 is taken; --reload restarts on Python changes
```

Open **http://localhost:8000/ui/**. From Windows with WSL, `localhost` works too.

The UI has four pages:

- **Moderation**: decisions, and each comment's path through the cascade.
- **Evaluation**: a whole split through the cascade, scored against the gold labels.
- **Configuration**: change the live settings.
- **Docs**: this documentation, with its diagrams.

| On the Moderation page | What it does |
|---|---|
| **Load demo comments** | Streams 50 random validation comments through the cascade. You watch them arrive; gold labels are never sent. |
| **+ Try a comment** | Moderates a comment you type, with an optional parent comment |
| **Clear all** | Deletes every stored decision, after you confirm. The audit log in `results/decisions.jsonl` is kept. |
| Click a comment | Its path through fast tier → router → LLM → human, with the scores against their thresholds |
| Filters, search, **Live** | Narrow the list; auto-refresh |

Decisions are stored in `results/moderation.db` (SQLite), so they survive restarts. Stop the service with Ctrl+C.

### Evaluating against the gold labels

The **Evaluation** page runs every comment of a split (validation, test or train) through the current cascade, then
compares the decisions with the gold labels. Gold labels never enter the cascade: each comment goes in as a live site
would send it, and its label only scores the decision afterwards. Runs don't add anything to the Moderation page.

| Shown | Meaning |
|---|---|
| Sent to the LLM | how many comments the router escalated past the fast tier |
| Sent to human review | how many the LLM was unsure of, or couldn't answer |
| Auto-decided accuracy | accuracy on the comments the system decided itself, with their coverage |
| Macro-F1, fast tier alone vs. cascade | review decisions get the gold label: an upper bound for idealized moderators |
| Fast-tier errors escalated | of the fast tier's mistakes, the share the router sent on; the context-flip share is RQ2's measure |
| Decisions vs. gold, by tier, context flips | a confusion matrix, each tier's accuracy, and the context-flip subset |
| Comments | errors, false removals, missed, review, escalated or context flips; open one to see its path |

Every figure comes with a **95% bootstrap confidence interval**, from 1,000 resamples of the comments. Read them: each
split has only about 25 toxic comments, so one comment moves recall by about 4 points. The cascade's gain over the fast
tier alone uses a paired interval, and the page labels it "real gain" when the interval excludes zero.

Each run records the configuration revision it ran under. So you can change a threshold on the Configuration page,
run again, and compare the runs. Tune on **validation**, and run **test** once for the report.

The same evaluation, without the UI (it also shows on the page if the config has a `store`):

```bash
modcascade evaluate --split validation      # prints the scores; writes results/evaluation/<split>-<run>.json
```

The page needs `evaluation = true` under `[service]`; `modcascade setup` sets it. Leave it off in production.

To stream comments into the **Moderation** page instead, e.g. a whole split:
`modcascade replay --split test --n 100000 --batch 64 --delay 0`.

### Changing settings while it runs

The **Configuration** page edits the thresholds (escalation, decision, LLM uncertainty), the routing policy and context
weight, the fallback when the LLM is unavailable, and the demo switch.

- **Save:** changes apply to the next comments without a restart. They're stored in the database as an override of
  `config/moderation.toml` and survive restarts. Every decision records the configuration revision it was made under.
- **Reset to file:** drops the override, so the config file's values apply again.
- **Reload file:** re-reads `config/moderation.toml` after you edit it. An override, if there is one, still wins.

Model paths, the device, batching, the store and the LLM plug-in are shown read-only. They need a restart: edit the
file, then restart `modcascade serve`.

From another terminal, the same replay as the demo button: `modcascade replay --n 100`.

**API key.** Locally, no key is needed. To require one, start the service with `MODERATION_API_KEY=<key> modcascade
serve` and enter the key in the UI. The service checks `Authorization: Bearer <key>` on every API call.

### The LLM tier

Until the LLM tier is on, escalated comments go straight to human review. With several models listed as profiles
(e.g. DeepSeek and Qwen on OpenRouter), the **Configuration** page switches between them and "Disabled" while the
service runs, and the header shows the active model. To set it up, follow
**[llm/README.md](../llm/README.md)**: serve the model with vLLM, write the prompt, check it with `modcascade llm-check`,
then set `[llm] enabled = true` in `config/moderation.toml` and restart.

To see the whole cascade, LLM step included, before the real tier exists, use the stand-in tier, which is a word list
and not a model:

```toml
[llm]
enabled = true
factory = "modcascade.routing.fake_llm:create"
```

### Working on the UI

The UI is React + Tailwind with [shadcn/ui](https://ui.shadcn.com) components (Radix, "Nova" style) in `ui/`. The
shadcn components are copied into `ui/src/components/ui/`, so they can be edited like the rest of the code. Add more
with `cd ui && npx shadcn@latest add <component>`. The build is committed into the Python package
(`src/modcascade/service/static/`), so running the service needs no Node. To change the UI:

```bash
modcascade dev                   # installs the UI's packages the first time
```

This runs the backend with auto-reload and the UI's dev server with hot reload. Build files have stable names (no
content hashes), so a rebuild only changes the files whose content changed. Open http://localhost:5173/ui/; Ctrl+C
stops both. When you're done, build into the package and commit the result:

```bash
cd ui && npm run build
```

### Deploying

The same command, with production settings:

```bash
MODERATION_API_KEY=<a long random key> modcascade serve --host 0.0.0.0 --port 8000
```

- **Config:** in the server's `config/moderation.toml`, set `demo_replay = false` and `device = "cuda"` if there is a
  GPU. Copy the model folders (`models/`) to the server, or run `modcascade setup` there.
- **Workers:** run one process per GPU (each loads its own models); the service batches requests itself. To use several
  GPUs, run one process per GPU on its own port behind a load balancer, with `device = "cuda:N"`.
- **Network:** put it behind a reverse proxy with HTTPS (nginx, Caddy). Every API call and the UI need the key. The
  store (`results/moderation.db`) holds comment text, so keep `results/` private and back it up if decisions matter.
- **Health checks:** `GET /healthz` (process up) and `GET /readyz` (models loaded).
- **Great Lakes:** run the service in a GPU job only for demos or benchmarks. Training and prediction commands work the
  same there in batch jobs.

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
| Routing (RQ2) | `python -m modcascade.routing.sweep` (add `--llm results/llm/<model>/ccc/test/parent.jsonl`) | `results/routing/ccc_sweep.jsonl`, plus config lines for a budget |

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
| "Load demo comments" is missing | Turn on **Demo comments** on the Configuration page |
| UI says "The UI isn't built" | `cd ui && npm install && npm run build` |
| The UI looks outdated after a pull | The build is committed, so `git pull` and restart `modcascade serve` (no Node needed), then refresh the page. The service tells browsers to check for new files on every load. |
| Anything else | `modcascade doctor` |
| "Demo: … is missing" | The processed data isn't there: run `modcascade setup` |
| Slow on CPU | Set `device = "cuda"` in the config if you have a GPU; on CPU, toxic-bert scores about 20 comments/s |
| Port already in use | `modcascade serve --port 8001` |
