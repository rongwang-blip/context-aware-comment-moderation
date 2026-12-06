# llm/ (LLM tier, RQ3)

**Owner: Member A.** Open-weight LLMs served with vLLM (locally or on Great Lakes), prompted with a written community policy and a
varying amount of thread context. The same code judges escalated comments in the live service and runs the offline
experiments.

## What's already in place, and what's yours

| Part | Status |
|---|---|
| The interface the service calls ([routing/llm_tier.py](../src/modcascade/routing/llm_tier.py)) | done |
| HTTP client to vLLM, token counts, timeouts, errors ([src/llm/tier.py](src/llm/tier.py)) | done |
| Offline runner that writes the experiment files ([src/llm/run.py](src/llm/run.py)) | done |
| Config, `modcascade llm-check`, the UI's LLM step, fallback to human review on failures | done |
| A fake tier to try everything without a model (`modcascade.routing.fake_llm`) | done |
| **Serving the model**: local GPU, Great Lakes ([serve.sh](serve.sh)) or a local server | **yours** (step 1) |
| **The policy text** ([policies/toxicity.md](policies/toxicity.md)) | **yours**: draft |
| **The prompt**: `build_messages` in [src/llm/prompts.py](src/llm/prompts.py) | **yours**: TODO |
| **Reading the answer**: `parse_response` in [src/llm/prompts.py](src/llm/prompts.py) | **yours**: TODO |
| Sampling for `agreement`, the comparison model, RQ3 analysis | yours, optional parts later |

Until the two TODO functions are written, turning the tier on is safe: they raise, and every escalated comment goes to
human review, just as with the tier off.

## Step 0: environment

`llm/` is part of the repo's uv workspace, so one environment has everything:

```bash
git pull
uv sync --extra ml --extra serve --extra eval     # from the repo root (works from llm/ too)
uv run modcascade doctor
uv run modcascade setup                            # data, the fast tier, config/moderation.toml
```

The model server (e.g. vLLM) is **not** in this environment: it pins its own torch, so it runs as a separate server (step 1). The tier talks
to it over HTTP. Your existing scripts still work, e.g. `cd llm && uv run python ../data/split_data.py`.

## Step 1: serve the model

The tier talks to any server with an OpenAI-compatible `/v1/chat/completions`: set `[llm.options] base_url` and
`model` to match. Serve it wherever there's a GPU that fits; `gpt-oss-safeguard-20b` needs about 16 GB of GPU memory or
more.

| Where | How | `base_url` |
|---|---|---|
| A local GPU (Linux/WSL, ≥ 24 GB) | `pip install vllm` in its own venv, then `vllm serve openai/gpt-oss-safeguard-20b --port 8001` | `http://localhost:8001/v1` |
| Great Lakes | [serve.sh](serve.sh) (below) | via an SSH tunnel: `http://localhost:8001/v1` |
| Laptop / Mac, no big GPU | Ollama, LM Studio or llama.cpp `llama-server`; slow without a GPU | e.g. Ollama: `http://localhost:11434/v1` |

**Check log-probabilities.** `p_violation` comes from the log-probabilities of the label token, which vLLM returns.
Other servers may not; `modcascade llm-check` flags a missing `p_violation`. Without it, unsure verdicts can't be sent
to review, unless you sample several answers and report `agreement` instead.

**Speed.** The test set is about 2,200 comments per context condition, and the model reasons before it answers. Use a
GPU for the experiment runs. On a laptop, a small instruction model is fine for building and debugging the prompt;
switch `model` for the final runs.

### On Great Lakes

Once:

```bash
python3 -m venv ~/vllm-env && ~/vllm-env/bin/pip install vllm
```

Then:

```bash
sbatch llm/serve.sh            # fill in --account first; check the partition's GPUs fit the model
squeue -u $USER                # note the node
```

To reach it from your laptop, open a tunnel, then check that vLLM answers:

```bash
ssh -N -L 8001:<node>:8001 <uniqname>@greatlakes.arc-ts.umich.edu
curl localhost:8001/v1/models
```

Or run the service and the experiment runs on Great Lakes too: they only need the URL.

## Step 2: policy and prompt

Write the policy in [policies/toxicity.md](policies/toxicity.md), as a site owner would. Then fill in the two
functions in [src/llm/prompts.py](src/llm/prompts.py); their docstrings give the details.

- **`build_messages(policy, request, context)`** returns the chat messages.
  - `context` is `comment`, `parent` or `thread`: how much of `request.parent_text`, `request.thread.title` and
    `request.prior_comments` to include. This is RQ3.
  - Never include labels. The request doesn't carry them.
- **`parse_response(body)`** returns `(violates, p_violation, reasoning)` from vLLM's response.
  - `p_violation` comes from the label token's log-probabilities in the **final answer**, not the reasoning. The
    request already asks for them.
  - Raise `ValueError` if there's no usable label.

## Step 3: check it

With the tunnel open and the config's `[llm.options]` pointing at it:

```bash
uv run modcascade llm-check --factory llm.tier:create
uv run modcascade llm-check --factory llm.tier:create --text "Yeah, great job." --parent "We lost every game."
```

`llm-check` calls your tier on sample comments, prints each verdict, and checks it against the contract:
- `p_violation` is in range and agrees with `violates`
- the reasoning isn't empty
- the token counts are set

It exits non-zero if anything is off. The tests in `tests/test_llm_tier.py` check the HTTP side with a mocked vLLM:
`uv run pytest tests/test_llm_tier.py`.

## Step 4: turn it on in the service

In `config/moderation.toml`:

```toml
[llm]
enabled = true
factory = "llm.tier:create"
timeout_s = 30

[llm.options]
base_url = "http://localhost:8001/v1"
model = "openai/gpt-oss-safeguard-20b"
context = "parent"
# temperature = 0.0, max_tokens = 1024, extra_body = { reasoning_effort = "low" }, api_key_env = "VLLM_KEY"
```

Then run `uv run modcascade serve`, open http://localhost:8000/ui/ and click **Load demo comments**. Escalated comments
now show the LLM step with its verdict and reasoning, and unsure verdicts go to review. The Configuration page sets how
unsure counts as unsure (the LLM uncertainty threshold).

## Switching between models (e.g. OpenRouter)

To pick the LLM tier's model from the UI, the main config lists **profiles**, one file each:

```toml
# config/moderation.toml
[llm]
profile = "disabled"                      # the one active at startup, or a profile name

[[llm.profiles]]
name = "deepseek-v4.1-flash"
label = "DeepSeek V4.1 Flash"             # shown in the selector and the header badge
file = "moderation.deepseek-pilot.toml"   # relative to this config

[[llm.profiles]]
name = "qwen4-max"
label = "Qwen4 Max"
file = "moderation.qwen4-pilot.toml"
```

Each profile file needs an `[llm]` table. It's passed to the factory **unchanged**, so every model-specific inference
setting is preserved:

```toml
# config/moderation.deepseek-pilot.toml
[llm]
factory = "llm.tier:create"
timeout_s = 60
max_concurrency = 8

[llm.options]
base_url = "https://openrouter.ai/api/v1"
model = "deepseek/deepseek-v4.1-flash"     # OpenRouter IDs: deepseek/deepseek-v4.1-flash, qwen/qwen4-max
api_key_env = "OPENROUTER_API_KEY"         # the key itself stays in the environment
temperature = 0.0
max_tokens = 1024
extra_body = { provider = { require_parameters = true } }   # e.g. only providers that return logprobs
```

How it behaves:

- **Selecting a model:** pick one on the **Configuration** page and click **Save**. It applies to new comments without a
  restart; comments already with the LLM finish on the model they started with, and the old client closes after. The
  switch is saved, survives restarts and appears in the change history.
- **Disabled:** escalated comments go to human review.
- **Model identification:** every decision records the model in `model_versions.llm` and in each LLM verdict. The
  header shows the active model.
- **Failures:** a model that fails (no key, network, timeout) sends the comment to review. A profile whose file is
  missing or invalid shows as unavailable.
- **Credentials:** the UI never shows them; options named like `api_key` are hidden.
- **External APIs:** while a model behind an external API is active, **Load demo** is off, so dataset comments aren't
  sent to it. Evaluation runs still go through it; mind the cost.
- **Checking a profile:** `modcascade llm-check --profile deepseek-v4.1-flash`.

On OpenRouter, log-probabilities depend on the provider. Check that `llm-check` reports `p_violation`.

## Step 5: the experiment runs

```bash
uv run python -m llm.run --condition comment --split validation --limit 50   # try a prompt on validation first
uv run python -m llm.run --condition comment --split test
uv run python -m llm.run --condition parent  --split test
```

Each run writes `results/llm/<model>/ccc/test/<condition>.jsonl`, one row per comment. The fields are `id, label,
p_positive, agreement, reasoning, prompt_tokens, completion_tokens, latency_ms`
([schema.py](../src/modcascade/common/schema.py)). An interrupted run resumes where it stopped. Then:

```bash
uv run python -m modcascade.routing.sweep --llm results/llm/gpt-oss-safeguard-20b/ccc/test/parent.jsonl
```

This gives final macro-F1 and LLM tokens per comment at each escalation budget (RQ1, RQ2). Comparing the `comment`
and `parent` files gives RQ3.

**Ground rules** (decision log): iterate on the prompt with **validation** only, and run test once with the frozen
prompt (D13). Labels never go into prompts (D07).

## The contract, for reference

`judge(request, task) -> LLMVerdict`, called once per escalated comment and task:

| Field | Meaning |
|---|---|
| `task` | `task.name` |
| `violates` | the label |
| `p_violation` | P(violation) from the label token's probability. Needed to send unsure verdicts to review. |
| `agreement` | optional: the share of n samples agreeing with `violates` (`[llm.options] samples`, if you add sampling) |
| `reasoning` | shown to moderators |
| `model`, `prompt_tokens`, `completion_tokens` | for the cost analysis |

Raising, or taking longer than `timeout_s`, is fine: the router treats it as "LLM unavailable" and the comment goes to
review. It never gets removed because of a failure.

## Files

| File | What it is |
|---|---|
| [src/llm/prompts.py](src/llm/prompts.py) | **the prompt and the parsing (TODO)** |
| [src/llm/tier.py](src/llm/tier.py) | the live tier: vLLM client, `create(settings)` factory |
| [src/llm/run.py](src/llm/run.py) | offline runs over a split, per context condition |
| [serve.sh](serve.sh) | Slurm job that serves the model with vLLM |
| [policies/](policies/) | policy texts, referenced by each task's `llm_policy` in the config |

## Tasks
- [ ] Serve `openai/gpt-oss-safeguard-20b` (step 1): local GPU or Great Lakes; record the GPU type and memory.
- [ ] Policy text and prompt (step 2); iterate on validation only.
- [ ] `p_violation` from the final answer's label token.
- [ ] `llm-check` passes (step 3); tier on in the service (step 4).
- [ ] Test runs for `comment` and `parent` (step 5).
- [ ] Optional: sampling-based `agreement` for the human-tier ranking (a subset is fine).
- [ ] Optional: a general instruction-tuned comparison model (`[llm.options] model`, run.py on a subset).
- [ ] RQ3 analysis: score vs. tokens per condition, broken out on context-flip cases.
