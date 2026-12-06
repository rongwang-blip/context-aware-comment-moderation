"""The `modcascade` command: set up, run and feed the moderation service.

    modcascade doctor    # check this machine: Python, packages, GPU, data, models, config, UI build
    modcascade setup     # data, the toxic-bert fast tier, and config/moderation.toml with a fitted threshold
    modcascade serve     # the service and the moderator UI, at http://localhost:8000/ui/
    modcascade dev       # for UI work: the service with auto-reload plus the UI's dev server
    modcascade llm-check # call the configured LLM tier on sample comments and check its answers
    modcascade evaluate  # a whole split through the cascade, scored against the gold labels
    modcascade replay    # stream dataset comments through a running service

Research steps (training, prediction, sweeps) keep their own commands: see docs/usage.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from modcascade.common import schema

CONFIG = schema.REPO_ROOT / "config" / "moderation.toml"
FAST_TIER = schema.REPO_ROOT / "models" / "toxic-bert"
CONTEXT_MODEL = schema.REPO_ROOT / "models" / "context_sensitivity"

CONFIG_TEMPLATE = """\
# Written by `modcascade setup` for this machine (gitignored). Every option: config/moderation.example.toml
[service]
device = "auto"
store = "../results/moderation.db"          # decisions + comments for the UI (SQLite); wipe from the UI
decision_log = "../results/decisions.jsonl" # append-only audit log
demo_replay = true                          # the UI's "Load demo comments" button
evaluation = true                           # the UI's Evaluation page (scores splits against gold labels)

[[tasks]]
name = "toxicity"
model = "{model}"
reason = "harassment"
escalation_threshold = {threshold:.6f}   # escalates ~{budget:.0%} of validation comments
llm_policy = "{policy_file}"

[routing]
policy = "{policy}"
{context}

{llm}
"""

LLM_SINGLE = """\
# The LLM tier for escalated comments (llm/README.md). Until it's on, escalations go to human review.
# To try the cascade end to end without a model: factory = "modcascade.routing.fake_llm:create"
[llm]
enabled = false
factory = "llm.tier:create"
timeout_s = 30

[llm.options]
base_url = "http://localhost:8001/v1"   # the vLLM server (llm/serve.sh)
model = "openai/gpt-oss-safeguard-20b"
context = "parent"                      # how much thread context to show: comment | parent | thread"""

LLM_PROFILES = """\
# The LLM tier for escalated comments: pick a model on the Configuration page (llm/README.md). Profiles calling
# OpenRouter need OPENROUTER_API_KEY in the environment of `modcascade serve`. Until one is on, escalations go to review.
[llm]
profile = "disabled"
"""

# Labels for the selector, by model id; other profiles show their model id
KNOWN_MODELS = {"deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash", "qwen/qwen4-max": "Qwen4 Max"}


def llm_section() -> str:
    """The config's LLM part: the pilot profiles in config/ if there are any, else a single (off) tier."""
    import tomllib

    blocks = []
    for path in sorted(CONFIG.parent.glob("moderation.*-pilot.toml")):
        try:
            model = str(tomllib.loads(path.read_text()).get("llm", {}).get("options", {}).get("model", ""))
        except tomllib.TOMLDecodeError:
            continue
        name = path.name.removeprefix("moderation.").removesuffix(".toml")
        label = next((v for k, v in KNOWN_MODELS.items() if model.startswith(k)), model or name)
        blocks.append(f'\n[[llm.profiles]]\nname = "{name}"\nlabel = "{label}"\nfile = "{path.name}"\n')
    return LLM_PROFILES + "".join(blocks) if blocks else LLM_SINGLE


def _relative(path: Path) -> str:
    return os.path.relpath(path, CONFIG.parent)


def fit_config(model: Path, context_model: Path | None, weight: float, budget: float) -> str:
    """The config text, with the escalation threshold that escalates `budget` of validation comments."""
    from modcascade.classifier.model import Scorer
    from modcascade.routing.policies import make_policy, threshold_for_budget

    examples = list(schema.iter_examples("ccc", "validation"))
    p = Scorer(model).score([e["text"] for e in examples])
    cs = None
    if context_model:
        with_parent = [e for e in examples if e["parent_text"]]
        scores = Scorer(context_model).score([e["text"] for e in with_parent], [e["parent_text"] for e in with_parent])
        by_id = {e["id"]: float(s) for e, s in zip(with_parent, scores, strict=True)}
        cs = [by_id.get(e["id"], 0.0) for e in examples]
    policy = make_policy("confidence_plus_context" if context_model else "confidence_only", weight)
    threshold = threshold_for_budget(policy.score(p, cs), budget)
    context = (
        f'context_model = "{_relative(context_model)}"\ncontext_weight = {weight}' if context_model else
        "# Add a context model (python -m modcascade.classifier.train --task context_sensitivity ...) and rerun\n"
        "# `modcascade setup --context-model PATH --force` for confidence + context routing."
    )
    policy_file = schema.REPO_ROOT / "llm" / "policies" / "toxicity-pilot.md"
    if not policy_file.is_file():
        policy_file = schema.REPO_ROOT / "llm" / "policies" / "toxicity.md"
    return CONFIG_TEMPLATE.format(
        model=_relative(model), threshold=threshold, budget=budget, policy=policy.name, context=context,
        policy_file=_relative(policy_file), llm=llm_section(),
    )


def setup(args: argparse.Namespace) -> None:
    from modcascade.data import ccc

    if not schema.processed_path("ccc", "validation").is_file():
        print("Preparing CCC from the frozen split…")
        ccc.prepare()
    else:
        print("CCC data: ready")

    if not (FAST_TIER / "moderation_card.json").is_file():
        print(f"Importing {args.fast_tier} as the fast tier and calibrating it…")
        from modcascade.classifier.pretrained import import_model

        import_model(args.fast_tier, FAST_TIER)
    else:
        print(f"Fast tier: {_relative(FAST_TIER)} ready")

    train_context_model(args)

    if CONFIG.exists() and not args.force:
        print(f"Config: {CONFIG} exists (--force rewrites it)")
    else:
        context = args.context_model or (CONTEXT_MODEL if (CONTEXT_MODEL / "moderation_card.json").is_file() else None)
        print("Fitting the escalation threshold on validation…")
        CONFIG.write_text(fit_config(FAST_TIER, context, args.context_weight, args.budget))
        print(f"Config: wrote {CONFIG}" + ("" if context else " (confidence-only routing: no context model yet)"))
    print("\nNext: modcascade serve")


def train_context_model(args: argparse.Namespace) -> None:
    """Trains the context-sensitivity model if it's missing, when a GPU makes that quick (~15 minutes)."""
    import subprocess

    if args.context_model or (CONTEXT_MODEL / "moderation_card.json").is_file():
        print(f"Context model: {_relative(args.context_model or CONTEXT_MODEL)} ready")
        return
    command = [sys.executable, "-m", "modcascade.classifier.train", "--task", "context_sensitivity",
               "--dataset", "ccc", "--base-model", args.context_base_model, "--out", str(CONTEXT_MODEL),
               "--epochs", "3", "--batch-size", "16"]
    if args.skip_context_model:
        print("Context model: skipped (--skip-context-model); routing will be confidence only")
        return
    import torch

    if not torch.cuda.is_available():
        print("Context model: missing, and there's no GPU (training on CPU takes hours). Train it on a GPU with:\n  uv run python "
              + " ".join(command[1:]).replace(str(schema.REPO_ROOT) + "/", "")
              + "\nUntil then, routing is confidence only.")
        return
    print(f"Training the context-sensitivity model ({args.context_base_model}, 3 epochs, ~15 minutes on a GPU)…")
    subprocess.run(command, check=True)


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    config = Path(args.config).resolve()
    if not config.is_file():
        sys.exit(f"No config at {config}: run `modcascade setup` first")
    os.environ["MODERATION_CONFIG"] = str(config)
    host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Moderator UI: http://{host}:{args.port}/ui/   (Ctrl+C to stop)")
    uvicorn.run(
        "modcascade.service.app:app", host=args.host, port=args.port, workers=1, log_level="info",
        reload=args.reload, reload_dirs=[str(Path(__file__).parent)] if args.reload else None,
    )


def doctor(args: argparse.Namespace) -> None:
    from modcascade.doctor import report, run_checks

    sys.exit(report(run_checks()))


def dev(args: argparse.Namespace) -> None:
    """The service with auto-reload and Vite on :5173, which forwards API calls to the service. Ctrl+C stops both."""
    import signal
    import subprocess
    import time

    ui = schema.REPO_ROOT / "ui"
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm isn't installed: install Node 20+ to work on the UI (`modcascade serve` needs no Node)")
    if not CONFIG.is_file():
        sys.exit(f"No config at {CONFIG}: run `modcascade setup` first")
    if not (ui / "node_modules").is_dir():
        print("Installing the UI's packages…")
        subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=ui, check=True)

    # Own process groups, so Ctrl+C stops each server and everything it started
    processes = [
        subprocess.Popen([sys.executable, "-m", "modcascade.cli", "serve", "--reload", "--port", str(args.port)], start_new_session=True),
        subprocess.Popen([npm, "run", "dev", "--", "--strictPort"], cwd=ui, start_new_session=True,
                         env={**os.environ, "MODCASCADE_API": f"http://localhost:{args.port}"}),
    ]
    print(f"\nUI with hot reload: http://localhost:5173/ui/   API: http://localhost:{args.port}   (Ctrl+C stops both)\n")
    try:
        while all(p.poll() is None for p in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


def llm_check(args: argparse.Namespace) -> None:
    """Loads the LLM tier the config names, calls it on sample comments (or --text), and checks every answer."""
    import asyncio

    from modcascade.common.contract import ModerationRequest
    from modcascade.common.settings import load_settings
    from modcascade.routing.llm_tier import SAMPLES, check_tier, load_llm_tier

    from modcascade.common.settings import DISABLED
    from modcascade.routing.llm_tier import build_tier, load_profiles

    settings = load_settings(args.config)
    profile_name = args.profile or (settings.llm.profile if settings.llm.profiles else None)
    if args.factory:
        settings.llm.enabled, settings.llm.factory = True, args.factory
        tier = load_llm_tier(settings)
    elif profile_name and profile_name != DISABLED:
        profiles = load_profiles(settings.llm)
        if profile_name not in profiles:
            sys.exit(f"No LLM profile {profile_name!r}: the config lists {sorted(profiles)}")
        handle = build_tier(profiles[profile_name], settings)
        tier, settings.llm = handle.tier, profiles[profile_name].settings
        settings.llm.factory = f"{settings.llm.factory} (profile {profile_name})"
    elif settings.llm.enabled and not settings.llm.profiles:
        tier = load_llm_tier(settings)
    else:
        sys.exit("No LLM tier to check: enable [llm], pick a profile with --profile, or pass --factory module:function")
    task = settings.tasks[0]
    samples = [ModerationRequest(comment_id="check", text=args.text, parent_text=args.parent)] if args.text else SAMPLES

    async def run():
        try:
            return await check_tier(tier, task, settings.llm.timeout_s, samples)
        finally:
            await tier.aclose()

    print(f"LLM tier {settings.llm.factory}, task {task.name}, policy {task.llm_policy}\n")
    failed = 0
    for r in asyncio.run(run()):
        v = r.verdict
        print(f"── {r.request.text}")
        if r.request.parent_text:
            print(f"   (reply to: {r.request.parent_text})")
        if v:
            print(f"   violates={v.violates}  p={v.p_violation}  agreement={v.agreement}  {v.model}  "
                  f"{v.prompt_tokens}+{v.completion_tokens} tokens  {r.seconds:.1f}s")
            print(f"   reasoning: {v.reasoning[:300]}")
        for problem in r.problems:
            print(f"   ✗ {problem}")
        failed += bool(r.problems)
        print()
    print("All answers follow the contract." if not failed else f"{failed} answer(s) have problems.")
    sys.exit(1 if failed else 0)


def evaluate(args: argparse.Namespace) -> None:
    """Runs a split through the configured cascade and prints its scores; the run also shows on the Evaluation page."""
    import asyncio
    import json

    from modcascade.common.settings import load_settings
    from modcascade.service.app import _build_runtime
    from modcascade.service.evaluation import EvaluationStore, load_split, run_evaluation

    path = Path(args.config).resolve()
    settings = load_settings(path)

    async def run() -> tuple[str, dict]:
        rt = await _build_runtime(settings, path)
        store = EvaluationStore(settings.service.store or ":memory:")
        try:
            examples = load_split("ccc", args.split, args.limit)
            config = rt.config.effective.model_dump() if rt.config else {}
            run_id = store.create("ccc", args.split, len(examples), rt.pipeline.versions.get("config", ""), config)
            print(f"Evaluating {len(examples)} {args.split} comments (configuration {rt.pipeline.versions.get('config')})…")
            return run_id, await run_evaluation(rt.pipeline, store, run_id, examples)
        finally:
            store.close()
            await rt.scorer.batcher.stop()
            if rt.pipeline.llm_handle is not None:
                await rt.pipeline.llm_handle.aclose()

    run_id, m = asyncio.run(run())
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731

    def ci(key: str, as_pct: bool = False) -> str:
        bounds = m["ci"].get(key)
        if not bounds:
            return ""
        return "[" + "–".join(pct(b) if as_pct else f"{b:.3f}" for b in bounds) + "]"

    print(f"""
comments            {m['n']} ({m['toxic']} toxic)
sent to the LLM     {m['escalated']} ({pct(m['escalation_rate'])}), {m['llm_calls']} LLM calls
sent to review      {m['review']} ({pct(m['review_rate'])})
decided by          {m['decided_by']}
auto-decided        coverage {pct(m['auto']['coverage'])}, accuracy {pct(m['auto']['accuracy'])}, macro-F1 {m['auto']['macro_f1'] or 0:.3f}
macro-F1            fast tier alone {m['macro_f1_fast_only']:.3f} {ci('macro_f1_fast_only')} · cascade + oracle review {m['macro_f1_oracle']:.3f} {ci('macro_f1_oracle')}
gain over fast tier {m['macro_f1_oracle'] - m['macro_f1_fast_only']:+.3f} {ci('macro_f1_gain')}
fast-tier errors    {m['fast_errors']}, escalated {pct(m['fast_errors_escalated'])} {ci('fast_errors_escalated', True)} (context-flip ones {pct(m['context_errors_escalated'])} {ci('context_errors_escalated', True)})

[…] = {m['ci_level']:.0%} bootstrap intervals ({m['bootstrap_resamples']} resamples of the comments)
""")
    out = schema.RESULTS_DIR / "evaluation" / f"{args.split}-{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2) + "\n")
    print(out)


def replay(args: argparse.Namespace) -> None:
    import asyncio

    from modcascade.service.replay import demo_examples
    from modcascade.service.replay import replay as run

    examples = demo_examples("ccc", args.split, args.n, args.seed)
    print(dict(asyncio.run(run(args.url, os.environ.get("MODERATION_API_KEY"), examples, args.batch, args.delay))))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="modcascade", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("doctor", help="check this machine and say how to fix what's missing")
    p.set_defaults(run=doctor)

    p = commands.add_parser("setup", help="prepare data, the fast tier and a config")
    p.add_argument("--fast-tier", default="unitary/toxic-bert", help="Hub classifier to import as the fast tier")
    p.add_argument("--context-model", type=Path, help=f"context-sensitivity model (default: {_relative(CONTEXT_MODEL)} if present)")
    p.add_argument("--context-weight", type=float, default=1.5, help="tuned on validation by routing.sweep")
    p.add_argument("--context-base-model", default="microsoft/deberta-v3-small",
                   help="the encoder the context model is trained from")
    p.add_argument("--skip-context-model", action="store_true", help="don't train the context model if it's missing")
    p.add_argument("--budget", type=float, default=0.1, help="share of comments to escalate past the fast tier")
    p.add_argument("--force", action="store_true", help="rewrite an existing config")
    p.set_defaults(run=setup)

    p = commands.add_parser("serve", help="run the service and the moderator UI")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true", help="restart when the Python code changes (development)")
    p.set_defaults(run=serve)

    p = commands.add_parser("dev", help="the service with auto-reload plus the UI dev server, for UI work")
    p.add_argument("--port", type=int, default=8000, help="the service's port (the UI dev server is on 5173)")
    p.set_defaults(run=dev)

    p = commands.add_parser("llm-check", help="call the configured LLM tier on sample comments and check its answers")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--factory", help="check this tier instead of the config's, e.g. llm.tier:create")
    p.add_argument("--profile", help="check this LLM profile ([[llm.profiles]] name) instead of the active one")
    p.add_argument("--text", help="judge this comment instead of the samples")
    p.add_argument("--parent", help="with --text: its parent comment")
    p.set_defaults(run=llm_check)

    p = commands.add_parser("evaluate", help="run a split through the cascade and score it against the gold labels")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--split", default="validation", choices=schema.SPLITS)
    p.add_argument("--limit", type=int, help="only the first N comments")
    p.set_defaults(run=evaluate)

    p = commands.add_parser("replay", help="stream dataset comments through a running service")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--split", default="validation", choices=schema.SPLITS)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--delay", type=float, default=0.3)
    p.add_argument("--seed", type=int)
    p.set_defaults(run=replay)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
