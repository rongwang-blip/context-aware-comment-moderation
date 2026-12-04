"""The `modcascade` command: set up, run and feed the moderation service.

    modcascade setup     # data, the toxic-bert fast tier, and config/moderation.toml with a fitted threshold
    modcascade serve     # the service, with the moderator UI at http://localhost:8000/ui
    modcascade replay    # stream dataset comments through a running service

Research steps (training, prediction, sweeps) keep their own commands: see docs/usage.md.
"""

from __future__ import annotations

import argparse
import os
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

[[tasks]]
name = "toxicity"
model = "{model}"
reason = "harassment"
escalation_threshold = {threshold:.6f}   # escalates ~{budget:.0%} of validation comments

[routing]
policy = "{policy}"
{context}
"""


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
    return CONFIG_TEMPLATE.format(
        model=_relative(model), threshold=threshold, budget=budget, policy=policy.name, context=context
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

    if CONFIG.exists() and not args.force:
        print(f"Config: {CONFIG} exists (--force rewrites it)")
    else:
        context = args.context_model or (CONTEXT_MODEL if (CONTEXT_MODEL / "moderation_card.json").is_file() else None)
        print("Fitting the escalation threshold on validation…")
        CONFIG.write_text(fit_config(FAST_TIER, context, args.context_weight, args.budget))
        print(f"Config: wrote {CONFIG}" + ("" if context else " (confidence-only routing: no context model yet)"))
    print("\nNext: modcascade serve")


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    config = Path(args.config).resolve()
    if not config.is_file():
        sys.exit(f"No config at {config}: run `modcascade setup` first")
    os.environ["MODERATION_CONFIG"] = str(config)
    host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Moderator UI: http://{host}:{args.port}/ui   (Ctrl+C to stop)")
    uvicorn.run("modcascade.service.app:app", host=args.host, port=args.port, workers=1, log_level="info")


def replay(args: argparse.Namespace) -> None:
    import asyncio

    from modcascade.service.replay import demo_examples
    from modcascade.service.replay import replay as run

    examples = demo_examples("ccc", args.split, args.n, args.seed)
    print(dict(asyncio.run(run(args.url, os.environ.get("MODERATION_API_KEY"), examples, args.batch, args.delay))))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="modcascade", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("setup", help="prepare data, the fast tier and a config")
    p.add_argument("--fast-tier", default="unitary/toxic-bert", help="Hub classifier to import as the fast tier")
    p.add_argument("--context-model", type=Path, help=f"context-sensitivity model (default: {_relative(CONTEXT_MODEL)} if present)")
    p.add_argument("--context-weight", type=float, default=0.5)
    p.add_argument("--budget", type=float, default=0.1, help="share of comments to escalate past the fast tier")
    p.add_argument("--force", action="store_true", help="rewrite an existing config")
    p.set_defaults(run=setup)

    p = commands.add_parser("serve", help="run the service and the moderator UI")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=serve)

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
