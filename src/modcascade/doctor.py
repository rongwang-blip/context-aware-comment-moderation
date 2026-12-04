"""`modcascade doctor`: checks that this machine can run the project, and says how to fix what's missing.

Each check is ok, warn (works, but something is degraded or optional is missing) or fail (something won't run).
Imports nothing heavy until it's needed, so it works in a half-installed environment.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import shutil
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from modcascade.common import schema

Status = Literal["ok", "warn", "fail"]
MARK = {"ok": "✓", "warn": "!", "fail": "✗"}


@dataclass
class Check:
    name: str
    status: Status
    detail: str
    fix: str = ""


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python() -> Check:
    version = ".".join(map(str, sys.version_info[:3]))
    ok = sys.version_info >= (3, 12)
    return Check("Python", "ok" if ok else "fail", version, "" if ok else "Install Python 3.12+ (uv python install 3.12)")


def check_packages() -> list[Check]:
    groups = {
        "fast tier (ml)": ["torch", "transformers", "scikit-learn"],
        "service (serve)": ["fastapi", "uvicorn"],
        "evaluation (eval)": ["pandas", "pyarrow"],
    }
    checks = []
    for group, packages in groups.items():
        missing = [p for p in packages if _version(p) is None]
        found = ", ".join(f"{p} {_version(p)}" for p in packages if p not in missing)
        status: Status = "ok" if not missing else ("warn" if group.startswith("evaluation") else "fail")
        checks.append(Check(
            f"Packages: {group}", status, found if not missing else f"missing {', '.join(missing)}",
            "" if not missing else "uv sync --extra ml --extra serve --extra eval",
        ))
    return checks


def check_gpu() -> Check:
    if _version("torch") is None:
        return Check("GPU", "warn", "torch isn't installed", "uv sync --extra ml")
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        return Check("GPU", "ok", f"{name}, {memory:.0f} GiB")
    return Check("GPU", "warn", "none: the service runs on CPU (about 20 comments/s with toxic-bert); training is slow",
                 "Fine for the demo. Train on Great Lakes.")


def check_data() -> list[Check]:
    manifest = schema.REPO_ROOT / "data" / "splits" / "split_manifest.csv"
    checks = [Check("Split manifest", "ok" if manifest.is_file() else "fail",
                    str(manifest.relative_to(schema.REPO_ROOT)), "" if manifest.is_file() else "git pull: it's committed")]
    missing = [s for s in schema.SPLITS if not schema.processed_path("ccc", s).is_file()]
    checks.append(Check("CCC data", "ok" if not missing else "fail",
                        "processed" if not missing else f"missing {', '.join(missing)}",
                        "" if not missing else "modcascade setup"))
    return checks


def check_config() -> list[Check]:
    from modcascade.cli import CONFIG

    if not CONFIG.is_file():
        return [Check("Config", "fail", f"no {CONFIG.relative_to(schema.REPO_ROOT)}", "modcascade setup")]
    try:
        from modcascade.common.settings import load_settings

        settings = load_settings(CONFIG)
    except Exception as error:  # noqa: BLE001 -- any problem with the file is the finding
        return [Check("Config", "fail", f"doesn't load: {error}", f"Fix {CONFIG} or rerun `modcascade setup --force`")]

    checks = [Check("Config", "ok", str(CONFIG.relative_to(schema.REPO_ROOT)))]
    models = [(t.name, t.model) for t in settings.tasks]
    if settings.routing.context_model:
        models.append(("context model", settings.routing.context_model))
    for name, path in models:
        ok = (Path(path) / "moderation_card.json").is_file()
        checks.append(Check(f"Model: {name}", "ok" if ok else "fail", str(path),
                            "" if ok else "modcascade setup (or train it: see docs/usage.md)"))
    return checks


def check_llm() -> Check:
    from modcascade.cli import CONFIG
    from modcascade.common.settings import load_settings
    from modcascade.routing.llm_tier import load_llm_tier

    try:
        settings = load_settings(CONFIG)
    except Exception:  # noqa: BLE001 -- the config check reports it
        return Check("LLM tier", "warn", "unknown: the config doesn't load")
    if not settings.llm.enabled:
        return Check("LLM tier", "warn", "off: escalated comments go to human review", "llm/README.md to turn it on")
    try:
        load_llm_tier(settings)
    except Exception as error:  # noqa: BLE001 -- the failure is the finding
        return Check("LLM tier", "fail", f"{settings.llm.factory} doesn't load: {error!r}", "Check [llm] factory")
    return Check("LLM tier", "ok", f"{settings.llm.factory}", "modcascade llm-check calls it on sample comments")


def check_ui() -> list[Check]:
    from modcascade.service.app import STATIC_DIR

    built = (STATIC_DIR / "index.html").is_file()
    checks = [Check("UI build", "ok" if built else "fail", "served at /ui/" if built else "not built",
                    "" if built else "cd ui && npm install && npm run build")]
    node, npm = shutil.which("node"), shutil.which("npm")
    deps = (schema.REPO_ROOT / "ui" / "node_modules").is_dir()
    if node and npm:
        checks.append(Check("Node (UI development only)", "ok" if deps else "warn",
                            "node and npm found" + ("" if deps else "; ui/node_modules missing"),
                            "" if deps else "cd ui && npm install (or just run `modcascade dev`)"))
    else:
        checks.append(Check("Node (UI development only)", "warn", "not found: only needed to change the UI",
                            "Install Node 20+ to work on ui/"))
    return checks


def check_port(port: int = 8000) -> Check:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return Check(f"Port {port}", "warn", "in use by another program",
                         f"modcascade serve --port {port + 1} (or dev --port {port + 1})")
    return Check(f"Port {port}", "ok", "free")


def run_checks() -> list[Check]:
    checks = [check_python(), *check_packages(), check_gpu(), *check_data()]
    if not any(c.status == "fail" for c in checks if c.name.startswith("Packages")):
        checks += [*check_config()]
        if any(c.name == "Config" and c.status == "ok" for c in checks):
            checks.append(check_llm())
        checks += check_ui()
    checks.append(check_port())
    return checks


def report(checks: list[Check]) -> int:
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f" {MARK[c.status]} {c.name:<{width}}  {c.detail}")
        if c.fix:
            print(f"   {'':<{width}}  → {c.fix}")
    failed = [c for c in checks if c.status == "fail"]
    print()
    print(f"{len(failed)} problem(s) to fix." if failed else "Ready: run `modcascade serve`.")
    return 1 if failed else 0
