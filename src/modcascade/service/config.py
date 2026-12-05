"""Live configuration: the config file is the base, and edits from the moderator UI are saved as overrides on top.

Only RuntimeConfig's fields (thresholds, routing, the human tier, the demo switch) change live; everything else needs a
restart. Overrides and a history of changes live in SQLite next to the decision store, so they survive restarts.

  - update: validate, save as the override, apply.
  - reset: drop the override; the file's values apply again.
  - reload: re-read the config file from disk (picking up edits to it); an override, if any, still wins.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from modcascade.common.settings import DISABLED, RuntimeConfig, Settings, load_settings
from modcascade.routing.llm_tier import LLMProfile

logger = logging.getLogger(__name__)


class ConfigError(ValueError):
    """A config that is well-formed but can't apply to the running service."""


class ConfigStore:
    """The current override and a history of changes, in SQLite."""

    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(
            """CREATE TABLE IF NOT EXISTS config_override (
                   id INTEGER PRIMARY KEY CHECK (id = 1),
                   runtime TEXT NOT NULL,
                   updated_at TEXT NOT NULL
               );
               CREATE TABLE IF NOT EXISTS config_history (
                   seq INTEGER PRIMARY KEY AUTOINCREMENT,
                   at TEXT NOT NULL,
                   action TEXT NOT NULL,
                   revision TEXT NOT NULL,
                   runtime TEXT NOT NULL
               );"""
        )
        self._lock = threading.Lock()

    def override(self) -> tuple[str, str] | None:
        """(runtime JSON, updated_at), or None."""
        with self._lock:
            return self._db.execute("SELECT runtime, updated_at FROM config_override WHERE id = 1").fetchone()

    def save(self, runtime: RuntimeConfig, action: str) -> str:
        at = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            self._db.execute(
                "INSERT INTO config_override (id, runtime, updated_at) VALUES (1, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET runtime = excluded.runtime, updated_at = excluded.updated_at",
                (runtime.model_dump_json(), at),
            )
            self._log(at, action, runtime)
            self._db.commit()
        return at

    def clear(self, applied: RuntimeConfig, action: str) -> None:
        at = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            self._db.execute("DELETE FROM config_override")
            self._log(at, action, applied)
            self._db.commit()

    def log(self, action: str, applied: RuntimeConfig) -> None:
        with self._lock:
            self._log(datetime.now(UTC).isoformat(timespec="seconds"), action, applied)
            self._db.commit()

    def _log(self, at: str, action: str, runtime: RuntimeConfig) -> None:
        self._db.execute(
            "INSERT INTO config_history (at, action, revision, runtime) VALUES (?, ?, ?, ?)",
            (at, action, runtime.revision, runtime.model_dump_json()),
        )

    def history(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT at, action, revision, runtime FROM config_history ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"at": at, "action": action, "revision": rev, "runtime": RuntimeConfig.model_validate_json(rt)}
                for at, action, rev, rt in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()


class ConfigManager:
    def __init__(
        self,
        settings: Settings,
        store: ConfigStore,
        apply: Callable[[Settings], None],
        config_path: Path | None = None,
        has_context_model: bool = False,
        llm_profiles: dict[str, LLMProfile] | None = None,
    ):
        self.base = settings  # the file's settings, as loaded
        self.store = store
        self._apply = apply
        self.config_path = config_path
        self.has_context_model = has_context_model
        self.llm_profiles = llm_profiles or {}
        self.updated_at: str | None = None
        self.overridden = False
        self.llm_problem: str | None = None  # why the configured LLM profile couldn't start, if it couldn't

        saved = store.override()
        if saved:
            try:
                runtime = RuntimeConfig.model_validate_json(saved[0])
                self.validate(runtime)
                self.overridden, self.updated_at = True, saved[1]
            except (ValidationError, ConfigError) as error:
                logger.warning("Ignoring the saved config override, which no longer fits: %s", error)
        try:
            self.validate(self.effective)
            self._apply(self.effective_settings)
        except Exception as error:  # noqa: BLE001 -- start anyway, without the LLM tier, and say why
            self.llm_problem = f"{self.effective.llm_profile}: {error}"
            logger.error("Starting with the LLM tier disabled: %s", self.llm_problem)
            self._apply(self.effective.model_copy(update={"llm_profile": DISABLED}).apply_to(self.base))

    @property
    def file_runtime(self) -> RuntimeConfig:
        return RuntimeConfig.from_settings(self.base)

    @property
    def effective(self) -> RuntimeConfig:
        saved = self.store.override() if self.overridden else None
        return RuntimeConfig.model_validate_json(saved[0]) if saved else self.file_runtime

    @property
    def effective_settings(self) -> Settings:
        return self.effective.apply_to(self.base)

    def validate(self, runtime: RuntimeConfig) -> None:
        """Checks values against what's loaded: the same tasks, and a context model if the policy needs one."""
        loaded = {task.name for task in self.base.tasks}
        if set(runtime.tasks) != loaded:
            raise ConfigError(f"Tasks are fixed by the loaded models: expected {sorted(loaded)}, got {sorted(runtime.tasks)}")
        if runtime.routing_policy == "confidence_plus_context" and not self.has_context_model:
            raise ConfigError("confidence_plus_context needs a context model, and none is loaded (routing.context_model)")
        if runtime.llm_profile != DISABLED:
            profile = self.llm_profiles.get(runtime.llm_profile)
            if profile is None:
                raise ConfigError(f"Unknown LLM profile {runtime.llm_profile!r}: choose from {[DISABLED, *self.llm_profiles]}")
            if not profile.available:
                raise ConfigError(f"LLM profile {profile.name} is unavailable: {profile.error}")

    def _switch(self, settings: Settings) -> None:
        """Applies settings; a profile that fails to load raises here, before anything is saved."""
        try:
            self._apply(settings)
        except ConfigError:
            raise
        except Exception as error:  # noqa: BLE001 -- e.g. the LLM tier's factory failed: report it, change nothing
            raise ConfigError(f"Couldn't switch: {error}") from error
        self.llm_problem = None

    def update(self, runtime: RuntimeConfig) -> None:
        self.validate(runtime)
        self._switch(runtime.apply_to(self.base))
        self.updated_at = self.store.save(runtime, "update")
        self.overridden = True

    def reset(self) -> None:
        self.validate(self.file_runtime)
        self._switch(self.file_runtime.apply_to(self.base))
        self.store.clear(self.file_runtime, "reset")
        self.overridden, self.updated_at = False, None

    def reload(self) -> list[str]:
        """Re-reads the config file. Returns the changed settings that need a restart to take effect."""
        if self.config_path is None:
            raise ConfigError("This service wasn't started from a config file")
        fresh = load_settings(self.config_path)
        restart = restart_needed(self.base, fresh)
        if restart:
            # Keep what's loaded for those; take only the live values from the file
            fresh = RuntimeConfig.from_settings(fresh).apply_to(self.base)
        effective = self.effective if self.overridden else RuntimeConfig.from_settings(fresh)
        self.validate(effective)
        self._switch(effective.apply_to(fresh))
        self.base = fresh
        self.store.log("reload", RuntimeConfig.from_settings(fresh))
        return restart

    def view(self) -> dict:
        """What the config page shows."""
        base = self.base
        return {
            "effective": self.effective.model_dump(),
            "file": self.file_runtime.model_dump(),
            "source": "override" if self.overridden else "file",
            "updated_at": self.updated_at,
            "revision": self.effective.revision,
            "config_path": str(self.config_path) if self.config_path else None,
            "has_context_model": self.has_context_model,
            # The models the LLM tier can switch between; credentials are never included
            "llm_profiles": [profile.public() for profile in self.llm_profiles.values()],
            "llm_problem": self.llm_problem,
            "restart_only": {
                "models": {task.name: str(task.model) for task in base.tasks},
                "context_model": str(base.routing.context_model) if base.routing.context_model else None,
                "device": base.service.device,
                "max_batch_size": base.service.max_batch_size,
                "max_wait_ms": base.service.max_wait_ms,
                "store": str(base.service.store) if base.service.store else None,
                "decision_log": str(base.service.decision_log) if base.service.decision_log else None,
                "evaluation": base.service.evaluation,
                "llm.profile_files": {p.name: str(p.file) for p in self.llm_profiles.values() if p.file} or None,
                "api_key_required": None,  # filled in by the service, which knows; the key itself is never shown
            },
        }


def restart_needed(old: Settings, new: Settings) -> list[str]:
    """Settings that differ between two configs and only take effect after a restart."""
    changed = []
    if [(t.name, t.model) for t in old.tasks] != [(t.name, t.model) for t in new.tasks]:
        changed.append("tasks / models")
    if old.routing.context_model != new.routing.context_model:
        changed.append("routing.context_model")
    for field in ("device", "max_batch_size", "max_wait_ms", "api_key_env", "decision_log", "store", "store_max_rows",
                  "evaluation"):
        if getattr(old.service, field) != getattr(new.service, field):
            changed.append(f"service.{field}")
    if old.llm.model_copy(update={"profile": None}) != new.llm.model_copy(update={"profile": None}):
        changed.append("llm (profiles and their files are read at startup)")
    return changed
