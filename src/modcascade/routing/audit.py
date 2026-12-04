"""Where decisions go after they're made: the append-only audit log, and the store behind the moderator UI."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from modcascade.common.contract import Decision, ModerationRequest

logger = logging.getLogger(__name__)


class DecisionSink(Protocol):
    async def record(self, requests: Sequence[ModerationRequest], decisions: Sequence[Decision]) -> None: ...


class NullSink:
    async def record(self, requests: Sequence[ModerationRequest], decisions: Sequence[Decision]) -> None:
        return None


class JsonlDecisionSink:
    """Appends one JSON line per decision (without the comment text). A failed write is logged, never raised:
    logging mustn't block moderation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _write(self, lines: str) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(lines)

    async def record(self, requests: Sequence[ModerationRequest], decisions: Sequence[Decision]) -> None:
        if not decisions:
            return
        lines = "".join(d.model_dump_json() + "\n" for d in decisions)
        try:
            async with self._lock:
                await asyncio.to_thread(self._write, lines)
        except OSError:
            logger.exception("Couldn't record %d decisions to %s", len(decisions), self.path)


class DecisionStore:
    """Decisions with the comments they were about, in SQLite, for the moderator UI. Newest first.

    Survives restarts (unlike the service's memory) and can be wiped from the UI; the JSONL audit log is separate and
    append-only. Keeps at most `max_rows`, dropping the oldest. ":memory:" keeps it in memory, e.g. for tests.
    """

    def __init__(self, path: str | Path = ":memory:", max_rows: int = 10_000):
        self.max_rows = max_rows
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS decisions (
                   seq INTEGER PRIMARY KEY AUTOINCREMENT,
                   decision_id TEXT NOT NULL UNIQUE,
                   comment_id TEXT NOT NULL,
                   action TEXT NOT NULL,
                   decided_by TEXT NOT NULL,
                   created_at TEXT NOT NULL,
                   request TEXT NOT NULL,
                   decision TEXT NOT NULL
               )"""
        )
        self._db.commit()
        self._lock = threading.Lock()

    def _insert(self, rows: list[tuple]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO decisions (decision_id, comment_id, action, decided_by, created_at, request, decision)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._db.execute(
                "DELETE FROM decisions WHERE seq <= (SELECT MAX(seq) FROM decisions) - ?", (self.max_rows,)
            )
            self._db.commit()

    async def record(self, requests: Sequence[ModerationRequest], decisions: Sequence[Decision]) -> None:
        rows = [
            (d.decision_id, d.comment_id, d.action.value, d.decided_by.value, d.created_at.isoformat(),
             r.model_dump_json(), d.model_dump_json())
            for r, d in zip(requests, decisions, strict=True)
        ]
        if rows:
            await asyncio.to_thread(self._insert, rows)

    def latest(self, limit: int = 200) -> list[tuple[ModerationRequest, Decision]]:
        with self._lock:
            rows = self._db.execute("SELECT request, decision FROM decisions ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        return [(ModerationRequest.model_validate_json(r), Decision.model_validate_json(d)) for r, d in rows]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]

    def clear(self) -> int:
        """Deletes every stored decision; returns how many."""
        with self._lock:
            deleted = self._db.execute("DELETE FROM decisions").rowcount
            self._db.commit()
        return deleted

    def close(self) -> None:
        with self._lock:
            self._db.close()


class FanOutSink:
    """Sends decisions to several sinks; one failing doesn't stop the others."""

    def __init__(self, *sinks: DecisionSink):
        self.sinks = sinks

    async def record(self, requests: Sequence[ModerationRequest], decisions: Sequence[Decision]) -> None:
        for sink in self.sinks:
            try:
                await sink.record(requests, decisions)
            except Exception:  # noqa: BLE001
                logger.exception("Decision sink %s failed", type(sink).__name__)
