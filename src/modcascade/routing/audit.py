"""Where decisions go after they're made: the audit log, and the recent-decisions view behind the moderator UI."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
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


class RecentDecisions:
    """The last `capacity` decisions with their requests, in memory, for the moderator UI. Newest first."""

    def __init__(self, capacity: int = 1000):
        self._items: deque[tuple[ModerationRequest, Decision]] = deque(maxlen=capacity)

    async def record(self, requests: Sequence[ModerationRequest], decisions: Sequence[Decision]) -> None:
        self._items.extend(zip(requests, decisions, strict=True))

    def latest(self, limit: int = 200) -> list[tuple[ModerationRequest, Decision]]:
        return list(reversed(self._items))[:limit]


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
