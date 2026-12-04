"""Where decisions are recorded, for audit and for evaluating the live system offline."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from modcascade.common.contract import Decision

logger = logging.getLogger(__name__)


class DecisionSink(Protocol):
    async def record(self, decisions: Sequence[Decision]) -> None: ...


class NullSink:
    async def record(self, decisions: Sequence[Decision]) -> None:
        return None


class JsonlDecisionSink:
    """Appends one JSON line per decision. A failed write is logged, never raised: logging mustn't block moderation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _write(self, lines: str) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(lines)

    async def record(self, decisions: Sequence[Decision]) -> None:
        if not decisions:
            return
        lines = "".join(d.model_dump_json() + "\n" for d in decisions)
        try:
            async with self._lock:
                await asyncio.to_thread(self._write, lines)
        except OSError:
            logger.exception("Couldn't record %d decisions to %s", len(decisions), self.path)
