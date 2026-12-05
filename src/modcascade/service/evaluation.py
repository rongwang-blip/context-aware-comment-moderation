"""Evaluation runs: a whole dataset split through the current cascade, scored against the gold labels afterwards.

Gold labels never enter the cascade (decision log D07): each comment goes in as a live site would send it, and its
label is only used to score the decision once it's made. Runs don't touch the moderation view's store. Each run records
the configuration revision it ran under, so runs before and after a threshold change can be compared.

Human review is scored two ways:
  - auto: only the comments the system decided itself (allow/remove), with their coverage;
  - oracle: review decisions get the gold label, an upper bound on what idealized moderators add (D16).
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from modcascade.common import schema
from modcascade.common.contract import Action, Decision, ModerationRequest
from modcascade.eval.metrics import captured, macro_f1

logger = logging.getLogger(__name__)

BATCH = 64
BOOTSTRAP = 1000  # resamples for the confidence intervals
CI_LEVEL = 0.95


# ── Scoring ────────────────────────────────────────────────────────────────────


@dataclass
class Scored:
    gold: int
    flip: bool
    decision: Decision

    @property
    def action(self) -> Action:
        return self.decision.action

    @property
    def escalated(self) -> bool:
        return any(s.route == "escalate" for s in self.decision.scores)

    @property
    def fast_only(self) -> int:
        """What the fast tier alone would have decided: its label, with no escalation."""
        return int(any(
            s.p_violation >= (s.decision_threshold if s.decision_threshold is not None else 0.5)
            for s in self.decision.scores
        ))

    @property
    def error(self) -> str:
        """false_remove, missed, or "" (review decisions aren't errors: a moderator decides)."""
        if self.action == Action.REMOVE and not self.gold:
            return "false_remove"
        if self.action == Action.ALLOW and self.gold:
            return "missed"
        return ""


def _rate(n: int, total: int) -> float | None:
    return n / total if total else None


def _macro_f1_rows(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Macro-F1 of each row of (resamples, n) label arrays, as eval.metrics.macro_f1 computes it for one."""
    def f1(positive: int) -> np.ndarray:
        g, p = gold == positive, pred == positive
        tp, fp, fn = (g & p).sum(1), (~g & p).sum(1), (g & ~p).sum(1)
        denominator = 2 * tp + fp + fn
        return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 1.0)

    return (f1(1) + f1(0)) / 2


def bootstrap_intervals(
    gold: np.ndarray, oracle: np.ndarray, fast_only: np.ndarray, auto: np.ndarray, pred_auto: np.ndarray,
    escalated: np.ndarray, flip: np.ndarray, resamples: int = BOOTSTRAP, seed: int = 0,
) -> dict[str, list[float] | None]:
    """Percentile bootstrap intervals: resample comments with replacement and recompute each metric.

    The cascade-vs-fast-tier gain is paired (both scored on the same resample), so its interval says whether the
    improvement is more than resampling noise. With few toxic comments the intervals are wide: that's the point.
    """
    rng = np.random.default_rng(seed)
    n = len(gold)
    idx = rng.integers(0, n, size=(resamples, n))
    g, o, f = gold[idx], oracle[idx], fast_only[idx]
    lo, hi = (1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100

    def interval(values: np.ndarray) -> list[float] | None:
        values = values[~np.isnan(values)]
        return [float(np.percentile(values, lo)), float(np.percentile(values, hi))] if len(values) else None

    def share(hits: np.ndarray, among: np.ndarray) -> np.ndarray:
        counts = among.sum(1)
        return np.where(counts > 0, (hits & among).sum(1) / np.maximum(counts, 1), np.nan)

    f1_oracle, f1_fast = _macro_f1_rows(g, o), _macro_f1_rows(g, f)
    a = auto[idx]
    fast_errors = f != g
    out = {
        "macro_f1_oracle": interval(f1_oracle),
        "macro_f1_fast_only": interval(f1_fast),
        "macro_f1_gain": interval(f1_oracle - f1_fast),
        "auto_accuracy": interval(share(pred_auto[idx] == g, a)),
        "escalation_rate": interval(escalated[idx].mean(1)),
        "fast_errors_escalated": interval(share(escalated[idx], fast_errors)),
        "context_errors_escalated": interval(share(escalated[idx], fast_errors & flip[idx])),
    }
    if flip.any():
        fi = np.flatnonzero(flip)
        fidx = fi[rng.integers(0, len(fi), size=(resamples, len(fi)))]
        out["flips_macro_f1_oracle"] = interval(_macro_f1_rows(gold[fidx], oracle[fidx]))
        out["flips_macro_f1_fast_only"] = interval(_macro_f1_rows(gold[fidx], fast_only[fidx]))
    return out


def compute_metrics(items: Sequence[Scored]) -> dict:
    """Everything the evaluation page shows, from scored decisions."""
    n = len(items)
    if not n:
        return {"n": 0}
    gold = np.array([i.gold for i in items])
    flip = np.array([i.flip for i in items])
    actions = [i.action for i in items]
    auto = np.array([a != Action.REVIEW for a in actions])
    pred_auto = np.array([int(a == Action.REMOVE) for a in actions])
    oracle = np.where(auto, pred_auto, gold)
    fast_only = np.array([i.fast_only for i in items])
    escalated = np.array([i.escalated for i in items])
    llm_called = np.array([bool(i.decision.llm) for i in items])
    fast_errors = fast_only != gold

    def tier_row(tier: str) -> dict:
        chosen = [i for i in items if i.decision.decided_by == tier]
        decided = [i for i in chosen if i.action != Action.REVIEW]
        correct = sum(int(i.action == Action.REMOVE) == i.gold for i in decided)
        return {
            "n": len(chosen),
            "accuracy": _rate(correct, len(decided)),
            "false_removes": sum(i.error == "false_remove" for i in chosen),
            "missed": sum(i.error == "missed" for i in chosen),
        }

    def subset(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "toxic": int(gold[mask].sum()),
            "macro_f1_fast_only": macro_f1(gold[mask], fast_only[mask]),
            "macro_f1_oracle": macro_f1(gold[mask], oracle[mask]),
            "escalated": float(escalated[mask].mean()),
        }

    confusion = {
        "toxic": {a.value: int(sum(1 for i in items if i.gold and i.action == a)) for a in Action},
        "not_toxic": {a.value: int(sum(1 for i in items if not i.gold and i.action == a)) for a in Action},
    }
    decided_by = Counter(i.decision.decided_by.value for i in items)
    tokens = [v.prompt_tokens + v.completion_tokens for i in items for v in i.decision.llm]
    return {
        "n": n,
        "toxic": int(gold.sum()),
        "escalated": int(escalated.sum()),
        "escalation_rate": float(escalated.mean()),
        "llm_calls": int(llm_called.sum()),
        "llm_tokens_per_comment": sum(tokens) / n,
        "review": int((~auto).sum()),
        "review_rate": float((~auto).mean()),
        "decided_by": dict(decided_by),
        "confusion": confusion,
        "auto": {
            "coverage": float(auto.mean()),
            "accuracy": float((pred_auto[auto] == gold[auto]).mean()) if auto.any() else None,
            "macro_f1": macro_f1(gold[auto], pred_auto[auto]) if auto.any() else None,
        },
        "macro_f1_fast_only": macro_f1(gold, fast_only),
        "macro_f1_oracle": macro_f1(gold, oracle),
        # Which of the fast tier's errors the router sent on (RQ2)
        "fast_errors": int(fast_errors.sum()),
        "fast_errors_escalated": captured(escalated, fast_errors),
        "context_errors_escalated": captured(escalated, fast_errors & flip),
        "tiers": {tier: tier_row(tier) for tier in ("fast", "llm", "human", "rule")},
        "flips": subset(flip),
        "latency_ms_median": float(np.median([i.decision.latency_ms for i in items])),
        # 95% percentile-bootstrap intervals; with few toxic comments, read every number above with these
        "ci": bootstrap_intervals(gold, oracle, fast_only, auto, pred_auto, escalated, flip),
        "ci_level": CI_LEVEL,
        "bootstrap_resamples": BOOTSTRAP,
    }


# ── Storage ────────────────────────────────────────────────────────────────────


class EvaluationStore:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(
            """CREATE TABLE IF NOT EXISTS eval_runs (
                   id TEXT PRIMARY KEY, created_at TEXT NOT NULL, dataset TEXT NOT NULL, split TEXT NOT NULL,
                   status TEXT NOT NULL, n_total INTEGER NOT NULL, n_done INTEGER NOT NULL DEFAULT 0,
                   revision TEXT, config TEXT, metrics TEXT, error TEXT
               );
               CREATE TABLE IF NOT EXISTS eval_items (
                   run_id TEXT NOT NULL, seq INTEGER NOT NULL, comment_id TEXT NOT NULL, gold INTEGER NOT NULL,
                   flip INTEGER NOT NULL, action TEXT NOT NULL, decided_by TEXT NOT NULL, escalated INTEGER NOT NULL,
                   error TEXT NOT NULL, request TEXT NOT NULL, decision TEXT NOT NULL,
                   PRIMARY KEY (run_id, seq)
               );"""
        )
        # A run that was going when the service stopped can't resume
        self._db.execute("UPDATE eval_runs SET status = 'interrupted' WHERE status = 'running'")
        self._db.commit()
        self._lock = threading.Lock()

    def create(self, dataset: str, split: str, n_total: int, revision: str, config: dict) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._db.execute(
                "INSERT INTO eval_runs (id, created_at, dataset, split, status, n_total, revision, config)"
                " VALUES (?, ?, ?, ?, 'running', ?, ?, ?)",
                (run_id, datetime.now(UTC).isoformat(timespec="seconds"), dataset, split, n_total, revision,
                 json.dumps(config)),
            )
            self._db.commit()
        return run_id

    def add(self, run_id: str, start: int, requests: Sequence[ModerationRequest], scored: Sequence[Scored]) -> None:
        rows = [
            (run_id, start + k, r.comment_id, s.gold, int(s.flip), s.action.value, s.decision.decided_by.value,
             int(s.escalated), s.error, r.model_dump_json(), s.decision.model_dump_json())
            for k, (r, s) in enumerate(zip(requests, scored, strict=True))
        ]
        with self._lock:
            self._db.executemany("INSERT INTO eval_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self._db.execute("UPDATE eval_runs SET n_done = n_done + ? WHERE id = ?", (len(rows), run_id))
            self._db.commit()

    def scored(self, run_id: str) -> list[Scored]:
        with self._lock:
            rows = self._db.execute(
                "SELECT gold, flip, decision FROM eval_items WHERE run_id = ? ORDER BY seq", (run_id,)
            ).fetchall()
        return [Scored(gold, bool(flip), Decision.model_validate_json(d)) for gold, flip, d in rows]

    def finish(self, run_id: str, status: str, metrics: dict | None = None, error: str | None = None) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE eval_runs SET status = ?, metrics = ?, error = ? WHERE id = ?",
                (status, json.dumps(metrics) if metrics is not None else None, error, run_id),
            )
            self._db.commit()

    def runs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, created_at, dataset, split, status, n_total, n_done, revision, config, metrics, error"
                " FROM eval_runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        keys = ("id", "created_at", "dataset", "split", "status", "n_total", "n_done", "revision", "config", "metrics", "error")
        out = []
        for row in rows:
            run = dict(zip(keys, row, strict=True))
            run["config"] = json.loads(run["config"]) if run["config"] else None
            run["metrics"] = json.loads(run["metrics"]) if run["metrics"] else None
            out.append(run)
        return out

    def run(self, run_id: str) -> dict | None:
        return next((r for r in self.runs(limit=1000) if r["id"] == run_id), None)

    def items(self, run_id: str, kind: str = "errors", limit: int = 100, offset: int = 0) -> tuple[int, list[dict]]:
        where = {
            "all": "1",
            "errors": "error != ''",
            "false_remove": "error = 'false_remove'",
            "missed": "error = 'missed'",
            "review": "action = 'review'",
            "escalated": "escalated = 1",
            "flips": "flip = 1",
            "toxic": "gold = 1",
        }[kind]
        with self._lock:
            total = self._db.execute(f"SELECT COUNT(*) FROM eval_items WHERE run_id = ? AND {where}", (run_id,)).fetchone()[0]
            rows = self._db.execute(
                f"SELECT gold, flip, error, request, decision FROM eval_items WHERE run_id = ? AND {where}"
                " ORDER BY seq LIMIT ? OFFSET ?", (run_id, limit, offset),
            ).fetchall()
        return total, [
            {"gold": gold, "flip": bool(flip), "error": error, "request": json.loads(req), "decision": json.loads(dec)}
            for gold, flip, error, req, dec in rows
        ]

    def delete(self, run_id: str) -> bool:
        with self._lock:
            self._db.execute("DELETE FROM eval_items WHERE run_id = ?", (run_id,))
            deleted = self._db.execute("DELETE FROM eval_runs WHERE id = ?", (run_id,)).rowcount
            self._db.commit()
        return bool(deleted)

    def close(self) -> None:
        with self._lock:
            self._db.close()


# ── Running ────────────────────────────────────────────────────────────────────


def load_split(dataset: str, split: str, limit: int | None = None) -> list[dict]:
    if not schema.processed_path(dataset, split).is_file():
        raise FileNotFoundError(f"{schema.processed_path(dataset, split)} is missing: run `modcascade setup`")
    return list(schema.iter_examples(dataset, split))[:limit]


async def run_evaluation(pipeline, store: EvaluationStore, run_id: str, examples: Sequence[dict]) -> dict:
    """Moderates every example (without recording to the moderation view), stores the decisions, scores them."""
    from modcascade.service.replay import to_request

    try:
        for start in range(0, len(examples), BATCH):
            chunk = examples[start : start + BATCH]
            requests = [to_request(e) for e in chunk]  # what a live site sends: no labels
            decisions = await pipeline.moderate(requests, record=False)
            scored = [Scored(int(e["label"]), bool(e.get("context_flip")), d) for e, d in zip(chunk, decisions, strict=True)]
            await asyncio.to_thread(store.add, run_id, start, requests, scored)
        metrics = compute_metrics(await asyncio.to_thread(store.scored, run_id))
        await asyncio.to_thread(store.finish, run_id, "done", metrics)
        return metrics
    except asyncio.CancelledError:
        await asyncio.to_thread(store.finish, run_id, "cancelled")
        raise
    except Exception as error:
        logger.exception("Evaluation run %s failed", run_id)
        await asyncio.to_thread(store.finish, run_id, "failed", None, repr(error))
        raise
