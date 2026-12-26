"""Zero-daemon SQLite (WAL) Champion/Challenger shadow store and rolling telemetry."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.config import DecisionLabel
from src.decision.conformal import ConformalSetLabel
from src.serving.schemas import MetricsResponse, ReasonCode, ShadowComparisonStats


class ShadowLogRecord(BaseModel):
    """Single scored transaction record pairing live Champion v1 with Shadow Challenger v2."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_id: int
    tx_amount: float
    champion_prob: float
    champion_decision: DecisionLabel
    conformal_set: ConformalSetLabel
    expected_loss_usd: float
    challenger_prob: float | None = None
    challenger_decision: DecisionLabel | None = None
    shap_explained: bool = False
    reason_codes: tuple[ReasonCode, ...] = ()
    latency_ms: float = 0.0
    scored_at_utc: str | None = None


_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS shadow_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scored_at_utc TEXT NOT NULL,
    transaction_id INTEGER NOT NULL,
    tx_amount REAL NOT NULL,
    champion_prob REAL NOT NULL,
    champion_decision TEXT NOT NULL,
    conformal_set TEXT NOT NULL,
    expected_loss_usd REAL NOT NULL,
    challenger_prob REAL,
    challenger_decision TEXT,
    prob_delta REAL,
    decisions_agree INTEGER,
    shap_explained INTEGER NOT NULL,
    reason_codes_json TEXT NOT NULL,
    latency_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shadow_id_desc ON shadow_predictions (id DESC);
CREATE INDEX IF NOT EXISTS idx_shadow_decision ON shadow_predictions (champion_decision);
"""

_INSERT_SQL = """
INSERT INTO shadow_predictions (
    scored_at_utc,
    transaction_id,
    tx_amount,
    champion_prob,
    champion_decision,
    conformal_set,
    expected_loss_usd,
    challenger_prob,
    challenger_decision,
    prob_delta,
    decisions_agree,
    shap_explained,
    reason_codes_json,
    latency_ms
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _record_to_row(rec: ShadowLogRecord) -> tuple[Any, ...]:
    ts = rec.scored_at_utc or datetime.now(UTC).isoformat()
    prob_delta: float | None = None
    agree: int | None = None
    if rec.challenger_prob is not None:
        prob_delta = float(rec.challenger_prob) - float(rec.champion_prob)
    if rec.challenger_decision is not None:
        agree = 1 if rec.challenger_decision == rec.champion_decision else 0

    reasons_json = json.dumps([r.model_dump() for r in rec.reason_codes])
    return (
        ts,
        int(rec.transaction_id),
        float(rec.tx_amount),
        float(rec.champion_prob),
        rec.champion_decision,
        rec.conformal_set,
        float(rec.expected_loss_usd),
        float(rec.challenger_prob) if rec.challenger_prob is not None else None,
        rec.challenger_decision,
        prob_delta,
        agree,
        1 if rec.shap_explained else 0,
        reasons_json,
        float(rec.latency_ms),
    )


class ShadowPredictionStore:
    """Thread-safe SQLite (WAL) store for Champion/Challenger shadow logs and metrics."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

    def _initialize_schema(self) -> None:
        with self._lock, closing(self._connect()) as con:
            con.executescript(_CREATE_TABLE_SQL)
            con.commit()

    def log_record(self, record: ShadowLogRecord) -> None:
        """Persist a single Champion/Challenger prediction record."""
        row = _record_to_row(record)
        with self._lock, closing(self._connect()) as con:
            con.execute(_INSERT_SQL, row)
            con.commit()

    def log_batch(self, records: Sequence[ShadowLogRecord]) -> int:
        """Persist a batch of records atomically inside one transaction."""
        if not records:
            return 0
        rows = [_record_to_row(r) for r in records]
        with self._lock, closing(self._connect()) as con:
            con.executemany(_INSERT_SQL, rows)
            con.commit()
        return len(rows)

    def clear(self) -> None:
        """Delete all stored shadow records (used for deterministic replay resets)."""
        with self._lock, closing(self._connect()) as con:
            con.execute("DELETE FROM shadow_predictions;")
            con.commit()

    def get_rolling_metrics(self, *, window_size: int = 5_000) -> MetricsResponse:
        """Compute rolling decision rates, latency percentiles, and shadow comparison stats."""
        if window_size < 1:
            msg = f"window_size must be >= 1, got {window_size}"
            raise ValueError(msg)

        with self._lock, closing(self._connect()) as con:
            total_row = con.execute("SELECT COUNT(*) FROM shadow_predictions").fetchone()
            total_scored = int(total_row[0]) if total_row is not None else 0

            rows = con.execute(
                """
                SELECT
                    champion_decision,
                    champion_prob,
                    challenger_prob,
                    decisions_agree,
                    shap_explained,
                    latency_ms
                FROM shadow_predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (window_size,),
            ).fetchall()

        if not rows:
            return MetricsResponse(
                window_size=window_size,
                total_scored=0,
                approve_rate=0.0,
                triage_rate=0.0,
                block_rate=0.0,
                selective_shap_rate=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                p99_latency_ms=0.0,
                shadow=ShadowComparisonStats(
                    shadow_evaluated_count=0,
                    decision_agreement_rate=1.0,
                    mean_champion_prob=0.0,
                    mean_challenger_prob=0.0,
                    mean_abs_prob_diff=0.0,
                ),
            )

        n = float(len(rows))
        decisions = [r[0] for r in rows]
        approve_rate = sum(1 for d in decisions if d == "AUTO_APPROVE") / n
        triage_rate = sum(1 for d in decisions if d == "TRIAGE") / n
        block_rate = sum(1 for d in decisions if d == "AUTO_BLOCK") / n
        shap_rate = sum(int(r[4]) for r in rows) / n

        latencies = np.array([float(r[5]) for r in rows], dtype=np.float64)
        p50, p95, p99 = np.percentile(latencies, [50.0, 95.0, 99.0])

        paired = [r for r in rows if r[2] is not None and r[3] is not None]
        if paired:
            m = float(len(paired))
            champ_p = np.array([float(r[1]) for r in paired], dtype=np.float64)
            chall_p = np.array([float(r[2]) for r in paired], dtype=np.float64)
            agree_rate = sum(int(r[3]) for r in paired) / m
            shadow_stats = ShadowComparisonStats(
                shadow_evaluated_count=len(paired),
                decision_agreement_rate=float(agree_rate),
                mean_champion_prob=float(np.mean(champ_p)),
                mean_challenger_prob=float(np.mean(chall_p)),
                mean_abs_prob_diff=float(np.mean(np.abs(chall_p - champ_p))),
            )
        else:
            shadow_stats = ShadowComparisonStats(
                shadow_evaluated_count=0,
                decision_agreement_rate=1.0,
                mean_champion_prob=float(np.mean([float(r[1]) for r in rows])),
                mean_challenger_prob=0.0,
                mean_abs_prob_diff=0.0,
            )

        return MetricsResponse(
            window_size=window_size,
            total_scored=total_scored,
            approve_rate=float(approve_rate),
            triage_rate=float(triage_rate),
            block_rate=float(block_rate),
            selective_shap_rate=float(shap_rate),
            p50_latency_ms=float(p50),
            p95_latency_ms=float(p95),
            p99_latency_ms=float(p99),
            shadow=shadow_stats,
        )

    def fetch_flagged_queue(
        self,
        *,
        decisions: tuple[DecisionLabel, ...] = ("TRIAGE", "AUTO_BLOCK"),
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return recent TRIAGE / AUTO_BLOCK records with parsed SHAP reasons for UI review."""
        if not decisions or limit < 1:
            return []
        placeholders = ",".join("?" for _ in decisions)
        query = f"""
            SELECT
                scored_at_utc,
                transaction_id,
                tx_amount,
                champion_prob,
                champion_decision,
                conformal_set,
                expected_loss_usd,
                challenger_prob,
                challenger_decision,
                reason_codes_json,
                latency_ms
            FROM shadow_predictions
            WHERE champion_decision IN ({placeholders})
            ORDER BY expected_loss_usd DESC, id DESC
            LIMIT ?
        """
        params = (*decisions, int(limit))
        with self._lock, closing(self._connect()) as con:
            rows = con.execute(query, params).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "scored_at_utc": r[0],
                    "transaction_id": int(r[1]),
                    "tx_amount": float(r[2]),
                    "champion_prob": float(r[3]),
                    "champion_decision": r[4],
                    "conformal_set": r[5],
                    "expected_loss_usd": float(r[6]),
                    "challenger_prob": float(r[7]) if r[7] is not None else None,
                    "challenger_decision": r[8],
                    "reason_codes": json.loads(r[9]),
                    "latency_ms": float(r[10]),
                }
            )
        return results
