"""Unit tests for the zero-daemon SQLite (WAL) Champion/Challenger shadow store."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.serving.schemas import ReasonCode
from src.serving.shadow import ShadowLogRecord, ShadowPredictionStore


def test_shadow_store_logs_records_computes_metrics_and_fetches_triage_queue(
    tmp_path: Path,
) -> None:
    store = ShadowPredictionStore(tmp_path / "shadow.sqlite3")

    empty_metrics = store.get_rolling_metrics(window_size=100)
    assert empty_metrics.total_scored == 0

    records = [
        ShadowLogRecord(
            transaction_id=101,
            tx_amount=40.0,
            champion_prob=0.01,
            champion_decision="AUTO_APPROVE",
            conformal_set="{Legit}",
            expected_loss_usd=0.55,
            challenger_prob=0.015,
            challenger_decision="AUTO_APPROVE",
            shap_explained=False,
            reason_codes=(),
            latency_ms=1.2,
        ),
        ShadowLogRecord(
            transaction_id=102,
            tx_amount=620.0,
            champion_prob=0.14,
            champion_decision="TRIAGE",
            conformal_set="{Legit, Fraud}",
            expected_loss_usd=6.84,
            challenger_prob=0.19,
            challenger_decision="TRIAGE",
            shap_explained=True,
            reason_codes=(
                ReasonCode(
                    rank=1,
                    feature="card_tx_count_10m",
                    feature_value=3.0,
                    shap_log_odds=1.42,
                    description="Elevated card transaction velocity in past 10m (3 tx)",
                ),
            ),
            latency_ms=2.8,
        ),
        ShadowLogRecord(
            transaction_id=103,
            tx_amount=450.0,
            champion_prob=0.88,
            champion_decision="AUTO_BLOCK",
            conformal_set="{Fraud}",
            expected_loss_usd=5.40,
            challenger_prob=0.45,
            challenger_decision="TRIAGE",
            shap_explained=True,
            reason_codes=(
                ReasonCode(
                    rank=1,
                    feature="C1",
                    feature_value=6.0,
                    shap_log_odds=2.10,
                    description="Elevated entity linkage / velocity telemetry (C1=6)",
                ),
            ),
            latency_ms=3.4,
        ),
    ]
    store.log_batch([records[0], records[1]])
    store.log_record(records[2])

    metrics = store.get_rolling_metrics(window_size=10)
    assert metrics.total_scored == 3
    assert metrics.approve_rate == pytest.approx(1.0 / 3.0)
    assert metrics.triage_rate == pytest.approx(1.0 / 3.0)
    assert metrics.block_rate == pytest.approx(1.0 / 3.0)
    assert metrics.selective_shap_rate == pytest.approx(2.0 / 3.0)
    assert metrics.p50_latency_ms == pytest.approx(2.8)
    assert metrics.p99_latency_ms >= metrics.p50_latency_ms

    assert metrics.shadow.shadow_evaluated_count == 3
    assert metrics.shadow.decision_agreement_rate == pytest.approx(2.0 / 3.0)
    assert metrics.shadow.mean_abs_prob_diff > 0.0

    triage_only = store.fetch_flagged_queue(decisions=("TRIAGE",), limit=10)
    assert len(triage_only) == 1
    assert triage_only[0]["transaction_id"] == 102
    assert triage_only[0]["reason_codes"][0]["feature"] == "card_tx_count_10m"
