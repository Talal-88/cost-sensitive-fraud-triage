"""Unit tests for rolling chronological window business and conformal KPI tracking."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from src.config import CostMatrixConfig
from src.monitoring.kpis import evaluate_rolling_window_kpis, snapshots_to_polars


def test_rolling_window_kpis_preserve_row_counts_and_track_coverage() -> None:
    rng = np.random.default_rng(42)
    n = 500
    probs = rng.beta(0.6, 8.0, size=n).astype(np.float32)
    y_true = rng.binomial(1, probs).astype(np.int32)
    amounts = np.exp(rng.normal(4.1, 0.7, size=n)).astype(np.float32)

    sets = [
        "{Legit}" if p < 0.03 else ("{Fraud}" if p > 0.40 else "{Legit, Fraud}")
        for p in probs.tolist()
    ]
    decisions = [
        "AUTO_APPROVE" if p < 0.08 else ("TRIAGE" if p < 0.20 else "AUTO_BLOCK")
        for p in probs.tolist()
    ]

    df = pl.DataFrame(
        {
            "TransactionID": pl.Series(np.arange(1, n + 1, dtype=np.int32)),
            "TransactionDT": pl.Series(np.arange(10_000, 10_000 + n * 10, 10, dtype=np.int32)),
            "TransactionAmt": pl.Series(amounts, dtype=pl.Float32),
            "isFraud": pl.Series(y_true, dtype=pl.Int32),
            "fraud_prob": pl.Series(probs, dtype=pl.Float32),
            "conformal_set": pl.Series(sets, dtype=pl.String),
            "decision": pl.Series(decisions, dtype=pl.String),
        }
    )

    snapshots = evaluate_rolling_window_kpis(
        df,
        costs=CostMatrixConfig(),
        n_windows=5,
        reference_scores=probs[:200],
    )
    assert len(snapshots) == 5
    assert sum(s.transaction_count for s in snapshots) == n

    for snap in snapshots:
        assert snap.approve_rate + snap.triage_rate + snap.block_rate == pytest.approx(1.0)
        assert 0.80 <= snap.conformal_marginal_coverage <= 1.0
        assert snap.loss_per_100k_tx_usd >= 0.0

    kpi_df = snapshots_to_polars(snapshots)
    assert len(kpi_df) == 5
    assert pl.Float64 not in kpi_df.schema.values()
    assert pl.Int64 not in kpi_df.schema.values()
