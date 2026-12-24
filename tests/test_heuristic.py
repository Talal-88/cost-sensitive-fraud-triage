"""Unit tests for the non-ML heuristic fraud rule baseline."""

from __future__ import annotations

import numpy as np
import polars as pl
from src.models.heuristic import HeuristicRuleBaseline


def test_heuristic_baseline_scores_high_risk_bursts_above_normal_traffic() -> None:
    df = pl.DataFrame(
        {
            "TransactionAmt": pl.Series([24.50, 480.00], dtype=pl.Float32),
            "card_tx_count_10m": pl.Series([0, 3], dtype=pl.Int32),
            "card_tx_count_1h": pl.Series([0, 4], dtype=pl.Int32),
            "card_time_since_prev_tx_sec": pl.Series([86400.0, 45.0], dtype=pl.Float32),
            "card_amt_ratio_to_prior_mean": pl.Series([0.95, 5.20], dtype=pl.Float32),
            "card_is_new_device": pl.Series([0, 1], dtype=pl.Int32),
            "card_is_new_email": pl.Series([0, 1], dtype=pl.Int32),
            "P_emaildomain": pl.Series(["gmail.com", "protonmail.com"], dtype=pl.String),
            "dist1": pl.Series([4.0, 260.0], dtype=pl.Float32),
            "tx_is_night": pl.Series([0, 1], dtype=pl.Int32),
        }
    )

    baseline = HeuristicRuleBaseline()
    probs = baseline.predict_proba(df)

    assert probs.dtype == np.float32
    assert probs.shape == (2,)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert probs[0] < 0.05
    assert probs[1] > 0.85

    flags = baseline.predict_binary(df, threshold=0.50)
    assert flags.tolist() == [0, 1]


def test_heuristic_baseline_gracefully_handles_minimal_raw_columns() -> None:
    minimal_df = pl.DataFrame({"TransactionAmt": pl.Series([15.0, 1200.0], dtype=pl.Float32)})
    baseline = HeuristicRuleBaseline()
    probs = baseline.predict_proba(minimal_df)
    assert probs.shape == (2,)
    assert probs[1] > probs[0]
