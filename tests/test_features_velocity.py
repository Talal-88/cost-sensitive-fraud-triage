"""Unit tests for strictly past-only rolling velocity features."""

from __future__ import annotations

import polars as pl
import pytest
from src.features.temporal import attach_causal_entity_keys, strip_internal_entity_keys
from src.features.velocity import add_velocity_features, velocity_feature_names

TEST_WINDOWS = {"10m": 600, "1h": 3600, "24h": 86400, "7d": 604800}


def test_rolling_velocity_excludes_current_and_future_rows_and_handles_ties() -> None:
    # Card 1001:
    # - tx 1 at t=100_000 ($10)
    # - tx 2 at t=100_000 ($25) -> same-second retry! Should see tx 1, not itself or tx 3
    # - tx 3 at t=100_300 ($40) -> +5m: sees tx 1 and tx 2 in 10m & 1h
    # - tx 4 at t=102_000 ($100) -> +33m20s: outside 10m of tx1..3, inside 1h of tx1..3
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series([1, 2, 3, 4], dtype=pl.Int32),
            "TransactionDT": pl.Series([100_000, 100_000, 100_300, 102_000], dtype=pl.Int32),
            "TransactionAmt": pl.Series([10.0, 25.0, 40.0, 100.0], dtype=pl.Float32),
            "isFraud": pl.Series([0, 0, 1, 1], dtype=pl.Int32),
            "card1": pl.Series([1001, 1001, 1001, 1001], dtype=pl.Int32),
            "card2": pl.Series([200.0, 200.0, 200.0, 200.0], dtype=pl.Float32),
            "addr1": pl.Series([300.0, 300.0, 300.0, 300.0], dtype=pl.Float32),
            "DeviceInfo": pl.Series(["Win11", "Win11", "Win11", "Win11"], dtype=pl.String),
        }
    )

    lf = attach_causal_entity_keys(df.lazy(), df.schema)
    lf = add_velocity_features(lf, rolling_windows=TEST_WINDOWS)
    out = strip_internal_entity_keys(lf).collect()

    for col in velocity_feature_names(TEST_WINDOWS):
        assert col in out.columns
        assert out.schema[col] in (pl.Float32, pl.Int32)

    assert out["card_tx_count_10m"].to_list() == [0, 1, 2, 0]
    assert out["card_amt_sum_10m"].to_list() == pytest.approx([0.0, 10.0, 35.0, 0.0])

    assert out["card_tx_count_1h"].to_list() == [0, 1, 2, 3]
    assert out["card_amt_sum_1h"].to_list() == pytest.approx([0.0, 10.0, 35.0, 75.0])
    assert out["card_burst_rate_ratio"][2] > out["card_burst_rate_ratio"][0]


def test_null_devices_never_accumulate_shared_rolling_velocity() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series([10, 11, 12], dtype=pl.Int32),
            "TransactionDT": pl.Series([50_000, 50_010, 50_020], dtype=pl.Int32),
            "TransactionAmt": pl.Series([50.0, 75.0, 125.0], dtype=pl.Float32),
            "card1": pl.Series([101, 202, 303], dtype=pl.Int32),
            "DeviceInfo": pl.Series([None, None, None], dtype=pl.String),
        }
    )

    lf = attach_causal_entity_keys(df.lazy(), df.schema)
    lf = add_velocity_features(lf, rolling_windows=TEST_WINDOWS)
    out = strip_internal_entity_keys(lf).collect()

    assert out["device_tx_count_10m"].to_list() == [0, 0, 0]
    assert out["device_amt_sum_10m"].to_list() == pytest.approx([0.0, 0.0, 0.0])
