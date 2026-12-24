"""Unit tests for feature policy config and point-in-time entity recency signals."""

from __future__ import annotations

import polars as pl
import pytest
from pydantic import ValidationError
from src.config import FeaturesConfig, load_policy
from src.features.temporal import (
    RECENCY_FEATURE_COLUMNS,
    add_recency_features,
    assert_strict_causal_order,
    attach_causal_entity_keys,
    strip_internal_entity_keys,
)


def test_policy_loads_4_tier_rolling_windows() -> None:
    policy = load_policy()
    assert policy.features.rolling_windows == {
        "10m": 600,
        "1h": 3600,
        "24h": 86400,
        "7d": 604800,
    }


def test_features_config_rejects_unsorted_or_nonpositive_windows() -> None:
    with pytest.raises(ValidationError, match="ordered strictly ascending"):
        FeaturesConfig(rolling_windows={"1h": 3600, "10m": 600})

    with pytest.raises(ValidationError, match="positive seconds"):
        FeaturesConfig(rolling_windows={"bad": 0})


def test_recency_features_respect_point_in_time_order_and_null_device_isolation() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series([101, 102, 103, 104], dtype=pl.Int32),
            "TransactionDT": pl.Series([90_000, 90_120, 90_120, 95_000], dtype=pl.Int32),
            "TransactionAmt": pl.Series([20.0, 50.0, 80.0, 35.0], dtype=pl.Float32),
            "isFraud": pl.Series([0, 0, 1, 0], dtype=pl.Int32),
            "card1": pl.Series([1001, 1001, 1001, 2002], dtype=pl.Int32),
            "card2": pl.Series([111.0, 111.0, 111.0, 222.0], dtype=pl.Float32),
            "addr1": pl.Series([300.0, 300.0, 300.0, 400.0], dtype=pl.Float32),
            "DeviceInfo": pl.Series([None, None, "iOS Device", "iOS Device"], dtype=pl.String),
        }
    )

    assert_strict_causal_order(df)
    lf = attach_causal_entity_keys(df.lazy(), df.schema)
    lf = add_recency_features(lf, cold_start_time_gap_sec=604_800.0)
    out = strip_internal_entity_keys(lf).collect()

    for col in RECENCY_FEATURE_COLUMNS:
        assert col in out.columns
        assert out.schema[col] in (pl.Float32, pl.Int32)

    assert out["card_prior_tx_count"].to_list() == [0, 1, 2, 0]
    assert out["card_is_first_tx"].to_list() == [1, 0, 0, 1]
    assert out["card_time_since_prev_tx_sec"].to_list() == pytest.approx(
        [604_800.0, 120.0, 0.0, 604_800.0]
    )

    # Null DeviceInfo rows (101, 102) must NOT pool together; shared "iOS Device" (103, 104) does.
    assert out["device_prior_tx_count"].to_list() == [0, 0, 0, 1]
    assert out["device_time_since_prev_tx_sec"].to_list() == pytest.approx(
        [604_800.0, 604_800.0, 604_800.0, 4880.0]
    )


def test_assert_strict_causal_order_rejects_out_of_order_rows() -> None:
    bad_df = pl.DataFrame(
        {
            "TransactionID": pl.Series([1, 2], dtype=pl.Int32),
            "TransactionDT": pl.Series([1000, 900], dtype=pl.Int32),
            "TransactionAmt": pl.Series([10.0, 20.0], dtype=pl.Float32),
            "card1": pl.Series([500, 500], dtype=pl.Int32),
        }
    )
    with pytest.raises(ValueError, match="sorted strictly"):
        assert_strict_causal_order(bad_df)
