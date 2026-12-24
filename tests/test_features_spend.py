"""Unit tests for Bayesian-smoothed historical spend ratios and train-only priors."""

from __future__ import annotations

import polars as pl
import pytest
from src.features.spend import (
    SPEND_FEATURE_COLUMNS,
    SpendPriors,
    add_spend_features,
    fit_train_spend_priors,
)
from src.features.temporal import attach_causal_entity_keys, strip_internal_entity_keys


def test_fit_train_spend_priors_uses_only_supplied_train_frame() -> None:
    train_df = pl.DataFrame(
        {"TransactionAmt": pl.Series([20.0, 40.0, 60.0, 80.0], dtype=pl.Float32)}
    )
    priors = fit_train_spend_priors(train_df.lazy())
    assert priors.mean_amt == pytest.approx(50.0)
    assert priors.std_amt > 20.0


def test_spend_features_bayesian_smoothing_and_missingness_flags() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series([1, 2, 3], dtype=pl.Int32),
            "TransactionDT": pl.Series([1000, 2000, 3000], dtype=pl.Int32),
            "TransactionAmt": pl.Series([50.0, 50.00, 250.75], dtype=pl.Float32),
            "card1": pl.Series([9001, 9001, 9001], dtype=pl.Int32),
            "card2": pl.Series([100.0, 100.0, 100.0], dtype=pl.Float32),
            "addr1": pl.Series([200.0, 200.0, 200.0], dtype=pl.Float32),
            "dist1": pl.Series([None, 12.5, None], dtype=pl.Float32),
            "DeviceInfo": pl.Series([None, "MacOS", "MacOS"], dtype=pl.String),
            "P_emaildomain": pl.Series(["gmail.com", None, "gmail.com"], dtype=pl.String),
        }
    )

    priors = SpendPriors(mean_amt=100.0, std_amt=40.0)
    lf = attach_causal_entity_keys(df.lazy(), df.schema)
    lf = add_spend_features(lf, df.schema, priors=priors, smoothing_weight=5.0)
    out = strip_internal_entity_keys(lf).collect()

    for col in SPEND_FEATURE_COLUMNS:
        assert col in out.columns
        assert out.schema[col] in (pl.Float32, pl.Int32)
        assert out[col].null_count() == 0

    # Row 0 cold start: smoothed mean == prior (100.0)
    # Row 1: (50 + 5*100) / (1 + 5) = 550 / 6 = 91.66667
    # Row 2: (100 + 5*100) / (2 + 5) = 600 / 7 = 85.71429
    assert out["card_prior_amt_mean"].to_list() == pytest.approx(
        [100.0, 550.0 / 6.0, 600.0 / 7.0], rel=1e-4
    )
    assert out["card_amt_ratio_to_prior_mean"][2] == pytest.approx(250.75 / (600.0 / 7.0), rel=1e-4)
    assert out["card_amt_zscore_prior"][2] > 3.0

    assert out["tx_amt_is_round_dollar"].to_list() == [1, 1, 0]
    assert out["tx_amt_cents"].to_list() == pytest.approx([0.0, 0.0, 0.75])
    assert out["dist1_is_missing"].to_list() == [1, 0, 1]
    assert out["device_is_missing"].to_list() == [1, 0, 0]
    assert out["email_is_missing"].to_list() == [0, 1, 0]
