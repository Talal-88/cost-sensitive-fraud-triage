"""Zero-leakage causal invariance and wide-schema tests for temporal features."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from src.config import load_policy
from src.data.splitter import chronological_split_parquet
from src.data.synthetic import generate_synthetic_stream
from src.features.audit import _diff_feature_columns, audit_causal_invariance
from src.features.pipeline import (
    engineer_temporal_features,
    engineered_feature_names,
    run_feature_pipeline,
)
from src.features.spend import SpendPriors


@pytest.mark.parametrize("cutoff_idx", [500, 1450])
def test_synthetic_stream_passes_full_causal_invariance_audit(
    tmp_path: Path,
    cutoff_idx: int,
) -> None:
    stream_path = tmp_path / "causal_stream.parquet"
    generate_synthetic_stream(stream_path, n_rows=2_000, seed=42)
    df = pl.read_parquet(stream_path)

    report = audit_causal_invariance(df, cutoff_index=cutoff_idx, strict=True)
    assert report.passed
    assert report.feature_count == 58
    assert report.violating_columns == ()


def test_same_second_arrival_sequence_never_leaks_subsequent_retry() -> None:
    # Three transactions on card 7777 arriving in the exact same second (t = 200_000).
    base_df = pl.DataFrame(
        {
            "TransactionID": pl.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=pl.Int32),
            "TransactionDT": pl.Series(
                [
                    190_000,
                    195_000,
                    200_000,
                    200_000,
                    200_000,
                    201_000,
                    202_000,
                    203_000,
                    204_000,
                    205_000,
                ],
                dtype=pl.Int32,
            ),
            "TransactionAmt": pl.Series(
                [20.0, 25.0, 30.0, 45.0, 60.0, 15.0, 18.0, 22.0, 19.0, 35.0],
                dtype=pl.Float32,
            ),
            "isFraud": pl.Series([0, 0, 0, 1, 1, 0, 0, 0, 0, 0], dtype=pl.Int32),
            "card1": pl.Series([7777] * 10, dtype=pl.Int32),
            "card2": pl.Series([150.0] * 10, dtype=pl.Float32),
            "addr1": pl.Series([300.0] * 10, dtype=pl.Float32),
            "dist1": pl.Series([5.0] * 10, dtype=pl.Float32),
            "DeviceInfo": pl.Series(["Win11"] * 10, dtype=pl.String),
            "P_emaildomain": pl.Series(["gmail.com"] * 10, dtype=pl.String),
        }
    )

    priors = SpendPriors(mean_amt=40.0, std_amt=20.0)
    # Cutoff across SIMD vector-width boundaries (3, 4, 7, 8) including tied t=200_000 rows.
    for cutoff in (3, 4, 7, 8):
        report = audit_causal_invariance(base_df, cutoff_index=cutoff, priors=priors, strict=True)
        assert report.passed

    # Also verify txID=4 saw txID=3 (same-second earlier arrival).
    out = engineer_temporal_features(base_df, priors=priors)
    assert out["card_tx_count_10m"][2] == 0  # txID=3: prior txs at 190k, 195k are >600s old
    assert out["card_tx_count_10m"][3] == 1  # txID=4: sees txID=3 at t=200k
    assert out["card_tx_count_10m"][4] == 2  # txID=5: sees txID=3 and txID=4 at t=200k


def test_wide_ieee_columns_survive_narrow_projection_pipeline(tmp_path: Path) -> None:
    policy = load_policy()
    raw_parquet = tmp_path / "wide_ieee.parquet"
    generate_synthetic_stream(raw_parquet, n_rows=1_000, seed=7)

    # Attach 20 wide IEEE-style V-columns with nulls to verify passthrough & 32-bit preservation.
    wide_df = pl.read_parquet(raw_parquet).with_columns(
        [
            pl.when(pl.col("TransactionID") % (idx + 2) == 0)
            .then(None)
            .otherwise((pl.col("TransactionAmt") * float(idx + 1)).cast(pl.Float32))
            .cast(pl.Float32)
            .alias(f"V{idx}")
            for idx in range(1, 21)
        ]
    )
    wide_df.write_parquet(raw_parquet, compression="zstd")

    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    chronological_split_parquet(raw_parquet, splits_dir)
    manifest = run_feature_pipeline(policy=policy, splits_dir=splits_dir, features_dir=features_dir)

    test_out = pl.read_parquet(features_dir / "test.parquet")
    for idx in range(1, 21):
        assert f"V{idx}" in test_out.columns
        assert test_out.schema[f"V{idx}"] == pl.Float32
    assert manifest.engineered_feature_count == 58
    assert manifest.rss_mb < 1024.0


def test_diff_detector_catches_simulated_lookahead_violation() -> None:
    feature_cols = engineered_feature_names()
    first = pl.DataFrame({c: pl.Series([1.0, 2.0], dtype=pl.Float32) for c in feature_cols})
    leaked = first.with_columns(
        (pl.col("card_prior_amt_mean") + 0.01).cast(pl.Float32).alias("card_prior_amt_mean")
    )
    assert _diff_feature_columns(first, leaked, feature_cols) == ["card_prior_amt_mean"]
