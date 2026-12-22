"""Tests for the deterministic synthetic payment stream and injected concept drift."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from src.data.schemas import CANONICAL_ENTITY_COLUMNS, REQUIRED_TRANSACTION_COLUMNS, TARGET_COLUMN
from src.data.synthetic import generate_synthetic_stream


def test_synthetic_stream_schema_dtypes_and_monotonic_time(tmp_path: Path) -> None:
    out_path = tmp_path / "synthetic.parquet"
    summary = generate_synthetic_stream(out_path, n_rows=12_000, seed=42)

    assert out_path.is_file()
    assert summary.row_count == 12_000
    assert summary.float64_columns == ()
    assert summary.int64_columns == ()
    assert summary.fraud_rate is not None
    assert 0.015 <= summary.fraud_rate <= 0.08
    assert summary.rss_mb < 1024.0

    df = pl.read_parquet(out_path)
    for col in (*REQUIRED_TRANSACTION_COLUMNS, TARGET_COLUMN, *CANONICAL_ENTITY_COLUMNS):
        assert col in df.columns

    # Strict chronological ordering and zero missing values in required columns.
    assert df["TransactionDT"].is_sorted()
    assert df["TransactionID"].n_unique() == 12_000
    for req_col in (*REQUIRED_TRANSACTION_COLUMNS, TARGET_COLUMN):
        assert df[req_col].null_count() == 0
    assert (df["TransactionAmt"] > 0).all()


def test_synthetic_stream_is_deterministic_for_fixed_seed(tmp_path: Path) -> None:
    first = tmp_path / "run1.parquet"
    second = tmp_path / "run2.parquet"

    generate_synthetic_stream(first, n_rows=3_000, seed=123)
    generate_synthetic_stream(second, n_rows=3_000, seed=123)

    df_first = pl.read_parquet(first)
    df_second = pl.read_parquet(second)
    assert df_first.equals(df_second)


def test_synthetic_stream_exhibits_late_window_concept_drift(tmp_path: Path) -> None:
    out_path = tmp_path / "drift_check.parquet"
    generate_synthetic_stream(out_path, n_rows=20_000, seed=42, drift_start_fraction=0.85)

    df = pl.read_parquet(out_path)
    split_idx = int(len(df) * 0.85)
    early_df = df.slice(0, split_idx)
    late_df = df.slice(split_idx)

    early_mobile_share = (early_df["DeviceType"] == "mobile").mean()
    late_mobile_share = (late_df["DeviceType"] == "mobile").mean()
    assert late_mobile_share is not None and early_mobile_share is not None
    assert float(late_mobile_share) > float(early_mobile_share) + 0.12

    early_fraud_rate = float(early_df["isFraud"].mean())  # type: ignore[arg-type]
    late_fraud_rate = float(late_df["isFraud"].mean())  # type: ignore[arg-type]
    assert late_fraud_rate > early_fraud_rate


def test_synthetic_stream_rejects_too_small_row_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n_rows"):
        generate_synthetic_stream(tmp_path / "tiny.parquet", n_rows=100)
