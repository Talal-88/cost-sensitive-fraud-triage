"""Tests for strict 60/15/10/15 chronological splitting and DuckDB boundary verification."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from src.config import load_policy
from src.data.pipeline import run_data_pipeline
from src.data.splitter import SPLIT_ORDER, chronological_split_parquet
from src.data.synthetic import generate_synthetic_stream


def test_chronological_split_enforces_exact_proportions_and_temporal_order(
    tmp_path: Path,
) -> None:
    src_parquet = tmp_path / "processed" / "synthetic.parquet"
    splits_dir = tmp_path / "splits"

    generate_synthetic_stream(src_parquet, n_rows=4_000, seed=42)
    manifest = chronological_split_parquet(src_parquet, splits_dir)

    assert manifest.total_rows == 4_000
    assert manifest.splits["train"].row_count == 2_400
    assert manifest.splits["calibration"].row_count == 600
    assert manifest.splits["policy"].row_count == 400
    assert manifest.splits["test"].row_count == 600

    # Verify non-overlapping TransactionIDs and monotonic timestamps across splits.
    seen_ids: set[int] = set()
    prev_max_dt = -1
    for split_name in SPLIT_ORDER:
        meta = manifest.splits[split_name]
        assert meta.path.is_file()
        assert meta.min_transaction_dt >= prev_max_dt
        prev_max_dt = meta.max_transaction_dt

        split_df = pl.read_parquet(meta.path)
        split_ids = set(split_df["TransactionID"].to_list())
        assert seen_ids.isdisjoint(split_ids)
        seen_ids.update(split_ids)

    assert len(seen_ids) == 4_000

    manifest_file = splits_dir / "split_manifest.json"
    assert manifest_file.is_file()
    raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert raw_manifest["total_rows"] == 4_000


def test_chronological_split_rejects_unsorted_timestamps(tmp_path: Path) -> None:
    unsorted_parquet = tmp_path / "unsorted.parquet"
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series(list(range(1, 31)), dtype=pl.Int32),
            "TransactionDT": pl.Series(
                [1000 + (i * 10 if i != 15 else -500) for i in range(30)],
                dtype=pl.Int32,
            ),
            "TransactionAmt": pl.Series([25.0] * 30, dtype=pl.Float32),
            "isFraud": pl.Series([0] * 28 + [1, 0], dtype=pl.Int32),
        }
    )
    df.write_parquet(unsorted_parquet, compression="zstd")

    with pytest.raises(ValueError, match="not sorted chronologically"):
        chronological_split_parquet(unsorted_parquet, tmp_path / "splits")


def test_end_to_end_stage_a_synthetic_pipeline(tmp_path: Path) -> None:
    policy = load_policy()
    manifest = run_data_pipeline(
        mode="synthetic",
        policy=policy,
        n_rows=5_000,
        processed_output=tmp_path / "processed" / "stream.parquet",
        splits_dir=tmp_path / "splits",
    )
    assert manifest.total_rows == 5_000
    assert manifest.rss_mb < 1024.0
    assert all((tmp_path / "splits" / f"{name}.parquet").is_file() for name in SPLIT_ORDER)
