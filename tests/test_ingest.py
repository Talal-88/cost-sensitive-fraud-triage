"""Tests for zero-Pandas streaming CSV-to-Parquet ingestion and downcasting."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from src.data.ingest import convert_csv_to_parquet


def _write_sample_ieee_csvs(tmp_path: Path) -> tuple[Path, Path]:
    tx_csv = tmp_path / "train_transaction.csv"
    id_csv = tmp_path / "train_identity.csv"

    # Unsorted TransactionDT rows to verify deterministic chronological sorting.
    tx_csv.write_text(
        "TransactionID,isFraud,TransactionDT,TransactionAmt,ProductCD,card1,card2,card4,card6,"
        "addr1,dist1,P_emaildomain,C1,V1\n"
        "3000003,1,86900,420.50,W,12000,321.0,visa,credit,299.0,14.5,gmail.com,3.0,1.0\n"
        "3000001,0,86400,25.00,W,10500,111.0,mastercard,debit,120.0,,yahoo.com,1.0,0.0\n"
        "3000002,0,86400,79.99,C,10500,,visa,debit,120.0,3.2,gmail.com,2.0,\n"
        "3000004,0,87210,15.75,R,14321,555.0,discover,credit,440.0,0.0,outlook.com,1.0,1.0\n",
        encoding="utf-8",
    )

    # Includes duplicate TransactionID row to verify identity deduplication preserves tx row count.
    id_csv.write_text(
        "TransactionID,id_01,id_02,DeviceType,DeviceInfo\n"
        "3000001,-5.0,110233.0,desktop,Windows 10\n"
        "3000003,-15.0,250991.0,mobile,iOS Device\n"
        "3000003,-12.0,250999.0,mobile,iOS Device\n",
        encoding="utf-8",
    )
    return tx_csv, id_csv


def test_convert_csv_to_parquet_downcasts_joins_and_sorts(tmp_path: Path) -> None:
    tx_csv, id_csv = _write_sample_ieee_csvs(tmp_path)
    out_parquet = tmp_path / "processed" / "ieee.parquet"

    summary = convert_csv_to_parquet(
        tx_csv,
        out_parquet,
        identity_csv=id_csv,
        infer_schema_length=100,
    )

    assert out_parquet.is_file()
    assert summary.row_count == 4
    assert summary.fraud_count == 1
    assert summary.fraud_rate == pytest.approx(0.25)
    assert summary.float64_columns == ()
    assert summary.int64_columns == ()
    assert summary.rss_mb < 1024.0

    df = pl.read_parquet(out_parquet)
    schema = df.schema

    # Verify Float64 -> Float32 and Int64 -> Int32 downcasting across joined schema.
    assert schema["TransactionID"] == pl.Int32
    assert schema["TransactionDT"] == pl.Int32
    assert schema["isFraud"] == pl.Int32
    assert schema["card1"] == pl.Int32
    assert schema["TransactionAmt"] == pl.Float32
    assert schema["card2"] == pl.Float32
    assert schema["dist1"] == pl.Float32
    assert schema["id_01"] == pl.Float32
    assert schema["id_02"] == pl.Float32

    # Verify deterministic chronological ordering by (TransactionDT, TransactionID).
    assert df["TransactionID"].to_list() == [3000001, 3000002, 3000003, 3000004]
    assert df["TransactionDT"].to_list() == [86400, 86400, 86900, 87210]
    assert df["DeviceType"].to_list() == ["desktop", None, "mobile", None]


def test_convert_csv_rejects_missing_required_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad_tx.csv"
    bad_csv.write_text("TransactionID,TransactionAmt\n1,10.5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        convert_csv_to_parquet(bad_csv, tmp_path / "out.parquet")


def test_convert_csv_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        convert_csv_to_parquet(tmp_path / "nonexistent.csv", tmp_path / "out.parquet")
