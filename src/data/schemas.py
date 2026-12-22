"""Canonical columnar schema definitions and validation helpers for transaction streams."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

REQUIRED_TRANSACTION_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
)
TARGET_COLUMN = "isFraud"

CANONICAL_ENTITY_COLUMNS: tuple[str, ...] = (
    "card1",
    "card2",
    "card4",
    "card6",
    "addr1",
    "dist1",
    "ProductCD",
    "P_emaildomain",
    "DeviceType",
    "DeviceInfo",
)


class DatasetSummary(BaseModel):
    """Metadata summary computed lazily over a materialized Parquet dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    row_count: int
    column_count: int
    fraud_count: int | None
    fraud_rate: float | None
    min_transaction_dt: int
    max_transaction_dt: int
    float64_columns: tuple[str, ...]
    int64_columns: tuple[str, ...]
    file_size_mb: float
    rss_mb: float


def validate_transaction_schema(
    schema: pl.Schema,
    *,
    require_target: bool = True,
    enforce_downcast: bool = False,
) -> None:
    """Validate required columns and optional float32/int32 downcast invariants."""
    missing = [col for col in REQUIRED_TRANSACTION_COLUMNS if col not in schema]
    if require_target and TARGET_COLUMN not in schema:
        missing.append(TARGET_COLUMN)
    if missing:
        msg = f"Dataset missing required columns: {missing}"
        raise ValueError(msg)

    if enforce_downcast:
        float64_cols = [name for name, dtype in schema.items() if dtype == pl.Float64]
        int64_cols = [name for name, dtype in schema.items() if dtype in (pl.Int64, pl.UInt64)]
        if float64_cols or int64_cols:
            msg = (
                "Un-downcast 64-bit numeric columns detected: "
                f"float64={float64_cols}, int64={int64_cols}"
            )
            raise TypeError(msg)


def downcast_numeric_expressions(schema: pl.Schema) -> list[pl.Expr]:
    """Build lazy Polars expressions casting Float64 -> Float32 and Int64 -> Int32."""
    exprs: list[pl.Expr] = []
    for name, dtype in schema.items():
        if dtype == pl.Float64:
            exprs.append(pl.col(name).cast(pl.Float32))
        elif dtype == pl.Int64:
            exprs.append(pl.col(name).cast(pl.Int32))
        elif dtype == pl.UInt64:
            exprs.append(pl.col(name).cast(pl.UInt32))
    return exprs


def summarize_parquet_dataset(
    parquet_path: str | Path,
    *,
    rss_mb: float,
    require_target: bool = True,
) -> DatasetSummary:
    """Compute dataset health metrics lazily from a Parquet file without full RAM load."""
    resolved = Path(parquet_path)
    lf = pl.scan_parquet(resolved)
    schema = lf.collect_schema()
    validate_transaction_schema(schema, require_target=require_target, enforce_downcast=True)

    agg_exprs: list[pl.Expr] = [
        pl.len().alias("row_count"),
        pl.col("TransactionDT").min().alias("min_dt"),
        pl.col("TransactionDT").max().alias("max_dt"),
    ]
    has_target = TARGET_COLUMN in schema
    if has_target:
        agg_exprs.append(pl.col(TARGET_COLUMN).sum().alias("fraud_count"))

    stats = lf.select(agg_exprs).collect().row(0, named=True)
    row_count = int(stats["row_count"])
    if row_count == 0:
        msg = f"Parquet dataset is empty: {resolved}"
        raise ValueError(msg)

    fraud_count = (
        int(stats["fraud_count"]) if has_target and stats["fraud_count"] is not None else None
    )
    fraud_rate = (float(fraud_count) / float(row_count)) if fraud_count is not None else None
    float64_cols = tuple(name for name, dtype in schema.items() if dtype == pl.Float64)
    int64_cols = tuple(name for name, dtype in schema.items() if dtype in (pl.Int64, pl.UInt64))
    file_size_mb = resolved.stat().st_size / (1024.0 * 1024.0)

    return DatasetSummary(
        path=resolved,
        row_count=row_count,
        column_count=len(schema),
        fraud_count=fraud_count,
        fraud_rate=fraud_rate,
        min_transaction_dt=int(stats["min_dt"]),
        max_transaction_dt=int(stats["max_dt"]),
        float64_columns=float64_cols,
        int64_columns=int64_cols,
        file_size_mb=file_size_mb,
        rss_mb=rss_mb,
    )
