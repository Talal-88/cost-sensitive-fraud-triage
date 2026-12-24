"""Strict chronological 4-way dataset splitter (Train / Calibration / Policy / Out-of-Time Test)."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Literal

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import SplitRatiosConfig
from src.data.schemas import TARGET_COLUMN, validate_transaction_schema
from src.runtime import check_ram_budget, configure_thread_caps, release_memory

SplitName = Literal["train", "calibration", "policy", "test"]
SPLIT_ORDER: tuple[SplitName, ...] = ("train", "calibration", "policy", "test")


class SplitWindowMetadata(BaseModel):
    """Summary metrics and temporal bounds for a single chronological split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: SplitName
    path: Path
    row_count: int
    actual_fraction: float
    fraud_count: int
    fraud_rate: float
    min_transaction_dt: int
    max_transaction_dt: int


class SplitManifest(BaseModel):
    """Complete audit manifest for a 4-way chronological split run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_parquet: Path
    total_rows: int
    rss_mb: float
    splits: dict[SplitName, SplitWindowMetadata]


def _assert_chronologically_sorted(lf: pl.LazyFrame) -> int:
    """Verify input LazyFrame is non-empty and sorted non-decreasingly by TransactionDT."""
    check_row = (
        lf.select(
            pl.len().alias("total_rows"),
            (pl.col("TransactionDT").diff().drop_nulls() < 0).any().alias("has_inversion"),
        )
        .collect()
        .row(0, named=True)
    )
    total_rows = int(check_row["total_rows"])
    if total_rows < 20:
        msg = f"Dataset requires at least 20 rows for 4-way splitting, got {total_rows}"
        raise ValueError(msg)
    if bool(check_row["has_inversion"]):
        msg = (
            "Input Parquet is not sorted chronologically by TransactionDT; "
            "random shuffling or out-of-order streams are forbidden."
        )
        raise ValueError(msg)
    return total_rows


def verify_split_integrity_duckdb(
    split_paths: dict[SplitName, Path],
    *,
    expected_total_rows: int,
) -> dict[SplitName, SplitWindowMetadata]:
    """Audit materialized Parquet splits via DuckDB streaming SQL without full RAM load."""
    con = duckdb.connect(database=":memory:")
    try:
        metadata: dict[SplitName, SplitWindowMetadata] = {}
        union_parts: list[str] = []

        for split_name in SPLIT_ORDER:
            path = split_paths[split_name]
            escaped = path.as_posix().replace("'", "''")
            row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS row_count,
                    COALESCE(SUM({TARGET_COLUMN}), 0) AS fraud_count,
                    MIN(TransactionDT) AS min_dt,
                    MAX(TransactionDT) AS max_dt
                FROM read_parquet('{escaped}')
                """
            ).fetchone()
            if row is None or int(row[0]) == 0:
                msg = f"Split '{split_name}' materialized with zero rows: {path}"
                raise ValueError(msg)

            row_count = int(row[0])
            fraud_count = int(row[1])
            metadata[split_name] = SplitWindowMetadata(
                name=split_name,
                path=path,
                row_count=row_count,
                actual_fraction=float(row_count) / float(expected_total_rows),
                fraud_count=fraud_count,
                fraud_rate=float(fraud_count) / float(row_count),
                min_transaction_dt=int(row[2]),
                max_transaction_dt=int(row[3]),
            )
            union_parts.append(f"SELECT TransactionID FROM read_parquet('{escaped}')")

        # Verify row conservation and zero TransactionID overlap across all 4 splits.
        union_sql = " UNION ALL ".join(union_parts)
        audit_row = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT TransactionID) FROM ({union_sql})"
        ).fetchone()
        assert audit_row is not None
        total_counted = int(audit_row[0])
        distinct_ids = int(audit_row[1])

        if total_counted != expected_total_rows:
            msg = f"Split row mismatch: expected {expected_total_rows}, got {total_counted}"
            raise ValueError(msg)
        if distinct_ids != expected_total_rows:
            msg = (
                f"Duplicate/leaked TransactionIDs detected across splits: "
                f"{distinct_ids} distinct vs {expected_total_rows} total"
            )
            raise ValueError(msg)

        # Enforce strict monotonic window progression across chronological splits.
        for prev_name, next_name in itertools.pairwise(SPLIT_ORDER):
            prev_max = metadata[prev_name].max_transaction_dt
            next_min = metadata[next_name].min_transaction_dt
            if prev_max > next_min:
                msg = (
                    f"Temporal leakage between '{prev_name}' (max_dt={prev_max}) "
                    f"and '{next_name}' (min_dt={next_min})"
                )
                raise ValueError(msg)

        return metadata
    finally:
        con.close()


def chronological_split_parquet(
    source_parquet: str | Path,
    output_dir: str | Path,
    *,
    ratios: SplitRatiosConfig | None = None,
    manifest_path: str | Path | None = None,
    max_ram_mb: int = 1024,
    n_jobs: int = 6,
) -> SplitManifest:
    """Split a chronologically ordered Parquet dataset into Train/Cal/Policy/Test Parquet files."""
    configure_thread_caps(n_jobs)
    split_ratios = ratios or SplitRatiosConfig()

    src_path = Path(source_parquet)
    if not src_path.is_file():
        msg = f"Source Parquet dataset not found: {src_path}"
        raise FileNotFoundError(msg)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lf = pl.scan_parquet(src_path)
    schema = lf.collect_schema()
    validate_transaction_schema(schema, require_target=True, enforce_downcast=True)
    total_rows = _assert_chronologically_sorted(lf)

    train_len = round(total_rows * split_ratios.train)
    cal_len = round(total_rows * split_ratios.calibration)
    policy_len = round(total_rows * split_ratios.policy)
    test_len = total_rows - (train_len + cal_len + policy_len)

    slices: dict[SplitName, tuple[int, int]] = {
        "train": (0, train_len),
        "calibration": (train_len, cal_len),
        "policy": (train_len + cal_len, policy_len),
        "test": (train_len + cal_len + policy_len, test_len),
    }

    split_paths: dict[SplitName, Path] = {}
    for split_name, (offset, length) in slices.items():
        dest = out_dir / f"{split_name}.parquet"
        lf.slice(offset, length).sink_parquet(dest, compression="zstd")
        split_paths[split_name] = dest

    del lf
    release_memory()

    split_metadata = verify_split_integrity_duckdb(
        split_paths,
        expected_total_rows=total_rows,
    )
    rss_mb = check_ram_budget(max_ram_mb)

    manifest = SplitManifest(
        source_parquet=src_path,
        total_rows=total_rows,
        rss_mb=rss_mb,
        splits=split_metadata,
    )

    resolved_manifest = Path(manifest_path) if manifest_path else (out_dir / "split_manifest.json")
    resolved_manifest.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
