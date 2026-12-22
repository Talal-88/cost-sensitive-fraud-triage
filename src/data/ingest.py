"""Out-of-core CSV-to-Parquet converter for IEEE-CIS and raw transaction exports."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src.config import load_policy
from src.data.schemas import (
    DatasetSummary,
    downcast_numeric_expressions,
    summarize_parquet_dataset,
    validate_transaction_schema,
)
from src.runtime import check_ram_budget, configure_thread_caps, release_memory


def convert_csv_to_parquet(
    transaction_csv: str | Path,
    output_parquet: str | Path,
    *,
    identity_csv: str | Path | None = None,
    require_target: bool = True,
    infer_schema_length: int = 50_000,
    max_ram_mb: int = 1024,
    n_jobs: int = 6,
) -> DatasetSummary:
    """Stream-convert raw transaction (and optional identity) CSVs into Zstd Parquet.

    Downcasts Float64 -> Float32 and Int64 -> Int32 lazily via Polars without loading
    raw CSVs into Pandas, enforces deterministic chronological ordering by
    (TransactionDT, TransactionID), and verifies RSS memory budget compliance.
    """
    configure_thread_caps(n_jobs)

    tx_path = Path(transaction_csv)
    if not tx_path.is_file():
        msg = f"Transaction CSV not found: {tx_path}"
        raise FileNotFoundError(msg)

    out_path = Path(output_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tx_lf = pl.scan_csv(
        tx_path,
        infer_schema_length=infer_schema_length,
        try_parse_dates=False,
        null_values=["", "NA", "NaN", "null", "NULL"],
    )
    tx_schema = tx_lf.collect_schema()
    validate_transaction_schema(tx_schema, require_target=require_target, enforce_downcast=False)

    tx_cast_exprs = downcast_numeric_expressions(tx_schema)
    if tx_cast_exprs:
        tx_lf = tx_lf.with_columns(tx_cast_exprs)

    if identity_csv is not None:
        id_path = Path(identity_csv)
        if not id_path.is_file():
            msg = f"Identity CSV not found: {id_path}"
            raise FileNotFoundError(msg)

        id_lf = pl.scan_csv(
            id_path,
            infer_schema_length=infer_schema_length,
            try_parse_dates=False,
            null_values=["", "NA", "NaN", "null", "NULL"],
        )
        id_schema = id_lf.collect_schema()
        if "TransactionID" not in id_schema:
            msg = f"Identity CSV missing TransactionID join key: {id_path}"
            raise ValueError(msg)

        id_cast_exprs = downcast_numeric_expressions(id_schema)
        if id_cast_exprs:
            id_lf = id_lf.with_columns(id_cast_exprs)

        # Deduplicate identity rows lazily so the left join never alters transaction cardinality.
        id_lf = id_lf.unique(subset=["TransactionID"], keep="last")
        tx_lf = tx_lf.join(id_lf, on="TransactionID", how="left")

    ordered_lf = tx_lf.sort(["TransactionDT", "TransactionID"])
    ordered_lf.sink_parquet(out_path, compression="zstd")

    del ordered_lf, tx_lf
    release_memory()
    rss_mb = check_ram_budget(max_ram_mb)

    return summarize_parquet_dataset(out_path, rss_mb=rss_mb, require_target=require_target)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream-convert raw IEEE-CIS CSV files to downcast Zstd Parquet."
    )
    parser.add_argument(
        "--transaction-csv",
        type=Path,
        required=True,
        help="Path to raw train_transaction.csv",
    )
    parser.add_argument(
        "--identity-csv",
        type=Path,
        default=None,
        help="Optional path to raw train_identity.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination .parquet file (defaults to <processed_dir>/ieee_transactions.parquet)",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Optional path to configs/policy.yaml",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    paths = policy.paths.resolve_under()
    output = args.output or (paths.processed_dir / "ieee_transactions.parquet")

    summary = convert_csv_to_parquet(
        args.transaction_csv,
        output,
        identity_csv=args.identity_csv,
        max_ram_mb=policy.hardware.max_ram_mb,
        n_jobs=policy.hardware.n_jobs,
    )
    print(
        f"Converted {summary.row_count:,} rows x {summary.column_count} cols -> {summary.path} "
        f"({summary.file_size_mb:.2f} MiB, RSS {summary.rss_mb:.1f} MiB)"
    )


if __name__ == "__main__":
    main()
