"""Unified Stage A CLI for ingestion or synthetic generation + 60/15/10/15 temporal splitting."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import EnginePolicy, load_policy
from src.data.ingest import convert_csv_to_parquet
from src.data.splitter import SPLIT_ORDER, SplitManifest, chronological_split_parquet
from src.data.synthetic import generate_synthetic_stream


def run_data_pipeline(
    *,
    mode: str = "synthetic",
    policy: EnginePolicy | None = None,
    n_rows: int = 100_000,
    transaction_csv: Path | None = None,
    identity_csv: Path | None = None,
    processed_output: Path | None = None,
    splits_dir: Path | None = None,
) -> SplitManifest:
    """Execute Stage A end-to-end: materialize downcast Parquet and create temporal splits."""
    active_policy = policy or load_policy()
    resolved_paths = active_policy.paths.resolve_under()
    target_splits_dir = splits_dir or resolved_paths.splits_dir

    if mode == "synthetic":
        dataset_path = processed_output or (
            resolved_paths.processed_dir / "synthetic_transactions.parquet"
        )
        generate_synthetic_stream(
            dataset_path,
            n_rows=n_rows,
            seed=active_policy.project.random_seed,
            max_ram_mb=active_policy.hardware.max_ram_mb,
            n_jobs=active_policy.hardware.n_jobs,
        )
    elif mode == "ieee":
        if transaction_csv is None:
            msg = "--transaction-csv is required when --mode=ieee"
            raise ValueError(msg)
        dataset_path = processed_output or (
            resolved_paths.processed_dir / "ieee_transactions.parquet"
        )
        convert_csv_to_parquet(
            transaction_csv,
            dataset_path,
            identity_csv=identity_csv,
            max_ram_mb=active_policy.hardware.max_ram_mb,
            n_jobs=active_policy.hardware.n_jobs,
        )
    else:
        msg = f"Unsupported data mode '{mode}'. Expected 'synthetic' or 'ieee'."
        raise ValueError(msg)

    return chronological_split_parquet(
        dataset_path,
        target_splits_dir,
        ratios=active_policy.splits,
        max_ram_mb=active_policy.hardware.max_ram_mb,
        n_jobs=active_policy.hardware.n_jobs,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage A chronological data ingestion and 60/15/10/15 splitting."
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "ieee"),
        default="synthetic",
        help="Data source mode: built-in synthetic stream or IEEE-CIS CSVs.",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=100_000,
        help="Row count when running in synthetic mode.",
    )
    parser.add_argument(
        "--transaction-csv",
        type=Path,
        default=None,
        help="Path to raw train_transaction.csv when --mode=ieee.",
    )
    parser.add_argument(
        "--identity-csv",
        type=Path,
        default=None,
        help="Optional path to raw train_identity.csv when --mode=ieee.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Optional path to configs/policy.yaml.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    manifest = run_data_pipeline(
        mode=args.mode,
        policy=policy,
        n_rows=args.n_rows,
        transaction_csv=args.transaction_csv,
        identity_csv=args.identity_csv,
    )
    print(f"Stage A complete ({manifest.total_rows:,} rows, RSS {manifest.rss_mb:.1f} MiB):")
    for split_name in SPLIT_ORDER:
        meta = manifest.splits[split_name]
        print(
            f"  - {split_name:<11s}: {meta.row_count:>8,d} rows "
            f"({meta.actual_fraction * 100:5.1f}%) | "
            f"fraud={meta.fraud_rate * 100:5.2f}% | "
            f"dt=[{meta.min_transaction_dt}, {meta.max_transaction_dt}]"
        )


if __name__ == "__main__":
    main()
