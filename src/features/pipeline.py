"""Out-of-core point-in-time behavioral feature pipeline across chronological splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import EnginePolicy, FeaturesConfig, load_policy
from src.data.splitter import SPLIT_ORDER, SplitName
from src.features.cardinality import CARDINALITY_FEATURE_COLUMNS, add_cardinality_features
from src.features.spend import (
    SPEND_FEATURE_COLUMNS,
    SpendPriors,
    add_spend_features,
    fit_train_spend_priors,
)
from src.features.temporal import (
    RECENCY_FEATURE_COLUMNS,
    add_recency_features,
    assert_strict_causal_order,
    attach_causal_entity_keys,
    strip_internal_entity_keys,
)
from src.features.velocity import add_velocity_features, velocity_feature_names
from src.runtime import check_ram_budget, configure_thread_caps, release_memory

NARROW_CAUSAL_INPUT_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "card2",
    "addr1",
    "dist1",
    "DeviceInfo",
    "P_emaildomain",
)
SPLIT_TAG_COL = "_split_idx"


class FeatureSplitSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: SplitName
    path: Path
    row_count: int
    total_column_count: int
    file_size_mb: float


class FeatureManifest(BaseModel):
    """Audit manifest for materialized point-in-time feature splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_rows: int
    engineered_feature_count: int
    engineered_feature_columns: tuple[str, ...]
    train_spend_priors: SpendPriors
    rss_mb: float
    splits: dict[SplitName, FeatureSplitSummary]


def engineered_feature_names(features_cfg: FeaturesConfig | None = None) -> tuple[str, ...]:
    """Return deterministic ordered tuple of all engineered behavioral feature names."""
    cfg = features_cfg or FeaturesConfig()
    return (
        *RECENCY_FEATURE_COLUMNS,
        *velocity_feature_names(cfg.rolling_windows),
        *SPEND_FEATURE_COLUMNS,
        *CARDINALITY_FEATURE_COLUMNS,
    )


def _validate_engineered_columns(
    df: pl.DataFrame,
    feature_cols: tuple[str, ...],
) -> None:
    """Assert 32-bit numeric dtypes and zero nulls/NaNs/Infs on all engineered features."""
    schema = df.schema
    for col in feature_cols:
        if col not in schema:
            msg = f"Expected engineered feature column missing: '{col}'"
            raise ValueError(msg)
        dtype = schema[col]
        if dtype not in (pl.Float32, pl.Int32):
            msg = f"Engineered feature '{col}' has non-32-bit dtype {dtype}"
            raise TypeError(msg)

    null_checks = df.select([pl.col(c).null_count().alias(c) for c in feature_cols]).row(
        0, named=True
    )
    bad_nulls = {c: cnt for c, cnt in null_checks.items() if int(cnt) > 0}
    if bad_nulls:
        msg = f"Null values detected in engineered features: {bad_nulls}"
        raise ValueError(msg)

    float_cols = [c for c in feature_cols if schema[c] == pl.Float32]
    if float_cols:
        non_finite = df.select([(~pl.col(c).is_finite()).sum().alias(c) for c in float_cols]).row(
            0, named=True
        )
        bad_non_finite = {c: cnt for c, cnt in non_finite.items() if int(cnt) > 0}
        if bad_non_finite:
            msg = f"Non-finite (NaN/Inf) values detected in engineered features: {bad_non_finite}"
            raise ValueError(msg)


def build_temporal_feature_lazyframe(
    lf: pl.LazyFrame,
    *,
    features_cfg: FeaturesConfig,
    priors: SpendPriors,
) -> pl.LazyFrame:
    """Compose all four causal point-in-time behavioral feature stages lazily."""
    schema = lf.collect_schema()
    enriched = attach_causal_entity_keys(lf, schema)
    enriched = add_recency_features(
        enriched,
        cold_start_time_gap_sec=features_cfg.cold_start_time_gap_sec,
    )
    enriched = add_velocity_features(
        enriched,
        rolling_windows=features_cfg.rolling_windows,
    )
    enriched = add_spend_features(
        enriched,
        schema,
        priors=priors,
        smoothing_weight=features_cfg.prior_smoothing_weight,
    )
    enriched = add_cardinality_features(enriched)
    return strip_internal_entity_keys(enriched)


def engineer_temporal_features(
    df: pl.DataFrame,
    *,
    features_cfg: FeaturesConfig | None = None,
    priors: SpendPriors | None = None,
) -> pl.DataFrame:
    """Compute point-in-time behavioral features on an ordered DataFrame."""
    assert_strict_causal_order(df)
    cfg = features_cfg or FeaturesConfig()
    active_priors = priors or fit_train_spend_priors(df.lazy())
    feature_cols = engineered_feature_names(cfg)

    out_df = build_temporal_feature_lazyframe(
        df.lazy(),
        features_cfg=cfg,
        priors=active_priors,
    ).collect()
    _validate_engineered_columns(out_df, feature_cols)
    return out_df


def run_feature_pipeline(
    *,
    policy: EnginePolicy | None = None,
    splits_dir: Path | None = None,
    features_dir: Path | None = None,
) -> FeatureManifest:
    """Materialize leak-free temporal features across Train/Cal/Policy/Test splits.

    Computes causal entity histories over a narrow column projection (~9 entity/timestamp
    columns) across the continuous chronological timeline, then attaches each split's
    engineered features one split at a time with explicit garbage collection so wide
    datasets (such as 434-column IEEE-CIS) remain comfortably below 1 GiB RAM.
    """
    active_policy = policy or load_policy()
    configure_thread_caps(active_policy.hardware.n_jobs)
    resolved_paths = active_policy.paths.resolve_under()

    src_splits_dir = splits_dir or resolved_paths.splits_dir
    out_features_dir = features_dir or resolved_paths.features_dir
    out_features_dir.mkdir(parents=True, exist_ok=True)

    split_files: dict[SplitName, Path] = {}
    for split_name in SPLIT_ORDER:
        candidate = src_splits_dir / f"{split_name}.parquet"
        if not candidate.is_file():
            msg = (
                f"Input split Parquet missing: {candidate}. "
                "Run `uv run python -m src.data.pipeline` first."
            )
            raise FileNotFoundError(msg)
        split_files[split_name] = candidate

    # Fit spend smoothing priors exclusively on the chronological train split.
    train_lf = pl.scan_parquet(split_files["train"])
    train_schema = train_lf.collect_schema()
    priors = fit_train_spend_priors(train_lf)

    narrow_cols = [col for col in NARROW_CAUSAL_INPUT_COLUMNS if col in train_schema]
    narrow_frames: list[pl.DataFrame] = []
    for idx, split_name in enumerate(SPLIT_ORDER):
        part = (
            pl.scan_parquet(split_files[split_name])
            .select(narrow_cols)
            .with_columns(pl.lit(idx, dtype=pl.Int32).alias(SPLIT_TAG_COL))
            .collect()
        )
        narrow_frames.append(part)

    continuous_narrow = pl.concat(narrow_frames, how="vertical")
    del narrow_frames
    release_memory()

    assert_strict_causal_order(continuous_narrow)
    feature_cols = engineered_feature_names(active_policy.features)

    engineered_only = (
        build_temporal_feature_lazyframe(
            continuous_narrow.lazy(),
            features_cfg=active_policy.features,
            priors=priors,
        )
        .select(["TransactionID", SPLIT_TAG_COL, *feature_cols])
        .collect()
    )
    del continuous_narrow
    release_memory()

    _validate_engineered_columns(engineered_only, feature_cols)
    total_rows = len(engineered_only)

    split_summaries: dict[SplitName, FeatureSplitSummary] = {}
    for idx, split_name in enumerate(SPLIT_ORDER):
        split_feats = engineered_only.filter(pl.col(SPLIT_TAG_COL) == idx).drop(SPLIT_TAG_COL)
        raw_split = pl.read_parquet(split_files[split_name])

        if not raw_split["TransactionID"].equals(split_feats["TransactionID"]):
            msg = f"TransactionID alignment mismatch while attaching features for '{split_name}'"
            raise RuntimeError(msg)

        overlap = [c for c in feature_cols if c in raw_split.columns]
        if overlap:
            raw_split = raw_split.drop(overlap)

        enriched_split = pl.concat(
            [raw_split, split_feats.drop("TransactionID")],
            how="horizontal",
        )
        dest_path = out_features_dir / f"{split_name}.parquet"
        enriched_split.write_parquet(dest_path, compression="zstd")

        row_count = len(enriched_split)
        col_count = len(enriched_split.columns)
        del raw_split, split_feats, enriched_split
        release_memory()

        split_summaries[split_name] = FeatureSplitSummary(
            name=split_name,
            path=dest_path,
            row_count=row_count,
            total_column_count=col_count,
            file_size_mb=dest_path.stat().st_size / (1024.0 * 1024.0),
        )

    del engineered_only
    release_memory()

    # Out-of-core DuckDB row conservation check across materialized feature splits.
    con = duckdb.connect(database=":memory:")
    try:
        union_queries = [
            f"SELECT TransactionID FROM read_parquet('"
            f"{split_summaries[s].path.as_posix().replace(chr(39), chr(39) * 2)}')"
            for s in SPLIT_ORDER
        ]
        union_sql = " UNION ALL ".join(union_queries)
        row = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT TransactionID) FROM ({union_sql})"
        ).fetchone()
        assert row is not None
        if int(row[0]) != total_rows or int(row[1]) != total_rows:
            msg = f"Feature split integrity failure: counted={row[0]}, distinct={row[1]}"
            raise RuntimeError(msg)
    finally:
        con.close()

    rss_mb = check_ram_budget(active_policy.hardware.max_ram_mb)
    manifest = FeatureManifest(
        total_rows=total_rows,
        engineered_feature_count=len(feature_cols),
        engineered_feature_columns=feature_cols,
        train_spend_priors=priors,
        rss_mb=rss_mb,
        splits=split_summaries,
    )
    manifest_path = out_features_dir / "feature_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize zero-leakage point-in-time behavioral features across splits."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=None,
        help="Directory containing Stage A chronological Parquet splits.",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="Output directory for feature-enriched Parquet splits.",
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
    manifest = run_feature_pipeline(
        policy=policy,
        splits_dir=args.splits_dir,
        features_dir=args.features_dir,
    )
    prior_mean = manifest.train_spend_priors.mean_amt
    print(
        f"Engineered {manifest.engineered_feature_count} point-in-time features across "
        f"{manifest.total_rows:,} rows (train_mean_prior=${prior_mean:.2f}, "
        f"RSS {manifest.rss_mb:.1f} MiB):"
    )
    for split_name in SPLIT_ORDER:
        meta = manifest.splits[split_name]
        print(
            f"  - {split_name:<11s}: {meta.row_count:>8,d} rows x {meta.total_column_count} cols "
            f"({meta.file_size_mb:.2f} MiB)"
        )


if __name__ == "__main__":
    main()
