"""Integration tests for out-of-core cross-split feature materialization."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from src.config import load_policy
from src.data.pipeline import run_data_pipeline
from src.data.splitter import SPLIT_ORDER
from src.features.pipeline import engineered_feature_names, run_feature_pipeline


def test_run_feature_pipeline_materializes_all_splits_and_manifest(tmp_path: Path) -> None:
    policy = load_policy()
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"

    run_data_pipeline(
        mode="synthetic",
        policy=policy,
        n_rows=3_000,
        processed_output=tmp_path / "processed" / "synthetic.parquet",
        splits_dir=splits_dir,
    )

    manifest = run_feature_pipeline(
        policy=policy,
        splits_dir=splits_dir,
        features_dir=features_dir,
    )

    expected_features = engineered_feature_names(policy.features)
    assert manifest.total_rows == 3_000
    assert manifest.engineered_feature_count == len(expected_features) == 58
    assert manifest.rss_mb < 1024.0

    for split_name in SPLIT_ORDER:
        split_file = features_dir / f"{split_name}.parquet"
        assert split_file.is_file()
        df = pl.read_parquet(split_file)
        for col in expected_features:
            assert col in df.columns
            assert df.schema[col] in (pl.Float32, pl.Int32)
            assert df[col].null_count() == 0

    manifest_file = features_dir / "feature_manifest.json"
    assert manifest_file.is_file()
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert payload["engineered_feature_count"] == 58
