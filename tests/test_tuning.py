"""Unit tests for thread-bounded Optuna temporal LightGBM tuning."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from src.data.synthetic import generate_synthetic_stream
from src.features.pipeline import engineer_temporal_features
from src.models.preprocessing import TabularFeatureEncoder, extract_binary_target
from src.models.tuning import tune_lightgbm_optuna


def test_optuna_tuner_respects_thread_cap_and_is_reproducible(tmp_path: Path) -> None:
    parquet_path = tmp_path / "tune_sample.parquet"
    generate_synthetic_stream(parquet_path, n_rows=1_800, seed=42)
    df = engineer_temporal_features(pl.read_parquet(parquet_path))

    encoder = TabularFeatureEncoder().fit(df)
    x_train = encoder.transform(df)
    y_train = extract_binary_target(df)

    res1 = tune_lightgbm_optuna(
        x_train,
        y_train,
        categorical_indices=encoder.categorical_indices,
        n_trials=3,
        n_estimators=60,
        early_stopping_rounds=15,
        n_jobs=6,
        seed=42,
    )
    res2 = tune_lightgbm_optuna(
        x_train,
        y_train,
        categorical_indices=encoder.categorical_indices,
        n_trials=3,
        n_estimators=60,
        early_stopping_rounds=15,
        n_jobs=6,
        seed=42,
    )

    assert res1.n_trials == 3
    assert res1.best_params.n_jobs == 6
    assert res1.best_val_pr_auc == pytest.approx(res2.best_val_pr_auc)
    assert res1.best_params == res2.best_params


def test_optuna_tuner_rejects_excess_threads_or_zero_trials(tmp_path: Path) -> None:
    parquet_path = tmp_path / "small.parquet"
    generate_synthetic_stream(parquet_path, n_rows=600, seed=42)
    df = engineer_temporal_features(pl.read_parquet(parquet_path))
    encoder = TabularFeatureEncoder().fit(df)
    x_train = encoder.transform(df)
    y_train = extract_binary_target(df)

    with pytest.raises(ValueError, match="n_jobs"):
        tune_lightgbm_optuna(x_train, y_train, n_trials=2, n_jobs=12)

    with pytest.raises(ValueError, match="n_trials"):
        tune_lightgbm_optuna(x_train, y_train, n_trials=0, n_jobs=6)
