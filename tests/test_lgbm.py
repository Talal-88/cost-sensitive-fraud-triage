"""Unit tests for regularized LightGBM training, thread caps, and temporal early stopping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from src.data.synthetic import generate_synthetic_stream
from src.features.pipeline import engineer_temporal_features
from src.models.lgbm import LGBMParams, train_lightgbm_temporal
from src.models.preprocessing import TabularFeatureEncoder, extract_binary_target


@pytest.mark.parametrize("bad_jobs", [-1, 0, 7, 16])
def test_lgbm_params_reject_unbounded_or_excess_threads(bad_jobs: int) -> None:
    with pytest.raises(ValidationError):
        LGBMParams(n_jobs=bad_jobs)


def test_train_lightgbm_temporal_fits_early_stops_and_ranks_fraud(tmp_path: Path) -> None:
    parquet_path = tmp_path / "train_sample.parquet"
    generate_synthetic_stream(parquet_path, n_rows=2_500, seed=42)
    df = engineer_temporal_features(pl.read_parquet(parquet_path))

    train_df = df.slice(0, 2_000)
    eval_df = df.slice(2_000)

    encoder = TabularFeatureEncoder().fit(train_df)
    x_train = encoder.transform(train_df)
    y_train = extract_binary_target(train_df)

    params = LGBMParams(
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=15,
        n_jobs=6,
    )
    trained = train_lightgbm_temporal(
        x_train,
        y_train,
        feature_names=encoder.feature_names,
        categorical_indices=encoder.categorical_indices,
        params=params,
        early_stopping_rounds=20,
    )

    assert 1 <= trained.best_iteration <= 120
    assert trained.inner_val_pr_auc > float(np.mean(y_train))

    x_eval = encoder.transform(eval_df)
    raw_probs = trained.predict_raw_proba(x_eval)
    assert raw_probs.dtype == np.float32
    assert raw_probs.shape == (500,)
    assert np.all((raw_probs > 0.0) & (raw_probs < 1.0))

    top_gains = trained.top_feature_importances(top_k=10)
    assert len(top_gains) == 10
    assert top_gains[0][1] >= top_gains[-1][1] >= 0.0
