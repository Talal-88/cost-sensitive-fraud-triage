"""End-to-end integration tests for Stage B modeling and probability calibration pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import polars as pl
from src.config import load_policy
from src.data.pipeline import run_data_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.pipeline import ModelBundle, run_modeling_pipeline


def test_stage_b_modeling_pipeline_shows_ml_lift_and_calibration_improvement(
    tmp_path: Path,
) -> None:
    policy = load_policy()
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "artifacts" / "models"

    run_data_pipeline(
        mode="synthetic",
        policy=policy,
        n_rows=6_000,
        processed_output=tmp_path / "processed" / "stream.parquet",
        splits_dir=splits_dir,
    )
    run_feature_pipeline(
        policy=policy,
        splits_dir=splits_dir,
        features_dir=features_dir,
    )

    report = run_modeling_pipeline(
        policy=policy,
        features_dir=features_dir,
        output_dir=models_dir,
        tune_trials=0,
    )

    assert report.rss_mb < 1024.0
    assert report.champion_bundle_path.is_file()
    assert report.challenger_bundle_path.is_file()
    assert (models_dir / "stage_b_evaluation.json").is_file()
    assert (models_dir / "stage_b_report.md").is_file()

    # Check ML ranking lift over heuristic baseline and post-hoc calibration lift on policy split.
    policy_eval = report.evaluations["policy"]
    heur = policy_eval["heuristic_baseline"]
    raw = policy_eval["champion_lgbm_uncalibrated"]
    iso = policy_eval["champion_lgbm_isotonic"]
    platt = policy_eval["champion_lgbm_platt"]
    va = policy_eval["champion_lgbm_venn_abers"]

    assert iso.pr_auc > heur.pr_auc
    assert iso.brier_score < raw.brier_score
    assert platt.brier_score < raw.brier_score
    assert va.brier_score < raw.brier_score
    assert iso.ece_uniform < raw.ece_uniform

    # Reload serialized Champion bundle and score test DataFrame directly.
    loaded_bundle: ModelBundle = joblib.load(report.champion_bundle_path)
    test_df = pl.read_parquet(features_dir / "test.parquet").head(25)
    preds = loaded_bundle.predict_calibrated_proba(test_df, method="isotonic")
    assert preds.dtype == np.float32
    assert preds.shape == (25,)
    assert np.all((preds > 0.0) & (preds < 1.0))
