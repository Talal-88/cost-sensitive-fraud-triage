"""End-to-end integration tests for Stage C conformal triage and ablation pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import polars as pl
from src.config import load_policy
from src.data.pipeline import run_data_pipeline
from src.decision.pipeline import DecisionEngineBundle, run_decision_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.pipeline import ModelBundle, run_modeling_pipeline


def test_stage_c_decision_pipeline_materializes_bundle_and_ablation(tmp_path: Path) -> None:
    policy = load_policy()
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "artifacts" / "models"
    decision_dir = tmp_path / "artifacts" / "decision"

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
    stage_b = run_modeling_pipeline(
        policy=policy,
        features_dir=features_dir,
        output_dir=models_dir,
    )

    report = run_decision_pipeline(
        policy=policy,
        predictions_dir=models_dir / "split_predictions",
        output_dir=decision_dir,
    )

    assert report.rss_mb < 1024.0
    assert report.bundle_path.is_file()
    assert report.test_decisions_parquet_path.is_file()
    assert (decision_dir / "stage_c_ablation.json").is_file()
    assert (decision_dir / "stage_c_report.md").is_file()

    by_id = {r.system_id: r for r in report.test_ablation}
    assert by_id["calibrated_conformal_triage"].manual_review_rate <= 0.02 + 1e-6
    assert (
        by_id["calibrated_conformal_triage"].loss_per_100k_tx_usd
        < by_id["heuristic_050"].loss_per_100k_tx_usd
    )

    # Verify serialized DecisionEngineBundle + ModelBundle single-transaction online path.
    model_bundle: ModelBundle = joblib.load(stage_b.champion_bundle_path)
    decision_bundle: DecisionEngineBundle = joblib.load(report.bundle_path)
    one_row = pl.read_parquet(features_dir / "test.parquet").head(1)
    single_res = decision_bundle.score_and_decide_single(model_bundle, one_row)
    assert single_res.decision in ("AUTO_APPROVE", "TRIAGE", "AUTO_BLOCK")
    assert single_res.conformal_set in ("{Legit}", "{Fraud}", "{Legit, Fraud}")
