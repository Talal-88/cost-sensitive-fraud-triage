"""Integration tests for the Stage D drift detection and rolling KPI pipeline."""

from __future__ import annotations

from pathlib import Path

from src.config import load_policy
from src.data.pipeline import run_data_pipeline
from src.decision.pipeline import run_decision_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.pipeline import run_modeling_pipeline
from src.monitoring.pipeline import run_monitoring_pipeline


def test_stage_d_monitoring_pipeline_detects_injected_oot_drift(tmp_path: Path) -> None:
    policy = load_policy()
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "artifacts" / "models"
    decision_dir = tmp_path / "artifacts" / "decision"
    monitoring_dir = tmp_path / "artifacts" / "monitoring"

    run_data_pipeline(
        mode="synthetic",
        policy=policy,
        n_rows=6_000,
        processed_output=tmp_path / "processed" / "stream.parquet",
        splits_dir=splits_dir,
    )
    run_feature_pipeline(policy=policy, splits_dir=splits_dir, features_dir=features_dir)
    run_modeling_pipeline(policy=policy, features_dir=features_dir, output_dir=models_dir)
    run_decision_pipeline(
        policy=policy,
        predictions_dir=models_dir / "split_predictions",
        output_dir=decision_dir,
    )

    report = run_monitoring_pipeline(
        policy=policy,
        features_dir=features_dir,
        predictions_dir=models_dir / "split_predictions",
        decision_dir=decision_dir,
        output_dir=monitoring_dir,
    )

    assert report.rss_mb < 1024.0
    assert report.drift.alert_triggered is True
    assert report.drift.overall_status in ("WARN", "CRITICAL")
    assert len(report.rolling_kpis) == policy.monitoring.rolling_windows_count
    assert report.rolling_kpis_parquet_path.is_file()
    assert (monitoring_dir / "stage_d_monitoring.json").is_file()
    assert (monitoring_dir / "stage_d_report.md").is_file()
