"""Tests for out-of-time traffic replay benchmarking and SQLite shadow population."""

from __future__ import annotations

from pathlib import Path

from src.config import load_policy
from src.serving.replay import run_traffic_replay

from tests.test_serving_engine import _bootstrap_test_engine


def test_run_traffic_replay_populates_shadow_store_and_measures_latency(tmp_path: Path) -> None:
    policy = load_policy()
    engine = _bootstrap_test_engine(tmp_path)
    report_path = tmp_path / "artifacts" / "serving_replay_report.json"

    report = run_traffic_replay(
        policy=policy,
        engine=engine,
        source_parquet=tmp_path / "features" / "test.parquet",
        limit=120,
        reset_shadow_db=True,
        report_output=report_path,
    )

    assert report_path.is_file()
    assert report.replayed_count == 120
    assert report.shap_explained_count + report.shap_skipped_count == 120
    assert report.metrics.total_scored == 120
    assert report.metrics.shadow.shadow_evaluated_count == 120
    assert report.metrics.p99_latency_ms >= report.metrics.p50_latency_ms > 0.0
    assert report.rss_mb < 1024.0
