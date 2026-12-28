"""Unit tests for dashboard artifact loading, capacity what-if simulation, and Plotly charts."""

from __future__ import annotations

from pathlib import Path

import yaml
from app.charts import (
    build_ablation_loss_chart,
    build_capacity_frontier_chart,
    build_drift_psi_chart,
    build_reliability_curve_chart,
    build_rolling_kpi_chart,
    build_shap_reason_chart,
)
from app.data_loader import (
    bootstrap_demo_artifacts,
    check_artifacts_ready,
    load_dashboard_state,
    simulate_capacity_what_if,
)
from src.config import DEFAULT_POLICY_PATH, load_policy


def _write_isolated_policy(tmp_path: Path) -> Path:
    raw_cfg = yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    raw_cfg["paths"] = {
        "raw_dir": str(tmp_path / "data" / "raw"),
        "processed_dir": str(tmp_path / "data" / "processed"),
        "splits_dir": str(tmp_path / "data" / "splits"),
        "features_dir": str(tmp_path / "data" / "features"),
        "artifacts_dir": str(tmp_path / "artifacts"),
        "shadow_db_path": str(tmp_path / "artifacts" / "shadow_predictions.sqlite3"),
    }
    raw_cfg["models"]["n_estimators"] = 60
    raw_cfg["models"]["early_stopping_rounds"] = 15
    policy_file = tmp_path / "test_policy.yaml"
    policy_file.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
    return policy_file


def test_dashboard_loader_what_if_simulator_and_plotly_figures(tmp_path: Path) -> None:
    policy_file = _write_isolated_policy(tmp_path)
    policy = load_policy(policy_file)

    ready_before, missing = check_artifacts_ready(policy)
    assert not ready_before
    assert len(missing) > 0

    bootstrap_demo_artifacts(policy=policy, n_rows=3_000, replay_limit=60)
    ready_after, _ = check_artifacts_ready(policy)
    assert ready_after

    state = load_dashboard_state(policy_file)
    assert len(state.stage_c.test_ablation) == 4
    assert len(state.capacity_frontier) == 8
    assert state.live_metrics.total_scored == 60

    ledger_1pct, _ = simulate_capacity_what_if(state, 0.01)
    ledger_4pct, _ = simulate_capacity_what_if(state, 0.04)
    assert ledger_1pct.triage_rate <= 0.01 + 1e-6
    assert ledger_4pct.triage_rate <= 0.04 + 1e-6

    # Verify all 6 Plotly chart builders construct non-empty traces cleanly.
    assert len(build_ablation_loss_chart(state.stage_c.test_ablation).data) == 1
    assert len(build_capacity_frontier_chart(state.capacity_frontier, active_cap=0.02).data) == 2
    assert len(build_reliability_curve_chart(state.stage_b.evaluations["test"]).data) >= 4
    assert len(build_drift_psi_chart(state.stage_d.drift).data) == 1
    assert len(build_rolling_kpi_chart(state.stage_d.rolling_kpis).data) == 2

    sample_reasons = [
        {"description": "Elevated 10m card velocity (4 tx)", "shap_log_odds": 1.35},
        {"description": "Unseen device fingerprint", "shap_log_odds": 0.82},
    ]
    assert len(build_shap_reason_chart(sample_reasons).data) == 1
