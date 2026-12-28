"""Tests for out-of-time slice-level error analysis and failure-mode decomposition."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.config import load_policy
from src.evaluation.error_analysis import ErrorAnalysisReport, run_error_analysis
from src.pipeline import run_full_pipeline

from tests.test_dashboard_components import _write_isolated_policy


def test_error_analysis_conserves_dollars_and_slice_counts(tmp_path: Path) -> None:
    policy_path = _write_isolated_policy(tmp_path)
    policy = load_policy(policy_path)
    run_full_pipeline(mode="synthetic", n_rows=2_400, replay_limit=30, policy=policy)

    report = run_error_analysis(policy=policy)
    assert isinstance(report, ErrorAnalysisReport)

    eb = report.error_breakdown
    assert eb.total_transactions == 360  # 15% OOT test split of 2,400 rows
    assert eb.total_realized_loss_usd == pytest.approx(
        eb.missed_fraud_chargeback_loss_usd
        + eb.false_decline_margin_loss_usd
        + eb.triage_review_ops_cost_usd
        + eb.triage_residual_fraud_loss_usd,
        rel=1e-6,
    )
    assert (
        eb.missed_fraud_loss_share + eb.false_decline_loss_share + eb.triage_total_loss_share
    ) == pytest.approx(1.0, abs=1e-5)

    # Every slice family must partition 100% of the OOT test rows with zero lost/duplicated rows.
    for family in (
        report.ticket_size_slices,
        report.entity_history_slices,
        report.temporal_drift_slices,
        report.conformal_routing_slices,
    ):
        assert sum(s.transaction_count for s in family) == eb.total_transactions
        assert sum(s.traffic_share for s in family) == pytest.approx(1.0, abs=1e-6)

    eval_dir = policy.paths.resolve_under().artifacts_dir / "evaluation"
    assert (eval_dir / "error_analysis.json").is_file()
    assert (eval_dir / "ERROR_ANALYSIS_REPORT.md").is_file()
