"""Unit tests for typed policy configuration and runtime hardware guardrails."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError
from src.config import (
    CostMatrixConfig,
    EnginePolicy,
    HardwareConfig,
    MonitoringConfig,
    SplitRatiosConfig,
    TriagePolicyConfig,
    load_policy,
)
from src.runtime import check_ram_budget, configure_thread_caps, get_process_rss_mb, release_memory


def test_default_policy_yaml_loads_cleanly() -> None:
    policy = load_policy()
    assert isinstance(policy, EnginePolicy)
    assert policy.hardware.n_jobs == 6
    assert policy.hardware.max_ram_mb == 1024
    assert policy.conformal.alpha == pytest.approx(0.05)
    assert policy.conformal.confidence_level == pytest.approx(0.95)
    assert policy.triage.max_daily_review_rate == pytest.approx(0.02)
    assert policy.triage.selective_shap_decisions == ("TRIAGE", "AUTO_BLOCK")


@pytest.mark.parametrize("invalid_jobs", [-1, 0, 7, 16])
def test_hardware_rejects_unbounded_or_excess_threads(invalid_jobs: int) -> None:
    with pytest.raises(ValidationError):
        HardwareConfig(n_jobs=invalid_jobs)

    with pytest.raises(ValueError, match="n_jobs"):
        configure_thread_caps(invalid_jobs)


def test_split_ratios_must_sum_to_one() -> None:
    with pytest.raises(ValidationError, match=r"sum to 1\.0"):
        SplitRatiosConfig(train=0.60, calibration=0.15, policy=0.15, test=0.15)


def test_selective_shap_forbids_bulk_auto_approve() -> None:
    with pytest.raises(ValidationError, match="AUTO_APPROVE"):
        TriagePolicyConfig(
            max_daily_review_rate=0.02,
            selective_shap_decisions=("AUTO_APPROVE", "TRIAGE"),
        )


def test_unknown_yaml_keys_are_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_policy.yaml"
    bad_yaml.write_text("unknown_section:\n  foo: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_policy(bad_yaml)


def test_cost_matrix_expected_loss_formulas() -> None:
    costs = CostMatrixConfig(
        chargeback_fee_usd=15.0,
        margin_rate=0.10,
        review_unit_cost_usd=2.50,
        residual_fraud_rate=0.05,
    )
    assert costs.expected_loss_approve(0.20, 100.0) == pytest.approx(0.20 * 115.0)
    assert costs.expected_loss_block(0.20, 100.0) == pytest.approx(0.80 * 10.0)
    assert costs.expected_loss_triage(0.20, 100.0) == pytest.approx(2.50 + 0.20 * 0.05 * 100.0)


def test_runtime_memory_and_thread_helpers() -> None:
    configured = configure_thread_caps(6)
    assert configured == 6
    assert os.environ["POLARS_MAX_THREADS"] == "6"
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert isinstance(release_memory(), int)
    rss_mb = get_process_rss_mb()
    assert 1.0 < rss_mb < 1024.0
    assert check_ram_budget(1024) < 1024.0


def test_monitoring_config_validates_ordered_drift_thresholds() -> None:
    policy = load_policy()
    assert policy.monitoring.psi_warn_threshold == pytest.approx(0.10)
    assert policy.monitoring.psi_critical_threshold == pytest.approx(0.25)

    with pytest.raises(ValidationError, match="psi_warn_threshold"):
        MonitoringConfig(psi_warn_threshold=0.30, psi_critical_threshold=0.25)

    with pytest.raises(ValidationError, match="wasserstein_warn_threshold"):
        MonitoringConfig(wasserstein_warn_threshold=0.40, wasserstein_critical_threshold=0.35)
