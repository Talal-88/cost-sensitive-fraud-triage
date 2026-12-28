"""Unit tests for PSI, normalized Wasserstein-1, KS, and categorical drift alerting."""

from __future__ import annotations

import numpy as np
import polars as pl
from src.config import MonitoringConfig
from src.monitoring.drift import (
    compute_numeric_psi,
    evaluate_dataset_drift,
)


def test_stationary_distributions_report_ok_without_false_alerts() -> None:
    rng = np.random.default_rng(42)
    n = 4_000

    ref_df = pl.DataFrame(
        {
            "TransactionAmt": rng.lognormal(4.0, 0.6, size=n).astype(np.float32),
            "dist1": rng.exponential(30.0, size=n).astype(np.float32),
            "card_tx_count_10m": rng.poisson(0.2, size=n).astype(np.int32),
            "DeviceType": rng.choice(["desktop", "mobile"], size=n, p=[0.55, 0.45]).tolist(),
            "ProductCD": rng.choice(["W", "C", "R"], size=n, p=[0.70, 0.20, 0.10]).tolist(),
        }
    )
    cur_df = pl.DataFrame(
        {
            "TransactionAmt": rng.lognormal(4.0, 0.6, size=n).astype(np.float32),
            "dist1": rng.exponential(30.0, size=n).astype(np.float32),
            "card_tx_count_10m": rng.poisson(0.2, size=n).astype(np.int32),
            "DeviceType": rng.choice(["desktop", "mobile"], size=n, p=[0.55, 0.45]).tolist(),
            "ProductCD": rng.choice(["W", "C", "R"], size=n, p=[0.70, 0.20, 0.10]).tolist(),
        }
    )
    ref_scores = rng.beta(0.5, 8.0, size=n).astype(np.float32)
    cur_scores = rng.beta(0.5, 8.0, size=n).astype(np.float32)

    report = evaluate_dataset_drift(
        ref_df,
        cur_df,
        config=MonitoringConfig(),
        ref_scores=ref_scores,
        cur_scores=cur_scores,
    )
    assert report.overall_status == "OK"
    assert report.alert_triggered is False
    assert report.critical_features == ()


def test_shifted_feature_and_score_distributions_trigger_critical_drift_alert() -> None:
    rng = np.random.default_rng(7)
    n = 3_000

    ref_df = pl.DataFrame(
        {
            "TransactionAmt": rng.lognormal(3.8, 0.5, size=n).astype(np.float32),
            "dist1": rng.exponential(25.0, size=n).astype(np.float32),
            "DeviceType": rng.choice(["desktop", "mobile"], size=n, p=[0.60, 0.40]).tolist(),
            "ProductCD": rng.choice(["W", "C", "S"], size=n, p=[0.75, 0.15, 0.10]).tolist(),
        }
    )
    # Inject strong mobile/digital channel shift + distance shift + score shift
    cur_df = pl.DataFrame(
        {
            "TransactionAmt": rng.lognormal(4.5, 0.5, size=n).astype(np.float32),
            "dist1": rng.exponential(95.0, size=n).astype(np.float32),
            "DeviceType": rng.choice(["desktop", "mobile"], size=n, p=[0.22, 0.78]).tolist(),
            "ProductCD": rng.choice(["W", "C", "S"], size=n, p=[0.30, 0.45, 0.25]).tolist(),
        }
    )
    ref_scores = rng.beta(0.5, 9.0, size=n).astype(np.float32)
    cur_scores = rng.beta(1.2, 5.0, size=n).astype(np.float32)

    report = evaluate_dataset_drift(
        ref_df,
        cur_df,
        config=MonitoringConfig(),
        ref_scores=ref_scores,
        cur_scores=cur_scores,
    )
    assert report.overall_status == "CRITICAL"
    assert report.alert_triggered is True
    assert "DeviceType" in report.critical_features
    assert "dist1" in report.critical_features
    assert report.score_drift is not None
    assert report.score_drift.severity in ("WARN", "CRITICAL")


def test_numeric_psi_handles_zero_inflated_counts_and_missing_values() -> None:
    ref = np.array([0.0] * 900 + [1.0] * 80 + [np.nan] * 20)
    cur = np.array([0.0] * 600 + [3.0] * 250 + [np.nan] * 150)
    psi = compute_numeric_psi(ref, cur)
    assert np.isfinite(psi)
    assert psi > 0.25
