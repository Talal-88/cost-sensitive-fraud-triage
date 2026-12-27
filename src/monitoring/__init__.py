"""Feature/score drift detection and rolling business KPI monitoring."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.monitoring.drift import (
        DriftReport,
        DriftSeverity,
        FeatureDriftResult,
        evaluate_dataset_drift,
    )
    from src.monitoring.kpis import (
        WindowKPISnapshot,
        evaluate_rolling_window_kpis,
        snapshots_to_polars,
    )
    from src.monitoring.pipeline import StageDMonitoringReport, run_monitoring_pipeline

__all__ = [
    "DriftReport",
    "DriftSeverity",
    "FeatureDriftResult",
    "StageDMonitoringReport",
    "WindowKPISnapshot",
    "evaluate_dataset_drift",
    "evaluate_rolling_window_kpis",
    "run_monitoring_pipeline",
    "snapshots_to_polars",
]


def __getattr__(name: str) -> Any:
    if name in {"DriftReport", "DriftSeverity", "FeatureDriftResult", "evaluate_dataset_drift"}:
        from src.monitoring import drift

        return getattr(drift, name)
    if name in {"WindowKPISnapshot", "evaluate_rolling_window_kpis", "snapshots_to_polars"}:
        from src.monitoring import kpis

        return getattr(kpis, name)
    if name in {"StageDMonitoringReport", "run_monitoring_pipeline"}:
        from src.monitoring import pipeline

        return getattr(pipeline, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
