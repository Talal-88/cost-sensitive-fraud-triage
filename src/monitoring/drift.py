"""Feature and score drift detection using PSI, normalized Wasserstein-1, and KS statistics."""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict
from scipy.stats import ks_2samp, wasserstein_distance

from src.config import MonitoringConfig

DriftSeverity = Literal["OK", "WARN", "CRITICAL"]
_SEVERITY_RANK: dict[DriftSeverity, int] = {"OK": 0, "WARN": 1, "CRITICAL": 2}
_PSI_SMOOTHING_EPS: float = 1e-4


class FeatureDriftResult(BaseModel):
    """Drift diagnostics for a single numeric feature, categorical feature, or model score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    feature_kind: Literal["numeric", "categorical", "score"]
    psi: float
    normalized_wasserstein: float | None = None
    ks_statistic: float | None = None
    ks_pvalue: float | None = None
    ref_mean: float | None = None
    cur_mean: float | None = None
    detail: str
    severity: DriftSeverity


class DriftReport(BaseModel):
    """Structured drift alert report comparing a reference split against a future window."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_rows: int
    current_rows: int
    overall_status: DriftSeverity
    alert_triggered: bool
    critical_features: tuple[str, ...]
    warn_features: tuple[str, ...]
    score_drift: FeatureDriftResult | None
    feature_results: tuple[FeatureDriftResult, ...]
    alert_summary: str


def _psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    n_ref = float(np.sum(ref_counts))
    n_cur = float(np.sum(cur_counts))
    if n_ref <= 0.0 or n_cur <= 0.0:
        return 0.0
    k = float(len(ref_counts))
    p = (ref_counts.astype(np.float64) + _PSI_SMOOTHING_EPS) / (n_ref + _PSI_SMOOTHING_EPS * k)
    q = (cur_counts.astype(np.float64) + _PSI_SMOOTHING_EPS) / (n_cur + _PSI_SMOOTHING_EPS * k)
    psi_val = float(np.sum((q - p) * np.log(q / p)))
    return max(0.0, psi_val)


def classify_drift_severity(
    *,
    psi: float,
    normalized_wasserstein: float | None,
    config: MonitoringConfig,
) -> DriftSeverity:
    """Map PSI and optional normalized Wasserstein distance to OK / WARN / CRITICAL."""
    if psi >= config.psi_critical_threshold or (
        normalized_wasserstein is not None
        and normalized_wasserstein >= config.wasserstein_critical_threshold
    ):
        return "CRITICAL"
    if psi >= config.psi_warn_threshold or (
        normalized_wasserstein is not None
        and normalized_wasserstein >= config.wasserstein_warn_threshold
    ):
        return "WARN"
    return "OK"


def compute_numeric_psi(
    ref_values: np.ndarray,
    cur_values: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Laplace-smoothed Population Stability Index over reference quantile buckets."""
    ref_arr = np.asarray(ref_values, dtype=np.float64).reshape(-1)
    cur_arr = np.asarray(cur_values, dtype=np.float64).reshape(-1)

    ref_fin = ref_arr[np.isfinite(ref_arr)]
    cur_fin = cur_arr[np.isfinite(cur_arr)]
    ref_miss = len(ref_arr) - len(ref_fin)
    cur_miss = len(cur_arr) - len(cur_fin)

    if len(ref_fin) == 0 or len(cur_fin) == 0:
        counts_ref = np.array([len(ref_fin), ref_miss], dtype=np.float64)
        counts_cur = np.array([len(cur_fin), cur_miss], dtype=np.float64)
        return _psi_from_counts(counts_ref, counts_cur)

    quantiles = np.quantile(ref_fin, np.linspace(0.0, 1.0, n_bins + 1))
    interior = np.unique(quantiles[1:-1])
    edges = np.concatenate(([-np.inf], interior, [np.inf]))

    ref_hist, _ = np.histogram(ref_fin, bins=edges)
    cur_hist, _ = np.histogram(cur_fin, bins=edges)

    if ref_miss > 0 or cur_miss > 0:
        ref_hist = np.append(ref_hist, ref_miss)
        cur_hist = np.append(cur_hist, cur_miss)

    return _psi_from_counts(ref_hist, cur_hist)


def evaluate_numeric_drift(
    ref_values: np.ndarray,
    cur_values: np.ndarray,
    *,
    feature_name: str,
    config: MonitoringConfig,
    kind: Literal["numeric", "score"] = "numeric",
    n_bins: int = 10,
) -> FeatureDriftResult:
    """Evaluate PSI, normalized Wasserstein-1, and two-sample KS drift on a numeric vector."""
    ref_arr = np.asarray(ref_values, dtype=np.float64).reshape(-1)
    cur_arr = np.asarray(cur_values, dtype=np.float64).reshape(-1)
    if len(ref_arr) == 0 or len(cur_arr) == 0:
        msg = f"Cannot compute numeric drift on empty array for '{feature_name}'"
        raise ValueError(msg)

    psi = compute_numeric_psi(ref_arr, cur_arr, n_bins=n_bins)
    ref_fin = ref_arr[np.isfinite(ref_arr)]
    cur_fin = cur_arr[np.isfinite(cur_arr)]

    if len(ref_fin) >= 2 and len(cur_fin) >= 2:
        raw_w1 = float(wasserstein_distance(ref_fin, cur_fin))
        ref_std = float(np.std(ref_fin))
        norm_w1 = raw_w1 / max(ref_std, 1e-6)
        ks_res = ks_2samp(ref_fin, cur_fin)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
        ref_mean = float(np.mean(ref_fin))
        cur_mean = float(np.mean(cur_fin))
        detail = f"mean {ref_mean:.4g} -> {cur_mean:.4g} (norm_W1={norm_w1:.3f})"
    else:
        norm_w1 = 0.0
        ks_stat = 0.0
        ks_pval = 1.0
        ref_mean = None
        cur_mean = None
        detail = "insufficient finite values"

    severity = classify_drift_severity(
        psi=psi,
        normalized_wasserstein=norm_w1,
        config=config,
    )
    return FeatureDriftResult(
        feature=feature_name,
        feature_kind=kind,
        psi=round(psi, 6),
        normalized_wasserstein=round(norm_w1, 6),
        ks_statistic=round(ks_stat, 6),
        ks_pvalue=round(ks_pval, 6),
        ref_mean=round(ref_mean, 6) if ref_mean is not None else None,
        cur_mean=round(cur_mean, 6) if cur_mean is not None else None,
        detail=detail,
        severity=severity,
    )


def _category_counts(series: pl.Series) -> tuple[dict[str, int], int]:
    cleaned = series.cast(pl.String).str.strip_chars().fill_null("<MISSING>")
    cleaned = pl.DataFrame({"v": cleaned}).select(
        pl.when(pl.col("v") == "").then(pl.lit("<MISSING>")).otherwise(pl.col("v")).alias("v")
    )["v"]
    vc = cleaned.value_counts()
    mapping = {str(row["v"]): int(row["count"]) for row in vc.iter_rows(named=True)}
    return mapping, len(cleaned)


def evaluate_categorical_drift(
    ref_series: pl.Series,
    cur_series: pl.Series,
    *,
    feature_name: str,
    config: MonitoringConfig,
) -> FeatureDriftResult:
    """Evaluate categorical Population Stability Index and largest category share shift."""
    ref_map, n_ref = _category_counts(ref_series)
    cur_map, n_cur = _category_counts(cur_series)
    if n_ref == 0 or n_cur == 0:
        msg = f"Cannot compute categorical drift on empty series for '{feature_name}'"
        raise ValueError(msg)

    categories = sorted(set(ref_map.keys()) | set(cur_map.keys()))
    ref_counts = np.array([ref_map.get(cat, 0) for cat in categories], dtype=np.float64)
    cur_counts = np.array([cur_map.get(cat, 0) for cat in categories], dtype=np.float64)
    psi = _psi_from_counts(ref_counts, cur_counts)

    ref_shares = ref_counts / float(n_ref)
    cur_shares = cur_counts / float(n_cur)
    deltas = cur_shares - ref_shares
    top_idx = int(np.argmax(np.abs(deltas)))
    top_cat = categories[top_idx]
    detail = (
        f"{top_cat}: {ref_shares[top_idx] * 100:.1f}% -> "
        f"{cur_shares[top_idx] * 100:.1f}% ({deltas[top_idx] * 100:+.1f}%)"
    )

    severity = classify_drift_severity(
        psi=psi,
        normalized_wasserstein=None,
        config=config,
    )
    return FeatureDriftResult(
        feature=feature_name,
        feature_kind="categorical",
        psi=round(psi, 6),
        normalized_wasserstein=None,
        ks_statistic=None,
        ks_pvalue=None,
        ref_mean=None,
        cur_mean=None,
        detail=detail,
        severity=severity,
    )


def evaluate_dataset_drift(
    reference_df: pl.DataFrame,
    current_df: pl.DataFrame,
    *,
    config: MonitoringConfig | None = None,
    ref_scores: np.ndarray | None = None,
    cur_scores: np.ndarray | None = None,
    score_name: str = "fraud_prob",
) -> DriftReport:
    """Compare reference and current feature frames (+ optional calibrated model scores)."""
    cfg = config or MonitoringConfig()
    if reference_df.is_empty() or current_df.is_empty():
        msg = "reference_df and current_df must both be non-empty"
        raise ValueError(msg)

    results: list[FeatureDriftResult] = []
    for num_col in cfg.monitored_numeric_features:
        if num_col in reference_df.columns and num_col in current_df.columns:
            res = evaluate_numeric_drift(
                reference_df.get_column(num_col).cast(pl.Float64).to_numpy(),
                current_df.get_column(num_col).cast(pl.Float64).to_numpy(),
                feature_name=num_col,
                config=cfg,
                kind="numeric",
            )
            results.append(res)

    for cat_col in cfg.monitored_categorical_features:
        if cat_col in reference_df.columns and cat_col in current_df.columns:
            res = evaluate_categorical_drift(
                reference_df.get_column(cat_col),
                current_df.get_column(cat_col),
                feature_name=cat_col,
                config=cfg,
            )
            results.append(res)

    score_result: FeatureDriftResult | None = None
    if ref_scores is not None and cur_scores is not None:
        score_result = evaluate_numeric_drift(
            ref_scores,
            cur_scores,
            feature_name=score_name,
            config=cfg,
            kind="score",
        )

    ranked_features = tuple(sorted(results, key=lambda r: r.psi, reverse=True))
    all_checked = (*ranked_features, score_result) if score_result is not None else ranked_features

    critical = tuple(r.feature for r in all_checked if r is not None and r.severity == "CRITICAL")
    warns = tuple(r.feature for r in all_checked if r is not None and r.severity == "WARN")

    max_rank = max((_SEVERITY_RANK[r.severity] for r in all_checked if r is not None), default=0)
    overall: DriftSeverity = "CRITICAL" if max_rank == 2 else ("WARN" if max_rank == 1 else "OK")
    triggered = overall in ("WARN", "CRITICAL")

    if overall == "CRITICAL":
        summary = (
            f"CRITICAL drift alert triggered on {len(critical)} signal(s): {', '.join(critical)}"
        )
    elif overall == "WARN":
        summary = f"WARN drift shift detected on {len(warns)} signal(s): {', '.join(warns)}"
    else:
        summary = "All monitored feature and score distributions remain within stationary bounds."

    return DriftReport(
        reference_rows=len(reference_df),
        current_rows=len(current_df),
        overall_status=overall,
        alert_triggered=triggered,
        critical_features=critical,
        warn_features=warns,
        score_drift=score_result,
        feature_results=ranked_features,
        alert_summary=summary,
    )
