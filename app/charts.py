"""Interactive Plotly figure builders for the fintech risk and conformal triage console."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from src.decision.ablation import AblationRow
from src.decision.frontier import CapacityFrontierPoint
from src.models.metrics import ModelEvalMetrics
from src.monitoring.drift import DriftReport
from src.monitoring.kpis import WindowKPISnapshot

COLOR_PRIMARY = "#1E40AF"
COLOR_SECONDARY = "#3B82F6"
COLOR_SUCCESS = "#059669"
COLOR_WARN = "#D97706"
COLOR_CRITICAL = "#DC2626"
COLOR_MUTED = "#64748B"


def _apply_fintech_layout(
    fig: go.Figure,
    *,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 380,
) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": "#0F172A"}},
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        margin={"l": 48, "r": 24, "t": 52, "b": 44},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font={"family": "Fira Sans, Inter, Segoe UI, sans-serif", "color": "#1E293B", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


def build_ablation_loss_chart(rows: tuple[AblationRow, ...]) -> go.Figure:
    """Bar chart comparing realized Net Dollar Loss per 100k transactions across 4 systems."""
    labels = [r.display_name for r in rows]
    losses = [r.loss_per_100k_tx_usd for r in rows]
    bar_colors = [COLOR_MUTED, COLOR_SECONDARY, COLOR_PRIMARY, COLOR_SUCCESS][: len(rows)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=losses,
                marker_color=bar_colors,
                text=[f"${v:,.0f}" for v in losses],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Net Loss / 100k Tx: $%{y:,.0f}<extra></extra>",
            )
        ]
    )
    max_y = max(losses) * 1.16 if losses else 100_000.0
    _apply_fintech_layout(
        fig,
        title="Net Realized Dollar Loss per 100,000 Out-of-Time Transactions (Lower is Better)",
        xaxis_title="Decision Architecture",
        yaxis_title="Net Loss per 100k Tx (USD)",
        height=400,
    )
    fig.update_yaxes(range=[0, max_y])
    return fig


def build_capacity_frontier_chart(
    frontier: tuple[CapacityFrontierPoint, ...],
    *,
    active_cap: float = 0.02,
) -> go.Figure:
    """Pareto curve of Expected & Realized Dollar Loss vs. Daily Manual Review Capacity %."""
    caps_pct = [pt.max_review_rate * 100.0 for pt in frontier]
    realized = [pt.realized_loss_per_100k_tx_usd for pt in frontier]
    expected = [pt.expected_loss_per_100k_tx_usd for pt in frontier]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=caps_pct,
            y=realized,
            mode="lines+markers",
            name="Realized Net Loss ($ / 100k)",
            line={"color": COLOR_PRIMARY, "width": 3},
            marker={"size": 8, "symbol": "circle"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=caps_pct,
            y=expected,
            mode="lines+markers",
            name="Expected Bayes Loss ($ / 100k)",
            line={"color": COLOR_SUCCESS, "width": 2, "dash": "dash"},
            marker={"size": 7, "symbol": "diamond"},
        )
    )
    fig.add_vline(
        x=active_cap * 100.0,
        line_dash="dot",
        line_color=COLOR_WARN,
        annotation_text=f"Selected Cap ({active_cap * 100:.2f}%)",
        annotation_position="top right",
    )
    return _apply_fintech_layout(
        fig,
        title="Pareto Frontier: Dollar Loss vs. Daily Analyst Review Capacity",
        xaxis_title="Daily Manual Review Capacity Cap (%)",
        yaxis_title="Dollar Loss per 100k Tx (USD)",
    )


def build_reliability_curve_chart(
    split_evals: dict[str, ModelEvalMetrics],
) -> go.Figure:
    """Reliability diagram comparing raw LightGBM against post-hoc calibrators."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Perfect Calibration (y = x)",
            line={"color": COLOR_MUTED, "width": 2, "dash": "dash"},
        )
    )

    series_specs = (
        ("champion_lgbm_uncalibrated", "Raw LightGBM (Uncalibrated)", COLOR_CRITICAL, "square"),
        ("champion_lgbm_isotonic", "Isotonic Calibrated", COLOR_SUCCESS, "circle"),
        ("champion_lgbm_platt", "Log-Odds Platt Calibrated", COLOR_PRIMARY, "diamond"),
        ("champion_lgbm_venn_abers", "Venn-ABERS Calibrated", COLOR_WARN, "triangle-up"),
    )
    for key, label, color, symbol in series_specs:
        if key not in split_evals:
            continue
        bins = split_evals[key].reliability_bins
        xs = [b.mean_predicted_prob for b in bins]
        ys = [b.empirical_fraud_rate for b in bins]
        counts = [b.sample_count for b in bins]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"{label} (ECE={split_evals[key].ece_uniform:.4f})",
                line={"color": color, "width": 2.5},
                marker={"size": 8, "symbol": symbol},
                customdata=counts,
                hovertemplate=(
                    f"<b>{label}</b><br>Mean Pred: %{{x:.3f}}<br>"
                    "Empirical Fraud: %{y:.3f}<br>Bin Count: %{customdata:,}<extra></extra>"
                ),
            )
        )

    return _apply_fintech_layout(
        fig,
        title="Out-of-Time Reliability Diagram (Predicted Probability vs. Empirical Fraud Rate)",
        xaxis_title="Mean Predicted Fraud Probability",
        yaxis_title="Observed Empirical Fraud Rate",
        height=420,
    )


def build_shap_reason_chart(reason_codes: Sequence[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of top-3 plain-English TreeSHAP log-odds attributions."""
    ordered = list(reversed(list(reason_codes)))
    descriptions = [str(r.get("description", r.get("feature", ""))) for r in ordered]
    values = [float(r.get("shap_log_odds", 0.0)) for r in ordered]
    colors = [COLOR_CRITICAL if v >= 0 else COLOR_SECONDARY for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=descriptions,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in values],
                textposition="auto",
            )
        ]
    )
    return _apply_fintech_layout(
        fig,
        title="Selective TreeSHAP Top Risk Drivers (Log-Odds Contribution)",
        xaxis_title="SHAP Log-Odds Impact (+ Increases Fraud Risk)",
        yaxis_title="Plain-English Risk Factor",
        height=290,
    )


def build_drift_psi_chart(
    drift: DriftReport,
    *,
    warn_psi: float = 0.10,
    critical_psi: float = 0.25,
) -> go.Figure:
    """Horizontal PSI bar chart with WARN (0.10) and CRITICAL (0.25) threshold lines."""
    items = list(drift.feature_results)
    if drift.score_drift is not None:
        items.append(drift.score_drift)
    items.sort(key=lambda r: r.psi)

    names = [f"{r.feature} [{r.severity}]" for r in items]
    psis = [r.psi for r in items]
    severity_colors = {
        "OK": COLOR_SUCCESS,
        "WARN": COLOR_WARN,
        "CRITICAL": COLOR_CRITICAL,
    }
    colors = [severity_colors[r.severity] for r in items]

    fig = go.Figure(
        data=[
            go.Bar(
                x=psis,
                y=names,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.4f}" for v in psis],
                textposition="outside",
            )
        ]
    )
    fig.add_vline(
        x=warn_psi,
        line_dash="dash",
        line_color=COLOR_WARN,
        annotation_text=f"WARN ({warn_psi:.2f})",
    )
    fig.add_vline(
        x=critical_psi,
        line_dash="dash",
        line_color=COLOR_CRITICAL,
        annotation_text=f"CRITICAL ({critical_psi:.2f})",
    )
    max_x = max([*psis, critical_psi]) * 1.18
    _apply_fintech_layout(
        fig,
        title="Population Stability Index (PSI) — Policy Reference vs. Out-of-Time Stream",
        xaxis_title="Population Stability Index (PSI)",
        yaxis_title="Monitored Signal [Status]",
        height=420,
    )
    fig.update_xaxes(range=[0, max_x])
    return fig


def build_rolling_kpi_chart(snapshots: tuple[WindowKPISnapshot, ...]) -> go.Figure:
    """Dual-series timeline of rolling conformal coverage % and fraud dollar capture %."""
    labels = [s.window_label for s in snapshots]
    cov_pct = [s.conformal_marginal_coverage * 100.0 for s in snapshots]
    capture_pct = [s.fraud_dollar_capture_rate * 100.0 for s in snapshots]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=cov_pct,
            mode="lines+markers",
            name="Conformal Marginal Coverage (%)",
            line={"color": COLOR_PRIMARY, "width": 3},
            marker={"size": 8, "symbol": "circle"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=capture_pct,
            mode="lines+markers",
            name="Fraud Dollars Captured (%)",
            line={"color": COLOR_SUCCESS, "width": 3},
            marker={"size": 8, "symbol": "diamond"},
        )
    )
    return _apply_fintech_layout(
        fig,
        title="Chronological Out-of-Time Windows: Conformal Coverage & Fraud Dollar Capture",
        xaxis_title="Out-of-Time Replay Window",
        yaxis_title="Percentage (%)",
        height=360,
    )
