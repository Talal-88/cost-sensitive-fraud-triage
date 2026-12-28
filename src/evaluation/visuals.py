"""Deterministic zero-dependency SVG benchmark chart exporter for portfolio documentation."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

from src.config import REPO_ROOT, EnginePolicy, load_policy
from src.decision.ablation import AblationRow
from src.decision.pipeline import StageCReport
from src.models.metrics import ModelEvalMetrics
from src.models.pipeline import StageBReport
from src.monitoring.pipeline import StageDMonitoringReport

_FONT_STACK = (
    "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
)
_MONO_STACK = "'JetBrains Mono', 'Cascadia Code', Consolas, monospace"


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def render_ablation_svg(rows: tuple[AblationRow, ...]) -> str:
    """Render horizontal 4-system dollar-loss ablation bar chart as crisp vector SVG."""
    width, height = 920, 360
    max_loss = max((r.loss_per_100k_tx_usd for r in rows), default=1.0)
    axis_max = max(max_loss * 1.15, 1.0)

    chart_x0, chart_x1 = 305.0, 725.0
    bar_span = chart_x1 - chart_x0
    palette = ("#64748B", "#D97706", "#2563EB", "#059669")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        'aria-label="Out-of-Time 4-System Dollar-Loss Ablation">',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>',
        f'<text x="28" y="38" font-family="{_FONT_STACK}" font-size="18" '
        'font-weight="700" fill="#0F172A">'
        "Out-of-Time 4-System Ablation — Realized Net Loss per 100,000 Transactions"
        "</text>",
        f'<text x="28" y="60" font-family="{_FONT_STACK}" font-size="12.5" fill="#475569">'
        "Includes approved fraud principal + $15 chargeback fee, 10% lost merchant margin "
        "on false declines, and $2.50 triage ops cost"
        "</text>",
    ]

    # Grid ticks
    for tick_idx in range(5):
        frac = tick_idx / 4.0
        gx = chart_x0 + frac * bar_span
        val = frac * axis_max
        parts.append(
            f'<line x1="{gx:.1f}" y1="84" x2="{gx:.1f}" y2="306" '
            'stroke="#E2E8F0" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="326" text-anchor="middle" '
            f'font-family="{_MONO_STACK}" font-size="11" fill="#64748B">'
            f"${val / 1000.0:,.0f}k</text>"
        )

    for idx, row in enumerate(rows):
        y_top = 94.0 + idx * 54.0
        bar_w = max(4.0, (row.loss_per_100k_tx_usd / axis_max) * bar_span)
        color = palette[min(idx, len(palette) - 1)]
        savings = row.net_savings_vs_heuristic_per_100k_usd
        badge = (
            "Baseline"
            if idx == 0
            else f"Saves +${savings:,.0f} | Review {row.manual_review_rate * 100:.1f}%"
        )
        weight = "700" if idx == len(rows) - 1 else "500"

        parts.append(
            f'<text x="{chart_x0 - 14:.1f}" y="{y_top + 22:.1f}" text-anchor="end" '
            f'font-family="{_FONT_STACK}" font-size="12.5" font-weight="{weight}" fill="#0F172A">'
            f"{_esc(row.display_name)}</text>"
        )
        parts.append(
            f'<rect x="{chart_x0:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="34" '
            f'rx="5" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{chart_x0 + bar_w + 10:.1f}" y="{y_top + 15:.1f}" '
            f'font-family="{_MONO_STACK}" font-size="12.5" font-weight="700" fill="#0F172A">'
            f"${row.loss_per_100k_tx_usd:,.0f}</text>"
        )
        parts.append(
            f'<text x="{chart_x0 + bar_w + 10:.1f}" y="{y_top + 30:.1f}" '
            f'font-family="{_FONT_STACK}" font-size="11" fill="#475569">'
            f"{_esc(badge)} | Fraud $ Capt. {row.fraud_dollar_capture_rate * 100:.1f}%</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_calibration_svg(test_evals: dict[str, ModelEvalMetrics]) -> str:
    """Render probability calibration reliability curves against the ideal 45-degree diagonal."""
    width, height = 920, 400
    px0, py0, px1, py1 = 88.0, 82.0, 560.0, 342.0
    pw, ph = px1 - px0, py1 - py0

    def _to_xy(prob_x: float, prob_y: float) -> tuple[float, float]:
        cx = px0 + max(0.0, min(1.0, prob_x)) * pw
        cy = py1 - max(0.0, min(1.0, prob_y)) * ph
        return cx, cy

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        'aria-label="Out-of-Time Probability Calibration Reliability Curve">',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>',
        f'<text x="28" y="38" font-family="{_FONT_STACK}" font-size="18" '
        'font-weight="700" fill="#0F172A">'
        "Out-of-Time Probability Calibration &amp; Reliability Curve (test Split)"
        "</text>",
        f'<text x="28" y="60" font-family="{_FONT_STACK}" font-size="12.5" fill="#475569">'
        "Calibrated fraud probabilities p_hat align directly with empirical fraud rates "
        "for asymmetric expected dollar-loss routing"
        "</text>",
    ]

    for tick_idx in range(6):
        val = tick_idx * 0.2
        gx, gy = _to_xy(val, val)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py1:.1f}" '
            'stroke="#F1F5F9" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" '
            'stroke="#F1F5F9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" '
            f'font-family="{_MONO_STACK}" font-size="11" fill="#64748B">{val:.1f}</text>'
        )
        parts.append(
            f'<text x="{px0 - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{_MONO_STACK}" font-size="11" fill="#64748B">{val:.1f}</text>'
        )

    parts.append(
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
        'fill="none" stroke="#CBD5E1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1:.1f}" y2="{py0:.1f}" '
        'stroke="#64748B" stroke-width="1.6" stroke-dasharray="6,5"/>'
    )
    parts.append(
        f'<text x="{(px0 + px1) / 2:.1f}" y="{height - 12:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_STACK}" font-size="12" font-weight="600" fill="#334155">'
        "Mean Predicted Fraud Probability (p_hat)</text>"
    )
    parts.append(
        f'<text x="24" y="{(py0 + py1) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 24 {(py0 + py1) / 2:.1f})" '
        f'font-family="{_FONT_STACK}" font-size="12" font-weight="600" fill="#334155">'
        "Empirical Fraud Rate</text>"
    )

    series_specs = (
        ("champion_lgbm_uncalibrated", "Uncalibrated LightGBM", "#DC2626"),
        ("champion_lgbm_isotonic", "Isotonic Calibrated (Active)", "#1E40AF"),
        ("champion_lgbm_platt", "Log-Odds Platt Calibrated", "#059669"),
    )

    legend_x, legend_y = 592.0, 96.0
    parts.append(
        f'<rect x="{legend_x:.1f}" y="{legend_y:.1f}" width="300" height="236" rx="8" '
        'fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{legend_x + 16:.1f}" y="{legend_y + 26:.1f}" '
        f'font-family="{_FONT_STACK}" font-size="13" font-weight="700" fill="#0F172A">'
        "Calibration Scorecard (OOT test)</text>"
    )

    card_row = 0
    for key, label, color in series_specs:
        if key not in test_evals:
            continue
        m = test_evals[key]
        bins = [b for b in m.reliability_bins if b.sample_count >= 5]
        if bins:
            pts = " ".join(
                f"{_to_xy(b.mean_predicted_prob, b.empirical_fraud_rate)[0]:.1f},"
                f"{_to_xy(b.mean_predicted_prob, b.empirical_fraud_rate)[1]:.1f}"
                for b in bins
            )
            parts.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>'
            )
            for b in bins:
                cx, cy = _to_xy(b.mean_predicted_prob, b.empirical_fraud_rate)
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{color}" '
                    'stroke="#FFFFFF" stroke-width="1.2"/>'
                )

        ry = legend_y + 56.0 + card_row * 60.0
        card_row += 1
        parts.append(
            f'<line x1="{legend_x + 16:.1f}" y1="{ry:.1f}" '
            f'x2="{legend_x + 40:.1f}" y2="{ry:.1f}" stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{legend_x + 48:.1f}" y="{ry + 4:.1f}" '
            f'font-family="{_FONT_STACK}" font-size="12.5" font-weight="600" fill="#0F172A">'
            f"{_esc(label)}</text>"
        )
        parts.append(
            f'<text x="{legend_x + 48:.1f}" y="{ry + 22:.1f}" '
            f'font-family="{_MONO_STACK}" font-size="11" fill="#475569">'
            f"ECE={m.ece_uniform:.5f} | Brier={m.brier_score:.5f}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_drift_and_kpis_svg(
    report: StageDMonitoringReport,
    *,
    warn_psi: float = 0.10,
    critical_psi: float = 0.25,
) -> str:
    """Render two-panel SVG showing top feature/score PSI shifts and W1..W5 rolling KPIs."""
    width, height = 920, 370
    signals = list(report.drift.feature_results)
    if report.drift.score_drift is not None:
        signals.append(report.drift.score_drift)
    top_signals = sorted(signals, key=lambda r: r.psi, reverse=True)[:6]

    max_psi = max(max((s.psi for s in top_signals), default=0.3), critical_psi * 1.2)
    lx0, lx1 = 190.0, 425.0
    lspan = lx1 - lx0
    sev_color = {"CRITICAL": "#DC2626", "WARN": "#D97706", "OK": "#059669"}

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        'aria-label="Out-of-Time Drift PSI and Rolling Conformal Coverage">',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>',
        f'<text x="28" y="36" font-family="{_FONT_STACK}" font-size="18" '
        'font-weight="700" fill="#0F172A">'
        "Stage D Operational Telemetry — Feature Drift (PSI) &amp; Rolling OOT Windows"
        "</text>",
        f'<text x="28" y="57" font-family="{_FONT_STACK}" font-size="12.5" fill="#475569">'
        f"Status: [{_esc(report.drift.overall_status)}] — {_esc(report.drift.alert_summary)}"
        "</text>",
        f'<text x="28" y="88" font-family="{_FONT_STACK}" font-size="13.5" '
        'font-weight="700" fill="#0F172A">Top Monitored Signals by PSI</text>',
    ]

    for thresh, color, label in (
        (warn_psi, "#D97706", "WARN 0.10"),
        (critical_psi, "#DC2626", "CRIT 0.25"),
    ):
        tx = lx0 + (thresh / max_psi) * lspan
        parts.append(
            f'<line x1="{tx:.1f}" y1="98" x2="{tx:.1f}" y2="322" '
            f'stroke="{color}" stroke-width="1.3" stroke-dasharray="4,3"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="338" text-anchor="middle" '
            f'font-family="{_MONO_STACK}" font-size="10" fill="{color}">{label}</text>'
        )

    for idx, sig in enumerate(top_signals):
        y = 106.0 + idx * 36.0
        bw = max(3.0, (sig.psi / max_psi) * lspan)
        c = sev_color[sig.severity]
        short_name = sig.feature if len(sig.feature) <= 22 else sig.feature[:20] + ".."
        parts.append(
            f'<text x="{lx0 - 10:.1f}" y="{y + 15:.1f}" text-anchor="end" '
            f'font-family="{_MONO_STACK}" font-size="11" fill="#0F172A">'
            f"{_esc(short_name)}</text>"
        )
        parts.append(
            f'<rect x="{lx0:.1f}" y="{y:.1f}" width="{bw:.1f}" height="22" rx="4" fill="{c}"/>'
        )
        parts.append(
            f'<text x="{lx0 + bw + 6:.1f}" y="{y + 15:.1f}" '
            f'font-family="{_MONO_STACK}" font-size="10.5" font-weight="600" fill="{c}">'
            f"{sig.psi:.3f} [{sig.severity}]</text>"
        )

    # Right panel: Rolling W1..W5 conformal coverage & realized dollar loss
    rx0, ry0, rx1, ry1 = 548.0, 106.0, 882.0, 312.0
    rw, rh = rx1 - rx0, ry1 - ry0
    parts.append(
        f'<text x="{rx0:.1f}" y="88" font-family="{_FONT_STACK}" font-size="13.5" '
        'font-weight="700" fill="#0F172A">'
        "Rolling OOT Windows (Conformal Coverage &amp; Loss / 100k)</text>"
    )
    parts.append(
        f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
        'fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )

    # Coverage scale: 85% to 100%
    def _cov_y(cov_pct: float) -> float:
        clamped = max(85.0, min(100.0, cov_pct))
        return ry1 - ((clamped - 85.0) / 15.0) * rh

    target_y = _cov_y(95.0)
    parts.append(
        f'<line x1="{rx0:.1f}" y1="{target_y:.1f}" x2="{rx1:.1f}" y2="{target_y:.1f}" '
        'stroke="#059669" stroke-width="1.3" stroke-dasharray="5,4"/>'
    )
    parts.append(
        f'<text x="{rx1 - 6:.1f}" y="{target_y - 5:.1f}" text-anchor="end" '
        f'font-family="{_MONO_STACK}" font-size="10" fill="#059669">Target 95.0%</text>'
    )

    windows = report.rolling_kpis
    n_win = max(len(windows), 1)
    cov_points: list[str] = []
    for idx, win in enumerate(windows):
        wx = rx0 + ((idx + 0.5) / n_win) * rw
        wy = _cov_y(win.conformal_marginal_coverage * 100.0)
        cov_points.append(f"{wx:.1f},{wy:.1f}")
        parts.append(
            f'<text x="{wx:.1f}" y="{ry1 + 18:.1f}" text-anchor="middle" '
            f'font-family="{_MONO_STACK}" font-size="11" font-weight="600" fill="#0F172A">'
            f"{_esc(win.window_label)}</text>"
        )
        parts.append(
            f'<text x="{wx:.1f}" y="{ry1 + 34:.1f}" text-anchor="middle" '
            f'font-family="{_MONO_STACK}" font-size="10" fill="#475569">'
            f"${win.loss_per_100k_tx_usd / 1000.0:,.0f}k</text>"
        )

    if cov_points:
        parts.append(
            f'<polyline points="{" ".join(cov_points)}" fill="none" '
            'stroke="#1E40AF" stroke-width="2.5"/>'
        )
        for idx, win in enumerate(windows):
            wx = rx0 + ((idx + 0.5) / n_win) * rw
            wy = _cov_y(win.conformal_marginal_coverage * 100.0)
            parts.append(
                f'<circle cx="{wx:.1f}" cy="{wy:.1f}" r="4.5" fill="#1E40AF" '
                'stroke="#FFFFFF" stroke-width="1.5"/>'
            )
            parts.append(
                f'<text x="{wx:.1f}" y="{wy - 9:.1f}" text-anchor="middle" '
                f'font-family="{_MONO_STACK}" font-size="10.5" font-weight="700" fill="#1E40AF">'
                f"{win.conformal_marginal_coverage * 100:.1f}%</text>"
            )

    parts.append("</svg>")
    return "\n".join(parts)


def export_portfolio_svgs(
    *,
    policy: EnginePolicy | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Read materialized Stage B, C, and D JSON artifacts and write SVG benchmark charts."""
    active_policy = policy or load_policy()
    resolved = active_policy.paths.resolve_under()
    target_dir = output_dir or (REPO_ROOT / "docs" / "assets")
    target_dir.mkdir(parents=True, exist_ok=True)

    stage_b_file = resolved.artifacts_dir / "models" / "stage_b_evaluation.json"
    stage_c_file = resolved.artifacts_dir / "decision" / "stage_c_ablation.json"
    stage_d_file = resolved.artifacts_dir / "monitoring" / "stage_d_monitoring.json"

    for req in (stage_b_file, stage_c_file, stage_d_file):
        if not req.is_file():
            msg = f"Required benchmark artifact missing: {req}. Run `python -m src.pipeline` first."
            raise FileNotFoundError(msg)

    stage_b = StageBReport.model_validate_json(stage_b_file.read_text(encoding="utf-8"))
    stage_c = StageCReport.model_validate_json(stage_c_file.read_text(encoding="utf-8"))
    stage_d = StageDMonitoringReport.model_validate_json(stage_d_file.read_text(encoding="utf-8"))

    ablation_path = target_dir / "ablation_dollar_loss.svg"
    calibration_path = target_dir / "calibration_reliability.svg"
    drift_path = target_dir / "drift_and_rolling_kpis.svg"

    ablation_path.write_text(render_ablation_svg(stage_c.test_ablation), encoding="utf-8")
    calibration_path.write_text(
        render_calibration_svg(stage_b.evaluations["test"]),
        encoding="utf-8",
    )
    drift_path.write_text(
        render_drift_and_kpis_svg(
            stage_d,
            warn_psi=active_policy.monitoring.psi_warn_threshold,
            critical_psi=active_policy.monitoring.psi_critical_threshold,
        ),
        encoding="utf-8",
    )
    return {
        "ablation": ablation_path,
        "calibration": calibration_path,
        "drift": drift_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export data-driven SVG benchmark charts from materialized run artifacts."
    )
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    policy = load_policy(args.policy)
    written = export_portfolio_svgs(policy=policy, output_dir=args.output_dir)
    for key, path in written.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"Exported {key:<12s} -> {path} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    from src.evaluation.visuals import main as _cli_main

    _cli_main()
