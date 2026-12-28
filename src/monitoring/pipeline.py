"""Stage D monitoring pipeline: feature/score drift alerts and rolling business KPIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import EnginePolicy, load_policy
from src.monitoring.drift import DriftReport, evaluate_dataset_drift
from src.monitoring.kpis import WindowKPISnapshot, evaluate_rolling_window_kpis, snapshots_to_polars
from src.runtime import check_ram_budget, configure_thread_caps, release_memory


class StageDMonitoringReport(BaseModel):
    """Unified Stage D drift alert report and chronological rolling KPI timeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drift: DriftReport
    rolling_kpis: tuple[WindowKPISnapshot, ...]
    rolling_kpis_parquet_path: Path
    rss_mb: float


def _render_monitoring_markdown(report: StageDMonitoringReport) -> str:
    d = report.drift
    lines: list[str] = [
        "# Stage D — Out-of-Time Drift & Rolling KPI Report",
        "",
        f"- **Overall Drift Status:** `{d.overall_status}` (`alert_triggered={d.alert_triggered}`)",
        f"- **Alert Summary:** {d.alert_summary}",
        f"- **Reference Split (`policy`) Rows:** `{d.reference_rows:,}`",
        f"- **Out-of-Time Stream (`test`) Rows:** `{d.current_rows:,}`",
        f"- **Peak Verified Process RSS:** `{report.rss_mb:.1f} MiB`",
        "",
        "## Feature & Score Drift Diagnostics",
        "",
        "| Signal | Kind | PSI | Norm. Wasserstein | KS Stat | Severity | Shift Detail |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]

    all_signals = list(d.feature_results)
    if d.score_drift is not None:
        all_signals.insert(0, d.score_drift)

    for r in all_signals:
        w_str = f"{r.normalized_wasserstein:.3f}" if r.normalized_wasserstein is not None else "-"
        ks_str = f"{r.ks_statistic:.3f}" if r.ks_statistic is not None else "-"
        lines.append(
            f"| `{r.feature}` | {r.feature_kind} | {r.psi:.4f} | {w_str} | "
            f"{ks_str} | **{r.severity}** | {r.detail} |"
        )

    lines.extend(
        [
            "",
            "## Rolling Chronological Window KPIs (`test`)",
            "",
            "| Window | Rows | Fraud % | Mean Pred % | Coverage % | Triage % | "
            "Loss / 100k ($) | Fraud $ Captured | Score PSI |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for w in report.rolling_kpis:
        lines.append(
            f"| `{w.window_label}` | {w.transaction_count:,} | "
            f"{w.empirical_fraud_rate * 100:5.2f}% | "
            f"{w.mean_predicted_prob * 100:5.2f}% | "
            f"{w.conformal_marginal_coverage * 100:5.2f}% | "
            f"{w.triage_rate * 100:4.2f}% | "
            f"${w.loss_per_100k_tx_usd:,.0f} | "
            f"{w.fraud_dollar_capture_rate * 100:5.1f}% | "
            f"{w.score_psi_vs_reference:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_monitoring_pipeline(
    *,
    policy: EnginePolicy | None = None,
    features_dir: Path | None = None,
    predictions_dir: Path | None = None,
    decision_dir: Path | None = None,
    output_dir: Path | None = None,
) -> StageDMonitoringReport:
    """Evaluate feature/score drift (`policy` vs `test`) and rolling OOT window KPIs."""
    active_policy = policy or load_policy()
    configure_thread_caps(active_policy.hardware.n_jobs)
    resolved = active_policy.paths.resolve_under()

    feat_dir = features_dir or resolved.features_dir
    preds_dir = predictions_dir or (resolved.artifacts_dir / "models" / "split_predictions")
    dec_dir = decision_dir or (resolved.artifacts_dir / "decision")
    mon_out_dir = output_dir or (resolved.artifacts_dir / "monitoring")
    mon_out_dir.mkdir(parents=True, exist_ok=True)

    ref_feat_file = feat_dir / "policy.parquet"
    cur_feat_file = feat_dir / "test.parquet"
    ref_pred_file = preds_dir / "policy.parquet"
    dec_file = dec_dir / "test_triage_decisions.parquet"

    for req_file in (ref_feat_file, cur_feat_file, ref_pred_file, dec_file):
        if not req_file.is_file():
            msg = (
                f"Required monitoring input missing: {req_file}. "
                "Run Stage A, Stage B, and Stage C pipelines first."
            )
            raise FileNotFoundError(msg)

    mon_cfg = active_policy.monitoring
    requested_cols = (
        *mon_cfg.monitored_numeric_features,
        *mon_cfg.monitored_categorical_features,
    )
    schema = pl.scan_parquet(ref_feat_file).collect_schema()
    present_cols = [c for c in requested_cols if c in schema]

    ref_df = pl.scan_parquet(ref_feat_file).select(present_cols).collect()
    cur_df = pl.scan_parquet(cur_feat_file).select(present_cols).collect()

    cal_col = f"champion_{active_policy.models.default_calibrator}_prob"
    ref_scores = (
        pl.scan_parquet(ref_pred_file).select(cal_col).collect().get_column(cal_col).to_numpy()
    )
    decisions_df = pl.read_parquet(dec_file)
    cur_scores = decisions_df.get_column("fraud_prob").to_numpy()

    drift_report = evaluate_dataset_drift(
        ref_df,
        cur_df,
        config=mon_cfg,
        ref_scores=ref_scores,
        cur_scores=cur_scores,
        score_name="fraud_prob",
    )
    del ref_df, cur_df
    release_memory()

    rolling_snapshots = evaluate_rolling_window_kpis(
        decisions_df,
        costs=active_policy.costs,
        n_windows=mon_cfg.rolling_windows_count,
        reference_scores=ref_scores,
    )
    del decisions_df, ref_scores, cur_scores
    release_memory()

    kpis_parquet_path = mon_out_dir / "rolling_kpis.parquet"
    snapshots_to_polars(rolling_snapshots).write_parquet(kpis_parquet_path, compression="zstd")

    rss_mb = check_ram_budget(active_policy.hardware.max_ram_mb)
    report = StageDMonitoringReport(
        drift=drift_report,
        rolling_kpis=rolling_snapshots,
        rolling_kpis_parquet_path=kpis_parquet_path,
        rss_mb=rss_mb,
    )

    (mon_out_dir / "stage_d_monitoring.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (mon_out_dir / "stage_d_report.md").write_text(
        _render_monitoring_markdown(report),
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage D feature/score drift detection and rolling window KPI evaluation."
    )
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--decision-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--policy", type=Path, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    report = run_monitoring_pipeline(
        policy=policy,
        features_dir=args.features_dir,
        predictions_dir=args.predictions_dir,
        decision_dir=args.decision_dir,
        output_dir=args.output_dir,
    )
    d = report.drift
    print(
        f"Stage D monitoring complete (status={d.overall_status}, "
        f"alert={d.alert_triggered}, RSS {report.rss_mb:.1f} MiB):"
    )
    print(f"  - Summary: {d.alert_summary}")
    for snap in report.rolling_kpis:
        print(
            f"  - {snap.window_label}: fraud={snap.empirical_fraud_rate * 100:5.2f}% | "
            f"cov={snap.conformal_marginal_coverage * 100:5.2f}% | "
            f"loss/100k=${snap.loss_per_100k_tx_usd:>9,.0f} | "
            f"score_PSI={snap.score_psi_vs_reference:.4f}"
        )


if __name__ == "__main__":
    from src.monitoring.pipeline import main as _cli_main

    _cli_main()
