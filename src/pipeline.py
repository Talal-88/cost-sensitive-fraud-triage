"""Unified one-command Stage A -> Stage D orchestrator and hardware profiler."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.config import EnginePolicy, load_policy
from src.data.pipeline import run_data_pipeline
from src.decision.pipeline import run_decision_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.pipeline import run_modeling_pipeline
from src.monitoring.pipeline import run_monitoring_pipeline
from src.runtime import check_ram_budget, configure_thread_caps, release_memory
from src.serving.replay import run_traffic_replay


class StageExecutionProfile(BaseModel):
    """Wall-clock runtime and verified post-stage memory footprint for one pipeline stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    display_name: str
    duration_seconds: float
    post_stage_rss_mb: float
    summary: str


class EndToEndBenchmarkReport(BaseModel):
    """End-to-end execution benchmark across data, features, modeling, triage, and serving."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: str
    total_rows: int
    engineered_feature_count: int
    n_jobs: int
    max_ram_budget_mb: int
    python_version: str
    platform_system: str
    total_duration_seconds: float
    peak_stage_rss_mb: float
    active_calibrator: str
    oot_pr_auc: float
    oot_ece_uniform: float
    conformal_marginal_coverage: float
    conformal_fraud_coverage: float
    net_loss_per_100k_usd: float
    net_savings_vs_heuristic_per_100k_usd: float
    manual_review_rate: float
    serving_p50_latency_ms: float
    serving_p95_latency_ms: float
    serving_p99_latency_ms: float
    selective_shap_rate: float
    shadow_agreement_rate: float
    drift_overall_status: str
    stages: tuple[StageExecutionProfile, ...]


def _render_benchmark_markdown(report: EndToEndBenchmarkReport) -> str:
    lines: list[str] = [
        "# End-to-End Pipeline & Hardware Benchmark Report",
        "",
        f"- **Data Mode:** `{report.mode}` (`{report.total_rows:,}` rows, "
        f"`{report.engineered_feature_count}` point-in-time behavioral features)",
        f"- **Hardware Guardrails:** `n_jobs = {report.n_jobs}`, "
        f"RAM budget `<= {report.max_ram_budget_mb} MiB`",
        f"- **Runtime Environment:** Python `{report.python_version}` "
        f"on `{report.platform_system}`",
        f"- **Total Wall-Clock Runtime:** `{report.total_duration_seconds:.2f} s`",
        f"- **Peak Verified Post-Stage RSS:** `{report.peak_stage_rss_mb:.1f} MiB`",
        "",
        "## Stage-by-Stage Runtime & Memory Profile",
        "",
        "| Stage | Sub-Pipeline | Wall-Clock (s) | Verified RSS (MiB) | Key Outcome |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for st in report.stages:
        lines.append(
            f"| `{st.stage_id}` | {st.display_name} | {st.duration_seconds:.2f} | "
            f"{st.post_stage_rss_mb:.1f} | {st.summary} |"
        )

    lines.extend(
        [
            "",
            "## Headline Out-of-Time System Metrics (`test` Split)",
            "",
            f"- **Active Probability Calibrator:** `{report.active_calibrator}` "
            f"(PR-AUC `{report.oot_pr_auc:.4f}`, Uniform ECE `{report.oot_ece_uniform:.5f}`)",
            f"- **Split-Conformal Coverage:** "
            f"Marginal `{report.conformal_marginal_coverage * 100:.2f}%`, "
            f"Fraud Class `{report.conformal_fraud_coverage * 100:.2f}%`",
            f"- **Realized Financial Performance:** "
            f"Net Loss `${report.net_loss_per_100k_usd:,.0f}` / 100k tx "
            f"(Net Savings `+${report.net_savings_vs_heuristic_per_100k_usd:,.0f}` "
            f"vs. Heuristic Baseline "
            f"at `{report.manual_review_rate * 100:.2f}%` manual review load)",
            f"- **Online Serving Telemetry:** `p50 = {report.serving_p50_latency_ms:.2f} ms`, "
            f"`p95 = {report.serving_p95_latency_ms:.2f} ms`, "
            f"`p99 = {report.serving_p99_latency_ms:.2f} ms`, "
            f"Selective `TreeSHAP` `{report.selective_shap_rate * 100:.2f}%`, "
            f"Shadow v2 Agreement `{report.shadow_agreement_rate * 100:.2f}%`",
            f"- **Out-of-Time Drift Monitor Status:** `{report.drift_overall_status}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_full_pipeline(
    *,
    mode: str = "synthetic",
    n_rows: int = 100_000,
    replay_limit: int = 500,
    tune_trials: int = 0,
    transaction_csv: Path | None = None,
    identity_csv: Path | None = None,
    policy: EnginePolicy | None = None,
    output_dir: Path | None = None,
) -> EndToEndBenchmarkReport:
    """Execute Stage A -> Stage D sequentially under strict CPU thread and RSS memory budgets."""
    active_policy = policy or load_policy()
    configure_thread_caps(active_policy.hardware.n_jobs)
    max_ram = active_policy.hardware.max_ram_mb
    resolved = active_policy.paths.resolve_under()
    eval_dir = output_dir or (resolved.artifacts_dir / "evaluation")
    eval_dir.mkdir(parents=True, exist_ok=True)

    stages: list[StageExecutionProfile] = []
    t_all_start = time.perf_counter()

    # 1. Stage A1 — Data Ingestion & Chronological Splitting
    t0 = time.perf_counter()
    split_manifest = run_data_pipeline(
        mode=mode,
        policy=active_policy,
        n_rows=n_rows,
        transaction_csv=transaction_csv,
        identity_csv=identity_csv,
    )
    dt0 = time.perf_counter() - t0
    rss0 = check_ram_budget(max_ram)
    total_rows = split_manifest.total_rows
    stages.append(
        StageExecutionProfile(
            stage_id="stage_a_data",
            display_name="Chronological Ingestion & 60/15/10/15 Split",
            duration_seconds=round(dt0, 3),
            post_stage_rss_mb=round(rss0, 2),
            summary=f"{total_rows:,} rows materialized across 4 non-overlapping splits",
        )
    )
    del split_manifest
    release_memory()

    # 2. Stage A2 — Zero-Leakage Point-in-Time Behavioral Features
    t1 = time.perf_counter()
    feat_manifest = run_feature_pipeline(policy=active_policy)
    dt1 = time.perf_counter() - t1
    rss1 = check_ram_budget(max_ram)
    feat_count = feat_manifest.engineered_feature_count
    stages.append(
        StageExecutionProfile(
            stage_id="stage_a_features",
            display_name="Point-in-Time Behavioral Feature Pipeline",
            duration_seconds=round(dt1, 3),
            post_stage_rss_mb=round(rss1, 2),
            summary=f"{feat_count} past-only Float32/Int32 behavioral features engineered",
        )
    )
    del feat_manifest
    release_memory()

    # 3. Stage B — Heuristic Baseline, LightGBM & Probability Calibration
    t2 = time.perf_counter()
    stage_b = run_modeling_pipeline(policy=active_policy, tune_trials=tune_trials)
    dt2 = time.perf_counter() - t2
    rss2 = check_ram_budget(max_ram)
    active_cal = stage_b.active_calibrator
    cal_key = f"champion_lgbm_{active_cal}"
    cal_test_metrics = stage_b.evaluations["test"][cal_key]
    oot_pr_auc = cal_test_metrics.pr_auc
    oot_ece = cal_test_metrics.ece_uniform
    stages.append(
        StageExecutionProfile(
            stage_id="stage_b_models",
            display_name="Heuristic, LightGBM & Post-Hoc Calibration",
            duration_seconds=round(dt2, 3),
            post_stage_rss_mb=round(rss2, 2),
            summary=(
                f"Champion ({stage_b.champion_best_iteration} trees, {active_cal}) "
                f"PR-AUC={oot_pr_auc:.4f}, ECE={oot_ece:.5f}"
            ),
        )
    )
    del stage_b
    release_memory()

    # 4. Stage C — Split-Conformal Prediction & Dollar-Optimal 3-Way Triage
    t3 = time.perf_counter()
    stage_c = run_decision_pipeline(policy=active_policy)
    dt3 = time.perf_counter() - t3
    rss3 = check_ram_budget(max_ram)
    by_id = {r.system_id: r for r in stage_c.test_ablation}
    full_sys = by_id["calibrated_conformal_triage"]
    marg_cov = stage_c.test_coverage.marginal_coverage
    fraud_cov = stage_c.test_coverage.fraud_class_coverage
    net_loss = full_sys.loss_per_100k_tx_usd
    net_savings = full_sys.net_savings_vs_heuristic_per_100k_usd
    review_rate = full_sys.manual_review_rate
    stages.append(
        StageExecutionProfile(
            stage_id="stage_c_decision",
            display_name="Conformal Uncertainty & Capacity-Capped Triage",
            duration_seconds=round(dt3, 3),
            post_stage_rss_mb=round(rss3, 2),
            summary=(
                f"Coverage={marg_cov * 100:.2f}%, Loss=${net_loss:,.0f}/100k, "
                f"Savings=+${net_savings:,.0f}/100k"
            ),
        )
    )
    del stage_c
    release_memory()

    # 5. Stage D1 — Online Serving Replay, Selective TreeSHAP & Shadow Challenger v2
    t4 = time.perf_counter()
    replay = run_traffic_replay(policy=active_policy, limit=replay_limit)
    dt4 = time.perf_counter() - t4
    rss4 = check_ram_budget(max_ram)
    p50_ms = replay.metrics.p50_latency_ms
    p95_ms = replay.metrics.p95_latency_ms
    p99_ms = replay.metrics.p99_latency_ms
    shap_rate = replay.metrics.selective_shap_rate
    shadow_agree = replay.metrics.shadow.decision_agreement_rate
    stages.append(
        StageExecutionProfile(
            stage_id="stage_d_replay",
            display_name="Serving Replay, Selective TreeSHAP & Shadow v2",
            duration_seconds=round(dt4, 3),
            post_stage_rss_mb=round(rss4, 2),
            summary=(
                f"{replay.replayed_count} tx replayed | p50={p50_ms:.2f}ms, "
                f"p95={p95_ms:.2f}ms, SHAP={shap_rate * 100:.1f}%"
            ),
        )
    )
    del replay
    release_memory()

    # 6. Stage D2 — Out-of-Time Statistical Drift & Rolling Window KPIs
    t5 = time.perf_counter()
    monitoring = run_monitoring_pipeline(policy=active_policy)
    dt5 = time.perf_counter() - t5
    rss5 = check_ram_budget(max_ram)
    drift_status = monitoring.drift.overall_status
    stages.append(
        StageExecutionProfile(
            stage_id="stage_d_monitoring",
            display_name="Out-of-Time Drift & Rolling Window KPIs",
            duration_seconds=round(dt5, 3),
            post_stage_rss_mb=round(rss5, 2),
            summary=(
                f"Drift status={drift_status} across {len(monitoring.rolling_kpis)} "
                "chronological windows"
            ),
        )
    )
    del monitoring
    release_memory()

    total_dt = time.perf_counter() - t_all_start
    peak_rss = max(st.post_stage_rss_mb for st in stages)

    report = EndToEndBenchmarkReport(
        mode=mode,
        total_rows=total_rows,
        engineered_feature_count=feat_count,
        n_jobs=active_policy.hardware.n_jobs,
        max_ram_budget_mb=max_ram,
        python_version=platform.python_version(),
        platform_system=f"{platform.system()} {platform.release()}",
        total_duration_seconds=round(total_dt, 3),
        peak_stage_rss_mb=round(peak_rss, 2),
        active_calibrator=active_cal,
        oot_pr_auc=oot_pr_auc,
        oot_ece_uniform=oot_ece,
        conformal_marginal_coverage=marg_cov,
        conformal_fraud_coverage=fraud_cov,
        net_loss_per_100k_usd=net_loss,
        net_savings_vs_heuristic_per_100k_usd=net_savings,
        manual_review_rate=review_rate,
        serving_p50_latency_ms=p50_ms,
        serving_p95_latency_ms=p95_ms,
        serving_p99_latency_ms=p99_ms,
        selective_shap_rate=shap_rate,
        shadow_agreement_rate=shadow_agree,
        drift_overall_status=drift_status,
        stages=tuple(stages),
    )

    (eval_dir / "end_to_end_benchmark.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (eval_dir / "END_TO_END_BENCHMARK.md").write_text(
        _render_benchmark_markdown(report),
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the complete Stage A -> Stage D Cost-Sensitive Fraud Risk & "
            "Conformal Triage Engine in a single command."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "ieee"),
        default="synthetic",
        help="Data source mode: built-in synthetic stream or raw IEEE-CIS CSVs.",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=100_000,
        help="Row count when running in synthetic mode (default: 100000).",
    )
    parser.add_argument(
        "--replay-limit",
        type=int,
        default=500,
        help="Number of out-of-time transactions replayed through Stage D serving (default: 500).",
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        default=0,
        help="Optional sequential Optuna tuning trials for Stage B (default: 0).",
    )
    parser.add_argument(
        "--transaction-csv",
        type=Path,
        default=None,
        help="Path to raw train_transaction.csv when --mode=ieee.",
    )
    parser.add_argument(
        "--identity-csv",
        type=Path,
        default=None,
        help="Optional path to raw train_identity.csv when --mode=ieee.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Optional path to configs/policy.yaml.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    report = run_full_pipeline(
        mode=args.mode,
        n_rows=args.n_rows,
        replay_limit=args.replay_limit,
        tune_trials=args.tune_trials,
        transaction_csv=args.transaction_csv,
        identity_csv=args.identity_csv,
        policy=policy,
    )
    print(
        f"End-to-end pipeline complete ({report.total_rows:,} rows | "
        f"{report.total_duration_seconds:.2f}s | peak RSS {report.peak_stage_rss_mb:.1f} MiB):"
    )
    for st in report.stages:
        print(
            f"  - {st.stage_id:<18s}: {st.duration_seconds:6.2f}s | "
            f"RSS {st.post_stage_rss_mb:6.1f} MiB | {st.summary}"
        )


if __name__ == "__main__":
    from src.pipeline import main as _cli_main

    _cli_main()
