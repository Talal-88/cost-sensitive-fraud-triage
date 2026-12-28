"""Artifact loader and live capacity what-if simulator for the Streamlit console."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from src.config import EnginePolicy, load_policy
from src.data.pipeline import run_data_pipeline
from src.decision.conformal import ConformalFraudPredictor
from src.decision.costs import DollarLedgerSummary, evaluate_realized_dollars
from src.decision.frontier import CapacityFrontierPoint, sweep_review_capacity_frontier
from src.decision.pipeline import DecisionEngineBundle, StageCReport, run_decision_pipeline
from src.decision.triage import CapacityConformalTriageRouter
from src.features.pipeline import run_feature_pipeline
from src.models.pipeline import StageBReport, run_modeling_pipeline
from src.monitoring.pipeline import StageDMonitoringReport, run_monitoring_pipeline
from src.serving.engine import load_joblib_bundle_safely
from src.serving.replay import run_traffic_replay
from src.serving.schemas import MetricsResponse
from src.serving.shadow import ShadowPredictionStore


@dataclass
class DashboardState:
    """In-memory read model backing the operational triage and ROI console."""

    policy: EnginePolicy
    stage_b: StageBReport
    stage_c: StageCReport
    stage_d: StageDMonitoringReport
    conformal: ConformalFraudPredictor
    decisions_df: pl.DataFrame
    capacity_frontier: tuple[CapacityFrontierPoint, ...]
    live_metrics: MetricsResponse
    flagged_queue: list[dict[str, Any]]


def required_artifact_paths(policy: EnginePolicy | None = None) -> dict[str, Path]:
    """Return map of required JSON/Parquet/Joblib artifact files for the dashboard."""
    active = policy or load_policy()
    resolved = active.paths.resolve_under()
    return {
        "stage_b_json": resolved.artifacts_dir / "models" / "stage_b_evaluation.json",
        "stage_c_json": resolved.artifacts_dir / "decision" / "stage_c_ablation.json",
        "decision_bundle": resolved.artifacts_dir / "decision" / "conformal_triage_bundle.joblib",
        "test_decisions": resolved.artifacts_dir / "decision" / "test_triage_decisions.parquet",
        "stage_d_json": resolved.artifacts_dir / "monitoring" / "stage_d_monitoring.json",
    }


def check_artifacts_ready(policy: EnginePolicy | None = None) -> tuple[bool, list[Path]]:
    """Verify whether all Stage B/C/D artifacts exist on disk."""
    paths = required_artifact_paths(policy)
    missing = [p for p in paths.values() if not p.is_file()]
    return (len(missing) == 0), missing


def bootstrap_demo_artifacts(
    *,
    policy: EnginePolicy | None = None,
    n_rows: int = 20_000,
    replay_limit: int = 250,
) -> None:
    """Execute end-to-end synthetic Stage A->D pipelines to populate missing demo artifacts."""
    active = policy or load_policy()
    run_data_pipeline(mode="synthetic", policy=active, n_rows=n_rows)
    run_feature_pipeline(policy=active)
    run_modeling_pipeline(policy=active)
    run_decision_pipeline(policy=active)
    run_traffic_replay(policy=active, limit=replay_limit, reset_shadow_db=True)
    run_monitoring_pipeline(policy=active)


def load_dashboard_state(policy_path: str | Path | None = None) -> DashboardState:
    """Load precomputed Stage B/C/D reports, SQLite WAL shadow stats, and Pareto frontier."""
    policy = load_policy(policy_path)
    resolved = policy.paths.resolve_under()
    ready, missing = check_artifacts_ready(policy)
    if not ready:
        msg = f"Missing required pipeline artifacts: {[str(p) for p in missing]}"
        raise FileNotFoundError(msg)

    req_paths = required_artifact_paths(policy)
    stage_b = StageBReport.model_validate_json(
        req_paths["stage_b_json"].read_text(encoding="utf-8")
    )
    stage_c = StageCReport.model_validate_json(
        req_paths["stage_c_json"].read_text(encoding="utf-8")
    )
    stage_d = StageDMonitoringReport.model_validate_json(
        req_paths["stage_d_json"].read_text(encoding="utf-8")
    )

    decision_bundle: DecisionEngineBundle = load_joblib_bundle_safely(req_paths["decision_bundle"])
    decisions_df = pl.read_parquet(req_paths["test_decisions"])

    probs = decisions_df.get_column("fraud_prob").to_numpy()
    amounts = decisions_df.get_column("TransactionAmt").to_numpy()
    y_true = decisions_df.get_column("isFraud").to_numpy()

    frontier = sweep_review_capacity_frontier(
        fraud_probs=probs,
        tx_amounts=amounts,
        y_true=y_true,
        conformal=decision_bundle.conformal,
        costs=policy.costs,
        review_rates=(0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05),
    )

    store = ShadowPredictionStore(resolved.shadow_db_path)
    live_metrics = store.get_rolling_metrics(window_size=5_000)
    flagged_queue = store.fetch_flagged_queue(
        decisions=("TRIAGE", "AUTO_BLOCK"),
        limit=100,
    )

    # Fallback queue from offline test decisions if SQLite shadow replay hasn't been executed yet.
    if not flagged_queue:
        offline_flagged = (
            decisions_df.filter(pl.col("decision").is_in(["TRIAGE", "AUTO_BLOCK"]))
            .sort("expected_loss_chosen_usd", descending=True)
            .head(50)
        )
        for row in offline_flagged.iter_rows(named=True):
            flagged_queue.append(
                {
                    "scored_at_utc": "offline-test-split",
                    "transaction_id": int(row["TransactionID"]),
                    "tx_amount": float(row["TransactionAmt"]),
                    "champion_prob": float(row["fraud_prob"]),
                    "champion_decision": str(row["decision"]),
                    "conformal_set": str(row["conformal_set"]),
                    "expected_loss_usd": float(row["expected_loss_chosen_usd"]),
                    "challenger_prob": None,
                    "challenger_decision": None,
                    "reason_codes": [],
                    "latency_ms": 0.0,
                }
            )

    return DashboardState(
        policy=policy,
        stage_b=stage_b,
        stage_c=stage_c,
        stage_d=stage_d,
        conformal=decision_bundle.conformal,
        decisions_df=decisions_df,
        capacity_frontier=frontier,
        live_metrics=live_metrics,
        flagged_queue=flagged_queue,
    )


def simulate_capacity_what_if(
    state: DashboardState,
    review_cap_rate: float,
) -> tuple[DollarLedgerSummary, float]:
    """Recompute realized dollar ledger and triage benefit hurdle for a chosen review cap."""
    probs = state.decisions_df.get_column("fraud_prob").to_numpy()
    amounts = state.decisions_df.get_column("TransactionAmt").to_numpy()
    y_true = state.decisions_df.get_column("isFraud").to_numpy()

    router = CapacityConformalTriageRouter(
        conformal=state.conformal,
        costs=state.policy.costs,
        max_review_rate=review_cap_rate,
    )
    batch = router.route_batch(probs, amounts, max_review_rate_override=review_cap_rate)
    ledger = evaluate_realized_dollars(batch.action_codes, y_true, amounts, state.policy.costs)
    return ledger, batch.effective_hurdle_usd
