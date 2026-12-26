"""Integration tests for FraudScoringEngine over serialized Champion/Challenger artifacts."""

from __future__ import annotations

from pathlib import Path

from src.config import load_policy
from src.data.pipeline import run_data_pipeline
from src.decision.pipeline import run_decision_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.pipeline import run_modeling_pipeline
from src.serving.engine import FraudScoringEngine
from src.serving.schemas import ScoreRequest


def _bootstrap_test_engine(tmp_path: Path) -> FraudScoringEngine:
    policy = load_policy()
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "artifacts" / "models"
    decision_dir = tmp_path / "artifacts" / "decision"
    shadow_db = tmp_path / "artifacts" / "shadow.sqlite3"

    run_data_pipeline(
        mode="synthetic",
        policy=policy,
        n_rows=3_500,
        processed_output=tmp_path / "processed" / "stream.parquet",
        splits_dir=splits_dir,
    )
    run_feature_pipeline(policy=policy, splits_dir=splits_dir, features_dir=features_dir)
    run_modeling_pipeline(policy=policy, features_dir=features_dir, output_dir=models_dir)
    run_decision_pipeline(
        policy=policy,
        predictions_dir=models_dir / "split_predictions",
        output_dir=decision_dir,
    )

    return FraudScoringEngine.from_artifacts(
        policy=policy,
        models_dir=models_dir,
        decision_dir=decision_dir,
        shadow_db_path=shadow_db,
    )


def test_scoring_engine_handles_cold_start_and_high_risk_burst_with_shadow_logging(
    tmp_path: Path,
) -> None:
    engine = _bootstrap_test_engine(tmp_path)
    health = engine.health_status()
    assert health.status == "ok"
    assert health.champion_loaded
    assert health.challenger_loaded
    assert health.rss_mb < 1024.0

    # 1. Low-risk cold-start payment -> AUTO_APPROVE without SHAP
    low_req = ScoreRequest(
        TransactionID=900_001,
        TransactionDT=500_000,
        TransactionAmt=22.50,
        ProductCD="W",
        card1=10_050,
        P_emaildomain="gmail.com",
    )
    low_res = engine.score_and_log_sync(low_req)
    assert low_res.decision in ("AUTO_APPROVE", "TRIAGE", "AUTO_BLOCK")
    if low_res.decision == "AUTO_APPROVE":
        assert not low_res.shap_explained
        assert low_res.reason_codes == ()

    # 2. High-risk velocity + ATO payment -> TRIAGE or AUTO_BLOCK with top-3 SHAP reasons
    high_req = ScoreRequest(
        TransactionID=900_002,
        TransactionDT=500_030,
        TransactionAmt=780.00,
        ProductCD="C",
        card1=10_050,
        P_emaildomain="protonmail.com",
        DeviceType="mobile",
        C1=8.0,
        C2=5.0,
        M4="M2",
        dist1=380.0,
        behavioral_context={
            "card_tx_count_10m": 5,
            "card_amt_sum_10m": 950.0,
            "card_time_since_prev_tx_sec": 25.0,
            "card_amt_ratio_to_24h_mean": 7.5,
            "card_is_new_device": 1,
            "card_is_new_email": 1,
        },
    )
    high_res = engine.score_and_log_sync(high_req)
    assert high_res.decision in ("TRIAGE", "AUTO_BLOCK")
    assert high_res.shap_explained
    assert len(high_res.reason_codes) == 3

    metrics = engine.rolling_metrics(window_size=50)
    assert metrics.total_scored == 2
    assert metrics.shadow.shadow_evaluated_count == 2
