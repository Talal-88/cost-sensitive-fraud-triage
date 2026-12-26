"""Endpoint integration tests for FastAPI /health, /score, and /metrics."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from src.serving.app import create_app

from tests.test_serving_engine import _bootstrap_test_engine


def test_fastapi_health_score_and_metrics_endpoints(tmp_path: Path) -> None:
    engine = _bootstrap_test_engine(tmp_path)
    api = create_app(engine=engine)

    with TestClient(api) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_json = health_resp.json()
        assert health_json["status"] == "ok"
        assert health_json["champion_loaded"] is True
        assert health_json["challenger_loaded"] is True
        assert 1 <= health_json["n_jobs"] <= 6

        # 1. Score a normal payment
        normal_resp = client.post(
            "/score",
            json={
                "TransactionID": 700_001,
                "TransactionDT": 600_000,
                "TransactionAmt": 28.99,
                "ProductCD": "W",
                "card1": 10_111,
                "P_emaildomain": "gmail.com",
            },
        )
        assert normal_resp.status_code == 200
        normal_body = normal_resp.json()
        assert normal_body["transaction_id"] == 700_001
        assert normal_body["decision"] in ("AUTO_APPROVE", "TRIAGE", "AUTO_BLOCK")
        assert 0.0 <= normal_body["fraud_prob"] <= 1.0
        assert normal_body["latency_ms"] >= 0.0

        # 2. Score a flagged high-risk burst payment -> verify selective TreeSHAP reasons
        attack_resp = client.post(
            "/score",
            json={
                "TransactionID": 700_002,
                "TransactionDT": 600_020,
                "TransactionAmt": 840.00,
                "ProductCD": "C",
                "card1": 10_111,
                "P_emaildomain": "anonymous.org",
                "DeviceType": "mobile",
                "C1": 9.0,
                "C2": 6.0,
                "M4": "M2",
                "dist1": 420.0,
                "behavioral_context": {
                    "card_tx_count_10m": 6,
                    "card_amt_sum_10m": 1200.0,
                    "card_time_since_prev_tx_sec": 18.0,
                    "card_amt_ratio_to_24h_mean": 9.2,
                    "card_is_new_device": 1,
                    "card_is_new_email": 1,
                },
            },
        )
        assert attack_resp.status_code == 200
        attack_body = attack_resp.json()
        assert attack_body["decision"] in ("TRIAGE", "AUTO_BLOCK")
        assert attack_body["shap_explained"] is True
        assert len(attack_body["reason_codes"]) == 3

        # 3. Invalid negative amount -> 422 Unprocessable Entity
        bad_resp = client.post(
            "/score",
            json={"TransactionID": 700_003, "TransactionAmt": -10.0},
        )
        assert bad_resp.status_code == 422

        # 4. Verify BackgroundTasks wrote both shadow predictions into SQLite WAL metrics
        metrics_resp = client.get("/metrics?window_size=100")
        assert metrics_resp.status_code == 200
        metrics_body = metrics_resp.json()
        assert metrics_body["total_scored"] == 2
        assert metrics_body["shadow"]["shadow_evaluated_count"] == 2
        assert metrics_body["p95_latency_ms"] >= metrics_body["p50_latency_ms"] >= 0.0
