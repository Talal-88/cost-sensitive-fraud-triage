"""Tests for fast single-row encoding parity, SHAP-skip spies, and shadow fault isolation."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from src.serving.app import create_app
from src.serving.engine import FraudScoringEngine
from src.serving.schemas import ScoreRequest

from tests.test_serving_engine import _bootstrap_test_engine


@pytest.fixture(scope="module")
def module_engine_and_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[FraudScoringEngine, Path]:
    base_dir = tmp_path_factory.mktemp("serving_resilience")
    engine = _bootstrap_test_engine(base_dir)
    return engine, base_dir


def test_single_dict_encoder_matches_batch_polars_encoder_bit_for_bit(
    module_engine_and_dir: tuple[FraudScoringEngine, Path],
) -> None:
    engine, base_dir = module_engine_and_dir
    test_df = pl.read_parquet(base_dir / "features" / "test.parquet").head(40)

    batch_matrix = engine.champion.encoder.transform(test_df)
    for idx, row_dict in enumerate(test_df.iter_rows(named=True)):
        single_vec = engine.champion.encoder.transform_single_dict(row_dict)
        assert single_vec.dtype == np.float32
        assert single_vec.shape == (1, batch_matrix.shape[1])
        np.testing.assert_array_equal(single_vec[0], batch_matrix[idx])


def test_auto_approve_physically_never_calls_treeshap_backend(
    module_engine_and_dir: tuple[FraudScoringEngine, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _ = module_engine_and_dir

    def _forbidden_shap(*_args: Any, **_kwargs: Any) -> Any:
        msg = "TreeSHAP C++ backend must never be called on AUTO_APPROVE decisions"
        raise AssertionError(msg)

    monkeypatch.setattr(engine.explainer._explainer, "shap_values", _forbidden_shap)

    low_req = ScoreRequest(
        TransactionID=801_001,
        TransactionDT=400_000,
        TransactionAmt=12.00,
        ProductCD="W",
        card1=10_010,
        P_emaildomain="gmail.com",
    )
    orig_route = engine.decision_bundle.router.route_single
    monkeypatch.setattr(
        engine.decision_bundle.router,
        "route_single",
        lambda *, fraud_prob, tx_amount: orig_route(fraud_prob=0.0005, tx_amount=tx_amount),
    )

    resp, _ = engine.score_champion(low_req)
    assert resp.decision == "AUTO_APPROVE"
    assert resp.shap_explained is False
    assert resp.reason_codes == ()


def test_fastapi_score_succeeds_when_challenger_or_sqlite_shadow_fails(
    module_engine_and_dir: tuple[FraudScoringEngine, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _ = module_engine_and_dir

    def _crashing_shadow_store(_record: Any) -> None:
        raise sqlite3.OperationalError("simulated disk-full shadow write failure")

    monkeypatch.setattr(engine.shadow_store, "log_record", _crashing_shadow_store)

    api = create_app(engine=engine)
    with TestClient(api) as client:
        resp = client.post(
            "/score",
            json={
                "TransactionID": 990_001,
                "TransactionDT": 700_000,
                "TransactionAmt": 55.00,
                "ProductCD": "W",
                "card1": 10_222,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["transaction_id"] == 990_001
        assert body["decision"] in ("AUTO_APPROVE", "TRIAGE", "AUTO_BLOCK")
