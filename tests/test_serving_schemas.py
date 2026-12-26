"""Unit tests for Pydantic v2 FastAPI serving contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from src.serving.schemas import ExpectedLossBreakdown, ReasonCode, ScoreRequest, ScoreResponse


def test_score_request_validates_positive_amount_and_defaults() -> None:
    req = ScoreRequest(TransactionID=1001, TransactionAmt=149.99)
    assert req.ProductCD == "W"
    assert req.behavioral_context == {}

    with pytest.raises(ValidationError):
        ScoreRequest(TransactionID=1002, TransactionAmt=0.0)


def test_score_response_forbids_shap_on_auto_approve() -> None:
    breakdown = ExpectedLossBreakdown(
        approve_usd=0.80,
        triage_usd=2.55,
        block_usd=9.90,
        triage_benefit_usd=-1.75,
    )
    valid = ScoreResponse(
        transaction_id=1001,
        decision="AUTO_APPROVE",
        fraud_prob=0.012,
        conformal_set="{Legit}",
        expected_loss_usd=0.80,
        loss_breakdown=breakdown,
        latency_ms=1.2,
        shap_explained=False,
        reason_codes=(),
    )
    assert valid.reason_codes == ()

    with pytest.raises(ValidationError, match="AUTO_APPROVE"):
        ScoreResponse(
            transaction_id=1001,
            decision="AUTO_APPROVE",
            fraud_prob=0.012,
            conformal_set="{Legit}",
            expected_loss_usd=0.80,
            loss_breakdown=breakdown,
            latency_ms=1.2,
            shap_explained=True,
            reason_codes=(
                ReasonCode(
                    rank=1,
                    feature="C1",
                    feature_value=1.0,
                    shap_log_odds=0.2,
                    description="Elevated network linkage signal",
                ),
            ),
        )
