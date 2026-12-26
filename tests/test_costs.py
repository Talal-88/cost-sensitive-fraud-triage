"""Unit tests for asymmetric expected dollar-loss math and ex-post realized ledger."""

from __future__ import annotations

import numpy as np
import pytest
from src.config import CostMatrixConfig
from src.decision.costs import (
    ACTION_APPROVE,
    ACTION_BLOCK,
    ACTION_TRIAGE,
    binary_cost_cutoff_probs,
    compute_expected_loss_table,
    evaluate_realized_dollars,
)


def test_expected_loss_table_and_analytical_cutoff_agree_identically() -> None:
    costs = CostMatrixConfig(
        chargeback_fee_usd=15.0,
        margin_rate=0.10,
        review_unit_cost_usd=2.50,
        residual_fraud_rate=0.05,
    )
    amounts = np.array([10.0, 100.0, 500.0, 500.0], dtype=np.float32)
    cutoffs = binary_cost_cutoff_probs(amounts, costs)

    # Probe slightly below and slightly above analytical break-even cutoff.
    probs = np.array(
        [cutoffs[0] - 0.005, cutoffs[1] + 0.01, 0.18, 0.96],
        dtype=np.float32,
    )
    table = compute_expected_loss_table(probs, amounts, costs)

    auto_actions = table.best_automated_actions()
    assert auto_actions[0] == ACTION_APPROVE
    assert auto_actions[1] == ACTION_BLOCK

    # On $500 at p=0.18: Approve=$92.70, Block=$41.00, Triage=$7.00 -> benefit = +$34.00
    assert table.approve_loss[2] == pytest.approx(92.70, rel=1e-4)
    assert table.block_loss[2] == pytest.approx(41.00, rel=1e-4)
    assert table.triage_loss[2] == pytest.approx(7.00, rel=1e-4)
    assert table.triage_dollar_benefit()[2] == pytest.approx(34.00, rel=1e-4)

    # On $500 at p=0.96: Block loss ($2.00) < Triage loss ($26.50) -> benefit is negative!
    assert table.triage_dollar_benefit()[3] < 0.0


def test_realized_dollar_ledger_matches_exact_conditional_expectation_components() -> None:
    costs = CostMatrixConfig(
        chargeback_fee_usd=15.0,
        margin_rate=0.10,
        review_unit_cost_usd=2.50,
        residual_fraud_rate=0.05,
    )
    # 4 transactions:
    # 0: Approve Legit ($100) -> $0 loss
    # 1: Approve Fraud ($100) -> $115 chargeback loss
    # 2: Block Legit   ($200) -> $20 false-decline margin loss
    # 3: Triage Fraud  ($300) -> $2.50 review + $15.00 residual fraud = $17.50
    actions = np.array(
        [ACTION_APPROVE, ACTION_APPROVE, ACTION_BLOCK, ACTION_TRIAGE],
        dtype=np.int32,
    )
    y_true = np.array([0, 1, 0, 1], dtype=np.int32)
    amounts = np.array([100.0, 100.0, 200.0, 300.0], dtype=np.float32)

    ledger = evaluate_realized_dollars(actions, y_true, amounts, costs)
    assert ledger.chargeback_loss_usd == pytest.approx(115.0)
    assert ledger.false_decline_margin_loss_usd == pytest.approx(20.0)
    assert ledger.review_ops_cost_usd == pytest.approx(2.50)
    assert ledger.triage_residual_fraud_loss_usd == pytest.approx(15.0)
    assert ledger.total_realized_loss_usd == pytest.approx(152.50)
    assert ledger.loss_per_100k_tx_usd == pytest.approx(152.50 * 25_000.0)
    assert ledger.triage_rate == pytest.approx(0.25)
    assert ledger.false_decline_rate == pytest.approx(0.50)
