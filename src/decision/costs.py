"""Asymmetric expected dollar-loss matrix and ex-post realized financial loss ledger."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.config import CostMatrixConfig, DecisionLabel

ACTION_APPROVE: int = 0
ACTION_TRIAGE: int = 1
ACTION_BLOCK: int = 2

CODE_TO_DECISION: dict[int, DecisionLabel] = {
    ACTION_APPROVE: "AUTO_APPROVE",
    ACTION_TRIAGE: "TRIAGE",
    ACTION_BLOCK: "AUTO_BLOCK",
}
DECISION_TO_CODE: dict[DecisionLabel, int] = {
    label: code for code, label in CODE_TO_DECISION.items()
}


@dataclass(frozen=True)
class ExpectedLossTable:
    """Per-transaction expected dollar losses across AUTO_APPROVE, TRIAGE, and AUTO_BLOCK."""

    approve_loss: np.ndarray
    triage_loss: np.ndarray
    block_loss: np.ndarray

    def best_automated_actions(self) -> np.ndarray:
        """Return Int32 automated action codes (0=AUTO_APPROVE, 2=AUTO_BLOCK) minimizing loss."""
        return np.where(
            self.approve_loss <= self.block_loss,
            ACTION_APPROVE,
            ACTION_BLOCK,
        ).astype(np.int32)

    def best_automated_loss(self) -> np.ndarray:
        """Return Float32 minimum expected dollar loss among automated actions."""
        return np.minimum(self.approve_loss, self.block_loss).astype(np.float32)

    def triage_dollar_benefit(self) -> np.ndarray:
        """Expected dollars saved by routing to TRIAGE vs. the best automated action."""
        return (self.best_automated_loss() - self.triage_loss).astype(np.float32)

    def expected_loss_for_actions(self, action_codes: np.ndarray) -> np.ndarray:
        """Lookup expected loss corresponding to each chosen action code (0, 1, or 2)."""
        stacked = np.column_stack([self.approve_loss, self.triage_loss, self.block_loss])
        codes = np.asarray(action_codes, dtype=np.int32).reshape(-1)
        row_idx = np.arange(len(codes))
        return np.ascontiguousarray(stacked[row_idx, codes], dtype=np.float32)


class DollarLedgerSummary(BaseModel):
    """Realized out-of-sample financial & operational KPI summary across a decision batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_count: int
    gross_volume_usd: float
    gross_unprotected_fraud_loss_usd: float
    chargeback_loss_usd: float
    false_decline_margin_loss_usd: float
    review_ops_cost_usd: float
    triage_residual_fraud_loss_usd: float
    total_realized_loss_usd: float
    loss_per_100k_tx_usd: float
    approve_rate: float
    triage_rate: float
    block_rate: float
    false_decline_rate: float
    fraud_dollar_capture_rate: float


def binary_cost_cutoff_probs(
    tx_amounts: np.ndarray,
    costs: CostMatrixConfig,
) -> np.ndarray:
    """Analytical Bayes break-even probability p*(A) where E[Loss(Approve)] == E[Loss(Block)]."""
    amt = np.asarray(tx_amounts, dtype=np.float64).reshape(-1)
    if np.any(amt <= 0.0):
        msg = "Transaction amounts must be strictly positive"
        raise ValueError(msg)
    numerator = costs.margin_rate * amt
    denominator = (1.0 + costs.margin_rate) * amt + costs.chargeback_fee_usd
    return np.ascontiguousarray(numerator / denominator, dtype=np.float32)


def compute_expected_loss_table(
    fraud_probs: np.ndarray,
    tx_amounts: np.ndarray,
    costs: CostMatrixConfig,
) -> ExpectedLossTable:
    """Compute vectorized expected dollar losses for Approve, Triage, and Block."""
    probs = np.clip(np.asarray(fraud_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    amt = np.asarray(tx_amounts, dtype=np.float64).reshape(-1)
    if len(probs) != len(amt):
        msg = f"fraud_probs ({len(probs)}) and tx_amounts ({len(amt)}) length mismatch"
        raise ValueError(msg)
    if len(amt) > 0 and np.any(amt <= 0.0):
        msg = "Transaction amounts must be strictly positive"
        raise ValueError(msg)

    loss_approve = probs * (amt + costs.chargeback_fee_usd)
    loss_triage = costs.review_unit_cost_usd + (probs * costs.residual_fraud_rate * amt)
    loss_block = (1.0 - probs) * (costs.margin_rate * amt)

    return ExpectedLossTable(
        approve_loss=np.ascontiguousarray(loss_approve, dtype=np.float32),
        triage_loss=np.ascontiguousarray(loss_triage, dtype=np.float32),
        block_loss=np.ascontiguousarray(loss_block, dtype=np.float32),
    )


def evaluate_realized_dollars(
    action_codes: np.ndarray,
    y_true: np.ndarray,
    tx_amounts: np.ndarray,
    costs: CostMatrixConfig,
) -> DollarLedgerSummary:
    """Compute exact ex-post realized dollar losses and operational rates against ground truth."""
    actions = np.asarray(action_codes, dtype=np.int32).reshape(-1)
    targets = np.asarray(y_true, dtype=np.int32).reshape(-1)
    amt = np.asarray(tx_amounts, dtype=np.float64).reshape(-1)

    n_tx = len(actions)
    if n_tx == 0 or len(targets) != n_tx or len(amt) != n_tx:
        msg = "action_codes, y_true, and tx_amounts must be non-empty arrays of identical length"
        raise ValueError(msg)
    if not set(np.unique(actions).tolist()).issubset({ACTION_APPROVE, ACTION_TRIAGE, ACTION_BLOCK}):
        msg = f"Invalid action codes encountered: {sorted(set(np.unique(actions).tolist()))}"
        raise ValueError(msg)

    is_fraud = targets == 1
    is_legit = targets == 0
    approved = actions == ACTION_APPROVE
    triaged = actions == ACTION_TRIAGE
    blocked = actions == ACTION_BLOCK

    gross_volume = float(np.sum(amt))
    gross_fraud_principal = float(np.sum(amt[is_fraud]))
    unprotected_fraud_loss = float(np.sum(amt[is_fraud] + costs.chargeback_fee_usd))

    # 1. Approved fraud -> full principal + chargeback fee lost.
    missed_fraud = approved & is_fraud
    chargeback_loss = float(np.sum(amt[missed_fraud] + costs.chargeback_fee_usd))

    # 2. Blocked legit -> lost merchant margin on falsely declined legitimate volume.
    false_declines = blocked & is_legit
    false_decline_loss = float(np.sum(costs.margin_rate * amt[false_declines]))

    # 3. Triage -> unit review cost on all triaged rows + residual fraud slip-through on fraud rows.
    review_ops_cost = float(np.sum(triaged)) * float(costs.review_unit_cost_usd)
    triaged_fraud = triaged & is_fraud
    triage_residual_loss = float(np.sum(costs.residual_fraud_rate * amt[triaged_fraud]))

    total_loss = chargeback_loss + false_decline_loss + review_ops_cost + triage_residual_loss
    loss_per_100k = total_loss * (100_000.0 / float(n_tx))

    legit_count = int(np.sum(is_legit))
    false_decline_rate = (
        float(np.sum(false_declines)) / float(legit_count) if legit_count > 0 else 0.0
    )

    captured_fraud_principal = float(np.sum(amt[blocked & is_fraud])) + float(
        np.sum((1.0 - costs.residual_fraud_rate) * amt[triaged_fraud])
    )
    fraud_capture_rate = (
        captured_fraud_principal / gross_fraud_principal if gross_fraud_principal > 0.0 else 1.0
    )

    return DollarLedgerSummary(
        transaction_count=n_tx,
        gross_volume_usd=gross_volume,
        gross_unprotected_fraud_loss_usd=unprotected_fraud_loss,
        chargeback_loss_usd=chargeback_loss,
        false_decline_margin_loss_usd=false_decline_loss,
        review_ops_cost_usd=review_ops_cost,
        triage_residual_fraud_loss_usd=triage_residual_loss,
        total_realized_loss_usd=total_loss,
        loss_per_100k_tx_usd=loss_per_100k,
        approve_rate=float(np.mean(approved)),
        triage_rate=float(np.mean(triaged)),
        block_rate=float(np.mean(blocked)),
        false_decline_rate=false_decline_rate,
        fraud_dollar_capture_rate=fraud_capture_rate,
    )
