"""Pareto frontier analyzer sweeping manual review capacity and conformal alpha levels."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.config import CostMatrixConfig
from src.decision.conformal import ConformalFraudPredictor
from src.decision.costs import evaluate_realized_dollars
from src.decision.triage import CapacityConformalTriageRouter


class CapacityFrontierPoint(BaseModel):
    """Expected and realized financial performance at a specific daily review capacity cap."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_review_rate: float
    actual_review_rate: float
    effective_hurdle_usd: float
    expected_loss_per_100k_tx_usd: float
    realized_loss_per_100k_tx_usd: float
    fraud_dollar_capture_rate: float
    false_decline_rate: float


def sweep_review_capacity_frontier(
    *,
    fraud_probs: np.ndarray,
    tx_amounts: np.ndarray,
    y_true: np.ndarray,
    conformal: ConformalFraudPredictor,
    costs: CostMatrixConfig,
    review_rates: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05),
) -> tuple[CapacityFrontierPoint, ...]:
    """Evaluate expected and realized dollar loss across a grid of analyst capacity caps."""
    probs = np.asarray(fraud_probs, dtype=np.float32).reshape(-1)
    amounts = np.asarray(tx_amounts, dtype=np.float32).reshape(-1)
    targets = np.asarray(y_true, dtype=np.int32).reshape(-1)

    if len(probs) == 0 or len(probs) != len(amounts) or len(probs) != len(targets):
        msg = "fraud_probs, tx_amounts, and y_true must be non-empty arrays of identical length"
        raise ValueError(msg)

    router = CapacityConformalTriageRouter(
        conformal=conformal,
        costs=costs,
        max_review_rate=0.02,
    )

    scale_100k = 100_000.0 / float(len(probs))
    points: list[CapacityFrontierPoint] = []
    for cap in review_rates:
        batch = router.route_batch(probs, amounts, max_review_rate_override=cap)
        ledger = evaluate_realized_dollars(batch.action_codes, targets, amounts, costs)
        expected_100k = float(np.sum(batch.expected_loss_chosen, dtype=np.float64)) * scale_100k
        points.append(
            CapacityFrontierPoint(
                max_review_rate=float(cap),
                actual_review_rate=ledger.triage_rate,
                effective_hurdle_usd=batch.effective_hurdle_usd,
                expected_loss_per_100k_tx_usd=expected_100k,
                realized_loss_per_100k_tx_usd=ledger.loss_per_100k_tx_usd,
                fraud_dollar_capture_rate=ledger.fraud_dollar_capture_rate,
                false_decline_rate=ledger.false_decline_rate,
            )
        )
    return tuple(points)
