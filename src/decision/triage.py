"""Capacity-capped 3-way conformal triage router (AUTO_APPROVE / TRIAGE / AUTO_BLOCK)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.config import CostMatrixConfig, DecisionLabel
from src.decision.conformal import (
    CODE_TO_SET_LABEL,
    SET_CODE_AMBIGUOUS,
    ConformalFraudPredictor,
    ConformalSetLabel,
)
from src.decision.costs import (
    ACTION_APPROVE,
    ACTION_BLOCK,
    ACTION_TRIAGE,
    CODE_TO_DECISION,
    compute_expected_loss_table,
)


class SingleDecisionResult(BaseModel):
    """Typed single-transaction routing payload for online API scoring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: DecisionLabel
    action_code: int
    fraud_prob: float
    conformal_set: ConformalSetLabel
    expected_loss_approve_usd: float
    expected_loss_triage_usd: float
    expected_loss_block_usd: float
    expected_loss_chosen_usd: float
    triage_dollar_benefit_usd: float


@dataclass(frozen=True)
class BatchTriageResult:
    """Vectorized batch routing outputs for evaluation, auditing, and dashboards."""

    action_codes: np.ndarray
    conformal_set_codes: np.ndarray
    expected_loss_approve: np.ndarray
    expected_loss_triage: np.ndarray
    expected_loss_block: np.ndarray
    expected_loss_chosen: np.ndarray
    triage_dollar_benefit: np.ndarray
    effective_hurdle_usd: float

    @property
    def triage_rate(self) -> float:
        if len(self.action_codes) == 0:
            return 0.0
        return float(np.mean(self.action_codes == ACTION_TRIAGE))


@dataclass
class CapacityConformalTriageRouter:
    """Routes payments across AUTO_APPROVE, TRIAGE, and AUTO_BLOCK under a review cap.

    - Singleton conformal predictions ('{Legit}' or '{Fraud}') and negative-ROI small-ticket
      rows route directly to the minimum expected dollar-loss automated action.
    - Ambiguous conformal predictions ('{Legit, Fraud}') with positive expected triage
      dollar benefit compete for the <= max_daily_review_rate (default 2.0%) TRIAGE queue,
      prioritized by highest expected dollars saved per analyst review slot.
    - Overflow ambiguous rows when the queue is full fall back to minimum expected loss.
    """

    conformal: ConformalFraudPredictor
    costs: CostMatrixConfig
    max_review_rate: float = 0.02
    online_triage_hurdle_usd_: float = field(default=0.0, init=False)
    _policy_tuned: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 <= self.max_review_rate <= 1.0):
            msg = f"max_review_rate must be in [0.0, 1.0], got {self.max_review_rate}"
            raise ValueError(msg)

    def fit_policy(
        self,
        policy_probs: np.ndarray,
        policy_amounts: np.ndarray,
    ) -> CapacityConformalTriageRouter:
        """Calibrate stateless online triage benefit hurdle on the held-out Policy split."""
        batch_res = self.route_batch(policy_probs, policy_amounts)
        self.online_triage_hurdle_usd_ = float(max(0.0, batch_res.effective_hurdle_usd))
        self._policy_tuned = True
        return self

    def route_batch(
        self,
        fraud_probs: np.ndarray,
        tx_amounts: np.ndarray,
        *,
        max_review_rate_override: float | None = None,
    ) -> BatchTriageResult:
        """Route a batch of transactions enforcing exact <= cap_rate manual review load."""
        probs = np.asarray(fraud_probs, dtype=np.float32).reshape(-1)
        amounts = np.asarray(tx_amounts, dtype=np.float32).reshape(-1)
        n_tx = len(probs)
        if n_tx != len(amounts):
            msg = f"fraud_probs ({n_tx}) and tx_amounts ({len(amounts)}) length mismatch"
            raise ValueError(msg)
        if n_tx == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float32)
            return BatchTriageResult(
                action_codes=empty_i,
                conformal_set_codes=empty_i,
                expected_loss_approve=empty_f,
                expected_loss_triage=empty_f,
                expected_loss_block=empty_f,
                expected_loss_chosen=empty_f,
                triage_dollar_benefit=empty_f,
                effective_hurdle_usd=0.0,
            )

        cap_rate = (
            self.max_review_rate
            if max_review_rate_override is None
            else float(max_review_rate_override)
        )
        if not (0.0 <= cap_rate <= 1.0):
            msg = f"cap_rate must be in [0.0, 1.0], got {cap_rate}"
            raise ValueError(msg)

        set_codes = self.conformal.predict_set_codes(probs)
        loss_table = compute_expected_loss_table(probs, amounts, self.costs)
        actions = loss_table.best_automated_actions()
        benefit = loss_table.triage_dollar_benefit()

        max_slots = math.floor(cap_rate * float(n_tx))
        eligible_mask = (set_codes == SET_CODE_AMBIGUOUS) & (benefit > 0.0)
        eligible_indices = np.flatnonzero(eligible_mask)

        effective_hurdle = 0.0
        if max_slots > 0 and len(eligible_indices) > 0:
            if len(eligible_indices) <= max_slots:
                actions[eligible_indices] = ACTION_TRIAGE
                effective_hurdle = 0.0
            else:
                # Rank eligible candidates by descending expected dollar savings, tie-breaking
                # deterministically by expected fraud dollars at stake (p_hat * tx_amount).
                eligible_benefits = benefit[eligible_indices].astype(np.float64)
                dollars_at_stake = probs[eligible_indices].astype(np.float64) * amounts[
                    eligible_indices
                ].astype(np.float64)
                order = np.lexsort((-dollars_at_stake, -eligible_benefits))
                chosen_indices = eligible_indices[order[:max_slots]]
                actions[chosen_indices] = ACTION_TRIAGE
                effective_hurdle = float(benefit[chosen_indices[-1]])
        elif max_slots == 0:
            effective_hurdle = float("inf")

        chosen_loss = loss_table.expected_loss_for_actions(actions)
        return BatchTriageResult(
            action_codes=actions,
            conformal_set_codes=set_codes,
            expected_loss_approve=loss_table.approve_loss,
            expected_loss_triage=loss_table.triage_loss,
            expected_loss_block=loss_table.block_loss,
            expected_loss_chosen=chosen_loss,
            triage_dollar_benefit=benefit,
            effective_hurdle_usd=effective_hurdle,
        )

    def route_single(
        self,
        fraud_prob: float,
        tx_amount: float,
    ) -> SingleDecisionResult:
        """Stateless single-transaction routing for low-latency online API scoring."""
        p_arr = np.array([fraud_prob], dtype=np.float32)
        a_arr = np.array([tx_amount], dtype=np.float32)

        set_code = int(self.conformal.predict_set_codes(p_arr)[0])
        set_label = CODE_TO_SET_LABEL[set_code]
        loss_table = compute_expected_loss_table(p_arr, a_arr, self.costs)

        l_app = float(loss_table.approve_loss[0])
        l_tri = float(loss_table.triage_loss[0])
        l_blk = float(loss_table.block_loss[0])
        benefit = float(loss_table.triage_dollar_benefit()[0])

        hurdle = max(0.0, self.online_triage_hurdle_usd_)
        if (
            self.max_review_rate > 0.0
            and set_code == SET_CODE_AMBIGUOUS
            and benefit > 0.0
            and benefit >= hurdle
        ):
            action_code = ACTION_TRIAGE
            chosen_loss = l_tri
        elif l_app <= l_blk:
            action_code = ACTION_APPROVE
            chosen_loss = l_app
        else:
            action_code = ACTION_BLOCK
            chosen_loss = l_blk

        return SingleDecisionResult(
            decision=CODE_TO_DECISION[action_code],
            action_code=action_code,
            fraud_prob=float(p_arr[0]),
            conformal_set=set_label,
            expected_loss_approve_usd=l_app,
            expected_loss_triage_usd=l_tri,
            expected_loss_block_usd=l_blk,
            expected_loss_chosen_usd=chosen_loss,
            triage_dollar_benefit_usd=benefit,
        )
