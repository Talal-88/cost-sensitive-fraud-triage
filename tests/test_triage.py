"""Unit tests for the capacity-capped 3-way conformal triage router."""

from __future__ import annotations

import numpy as np
import pytest
from src.config import CostMatrixConfig
from src.decision.conformal import ConformalFraudPredictor
from src.decision.costs import ACTION_APPROVE, ACTION_BLOCK, ACTION_TRIAGE
from src.decision.triage import CapacityConformalTriageRouter


def _build_fitted_conformal(seed: int = 42) -> ConformalFraudPredictor:
    rng = np.random.default_rng(seed)
    logits = rng.normal(loc=-3.2, scale=1.6, size=4_000)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    y = rng.binomial(1, probs).astype(np.int32)
    return ConformalFraudPredictor(alpha=0.05, strategy="mondrian", n_jobs=6).fit(probs, y)


def test_capacity_cap_prioritizes_highest_dollar_value_ambiguous_transactions() -> None:
    conformal = _build_fitted_conformal()
    costs = CostMatrixConfig()
    router = CapacityConformalTriageRouter(
        conformal=conformal,
        costs=costs,
        max_review_rate=0.02,
    )

    # Create 200 rows -> max_slots = floor(0.02 * 200) = 4 slots.
    # Inject 20 ambiguous mid-probability rows with varying dollar tickets ($15 to $1,500).
    probs = np.full(200, 0.002, dtype=np.float32)
    amounts = np.full(200, 40.0, dtype=np.float32)

    mid_p = 0.5 * (conformal.fraud_inclusion_threshold + conformal.legit_exclusion_threshold)
    ambig_indices = np.arange(10, 30)
    probs[ambig_indices] = np.float32(mid_p)
    amounts[ambig_indices] = np.linspace(15.0, 1500.0, len(ambig_indices), dtype=np.float32)

    # Also add 2 blatant fraud rows at p=0.98 -> should AUTO_BLOCK, not consume TRIAGE slots!
    probs[198:] = 0.98
    amounts[198:] = 800.0

    res = router.route_batch(probs, amounts)
    triaged_idx = np.flatnonzero(res.action_codes == ACTION_TRIAGE)

    assert len(triaged_idx) == 4
    assert res.triage_rate == pytest.approx(0.02)
    # The 4 largest ambiguous tickets (indices 26, 27, 28, 29) must win the 4 triage slots!
    assert sorted(triaged_idx.tolist()) == [26, 27, 28, 29]
    assert res.action_codes[0] == ACTION_APPROVE
    assert res.action_codes[198] == ACTION_BLOCK
    assert res.action_codes[199] == ACTION_BLOCK


def test_online_single_routing_respects_policy_tuned_hurdle() -> None:
    conformal = _build_fitted_conformal()
    costs = CostMatrixConfig()
    router = CapacityConformalTriageRouter(
        conformal=conformal,
        costs=costs,
        max_review_rate=0.02,
    )

    rng = np.random.default_rng(7)
    policy_probs = np.clip(rng.beta(0.45, 7.0, size=3_000), 1e-4, 0.999).astype(np.float32)
    policy_amts = np.exp(rng.normal(4.2, 0.8, size=3_000)).astype(np.float32)
    router.fit_policy(policy_probs, policy_amts)

    low_res = router.route_single(fraud_prob=0.001, tx_amount=45.0)
    assert low_res.decision == "AUTO_APPROVE"
    assert low_res.conformal_set == "{Legit}"

    high_res = router.route_single(fraud_prob=0.99, tx_amount=300.0)
    assert high_res.decision == "AUTO_BLOCK"
    assert high_res.conformal_set == "{Fraud}"

    mid_p = 0.5 * (conformal.fraud_inclusion_threshold + conformal.legit_exclusion_threshold)
    big_ambig = router.route_single(fraud_prob=mid_p, tx_amount=2500.0)
    assert big_ambig.conformal_set == "{Legit, Fraud}"
    assert big_ambig.decision == "TRIAGE"
