"""Mathematical property and edge-case invariance tests for conformal dollar triage."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from src.config import CostMatrixConfig
from src.decision.conformal import ConformalFraudPredictor
from src.decision.costs import compute_expected_loss_table
from src.decision.frontier import sweep_review_capacity_frontier
from src.decision.triage import CapacityConformalTriageRouter


def _synthetic_calibrated_dataset(
    n_rows: int = 5_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    amounts = np.exp(rng.normal(4.4, 0.9, size=n_rows)).astype(np.float32)
    logits = rng.normal(-3.2, 1.5, size=n_rows)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    y = rng.binomial(1, probs).astype(np.int32)
    return probs, amounts, y


def test_zero_capacity_router_is_identical_to_binary_cost_sensitive_cutoff() -> None:
    cal_p, _, cal_y = _synthetic_calibrated_dataset(n_rows=3_000, seed=1)
    eval_p, eval_amt, _ = _synthetic_calibrated_dataset(n_rows=3_000, seed=2)

    costs = CostMatrixConfig()
    conformal = ConformalFraudPredictor(alpha=0.05, strategy="mondrian", n_jobs=6).fit(cal_p, cal_y)
    router = CapacityConformalTriageRouter(conformal=conformal, costs=costs, max_review_rate=0.0)

    triage_out = router.route_batch(eval_p, eval_amt)
    binary_cost_actions = compute_expected_loss_table(
        eval_p, eval_amt, costs
    ).best_automated_actions()

    assert triage_out.triage_rate == pytest.approx(0.0)
    np.testing.assert_array_equal(triage_out.action_codes, binary_cost_actions)


def test_expected_dollar_loss_decreases_monotonically_with_review_capacity() -> None:
    cal_p, _, cal_y = _synthetic_calibrated_dataset(n_rows=4_000, seed=10)
    eval_p, eval_amt, eval_y = _synthetic_calibrated_dataset(n_rows=4_000, seed=20)

    costs = CostMatrixConfig()
    conformal = ConformalFraudPredictor(alpha=0.05, strategy="mondrian", n_jobs=6).fit(cal_p, cal_y)
    rates = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)
    frontier = sweep_review_capacity_frontier(
        fraud_probs=eval_p,
        tx_amounts=eval_amt,
        y_true=eval_y,
        conformal=conformal,
        costs=costs,
        review_rates=rates,
    )

    assert len(frontier) == len(rates)
    for pt in frontier:
        assert pt.actual_review_rate <= pt.max_review_rate + 1e-9

    # Expected dollar loss must be strictly non-increasing as capacity expands.
    for prev_pt, next_pt in itertools.pairwise(frontier):
        assert next_pt.expected_loss_per_100k_tx_usd <= prev_pt.expected_loss_per_100k_tx_usd + 1e-3


def test_capacity_cap_holds_under_100_percent_ambiguous_traffic_spike() -> None:
    cal_p, _, cal_y = _synthetic_calibrated_dataset(n_rows=3_000, seed=5)
    conformal = ConformalFraudPredictor(alpha=0.05, strategy="mondrian", n_jobs=6).fit(cal_p, cal_y)
    router = CapacityConformalTriageRouter(
        conformal=conformal,
        costs=CostMatrixConfig(),
        max_review_rate=0.02,
    )

    mid_p = 0.5 * (conformal.fraud_inclusion_threshold + conformal.legit_exclusion_threshold)
    spike_probs = np.full(1_237, mid_p, dtype=np.float32)
    spike_amounts = np.full(1_237, 950.0, dtype=np.float32)

    res = router.route_batch(spike_probs, spike_amounts)
    # floor(0.02 * 1237) = 24 slots -> 24 / 1237 = 0.0194017... <= 0.02
    assert int(np.sum(res.action_codes == 1)) == 24
    assert res.triage_rate <= 0.02


def test_conformal_coverage_and_ambiguity_widen_monotonically_as_alpha_tightens() -> None:
    cal_p, _, cal_y = _synthetic_calibrated_dataset(n_rows=6_000, seed=31)
    eval_p, _, eval_y = _synthetic_calibrated_dataset(n_rows=6_000, seed=32)

    alphas = (0.20, 0.10, 0.05, 0.02)
    coverages: list[float] = []
    ambiguous_rates: list[float] = []

    for alpha in alphas:
        pred = ConformalFraudPredictor(alpha=alpha, strategy="mondrian", n_jobs=6).fit(cal_p, cal_y)
        cov = pred.evaluate_coverage(eval_p, eval_y)
        coverages.append(cov.marginal_coverage)
        ambiguous_rates.append(cov.ambiguous_set_rate)

    for prev_cov, next_cov in itertools.pairwise(coverages):
        assert next_cov >= prev_cov - 1e-6
    for prev_amb, next_amb in itertools.pairwise(ambiguous_rates):
        assert next_amb >= prev_amb - 1e-6
