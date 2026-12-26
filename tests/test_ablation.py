"""Unit tests for the 4-system ablation benchmark and dollar savings progression."""

from __future__ import annotations

import numpy as np
import pytest
from src.config import CostMatrixConfig
from src.decision.ablation import render_ablation_markdown_table, run_ablation_benchmark
from src.decision.conformal import ConformalFraudPredictor
from src.decision.triage import CapacityConformalTriageRouter


def test_ablation_progression_reduces_dollar_loss_under_capacity_cap() -> None:
    rng = np.random.default_rng(42)
    n = 6_000
    amounts = np.exp(rng.normal(4.3, 0.85, size=n)).astype(np.float32)

    true_logits = rng.normal(-3.3, 1.45, size=n)
    true_probs = (1.0 / (1.0 + np.exp(-true_logits))).astype(np.float32)
    y_true = rng.binomial(1, true_probs).astype(np.int32)

    # Calibration stream for conformal predictor
    cal_logits = rng.normal(-3.3, 1.45, size=4_000)
    cal_probs = (1.0 / (1.0 + np.exp(-cal_logits))).astype(np.float32)
    cal_y = rng.binomial(1, cal_probs).astype(np.int32)

    # Noisy heuristic & upward-shifted raw LightGBM probabilities
    heur_logits = 0.55 * true_logits - 1.5 + rng.normal(0.0, 0.8, size=n)
    heur_probs = (1.0 / (1.0 + np.exp(-heur_logits))).astype(np.float32)
    raw_probs = (1.0 / (1.0 + np.exp(-(true_logits + np.log(3.5))))).astype(np.float32)

    costs = CostMatrixConfig()
    conformal = ConformalFraudPredictor(alpha=0.05, strategy="mondrian", n_jobs=6).fit(
        cal_probs, cal_y
    )
    router = CapacityConformalTriageRouter(
        conformal=conformal,
        costs=costs,
        max_review_rate=0.02,
    )

    rows = run_ablation_benchmark(
        y_true=y_true,
        tx_amounts=amounts,
        heuristic_probs=heur_probs,
        raw_lgbm_probs=raw_probs,
        calibrated_lgbm_probs=true_probs,
        router=router,
        costs=costs,
        split_name="test",
    )

    assert len(rows) == 4
    by_id = {r.system_id: r for r in rows}

    assert by_id["heuristic_050"].manual_review_rate == pytest.approx(0.0)
    assert by_id["uncalibrated_lgbm_050"].manual_review_rate == pytest.approx(0.0)
    assert by_id["calibrated_cost_cutoff"].manual_review_rate == pytest.approx(0.0)
    assert 0.0 < by_id["calibrated_conformal_triage"].manual_review_rate <= 0.02

    # Cost-sensitive calibrated cutoff beats static 0.50 cutoffs, and conformal triage beats all!
    assert (
        by_id["calibrated_cost_cutoff"].loss_per_100k_tx_usd
        < by_id["heuristic_050"].loss_per_100k_tx_usd
    )
    assert (
        by_id["calibrated_conformal_triage"].loss_per_100k_tx_usd
        < by_id["calibrated_cost_cutoff"].loss_per_100k_tx_usd
    )
    assert by_id["calibrated_conformal_triage"].net_savings_vs_heuristic_per_100k_usd > 0.0

    md_table = render_ablation_markdown_table(rows)
    assert "(d) Full Calibrated + Conformal Triage Engine" in md_table
