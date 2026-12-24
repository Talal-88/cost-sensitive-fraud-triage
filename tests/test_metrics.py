"""Unit tests for PR-AUC, Brier Score, Expected Calibration Error, and reliability bins."""

from __future__ import annotations

import numpy as np
import pytest
from src.models.metrics import compute_reliability_bins, evaluate_probabilistic_predictions


def test_ece_is_near_zero_on_well_calibrated_predictions_and_large_when_inflated() -> None:
    rng = np.random.default_rng(42)
    true_probs = rng.beta(a=0.6, b=8.0, size=6_000)
    y_true = rng.binomial(1, true_probs).astype(np.int32)

    well_cal = evaluate_probabilistic_predictions(
        y_true,
        true_probs,
        model_name="oracle",
        split_name="test",
        n_bins=10,
    )
    inflated_probs = np.clip(true_probs * 3.0 + 0.15, 0.0, 0.99)
    bad_cal = evaluate_probabilistic_predictions(
        y_true,
        inflated_probs,
        model_name="inflated",
        split_name="test",
        n_bins=10,
    )

    assert well_cal.ece_uniform < 0.02
    assert well_cal.ece_adaptive < 0.02
    assert bad_cal.ece_uniform > well_cal.ece_uniform + 0.10
    assert bad_cal.brier_score > well_cal.brier_score
    assert sum(b.sample_count for b in well_cal.reliability_bins) == 6_000


def test_reliability_bins_validate_arguments() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        compute_reliability_bins(np.array([0, 1]), np.array([0.2, 0.8]), n_bins=1)
