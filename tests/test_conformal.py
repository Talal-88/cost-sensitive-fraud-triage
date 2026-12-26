"""Unit tests for MAPIE and Mondrian split-conformal prediction sets."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from src.decision.conformal import (
    SET_CODE_AMBIGUOUS,
    SET_CODE_FRAUD,
    SET_CODE_LEGIT,
    ConformalFraudPredictor,
)


def _generate_imbalanced_calibrated_stream(
    n_samples: int = 12_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(loc=-3.4, scale=1.85, size=n_samples)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    y = rng.binomial(1, probs).astype(np.int32)
    return probs, y


@pytest.mark.parametrize("strategy", ["mondrian", "mapie_lac"])
def test_conformal_strategies_achieve_target_marginal_coverage_and_valid_sets(
    tmp_path: Path,
    strategy: str,
) -> None:
    cal_p, cal_y = _generate_imbalanced_calibrated_stream(n_samples=12_000, seed=10)
    eval_p, eval_y = _generate_imbalanced_calibrated_stream(n_samples=12_000, seed=20)

    predictor = ConformalFraudPredictor(
        alpha=0.05,
        strategy=strategy,  # type: ignore[arg-type]
        n_jobs=6,
    ).fit(cal_p, cal_y)

    summary = predictor.evaluate_coverage(eval_p, eval_y)
    # Allow finite-sample binomial tolerance around 0.95 target.
    assert summary.marginal_coverage >= 0.935

    if strategy == "mondrian":
        assert summary.legit_class_coverage >= 0.935
        assert summary.fraud_class_coverage >= 0.92
        assert summary.singleton_legit_rate > 0.35
        assert summary.singleton_fraud_rate > 0.02
        assert summary.ambiguous_set_rate > 0.05

    codes = predictor.predict_set_codes(eval_p)
    assert set(np.unique(codes).tolist()).issubset(
        {SET_CODE_LEGIT, SET_CODE_FRAUD, SET_CODE_AMBIGUOUS}
    )

    assert predictor.predict_single_set(0.001) == "{Legit}"
    assert predictor.predict_single_set(0.999) == "{Fraud}"

    # Verify joblib persistence round-trip
    out_file = tmp_path / f"conformal_{strategy}.joblib"
    joblib.dump(predictor, out_file)
    reloaded: ConformalFraudPredictor = joblib.load(out_file)
    np.testing.assert_array_equal(reloaded.predict_set_codes(eval_p), codes)


def test_conformal_predictor_enforces_thread_and_alpha_guardrails() -> None:
    with pytest.raises(ValueError, match="alpha"):
        ConformalFraudPredictor(alpha=0.60)

    with pytest.raises(ValueError, match="n_jobs"):
        ConformalFraudPredictor(alpha=0.05, n_jobs=12)
