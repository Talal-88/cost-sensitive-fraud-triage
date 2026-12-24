"""Unit tests for Isotonic, Platt, and Venn-ABERS post-hoc probability calibration."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.metrics import brier_score_loss
from src.models.calibration import (
    ALL_CALIBRATOR_METHODS,
    ProbabilityCalibrator,
    fit_all_calibrators,
)


def _simulate_scale_shifted_scores(
    n_samples: int = 3_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate true ~5% fraud probabilities distorted upward by scale_pos_weight=4.0."""
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(loc=-3.3, scale=1.25, size=n_samples)
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    y = rng.binomial(1, true_probs).astype(np.int32)

    # Distort logits upward (+ln(4.0)) and sharpen slope around center to mimic uncalibrated GBDT.
    centered = true_logits - float(np.mean(true_logits))
    raw_logits = float(np.mean(true_logits)) + 1.35 * centered + np.log(4.0)
    raw_probs = (1.0 / (1.0 + np.exp(-raw_logits))).astype(np.float32)
    return raw_probs, y


def test_all_three_calibrators_improve_brier_and_enforce_monotonic_bounds(
    tmp_path: Path,
) -> None:
    raw_cal, y_cal = _simulate_scale_shifted_scores(n_samples=2_500, seed=11)
    raw_eval, y_eval = _simulate_scale_shifted_scores(n_samples=2_500, seed=99)

    raw_brier = float(brier_score_loss(y_eval, raw_eval))
    empirical_rate = float(np.mean(y_eval))
    assert float(np.mean(raw_eval)) > empirical_rate * 2.0

    fitted = fit_all_calibrators(raw_cal, y_cal)
    assert set(fitted.keys()) == set(ALL_CALIBRATOR_METHODS)

    grid = np.linspace(0.01, 0.99, 50, dtype=np.float32)
    for method, calibrator in fitted.items():
        cal_probs = calibrator.predict(raw_eval)
        assert cal_probs.dtype == np.float32
        assert np.all((cal_probs > 0.0) & (cal_probs < 1.0))

        cal_brier = float(brier_score_loss(y_eval, cal_probs))
        assert cal_brier < raw_brier, f"{method} failed to reduce Brier score"
        assert abs(float(np.mean(cal_probs)) - empirical_rate) < 0.02

        # Monotonicity check on sorted grid
        grid_preds = calibrator.predict(grid)
        assert np.all(np.diff(grid_preds) >= -1e-6), f"{method} violated monotonicity"

        # Joblib persistence round-trip
        saved = tmp_path / f"{method}.joblib"
        joblib.dump(calibrator, saved)
        reloaded = joblib.load(saved)
        np.testing.assert_allclose(reloaded.predict(grid), grid_preds, rtol=1e-6, atol=1e-6)

    p0, p1 = fitted["venn_abers"].predict_venn_abers_bounds(grid)
    va_point = fitted["venn_abers"].predict(grid)
    assert np.all(p0 <= va_point + 1e-5)
    assert np.all(va_point <= p1 + 1e-5)


def test_calibrator_rejects_unfitted_or_single_class_inputs() -> None:
    cal = ProbabilityCalibrator(method="isotonic")
    with pytest.raises(RuntimeError, match="fitted"):
        cal.predict(np.array([0.2, 0.5], dtype=np.float32))

    with pytest.raises(ValueError, match="both legitimate"):
        cal.fit(np.full(20, 0.3, dtype=np.float32), np.zeros(20, dtype=np.int32))
