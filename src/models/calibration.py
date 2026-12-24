"""Post-hoc probability calibration comparing Isotonic, Platt scaling, and Venn-ABERS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from venn_abers import VennAbers

from src.config import CalibratorMethod

PROB_EPS: float = 1e-6
ALL_CALIBRATOR_METHODS: tuple[CalibratorMethod, ...] = ("isotonic", "platt", "venn_abers")


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(arr)):
        msg = "Input probability array contains NaN or Inf values"
        raise ValueError(msg)
    return np.clip(arr, PROB_EPS, 1.0 - PROB_EPS)


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = _clip_probs(probs)
    return np.log(clipped / (1.0 - clipped))


@dataclass
class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator fitted on held-out temporal calibration data."""

    method: CalibratorMethod = "isotonic"
    _backend: Any = field(default=None, init=False, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        clipped = _clip_probs(raw_probs)
        targets = np.asarray(y_true, dtype=np.int32).reshape(-1)

        if len(clipped) != len(targets):
            msg = f"raw_probs ({len(clipped)}) and y_true ({len(targets)}) length mismatch"
            raise ValueError(msg)
        if len(clipped) < 10:
            msg = f"Need at least 10 calibration samples, got {len(clipped)}"
            raise ValueError(msg)
        if len(np.unique(targets)) < 2:
            msg = "Calibration split must contain both legitimate (0) and fraud (1) labels"
            raise ValueError(msg)

        if self.method == "isotonic":
            iso = IsotonicRegression(
                y_min=PROB_EPS,
                y_max=1.0 - PROB_EPS,
                out_of_bounds="clip",
            )
            iso.fit(clipped, targets.astype(np.float64))
            self._backend = iso
        elif self.method == "platt":
            logits = _probs_to_logits(clipped).reshape(-1, 1)
            lr = LogisticRegression(solver="lbfgs", max_iter=500)
            lr.fit(logits, targets)
            self._backend = lr
        elif self.method == "venn_abers":
            two_col = np.column_stack([1.0 - clipped, clipped])
            va = VennAbers()
            va.fit(two_col, targets)
            self._backend = va
        else:
            msg = f"Unsupported calibrator method: {self.method!r}"
            raise ValueError(msg)

        self._fitted = True
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw classifier scores into calibrated Float32 probabilities in (0, 1)."""
        if not self._fitted:
            msg = "ProbabilityCalibrator must be fitted before calling predict()"
            raise RuntimeError(msg)
        if len(raw_probs) == 0:
            return np.empty(0, dtype=np.float32)

        clipped = _clip_probs(raw_probs)
        if self.method == "isotonic":
            cal = self._backend.predict(clipped)
        elif self.method == "platt":
            logits = _probs_to_logits(clipped).reshape(-1, 1)
            cal = self._backend.predict_proba(logits)[:, 1]
        elif self.method == "venn_abers":
            two_col = np.column_stack([1.0 - clipped, clipped])
            p_prime, _ = self._backend.predict_proba(two_col)
            cal = p_prime[:, 1]
        else:
            msg = f"Unsupported calibrator method: {self.method!r}"
            raise ValueError(msg)

        bounded = np.clip(cal, PROB_EPS, 1.0 - PROB_EPS)
        return np.ascontiguousarray(bounded, dtype=np.float32)

    def predict_venn_abers_bounds(
        self,
        raw_probs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (p0, p1) lower and upper probability bounds for Venn-ABERS calibrators."""
        if not self._fitted or self.method != "venn_abers":
            msg = "predict_venn_abers_bounds() requires a fitted 'venn_abers' calibrator"
            raise RuntimeError(msg)
        clipped = _clip_probs(raw_probs)
        two_col = np.column_stack([1.0 - clipped, clipped])
        _, p0_p1 = self._backend.predict_proba(two_col)
        p0 = np.ascontiguousarray(np.clip(p0_p1[:, 0], 0.0, 1.0), dtype=np.float32)
        p1 = np.ascontiguousarray(np.clip(p0_p1[:, 1], 0.0, 1.0), dtype=np.float32)
        return p0, p1


def fit_all_calibrators(
    raw_cal_probs: np.ndarray,
    y_cal: np.ndarray,
) -> dict[CalibratorMethod, ProbabilityCalibrator]:
    """Fit Isotonic, Platt, and Venn-ABERS calibrators on the held-out calibration split."""
    return {
        method: ProbabilityCalibrator(method=method).fit(raw_cal_probs, y_cal)
        for method in ALL_CALIBRATOR_METHODS
    }
