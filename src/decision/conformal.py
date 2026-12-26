"""Split-conformal prediction set wrapper (MAPIE + Mondrian class-conditional sets)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from mapie.classification import SplitConformalClassifier
from pydantic import BaseModel, ConfigDict
from sklearn.base import BaseEstimator, ClassifierMixin

from src.config import MAX_ALLOWED_CPU_JOBS, ConformalStrategy
from src.runtime import configure_thread_caps

ConformalSetLabel = Literal["{Legit}", "{Fraud}", "{Legit, Fraud}"]

SET_CODE_LEGIT: int = 0
SET_CODE_FRAUD: int = 1
SET_CODE_AMBIGUOUS: int = 2

CODE_TO_SET_LABEL: dict[int, ConformalSetLabel] = {
    SET_CODE_LEGIT: "{Legit}",
    SET_CODE_FRAUD: "{Fraud}",
    SET_CODE_AMBIGUOUS: "{Legit, Fraud}",
}


class PrefitProbabilityAdapter(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible prefit wrapper over calibrated 1D fraud probabilities.

    Allows MAPIE's SplitConformalClassifier to conformalize and score pre-computed
    calibrated probabilities in O(N) without re-traversing GBDT trees.
    """

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1], dtype=np.int32)

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> PrefitProbabilityAdapter:
        self.classes_ = np.array([0, 1], dtype=np.int32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = np.clip(np.asarray(X, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        p1 = np.asarray(X, dtype=np.float64).reshape(-1)
        return (p1 >= 0.50).astype(np.int32)


class ConformalCoverageSummary(BaseModel):
    """Empirical coverage and prediction-set composition metrics on an evaluation split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: ConformalStrategy
    alpha: float
    target_confidence: float
    sample_count: int
    marginal_coverage: float
    legit_class_coverage: float
    fraud_class_coverage: float
    singleton_legit_rate: float
    singleton_fraud_rate: float
    ambiguous_set_rate: float


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact split-conformal finite-sample order statistic ceil((n+1)*(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        msg = "Cannot compute conformal quantile on empty score array"
        raise ValueError(msg)
    rank_idx = min(n, math.ceil((n + 1) * (1.0 - alpha))) - 1
    rank_idx = max(0, rank_idx)
    sorted_scores = np.sort(np.asarray(scores, dtype=np.float64))
    return float(sorted_scores[rank_idx])


@dataclass
class ConformalFraudPredictor:
    """Finite-sample split-conformal prediction wrapper over calibrated fraud probabilities.

    Supports:
      - 'mapie_lac': MAPIE SplitConformalClassifier (binary LAC score 1 - p_y)
      - 'mondrian' : Class-conditional split-conformal quantiles (paired with MAPIE
                     SplitConformalClassifier) guaranteeing >= 1 - alpha coverage on
                     both majority Legit and minority Fraud classes.

    Any empty prediction set [False, False] is conservatively promoted to ambiguous
    '{Legit, Fraud}' so low-confidence anomalies route into TRIAGE consideration while
    preserving >= 1 - alpha coverage.
    """

    alpha: float = 0.05
    strategy: ConformalStrategy = "mondrian"
    n_jobs: int = MAX_ALLOWED_CPU_JOBS
    random_state: int = 42
    _mapie_clf: SplitConformalClassifier | None = field(default=None, init=False, repr=False)
    q_legit_: float = field(default=1.0, init=False)
    q_fraud_: float = field(default=1.0, init=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 0.5):
            msg = f"alpha must be in (0, 0.5), got {self.alpha}"
            raise ValueError(msg)
        configure_thread_caps(self.n_jobs)

    @property
    def confidence_level(self) -> float:
        return 1.0 - self.alpha

    @property
    def fraud_inclusion_threshold(self) -> float:
        """Minimum calibrated fraud probability for Fraud to enter Mondrian C(x)."""
        return max(0.0, 1.0 - self.q_fraud_)

    @property
    def legit_exclusion_threshold(self) -> float:
        """Calibrated fraud probability above which Legit is excluded from Mondrian C(x)."""
        return min(1.0, self.q_legit_)

    def fit(self, cal_probs: np.ndarray, y_cal: np.ndarray) -> ConformalFraudPredictor:
        """Conformalize on held-out calibration probabilities and binary ground truth."""
        configure_thread_caps(self.n_jobs)
        probs = np.clip(np.asarray(cal_probs, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
        targets = np.asarray(y_cal, dtype=np.int32).reshape(-1)

        if len(probs) != len(targets) or len(probs) < 20:
            msg = "Conformal calibration requires >= 20 aligned (cal_probs, y_cal) samples"
            raise ValueError(msg)
        if not set(np.unique(targets).tolist()).issubset({0, 1}) or len(np.unique(targets)) < 2:
            msg = "y_cal must contain both binary classes {0, 1}"
            raise ValueError(msg)

        adapter = PrefitProbabilityAdapter()
        scc = SplitConformalClassifier(
            estimator=adapter,
            confidence_level=self.confidence_level,
            conformity_score="lac",
            prefit=True,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        scc.conformalize(probs.reshape(-1, 1), targets)
        self._mapie_clf = scc

        # Mondrian class-conditional nonconformity scores s(x, y) = 1 - P_hat(Y = y | x).
        legit_scores = probs[targets == 0]
        fraud_scores = 1.0 - probs[targets == 1]
        self.q_legit_ = _finite_sample_conformal_quantile(legit_scores, self.alpha)
        self.q_fraud_ = _finite_sample_conformal_quantile(fraud_scores, self.alpha)

        self._fitted = True
        return self

    def predict_inclusion_mask(self, probs: np.ndarray) -> np.ndarray:
        """Return boolean array of shape (n, 2): [include_legit, include_fraud]."""
        if not self._fitted or self._mapie_clf is None:
            msg = "ConformalFraudPredictor must be fitted before prediction"
            raise RuntimeError(msg)
        arr = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
        if len(arr) == 0:
            return np.empty((0, 2), dtype=bool)

        if self.strategy == "mapie_lac":
            _, raw_sets = self._mapie_clf.predict_set(arr.reshape(-1, 1))
            mask = np.asarray(raw_sets[:, :, 0], dtype=bool)
        elif self.strategy == "mondrian":
            inc_legit = arr <= self.q_legit_
            inc_fraud = (1.0 - arr) <= self.q_fraud_
            mask = np.column_stack([inc_legit, inc_fraud])
        else:
            msg = f"Unsupported conformal strategy: {self.strategy!r}"
            raise ValueError(msg)

        # Conservative safety promotion: empty sets [False, False] -> ambiguous [True, True].
        empty_rows = ~(mask[:, 0] | mask[:, 1])
        if np.any(empty_rows):
            mask = mask.copy()
            mask[empty_rows, :] = True
        return mask

    def predict_set_codes(self, probs: np.ndarray) -> np.ndarray:
        """Return Int32 set codes: 0='{Legit}', 1='{Fraud}', 2='{Legit, Fraud}'."""
        mask = self.predict_inclusion_mask(probs)
        codes = np.full(len(mask), SET_CODE_AMBIGUOUS, dtype=np.int32)
        only_legit = mask[:, 0] & (~mask[:, 1])
        only_fraud = (~mask[:, 0]) & mask[:, 1]
        codes[only_legit] = SET_CODE_LEGIT
        codes[only_fraud] = SET_CODE_FRAUD
        return codes

    def predict_set_labels(self, probs: np.ndarray) -> list[ConformalSetLabel]:
        """Return human-readable prediction set strings for each probability."""
        codes = self.predict_set_codes(probs)
        return [CODE_TO_SET_LABEL[int(c)] for c in codes]

    def predict_single_set(self, fraud_prob: float) -> ConformalSetLabel:
        """Fast single-transaction conformal set lookup for online API serving."""
        code = int(self.predict_set_codes(np.array([fraud_prob], dtype=np.float32))[0])
        return CODE_TO_SET_LABEL[code]

    def evaluate_coverage(
        self,
        probs: np.ndarray,
        y_true: np.ndarray,
    ) -> ConformalCoverageSummary:
        """Measure marginal and class-conditional empirical coverage and set rates."""
        targets = np.asarray(y_true, dtype=np.int32).reshape(-1)
        mask = self.predict_inclusion_mask(probs)
        if len(targets) != len(mask) or len(targets) == 0:
            msg = "probs and y_true must be non-empty arrays of identical length"
            raise ValueError(msg)

        row_idx = np.arange(len(targets))
        covered = mask[row_idx, targets]
        legit_rows = targets == 0
        fraud_rows = targets == 1

        codes = self.predict_set_codes(probs)
        return ConformalCoverageSummary(
            strategy=self.strategy,
            alpha=self.alpha,
            target_confidence=self.confidence_level,
            sample_count=len(targets),
            marginal_coverage=float(np.mean(covered)),
            legit_class_coverage=(
                float(np.mean(mask[legit_rows, 0])) if np.any(legit_rows) else 1.0
            ),
            fraud_class_coverage=(
                float(np.mean(mask[fraud_rows, 1])) if np.any(fraud_rows) else 1.0
            ),
            singleton_legit_rate=float(np.mean(codes == SET_CODE_LEGIT)),
            singleton_fraud_rate=float(np.mean(codes == SET_CODE_FRAUD)),
            ambiguous_set_rate=float(np.mean(codes == SET_CODE_AMBIGUOUS)),
        )
