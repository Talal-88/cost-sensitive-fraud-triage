"""Ranking and probability calibration metrics (PR-AUC, Brier, ECE, and reliability curves)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

PROB_EPS: float = 1e-6


class ReliabilityBin(BaseModel):
    """Single populated probability bucket on a reliability diagram."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_index: int
    lower_bound: float
    upper_bound: float
    sample_count: int
    mean_predicted_prob: float
    empirical_fraud_rate: float
    abs_calibration_gap: float


class ModelEvalMetrics(BaseModel):
    """Comprehensive ranking and calibration scorecard for a model on one split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    split_name: str
    sample_count: int
    fraud_count: int
    empirical_fraud_rate: float
    mean_predicted_prob: float
    pr_auc: float
    roc_auc: float
    log_loss: float
    brier_score: float
    ece_uniform: float
    ece_adaptive: float
    reliability_bins: tuple[ReliabilityBin, ...]


def compute_reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> tuple[list[ReliabilityBin], float]:
    """Compute reliability diagram buckets and sample-weighted Expected Calibration Error."""
    if n_bins < 2:
        msg = f"n_bins must be >= 2, got {n_bins}"
        raise ValueError(msg)

    targets = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n_total = len(targets)
    if n_total == 0 or n_total != len(probs):
        msg = "y_true and y_prob must be non-empty arrays of identical length"
        raise ValueError(msg)

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([0.0, 1.0], dtype=np.float64)
    else:
        msg = f"Unsupported binning strategy: {strategy!r}"
        raise ValueError(msg)

    # Assign each prediction to [edges[i], edges[i+1]), closing the top bin at 1.0.
    num_actual_bins = len(edges) - 1
    bin_ids = np.searchsorted(edges[1:-1], probs, side="right")

    bins: list[ReliabilityBin] = []
    ece_acc = 0.0
    for b_idx in range(num_actual_bins):
        mask = bin_ids == b_idx
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_pred = float(np.mean(probs[mask]))
        emp_rate = float(np.mean(targets[mask]))
        gap = abs(emp_rate - mean_pred)
        ece_acc += (float(cnt) / float(n_total)) * gap
        bins.append(
            ReliabilityBin(
                bin_index=b_idx,
                lower_bound=float(edges[b_idx]),
                upper_bound=float(edges[b_idx + 1]),
                sample_count=cnt,
                mean_predicted_prob=mean_pred,
                empirical_fraud_rate=emp_rate,
                abs_calibration_gap=gap,
            )
        )

    return bins, float(ece_acc)


def evaluate_probabilistic_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    model_name: str,
    split_name: str,
    n_bins: int = 10,
) -> ModelEvalMetrics:
    """Evaluate ranking (PR-AUC, ROC-AUC) and calibration (Brier, log-loss, ECE) metrics."""
    targets = np.asarray(y_true, dtype=np.int32).reshape(-1)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), PROB_EPS, 1.0 - PROB_EPS)
    if len(targets) == 0 or len(targets) != len(probs):
        msg = "y_true and y_prob must be non-empty arrays of identical length"
        raise ValueError(msg)
    if len(np.unique(targets)) < 2:
        msg = f"Split '{split_name}' requires both classes {{0, 1}} for PR-AUC/ROC-AUC evaluation"
        raise ValueError(msg)

    uniform_bins, ece_uni = compute_reliability_bins(
        targets,
        probs,
        n_bins=n_bins,
        strategy="uniform",
    )
    _, ece_adapt = compute_reliability_bins(
        targets,
        probs,
        n_bins=n_bins,
        strategy="quantile",
    )

    return ModelEvalMetrics(
        model_name=model_name,
        split_name=split_name,
        sample_count=len(targets),
        fraud_count=int(np.sum(targets)),
        empirical_fraud_rate=float(np.mean(targets)),
        mean_predicted_prob=float(np.mean(probs)),
        pr_auc=float(average_precision_score(targets, probs)),
        roc_auc=float(roc_auc_score(targets, probs)),
        log_loss=float(log_loss(targets, probs, labels=[0, 1])),
        brier_score=float(brier_score_loss(targets, probs)),
        ece_uniform=ece_uni,
        ece_adaptive=ece_adapt,
        reliability_bins=tuple(uniform_bins),
    )
