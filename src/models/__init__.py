"""Heuristic baselines, regularized LightGBM training, and probability calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.models.calibration import ProbabilityCalibrator, fit_all_calibrators
    from src.models.heuristic import HeuristicRuleBaseline
    from src.models.lgbm import LGBMParams, TrainedLGBMModel, train_lightgbm_temporal
    from src.models.metrics import (
        ModelEvalMetrics,
        ReliabilityBin,
        evaluate_probabilistic_predictions,
    )
    from src.models.pipeline import ModelBundle, StageBReport, run_modeling_pipeline
    from src.models.preprocessing import TabularFeatureEncoder, extract_binary_target

__all__ = [
    "HeuristicRuleBaseline",
    "LGBMParams",
    "ModelBundle",
    "ModelEvalMetrics",
    "ProbabilityCalibrator",
    "ReliabilityBin",
    "StageBReport",
    "TabularFeatureEncoder",
    "TrainedLGBMModel",
    "evaluate_probabilistic_predictions",
    "extract_binary_target",
    "fit_all_calibrators",
    "run_modeling_pipeline",
    "train_lightgbm_temporal",
]


def __getattr__(name: str) -> Any:
    if name in {"ProbabilityCalibrator", "fit_all_calibrators"}:
        from src.models import calibration

        return getattr(calibration, name)
    if name == "HeuristicRuleBaseline":
        from src.models import heuristic

        return getattr(heuristic, name)
    if name in {"LGBMParams", "TrainedLGBMModel", "train_lightgbm_temporal"}:
        from src.models import lgbm

        return getattr(lgbm, name)
    if name in {"ModelEvalMetrics", "ReliabilityBin", "evaluate_probabilistic_predictions"}:
        from src.models import metrics

        return getattr(metrics, name)
    if name in {"ModelBundle", "StageBReport", "run_modeling_pipeline"}:
        from src.models import pipeline

        return getattr(pipeline, name)
    if name in {"TabularFeatureEncoder", "extract_binary_target"}:
        from src.models import preprocessing

        return getattr(preprocessing, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
