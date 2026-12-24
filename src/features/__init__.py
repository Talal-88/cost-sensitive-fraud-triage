"""Zero-leakage point-in-time temporal behavioral feature engineering."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.features.pipeline import (
        FeatureManifest,
        build_temporal_feature_lazyframe,
        engineer_temporal_features,
        engineered_feature_names,
        run_feature_pipeline,
    )
    from src.features.spend import SpendPriors, fit_train_spend_priors

__all__ = [
    "FeatureManifest",
    "SpendPriors",
    "build_temporal_feature_lazyframe",
    "engineer_temporal_features",
    "engineered_feature_names",
    "fit_train_spend_priors",
    "run_feature_pipeline",
]


def __getattr__(name: str) -> Any:
    if name in {
        "FeatureManifest",
        "build_temporal_feature_lazyframe",
        "engineer_temporal_features",
        "engineered_feature_names",
        "run_feature_pipeline",
    }:
        from src.features import pipeline

        return getattr(pipeline, name)
    if name in {"SpendPriors", "fit_train_spend_priors"}:
        from src.features import spend

        return getattr(spend, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
