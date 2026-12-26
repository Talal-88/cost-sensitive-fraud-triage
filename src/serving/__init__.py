"""FastAPI scoring service, selective TreeSHAP explanations, and Champion/Shadow routing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.serving.app import create_app
    from src.serving.engine import FraudScoringEngine
    from src.serving.explainer import SelectiveTreeShapExplainer
    from src.serving.schemas import (
        HealthResponse,
        MetricsResponse,
        ReasonCode,
        ScoreRequest,
        ScoreResponse,
    )
    from src.serving.shadow import ShadowLogRecord, ShadowPredictionStore

__all__ = [
    "FraudScoringEngine",
    "HealthResponse",
    "MetricsResponse",
    "ReasonCode",
    "ScoreRequest",
    "ScoreResponse",
    "SelectiveTreeShapExplainer",
    "ShadowLogRecord",
    "ShadowPredictionStore",
    "create_app",
]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from src.serving import app as app_mod

        return getattr(app_mod, name)
    if name == "FraudScoringEngine":
        from src.serving import engine

        return getattr(engine, name)
    if name == "SelectiveTreeShapExplainer":
        from src.serving import explainer

        return getattr(explainer, name)
    if name in {
        "HealthResponse",
        "MetricsResponse",
        "ReasonCode",
        "ScoreRequest",
        "ScoreResponse",
    }:
        from src.serving import schemas

        return getattr(schemas, name)
    if name in {"ShadowLogRecord", "ShadowPredictionStore"}:
        from src.serving import shadow

        return getattr(shadow, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
