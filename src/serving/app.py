"""FastAPI service exposing /score, /health, and /metrics with asynchronous shadow routing."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request

import src
from src.runtime import release_memory
from src.serving.engine import FraudScoringEngine
from src.serving.schemas import HealthResponse, MetricsResponse, ScoreRequest, ScoreResponse


def _get_engine(request: Request) -> FraudScoringEngine:
    engine: FraudScoringEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="FraudScoringEngine artifacts are not initialized",
        )
    return engine


def create_app(engine: FraudScoringEngine | None = None) -> FastAPI:
    """Create configured FastAPI risk scoring application."""

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            app.state.engine = engine
        else:
            app.state.engine = FraudScoringEngine.from_artifacts()
        try:
            yield
        finally:
            app.state.engine = None
            release_memory()

    api = FastAPI(
        title="Cost-Sensitive Fraud Risk & Conformal Triage Engine",
        description=(
            "Calibrated LightGBM + Split-Conformal Prediction + Asymmetric Dollar-Cost "
            "Triage API with selective TreeSHAP reason codes and Shadow Challenger routing."
        ),
        version=src.__version__,
        lifespan=_lifespan,
    )

    @api.get("/health", response_model=HealthResponse, tags=["observability"])
    def health(request: Request) -> HealthResponse:
        active_engine = _get_engine(request)
        return active_engine.health_status()

    @api.get("/metrics", response_model=MetricsResponse, tags=["observability"])
    def metrics(
        request: Request,
        window_size: int = Query(default=5_000, ge=1, le=100_000),
    ) -> MetricsResponse:
        active_engine = _get_engine(request)
        return active_engine.rolling_metrics(window_size=window_size)

    @api.post("/score", response_model=ScoreResponse, tags=["scoring"])
    def score_transaction(
        payload: ScoreRequest,
        background_tasks: BackgroundTasks,
        request: Request,
    ) -> ScoreResponse:
        active_engine = _get_engine(request)
        response, x_row = active_engine.score_champion(payload)
        background_tasks.add_task(active_engine.run_shadow_and_log, payload, response, x_row)
        return response

    return api


app = create_app()
