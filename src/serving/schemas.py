"""Pydantic v2 request and response schemas for the FastAPI risk scoring service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import DecisionLabel
from src.decision.conformal import ConformalSetLabel


class ReasonCode(BaseModel):
    """Single plain-English TreeSHAP risk factor returned on flagged transactions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(ge=1, le=10)
    feature: str = Field(min_length=1)
    feature_value: float | str | None = None
    shap_log_odds: float
    description: str = Field(min_length=1)


class ExpectedLossBreakdown(BaseModel):
    """Per-action expected dollar losses and triage value of information."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approve_usd: float = Field(ge=0.0)
    triage_usd: float = Field(ge=0.0)
    block_usd: float = Field(ge=0.0)
    triage_benefit_usd: float


class ScoreRequest(BaseModel):
    """Incoming payment scoring payload with optional pre-fetched feature-store context."""

    model_config = ConfigDict(extra="forbid")

    TransactionID: int = Field(ge=1)
    TransactionDT: int = Field(default=86_400, ge=0)
    TransactionAmt: float = Field(gt=0.0, le=1_000_000.0)
    ProductCD: str = "W"
    card1: int = Field(default=10_000, ge=0)
    card2: float | None = None
    card4: str | None = "visa"
    card6: str | None = "debit"
    addr1: float | None = None
    dist1: float | None = None
    P_emaildomain: str | None = None
    DeviceType: str | None = "desktop"
    DeviceInfo: str | None = None
    C1: float = 1.0
    C2: float = 1.0
    D1: float = 0.0
    M4: str = "M0"
    behavioral_context: dict[str, float | int | str | None] = Field(default_factory=dict)


class ScoreResponse(BaseModel):
    """Synchronous Champion v1 risk decision payload returned by POST /score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_id: int
    decision: DecisionLabel
    fraud_prob: float = Field(ge=0.0, le=1.0)
    conformal_set: ConformalSetLabel
    expected_loss_usd: float = Field(ge=0.0)
    loss_breakdown: ExpectedLossBreakdown
    latency_ms: float = Field(ge=0.0)
    shap_explained: bool
    reason_codes: tuple[ReasonCode, ...] = ()

    @model_validator(mode="after")
    def _enforce_selective_shap_contract(self) -> ScoreResponse:
        if self.decision == "AUTO_APPROVE" and (self.shap_explained or len(self.reason_codes) > 0):
            msg = "AUTO_APPROVE responses must never attach TreeSHAP explanations"
            raise ValueError(msg)
        return self


class HealthResponse(BaseModel):
    """Readiness and hardware resource status returned by GET /health."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "degraded"]
    version: str
    champion_loaded: bool
    challenger_loaded: bool
    calibrator_method: str
    conformal_strategy: str
    n_jobs: int = Field(ge=1, le=6)
    rss_mb: float = Field(gt=0.0)


class ShadowComparisonStats(BaseModel):
    """Rolling comparison between live Champion v1 and asynchronous Shadow Challenger v2."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    shadow_evaluated_count: int = Field(ge=0)
    decision_agreement_rate: float = Field(ge=0.0, le=1.0)
    mean_champion_prob: float = Field(ge=0.0, le=1.0)
    mean_challenger_prob: float = Field(ge=0.0, le=1.0)
    mean_abs_prob_diff: float = Field(ge=0.0, le=1.0)


class MetricsResponse(BaseModel):
    """Rolling operational decision rates, latency percentiles, and shadow comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_size: int = Field(ge=1)
    total_scored: int = Field(ge=0)
    approve_rate: float = Field(ge=0.0, le=1.0)
    triage_rate: float = Field(ge=0.0, le=1.0)
    block_rate: float = Field(ge=0.0, le=1.0)
    selective_shap_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    p99_latency_ms: float = Field(ge=0.0)
    shadow: ShadowComparisonStats
