"""Typed policy configuration and hardware constraint validation."""

from __future__ import annotations

import itertools
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DecisionLabel = Literal["AUTO_APPROVE", "TRIAGE", "AUTO_BLOCK"]
CalibratorMethod = Literal["isotonic", "platt", "venn_abers"]
ConformalStrategy = Literal["mondrian", "mapie_lac"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = REPO_ROOT / "configs" / "policy.yaml"
MAX_ALLOWED_CPU_JOBS = 6


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    random_seed: int = Field(default=42, ge=0)


class HardwareConfig(BaseModel):
    """Hardware guardrails enforcing thread caps and laptop memory limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_jobs: int = Field(
        default=6,
        ge=1,
        le=MAX_ALLOWED_CPU_JOBS,
        description="Strict thread cap (never -1; leaves 2 physical cores free on 8-core CPUs).",
    )
    max_ram_mb: int = Field(
        default=1024,
        ge=256,
        le=2048,
        description="Peak RSS memory budget in megabytes.",
    )


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    splits_dir: Path = Path("data/splits")
    features_dir: Path = Path("data/features")
    artifacts_dir: Path = Path("artifacts")
    shadow_db_path: Path = Path("artifacts/shadow_predictions.sqlite3")

    def resolve_under(self, root: Path = REPO_ROOT) -> PathsConfig:
        """Resolve relative configured paths against a base directory."""
        return PathsConfig(
            raw_dir=self.raw_dir if self.raw_dir.is_absolute() else root / self.raw_dir,
            processed_dir=(
                self.processed_dir
                if self.processed_dir.is_absolute()
                else root / self.processed_dir
            ),
            splits_dir=(
                self.splits_dir if self.splits_dir.is_absolute() else root / self.splits_dir
            ),
            features_dir=(
                self.features_dir if self.features_dir.is_absolute() else root / self.features_dir
            ),
            artifacts_dir=(
                self.artifacts_dir
                if self.artifacts_dir.is_absolute()
                else root / self.artifacts_dir
            ),
            shadow_db_path=(
                self.shadow_db_path
                if self.shadow_db_path.is_absolute()
                else root / self.shadow_db_path
            ),
        )


class SplitRatiosConfig(BaseModel):
    """Strict chronological split proportions (never shuffled)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    train: float = Field(default=0.60, gt=0.0, lt=1.0)
    calibration: float = Field(default=0.15, gt=0.0, lt=1.0)
    policy: float = Field(default=0.10, gt=0.0, lt=1.0)
    test: float = Field(default=0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_sum_to_one(self) -> SplitRatiosConfig:
        total = self.train + self.calibration + self.policy + self.test
        if abs(total - 1.0) > 1e-6:
            msg = f"Chronological split proportions must sum to 1.0, got {total:.6f}"
            raise ValueError(msg)
        return self


class FeaturesConfig(BaseModel):
    """Point-in-time behavioral feature lookback windows and Bayesian priors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rolling_windows: dict[str, int] = Field(
        default_factory=lambda: {
            "10m": 600,
            "1h": 3600,
            "24h": 86400,
            "7d": 604800,
        }
    )
    prior_smoothing_weight: float = Field(default=5.0, gt=0.0, le=100.0)
    cold_start_time_gap_sec: float = Field(default=604800.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_rolling_windows(self) -> FeaturesConfig:
        if not self.rolling_windows:
            msg = "rolling_windows must define at least one lookback window"
            raise ValueError(msg)
        durations = list(self.rolling_windows.values())
        if any(sec <= 0 for sec in durations):
            msg = f"All rolling window durations must be positive seconds, got {durations}"
            raise ValueError(msg)
        for prev_sec, next_sec in itertools.pairwise(durations):
            if prev_sec >= next_sec:
                msg = (
                    "rolling_windows must be ordered strictly ascending by duration in seconds, "
                    f"got {self.rolling_windows}"
                )
                raise ValueError(msg)
        return self


class ModelingConfig(BaseModel):
    """Stage B gradient boosting and post-hoc calibration settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    val_tail_fraction: float = Field(default=0.15, gt=0.05, lt=0.40)
    default_calibrator: CalibratorMethod = "isotonic"
    n_estimators: int = Field(default=450, ge=20, le=3000)
    early_stopping_rounds: int = Field(default=40, ge=5, le=300)
    champion_learning_rate: float = Field(default=0.045, gt=0.001, le=0.5)
    champion_num_leaves: int = Field(default=31, ge=7, le=255)
    champion_scale_pos_weight: float = Field(default=3.5, ge=1.0, le=50.0)
    challenger_learning_rate: float = Field(default=0.03, gt=0.001, le=0.5)
    challenger_num_leaves: int = Field(default=63, ge=7, le=255)
    challenger_scale_pos_weight: float = Field(default=2.0, ge=1.0, le=50.0)


class ConformalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    strategy: ConformalStrategy = "mondrian"

    @property
    def confidence_level(self) -> float:
        return 1.0 - self.alpha


class CostMatrixConfig(BaseModel):
    """Asymmetric dollar-loss parameters for payment risk decisions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chargeback_fee_usd: float = Field(default=15.0, ge=0.0)
    margin_rate: float = Field(default=0.10, gt=0.0, le=1.0)
    review_unit_cost_usd: float = Field(default=2.50, ge=0.0)
    residual_fraud_rate: float = Field(default=0.05, ge=0.0, lt=1.0)

    def expected_loss_approve(self, fraud_prob: float, tx_amount: float) -> float:
        return fraud_prob * (tx_amount + self.chargeback_fee_usd)

    def expected_loss_block(self, fraud_prob: float, tx_amount: float) -> float:
        return (1.0 - fraud_prob) * (self.margin_rate * tx_amount)

    def expected_loss_triage(self, fraud_prob: float, tx_amount: float) -> float:
        return self.review_unit_cost_usd + (fraud_prob * self.residual_fraud_rate * tx_amount)


class TriagePolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_daily_review_rate: float = Field(default=0.02, gt=0.0, le=0.20)
    selective_shap_decisions: tuple[DecisionLabel, ...] = ("TRIAGE", "AUTO_BLOCK")

    @model_validator(mode="after")
    def _forbid_bulk_approve_shap(self) -> TriagePolicyConfig:
        if "AUTO_APPROVE" in self.selective_shap_decisions:
            msg = (
                "AUTO_APPROVE cannot be enabled in selective_shap_decisions: "
                "TreeSHAP is restricted to TRIAGE and AUTO_BLOCK traffic."
            )
            raise ValueError(msg)
        return self


class MonitoringConfig(BaseModel):
    """Out-of-time feature/score drift alert thresholds and rolling KPI window settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    psi_warn_threshold: float = Field(default=0.10, gt=0.0, lt=2.0)
    psi_critical_threshold: float = Field(default=0.25, gt=0.0, lt=5.0)
    wasserstein_warn_threshold: float = Field(default=0.15, gt=0.0, lt=5.0)
    wasserstein_critical_threshold: float = Field(default=0.35, gt=0.0, lt=10.0)
    rolling_windows_count: int = Field(default=5, ge=2, le=50)
    monitored_numeric_features: tuple[str, ...] = (
        "TransactionAmt",
        "dist1",
        "card_tx_count_10m",
        "card_amt_sum_10m",
        "card_time_since_prev_tx_sec",
        "card_amt_ratio_to_24h_mean",
    )
    monitored_categorical_features: tuple[str, ...] = (
        "DeviceType",
        "ProductCD",
        "P_emaildomain",
        "M4",
    )

    @model_validator(mode="after")
    def _validate_threshold_ordering(self) -> MonitoringConfig:
        if self.psi_warn_threshold >= self.psi_critical_threshold:
            msg = "psi_warn_threshold must be strictly less than psi_critical_threshold"
            raise ValueError(msg)
        if self.wasserstein_warn_threshold >= self.wasserstein_critical_threshold:
            msg = (
                "wasserstein_warn_threshold must be strictly less than "
                "wasserstein_critical_threshold"
            )
            raise ValueError(msg)
        return self


class EnginePolicy(BaseModel):
    """Root configuration schema for the Fraud Risk & Conformal Triage Engine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project: ProjectConfig
    hardware: HardwareConfig
    paths: PathsConfig
    splits: SplitRatiosConfig
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    models: ModelingConfig = Field(default_factory=ModelingConfig)
    conformal: ConformalConfig
    costs: CostMatrixConfig
    triage: TriagePolicyConfig
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def load_policy(path: str | Path | None = None) -> EnginePolicy:
    """Load and validate the YAML policy configuration."""
    resolved_path = (
        Path(path)
        if path is not None
        else Path(os.environ.get("POLICY_CONFIG_PATH", str(DEFAULT_POLICY_PATH)))
    )
    if not resolved_path.is_file():
        msg = f"Policy configuration file not found: {resolved_path}"
        raise FileNotFoundError(msg)

    raw_payload = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, dict):
        msg = f"Expected top-level YAML mapping in {resolved_path}"
        raise ValueError(msg)
    return EnginePolicy.model_validate(raw_payload)
