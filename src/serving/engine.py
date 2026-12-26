"""Champion/Challenger risk scoring engine coordinating Conformal Triage & selective TreeSHAP."""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

import src
from src.config import EnginePolicy, load_policy
from src.decision.pipeline import DecisionEngineBundle
from src.features.pipeline import engineer_temporal_features
from src.models.pipeline import ModelBundle
from src.runtime import configure_thread_caps, get_process_rss_mb
from src.serving.explainer import SelectiveTreeShapExplainer
from src.serving.schemas import (
    ExpectedLossBreakdown,
    HealthResponse,
    MetricsResponse,
    ScoreRequest,
    ScoreResponse,
)
from src.serving.shadow import ShadowLogRecord, ShadowPredictionStore

logger = logging.getLogger(__name__)


def load_joblib_bundle_safely(bundle_path: str | Path) -> Any:
    """Load a serialized joblib bundle with canonical __main__ module fallback safety."""
    resolved = Path(bundle_path)
    if not resolved.is_file():
        msg = f"Serialized bundle not found: {resolved}"
        raise FileNotFoundError(msg)

    main_mod = sys.modules.get("__main__")
    injected: list[str] = []
    if main_mod is not None:
        for attr_name, cls_obj in (
            ("ModelBundle", ModelBundle),
            ("DecisionEngineBundle", DecisionEngineBundle),
        ):
            if not hasattr(main_mod, attr_name):
                setattr(main_mod, attr_name, cls_obj)
                injected.append(attr_name)
    try:
        return joblib.load(resolved)
    finally:
        if main_mod is not None:
            for attr_name in injected:
                delattr(main_mod, attr_name)


@dataclass
class FraudScoringEngine:
    """Production scoring coordinator for Champion v1, Selective TreeSHAP, and Shadow v2."""

    policy: EnginePolicy
    champion: ModelBundle
    decision_bundle: DecisionEngineBundle
    shadow_store: ShadowPredictionStore
    challenger: ModelBundle | None = None
    explainer: SelectiveTreeShapExplainer = field(init=False)

    def __post_init__(self) -> None:
        configure_thread_caps(self.policy.hardware.n_jobs)
        self.explainer = SelectiveTreeShapExplainer(
            lgbm_model=self.champion.lgbm_model,
            allowed_decisions=self.policy.triage.selective_shap_decisions,
        )

    @classmethod
    def from_artifacts(
        cls,
        *,
        policy: EnginePolicy | None = None,
        models_dir: Path | None = None,
        decision_dir: Path | None = None,
        shadow_db_path: Path | None = None,
    ) -> FraudScoringEngine:
        """Load Champion, Challenger, DecisionEngineBundle, and SQLite shadow store."""
        active_policy = policy or load_policy()
        configure_thread_caps(active_policy.hardware.n_jobs)
        resolved = active_policy.paths.resolve_under()

        m_dir = models_dir or (resolved.artifacts_dir / "models")
        d_dir = decision_dir or (resolved.artifacts_dir / "decision")
        db_file = shadow_db_path or resolved.shadow_db_path

        champion: ModelBundle = load_joblib_bundle_safely(m_dir / "champion_bundle.joblib")
        decision_bundle: DecisionEngineBundle = load_joblib_bundle_safely(
            d_dir / "conformal_triage_bundle.joblib"
        )

        challenger_file = m_dir / "challenger_bundle.joblib"
        challenger: ModelBundle | None = (
            load_joblib_bundle_safely(challenger_file) if challenger_file.is_file() else None
        )

        store = ShadowPredictionStore(db_file)
        return cls(
            policy=active_policy,
            champion=champion,
            challenger=challenger,
            decision_bundle=decision_bundle,
            shadow_store=store,
        )

    def _prepare_encoded_row(
        self,
        request: ScoreRequest,
    ) -> tuple[np.ndarray, dict[str, float | int | str | None]]:
        """Build 1-row feature vector from ScoreRequest with cold-start fallback."""
        base_fields: dict[str, Any] = {
            "TransactionID": int(request.TransactionID),
            "TransactionDT": int(request.TransactionDT),
            "TransactionAmt": float(request.TransactionAmt),
            "ProductCD": request.ProductCD,
            "card1": int(request.card1),
            "card2": request.card2,
            "card4": request.card4,
            "card6": request.card6,
            "addr1": request.addr1,
            "dist1": request.dist1,
            "P_emaildomain": request.P_emaildomain,
            "DeviceType": request.DeviceType,
            "DeviceInfo": request.DeviceInfo,
            "C1": float(request.C1),
            "C2": float(request.C2),
            "D1": float(request.D1),
            "M4": request.M4,
        }
        merged: dict[str, Any] = {**base_fields, **request.behavioral_context}
        needed_cols = self.champion.encoder.feature_names

        if all(col in merged for col in needed_cols):
            cat_set = set(self.champion.encoder.categorical_columns)
            row_df = pl.DataFrame(
                {
                    col: pl.Series(
                        [merged[col]],
                        dtype=pl.String if col in cat_set else pl.Float32,
                    )
                    for col in needed_cols
                }
            )
            x_row = self.champion.encoder.transform(row_df)
            return x_row, merged

        # Cold-start fallback: compute single-row causal defaults, then overlay explicit context.
        raw_one_row = pl.DataFrame(
            {
                "TransactionID": pl.Series([int(request.TransactionID)], dtype=pl.Int32),
                "TransactionDT": pl.Series([int(request.TransactionDT)], dtype=pl.Int32),
                "TransactionAmt": pl.Series([float(request.TransactionAmt)], dtype=pl.Float32),
                "ProductCD": pl.Series([request.ProductCD], dtype=pl.String),
                "card1": pl.Series([int(request.card1)], dtype=pl.Int32),
                "card2": pl.Series([request.card2], dtype=pl.Float32),
                "card4": pl.Series([request.card4], dtype=pl.String),
                "card6": pl.Series([request.card6], dtype=pl.String),
                "addr1": pl.Series([request.addr1], dtype=pl.Float32),
                "dist1": pl.Series([request.dist1], dtype=pl.Float32),
                "P_emaildomain": pl.Series([request.P_emaildomain], dtype=pl.String),
                "DeviceType": pl.Series([request.DeviceType], dtype=pl.String),
                "DeviceInfo": pl.Series([request.DeviceInfo], dtype=pl.String),
                "C1": pl.Series([float(request.C1)], dtype=pl.Float32),
                "C2": pl.Series([float(request.C2)], dtype=pl.Float32),
                "D1": pl.Series([float(request.D1)], dtype=pl.Float32),
                "M4": pl.Series([request.M4], dtype=pl.String),
            }
        )
        cold_df = engineer_temporal_features(
            raw_one_row,
            features_cfg=self.policy.features,
            priors=self.champion.train_spend_priors,
        )
        cold_dict = cold_df.row(0, named=True)
        cold_dict.update(request.behavioral_context)

        cat_set = set(self.champion.encoder.categorical_columns)
        final_df = pl.DataFrame(
            {
                col: pl.Series(
                    [cold_dict.get(col)],
                    dtype=pl.String if col in cat_set else pl.Float32,
                )
                for col in needed_cols
            }
        )
        x_row = self.champion.encoder.transform(final_df)
        return x_row, cold_dict

    def score_champion(self, request: ScoreRequest) -> tuple[ScoreResponse, np.ndarray]:
        """Run synchronous Champion v1 conformal decision and selective TreeSHAP."""
        t0 = time.perf_counter()
        x_row, feature_values = self._prepare_encoded_row(request)

        champ_prob = float(
            self.champion.predict_calibrated_from_matrix(
                x_row,
                method=self.decision_bundle.calibrator_method,
            )[0]
        )
        routed = self.decision_bundle.router.route_single(
            fraud_prob=champ_prob,
            tx_amount=request.TransactionAmt,
        )
        reasons = self.explainer.explain_if_flagged(
            decision=routed.decision,
            x_row=x_row,
            raw_feature_values=feature_values,
            top_k=3,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        response = ScoreResponse(
            transaction_id=request.TransactionID,
            decision=routed.decision,
            fraud_prob=round(routed.fraud_prob, 6),
            conformal_set=routed.conformal_set,
            expected_loss_usd=round(routed.expected_loss_chosen_usd, 4),
            loss_breakdown=ExpectedLossBreakdown(
                approve_usd=round(routed.expected_loss_approve_usd, 4),
                triage_usd=round(routed.expected_loss_triage_usd, 4),
                block_usd=round(routed.expected_loss_block_usd, 4),
                triage_benefit_usd=round(routed.triage_dollar_benefit_usd, 4),
            ),
            latency_ms=round(latency_ms, 3),
            shap_explained=(len(reasons) > 0),
            reason_codes=reasons,
        )
        return response, x_row

    def run_shadow_and_log(
        self,
        request: ScoreRequest,
        response: ScoreResponse,
        x_row: np.ndarray,
    ) -> None:
        """Score Challenger v2 in shadow mode and persist to SQLite with fault isolation."""
        try:
            chall_prob: float | None = None
            chall_decision = None
            if self.challenger is not None:
                chall_prob = float(self.challenger.predict_calibrated_from_matrix(x_row)[0])
                chall_routed = self.decision_bundle.router.route_single(
                    fraud_prob=chall_prob,
                    tx_amount=request.TransactionAmt,
                )
                chall_decision = chall_routed.decision

            record = ShadowLogRecord(
                transaction_id=request.TransactionID,
                tx_amount=request.TransactionAmt,
                champion_prob=response.fraud_prob,
                champion_decision=response.decision,
                conformal_set=response.conformal_set,
                expected_loss_usd=response.expected_loss_usd,
                challenger_prob=round(chall_prob, 6) if chall_prob is not None else None,
                challenger_decision=chall_decision,
                shap_explained=response.shap_explained,
                reason_codes=response.reason_codes,
                latency_ms=response.latency_ms,
            )
            self.shadow_store.log_record(record)
        except Exception:
            logger.exception(
                "Shadow Challenger failed for TransactionID=%s; Champion decision unaffected",
                request.TransactionID,
            )

    def score_and_log_sync(self, request: ScoreRequest) -> ScoreResponse:
        """Convenience synchronous score + shadow log helper for batch replay & CLI."""
        response, x_row = self.score_champion(request)
        self.run_shadow_and_log(request, response, x_row)
        return response

    def health_status(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=src.__version__,
            champion_loaded=True,
            challenger_loaded=(self.challenger is not None),
            calibrator_method=self.decision_bundle.calibrator_method,
            conformal_strategy=self.decision_bundle.conformal.strategy,
            n_jobs=self.policy.hardware.n_jobs,
            rss_mb=round(get_process_rss_mb(), 2),
        )

    def rolling_metrics(self, *, window_size: int = 5_000) -> MetricsResponse:
        return self.shadow_store.get_rolling_metrics(window_size=window_size)
