"""Selective TreeSHAP explainer restricted to TRIAGE and AUTO_BLOCK decisions."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shap

from src.config import DecisionLabel
from src.models.lgbm import TrainedLGBMModel
from src.serving.schemas import ReasonCode

_STATIC_REASON_LABELS: dict[str, str] = {
    "card_is_new_device": "Unseen client device fingerprint on established card",
    "card_is_new_email": "Unseen purchaser email domain on established card",
    "card_is_new_addr": "Billing region differs from established card history",
    "card_is_first_tx": "First observed transaction on this card profile",
    "tx_is_night": "Late-night transaction window (01:00-05:30)",
    "tx_hour_sin": "Anomalous time-of-day transaction pattern",
    "tx_hour_cos": "Anomalous time-of-day transaction pattern",
    "tx_day_of_week": "Day-of-week risk pattern",
    "tx_amt_is_round_dollar": "Exact round-dollar payment amount pattern",
    "tx_amt_cents": "Unusual fractional cents payment signature",
    "dist1_is_missing": "Missing billing-to-device distance telemetry",
    "device_is_missing": "Missing client device telemetry",
    "email_is_missing": "Missing purchaser email domain telemetry",
    "P_emaildomain": "Elevated risk associated with purchaser email domain",
    "ProductCD": "Risk-elevated product or digital goods category",
    "DeviceType": "Risk-elevated client device channel",
    "DeviceInfo": "Risk-elevated device OS/build fingerprint",
    "card4": "Card network risk segment",
    "card6": "Card funding type (debit/credit) risk profile",
    "M4": "Elevated identity match-tier risk flag (M4)",
}


def _as_float(val: Any) -> float | None:
    if isinstance(val, (int, float, np.number)) and np.isfinite(float(val)):
        return float(val)
    return None


def format_plain_english_reason(
    feature: str,
    raw_value: float | str | None,
) -> str:
    """Translate a technical feature identifier and raw value into an analyst reason."""
    num_val = _as_float(raw_value)

    if feature in _STATIC_REASON_LABELS:
        base = _STATIC_REASON_LABELS[feature]
        if isinstance(raw_value, str) and raw_value:
            return f"{base} ({raw_value})"
        return base

    if feature == "TransactionAmt" or feature == "log_transaction_amt":
        if num_val is not None and feature == "TransactionAmt":
            return f"Transaction amount risk contribution (${num_val:,.2f})"
        return "Transaction ticket size risk contribution"

    if feature.endswith("_time_since_prev_tx_sec"):
        entity = feature.split("_", 1)[0]
        if num_val is not None:
            return f"Short {entity} inter-transaction time gap ({num_val:,.0f}s since prior tx)"
        return f"Short {entity} inter-transaction time gap"

    if "_tx_count_" in feature:
        entity, _, window = feature.partition("_tx_count_")
        if num_val is not None:
            return f"Elevated {entity} transaction velocity in past {window} ({num_val:.0f} tx)"
        return f"Elevated {entity} transaction velocity in past {window}"

    if "_amt_sum_" in feature:
        entity, _, window = feature.partition("_amt_sum_")
        if num_val is not None:
            return f"High {entity} cumulative spend in past {window} (${num_val:,.2f})"
        return f"High {entity} cumulative spend in past {window}"

    if feature.endswith("_burst_rate_ratio"):
        entity = feature.split("_", 1)[0]
        if num_val is not None:
            return f"Sudden {entity} short-window velocity acceleration ({num_val:.1f}x baseline)"
        return f"Sudden {entity} short-window velocity acceleration"

    if "amt_ratio_to_" in feature:
        entity = feature.split("_", 1)[0]
        target = "24h mean" if "24h" in feature else "historical mean"
        if num_val is not None:
            return f"Spend spike of {num_val:.2f}x above {entity} {target}"
        return f"Spend spike above {entity} {target}"

    if feature == "card_amt_zscore_prior":
        if num_val is not None:
            return f"Transaction amount deviates {num_val:+.1f} std devs from card baseline"
        return "Transaction amount deviates sharply from card baseline"

    if feature == "card_amt_diff_from_prior_mean":
        if num_val is not None:
            return f"Transaction amount exceeds card historical mean by ${num_val:+,.2f}"
        return "Transaction amount differs from card historical mean"

    if feature == "device_prior_distinct_card_count":
        if num_val is not None:
            return f"Device previously shared across {num_val:.0f} distinct cards"
        return "Device shared across multiple distinct cards"

    if feature == "device_card_diversity_ratio":
        return "High multi-card diversity ratio on client device"

    if "_prior_distinct_" in feature:
        return f"Elevated historical attribute diversity on card ({feature})"

    if feature == "dist1":
        if num_val is not None:
            return f"Extended billing-to-device distance ({num_val:,.1f})"
        return "Billing-to-device distance risk signal"

    if feature in ("C1", "C2", "D1", "card1", "card2", "addr1"):
        if num_val is not None:
            return f"Elevated entity linkage / velocity telemetry ({feature}={num_val:g})"
        return f"Elevated entity linkage / velocity telemetry ({feature})"

    if raw_value is not None:
        return f"Risk contribution from payment signal {feature} ({raw_value})"
    return f"Risk contribution from payment signal {feature}"


def _extract_positive_class_shap_vector(raw_shap: Any, n_features: int) -> np.ndarray:
    """Normalize SHAP output variations across binary TreeExplainer versions to 1D (n_features,)."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=np.float64)
        return arr.reshape(-1)[:n_features]

    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        return arr[0, :, -1].reshape(-1)
    if arr.ndim == 2:
        return arr[0, :].reshape(-1)
    return arr.reshape(-1)[:n_features]


@dataclass
class SelectiveTreeShapExplainer:
    """Computes exact TreeSHAP explanations strictly on TRIAGE and AUTO_BLOCK traffic."""

    lgbm_model: TrainedLGBMModel
    allowed_decisions: tuple[DecisionLabel, ...] = ("TRIAGE", "AUTO_BLOCK")
    _explainer: shap.TreeExplainer = field(init=False, repr=False)
    explained_count: int = field(default=0, init=False)
    skipped_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if "AUTO_APPROVE" in self.allowed_decisions:
            msg = (
                "AUTO_APPROVE is forbidden in SelectiveTreeShapExplainer: "
                "TreeSHAP runs strictly on TRIAGE and AUTO_BLOCK decisions."
            )
            raise ValueError(msg)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="shap")
            self._explainer = shap.TreeExplainer(self.lgbm_model.classifier.booster_)

    def explain_if_flagged(
        self,
        *,
        decision: DecisionLabel,
        x_row: np.ndarray,
        raw_feature_values: Mapping[str, float | int | str | None] | None = None,
        top_k: int = 3,
    ) -> tuple[ReasonCode, ...]:
        """Return top-k plain-English SHAP reason codes if flagged; skip AUTO_APPROVE in O(1)."""
        if decision not in self.allowed_decisions:
            self.skipped_count += 1
            return ()

        row_2d = np.ascontiguousarray(np.asarray(x_row, dtype=np.float32).reshape(1, -1))
        n_features = len(self.lgbm_model.feature_names)
        if row_2d.shape[1] != n_features:
            msg = f"Expected {n_features} encoded features for SHAP, got {row_2d.shape[1]}"
            raise ValueError(msg)

        self.explained_count += 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="shap")
            raw_shap = self._explainer.shap_values(row_2d, check_additivity=False)

        shap_vec = _extract_positive_class_shap_vector(raw_shap, n_features)

        # Rank positive risk-increasing contributors descending; fall back to descending shap_vec.
        pos_indices = np.flatnonzero(shap_vec > 0.0)
        if len(pos_indices) >= top_k:
            ranked_pos = pos_indices[np.argsort(-shap_vec[pos_indices])]
            top_indices = ranked_pos[:top_k]
        else:
            order = np.argsort(-shap_vec)
            top_indices = order[: min(top_k, n_features)]

        reasons: list[ReasonCode] = []
        for rank_num, feat_idx in enumerate(top_indices, start=1):
            idx = int(feat_idx)
            feat_name = self.lgbm_model.feature_names[idx]
            raw_val: float | str | None
            if raw_feature_values is not None and feat_name in raw_feature_values:
                val = raw_feature_values[feat_name]
                if isinstance(val, (int, float, np.number)):
                    fval = float(val)
                    raw_val = round(fval, 4) if np.isfinite(fval) else None
                else:
                    raw_val = val
            else:
                enc_val = float(row_2d[0, idx])
                raw_val = round(enc_val, 4) if np.isfinite(enc_val) else None

            reasons.append(
                ReasonCode(
                    rank=rank_num,
                    feature=feat_name,
                    feature_value=raw_val,
                    shap_log_odds=round(float(shap_vec[idx]), 5),
                    description=format_plain_english_reason(feat_name, raw_val),
                )
            )
        return tuple(reasons)
