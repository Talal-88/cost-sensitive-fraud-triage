"""Non-ML heuristic rule baseline for payment fraud risk scoring and ablation benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

HIGH_RISK_EMAIL_DOMAINS: tuple[str, ...] = (
    "protonmail.com",
    "anonymous.org",
    "maildrop.cc",
)


@dataclass(frozen=True)
class HeuristicRuleBaseline:
    """Domain-rule payment fraud baseline combining amount, velocity, and ATO rules.

    Produces both continuous pseudo-probabilities in (0, 1) via a logistic link over
    additive rule points (for PR-AUC / ECE comparison) and deterministic binary flags
    at a configurable threshold (default 0.50).
    """

    high_amount_usd: float = 350.0
    extreme_amount_usd: float = 900.0
    rapid_gap_sec: float = 300.0
    burst_10m_count: int = 2
    burst_1h_count: int = 4
    spend_spike_ratio: float = 3.0
    long_distance_km: float = 180.0
    intercept: float = -4.35

    def _rule_score_expr(self, schema: pl.Schema) -> pl.Expr:
        score = pl.lit(self.intercept, dtype=pl.Float64)

        score = score + (
            pl.when(pl.col("TransactionAmt") >= self.high_amount_usd).then(2.20).otherwise(0.0)
        )
        score = score + (
            pl.when(pl.col("TransactionAmt") >= self.extreme_amount_usd).then(0.80).otherwise(0.0)
        )

        # Rapid velocity burst rules
        rapid_conds: list[pl.Expr] = []
        if "card_tx_count_10m" in schema:
            rapid_conds.append(pl.col("card_tx_count_10m") >= self.burst_10m_count)
        if "card_time_since_prev_tx_sec" in schema:
            rapid_conds.append(pl.col("card_time_since_prev_tx_sec") <= self.rapid_gap_sec)
        if rapid_conds:
            combined_rapid = rapid_conds[0]
            for extra in rapid_conds[1:]:
                combined_rapid = combined_rapid | extra
            score = score + pl.when(combined_rapid).then(2.10).otherwise(0.0)

        if "card_tx_count_1h" in schema:
            score = score + (
                pl.when(pl.col("card_tx_count_1h") >= self.burst_1h_count).then(1.00).otherwise(0.0)
            )

        if "card_amt_ratio_to_prior_mean" in schema:
            score = score + (
                pl.when(pl.col("card_amt_ratio_to_prior_mean") >= self.spend_spike_ratio)
                .then(1.50)
                .otherwise(0.0)
            )

        # Account takeover & risky channel indicators
        if "card_is_new_device" in schema:
            score = score + pl.when(pl.col("card_is_new_device") == 1).then(1.10).otherwise(0.0)
        if "card_is_new_email" in schema:
            score = score + pl.when(pl.col("card_is_new_email") == 1).then(1.30).otherwise(0.0)
        if "P_emaildomain" in schema:
            score = score + (
                pl.when(pl.col("P_emaildomain").is_in(HIGH_RISK_EMAIL_DOMAINS))
                .then(1.20)
                .otherwise(0.0)
            )
        if "dist1" in schema:
            score = score + (
                pl.when(pl.col("dist1").fill_null(0.0) >= self.long_distance_km)
                .then(0.70)
                .otherwise(0.0)
            )
        if "tx_is_night" in schema:
            score = score + pl.when(pl.col("tx_is_night") == 1).then(0.50).otherwise(0.0)

        return score

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        """Return 1D Float32 array of heuristic fraud risk scores in (0, 1)."""
        if df.is_empty():
            return np.empty(0, dtype=np.float32)
        if "TransactionAmt" not in df.columns:
            msg = "HeuristicRuleBaseline requires 'TransactionAmt' column"
            raise ValueError(msg)

        logits = (
            df.select(self._rule_score_expr(df.schema).alias("_logit"))
            .get_column("_logit")
            .to_numpy()
        )
        clipped = np.clip(logits, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-clipped))
        return np.ascontiguousarray(probs, dtype=np.float32)

    def predict_binary(self, df: pl.DataFrame, *, threshold: float = 0.50) -> np.ndarray:
        """Return 1D Int32 binary fraud flags at the specified score cutoff."""
        probs = self.predict_proba(df)
        return (probs >= float(threshold)).astype(np.int32)
