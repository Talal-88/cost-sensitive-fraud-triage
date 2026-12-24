"""Leak-free historical entity spend ratios, z-scores, and telemetry missingness indicators."""

from __future__ import annotations

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from src.features.temporal import ACCOUNT_KEY_COL

SPEND_FEATURE_COLUMNS: tuple[str, ...] = (
    "log_transaction_amt",
    "tx_amt_cents",
    "tx_amt_is_round_dollar",
    "card_prior_amt_mean",
    "card_amt_ratio_to_prior_mean",
    "card_amt_diff_from_prior_mean",
    "card_amt_zscore_prior",
    "card_amt_ratio_to_24h_mean",
    "account_prior_amt_mean",
    "account_amt_ratio_to_prior_mean",
    "dist1_is_missing",
    "device_is_missing",
    "email_is_missing",
)


class SpendPriors(BaseModel):
    """Global spend priors fitted exclusively on the chronological train split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean_amt: float = Field(gt=0.0)
    std_amt: float = Field(gt=0.0)


def fit_train_spend_priors(train_lf: pl.LazyFrame) -> SpendPriors:
    """Compute global TransactionAmt mean and std lazily from the train split only."""
    stats = (
        train_lf.select(
            pl.col("TransactionAmt").cast(pl.Float64).mean().alias("mean_amt"),
            pl.col("TransactionAmt").cast(pl.Float64).std().alias("std_amt"),
        )
        .collect()
        .row(0, named=True)
    )
    mean_val = float(stats["mean_amt"] or 50.0)
    std_val = float(stats["std_amt"] or 50.0)
    return SpendPriors(
        mean_amt=max(mean_val, 1.0),
        std_amt=max(std_val, 1.0),
    )


def add_spend_features(
    lf: pl.LazyFrame,
    schema: pl.Schema,
    *,
    priors: SpendPriors,
    smoothing_weight: float = 5.0,
) -> pl.LazyFrame:
    """Add Bayesian-smoothed historical entity spend baselines, ratios, and missingness flags."""
    w0 = float(smoothing_weight)
    m0 = float(priors.mean_amt)
    second_moment_prior = m0 * m0 + float(priors.std_amt) ** 2

    amt_f64 = pl.col("TransactionAmt").cast(pl.Float64)
    amt_sq_f64 = amt_f64 * amt_f64

    card_n = pl.int_range(0, pl.len(), dtype=pl.Int64).over("card1").cast(pl.Float64)
    card_prior_sum = (amt_f64.cum_sum().shift(1)).over("card1").fill_null(0.0)
    card_prior_sq_sum = (amt_sq_f64.cum_sum().shift(1)).over("card1").fill_null(0.0)

    card_mean_f64 = (card_prior_sum + w0 * m0) / (card_n + w0)
    card_e_x2_f64 = (card_prior_sq_sum + w0 * second_moment_prior) / (card_n + w0)
    card_std_f64 = (card_e_x2_f64 - card_mean_f64 * card_mean_f64).clip(lower_bound=1.0).sqrt()

    acct_n = pl.int_range(0, pl.len(), dtype=pl.Int64).over(ACCOUNT_KEY_COL).cast(pl.Float64)
    acct_prior_sum = (amt_f64.cum_sum().shift(1)).over(ACCOUNT_KEY_COL).fill_null(0.0)
    acct_mean_f64 = (acct_prior_sum + w0 * m0) / (acct_n + w0)

    lf = lf.with_columns(
        pl.col("TransactionAmt").log1p().cast(pl.Float32).alias("log_transaction_amt"),
        (pl.col("TransactionAmt") - pl.col("TransactionAmt").floor())
        .round(2)
        .cast(pl.Float32)
        .alias("tx_amt_cents"),
        ((pl.col("TransactionAmt") - pl.col("TransactionAmt").round(0)).abs() < 1e-3)
        .cast(pl.Int32)
        .alias("tx_amt_is_round_dollar"),
        card_mean_f64.cast(pl.Float32).alias("card_prior_amt_mean"),
        (amt_f64 / card_mean_f64.clip(lower_bound=1.0))
        .cast(pl.Float32)
        .alias("card_amt_ratio_to_prior_mean"),
        (amt_f64 - card_mean_f64).cast(pl.Float32).alias("card_amt_diff_from_prior_mean"),
        ((amt_f64 - card_mean_f64) / card_std_f64).cast(pl.Float32).alias("card_amt_zscore_prior"),
        acct_mean_f64.cast(pl.Float32).alias("account_prior_amt_mean"),
        (amt_f64 / acct_mean_f64.clip(lower_bound=1.0))
        .cast(pl.Float32)
        .alias("account_amt_ratio_to_prior_mean"),
    )

    # Inspect lazy schema dynamically so add_spend_features runs standalone or after velocity.
    current_schema = lf.collect_schema()
    if "card_amt_sum_24h" in current_schema and "card_tx_count_24h" in current_schema:
        mean_24h_expr = (
            pl.col("card_amt_sum_24h").cast(pl.Float64)
            + w0 * pl.col("card_prior_amt_mean").cast(pl.Float64)
        ) / (pl.col("card_tx_count_24h").cast(pl.Float64) + w0)
        ratio_24h_expr = (
            (pl.col("TransactionAmt").cast(pl.Float64) / mean_24h_expr.clip(lower_bound=1.0))
            .cast(pl.Float32)
            .alias("card_amt_ratio_to_24h_mean")
        )
    else:
        ratio_24h_expr = pl.col("card_amt_ratio_to_prior_mean").alias("card_amt_ratio_to_24h_mean")

    dist_missing_expr = (
        pl.col("dist1").is_null().cast(pl.Int32).alias("dist1_is_missing")
        if "dist1" in schema
        else pl.lit(1, dtype=pl.Int32).alias("dist1_is_missing")
    )
    dev_missing_expr = (
        (
            pl.col("DeviceInfo").is_null()
            | (pl.col("DeviceInfo").cast(pl.String).str.strip_chars() == "")
        )
        .cast(pl.Int32)
        .alias("device_is_missing")
        if "DeviceInfo" in schema
        else pl.lit(1, dtype=pl.Int32).alias("device_is_missing")
    )
    email_missing_expr = (
        (
            pl.col("P_emaildomain").is_null()
            | (pl.col("P_emaildomain").cast(pl.String).str.strip_chars() == "")
        )
        .cast(pl.Int32)
        .alias("email_is_missing")
        if "P_emaildomain" in schema
        else pl.lit(1, dtype=pl.Int32).alias("email_is_missing")
    )

    return lf.with_columns(ratio_24h_expr, dist_missing_expr, dev_missing_expr, email_missing_expr)
