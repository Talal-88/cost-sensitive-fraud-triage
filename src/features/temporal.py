"""Causal entity key preparation, cyclical calendar signals, and point-in-time recency features."""

from __future__ import annotations

import math

import polars as pl

ACCOUNT_KEY_COL = "_account_key"
DEVICE_KEY_COL = "_device_key"
EMAIL_KEY_COL = "_email_key"
ADDR_KEY_COL = "_addr_key"
INTERNAL_KEY_COLUMNS: tuple[str, ...] = (
    ACCOUNT_KEY_COL,
    DEVICE_KEY_COL,
    EMAIL_KEY_COL,
    ADDR_KEY_COL,
)

RECENCY_FEATURE_COLUMNS: tuple[str, ...] = (
    "tx_hour_sin",
    "tx_hour_cos",
    "tx_is_night",
    "tx_day_of_week",
    "card_prior_tx_count",
    "card_is_first_tx",
    "card_time_since_prev_tx_sec",
    "account_prior_tx_count",
    "account_time_since_prev_tx_sec",
    "device_prior_tx_count",
    "device_time_since_prev_tx_sec",
)


def assert_strict_causal_order(df: pl.DataFrame) -> None:
    """Verify DataFrame is ordered non-decreasingly by (TransactionDT, TransactionID)."""
    if df.is_empty():
        msg = "Cannot engineer temporal features on an empty DataFrame"
        raise ValueError(msg)
    for required in ("TransactionID", "TransactionDT", "TransactionAmt", "card1"):
        if required not in df.columns:
            msg = f"Feature pipeline missing required column: '{required}'"
            raise ValueError(msg)

    order_check = df.select(
        (pl.col("TransactionDT").diff().drop_nulls() < 0).any().alias("dt_inversion"),
        ((pl.col("TransactionDT").diff() == 0) & (pl.col("TransactionID").diff() <= 0))
        .fill_null(False)
        .any()
        .alias("tie_id_inversion"),
    ).row(0, named=True)

    if bool(order_check["dt_inversion"]) or bool(order_check["tie_id_inversion"]):
        msg = (
            "Transactions must be sorted strictly by (TransactionDT, TransactionID) "
            "before computing point-in-time causal features."
        )
        raise ValueError(msg)


def attach_causal_entity_keys(lf: pl.LazyFrame, schema: pl.Schema) -> pl.LazyFrame:
    """Attach internal composite account and null-isolated entity keys.

    Null telemetry values (e.g., missing DeviceInfo, P_emaildomain, or addr1) are
    mapped to TransactionID-unique sentinels so missing values never pool unrelated
    customers into a single shared entity bucket.
    """
    tx_id_str = pl.col("TransactionID").cast(pl.String)

    card2_part = (
        pl.col("card2").fill_null(-1.0).cast(pl.Int32).cast(pl.String)
        if "card2" in schema
        else pl.lit("-1")
    )
    addr1_part = (
        pl.col("addr1").fill_null(-1.0).cast(pl.Int32).cast(pl.String)
        if "addr1" in schema
        else pl.lit("-1")
    )
    account_expr = pl.concat_str(
        [pl.col("card1").cast(pl.String), card2_part, addr1_part],
        separator="|",
    ).alias(ACCOUNT_KEY_COL)

    if "DeviceInfo" in schema:
        clean_dev = pl.col("DeviceInfo").cast(pl.String).str.strip_chars()
        device_expr = (
            pl.when(clean_dev.is_not_null() & (clean_dev != ""))
            .then(clean_dev)
            .otherwise(pl.concat_str([pl.lit("__null_dev_"), tx_id_str]))
            .alias(DEVICE_KEY_COL)
        )
    else:
        device_expr = pl.concat_str([pl.lit("__null_dev_"), tx_id_str]).alias(DEVICE_KEY_COL)

    if "P_emaildomain" in schema:
        clean_email = pl.col("P_emaildomain").cast(pl.String).str.strip_chars()
        email_expr = (
            pl.when(clean_email.is_not_null() & (clean_email != ""))
            .then(clean_email)
            .otherwise(pl.concat_str([pl.lit("__null_email_"), tx_id_str]))
            .alias(EMAIL_KEY_COL)
        )
    else:
        email_expr = pl.concat_str([pl.lit("__null_email_"), tx_id_str]).alias(EMAIL_KEY_COL)

    if "addr1" in schema:
        addr_expr = (
            pl.when(pl.col("addr1").is_not_null())
            .then(pl.col("addr1").cast(pl.Int32).cast(pl.String))
            .otherwise(pl.concat_str([pl.lit("__null_addr_"), tx_id_str]))
            .alias(ADDR_KEY_COL)
        )
    else:
        addr_expr = pl.concat_str([pl.lit("__null_addr_"), tx_id_str]).alias(ADDR_KEY_COL)

    return lf.with_columns(account_expr, device_expr, email_expr, addr_expr)


def add_recency_features(
    lf: pl.LazyFrame,
    *,
    cold_start_time_gap_sec: float = 604_800.0,
) -> pl.LazyFrame:
    """Compute cyclical time-of-day signals and past-only entity recency gaps."""
    two_pi_over_24 = 2.0 * math.pi / 24.0
    hour_frac_f64 = (pl.col("TransactionDT").cast(pl.Float64) % 86_400.0) / 3600.0
    cold_gap = pl.lit(cold_start_time_gap_sec, dtype=pl.Float32)

    lf = lf.with_columns(
        (hour_frac_f64 * two_pi_over_24).sin().cast(pl.Float32).alias("tx_hour_sin"),
        (hour_frac_f64 * two_pi_over_24).cos().cast(pl.Float32).alias("tx_hour_cos"),
        ((hour_frac_f64 >= 1.0) & (hour_frac_f64 <= 5.5)).cast(pl.Int32).alias("tx_is_night"),
        ((pl.col("TransactionDT") // 86_400) % 7).cast(pl.Int32).alias("tx_day_of_week"),
        pl.int_range(0, pl.len(), dtype=pl.Int32).over("card1").alias("card_prior_tx_count"),
        (pl.col("TransactionDT") - pl.col("TransactionDT").shift(1).over("card1"))
        .cast(pl.Float32)
        .fill_null(cold_gap)
        .alias("card_time_since_prev_tx_sec"),
        pl.int_range(0, pl.len(), dtype=pl.Int32)
        .over(ACCOUNT_KEY_COL)
        .alias("account_prior_tx_count"),
        (pl.col("TransactionDT") - pl.col("TransactionDT").shift(1).over(ACCOUNT_KEY_COL))
        .cast(pl.Float32)
        .fill_null(cold_gap)
        .alias("account_time_since_prev_tx_sec"),
        pl.int_range(0, pl.len(), dtype=pl.Int32)
        .over(DEVICE_KEY_COL)
        .alias("device_prior_tx_count"),
        (pl.col("TransactionDT") - pl.col("TransactionDT").shift(1).over(DEVICE_KEY_COL))
        .cast(pl.Float32)
        .fill_null(cold_gap)
        .alias("device_time_since_prev_tx_sec"),
    )

    return lf.with_columns(
        (pl.col("card_prior_tx_count") == 0).cast(pl.Int32).alias("card_is_first_tx"),
    )


def strip_internal_entity_keys(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Drop temporary internal composite/sentinel entity columns."""
    return lf.drop(list(INTERNAL_KEY_COLUMNS), strict=False)
