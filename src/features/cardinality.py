"""Point-in-time entity cardinality and unseen-attribute novelty signals."""

from __future__ import annotations

import polars as pl

from src.features.temporal import ADDR_KEY_COL, DEVICE_KEY_COL, EMAIL_KEY_COL

CARDINALITY_FEATURE_COLUMNS: tuple[str, ...] = (
    "card_prior_distinct_device_count",
    "card_is_new_device",
    "card_prior_distinct_email_count",
    "card_is_new_email",
    "card_prior_distinct_addr_count",
    "card_is_new_addr",
    "device_prior_distinct_card_count",
    "device_card_diversity_ratio",
)


def _prior_distinct_and_novelty_exprs(
    *,
    parent_col: str,
    attr_col: str,
    null_prefix: str,
    count_alias: str,
    novelty_alias: str,
) -> tuple[pl.Expr, pl.Expr, pl.Expr, str]:
    """Build vectorized O(N) causal expressions for prior distinct counts and switch flags."""
    first_flag_col = f"_first_{count_alias}"
    is_valid_attr = ~pl.col(attr_col).str.starts_with(null_prefix)
    is_first_pair = pl.int_range(0, pl.len(), dtype=pl.Int32).over([parent_col, attr_col]) == 0

    first_sight_expr = (
        pl.when(is_valid_attr & is_first_pair)
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias(first_flag_col)
    )

    prior_distinct_expr = (
        (pl.col(first_flag_col).cum_sum().shift(1))
        .over(parent_col)
        .fill_null(0)
        .cast(pl.Int32)
        .alias(count_alias)
    )

    novelty_expr = (
        ((pl.col(first_flag_col) == 1) & (pl.col(count_alias) > 0))
        .cast(pl.Int32)
        .alias(novelty_alias)
    )
    return first_sight_expr, prior_distinct_expr, novelty_expr, first_flag_col


def add_cardinality_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Compute strictly past-only device, email, billing-region, and cross-card cardinalities."""
    dev_first, dev_cnt, dev_new, dev_tmp = _prior_distinct_and_novelty_exprs(
        parent_col="card1",
        attr_col=DEVICE_KEY_COL,
        null_prefix="__null_dev_",
        count_alias="card_prior_distinct_device_count",
        novelty_alias="card_is_new_device",
    )
    em_first, em_cnt, em_new, em_tmp = _prior_distinct_and_novelty_exprs(
        parent_col="card1",
        attr_col=EMAIL_KEY_COL,
        null_prefix="__null_email_",
        count_alias="card_prior_distinct_email_count",
        novelty_alias="card_is_new_email",
    )
    ad_first, ad_cnt, ad_new, ad_tmp = _prior_distinct_and_novelty_exprs(
        parent_col="card1",
        attr_col=ADDR_KEY_COL,
        null_prefix="__null_addr_",
        count_alias="card_prior_distinct_addr_count",
        novelty_alias="card_is_new_addr",
    )

    # Multi-card sharing per valid device (null devices isolated via sentinel prefix).
    dev_card_tmp = "_first_dev_card_pair"
    valid_dev = ~pl.col(DEVICE_KEY_COL).str.starts_with("__null_dev_")
    first_dev_card_expr = (
        pl.when(
            valid_dev
            & (pl.int_range(0, pl.len(), dtype=pl.Int32).over([DEVICE_KEY_COL, "card1"]) == 0)
        )
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias(dev_card_tmp)
    )

    lf = lf.with_columns(dev_first, em_first, ad_first, first_dev_card_expr)

    dev_prior_tx = pl.int_range(0, pl.len(), dtype=pl.Int32).over(DEVICE_KEY_COL)
    lf = lf.with_columns(
        dev_cnt,
        em_cnt,
        ad_cnt,
        (pl.col(dev_card_tmp).cum_sum().shift(1))
        .over(DEVICE_KEY_COL)
        .fill_null(0)
        .cast(pl.Int32)
        .alias("device_prior_distinct_card_count"),
        dev_prior_tx.alias("_tmp_dev_prior_tx"),
    )

    lf = lf.with_columns(
        dev_new,
        em_new,
        ad_new,
        pl.when(pl.col("_tmp_dev_prior_tx") > 0)
        .then(
            pl.col("device_prior_distinct_card_count").cast(pl.Float32)
            / pl.col("_tmp_dev_prior_tx").cast(pl.Float32)
        )
        .otherwise(pl.lit(0.0, dtype=pl.Float32))
        .cast(pl.Float32)
        .alias("device_card_diversity_ratio"),
    )

    return lf.drop([dev_tmp, em_tmp, ad_tmp, dev_card_tmp, "_tmp_dev_prior_tx"])
