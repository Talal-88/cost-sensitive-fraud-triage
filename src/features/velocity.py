"""Past-only rolling velocity aggregations across card, account, and device windows."""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.features.temporal import ACCOUNT_KEY_COL, DEVICE_KEY_COL

CAUSAL_TS_COL = "_causal_ts"
ONE_COUNT_COL = "_one_tx"


def velocity_feature_names(rolling_windows: dict[str, int]) -> tuple[str, ...]:
    """Return ordered list of velocity feature column names for configured windows."""
    cols: list[str] = []
    for label in rolling_windows:
        for entity in ("card", "account", "device"):
            cols.append(f"{entity}_tx_count_{label}")
            cols.append(f"{entity}_amt_sum_{label}")
    cols.extend(["card_burst_rate_ratio", "device_burst_rate_ratio"])
    return tuple(cols)


def add_velocity_features(
    lf: pl.LazyFrame,
    *,
    rolling_windows: dict[str, int],
) -> pl.LazyFrame:
    """Compute strictly past-only rolling counts, dollar sums, and burst acceleration ratios.

    Uses microsecond prefix tie-breaking within identical TransactionDT seconds paired
    with closed='left' rolling windows so:
      1. Prior transactions in [t - W, t) (including earlier arrivals in the same second)
         are included.
      2. The current transaction and all subsequent transactions are strictly excluded.
    """
    if not rolling_windows:
        msg = "rolling_windows must not be empty"
        raise ValueError(msg)

    tie_offset_us = pl.int_range(0, pl.len(), dtype=pl.Int64).over("TransactionDT")
    causal_ts_expr = pl.from_epoch(
        pl.col("TransactionDT").cast(pl.Int64) * 1_000_000 + tie_offset_us,
        time_unit="us",
    ).alias(CAUSAL_TS_COL)

    lf = lf.with_columns(
        causal_ts_expr,
        pl.lit(1, dtype=pl.Int32).alias(ONE_COUNT_COL),
    )

    entity_map: tuple[tuple[str, str], ...] = (
        ("card", "card1"),
        ("account", ACCOUNT_KEY_COL),
        ("device", DEVICE_KEY_COL),
    )

    rolling_exprs: list[pl.Expr] = []
    for label, duration_sec in rolling_windows.items():
        win_td = timedelta(seconds=int(duration_sec))
        for prefix, key_col in entity_map:
            rolling_exprs.append(
                pl.col(ONE_COUNT_COL)
                .rolling_sum_by(
                    by=CAUSAL_TS_COL,
                    window_size=win_td,
                    min_samples=0,
                    closed="left",
                )
                .over(key_col)
                .fill_null(0)
                .cast(pl.Int32)
                .alias(f"{prefix}_tx_count_{label}")
            )
            rolling_exprs.append(
                pl.col("TransactionAmt")
                .rolling_sum_by(
                    by=CAUSAL_TS_COL,
                    window_size=win_td,
                    min_samples=0,
                    closed="left",
                )
                .over(key_col)
                .fill_null(0.0)
                .clip(lower_bound=0.0)
                .cast(pl.Float32)
                .alias(f"{prefix}_amt_sum_{label}")
            )

    lf = lf.with_columns(rolling_exprs)

    window_items = list(rolling_windows.items())
    short_label, short_sec = window_items[0]
    long_label, long_sec = window_items[-1]
    short_hours = float(short_sec) / 3600.0
    long_hours = float(long_sec) / 3600.0

    card_short_rate = pl.col(f"card_tx_count_{short_label}").cast(pl.Float32) / short_hours
    card_long_rate = pl.col(f"card_tx_count_{long_label}").cast(pl.Float32) / long_hours
    dev_short_rate = pl.col(f"device_tx_count_{short_label}").cast(pl.Float32) / short_hours
    dev_long_rate = pl.col(f"device_tx_count_{long_label}").cast(pl.Float32) / long_hours

    lf = lf.with_columns(
        (card_short_rate / (card_long_rate + 0.05)).cast(pl.Float32).alias("card_burst_rate_ratio"),
        (dev_short_rate / (dev_long_rate + 0.05)).cast(pl.Float32).alias("device_burst_rate_ratio"),
    )

    return lf.drop([CAUSAL_TS_COL, ONE_COUNT_COL])
