"""Unit tests for point-in-time entity cardinality and unseen-attribute novelty signals."""

from __future__ import annotations

import polars as pl
import pytest
from src.features.cardinality import CARDINALITY_FEATURE_COLUMNS, add_cardinality_features
from src.features.temporal import attach_causal_entity_keys, strip_internal_entity_keys


def test_card_device_email_addr_cardinality_and_switch_flags() -> None:
    # Card 1001 sequence:
    # 0: Win10, gmail.com, addr=100 -> onboarding (0 prior, new=0)
    # 1: None,  None,      None     -> missing telemetry must NOT increment distinct counts!
    # 2: iOS,   proton.me, addr=250 -> switch from established profile (1 prior, new=1)
    # 3: iOS,   gmail.com, addr=250 -> repeat iOS/gmail/250 (2 prior, new=0)
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series([1, 2, 3, 4], dtype=pl.Int32),
            "TransactionDT": pl.Series([1000, 2000, 3000, 4000], dtype=pl.Int32),
            "TransactionAmt": pl.Series([25.0, 30.0, 140.0, 45.0], dtype=pl.Float32),
            "card1": pl.Series([1001, 1001, 1001, 1001], dtype=pl.Int32),
            "addr1": pl.Series([100.0, None, 250.0, 250.0], dtype=pl.Float32),
            "DeviceInfo": pl.Series(["Win10", None, "iOS", "iOS"], dtype=pl.String),
            "P_emaildomain": pl.Series(
                ["gmail.com", None, "proton.me", "gmail.com"], dtype=pl.String
            ),
        }
    )

    lf = attach_causal_entity_keys(df.lazy(), df.schema)
    lf = add_cardinality_features(lf)
    out = strip_internal_entity_keys(lf).collect()

    for col in CARDINALITY_FEATURE_COLUMNS:
        assert col in out.columns
        assert out.schema[col] in (pl.Float32, pl.Int32)
        assert out[col].null_count() == 0

    assert out["card_prior_distinct_device_count"].to_list() == [0, 1, 1, 2]
    assert out["card_is_new_device"].to_list() == [0, 0, 1, 0]

    assert out["card_prior_distinct_email_count"].to_list() == [0, 1, 1, 2]
    assert out["card_is_new_email"].to_list() == [0, 0, 1, 0]

    assert out["card_prior_distinct_addr_count"].to_list() == [0, 1, 1, 2]
    assert out["card_is_new_addr"].to_list() == [0, 0, 1, 0]


def test_device_cross_card_sharing_cardinality_excludes_null_devices() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": pl.Series([10, 11, 12, 13, 14], dtype=pl.Int32),
            "TransactionDT": pl.Series([100, 200, 300, 400, 500], dtype=pl.Int32),
            "TransactionAmt": pl.Series([15.0] * 5, dtype=pl.Float32),
            "card1": pl.Series([501, 501, 502, 503, 504], dtype=pl.Int32),
            "DeviceInfo": pl.Series(["EmuBot", "EmuBot", "EmuBot", None, None], dtype=pl.String),
        }
    )

    lf = attach_causal_entity_keys(df.lazy(), df.schema)
    lf = add_cardinality_features(lf)
    out = strip_internal_entity_keys(lf).collect()

    # EmuBot sees: row0 -> 0 prior cards; row1 -> 1 prior card (501); row2 -> 1 prior card (501);
    # null rows 3 & 4 -> 0 prior cards.
    assert out["device_prior_distinct_card_count"].to_list() == [0, 1, 1, 0, 0]
    assert out["device_card_diversity_ratio"].to_list() == pytest.approx([0.0, 1.0, 0.5, 0.0, 0.0])
