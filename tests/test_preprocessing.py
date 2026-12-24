"""Unit tests for zero-Pandas Polars-to-Float32 feature matrix encoding."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest
from src.models.preprocessing import TabularFeatureEncoder, extract_binary_target


def test_encoder_excludes_ids_encodes_categoricals_and_preserves_nulls(tmp_path: Path) -> None:
    train_df = pl.DataFrame(
        {
            "TransactionID": pl.Series([1, 2, 3], dtype=pl.Int32),
            "TransactionDT": pl.Series([100, 200, 300], dtype=pl.Int32),
            "isFraud": pl.Series([0, 1, 0], dtype=pl.Int32),
            "TransactionAmt": pl.Series([25.5, 100.0, 50.0], dtype=pl.Float32),
            "dist1": pl.Series([10.0, None, 3.5], dtype=pl.Float32),
            "ProductCD": pl.Series(["W", "C", None], dtype=pl.String),
        }
    )

    encoder = TabularFeatureEncoder().fit(train_df)
    assert encoder.feature_names == ("TransactionAmt", "dist1", "ProductCD")
    assert encoder.categorical_columns == ("ProductCD",)
    assert encoder.categorical_indices == (2,)
    assert encoder.vocabularies["ProductCD"] == {"C": 1, "W": 2}

    eval_df = pl.DataFrame(
        {
            "TransactionID": pl.Series([4, 5], dtype=pl.Int32),
            "TransactionDT": pl.Series([400, 500], dtype=pl.Int32),
            "isFraud": pl.Series([0, 1], dtype=pl.Int32),
            "TransactionAmt": pl.Series([75.0, 12.0], dtype=pl.Float32),
            "dist1": pl.Series([None, 4.0], dtype=pl.Float32),
            "ProductCD": pl.Series(["UNSEEN_CODE", ""], dtype=pl.String),
        }
    )

    x_eval = encoder.transform(eval_df)
    assert x_eval.dtype == np.float32
    assert x_eval.flags["C_CONTIGUOUS"]
    assert x_eval.shape == (2, 3)

    # Unseen category -> 0.0; empty/null string -> NaN; missing numeric -> NaN
    assert x_eval[0, 0] == pytest.approx(75.0)
    assert np.isnan(x_eval[0, 1])
    assert x_eval[0, 2] == pytest.approx(0.0)
    assert np.isnan(x_eval[1, 2])

    # Verify joblib persistence round-trip
    artifact_path = tmp_path / "encoder.joblib"
    joblib.dump(encoder, artifact_path)
    reloaded = joblib.load(artifact_path)
    np.testing.assert_allclose(reloaded.transform(eval_df), x_eval, equal_nan=True)


def test_extract_binary_target_validates_values() -> None:
    df = pl.DataFrame({"isFraud": pl.Series([0, 1, 1, 0], dtype=pl.Int32)})
    y = extract_binary_target(df)
    assert y.dtype == np.int32
    assert y.tolist() == [0, 1, 1, 0]

    bad_df = pl.DataFrame({"isFraud": pl.Series([0, 2], dtype=pl.Int32)})
    with pytest.raises(ValueError, match="only"):
        extract_binary_target(bad_df)
