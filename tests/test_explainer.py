"""Unit tests for selective TreeSHAP explanations and plain-English reason mapping."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from src.data.synthetic import generate_synthetic_stream
from src.features.pipeline import engineer_temporal_features
from src.models.lgbm import LGBMParams, train_lightgbm_temporal
from src.models.preprocessing import TabularFeatureEncoder, extract_binary_target
from src.serving.explainer import SelectiveTreeShapExplainer, format_plain_english_reason


def test_selective_explainer_skips_auto_approve_and_explains_triage_and_block(
    tmp_path: Path,
) -> None:
    sample_path = tmp_path / "shap_sample.parquet"
    generate_synthetic_stream(sample_path, n_rows=1_500, seed=42)
    df = engineer_temporal_features(pl.read_parquet(sample_path))

    encoder = TabularFeatureEncoder().fit(df)
    x_mat = encoder.transform(df)
    y_vec = extract_binary_target(df)

    model = train_lightgbm_temporal(
        x_mat,
        y_vec,
        feature_names=encoder.feature_names,
        categorical_indices=encoder.categorical_indices,
        params=LGBMParams(n_estimators=40, num_leaves=15, min_child_samples=15, n_jobs=6),
        early_stopping_rounds=10,
    )

    explainer = SelectiveTreeShapExplainer(lgbm_model=model)

    # 1. AUTO_APPROVE must invoke 0 TreeSHAP computations.
    for row_idx in range(25):
        out = explainer.explain_if_flagged(decision="AUTO_APPROVE", x_row=x_mat[row_idx])
        assert out == ()
    assert explainer.explained_count == 0
    assert explainer.skipped_count == 25

    # 2. TRIAGE and AUTO_BLOCK must return top-3 plain-English reason codes.
    raw_row_dict = df.row(0, named=True)
    triage_reasons = explainer.explain_if_flagged(
        decision="TRIAGE",
        x_row=x_mat[0],
        raw_feature_values=raw_row_dict,
        top_k=3,
    )
    block_reasons = explainer.explain_if_flagged(
        decision="AUTO_BLOCK",
        x_row=x_mat[1],
        raw_feature_values=df.row(1, named=True),
        top_k=3,
    )

    assert explainer.explained_count == 2
    assert len(triage_reasons) == 3
    assert len(block_reasons) == 3
    assert [r.rank for r in triage_reasons] == [1, 2, 3]
    assert triage_reasons[0].shap_log_odds >= triage_reasons[1].shap_log_odds
    assert all(len(r.description) > 10 for r in triage_reasons)


def test_selective_explainer_rejects_auto_approve_in_allowed_decisions(tmp_path: Path) -> None:
    sample_path = tmp_path / "small.parquet"
    generate_synthetic_stream(sample_path, n_rows=600, seed=7)
    df = engineer_temporal_features(pl.read_parquet(sample_path))
    encoder = TabularFeatureEncoder().fit(df)
    model = train_lightgbm_temporal(
        encoder.transform(df),
        extract_binary_target(df),
        feature_names=encoder.feature_names,
        categorical_indices=encoder.categorical_indices,
        params=LGBMParams(n_estimators=15, num_leaves=7, min_child_samples=10, n_jobs=6),
    )

    with pytest.raises(ValueError, match="AUTO_APPROVE"):
        SelectiveTreeShapExplainer(
            lgbm_model=model,
            allowed_decisions=("AUTO_APPROVE", "TRIAGE"),
        )


def test_plain_english_reason_templates_cover_behavioral_families() -> None:
    assert "10m" in format_plain_english_reason("card_tx_count_10m", 4)
    assert "Unseen client device" in format_plain_english_reason("card_is_new_device", 1)
    assert "24h mean" in format_plain_english_reason("card_amt_ratio_to_24h_mean", 4.25)
    assert "since prior tx" in format_plain_english_reason("card_time_since_prev_tx_sec", 35.0)
