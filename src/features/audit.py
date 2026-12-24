"""Causal invariance auditor verifying zero temporal or target leakage in features."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import FeaturesConfig, load_policy
from src.data.synthetic import generate_synthetic_stream
from src.features.pipeline import engineer_temporal_features, engineered_feature_names
from src.features.spend import SpendPriors, fit_train_spend_priors


class CausalAuditReport(BaseModel):
    """Structured result of prefix, future-perturbation, and label-independence checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checked_rows: int
    cutoff_index: int
    feature_count: int
    prefix_truncation_invariant: bool
    future_perturbation_invariant: bool
    target_label_independent: bool
    violating_columns: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return (
            self.prefix_truncation_invariant
            and self.future_perturbation_invariant
            and self.target_label_independent
            and len(self.violating_columns) == 0
        )


def _diff_feature_columns(
    left: pl.DataFrame,
    right: pl.DataFrame,
    feature_cols: tuple[str, ...],
    *,
    float_atol: float = 1e-6,
    float_rtol: float = 1e-6,
) -> list[str]:
    """Compare feature columns exactly for integers and within 1e-6 SIMD ULP bounds for Float32."""
    violators: list[str] = []
    for col in feature_cols:
        l_ser = left[col]
        r_ser = right[col]
        if l_ser.dtype.is_float():
            if l_ser.null_count() != r_ser.null_count():
                violators.append(col)
                continue
            if not np.allclose(
                l_ser.to_numpy(),
                r_ser.to_numpy(),
                rtol=float_rtol,
                atol=float_atol,
                equal_nan=True,
            ):
                violators.append(col)
        elif not l_ser.equals(r_ser):
            violators.append(col)
    return violators


def audit_causal_invariance(
    df: pl.DataFrame,
    *,
    cutoff_index: int | None = None,
    features_cfg: FeaturesConfig | None = None,
    priors: SpendPriors | None = None,
    strict: bool = True,
) -> CausalAuditReport:
    """Prove point-in-time causality via prefix truncation, future mutation, and label flip."""
    n_rows = len(df)
    if n_rows < 10:
        msg = f"Need at least 10 rows for causal invariance audit, got {n_rows}"
        raise ValueError(msg)

    cfg = features_cfg or FeaturesConfig()
    feature_cols = engineered_feature_names(cfg)
    cutoff = cutoff_index if cutoff_index is not None else int(n_rows * 0.65)
    if not (1 <= cutoff < n_rows):
        msg = f"cutoff_index must be in [1, {n_rows - 1}], got {cutoff}"
        raise ValueError(msg)

    prefix_raw = df.slice(0, cutoff)
    active_priors = priors or fit_train_spend_priors(prefix_raw.lazy())

    full_engineered = engineer_temporal_features(df, features_cfg=cfg, priors=active_priors)
    baseline_prefix = full_engineered.slice(0, cutoff)

    # 1. Prefix truncation invariance: D[0:cutoff] engineered standalone == full[0:cutoff].
    truncated_engineered = engineer_temporal_features(
        prefix_raw,
        features_cfg=cfg,
        priors=active_priors,
    )
    truncation_violators = _diff_feature_columns(
        baseline_prefix,
        truncated_engineered,
        feature_cols,
    )

    # 2. Adversarial future-perturbation invariance: violently mutate D[cutoff:] and re-run.
    future_raw = df.slice(cutoff)
    future_mutations: list[pl.Expr] = [
        (pl.col("TransactionAmt") * 999.0 + 5000.0).cast(pl.Float32).alias("TransactionAmt"),
    ]
    if "DeviceInfo" in df.columns:
        future_mutations.append(pl.lit("__ADVERSARIAL_FUTURE_DEVICE__").alias("DeviceInfo"))
    if "P_emaildomain" in df.columns:
        future_mutations.append(pl.lit("adversarial-leak.org").alias("P_emaildomain"))
    if "addr1" in df.columns:
        future_mutations.append(
            (pl.col("addr1").fill_null(100.0) + 777.0).cast(pl.Float32).alias("addr1")
        )
    if "isFraud" in df.columns:
        future_mutations.append(pl.lit(1, dtype=pl.Int32).alias("isFraud"))

    perturbed_df = pl.concat(
        [prefix_raw, future_raw.with_columns(future_mutations)],
        how="vertical",
    )
    perturbed_prefix = engineer_temporal_features(
        perturbed_df,
        features_cfg=cfg,
        priors=active_priors,
    ).slice(0, cutoff)
    perturbation_violators = _diff_feature_columns(
        baseline_prefix,
        perturbed_prefix,
        feature_cols,
    )

    # 3. Target label independence: flipping isFraud must never alter any engineered feature.
    label_violators: list[str] = []
    if "isFraud" in df.columns:
        flipped_df = df.with_columns((1 - pl.col("isFraud")).cast(pl.Int32).alias("isFraud"))
        flipped_engineered = engineer_temporal_features(
            flipped_df,
            features_cfg=cfg,
            priors=active_priors,
        )
        label_violators = _diff_feature_columns(
            full_engineered,
            flipped_engineered,
            feature_cols,
        )

    all_violators = tuple(
        sorted({*truncation_violators, *perturbation_violators, *label_violators})
    )
    report = CausalAuditReport(
        checked_rows=n_rows,
        cutoff_index=cutoff,
        feature_count=len(feature_cols),
        prefix_truncation_invariant=(len(truncation_violators) == 0),
        future_perturbation_invariant=(len(perturbation_violators) == 0),
        target_label_independent=(len(label_violators) == 0),
        violating_columns=all_violators,
    )
    if strict and not report.passed:
        msg = f"Causal leakage detected in engineered features: {report.model_dump()}"
        raise RuntimeError(msg)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run mathematical future-perturbation & prefix-invariance leakage checks."
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=4_000,
        help="Synthetic stream rows to audit when --parquet is omitted.",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Optional chronological Parquet file to audit.",
    )
    parser.add_argument("--policy", type=Path, default=None, help="Optional policy YAML path.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)

    if args.parquet is not None:
        df = pl.read_parquet(args.parquet)
    else:
        with TemporaryDirectory() as tmp_dir:
            sample_path = Path(tmp_dir) / "audit_stream.parquet"
            generate_synthetic_stream(
                sample_path,
                n_rows=args.n_rows,
                seed=policy.project.random_seed,
                max_ram_mb=policy.hardware.max_ram_mb,
                n_jobs=policy.hardware.n_jobs,
            )
            df = pl.read_parquet(sample_path)

    report = audit_causal_invariance(
        df,
        features_cfg=policy.features,
        strict=True,
    )
    print(
        f"Causal audit PASSED across {report.feature_count} features on {report.checked_rows:,} "
        f"rows (cutoff={report.cutoff_index:,}, violators=0)."
    )


if __name__ == "__main__":
    main()
