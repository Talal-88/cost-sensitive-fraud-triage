"""Stage B modeling & probability calibration pipeline (Heuristic, LightGBM, Calibrators)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import CalibratorMethod, EnginePolicy, load_policy
from src.features.spend import SpendPriors
from src.models.calibration import ProbabilityCalibrator, fit_all_calibrators
from src.models.heuristic import HeuristicRuleBaseline
from src.models.lgbm import (
    ModelRole,
    TrainedLGBMModel,
    challenger_params_from_policy,
    champion_params_from_policy,
    train_lightgbm_temporal,
)
from src.models.metrics import ModelEvalMetrics, evaluate_probabilistic_predictions
from src.models.preprocessing import TabularFeatureEncoder, extract_binary_target
from src.models.tuning import TuningResult, tune_lightgbm_optuna
from src.runtime import check_ram_budget, configure_thread_caps, release_memory

EVAL_SPLITS: tuple[str, ...] = ("calibration", "policy", "test")


@dataclass
class ModelBundle:
    """Self-contained inference artifact combining encoder, LightGBM booster, and calibrators."""

    role: ModelRole
    encoder: TabularFeatureEncoder
    lgbm_model: TrainedLGBMModel
    active_calibrator: CalibratorMethod
    calibrators: dict[CalibratorMethod, ProbabilityCalibrator]
    train_spend_priors: SpendPriors | None = None

    def predict_raw_proba(self, df: pl.DataFrame) -> np.ndarray:
        x_mat = self.encoder.transform(df)
        return self.lgbm_model.predict_raw_proba(x_mat)

    def predict_calibrated_from_matrix(
        self,
        x_matrix: np.ndarray,
        *,
        method: CalibratorMethod | None = None,
    ) -> np.ndarray:
        chosen = method or self.active_calibrator
        if chosen not in self.calibrators:
            msg = f"Calibrator '{chosen}' not available in bundle (have {list(self.calibrators)})"
            raise KeyError(msg)
        raw = self.lgbm_model.predict_raw_proba(x_matrix)
        return self.calibrators[chosen].predict(raw)

    def predict_calibrated_proba(
        self,
        df: pl.DataFrame,
        *,
        method: CalibratorMethod | None = None,
    ) -> np.ndarray:
        x_mat = self.encoder.transform(df)
        return self.predict_calibrated_from_matrix(x_mat, method=method)


class FeatureImportanceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    normalized_gain: float


class StageBReport(BaseModel):
    """Structured Stage B evaluation report across models, calibrators, and temporal splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active_calibrator: CalibratorMethod
    feature_count: int
    champion_best_iteration: int
    champion_inner_val_pr_auc: float
    challenger_best_iteration: int
    challenger_inner_val_pr_auc: float
    optuna_tuning: TuningResult | None
    top_feature_importances: tuple[FeatureImportanceEntry, ...]
    evaluations: dict[str, dict[str, ModelEvalMetrics]]
    champion_bundle_path: Path
    challenger_bundle_path: Path
    rss_mb: float


def _render_markdown_report(report: StageBReport) -> str:
    lines: list[str] = [
        "# Stage B — Modeling & Probability Calibration Report",
        "",
        f"- **Active Calibrator:** `{report.active_calibrator}`",
        f"- **Encoded Features:** `{report.feature_count}`",
        f"- **Champion Best Iteration:** `{report.champion_best_iteration}` "
        f"(inner-val PR-AUC `{report.champion_inner_val_pr_auc:.4f}`)",
        f"- **Challenger Best Iteration:** `{report.challenger_best_iteration}` "
        f"(inner-val PR-AUC `{report.challenger_inner_val_pr_auc:.4f}`)",
        f"- **Peak Verified Process RSS:** `{report.rss_mb:.1f} MiB`",
        "",
    ]

    for split_name in ("policy", "test"):
        if split_name not in report.evaluations:
            continue
        title = (
            "Out-of-Time Test & Drift Stream (`test`)"
            if split_name == "test"
            else "Held-Out Policy Split (`policy`)"
        )
        lines.extend(
            [
                f"## {title}",
                "",
                "| Model Variant | PR-AUC | ROC-AUC | Brier Score | ECE (Uniform) | "
                "ECE (Quantile) | Mean Pred | Empirical Fraud |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for variant_key, m in report.evaluations[split_name].items():
            lines.append(
                f"| `{variant_key}` | {m.pr_auc:.4f} | {m.roc_auc:.4f} | "
                f"{m.brier_score:.5f} | {m.ece_uniform:.5f} | {m.ece_adaptive:.5f} | "
                f"{m.mean_predicted_prob:.4f} | {m.empirical_fraud_rate:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Top 10 Champion Features (Normalized Gain)",
            "",
            "| Rank | Feature | Normalized Gain |",
            "| ---: | :--- | ---: |",
        ]
    )
    for idx, entry in enumerate(report.top_feature_importances[:10], start=1):
        lines.append(f"| {idx} | `{entry.feature}` | {entry.normalized_gain:.4f} |")
    lines.append("")
    return "\n".join(lines)


def _load_optional_spend_priors(features_dir: Path) -> SpendPriors | None:
    manifest_file = features_dir / "feature_manifest.json"
    if not manifest_file.is_file():
        return None
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    priors_dict = raw.get("train_spend_priors")
    return SpendPriors.model_validate(priors_dict) if isinstance(priors_dict, dict) else None


def run_modeling_pipeline(
    *,
    policy: EnginePolicy | None = None,
    features_dir: Path | None = None,
    output_dir: Path | None = None,
    tune_trials: int = 0,
) -> StageBReport:
    """Train Heuristic Baseline, Champion/Challenger LightGBM, and 3 post-hoc calibrators."""
    active_policy = policy or load_policy()
    configure_thread_caps(active_policy.hardware.n_jobs)
    resolved_paths = active_policy.paths.resolve_under()

    src_features_dir = features_dir or resolved_paths.features_dir
    models_out_dir = output_dir or (resolved_paths.artifacts_dir / "models")
    preds_out_dir = models_out_dir / "split_predictions"
    models_out_dir.mkdir(parents=True, exist_ok=True)
    preds_out_dir.mkdir(parents=True, exist_ok=True)

    for req_split in ("train", *EVAL_SPLITS):
        split_path = src_features_dir / f"{req_split}.parquet"
        if not split_path.is_file():
            msg = (
                f"Feature split missing: {split_path}. "
                "Run `uv run python -m src.features.pipeline` first."
            )
            raise FileNotFoundError(msg)

    spend_priors = _load_optional_spend_priors(src_features_dir)

    # 1. Fit encoder and train Champion v1 + Challenger v2 on chronological train split.
    train_df = pl.read_parquet(src_features_dir / "train.parquet")
    encoder = TabularFeatureEncoder().fit(train_df)
    x_train = encoder.transform(train_df)
    y_train = extract_binary_target(train_df)
    del train_df
    release_memory()

    tuning_result: TuningResult | None = None
    if tune_trials > 0:
        tuning_result = tune_lightgbm_optuna(
            x_train,
            y_train,
            categorical_indices=encoder.categorical_indices,
            n_trials=tune_trials,
            n_estimators=active_policy.models.n_estimators,
            early_stopping_rounds=active_policy.models.early_stopping_rounds,
            val_tail_fraction=active_policy.models.val_tail_fraction,
            n_jobs=active_policy.hardware.n_jobs,
            seed=active_policy.project.random_seed,
        )
        champ_params = tuning_result.best_params
    else:
        champ_params = champion_params_from_policy(active_policy)

    chall_params = challenger_params_from_policy(active_policy)

    champion_lgbm = train_lightgbm_temporal(
        x_train,
        y_train,
        feature_names=encoder.feature_names,
        categorical_indices=encoder.categorical_indices,
        params=champ_params,
        role="champion",
        val_tail_fraction=active_policy.models.val_tail_fraction,
        early_stopping_rounds=active_policy.models.early_stopping_rounds,
    )
    challenger_lgbm = train_lightgbm_temporal(
        x_train,
        y_train,
        feature_names=encoder.feature_names,
        categorical_indices=encoder.categorical_indices,
        params=chall_params,
        role="challenger",
        val_tail_fraction=active_policy.models.val_tail_fraction,
        early_stopping_rounds=active_policy.models.early_stopping_rounds,
    )
    del x_train, y_train
    release_memory()

    # 2. Fit Isotonic, Platt, and Venn-ABERS calibrators on held-out calibration (15%) split.
    cal_df = pl.read_parquet(src_features_dir / "calibration.parquet")
    x_cal = encoder.transform(cal_df)
    y_cal = extract_binary_target(cal_df)
    champ_raw_cal = champion_lgbm.predict_raw_proba(x_cal)
    chall_raw_cal = challenger_lgbm.predict_raw_proba(x_cal)
    del cal_df, x_cal
    release_memory()

    champ_calibrators = fit_all_calibrators(champ_raw_cal, y_cal)
    active_cal = active_policy.models.default_calibrator
    chall_calibrator = ProbabilityCalibrator(method=active_cal).fit(chall_raw_cal, y_cal)
    del champ_raw_cal, chall_raw_cal, y_cal
    release_memory()

    champion_bundle = ModelBundle(
        role="champion",
        encoder=encoder,
        lgbm_model=champion_lgbm,
        active_calibrator=active_cal,
        calibrators=champ_calibrators,
        train_spend_priors=spend_priors,
    )
    challenger_bundle = ModelBundle(
        role="challenger",
        encoder=encoder,
        lgbm_model=challenger_lgbm,
        active_calibrator=active_cal,
        calibrators={active_cal: chall_calibrator},
        train_spend_priors=spend_priors,
    )

    champ_path = models_out_dir / "champion_bundle.joblib"
    chall_path = models_out_dir / "challenger_bundle.joblib"
    joblib.dump(champion_bundle, champ_path, compress=3)
    joblib.dump(challenger_bundle, chall_path, compress=3)

    # 3. Evaluate across calibration, policy, and out-of-time test one split at a time.
    heuristic = HeuristicRuleBaseline()
    evaluations: dict[str, dict[str, ModelEvalMetrics]] = {}

    for split_name in EVAL_SPLITS:
        split_df = pl.read_parquet(src_features_dir / f"{split_name}.parquet")
        y_split = extract_binary_target(split_df)
        heur_prob = heuristic.predict_proba(split_df)

        x_split = encoder.transform(split_df)
        champ_raw = champion_lgbm.predict_raw_proba(x_split)
        champ_iso = champ_calibrators["isotonic"].predict(champ_raw)
        champ_platt = champ_calibrators["platt"].predict(champ_raw)
        champ_va = champ_calibrators["venn_abers"].predict(champ_raw)
        chall_cal = challenger_bundle.predict_calibrated_from_matrix(x_split)

        pred_frame = pl.DataFrame(
            {
                "TransactionID": split_df.get_column("TransactionID").cast(pl.Int32),
                "TransactionDT": split_df.get_column("TransactionDT").cast(pl.Int32),
                "TransactionAmt": split_df.get_column("TransactionAmt").cast(pl.Float32),
                "isFraud": split_df.get_column("isFraud").cast(pl.Int32),
                "heuristic_prob": pl.Series(heur_prob, dtype=pl.Float32),
                "champion_raw_prob": pl.Series(champ_raw, dtype=pl.Float32),
                "champion_isotonic_prob": pl.Series(champ_iso, dtype=pl.Float32),
                "champion_platt_prob": pl.Series(champ_platt, dtype=pl.Float32),
                "champion_venn_abers_prob": pl.Series(champ_va, dtype=pl.Float32),
                "challenger_calibrated_prob": pl.Series(chall_cal, dtype=pl.Float32),
            }
        )
        pred_frame.write_parquet(preds_out_dir / f"{split_name}.parquet", compression="zstd")

        variant_scores: dict[str, np.ndarray] = {
            "heuristic_baseline": heur_prob,
            "champion_lgbm_uncalibrated": champ_raw,
            "champion_lgbm_isotonic": champ_iso,
            "champion_lgbm_platt": champ_platt,
            "champion_lgbm_venn_abers": champ_va,
            "challenger_lgbm_calibrated": chall_cal,
        }
        evaluations[split_name] = {
            variant_name: evaluate_probabilistic_predictions(
                y_split,
                probs,
                model_name=variant_name,
                split_name=split_name,
            )
            for variant_name, probs in variant_scores.items()
        }

        del split_df, x_split, pred_frame, variant_scores
        release_memory()

    rss_mb = check_ram_budget(active_policy.hardware.max_ram_mb)
    top_feats = tuple(
        FeatureImportanceEntry(feature=name, normalized_gain=gain)
        for name, gain in champion_lgbm.top_feature_importances(top_k=15)
    )

    report = StageBReport(
        active_calibrator=active_cal,
        feature_count=len(encoder.feature_names),
        champion_best_iteration=champion_lgbm.best_iteration,
        champion_inner_val_pr_auc=champion_lgbm.inner_val_pr_auc,
        challenger_best_iteration=challenger_lgbm.best_iteration,
        challenger_inner_val_pr_auc=challenger_lgbm.inner_val_pr_auc,
        optuna_tuning=tuning_result,
        top_feature_importances=top_feats,
        evaluations=evaluations,
        champion_bundle_path=champ_path,
        challenger_bundle_path=chall_path,
        rss_mb=rss_mb,
    )

    (models_out_dir / "stage_b_evaluation.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (models_out_dir / "stage_b_report.md").write_text(
        _render_markdown_report(report),
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage B fraud modeling (Heuristic, LightGBM, and Calibration)."
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="Directory containing Stage A feature-enriched Parquet splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for serialized model bundles and evaluation reports.",
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        default=0,
        help="Optional number of sequential Optuna tuning trials (default 0 uses policy preset).",
    )
    parser.add_argument("--policy", type=Path, default=None, help="Optional policy YAML path.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    report = run_modeling_pipeline(
        policy=policy,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        tune_trials=args.tune_trials,
    )

    test_metrics = report.evaluations["test"]
    heur_m = test_metrics["heuristic_baseline"]
    raw_m = test_metrics["champion_lgbm_uncalibrated"]
    cal_key = f"champion_lgbm_{report.active_calibrator}"
    cal_m = test_metrics[cal_key]

    print(
        f"Stage B complete (features={report.feature_count}, "
        f"champ_trees={report.champion_best_iteration}, RSS {report.rss_mb:.1f} MiB):"
    )
    print(
        f"  - Heuristic Baseline (OOT test) : PR-AUC={heur_m.pr_auc:.4f} | "
        f"Brier={heur_m.brier_score:.5f} | ECE={heur_m.ece_uniform:.5f}"
    )
    print(
        f"  - Raw LightGBM       (OOT test) : PR-AUC={raw_m.pr_auc:.4f} | "
        f"Brier={raw_m.brier_score:.5f} | ECE={raw_m.ece_uniform:.5f}"
    )
    print(
        f"  - Calibrated ({report.active_calibrator:<10s}) : PR-AUC={cal_m.pr_auc:.4f} | "
        f"Brier={cal_m.brier_score:.5f} | ECE={cal_m.ece_uniform:.5f}"
    )


if __name__ == "__main__":
    from src.models.pipeline import main as _cli_main

    _cli_main()
