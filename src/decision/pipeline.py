"""Stage C pipeline: conformal calibration, policy capacity tuning, and 4-system ablation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import CalibratorMethod, ConformalStrategy, EnginePolicy, load_policy
from src.decision.ablation import (
    AblationRow,
    render_ablation_markdown_table,
    run_ablation_benchmark,
)
from src.decision.conformal import (
    CODE_TO_SET_LABEL,
    ConformalCoverageSummary,
    ConformalFraudPredictor,
)
from src.decision.costs import CODE_TO_DECISION
from src.decision.triage import CapacityConformalTriageRouter, SingleDecisionResult
from src.models.pipeline import ModelBundle
from src.runtime import check_ram_budget, configure_thread_caps, release_memory


@dataclass
class DecisionEngineBundle:
    """Serialized conformal + dollar-optimal triage policy artifact for online serving."""

    calibrator_method: CalibratorMethod
    conformal: ConformalFraudPredictor
    router: CapacityConformalTriageRouter

    def score_and_decide_single(
        self,
        model_bundle: ModelBundle,
        single_row_df: pl.DataFrame,
    ) -> SingleDecisionResult:
        """Score a single-row DataFrame with Champion and return 3-way conformal decision."""
        if len(single_row_df) != 1:
            msg = f"Expected single-row DataFrame, got {len(single_row_df)} rows"
            raise ValueError(msg)
        prob = float(
            model_bundle.predict_calibrated_proba(
                single_row_df,
                method=self.calibrator_method,
            )[0]
        )
        tx_amount = float(single_row_df.get_column("TransactionAmt")[0])
        return self.router.route_single(fraud_prob=prob, tx_amount=tx_amount)


class StageCReport(BaseModel):
    """Structured Stage C conformal coverage, policy threshold, and ablation report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    calibrator_method: CalibratorMethod
    conformal_strategy: ConformalStrategy
    alpha: float
    max_daily_review_rate: float
    fraud_inclusion_prob_threshold: float
    legit_exclusion_prob_threshold: float
    online_triage_hurdle_usd: float
    policy_coverage: ConformalCoverageSummary
    test_coverage: ConformalCoverageSummary
    policy_ablation: tuple[AblationRow, ...]
    test_ablation: tuple[AblationRow, ...]
    bundle_path: Path
    test_decisions_parquet_path: Path
    rss_mb: float


def _render_stage_c_markdown(report: StageCReport) -> str:
    cov = report.test_coverage
    lines: list[str] = [
        "# Stage C — Conformal Prediction & Dollar-Optimal Triage Report",
        "",
        f"- **Calibrator:** `{report.calibrator_method}`",
        f"- **Conformal Strategy:** `{report.conformal_strategy}` "
        f"(`1 - alpha = {1.0 - report.alpha:.0%}`)",
        f"- **Conformal Ambiguity Band (`{{Legit, Fraud}}`):** "
        f"`[{report.fraud_inclusion_prob_threshold:.4f}, "
        f"{report.legit_exclusion_prob_threshold:.4f}]`",
        f"- **Daily Review Capacity Cap:** `{report.max_daily_review_rate * 100:.2f}%` "
        f"(Policy-tuned online benefit hurdle `${report.online_triage_hurdle_usd:.2f}`)",
        f"- **Out-of-Time Empirical Coverage (`test`):** "
        f"Marginal `{cov.marginal_coverage * 100:.2f}%` | "
        f"Legit `{cov.legit_class_coverage * 100:.2f}%` | "
        f"Fraud `{cov.fraud_class_coverage * 100:.2f}%`",
        f"- **Out-of-Time Set Composition (`test`):** "
        f"`{{Legit}}={cov.singleton_legit_rate * 100:.1f}%` | "
        f"`{{Legit, Fraud}}={cov.ambiguous_set_rate * 100:.1f}%` | "
        f"`{{Fraud}}={cov.singleton_fraud_rate * 100:.1f}%`",
        f"- **Peak Verified Process RSS:** `{report.rss_mb:.1f} MiB`",
        "",
        "## Out-of-Time Test & Drift Stream (`test`) — 4-System Ablation (per 100k Tx)",
        "",
        render_ablation_markdown_table(report.test_ablation),
        "",
        "## Held-Out Policy Split (`policy`) — 4-System Ablation (per 100k Tx)",
        "",
        render_ablation_markdown_table(report.policy_ablation),
        "",
    ]
    return "\n".join(lines)


def run_decision_pipeline(
    *,
    policy: EnginePolicy | None = None,
    predictions_dir: Path | None = None,
    output_dir: Path | None = None,
    calibrator_override: CalibratorMethod | None = None,
    strategy_override: ConformalStrategy | None = None,
) -> StageCReport:
    """Fit conformal sets on Calibration, tune hurdle on Policy, and run OOT ablation."""
    active_policy = policy or load_policy()
    configure_thread_caps(active_policy.hardware.n_jobs)
    resolved_paths = active_policy.paths.resolve_under()

    src_preds_dir = predictions_dir or (
        resolved_paths.artifacts_dir / "models" / "split_predictions"
    )
    decision_out_dir = output_dir or (resolved_paths.artifacts_dir / "decision")
    decision_out_dir.mkdir(parents=True, exist_ok=True)

    for req_split in ("calibration", "policy", "test"):
        split_file = src_preds_dir / f"{req_split}.parquet"
        if not split_file.is_file():
            msg = (
                f"Stage B split predictions missing: {split_file}. "
                "Run `uv run python -m src.models.pipeline` first."
            )
            raise FileNotFoundError(msg)

    cal_method = calibrator_override or active_policy.models.default_calibrator
    prob_col = f"champion_{cal_method}_prob"
    strategy = strategy_override or active_policy.conformal.strategy

    # 1. Fit Split-Conformal predictor strictly on Calibration (15%) split.
    cal_df = pl.read_parquet(src_preds_dir / "calibration.parquet")
    conformal = ConformalFraudPredictor(
        alpha=active_policy.conformal.alpha,
        strategy=strategy,
        n_jobs=active_policy.hardware.n_jobs,
        random_state=active_policy.project.random_seed,
    ).fit(
        cal_df.get_column(prob_col).to_numpy(),
        cal_df.get_column("isFraud").to_numpy(),
    )
    del cal_df
    release_memory()

    # 2. Tune online triage capacity hurdle on Policy (10%) split & run Policy ablation.
    policy_df = pl.read_parquet(src_preds_dir / "policy.parquet")
    policy_probs = policy_df.get_column(prob_col).to_numpy()
    policy_amts = policy_df.get_column("TransactionAmt").to_numpy()
    policy_y = policy_df.get_column("isFraud").to_numpy()

    router = CapacityConformalTriageRouter(
        conformal=conformal,
        costs=active_policy.costs,
        max_review_rate=active_policy.triage.max_daily_review_rate,
    ).fit_policy(policy_probs, policy_amts)

    policy_cov = conformal.evaluate_coverage(policy_probs, policy_y)
    policy_ablation = run_ablation_benchmark(
        y_true=policy_y,
        tx_amounts=policy_amts,
        heuristic_probs=policy_df.get_column("heuristic_prob").to_numpy(),
        raw_lgbm_probs=policy_df.get_column("champion_raw_prob").to_numpy(),
        calibrated_lgbm_probs=policy_probs,
        router=router,
        costs=active_policy.costs,
        split_name="policy",
    )
    del policy_df, policy_probs, policy_amts, policy_y
    release_memory()

    # 3. Evaluate on untouched Out-of-Time Test & Drift Stream (15%) and persist decisions.
    test_df = pl.read_parquet(src_preds_dir / "test.parquet")
    test_probs = test_df.get_column(prob_col).to_numpy()
    test_amts = test_df.get_column("TransactionAmt").to_numpy()
    test_y = test_df.get_column("isFraud").to_numpy()

    test_cov = conformal.evaluate_coverage(test_probs, test_y)
    test_ablation = run_ablation_benchmark(
        y_true=test_y,
        tx_amounts=test_amts,
        heuristic_probs=test_df.get_column("heuristic_prob").to_numpy(),
        raw_lgbm_probs=test_df.get_column("champion_raw_prob").to_numpy(),
        calibrated_lgbm_probs=test_probs,
        router=router,
        costs=active_policy.costs,
        split_name="test",
    )

    test_batch = router.route_batch(test_probs, test_amts)
    decisions_df = pl.DataFrame(
        {
            "TransactionID": test_df.get_column("TransactionID").cast(pl.Int32),
            "TransactionDT": test_df.get_column("TransactionDT").cast(pl.Int32),
            "TransactionAmt": test_df.get_column("TransactionAmt").cast(pl.Float32),
            "isFraud": test_df.get_column("isFraud").cast(pl.Int32),
            "fraud_prob": pl.Series(test_probs, dtype=pl.Float32),
            "conformal_set": pl.Series(
                [CODE_TO_SET_LABEL[int(c)] for c in test_batch.conformal_set_codes],
                dtype=pl.String,
            ),
            "decision": pl.Series(
                [CODE_TO_DECISION[int(a)] for a in test_batch.action_codes],
                dtype=pl.String,
            ),
            "expected_loss_approve_usd": pl.Series(
                test_batch.expected_loss_approve, dtype=pl.Float32
            ),
            "expected_loss_triage_usd": pl.Series(
                test_batch.expected_loss_triage, dtype=pl.Float32
            ),
            "expected_loss_block_usd": pl.Series(test_batch.expected_loss_block, dtype=pl.Float32),
            "expected_loss_chosen_usd": pl.Series(
                test_batch.expected_loss_chosen, dtype=pl.Float32
            ),
            "triage_dollar_benefit_usd": pl.Series(
                test_batch.triage_dollar_benefit, dtype=pl.Float32
            ),
        }
    )
    decisions_parquet_path = decision_out_dir / "test_triage_decisions.parquet"
    decisions_df.write_parquet(decisions_parquet_path, compression="zstd")

    del test_df, decisions_df, test_batch, test_probs, test_amts, test_y
    release_memory()

    bundle = DecisionEngineBundle(
        calibrator_method=cal_method,
        conformal=conformal,
        router=router,
    )
    bundle_path = decision_out_dir / "conformal_triage_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    rss_mb = check_ram_budget(active_policy.hardware.max_ram_mb)
    report = StageCReport(
        calibrator_method=cal_method,
        conformal_strategy=strategy,
        alpha=active_policy.conformal.alpha,
        max_daily_review_rate=active_policy.triage.max_daily_review_rate,
        fraud_inclusion_prob_threshold=conformal.fraud_inclusion_threshold,
        legit_exclusion_prob_threshold=conformal.legit_exclusion_threshold,
        online_triage_hurdle_usd=router.online_triage_hurdle_usd_,
        policy_coverage=policy_cov,
        test_coverage=test_cov,
        policy_ablation=policy_ablation,
        test_ablation=test_ablation,
        bundle_path=bundle_path,
        test_decisions_parquet_path=decisions_parquet_path,
        rss_mb=rss_mb,
    )

    (decision_out_dir / "stage_c_ablation.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (decision_out_dir / "stage_c_report.md").write_text(
        _render_stage_c_markdown(report),
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Stage C conformal prediction, capacity-capped triage, and 4-system ablation."
        )
    )
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--calibrator",
        choices=("isotonic", "platt", "venn_abers"),
        default=None,
        help="Optional override for post-hoc probability calibrator.",
    )
    parser.add_argument(
        "--strategy",
        choices=("mondrian", "mapie_lac"),
        default=None,
        help="Optional override for split-conformal strategy.",
    )
    parser.add_argument("--policy", type=Path, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    report = run_decision_pipeline(
        policy=policy,
        predictions_dir=args.predictions_dir,
        output_dir=args.output_dir,
        calibrator_override=args.calibrator,
        strategy_override=args.strategy,
    )

    print(
        f"Stage C complete (strategy={report.conformal_strategy}, "
        f"calibrator={report.calibrator_method}, "
        f"OOT coverage={report.test_coverage.marginal_coverage * 100:.2f}%, "
        f"RSS {report.rss_mb:.1f} MiB):"
    )
    for row in report.test_ablation:
        print(
            f"  {row.display_name:<47s} | "
            f"Loss/100k=${row.loss_per_100k_tx_usd:>9,.0f} | "
            f"Savings=${row.net_savings_vs_heuristic_per_100k_usd:>+9,.0f} | "
            f"Review={row.manual_review_rate * 100:4.2f}%"
        )


if __name__ == "__main__":
    from src.decision.pipeline import main as _cli_main

    _cli_main()
