"""Quantitative slice-level error analysis and failure-mode profiler on out-of-time traffic."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import CostMatrixConfig, EnginePolicy, load_policy
from src.decision.costs import (
    ACTION_APPROVE,
    ACTION_BLOCK,
    ACTION_TRIAGE,
    DECISION_TO_CODE,
    evaluate_realized_dollars,
)
from src.runtime import check_ram_budget, configure_thread_caps, release_memory


class ErrorModeBreakdown(BaseModel):
    """Decomposition of total realized out-of-time dollar loss across the 4 operational modes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_transactions: int
    total_fraud_transactions: int
    total_realized_loss_usd: float
    loss_per_100k_tx_usd: float
    missed_fraud_count: int
    missed_fraud_mean_amt_usd: float
    missed_fraud_mean_prob: float
    missed_fraud_chargeback_loss_usd: float
    missed_fraud_loss_share: float
    false_decline_count: int
    false_decline_mean_amt_usd: float
    false_decline_mean_prob: float
    false_decline_margin_loss_usd: float
    false_decline_loss_share: float
    triage_count: int
    triage_fraud_count: int
    triage_review_ops_cost_usd: float
    triage_residual_fraud_loss_usd: float
    triage_total_loss_share: float


class SlicePerformanceRow(BaseModel):
    """Realized risk, conformal uncertainty, and dollar-loss metrics on an evaluation slice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dimension: str
    slice_name: str
    transaction_count: int
    traffic_share: float
    empirical_fraud_rate: float
    mean_predicted_prob: float
    conformal_marginal_coverage: float
    ambiguous_set_rate: float
    triage_rate: float
    block_rate: float
    false_decline_rate: float
    fraud_event_capture_rate: float
    fraud_dollar_capture_rate: float
    missed_fraud_count: int
    loss_per_100k_tx_usd: float


class ErrorAnalysisReport(BaseModel):
    """Complete out-of-time failure-mode decomposition and multi-dimensional slice audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split_name: str
    error_breakdown: ErrorModeBreakdown
    ticket_size_slices: tuple[SlicePerformanceRow, ...]
    entity_history_slices: tuple[SlicePerformanceRow, ...]
    temporal_drift_slices: tuple[SlicePerformanceRow, ...]
    conformal_routing_slices: tuple[SlicePerformanceRow, ...]
    rss_mb: float


def _conformal_covered_mask(conformal_sets: list[str], y_true: np.ndarray) -> np.ndarray:
    """Return boolean mask indicating whether true label lies inside conformal prediction set."""
    covered = np.zeros(len(y_true), dtype=bool)
    for idx, (cset, label) in enumerate(zip(conformal_sets, y_true, strict=True)):
        if int(label) == 1:
            covered[idx] = cset in ("{Fraud}", "{Legit, Fraud}")
        else:
            covered[idx] = cset in ("{Legit}", "{Legit, Fraud}")
    return covered


def _compute_error_breakdown(
    action_codes: np.ndarray,
    y_true: np.ndarray,
    tx_amounts: np.ndarray,
    fraud_probs: np.ndarray,
    costs: CostMatrixConfig,
) -> ErrorModeBreakdown:
    ledger = evaluate_realized_dollars(action_codes, y_true, tx_amounts, costs)
    is_fraud = y_true == 1
    is_legit = y_true == 0
    approved = action_codes == ACTION_APPROVE
    triaged = action_codes == ACTION_TRIAGE
    blocked = action_codes == ACTION_BLOCK

    missed_mask = approved & is_fraud
    false_dec_mask = blocked & is_legit
    triaged_fraud_mask = triaged & is_fraud

    missed_cnt = int(np.sum(missed_mask))
    false_dec_cnt = int(np.sum(false_dec_mask))
    total_loss = max(ledger.total_realized_loss_usd, 1e-9)

    return ErrorModeBreakdown(
        total_transactions=len(y_true),
        total_fraud_transactions=int(np.sum(is_fraud)),
        total_realized_loss_usd=ledger.total_realized_loss_usd,
        loss_per_100k_tx_usd=ledger.loss_per_100k_tx_usd,
        missed_fraud_count=missed_cnt,
        missed_fraud_mean_amt_usd=(
            float(np.mean(tx_amounts[missed_mask])) if missed_cnt > 0 else 0.0
        ),
        missed_fraud_mean_prob=(
            float(np.mean(fraud_probs[missed_mask])) if missed_cnt > 0 else 0.0
        ),
        missed_fraud_chargeback_loss_usd=ledger.chargeback_loss_usd,
        missed_fraud_loss_share=ledger.chargeback_loss_usd / total_loss,
        false_decline_count=false_dec_cnt,
        false_decline_mean_amt_usd=(
            float(np.mean(tx_amounts[false_dec_mask])) if false_dec_cnt > 0 else 0.0
        ),
        false_decline_mean_prob=(
            float(np.mean(fraud_probs[false_dec_mask])) if false_dec_cnt > 0 else 0.0
        ),
        false_decline_margin_loss_usd=ledger.false_decline_margin_loss_usd,
        false_decline_loss_share=ledger.false_decline_margin_loss_usd / total_loss,
        triage_count=int(np.sum(triaged)),
        triage_fraud_count=int(np.sum(triaged_fraud_mask)),
        triage_review_ops_cost_usd=ledger.review_ops_cost_usd,
        triage_residual_fraud_loss_usd=ledger.triage_residual_fraud_loss_usd,
        triage_total_loss_share=(ledger.review_ops_cost_usd + ledger.triage_residual_fraud_loss_usd)
        / total_loss,
    )


def _evaluate_slice(
    *,
    dimension: str,
    slice_name: str,
    mask: np.ndarray,
    total_rows: int,
    action_codes: np.ndarray,
    y_true: np.ndarray,
    tx_amounts: np.ndarray,
    fraud_probs: np.ndarray,
    covered_mask: np.ndarray,
    ambiguous_mask: np.ndarray,
    costs: CostMatrixConfig,
) -> SlicePerformanceRow | None:
    count = int(np.sum(mask))
    if count == 0:
        return None

    sub_actions = action_codes[mask]
    sub_y = y_true[mask]
    sub_amt = tx_amounts[mask]
    sub_probs = fraud_probs[mask]
    ledger = evaluate_realized_dollars(sub_actions, sub_y, sub_amt, costs)

    fraud_mask = sub_y == 1
    n_fraud = int(np.sum(fraud_mask))
    missed_fraud = int(np.sum((sub_actions == ACTION_APPROVE) & fraud_mask))
    captured_events = n_fraud - missed_fraud
    event_capture_rate = float(captured_events) / float(n_fraud) if n_fraud > 0 else 1.0

    return SlicePerformanceRow(
        dimension=dimension,
        slice_name=slice_name,
        transaction_count=count,
        traffic_share=float(count) / float(total_rows),
        empirical_fraud_rate=float(np.mean(sub_y)),
        mean_predicted_prob=float(np.mean(sub_probs)),
        conformal_marginal_coverage=float(np.mean(covered_mask[mask])),
        ambiguous_set_rate=float(np.mean(ambiguous_mask[mask])),
        triage_rate=ledger.triage_rate,
        block_rate=ledger.block_rate,
        false_decline_rate=ledger.false_decline_rate,
        fraud_event_capture_rate=event_capture_rate,
        fraud_dollar_capture_rate=ledger.fraud_dollar_capture_rate,
        missed_fraud_count=missed_fraud,
        loss_per_100k_tx_usd=ledger.loss_per_100k_tx_usd,
    )


def _render_slice_table(rows: tuple[SlicePerformanceRow, ...]) -> list[str]:
    lines = [
        "| Slice | Share | Fraud % | Mean Pred % | Coverage % | Ambig. % | "
        "Triage % | Block % | False Decl. % | Fraud $ Capt. | Loss / 100k ($) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| **{r.slice_name}** (`n={r.transaction_count:,}`) | "
            f"{r.traffic_share * 100:5.1f}% | "
            f"{r.empirical_fraud_rate * 100:5.2f}% | "
            f"{r.mean_predicted_prob * 100:5.2f}% | "
            f"{r.conformal_marginal_coverage * 100:5.2f}% | "
            f"{r.ambiguous_set_rate * 100:5.1f}% | "
            f"{r.triage_rate * 100:4.2f}% | "
            f"{r.block_rate * 100:5.2f}% | "
            f"{r.false_decline_rate * 100:5.2f}% | "
            f"{r.fraud_dollar_capture_rate * 100:5.1f}% | "
            f"${r.loss_per_100k_tx_usd:,.0f} |"
        )
    return lines


def _render_error_analysis_markdown(report: ErrorAnalysisReport) -> str:
    eb = report.error_breakdown
    lines: list[str] = [
        "# Out-of-Time Error Analysis & Failure-Mode Profile (`test` Split)",
        "",
        f"- **Evaluated Out-of-Time Transactions:** `{eb.total_transactions:,}` "
        f"(`{eb.total_fraud_transactions:,}` ground-truth fraud events)",
        f"- **Normalized Realized Net Loss:** `${eb.loss_per_100k_tx_usd:,.0f}` per 100k tx "
        f"(`${eb.total_realized_loss_usd:,.2f}` total split loss)",
        f"- **Peak Verified Process RSS:** `{report.rss_mb:.1f} MiB`",
        "",
        "## 1. Realized Dollar-Loss Decomposition",
        "",
        "| Failure / Cost Mode | Events | Mean Ticket ($) | Mean `p_hat` | "
        "Realized Cost ($) | Share of Total Loss |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Missed Fraud (`AUTO_APPROVE` on Fraud)** | {eb.missed_fraud_count:,} | "
        f"${eb.missed_fraud_mean_amt_usd:,.2f} | {eb.missed_fraud_mean_prob:.4f} | "
        f"${eb.missed_fraud_chargeback_loss_usd:,.2f} | "
        f"{eb.missed_fraud_loss_share * 100:5.1f}% |",
        f"| **False Declines (`AUTO_BLOCK` on Legit)** | {eb.false_decline_count:,} | "
        f"${eb.false_decline_mean_amt_usd:,.2f} | {eb.false_decline_mean_prob:.4f} | "
        f"${eb.false_decline_margin_loss_usd:,.2f} | "
        f"{eb.false_decline_loss_share * 100:5.1f}% |",
        f"| **Triage Ops + Residual Fraud (`TRIAGE`)** | {eb.triage_count:,} "
        f"({eb.triage_fraud_count:,} fraud) | - | - | "
        f"${eb.triage_review_ops_cost_usd + eb.triage_residual_fraud_loss_usd:,.2f} | "
        f"{eb.triage_total_loss_share * 100:5.1f}% |",
        "",
        "## 2. Ticket-Size Tier Slices (Micro Card-Testing vs. High-Ticket Exposure)",
        "",
        *_render_slice_table(report.ticket_size_slices),
        "",
        "## 3. Entity History Slices (Cold-Start First Card Tx vs. Established Cards)",
        "",
        *_render_slice_table(report.entity_history_slices),
        "",
        "## 4. Temporal Drift Regime Slices (Early Pre-Drift vs. Late Concept-Drift OOT)",
        "",
        *_render_slice_table(report.temporal_drift_slices),
        "",
        "## 5. Conformal Prediction Set & Capacity-Cap Routing Slices",
        "",
        *_render_slice_table(report.conformal_routing_slices),
        "",
    ]
    return "\n".join(lines)


def run_error_analysis(
    *,
    policy: EnginePolicy | None = None,
    features_dir: Path | None = None,
    decision_dir: Path | None = None,
    output_dir: Path | None = None,
) -> ErrorAnalysisReport:
    """Profile out-of-time error modes and multi-dimensional performance slices via Polars."""
    active_policy = policy or load_policy()
    configure_thread_caps(active_policy.hardware.n_jobs)
    resolved = active_policy.paths.resolve_under()

    feat_file = (features_dir or resolved.features_dir) / "test.parquet"
    dec_file = (
        decision_dir or (resolved.artifacts_dir / "decision")
    ) / "test_triage_decisions.parquet"
    eval_out_dir = output_dir or (resolved.artifacts_dir / "evaluation")
    eval_out_dir.mkdir(parents=True, exist_ok=True)

    if not dec_file.is_file() or not feat_file.is_file():
        msg = (
            f"Error analysis requires {dec_file} and {feat_file}. "
            "Run Stage A, Stage B, and Stage C pipelines first."
        )
        raise FileNotFoundError(msg)

    dec_lf = pl.scan_parquet(dec_file).select(
        [
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "isFraud",
            "fraud_prob",
            "conformal_set",
            "decision",
        ]
    )
    feat_lf = pl.scan_parquet(feat_file).select(
        [
            "TransactionID",
            "card_is_first_tx",
        ]
    )
    joined_df = (
        dec_lf.join(feat_lf, on="TransactionID", how="left")
        .sort(["TransactionDT", "TransactionID"])
        .collect()
    )

    total_rows = len(joined_df)
    tx_amounts = joined_df.get_column("TransactionAmt").to_numpy().astype(np.float64)
    y_true = joined_df.get_column("isFraud").to_numpy().astype(np.int32)
    fraud_probs = joined_df.get_column("fraud_prob").to_numpy().astype(np.float64)
    conformal_sets = joined_df.get_column("conformal_set").to_list()
    decision_labels = joined_df.get_column("decision").to_list()
    action_codes = np.asarray(
        [DECISION_TO_CODE[d] for d in decision_labels],
        dtype=np.int32,
    )
    is_first_tx = joined_df.get_column("card_is_first_tx").fill_null(0).to_numpy().astype(np.int32)

    del joined_df
    release_memory()

    covered_mask = _conformal_covered_mask(conformal_sets, y_true)
    cset_arr = np.asarray(conformal_sets, dtype=object)
    ambiguous_mask = cset_arr == "{Legit, Fraud}"
    costs = active_policy.costs

    breakdown = _compute_error_breakdown(
        action_codes=action_codes,
        y_true=y_true,
        tx_amounts=tx_amounts,
        fraud_probs=fraud_probs,
        costs=costs,
    )

    common_kwargs = {
        "total_rows": total_rows,
        "action_codes": action_codes,
        "y_true": y_true,
        "tx_amounts": tx_amounts,
        "fraud_probs": fraud_probs,
        "covered_mask": covered_mask,
        "ambiguous_mask": ambiguous_mask,
        "costs": costs,
    }

    # 1. Ticket-size slices
    ticket_specs = (
        ("Micro (< $25)", tx_amounts < 25.0),
        ("Standard ($25 - $100)", (tx_amounts >= 25.0) & (tx_amounts < 100.0)),
        ("Elevated ($100 - $300)", (tx_amounts >= 100.0) & (tx_amounts < 300.0)),
        ("High-Ticket (>= $300)", tx_amounts >= 300.0),
    )
    ticket_rows = tuple(
        row
        for name, m in ticket_specs
        if (
            row := _evaluate_slice(
                dimension="ticket_size",
                slice_name=name,
                mask=m,
                **common_kwargs,
            )
        )
        is not None
    )

    # 2. Entity history slices (cold-start vs established)
    history_specs = (
        ("Cold-Start Card (First Seen Tx)", is_first_tx == 1),
        ("Established Card (>= 1 Prior Tx)", is_first_tx == 0),
    )
    history_rows = tuple(
        row
        for name, m in history_specs
        if (
            row := _evaluate_slice(
                dimension="entity_history",
                slice_name=name,
                mask=m,
                **common_kwargs,
            )
        )
        is not None
    )

    # 3. Temporal drift slices (first 50% vs second 50% of chronological OOT stream)
    midpoint = total_rows // 2
    idx_arr = np.arange(total_rows)
    temporal_specs = (
        ("Early OOT Window (Pre-Drift Half)", idx_arr < midpoint),
        ("Late OOT Window (Concept-Drift Half)", idx_arr >= midpoint),
    )
    temporal_rows = tuple(
        row
        for name, m in temporal_specs
        if (
            row := _evaluate_slice(
                dimension="temporal_regime",
                slice_name=name,
                mask=m,
                **common_kwargs,
            )
        )
        is not None
    )

    # 4. Conformal prediction set & capacity-overflow slices
    conformal_specs = (
        ("Singleton {Legit} Set", cset_arr == "{Legit}"),
        ("Singleton {Fraud} Set", cset_arr == "{Fraud}"),
        (
            "Ambiguous {Legit, Fraud} -> Priority TRIAGE",
            ambiguous_mask & (action_codes == ACTION_TRIAGE),
        ),
        (
            "Ambiguous {Legit, Fraud} -> Capacity Overflow Fallback",
            ambiguous_mask & (action_codes != ACTION_TRIAGE),
        ),
    )
    conformal_rows = tuple(
        row
        for name, m in conformal_specs
        if (
            row := _evaluate_slice(
                dimension="conformal_routing",
                slice_name=name,
                mask=m,
                **common_kwargs,
            )
        )
        is not None
    )

    rss_mb = check_ram_budget(active_policy.hardware.max_ram_mb)
    report = ErrorAnalysisReport(
        split_name="test",
        error_breakdown=breakdown,
        ticket_size_slices=ticket_rows,
        entity_history_slices=history_rows,
        temporal_drift_slices=temporal_rows,
        conformal_routing_slices=conformal_rows,
        rss_mb=rss_mb,
    )

    (eval_out_dir / "error_analysis.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (eval_out_dir / "ERROR_ANALYSIS_REPORT.md").write_text(
        _render_error_analysis_markdown(report),
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run slice-level out-of-time error analysis and failure-mode decomposition."
    )
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--decision-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--policy", type=Path, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    report = run_error_analysis(
        policy=policy,
        features_dir=args.features_dir,
        decision_dir=args.decision_dir,
        output_dir=args.output_dir,
    )
    eb = report.error_breakdown
    print(
        f"Error analysis complete ({eb.total_transactions:,} OOT rows | "
        f"Loss=${eb.loss_per_100k_tx_usd:,.0f}/100k | RSS {report.rss_mb:.1f} MiB):"
    )
    print(
        f"  - Missed fraud chargebacks : {eb.missed_fraud_count:>4,d} tx "
        f"(${eb.missed_fraud_chargeback_loss_usd:>9,.2f}, "
        f"{eb.missed_fraud_loss_share * 100:4.1f}% of loss)"
    )
    print(
        f"  - Legitimate false declines: {eb.false_decline_count:>4,d} tx "
        f"(${eb.false_decline_margin_loss_usd:>9,.2f}, "
        f"{eb.false_decline_loss_share * 100:4.1f}% of loss)"
    )
    print(
        f"  - Triage ops + residual    : {eb.triage_count:>4,d} tx "
        f"(${eb.triage_review_ops_cost_usd + eb.triage_residual_fraud_loss_usd:>9,.2f}, "
        f"{eb.triage_total_loss_share * 100:4.1f}% of loss)"
    )


if __name__ == "__main__":
    from src.evaluation.error_analysis import main as _cli_main

    _cli_main()
