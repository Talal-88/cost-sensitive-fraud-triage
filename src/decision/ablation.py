"""Four-system ablation benchmark comparing static cutoffs against conformal dollar triage."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.config import CostMatrixConfig
from src.decision.costs import (
    ACTION_APPROVE,
    ACTION_BLOCK,
    DollarLedgerSummary,
    compute_expected_loss_table,
    evaluate_realized_dollars,
)
from src.decision.triage import CapacityConformalTriageRouter
from src.models.metrics import evaluate_probabilistic_predictions


class AblationRow(BaseModel):
    """Single row of the 4-stage risk decision ablation table (normalized per 100k tx)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system_id: str
    display_name: str
    pr_auc: float
    roc_auc: float
    brier_score: float
    ece_uniform: float
    loss_per_100k_tx_usd: float
    net_savings_vs_heuristic_per_100k_usd: float
    net_savings_vs_unprotected_per_100k_usd: float
    manual_review_rate: float
    block_rate: float
    false_decline_rate: float
    fraud_dollar_capture_rate: float
    ledger: DollarLedgerSummary


def _static_cutoff_actions(probs: np.ndarray, cutoff: float = 0.50) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    return np.where(arr >= float(cutoff), ACTION_BLOCK, ACTION_APPROVE).astype(np.int32)


def run_ablation_benchmark(
    *,
    y_true: np.ndarray,
    tx_amounts: np.ndarray,
    heuristic_probs: np.ndarray,
    raw_lgbm_probs: np.ndarray,
    calibrated_lgbm_probs: np.ndarray,
    router: CapacityConformalTriageRouter,
    costs: CostMatrixConfig,
    split_name: str = "test",
) -> tuple[AblationRow, ...]:
    """Evaluate all four progressive risk decision architectures on the same split."""
    targets = np.asarray(y_true, dtype=np.int32).reshape(-1)
    amounts = np.asarray(tx_amounts, dtype=np.float32).reshape(-1)

    # (a) Non-ML Heuristic Rule Baseline @ 0.50 static cutoff
    heur_actions = _static_cutoff_actions(heuristic_probs, cutoff=0.50)
    # (b) Uncalibrated LightGBM @ 0.50 static cutoff
    raw_actions = _static_cutoff_actions(raw_lgbm_probs, cutoff=0.50)
    # (c) Calibrated Cost-Sensitive Binary Cutoff (0% manual review)
    cost_actions = compute_expected_loss_table(
        calibrated_lgbm_probs,
        amounts,
        costs,
    ).best_automated_actions()
    # (d) Full Calibrated + Conformal Capacity-Capped Triage Engine (<= cap% manual review)
    triage_batch = router.route_batch(calibrated_lgbm_probs, amounts)
    triage_actions = triage_batch.action_codes

    specs: tuple[tuple[str, str, np.ndarray, np.ndarray], ...] = (
        (
            "heuristic_050",
            "(a) Heuristic Rule Baseline @ 0.50 Cutoff",
            heuristic_probs,
            heur_actions,
        ),
        (
            "uncalibrated_lgbm_050",
            "(b) Uncalibrated LightGBM @ 0.50 Cutoff",
            raw_lgbm_probs,
            raw_actions,
        ),
        (
            "calibrated_cost_cutoff",
            "(c) Calibrated Cost-Sensitive Cutoff",
            calibrated_lgbm_probs,
            cost_actions,
        ),
        (
            "calibrated_conformal_triage",
            "(d) Full Calibrated + Conformal Triage Engine",
            calibrated_lgbm_probs,
            triage_actions,
        ),
    )

    ledgers: dict[str, DollarLedgerSummary] = {}
    prob_metrics = {}
    for sys_id, _, probs, actions in specs:
        ledgers[sys_id] = evaluate_realized_dollars(actions, targets, amounts, costs)
        prob_metrics[sys_id] = evaluate_probabilistic_predictions(
            targets,
            probs,
            model_name=sys_id,
            split_name=split_name,
        )

    baseline_loss_100k = ledgers["heuristic_050"].loss_per_100k_tx_usd
    n_tx = float(len(targets))
    unprotected_loss_100k = ledgers["heuristic_050"].gross_unprotected_fraud_loss_usd * (
        100_000.0 / n_tx
    )

    rows: list[AblationRow] = []
    for sys_id, label, _, _ in specs:
        ledger = ledgers[sys_id]
        pm = prob_metrics[sys_id]
        rows.append(
            AblationRow(
                system_id=sys_id,
                display_name=label,
                pr_auc=pm.pr_auc,
                roc_auc=pm.roc_auc,
                brier_score=pm.brier_score,
                ece_uniform=pm.ece_uniform,
                loss_per_100k_tx_usd=ledger.loss_per_100k_tx_usd,
                net_savings_vs_heuristic_per_100k_usd=baseline_loss_100k
                - ledger.loss_per_100k_tx_usd,
                net_savings_vs_unprotected_per_100k_usd=unprotected_loss_100k
                - ledger.loss_per_100k_tx_usd,
                manual_review_rate=ledger.triage_rate,
                block_rate=ledger.block_rate,
                false_decline_rate=ledger.false_decline_rate,
                fraud_dollar_capture_rate=ledger.fraud_dollar_capture_rate,
                ledger=ledger,
            )
        )
    return tuple(rows)


def render_ablation_markdown_table(rows: tuple[AblationRow, ...]) -> str:
    """Format the 4-system ablation benchmark as a Markdown table."""
    lines = [
        "| System Architecture | PR-AUC | ECE | Net Loss / 100k Tx ($) | "
        "Net Savings vs. Heuristic ($) | Fraud $ Captured | False Decline % | Manual Review % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sign = "+" if r.net_savings_vs_heuristic_per_100k_usd >= 0 else "-"
        abs_sav = abs(r.net_savings_vs_heuristic_per_100k_usd)
        lines.append(
            f"| {r.display_name} | {r.pr_auc:.4f} | {r.ece_uniform:.5f} | "
            f"${r.loss_per_100k_tx_usd:,.0f} | {sign}${abs_sav:,.0f} | "
            f"{r.fraud_dollar_capture_rate * 100:5.1f}% | "
            f"{r.false_decline_rate * 100:5.2f}% | "
            f"{r.manual_review_rate * 100:4.2f}% |"
        )
    return "\n".join(lines)
