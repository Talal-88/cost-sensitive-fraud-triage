"""Split-conformal prediction sets and capacity-constrained dollar-loss triage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.decision.ablation import (
        AblationRow,
        render_ablation_markdown_table,
        run_ablation_benchmark,
    )
    from src.decision.conformal import ConformalCoverageSummary, ConformalFraudPredictor
    from src.decision.costs import (
        DollarLedgerSummary,
        ExpectedLossTable,
        compute_expected_loss_table,
        evaluate_realized_dollars,
    )
    from src.decision.frontier import CapacityFrontierPoint, sweep_review_capacity_frontier
    from src.decision.pipeline import DecisionEngineBundle, StageCReport, run_decision_pipeline
    from src.decision.triage import (
        BatchTriageResult,
        CapacityConformalTriageRouter,
        SingleDecisionResult,
    )

__all__ = [
    "AblationRow",
    "BatchTriageResult",
    "CapacityConformalTriageRouter",
    "CapacityFrontierPoint",
    "ConformalCoverageSummary",
    "ConformalFraudPredictor",
    "DecisionEngineBundle",
    "DollarLedgerSummary",
    "ExpectedLossTable",
    "SingleDecisionResult",
    "StageCReport",
    "compute_expected_loss_table",
    "evaluate_realized_dollars",
    "render_ablation_markdown_table",
    "run_ablation_benchmark",
    "run_decision_pipeline",
    "sweep_review_capacity_frontier",
]


def __getattr__(name: str) -> Any:
    if name in {"AblationRow", "render_ablation_markdown_table", "run_ablation_benchmark"}:
        from src.decision import ablation

        return getattr(ablation, name)
    if name in {"ConformalCoverageSummary", "ConformalFraudPredictor"}:
        from src.decision import conformal

        return getattr(conformal, name)
    if name in {
        "DollarLedgerSummary",
        "ExpectedLossTable",
        "compute_expected_loss_table",
        "evaluate_realized_dollars",
    }:
        from src.decision import costs

        return getattr(costs, name)
    if name in {"CapacityFrontierPoint", "sweep_review_capacity_frontier"}:
        from src.decision import frontier

        return getattr(frontier, name)
    if name in {"DecisionEngineBundle", "StageCReport", "run_decision_pipeline"}:
        from src.decision import pipeline

        return getattr(pipeline, name)
    if name in {"BatchTriageResult", "CapacityConformalTriageRouter", "SingleDecisionResult"}:
        from src.decision import triage

        return getattr(triage, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
