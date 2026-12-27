"""Rolling chronological window tracker for financial KPIs, calibration, and conformal coverage."""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import brier_score_loss

from src.config import CostMatrixConfig
from src.decision.costs import DECISION_TO_CODE, evaluate_realized_dollars
from src.models.metrics import compute_reliability_bins
from src.monitoring.drift import compute_numeric_psi


class WindowKPISnapshot(BaseModel):
    """Business, calibration, and conformal health snapshot over one chronological window."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_index: int
    window_label: str
    start_dt: int
    end_dt: int
    transaction_count: int
    empirical_fraud_rate: float
    mean_predicted_prob: float
    brier_score: float
    ece_uniform: float
    conformal_marginal_coverage: float
    ambiguous_set_rate: float
    approve_rate: float
    triage_rate: float
    block_rate: float
    loss_per_100k_tx_usd: float
    savings_vs_unprotected_per_100k_usd: float
    fraud_dollar_capture_rate: float
    false_decline_rate: float
    score_psi_vs_reference: float


def evaluate_rolling_window_kpis(
    decisions_df: pl.DataFrame,
    *,
    costs: CostMatrixConfig,
    n_windows: int = 5,
    reference_scores: np.ndarray | None = None,
) -> tuple[WindowKPISnapshot, ...]:
    """Slice a chronologically ordered decision stream into windows and compute KPIs."""
    if n_windows < 1:
        msg = f"n_windows must be >= 1, got {n_windows}"
        raise ValueError(msg)
    required = {
        "TransactionDT",
        "TransactionAmt",
        "isFraud",
        "fraud_prob",
        "conformal_set",
        "decision",
    }
    missing = sorted(required - set(decisions_df.columns))
    if missing:
        msg = f"decisions_df missing required KPI columns: {missing}"
        raise ValueError(msg)

    total_rows = len(decisions_df)
    if total_rows < n_windows * 5:
        msg = f"Need at least {n_windows * 5} rows for {n_windows} windows, got {total_rows}"
        raise ValueError(msg)

    ordered = decisions_df.sort("TransactionDT")
    bounds = np.linspace(0, total_rows, n_windows + 1, dtype=int)

    snapshots: list[WindowKPISnapshot] = []
    for w_idx in range(n_windows):
        start_i = int(bounds[w_idx])
        end_i = int(bounds[w_idx + 1])
        win_df = ordered.slice(start_i, end_i - start_i)
        n_win = len(win_df)

        dts = win_df.get_column("TransactionDT")
        amounts = win_df.get_column("TransactionAmt").to_numpy()
        y_true = win_df.get_column("isFraud").to_numpy()
        probs = np.clip(win_df.get_column("fraud_prob").to_numpy(), 1e-6, 1.0 - 1e-6)
        sets = win_df.get_column("conformal_set").to_list()
        dec_labels = win_df.get_column("decision").to_list()

        action_codes = np.array([DECISION_TO_CODE[d] for d in dec_labels], dtype=np.int32)
        ledger = evaluate_realized_dollars(action_codes, y_true, amounts, costs)

        unprotected_100k = ledger.gross_unprotected_fraud_loss_usd * (100_000.0 / float(n_win))
        _, ece_uni = compute_reliability_bins(y_true, probs, n_bins=10, strategy="uniform")
        brier = float(brier_score_loss(y_true, probs))

        covered_flags = [
            (y == 0 and s in ("{Legit}", "{Legit, Fraud}"))
            or (y == 1 and s in ("{Fraud}", "{Legit, Fraud}"))
            for y, s in zip(y_true.tolist(), sets, strict=True)
        ]
        marginal_cov = float(np.mean(covered_flags))
        ambig_rate = float(sum(1 for s in sets if s == "{Legit, Fraud}")) / float(n_win)

        score_psi = (
            compute_numeric_psi(reference_scores, probs)
            if reference_scores is not None and len(reference_scores) > 0
            else 0.0
        )

        snapshots.append(
            WindowKPISnapshot(
                window_index=w_idx + 1,
                window_label=f"W{w_idx + 1}",
                start_dt=int(dts.min()),  # type: ignore[arg-type]
                end_dt=int(dts.max()),  # type: ignore[arg-type]
                transaction_count=n_win,
                empirical_fraud_rate=round(float(np.mean(y_true)), 6),
                mean_predicted_prob=round(float(np.mean(probs)), 6),
                brier_score=round(brier, 6),
                ece_uniform=round(ece_uni, 6),
                conformal_marginal_coverage=round(marginal_cov, 6),
                ambiguous_set_rate=round(ambig_rate, 6),
                approve_rate=round(ledger.approve_rate, 6),
                triage_rate=round(ledger.triage_rate, 6),
                block_rate=round(ledger.block_rate, 6),
                loss_per_100k_tx_usd=round(ledger.loss_per_100k_tx_usd, 2),
                savings_vs_unprotected_per_100k_usd=round(
                    unprotected_100k - ledger.loss_per_100k_tx_usd, 2
                ),
                fraud_dollar_capture_rate=round(ledger.fraud_dollar_capture_rate, 6),
                false_decline_rate=round(ledger.false_decline_rate, 6),
                score_psi_vs_reference=round(score_psi, 6),
            )
        )

    return tuple(snapshots)


def snapshots_to_polars(snapshots: tuple[WindowKPISnapshot, ...]) -> pl.DataFrame:
    """Convert rolling KPI snapshots into a 32-bit numeric Polars DataFrame."""
    return pl.DataFrame(
        {
            "window_index": pl.Series([s.window_index for s in snapshots], dtype=pl.Int32),
            "window_label": pl.Series([s.window_label for s in snapshots], dtype=pl.String),
            "start_dt": pl.Series([s.start_dt for s in snapshots], dtype=pl.Int32),
            "end_dt": pl.Series([s.end_dt for s in snapshots], dtype=pl.Int32),
            "transaction_count": pl.Series(
                [s.transaction_count for s in snapshots], dtype=pl.Int32
            ),
            "empirical_fraud_rate": pl.Series(
                [s.empirical_fraud_rate for s in snapshots], dtype=pl.Float32
            ),
            "mean_predicted_prob": pl.Series(
                [s.mean_predicted_prob for s in snapshots], dtype=pl.Float32
            ),
            "brier_score": pl.Series([s.brier_score for s in snapshots], dtype=pl.Float32),
            "ece_uniform": pl.Series([s.ece_uniform for s in snapshots], dtype=pl.Float32),
            "conformal_marginal_coverage": pl.Series(
                [s.conformal_marginal_coverage for s in snapshots], dtype=pl.Float32
            ),
            "ambiguous_set_rate": pl.Series(
                [s.ambiguous_set_rate for s in snapshots], dtype=pl.Float32
            ),
            "approve_rate": pl.Series([s.approve_rate for s in snapshots], dtype=pl.Float32),
            "triage_rate": pl.Series([s.triage_rate for s in snapshots], dtype=pl.Float32),
            "block_rate": pl.Series([s.block_rate for s in snapshots], dtype=pl.Float32),
            "loss_per_100k_tx_usd": pl.Series(
                [s.loss_per_100k_tx_usd for s in snapshots], dtype=pl.Float32
            ),
            "savings_vs_unprotected_per_100k_usd": pl.Series(
                [s.savings_vs_unprotected_per_100k_usd for s in snapshots], dtype=pl.Float32
            ),
            "fraud_dollar_capture_rate": pl.Series(
                [s.fraud_dollar_capture_rate for s in snapshots], dtype=pl.Float32
            ),
            "false_decline_rate": pl.Series(
                [s.false_decline_rate for s in snapshots], dtype=pl.Float32
            ),
            "score_psi_vs_reference": pl.Series(
                [s.score_psi_vs_reference for s in snapshots], dtype=pl.Float32
            ),
        }
    )
