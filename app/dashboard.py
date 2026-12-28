"""Streamlit operational console for Cost-Sensitive Fraud Risk & Conformal Triage."""

from __future__ import annotations

import os
from typing import Any

import polars as pl
import streamlit as st
from src.config import load_policy
from src.runtime import get_process_rss_mb

from app.charts import (
    build_ablation_loss_chart,
    build_capacity_frontier_chart,
    build_drift_psi_chart,
    build_reliability_curve_chart,
    build_rolling_kpi_chart,
    build_shap_reason_chart,
)
from app.data_loader import (
    DashboardState,
    bootstrap_demo_artifacts,
    check_artifacts_ready,
    load_dashboard_state,
    simulate_capacity_what_if,
)

_DASHBOARD_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
        font-variant-numeric: tabular-nums;
    }
    .status-banner {
        padding: 12px 16px;
        border-radius: 6px;
        font-weight: 500;
        margin-bottom: 1rem;
        border-left: 5px solid;
    }
    .status-critical {
        background-color: #FEF2F2;
        border-left-color: #DC2626;
        color: #7F1D1D;
    }
    .status-warn {
        background-color: #FFFBEB;
        border-left-color: #D97706;
        color: #78350F;
    }
    .status-ok {
        background-color: #ECFDF5;
        border-left-color: #059669;
        color: #064E3B;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading calibrated models, conformal sets, and drift reports...")
def _cached_state(policy_path_str: str) -> DashboardState:
    return load_dashboard_state(policy_path_str or None)


def _render_sidebar(state: DashboardState) -> None:
    p = state.policy
    with st.sidebar:
        st.subheader("System & Policy Configuration")
        st.caption("Hardware-bounded local execution (zero external daemons)")
        rss_mb = get_process_rss_mb()
        st.markdown(
            f"- **CPU Thread Cap (`n_jobs`):** `{p.hardware.n_jobs}` (max `6`)\n"
            f"- **Current Process RSS:** `{rss_mb:.1f} / {p.hardware.max_ram_mb} MiB`\n"
            f"- **Active Calibrator:** `{state.stage_c.calibrator_method}`\n"
            f"- **Conformal Strategy:** `{state.stage_c.conformal_strategy}` "
            f"(`1 - alpha = {p.conformal.confidence_level:.0%}`)\n"
            f"- **Policy Review Cap:** `{p.triage.max_daily_review_rate * 100:.2f}%`\n"
            f"- **Online Hurdle:** `${state.stage_c.online_triage_hurdle_usd:.2f}`"
        )
        st.divider()
        st.subheader("Asymmetric Dollar Costs")
        st.markdown(
            f"- **Chargeback Fee:** `${p.costs.chargeback_fee_usd:.2f}`\n"
            f"- **Merchant Margin Rate:** `{p.costs.margin_rate * 100:.1f}%`\n"
            f"- **Analyst Review Cost:** `${p.costs.review_unit_cost_usd:.2f}`\n"
            f"- **Triage Residual Fraud:** `{p.costs.residual_fraud_rate * 100:.1f}%`"
        )
        if st.button("Reload Disk Artifacts", key="reload_artifacts_btn"):
            _cached_state.clear()
            st.rerun()


def _render_top_kpis(state: DashboardState) -> None:
    by_id = {r.system_id: r for r in state.stage_c.test_ablation}
    full_sys = by_id["calibrated_conformal_triage"]
    cov = state.stage_c.test_coverage
    m = state.live_metrics

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Net Savings vs. Heuristic (/100k Tx)",
        value=f"+${full_sys.net_savings_vs_heuristic_per_100k_usd:,.0f}",
        delta=f"{full_sys.manual_review_rate * 100:.2f}% Manual Review Load",
    )
    c2.metric(
        label="Realized Net Loss (/100k Tx)",
        value=f"${full_sys.loss_per_100k_tx_usd:,.0f}",
        delta=f"{full_sys.fraud_dollar_capture_rate * 100:.1f}% Fraud Dollars Captured",
    )
    c3.metric(
        label="Out-of-Time Conformal Coverage",
        value=f"{cov.marginal_coverage * 100:.2f}%",
        delta=f"{cov.fraud_class_coverage * 100:.2f}% Fraud Class Coverage",
    )
    latency_val = f"{m.p50_latency_ms:.2f} ms" if m.total_scored > 0 else "N/A"
    latency_sub = (
        f"p95 {m.p95_latency_ms:.2f} ms | SHAP {m.selective_shap_rate * 100:.1f}%"
        if m.total_scored > 0
        else "Run src.serving.replay"
    )
    c4.metric(
        label="Serving Median Latency (p50)",
        value=latency_val,
        delta=latency_sub,
    )


def _render_roi_and_simulator_tab(state: DashboardState) -> None:
    st.subheader("Out-of-Time 4-System Ablation Benchmark (Normalized per 100,000 Transactions)")
    ablation_rows = [
        {
            "Architecture": r.display_name,
            "PR-AUC": round(r.pr_auc, 4),
            "ECE": round(r.ece_uniform, 5),
            "Net Loss / 100k ($)": round(r.loss_per_100k_tx_usd, 0),
            "Net Savings ($)": round(r.net_savings_vs_heuristic_per_100k_usd, 0),
            "Fraud $ Captured (%)": round(r.fraud_dollar_capture_rate * 100.0, 2),
            "False Decline (%)": round(r.false_decline_rate * 100.0, 2),
            "Manual Review (%)": round(r.manual_review_rate * 100.0, 2),
        }
        for r in state.stage_c.test_ablation
    ]
    st.dataframe(pl.DataFrame(ablation_rows), hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(build_ablation_loss_chart(state.stage_c.test_ablation), width="stretch")

    st.divider()
    st.subheader("Interactive Analyst Review Capacity What-If Simulator")
    default_cap_pct = float(state.policy.triage.max_daily_review_rate * 100.0)
    selected_cap_pct = st.slider(
        "Daily Manual Review Capacity Cap (% of total transaction volume)",
        min_value=0.0,
        max_value=5.0,
        value=default_cap_pct,
        step=0.25,
        key="review_cap_pct_slider",
    )
    selected_cap_rate = float(selected_cap_pct) / 100.0
    sim_ledger, sim_hurdle = simulate_capacity_what_if(state, selected_cap_rate)
    heur_loss = state.stage_c.test_ablation[0].loss_per_100k_tx_usd
    sim_savings = heur_loss - sim_ledger.loss_per_100k_tx_usd

    with col_right:
        st.plotly_chart(
            build_capacity_frontier_chart(state.capacity_frontier, active_cap=selected_cap_rate),
            width="stretch",
        )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Simulated Net Loss / 100k", f"${sim_ledger.loss_per_100k_tx_usd:,.0f}")
    s2.metric("Simulated Net Savings", f"+${sim_savings:,.0f}")
    s3.metric("Actual Triage Queue Load", f"{sim_ledger.triage_rate * 100:.2f}%")
    hurdle_txt = "Disabled (0% cap)" if selected_cap_rate == 0.0 else f"${sim_hurdle:.2f}"
    s4.metric("Min Triage Dollar Benefit Hurdle", hurdle_txt)


def _render_calibration_tab(state: DashboardState) -> None:
    test_evals = state.stage_b.evaluations.get("test", {})
    col_chart, col_cov = st.columns([3, 2])
    with col_chart:
        st.plotly_chart(build_reliability_curve_chart(test_evals), width="stretch")

    with col_cov:
        cov = state.stage_c.test_coverage
        st.subheader("Split-Conformal Uncertainty Diagnostics")
        st.markdown(
            f"- **Target Confidence (`1 - alpha`):** `{cov.target_confidence * 100:.1f}%`\n"
            f"- **Empirical Marginal Coverage:** `{cov.marginal_coverage * 100:.2f}%`\n"
            f"- **Legitimate Class Coverage:** `{cov.legit_class_coverage * 100:.2f}%`\n"
            f"- **Fraud Class Coverage:** `{cov.fraud_class_coverage * 100:.2f}%`\n"
            f"- **Ambiguity Band (`{{Legit, Fraud}}`):** "
            f"`[{state.stage_c.fraud_inclusion_prob_threshold:.4f}, "
            f"{state.stage_c.legit_exclusion_prob_threshold:.4f}]`"
        )
        set_df = pl.DataFrame(
            [
                {
                    "Prediction Set": "{Legit}",
                    "Traffic Share (%)": round(cov.singleton_legit_rate * 100, 2),
                },
                {
                    "Prediction Set": "{Legit, Fraud}",
                    "Traffic Share (%)": round(cov.ambiguous_set_rate * 100, 2),
                },
                {
                    "Prediction Set": "{Fraud}",
                    "Traffic Share (%)": round(cov.singleton_fraud_rate * 100, 2),
                },
            ]
        )
        st.dataframe(set_df, hide_index=True)

    st.subheader("Stage B Ranking & Calibration Comparison (`test` Split)")
    cal_rows = [
        {
            "Model / Calibrator": name,
            "PR-AUC": round(m.pr_auc, 4),
            "ROC-AUC": round(m.roc_auc, 4),
            "Brier Score": round(m.brier_score, 5),
            "ECE (Uniform)": round(m.ece_uniform, 5),
            "ECE (Quantile)": round(m.ece_adaptive, 5),
            "Mean Predicted": round(m.mean_predicted_prob, 4),
            "Empirical Fraud": round(m.empirical_fraud_rate, 4),
        }
        for name, m in test_evals.items()
    ]
    st.dataframe(pl.DataFrame(cal_rows), hide_index=True)


def _render_triage_queue_tab(state: DashboardState) -> None:
    st.subheader("Priority Flagged Queue & Selective TreeSHAP Reason Inspector")
    filter_choice = st.selectbox(
        "Filter Queue by Decision Tier",
        options=["All Flagged (TRIAGE + AUTO_BLOCK)", "TRIAGE Only", "AUTO_BLOCK Only"],
        key="queue_decision_filter",
    )

    filtered: list[dict[str, Any]] = []
    for item in state.flagged_queue:
        dec = item["champion_decision"]
        if filter_choice == "TRIAGE Only" and dec != "TRIAGE":
            continue
        if filter_choice == "AUTO_BLOCK Only" and dec != "AUTO_BLOCK":
            continue
        filtered.append(item)

    if not filtered:
        st.info("No flagged transactions match the selected filter.")
        return

    queue_table = pl.DataFrame(
        [
            {
                "TransactionID": item["transaction_id"],
                "Decision": item["champion_decision"],
                "Amount ($)": round(item["tx_amount"], 2),
                "Fraud Prob": round(item["champion_prob"], 4),
                "Conformal Set": item["conformal_set"],
                "Expected Loss ($)": round(item["expected_loss_usd"], 2),
                "Shadow v2 Decision": item["challenger_decision"] or "N/A",
                "Latency (ms)": round(item["latency_ms"], 2),
            }
            for item in filtered
        ]
    )
    st.dataframe(queue_table, hide_index=True)

    tx_options = [item["transaction_id"] for item in filtered]
    chosen_tx_id = st.selectbox(
        "Inspect Flagged Transaction (Selective TreeSHAP Attributions)",
        options=tx_options,
        key="inspect_tx_id_select",
    )
    selected = next(item for item in filtered if item["transaction_id"] == chosen_tx_id)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Decision", selected["champion_decision"])
    d2.metric("Transaction Amount", f"${selected['tx_amount']:,.2f}")
    d3.metric("Calibrated Fraud Prob", f"{selected['champion_prob'] * 100:.2f}%")
    d4.metric("Chosen Action E[Loss]", f"${selected['expected_loss_usd']:,.2f}")

    reasons = selected.get("reason_codes", [])
    if reasons:
        st.plotly_chart(build_shap_reason_chart(reasons), width="stretch")
        for r in reasons:
            st.markdown(
                f"**#{r['rank']} — {r['description']}** "
                f"(`{r['feature']}={r['feature_value']}`, SHAP `{r['shap_log_odds']:+.4f}`)"
            )
    else:
        st.caption(
            "Run `uv run python -m src.serving.replay --limit 500` to populate live "
            "TreeSHAP attributions in the SQLite shadow store."
        )


def _render_shadow_tab(state: DashboardState) -> None:
    st.subheader("Champion v1 vs. Asynchronous Shadow Challenger v2 (`SQLite WAL`)")
    m = state.live_metrics
    sh = m.shadow

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Shadow Logged Transactions", f"{sh.shadow_evaluated_count:,}")
    k2.metric("Decision Agreement Rate", f"{sh.decision_agreement_rate * 100:.2f}%")
    k3.metric("Mean |p_v2 - p_v1|", f"{sh.mean_abs_prob_diff:.4f}")
    k4.metric("p95 / p99 Serving Latency", f"{m.p95_latency_ms:.2f} / {m.p99_latency_ms:.2f} ms")

    test_evals = state.stage_b.evaluations.get("test", {})
    cal_key = f"champion_lgbm_{state.stage_b.active_calibrator}"
    if cal_key in test_evals and "challenger_lgbm_calibrated" in test_evals:
        champ_m = test_evals[cal_key]
        chall_m = test_evals["challenger_lgbm_calibrated"]
        comp_df = pl.DataFrame(
            [
                {
                    "Role": f"Champion v1 ({cal_key})",
                    "Best Trees": state.stage_b.champion_best_iteration,
                    "OOT PR-AUC": round(champ_m.pr_auc, 4),
                    "OOT ROC-AUC": round(champ_m.roc_auc, 4),
                    "OOT Brier": round(champ_m.brier_score, 5),
                    "OOT ECE": round(champ_m.ece_uniform, 5),
                },
                {
                    "Role": "Shadow Challenger v2 (challenger_lgbm_calibrated)",
                    "Best Trees": state.stage_b.challenger_best_iteration,
                    "OOT PR-AUC": round(chall_m.pr_auc, 4),
                    "OOT ROC-AUC": round(chall_m.roc_auc, 4),
                    "OOT Brier": round(chall_m.brier_score, 5),
                    "OOT ECE": round(chall_m.ece_uniform, 5),
                },
            ]
        )
        st.dataframe(comp_df, hide_index=True)


def _render_drift_tab(state: DashboardState) -> None:
    drift = state.stage_d.drift
    css_class = {
        "CRITICAL": "status-critical",
        "WARN": "status-warn",
        "OK": "status-ok",
    }[drift.overall_status]
    st.markdown(
        f'<div class="status-banner {css_class}">'
        f"<strong>[{drift.overall_status}] Drift Monitor Status:</strong> {drift.alert_summary}"
        f"</div>",
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            build_drift_psi_chart(
                drift,
                warn_psi=state.policy.monitoring.psi_warn_threshold,
                critical_psi=state.policy.monitoring.psi_critical_threshold,
            ),
            width="stretch",
        )
    with c_right:
        st.plotly_chart(
            build_rolling_kpi_chart(state.stage_d.rolling_kpis),
            width="stretch",
        )

    signals = list(drift.feature_results)
    if drift.score_drift is not None:
        signals.insert(0, drift.score_drift)

    st.subheader("Feature & Score Distribution Shift Details")
    drift_table = pl.DataFrame(
        [
            {
                "Signal": r.feature,
                "Type": r.feature_kind,
                "Severity": r.severity,
                "PSI": round(r.psi, 4),
                "Norm. Wasserstein": (
                    round(r.normalized_wasserstein, 4)
                    if r.normalized_wasserstein is not None
                    else None
                ),
                "KS Statistic": round(r.ks_statistic, 4) if r.ks_statistic is not None else None,
                "Shift Summary": r.detail,
            }
            for r in signals
        ]
    )
    st.dataframe(drift_table, hide_index=True)

    st.subheader("Chronological Out-of-Time Replay Windows (`W1` - `W5`)")
    win_table = pl.DataFrame(
        [
            {
                "Window": w.window_label,
                "Rows": w.transaction_count,
                "Fraud (%)": round(w.empirical_fraud_rate * 100.0, 2),
                "Mean Pred (%)": round(w.mean_predicted_prob * 100.0, 2),
                "Coverage (%)": round(w.conformal_marginal_coverage * 100.0, 2),
                "Triage (%)": round(w.triage_rate * 100.0, 2),
                "Net Loss / 100k ($)": round(w.loss_per_100k_tx_usd, 0),
                "Fraud $ Captured (%)": round(w.fraud_dollar_capture_rate * 100.0, 1),
                "Score PSI": round(w.score_psi_vs_reference, 4),
            }
            for w in state.stage_d.rolling_kpis
        ]
    )
    st.dataframe(win_table, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Cost-Sensitive Fraud Risk & Conformal Triage Console",
        layout="wide",
    )
    st.markdown(_DASHBOARD_CSS, unsafe_allow_html=True)
    st.title("Cost-Sensitive Fraud Risk & Conformal Triage Console")
    st.caption(
        "Calibrated LightGBM + Split-Conformal Uncertainty Sets + Capacity-Capped Asymmetric "
        "Dollar Triage + Selective TreeSHAP & Out-of-Time Drift Monitoring"
    )

    policy_env = os.environ.get("POLICY_CONFIG_PATH", "")
    policy = load_policy(policy_env or None)
    ready, missing = check_artifacts_ready(policy)

    if not ready:
        st.warning(
            "Pipeline artifacts are not materialized yet. Run the CLI quickstart or "
            "initialize a 20,000-transaction synthetic demo below."
        )
        st.code(
            "uv run python -m src.data.pipeline --mode synthetic --n-rows 100000\n"
            "uv run python -m src.features.pipeline\n"
            "uv run python -m src.models.pipeline\n"
            "uv run python -m src.decision.pipeline\n"
            "uv run python -m src.serving.replay --limit 500\n"
            "uv run python -m src.monitoring.pipeline",
            language="powershell",
        )
        if st.button("Initialize 20,000-Row Synthetic Demo Artifacts", key="bootstrap_demo_btn"):
            with st.spinner("Running Stage A -> Stage D pipelines..."):
                bootstrap_demo_artifacts(policy=policy, n_rows=20_000, replay_limit=250)
                _cached_state.clear()
            st.rerun()
        st.caption(f"Missing files: {[p.name for p in missing]}")
        return

    state = _cached_state(policy_env)
    _render_sidebar(state)
    _render_top_kpis(state)

    tabs = st.tabs(
        [
            "ROI & Capacity Simulator",
            "Calibration & Conformal Sets",
            "Live Triage Queue & TreeSHAP",
            "Shadow Challenger v2",
            "Drift & Rolling KPIs",
        ]
    )
    with tabs[0]:
        _render_roi_and_simulator_tab(state)
    with tabs[1]:
        _render_calibration_tab(state)
    with tabs[2]:
        _render_triage_queue_tab(state)
    with tabs[3]:
        _render_shadow_tab(state)
    with tabs[4]:
        _render_drift_tab(state)


if __name__ == "__main__":
    main()
