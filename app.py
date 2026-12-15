"""Streamlit + Plotly executive triage & SHAP explainability dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import main as generate_data_main
from src.model import (
    ALL_FEATURES,
    BUNDLE_PATH,
    DATA_PATH,
    METRICS_PATH,
    explain_single_ticket,
    train_and_evaluate,
)

st.set_page_config(
    page_title="Support SLA Escalation Radar",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }
    .hero-header {
        background: linear-gradient(135deg, #111827 0%, #0F172A 60%, #1E293B 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #38BDF8;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.82rem;
        color: #38BDF8;
        margin-top: 0.35rem;
    }
    .insight-box {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-left: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.85rem;
    }
    .risk-badge-high {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.16);
        color: #FCA5A5;
        border: 1px solid #EF4444;
        border-radius: 999px;
        padding: 0.35rem 0.95rem;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .risk-badge-med {
        display: inline-block;
        background-color: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
        border: 1px solid #F59E0B;
        border-radius: 999px;
        padding: 0.35rem 0.95rem;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .risk-badge-low {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid #10B981;
        border-radius: 999px;
        padding: 0.35rem 0.95rem;
        font-weight: 700;
        font-size: 1.05rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#111827",
    font=dict(color="#F8FAFC", family="sans-serif"),
    margin=dict(l=24, r=24, t=42, b=24),
)


@st.cache_resource
def load_bundle() -> dict[str, Any]:
    return joblib.load(BUNDLE_PATH)


@st.cache_data
def load_metrics() -> dict[str, Any]:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_kpi_card(label: str, value: str, delta: str) -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta">{delta}</div>'
        f"</div>"
    )


def main() -> None:
    if not Path(BUNDLE_PATH).exists() or not Path(METRICS_PATH).exists():
        with st.spinner("First-run setup: generating dataset and training XGBoost + SHAP artifacts..."):
            if not Path(DATA_PATH).exists():
                generate_data_main()
            train_and_evaluate()

    bundle = load_bundle()
    metrics = load_metrics()

    ds = metrics["dataset"]
    lr_m = metrics["models"]["logistic_regression"]
    xgb_m = metrics["models"]["xgboost"]
    rec_thr = metrics["recommended_threshold"]

    # Header
    st.markdown(
        """
        <div class="hero-header">
            <h1 class="hero-title">Support SLA Escalation &amp; Breach Early-Warning Radar</h1>
            <p class="hero-sub">
                Intake-time B2B SaaS triage scoring with imbalance-aware XGBoost and additive SHAP explainability
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    pr_lift = xgb_m["pr_auc"] - lr_m["pr_auc"]
    lift_mult = xgb_m["precision_at_top_15_pct"] / (ds["positive_rate_pct"] / 100.0)
    with c1:
        st.markdown(
            render_kpi_card(
                "XGBoost PR-AUC (Primary)",
                f"{xgb_m['pr_auc']:.4f}",
                f"+{pr_lift:.4f} vs Logistic Regression ({lr_m['pr_auc']:.4f})",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Precision @ Top-15% Queue",
                f"{xgb_m['precision_at_top_15_pct'] * 100:.1f}%",
                f"{lift_mult:.2f}x lift over {ds['positive_rate_pct']:.1f}% base rate",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "XGBoost ROC-AUC",
                f"{xgb_m['roc_auc']:.4f}",
                f"LR baseline: {lr_m['roc_auc']:.4f} | scale_pos_weight={ds['scale_pos_weight']}",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Optimal F1 Operating Point",
                f"Thr {rec_thr['threshold']:.2f}",
                f"Catches {rec_thr['breaches_caught_pct']:.1f}% breaches at {rec_thr['alert_volume_pct']:.1f}% alert rate",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Model & Threshold Trade-off",
            "Global Explainability (SHAP)",
            "Live Ticket Scorer & SHAP Waterfall",
            "Plain-English DS Guide",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Model & Threshold Trade-off
    # ------------------------------------------------------------------
    with tab1:
        col_left, col_right = st.columns([1.15, 1.0], gap="large")

        with col_left:
            st.subheader("Precision-Recall Curve (Imbalanced Test Set)")
            pr_xgb = metrics["pr_curves"]["xgboost"]
            pr_lr = metrics["pr_curves"]["logistic_regression"]
            base_rate = ds["positive_rate_pct"] / 100.0

            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(
                    x=pr_xgb["recall"],
                    y=pr_xgb["precision"],
                    mode="lines",
                    name=f"XGBoost (PR-AUC = {xgb_m['pr_auc']:.4f})",
                    line=dict(color="#38BDF8", width=3),
                )
            )
            fig_pr.add_trace(
                go.Scatter(
                    x=pr_lr["recall"],
                    y=pr_lr["precision"],
                    mode="lines",
                    name=f"Logistic Regression (PR-AUC = {lr_m['pr_auc']:.4f})",
                    line=dict(color="#94A3B8", width=2.2, dash="dash"),
                )
            )
            fig_pr.add_hline(
                y=base_rate,
                line_dash="dot",
                line_color="#F59E0B",
                annotation_text=f"Random Baseline ({base_rate:.1%})",
                annotation_font_color="#FCD34D",
            )
            fig_pr.update_layout(
                **PLOTLY_LAYOUT,
                height=390,
                xaxis=dict(title="Recall (Breaches Caught)", gridcolor="#1E293B", range=[0, 1]),
                yaxis=dict(title="Precision (Alert Quality)", gridcolor="#1E293B", range=[0, 1.02]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_pr, use_container_width=True)

            comp_df = pd.DataFrame([
                {
                    "Model": "Logistic Regression (Baseline)",
                    "PR-AUC": lr_m["pr_auc"],
                    "ROC-AUC": lr_m["roc_auc"],
                    "Precision@0.50": lr_m["precision"],
                    "Recall@0.50": lr_m["recall"],
                    "F1@0.50": lr_m["f1"],
                    "Precision@Top15%": lr_m["precision_at_top_15_pct"],
                },
                {
                    "Model": "XGBoost (scale_pos_weight)",
                    "PR-AUC": xgb_m["pr_auc"],
                    "ROC-AUC": xgb_m["roc_auc"],
                    "Precision@0.50": xgb_m["precision"],
                    "Recall@0.50": xgb_m["recall"],
                    "F1@0.50": xgb_m["f1"],
                    "Precision@Top15%": xgb_m["precision_at_top_15_pct"],
                },
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("Decision Threshold Simulator")
            sweep = metrics["threshold_sweep"]
            available_thresholds = [row["threshold"] for row in sweep]
            default_thr = rec_thr["threshold"] if rec_thr["threshold"] in available_thresholds else 0.50

            selected_thr = st.select_slider(
                "Select Escalation Alert Threshold",
                options=available_thresholds,
                value=default_thr,
            )
            row = next(r for r in sweep if r["threshold"] == selected_thr)

            m1, m2, m3 = st.columns(3)
            m1.metric("Breaches Caught", f"{row['breaches_caught_pct']:.1f}%", f"{row['tp']} / {row['tp'] + row['fn']} TP")
            m2.metric("Alert Volume", f"{row['alert_volume_pct']:.1f}%", f"{row['alert_volume']} tickets")
            m3.metric("Alert Precision / F1", f"{row['precision']*100:.1f}%", f"F1 = {row['f1']:.3f}")

            # Confusion Matrix Heatmap
            z = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
            text_labels = [
                [f"TN: {row['tn']}<br>(Correct Normal)", f"FP: {row['fp']}<br>(False Alarm)"],
                [f"FN: {row['fn']}<br>(Missed Breach)", f"TP: {row['tp']}<br>(Caught Breach)"],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z,
                    x=["Predicted: Normal", "Predicted: Escalate"],
                    y=["Actual: Normal", "Actual: Escalated"],
                    text=text_labels,
                    texttemplate="%{text}",
                    textfont=dict(size=13, color="#F8FAFC"),
                    colorscale=[[0.0, "#111827"], [0.5, "#0369A1"], [1.0, "#38BDF8"]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Test Confusion Matrix @ Threshold = {selected_thr:.2f} (n={ds['test_tickets']:,})",
                height=310,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            # Sweep line chart
            sweep_df = pd.DataFrame(sweep)
            fig_sw = go.Figure()
            fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["precision"], name="Precision", line=dict(color="#34D399", width=2.5)))
            fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["recall"], name="Recall", line=dict(color="#38BDF8", width=2.5)))
            fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["f1"], name="F1 Score", line=dict(color="#FBBF24", width=2.5)))
            fig_sw.add_vline(x=selected_thr, line_dash="dash", line_color="#F8FAFC")
            fig_sw.update_layout(
                **PLOTLY_LAYOUT,
                title="Precision / Recall / F1 Across Thresholds",
                height=260,
                xaxis=dict(title="Threshold", gridcolor="#1E293B"),
                yaxis=dict(title="Score", gridcolor="#1E293B", range=[0, 1]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_sw, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Global Explainability (SHAP)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Global Feature Drivers (Mean |SHAP| in Log-Odds Space)")
        g_shap = pd.DataFrame(metrics["global_shap"]).sort_values("mean_abs_shap", ascending=True)

        col_chart, col_notes = st.columns([1.45, 1.0], gap="large")
        with col_chart:
            fig_shap = go.Figure(
                go.Bar(
                    x=g_shap["mean_abs_shap"],
                    y=g_shap["label"],
                    orientation="h",
                    marker=dict(
                        color=g_shap["mean_abs_shap"],
                        colorscale=[[0.0, "#0284C7"], [1.0, "#38BDF8"]],
                    ),
                    text=[f"{v:.3f}" for v in g_shap["mean_abs_shap"]],
                    textposition="outside",
                    textfont=dict(color="#E2E8F0"),
                )
            )
            fig_shap.update_layout(
                **PLOTLY_LAYOUT,
                height=470,
                xaxis=dict(title="Mean |SHAP Value| (Impact on Escalation Log-Odds)", gridcolor="#1E293B"),
                yaxis=dict(title="", gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

        with col_notes:
            top3 = metrics["global_shap"][:3]
            st.markdown(
                f"""
                <div class="insight-box">
                    <strong>1. Operational Load Dominates (#1: {top3[0]['label']}, {top3[0]['mean_abs_shap']:.3f})</strong><br/>
                    Escalation risk jumps sharply when <code>agent_queue_load</code> crosses congestion thresholds (≥21 active tickets), especially when paired with technical issue categories.
                </div>
                <div class="insight-box">
                    <strong>2. Diagnostic Payload Signals (#2: {top3[1]['label']}, {top3[1]['mean_abs_shap']:.3f})</strong><br/>
                    Tickets arriving with explicit error codes or stack traces (<code>has_error_code=1</code>) in <code>{top3[2]['label']}</code> (API / DataSync) carry dramatically higher engineering escalation likelihood.
                </div>
                <div class="insight-box">
                    <strong>3. Account Context &amp; History</strong><br/>
                    <code>Past 30d Breaches</code> ({metrics['global_shap'][3]['mean_abs_shap']:.3f}) and <code>Account ARR</code> ({metrics['global_shap'][4]['mean_abs_shap']:.3f}) capture repeat incident pressure and Enterprise SLA sensitivity, while <code>Customer Sentiment</code> ({metrics['global_shap'][5]['mean_abs_shap']:.3f}) flags urgent tone at intake.
                </div>
                <div class="insight-box">
                    <strong>Additive Categorical Grouping</strong><br/>
                    One-hot dummy SHAP values for <code>Customer Tier</code>, <code>Issue Category</code>, and <code>Ticket Channel</code> are summed back to their parent feature—mathematically exact because SHAP values are additive in log-odds space.
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # TAB 3: Live Ticket Scorer & SHAP Waterfall
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Interactive Ticket Risk Scorer & Per-Ticket SHAP Waterfall")

        preset_col1, preset_col2, _ = st.columns([1, 1, 2])
        if "preset" not in st.session_state:
            st.session_state.preset = "high"

        with preset_col1:
            if st.button("Load High-Risk Enterprise Outage", use_container_width=True):
                st.session_state.preset = "high"
        with preset_col2:
            if st.button("Load Low-Risk Routine Billing", use_container_width=True):
                st.session_state.preset = "low"

        defaults = (
            dict(
                customer_tier="Enterprise",
                account_arr_k=195.0,
                open_tickets_in_org=6,
                ticket_channel="API_Alert",
                issue_category="DataSync",
                sentiment_score=-0.65,
                description_length=980,
                has_error_code=1,
                created_hour=22,
                is_weekend=1,
                agent_queue_load=28,
                past_30d_breaches=3,
            )
            if st.session_state.preset == "high"
            else dict(
                customer_tier="Starter",
                account_arr_k=4.5,
                open_tickets_in_org=0,
                ticket_channel="Portal",
                issue_category="Billing",
                sentiment_score=0.25,
                description_length=180,
                has_error_code=0,
                created_hour=11,
                is_weekend=0,
                agent_queue_load=10,
                past_30d_breaches=0,
            )
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            customer_tier = st.selectbox("Customer Tier", ["Enterprise", "Growth", "Starter"], index=["Enterprise", "Growth", "Starter"].index(defaults["customer_tier"]))
            account_arr_k = st.number_input("Account ARR ($k)", min_value=1.0, max_value=500.0, value=float(defaults["account_arr_k"]), step=5.0)
            open_tickets_in_org = st.slider("Open Tickets in Org", 0, 20, int(defaults["open_tickets_in_org"]))
            past_30d_breaches = st.slider("Past 30d Breaches", 0, 8, int(defaults["past_30d_breaches"]))
        with f2:
            ticket_channel = st.selectbox("Ticket Channel", ["API_Alert", "Email", "Chat", "Portal"], index=["API_Alert", "Email", "Chat", "Portal"].index(defaults["ticket_channel"]))
            issue_category = st.selectbox("Issue Category", ["Auth", "Billing", "API", "DataSync", "UI"], index=["Auth", "Billing", "API", "DataSync", "UI"].index(defaults["issue_category"]))
            has_error_code = st.selectbox("Has Error Code", [0, 1], index=int(defaults["has_error_code"]))
            sentiment_score = st.slider("Sentiment Score (-1 to +1)", -1.0, 1.0, float(defaults["sentiment_score"]), step=0.05)
        with f3:
            agent_queue_load = st.slider("Agent Queue Load", 2, 42, int(defaults["agent_queue_load"]))
            created_hour = st.slider("Created Hour (UTC)", 0, 23, int(defaults["created_hour"]))
            is_weekend = st.selectbox("Is Weekend", [0, 1], index=int(defaults["is_weekend"]))
            description_length = st.slider("Description Length (chars)", 35, 2400, int(defaults["description_length"]), step=25)

        row_df = pd.DataFrame([{
            "customer_tier": customer_tier,
            "account_arr_k": float(account_arr_k),
            "open_tickets_in_org": int(open_tickets_in_org),
            "ticket_channel": ticket_channel,
            "issue_category": issue_category,
            "sentiment_score": float(sentiment_score),
            "description_length": int(description_length),
            "has_error_code": int(has_error_code),
            "created_hour": int(created_hour),
            "is_weekend": int(is_weekend),
            "agent_queue_load": int(agent_queue_load),
            "past_30d_breaches": int(past_30d_breaches),
        }])[ALL_FEATURES]

        explanation = explain_single_ticket(bundle, row_df)
        prob = explanation["probability"]

        if prob >= rec_thr["threshold"]:
            badge_html = f'<span class="risk-badge-high">CRITICAL ESCALATION RISK: {prob*100:.1f}% (Above {rec_thr["threshold"]:.2f} Triage Threshold)</span>'
        elif prob >= 0.35:
            badge_html = f'<span class="risk-badge-med">ELEVATED WATCHLIST RISK: {prob*100:.1f}%</span>'
        else:
            badge_html = f'<span class="risk-badge-low">LOW ESCALATION RISK: {prob*100:.1f}%</span>'

        st.markdown(f"<div style='margin: 0.75rem 0 1rem 0;'>{badge_html}</div>", unsafe_allow_html=True)

        # Waterfall chart (top 10 contributors + remaining grouped or all 12 in order of |SHAP|)
        contribs = list(reversed(explanation["contributions"]))
        wf_labels = [f"{c['label']} = {c['value']}" for c in contribs]
        wf_values = [c["shap_value"] for c in contribs]

        fig_wf = go.Figure(
            go.Waterfall(
                name="SHAP Contribution",
                orientation="h",
                measure=["relative"] * len(wf_values) + ["total"],
                y=wf_labels + ["Final Log-Odds Score"],
                x=wf_values + [0.0],
                base=explanation["base_value"],
                connector=dict(line=dict(color="#334155", width=1)),
                increasing=dict(marker=dict(color="#F87171")),
                decreasing=dict(marker=dict(color="#34D399")),
                totals=dict(marker=dict(color="#38BDF8")),
                text=[f"{v:+.3f}" for v in wf_values] + [f"{explanation['predicted_log_odds']:.3f}"],
                textposition="outside",
            )
        )
        fig_wf.update_layout(
            **PLOTLY_LAYOUT,
            title=f"SHAP Log-Odds Waterfall (Base Expected Value = {explanation['base_value']:+.3f} → Predicted = {explanation['predicted_log_odds']:+.3f})",
            height=500,
            xaxis=dict(title="Log-Odds Contribution (Red = Increases Risk, Green = Decreases Risk)", gridcolor="#1E293B"),
            yaxis=dict(title="", gridcolor="#1E293B"),
        )
        st.plotly_chart(fig_wf, use_container_width=True)

        contrib_table = pd.DataFrame(explanation["contributions"])[
            ["label", "value", "shap_value", "abs_shap"]
        ].rename(columns={
            "label": "Feature",
            "value": "Ticket Value",
            "shap_value": "SHAP Log-Odds Impact",
            "abs_shap": "|SHAP| Magnitude",
        })
        contrib_table["Ticket Value"] = contrib_table["Ticket Value"].astype(str)
        st.dataframe(contrib_table, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: Plain-English DS Guide
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Plain-English Data Science Architecture Guide")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown(
                f"""
                <div class="insight-box">
                    <h4>Why PR-AUC Beats Accuracy on Imbalanced SLA Data</h4>
                    Only <strong>{ds['positive_rate_pct']:.1f}%</strong> of tickets breach SLA or require engineering escalation.
                    A naive model that predicts "Normal" for every ticket achieves <strong>{100 - ds['positive_rate_pct']:.1f}% accuracy</strong> while catching 0% of breaches.<br/><br/>
                    <strong>PR-AUC (Average Precision)</strong> focuses exclusively on the minority positive class—rewarding models that keep false alarms low even as recall rises.
                    XGBoost achieves <strong>{xgb_m['pr_auc']:.4f} PR-AUC</strong> vs. <strong>{lr_m['pr_auc']:.4f}</strong> for Logistic Regression (random baseline = {ds['positive_rate_pct']/100:.3f}).
                </div>
                <div class="insight-box">
                    <h4>How Target Leakage Was Strictly Prevented</h4>
                    Every feature in the model is captured <strong>at the exact moment a ticket is created</strong>: customer tier, ARR, channel, issue category, text sentiment/length, error-code presence, hour/weekend, live agent queue load, and prior 30-day org breaches.<br/><br/>
                    Post-intake attributes like <em>first-response latency</em>, <em>number of agent reassignments</em>, or <em>time-to-close</em> are strictly excluded because they only exist after the escalation/breach has already begun unfolding.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                f"""
                <div class="insight-box">
                    <h4>Handling Imbalance &amp; Capacity-Aware Thresholds</h4>
                    We weight minority-class errors during training using <code>scale_pos_weight = {ds['scale_pos_weight']}</code> (negative-to-positive ratio) so trees split aggressively on breach signals.<br/><br/>
                    At inference, support leads choose a decision threshold matching engineering bandwidth: e.g., at <strong>threshold {rec_thr['threshold']:.2f}</strong>, only <strong>{rec_thr['alert_volume_pct']:.1f}%</strong> of incoming tickets trigger an early-warning page while catching <strong>{rec_thr['breaches_caught_pct']:.1f}%</strong> of all escalations—and the top 15% highest-risk queue hits <strong>{xgb_m['precision_at_top_15_pct']*100:.1f}% precision</strong>.
                </div>
                <div class="insight-box">
                    <h4>How SHAP Explains Every Individual Triage Alert</h4>
                    <strong>SHAP (SHapley Additive exPlanations)</strong> uses cooperative game theory via <code>shap.TreeExplainer</code> to divide each prediction fairly across the 12 intake features.<br/><br/>
                    Starting from the dataset's baseline log-odds (<code>{metrics['shap_base_value']:+.3f}</code>), each feature adds or subtracts log-odds based on how it interacts with the other features on that specific ticket—giving on-call engineers an instant, auditable reason why a ticket was paged.
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
