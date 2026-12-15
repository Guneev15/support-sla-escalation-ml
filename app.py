"""Support Ticket Escalation Predictor — Streamlit + Plotly dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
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
    page_title="Ticket Escalation Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #111827;
    }
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
    }
    .page-header {
        margin-bottom: 1.25rem;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 600;
        color: #111827;
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    .page-sub {
        color: #6B7280;
        font-size: 0.95rem;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6B7280;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 600;
        color: #111827;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #4B5563;
        margin-top: 0.35rem;
        font-variant-numeric: tabular-nums;
    }
    .note-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        color: #374151;
        font-size: 0.9rem;
        line-height: 1.55;
    }
    .note-card h4 {
        font-size: 0.96rem;
        font-weight: 600;
        color: #111827;
        margin: 0 0 0.45rem 0;
    }
    .note-card strong {
        color: #111827;
    }
    .note-card code {
        background-color: #F3F4F6;
        color: #1F2937;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
        font-size: 0.84em;
    }
    .risk-badge-high {
        display: inline-block;
        background-color: #FEF2F2;
        color: #DC2626;
        border: 1px solid #FECACA;
        border-radius: 999px;
        padding: 0.3rem 0.9rem;
        font-weight: 600;
        font-size: 0.92rem;
        font-variant-numeric: tabular-nums;
    }
    .risk-badge-med {
        display: inline-block;
        background-color: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
        border-radius: 999px;
        padding: 0.3rem 0.9rem;
        font-weight: 600;
        font-size: 0.92rem;
        font-variant-numeric: tabular-nums;
    }
    .risk-badge-low {
        display: inline-block;
        background-color: #ECFDF5;
        color: #059669;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.3rem 0.9rem;
        font-weight: 600;
        font-size: 0.92rem;
        font-variant-numeric: tabular-nums;
    }
    /* Crisp underline tabs via horizontal st.radio */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 1.75rem;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0;
        margin-bottom: 1.25rem;
        background: transparent;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        cursor: pointer;
        padding: 0.45rem 0 0.65rem 0;
        margin: 0;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        background: transparent;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
        font-size: 0.92rem;
        font-weight: 500;
        color: #6B7280;
        margin: 0;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover p {
        color: #111827;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        border-bottom: 2px solid #2563EB;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #111827;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-variant-numeric: tabular-nums;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#111827", family="sans-serif", size=12),
    margin=dict(l=20, r=20, t=40, b=24),
)

NAV_OPTIONS = ["Model & Threshold", "Feature Impact", "Ticket Scorer", "Notes"]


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


def render_model_threshold(metrics: dict[str, Any]) -> None:
    ds = metrics["dataset"]
    lr_m = metrics["models"]["logistic_regression"]
    xgb_m = metrics["models"]["xgboost"]
    rec_thr = metrics["recommended_threshold"]

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.subheader("Precision-Recall Curve (Test Set)")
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
                line=dict(color="#2563EB", width=2.5),
            )
        )
        fig_pr.add_trace(
            go.Scatter(
                x=pr_lr["recall"],
                y=pr_lr["precision"],
                mode="lines",
                name=f"Logistic Regression (PR-AUC = {lr_m['pr_auc']:.4f})",
                line=dict(color="#94A3B8", width=2, dash="dash"),
            )
        )
        fig_pr.add_hline(
            y=base_rate,
            line_dash="dot",
            line_color="#94A3B8",
            annotation_text=f"Random Baseline ({base_rate:.1%})",
            annotation_font_color="#6B7280",
        )
        fig_pr.update_layout(
            **PLOTLY_LAYOUT,
            height=380,
            xaxis=dict(title="Recall (Escalations Caught)", gridcolor="#F3F4F6", zerolinecolor="#E5E7EB", range=[0, 1]),
            yaxis=dict(title="Precision (Alert Quality)", gridcolor="#F3F4F6", zerolinecolor="#E5E7EB", range=[0, 1.02]),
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
        st.subheader("Threshold Simulator")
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
                textfont=dict(size=13, color="#111827"),
                colorscale=[[0.0, "#F9FAFB"], [0.5, "#EFF6FF"], [1.0, "#DBEAFE"]],
                showscale=False,
            )
        )
        fig_cm.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Test Confusion Matrix @ Threshold = {selected_thr:.2f} (n={ds['test_tickets']:,})",
            height=300,
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        sweep_df = pd.DataFrame(sweep)
        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["precision"], name="Precision", line=dict(color="#1F2937", width=2.2)))
        fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["recall"], name="Recall", line=dict(color="#2563EB", width=2.2)))
        fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["f1"], name="F1 Score", line=dict(color="#94A3B8", width=2, dash="dot")))
        fig_sw.add_vline(x=selected_thr, line_dash="dash", line_color="#111827", line_width=1.5)
        fig_sw.update_layout(
            **PLOTLY_LAYOUT,
            title="Precision / Recall / F1 Across Thresholds",
            height=260,
            xaxis=dict(title="Threshold", gridcolor="#F3F4F6", zerolinecolor="#E5E7EB"),
            yaxis=dict(title="Score", gridcolor="#F3F4F6", zerolinecolor="#E5E7EB", range=[0, 1]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_sw, use_container_width=True)


def render_feature_impact(metrics: dict[str, Any]) -> None:
    st.subheader("Global Feature Impact (Mean |SHAP| in Log-Odds)")
    g_shap = pd.DataFrame(metrics["global_shap"]).sort_values("mean_abs_shap", ascending=True)

    col_chart, col_notes = st.columns([1.45, 1.0], gap="large")
    with col_chart:
        fig_shap = go.Figure(
            go.Bar(
                x=g_shap["mean_abs_shap"],
                y=g_shap["label"],
                orientation="h",
                marker=dict(color="#2563EB"),
                text=[f"{v:.3f}" for v in g_shap["mean_abs_shap"]],
                textposition="outside",
                textfont=dict(color="#374151"),
            )
        )
        fig_shap.update_layout(
            **PLOTLY_LAYOUT,
            height=470,
            xaxis=dict(title="Mean |SHAP Value| (Impact on Escalation Log-Odds)", gridcolor="#F3F4F6", zerolinecolor="#E5E7EB"),
            yaxis=dict(title="", gridcolor="#F3F4F6"),
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    with col_notes:
        top3 = metrics["global_shap"][:3]
        st.markdown(
            f"""
            <div class="note-card">
                <strong>1. Operational Load Dominates (#1: {top3[0]['label']}, {top3[0]['mean_abs_shap']:.3f})</strong><br/>
                Escalation risk increases sharply when <code>agent_queue_load</code> crosses congestion levels (&ge;21 active tickets), especially for technical issue categories.
            </div>
            <div class="note-card">
                <strong>2. Diagnostic Payload Signals (#2: {top3[1]['label']}, {top3[1]['mean_abs_shap']:.3f})</strong><br/>
                Tickets arriving with explicit error codes or stack traces (<code>has_error_code=1</code>) in <code>{top3[2]['label']}</code> (API / DataSync) carry higher engineering escalation likelihood.
            </div>
            <div class="note-card">
                <strong>3. Account Context &amp; History</strong><br/>
                <code>Past 30d Breaches</code> ({metrics['global_shap'][3]['mean_abs_shap']:.3f}) and <code>Account ARR</code> ({metrics['global_shap'][4]['mean_abs_shap']:.3f}) capture repeat incident pressure and Enterprise SLA sensitivity, while <code>Customer Sentiment</code> ({metrics['global_shap'][5]['mean_abs_shap']:.3f}) reflects urgent tone at intake.
            </div>
            <div class="note-card">
                <strong>4. Additive Categorical Grouping</strong><br/>
                One-hot dummy SHAP values for <code>Customer Tier</code>, <code>Issue Category</code>, and <code>Ticket Channel</code> are summed back to their parent feature—exact because SHAP values are additive in log-odds space.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_ticket_scorer(bundle: dict[str, Any], metrics: dict[str, Any]) -> None:
    st.subheader("Ticket Scorer & Per-Ticket SHAP Waterfall")
    rec_thr = metrics["recommended_threshold"]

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
        badge_html = f'<span class="risk-badge-high">High Escalation Risk: {prob*100:.1f}% (Above {rec_thr["threshold"]:.2f} Threshold)</span>'
    elif prob >= 0.35:
        badge_html = f'<span class="risk-badge-med">Elevated Watch Risk: {prob*100:.1f}%</span>'
    else:
        badge_html = f'<span class="risk-badge-low">Low Escalation Risk: {prob*100:.1f}%</span>'

    st.markdown(f"<div style='margin: 0.75rem 0 1rem 0;'>{badge_html}</div>", unsafe_allow_html=True)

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
            connector=dict(line=dict(color="#D1D5DB", width=1)),
            increasing=dict(marker=dict(color="#DC2626")),
            decreasing=dict(marker=dict(color="#059669")),
            totals=dict(marker=dict(color="#1F2937")),
            text=[f"{v:+.3f}" for v in wf_values] + [f"{explanation['predicted_log_odds']:.3f}"],
            textposition="outside",
        )
    )
    fig_wf.update_layout(
        **PLOTLY_LAYOUT,
        title=f"SHAP Log-Odds Waterfall (Base = {explanation['base_value']:+.3f} to Predicted = {explanation['predicted_log_odds']:+.3f})",
        height=500,
        xaxis=dict(title="Log-Odds Contribution (Red = Increases Risk, Green = Decreases Risk)", gridcolor="#F3F4F6", zerolinecolor="#E5E7EB"),
        yaxis=dict(title="", gridcolor="#F3F4F6"),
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


def render_notes(metrics: dict[str, Any]) -> None:
    ds = metrics["dataset"]
    lr_m = metrics["models"]["logistic_regression"]
    xgb_m = metrics["models"]["xgboost"]
    rec_thr = metrics["recommended_threshold"]

    st.subheader("Methodology & Modeling Notes")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown(
            f"""
            <div class="note-card">
                <h4>Why PR-AUC Beats Accuracy on Imbalanced SLA Data</h4>
                Only <strong>{ds['positive_rate_pct']:.1f}%</strong> of tickets breach SLA or require engineering escalation.
                A naive model predicting "Normal" for every ticket achieves <strong>{100 - ds['positive_rate_pct']:.1f}% accuracy</strong> while catching 0% of breaches.<br/><br/>
                <strong>PR-AUC (Average Precision)</strong> evaluates precision across recall levels on the positive minority class.
                XGBoost achieves <strong>{xgb_m['pr_auc']:.4f} PR-AUC</strong> vs. <strong>{lr_m['pr_auc']:.4f}</strong> for Logistic Regression (random baseline = {ds['positive_rate_pct']/100:.3f}).
            </div>
            <div class="note-card">
                <h4>Preventing Target Leakage at Ticket Intake</h4>
                Every feature in the model is captured <strong>when a ticket is created</strong>: customer tier, ARR, channel, issue category, text sentiment and length, error-code flag, hour and weekend, live agent queue load, and prior 30-day org breaches.<br/><br/>
                Post-intake attributes such as <em>first-response latency</em>, <em>reassignment count</em>, or <em>time-to-close</em> are excluded because they only occur after handling begins.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            f"""
            <div class="note-card">
                <h4>Class Imbalance &amp; Capacity-Aware Thresholds</h4>
                Minority-class errors are weighted during training using <code>scale_pos_weight = {ds['scale_pos_weight']}</code> (negative-to-positive ratio) so splits emphasize breach signals.<br/><br/>
                At inference, support leads pick a threshold matching engineering capacity: at <strong>threshold {rec_thr['threshold']:.2f}</strong>, <strong>{rec_thr['alert_volume_pct']:.1f}%</strong> of incoming tickets trigger an alert while catching <strong>{rec_thr['breaches_caught_pct']:.1f}%</strong> of all escalations—and the top 15% highest-risk queue reaches <strong>{xgb_m['precision_at_top_15_pct']*100:.1f}% precision</strong>.
            </div>
            <div class="note-card">
                <h4>Per-Ticket SHAP Explanations</h4>
                <strong>SHAP (SHapley Additive exPlanations)</strong> via <code>shap.TreeExplainer</code> allocates each prediction across the 12 intake features.<br/><br/>
                Starting from the dataset baseline log-odds (<code>{metrics['shap_base_value']:+.3f}</code>), each feature adds or subtracts log-odds so on-call engineers can inspect the exact reasons a ticket was flagged.
            </div>
            """,
            unsafe_allow_html=True,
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

    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Support Ticket Escalation Predictor</h1>
            <p class="page-sub">
                Intake-time B2B SaaS ticket triage with imbalance-weighted XGBoost and additive SHAP explanations
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    pr_lift = xgb_m["pr_auc"] - lr_m["pr_auc"]
    lift_mult = xgb_m["precision_at_top_15_pct"] / (ds["positive_rate_pct"] / 100.0)
    with c1:
        st.markdown(
            render_kpi_card(
                "XGBoost PR-AUC",
                f"{xgb_m['pr_auc']:.4f}",
                f"+{pr_lift:.4f} vs Logistic Regression ({lr_m['pr_auc']:.4f})",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Precision @ Top-15%",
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
                "Optimal F1 Threshold",
                f"{rec_thr['threshold']:.2f}",
                f"Catches {rec_thr['breaches_caught_pct']:.1f}% breaches at {rec_thr['alert_volume_pct']:.1f}% alert rate",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    active_view = st.radio(
        "Navigation",
        NAV_OPTIONS,
        horizontal=True,
        label_visibility="collapsed",
    )

    if active_view == "Model & Threshold":
        render_model_threshold(metrics)
    elif active_view == "Feature Impact":
        render_feature_impact(metrics)
    elif active_view == "Ticket Scorer":
        render_ticket_scorer(bundle, metrics)
    else:
        render_notes(metrics)


if __name__ == "__main__":
    main()
