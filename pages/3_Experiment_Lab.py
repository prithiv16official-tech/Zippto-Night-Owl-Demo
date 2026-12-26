"""Page 3 — Experiment Lab."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.dashboard_utils import (
    PALETTE,
    format_inr,
    load_report_csv,
    render_csv_download,
    render_global_filters,
    kpi_card_html,
    render_kpi_grid,
    style_plotly_fig,
)

st.title("Experiment Lab — Free Night Delivery A/B Test")
exp_df = load_report_csv("experiment_results.csv")
rand_df = load_report_csv("randomisation_checks.csv")
sens_df = load_report_csv("experiment_sensitivity.csv")
weekly_df = load_report_csv("weekly_treatment_effect.csv")

if exp_df.empty or rand_df.empty or weekly_df.empty:
    st.error("Required experiment report CSVs are missing or empty. Run initialization to generate them.")
    st.stop()

orders_rows = exp_df[exp_df["metric"] == "Night Orders per Assigned User"]
conv_rows = exp_df[exp_df["metric"] == "Night Conversion Rate (>=1 Night Order)"]
cm_rows = exp_df[exp_df["metric"] == "Night Variable CM per Assigned User (INR, pre-store-fixed-cost)"]
aov_rows = exp_df[exp_df["metric"] == "Night Average Order Value (INR)"]
if orders_rows.empty or conv_rows.empty or cm_rows.empty:
    st.error("Experiment results CSV is missing expected metric rows.")
    st.stop()

orders_row = orders_rows.iloc[0]
conv_row = conv_rows.iloc[0]
cm_row = cm_rows.iloc[0]
aov_row = aov_rows.iloc[0] if not aov_rows.empty else None
srm_row = rand_df.iloc[0]
total_assigned = int(srm_row["free_delivery_value"]) + int(srm_row["control_value"])
order_sig = float(orders_row["p_value"]) < 0.05
conv_sig = float(conv_row["p_value"]) < 0.05
cm_sig = float(cm_row["p_value"]) < 0.05
order_tone = ("pos" if float(orders_row["pct_lift"]) > 0 else "neg") if order_sig else "neutral"
cm_tone = ("pos" if float(cm_row["abs_diff"]) > 0 else "neg") if cm_sig else "neutral"
conversion_status = "significant" if conv_sig else "NS"

st.caption(f"Intention-to-Treat (ITT) evaluation across all {total_assigned:,} assigned users (seed = 42, α = 0.05).")

render_global_filters(
    disable_order_filters=True,
    reason=f"Filters are disabled on Experiment Lab so ITT denominators preserve all {total_assigned:,} assigned users.",
)

render_kpi_grid(
    kpi_card_html('Assigned Users', f'{total_assigned:,}', f"Treat: {int(srm_row['free_delivery_value']):,} | Ctrl: {int(srm_row['control_value']):,} (SRM p={srm_row['p_value']:.3f})", delta_tone='pos' if bool(srm_row['balanced_at_alpha_0_05']) else 'neg'),
    kpi_card_html('Night Orders / User Lift', f"{orders_row['pct_lift']:+.2f}%", f"{orders_row['free_delivery']:.4f} vs {orders_row['control']:.4f} (p={orders_row['p_value']:.2e})", delta_tone=order_tone),
    kpi_card_html('Night Conversion Rate', f"{conv_row['free_delivery'] * 100:.2f}%", f"vs {conv_row['control'] * 100:.2f}% (p={conv_row['p_value']:.3f}, {conversion_status})", delta_tone='neutral'),
    kpi_card_html('Var CM / Assigned User', format_inr(cm_row['abs_diff']), f"{format_inr(cm_row['free_delivery'])} vs {format_inr(cm_row['control'])} (p={cm_row['p_value']:.2e})", delta_tone=cm_tone),
)

# Weekly Novelty Effect Chart
fig_wk = go.Figure()
fig_wk.add_trace(
    go.Scatter(
        x=weekly_df["order_week"],
        y=weekly_df["abs_diff"],
        mode="lines+markers",
        name="Incremental Night Orders / User",
        line=dict(color=PALETTE["night"], width=2.5),
        error_y=dict(
            type="data",
            symmetric=False,
            array=(weekly_df["ci_95_high"] - weekly_df["abs_diff"]).tolist(),
            arrayminus=(weekly_df["abs_diff"] - weekly_df["ci_95_low"]).tolist(),
            color=PALETTE["text_secondary"],
        ),
        hovertemplate="Week %{x}<br>Diff: %{y:+.4f}<extra></extra>",
    )
)
fig_wk.add_hline(y=0, line_dash="dash", line_color=PALETTE["negative"])
st.plotly_chart(
    style_plotly_fig(fig_wk, "Weekly Incremental Night Orders per User (Weeks 9–16, 95% Bootstrap CI)"),
    use_container_width=True,
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Randomisation & Baseline Balance")
    st.dataframe(rand_df, use_container_width=True, hide_index=True)
with col2:
    st.subheader("Weekly Treatment Effect")
    st.dataframe(weekly_df, use_container_width=True, hide_index=True)

st.subheader("Full ITT & Clustered Statistical Results")
st.dataframe(exp_df, use_container_width=True, hide_index=True)
render_csv_download(exp_df, "experiment_results.csv", "Download Experiment Results CSV")

if not sens_df.empty:
    st.subheader("Covariate-Adjusted Sensitivity Analysis (OLS with HC3 Robust SEs)")
    st.dataframe(sens_df, use_container_width=True, hide_index=True)

wk_first = weekly_df.sort_values("order_week").iloc[0]
wk_last = weekly_df.sort_values("order_week").iloc[-1]
total_inc_cm = float(cm_row["abs_diff"]) * float(srm_row["free_delivery_value"])
aov_p_txt = f"{aov_row['p_value']:.4f}" if aov_row is not None else "N/A"
sig_txt = "statistically significant" if order_sig else "not statistically significant"

st.markdown(
    f"""
    <div class="section-card">
        <strong>Active Dataset Experiment Interpretation:</strong>
        Free night delivery produced a {sig_txt} <strong>{orders_row['pct_lift']:+.2f}%</strong> lift in night orders per user
        (p = {orders_row['p_value']:.3g}), while conversion p = {conv_row['p_value']:.4f} and conditional AOV p = {aov_p_txt}.
        Weekly lift moved from <strong>{wk_first['pct_lift']:+.2f}%</strong> in Week {int(wk_first['order_week'])} to
        <strong>{wk_last['pct_lift']:+.2f}%</strong> in Week {int(wk_last['order_week'])} (p = {wk_last['p_value']:.4f}),
        while incremental variable CM changed by <strong>{format_inr(cm_row['abs_diff'])} per assigned user ({format_inr(total_inc_cm)} total across treatment)</strong>.
    </div>
    """,
    unsafe_allow_html=True,
)
