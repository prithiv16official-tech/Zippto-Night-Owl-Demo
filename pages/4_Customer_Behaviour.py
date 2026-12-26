"""Page 4 — Customer Behaviour."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from scipy import stats

from src.config import get_runtime_dirs, is_demo_mode
from src.customer_behaviour import build_customer_cohort_frame

from src.dashboard_utils import (
    PALETTE,
    load_report_csv,
    render_csv_download,
    render_global_filters,
    kpi_card_html,
    render_kpi_grid,
    run_sql_query,
    style_plotly_fig,
)

st.title("Customer Behaviour & Daytime Spillover")
cohorts_df = load_report_csv("customer_cohorts.csv")
if cohorts_df.empty:
    st.error("Customer cohorts report CSV is missing or empty.")
    st.stop()
obs_df = cohorts_df[cohorts_df["cohort_dimension"] == "Observational Night Cohort"]
causal_df = cohorts_df[cohorts_df["cohort_dimension"] == "Causal Experiment Group"]

total_cust = int(causal_df["customers"].sum()) if not causal_df.empty else int(obs_df["customers"].sum())
st.caption(f"Pre-launch (Weeks 1–8) vs Post-launch (Weeks 9–16) cohort analysis across all {total_cust:,} customers.")

render_global_filters(
    disable_order_filters=True,
    reason=f"Cohort definitions require full 8-week pre/post observation windows across all {total_cust:,} users.",
)

# Compute active-mode Night Repeat Rate (Q08), Observational DiD, and Causal Spillover dynamically
repeat_q = run_sql_query(
    """
    WITH nc AS (
        SELECT customer_id, COUNT(*) AS cnt
        FROM delivered_orders
        WHERE is_post_launch = TRUE AND is_night = TRUE
        GROUP BY customer_id
    )
    SELECT
        COUNT(*) AS night_buyers,
        COALESCE(SUM(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END), 0) AS repeat_buyers,
        COALESCE(100.0 * SUM(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 0.0) AS repeat_pct
    FROM nc
    """
).iloc[0]

na_row = obs_df[obs_df["cohort_name"].str.startswith("Night Adopter")]
nn_row = obs_df[obs_df["cohort_name"].str.startswith("Non-Night")]
obs_did = (float(na_row["delta_day_orders_per_user"].iloc[0]) - float(nn_row["delta_day_orders_per_user"].iloc[0])) if (not na_row.empty and not nn_row.empty) else 0.0

tr_row = causal_df[causal_df["cohort_name"] == "free_delivery"]
ct_row = causal_df[causal_df["cohort_name"] == "control"]
causal_day_diff = (float(tr_row["post_day_orders_per_user"].iloc[0]) - float(ct_row["post_day_orders_per_user"].iloc[0])) if (not tr_row.empty and not ct_row.empty) else 0.0

@st.cache_data(show_spinner=False)
def _cohort_significance(db_path, version, demo):
    # Raw customer-level data remains in this process; only scalar p-values are cached/displayed.
    users, _ = build_customer_cohort_frame(db_path=db_path)
    adopters = users[users["post_night_orders"] >= 1]["delta_day_orders"]
    others = users[users["post_night_orders"] == 0]["delta_day_orders"]
    treat = users[users["experiment_group"] == "free_delivery"]["post_day_orders"]
    ctrl = users[users["experiment_group"] == "control"]["post_day_orders"]
    return (
        float(stats.ttest_ind(adopters, others, equal_var=False).pvalue),
        float(stats.ttest_ind(treat, ctrl, equal_var=False).pvalue),
    )

_, proc_dir, _ = get_runtime_dirs()
cohort_db = proc_dir / "zippto.duckdb"
p_obs, p_itt = _cohort_significance(cohort_db, cohort_db.stat().st_mtime_ns, is_demo_mode())
obs_status = "significant" if p_obs < 0.05 else "NS"
itt_status = "significant" if p_itt < 0.05 else "NS"

render_kpi_grid(
    kpi_card_html('Night Repeat Rate (Q08)', f"{float(repeat_q['repeat_pct']):.2f}%", f"{int(repeat_q['repeat_buyers']):,} / {int(repeat_q['night_buyers']):,} night buyers (>=2 orders)", delta_tone='night'),
    kpi_card_html('Observational Day Δ (DiD)', f'{obs_did:+.4f}', f'Orders/user (p={p_obs:.4f}, {obs_status}; correlation only)', delta_tone='neutral'),
    kpi_card_html('Causal Day Spillover (ITT)', f'{causal_day_diff:+.4f}', f'Free vs control (p={p_itt:.4f}, {itt_status})', delta_tone='neutral'),
)

col1, col2 = st.columns(2)
with col1:
    st.markdown('<span class="badge-obs">OBSERVATIONAL CORRELATION</span>', unsafe_allow_html=True)
    fig_obs = px.bar(
        obs_df,
        x="cohort_name",
        y=["pre_day_orders_per_user", "post_day_orders_per_user"],
        barmode="group",
        color_discrete_map={
            "pre_day_orders_per_user": PALETTE["text_secondary"],
            "post_day_orders_per_user": PALETTE["day"],
        },
    )
    st.plotly_chart(
        style_plotly_fig(fig_obs, "Daytime Orders/User: Night Adopters vs Non-Night"),
        use_container_width=True,
    )

with col2:
    st.markdown('<span class="badge-causal">CAUSAL EXPERIMENT (ITT)</span>', unsafe_allow_html=True)
    fig_cau = px.bar(
        causal_df,
        x="cohort_name",
        y=["pre_day_orders_per_user", "post_day_orders_per_user"],
        barmode="group",
        color_discrete_map={
            "pre_day_orders_per_user": PALETTE["text_secondary"],
            "post_day_orders_per_user": PALETTE["positive"],
        },
    )
    st.plotly_chart(
        style_plotly_fig(fig_cau, "Causal Daytime Orders/User: Free Delivery vs Control"),
        use_container_width=True,
    )

# Cohort Retention Heatmap (First Night Order Week x Active Order Week)
ret_df = run_sql_query(
    """
    WITH first_night AS (
        SELECT customer_id, MIN(order_week) AS cohort_week
        FROM delivered_orders
        WHERE is_post_launch = TRUE AND is_night = TRUE
        GROUP BY customer_id
    ),
    cohort_sizes AS (
        SELECT cohort_week, COUNT(*) AS cohort_users
        FROM first_night
        GROUP BY cohort_week
    ),
    activity AS (
        SELECT
            f.cohort_week,
            o.order_week,
            COUNT(DISTINCT o.customer_id) AS active_users
        FROM first_night f
        JOIN delivered_orders o
            ON f.customer_id = o.customer_id
            AND o.is_post_launch = TRUE
            AND o.is_night = TRUE
        GROUP BY f.cohort_week, o.order_week
    )
    SELECT
        a.cohort_week,
        a.order_week,
        ROUND(100.0 * a.active_users / cs.cohort_users, 2) AS retention_pct
    FROM activity a
    JOIN cohort_sizes cs ON a.cohort_week = cs.cohort_week
    ORDER BY a.cohort_week, a.order_week
    """
)
piv_ret = ret_df.pivot(index="cohort_week", columns="order_week", values="retention_pct")
fig_ret = px.imshow(
    piv_ret,
    text_auto=True,
    aspect="auto",
    color_continuous_scale=[PALETTE["bg_secondary"], PALETTE["day"], PALETTE["night"]],
    labels=dict(x="Order Week", y="First Night Order Week", color="Retention %"),
)
st.plotly_chart(
    style_plotly_fig(fig_ret, "Night Cohort Retention Heatmap (% of First-Time Night Cohort Active)", height=360),
    use_container_width=True,
)

st.subheader("Cohort Comparison Table")
st.dataframe(cohorts_df, use_container_width=True, hide_index=True)
render_csv_download(cohorts_df, "customer_cohorts.csv", "Download Customer Cohorts CSV")
