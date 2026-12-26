"""Page 6 — Business Questions."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.config import is_demo_mode
from src.dashboard_utils import (
    PALETTE,
    load_report_csv,
    render_csv_download,
    render_global_filters,
    run_sql_query,
    style_plotly_fig,
)

demo_active = is_demo_mode()
st.title("12 Business Questions — Synthetic Demo Output" if demo_active else "Official 12 Business Questions")
st.caption(
    "Answers below are computed on SYNTHETIC demonstration data using the 12 official SQL definitions."
    if demo_active
    else "Authoritative answers from questions.md, backed by executable DuckDB SQL queries."
)

render_global_filters(
    disable_order_filters=True,
    reason="Synthetic answers use the same benchmark definitions in questions.md; filters are disabled." if demo_active else "Official business answers are fixed to the benchmark definitions in questions.md.",
)

answers_df = load_report_csv("business_answers.csv")
if answers_df.empty:
    st.error("The active-mode business answers CSV is missing or empty.")
    st.stop()

# Summary Table + Download
st.subheader("Summary Answer Table")
st.dataframe(
    answers_df[["question_id", "question", "answer", "methodology"]],
    use_container_width=True,
    hide_index=True,
)
render_csv_download(answers_df, "business_answers.csv", "Download Synthetic Answers CSV" if demo_active else "Download Official Answers CSV")

# Visualisations for key questions
col1, col2 = st.columns(2)
with col1:
    q02_df = run_sql_query(
        """
        SELECT city, ROUND(SUM(net_gmv), 2) AS net_gmv_inr
        FROM delivered_orders
        WHERE is_post_launch = TRUE
        GROUP BY city
        ORDER BY net_gmv_inr DESC
        """
    )
    fig_q02 = px.bar(
        q02_df,
        x="city",
        y="net_gmv_inr",
        color_discrete_sequence=[PALETTE["day"]],
        text="net_gmv_inr",
    )
    fig_q02.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
    st.plotly_chart(style_plotly_fig(fig_q02, "Q02: Net GMV by City Since Launch (INR)"), use_container_width=True)

with col2:
    q07_df = load_report_csv("city_profitability.csv")
    if q07_df.empty:
        st.info("City profitability CSV is not available.")
    else:
        q07_night = q07_df[q07_df["is_night"] == True].sort_values("contribution_margin_per_order_inr")  # noqa: E712
        fig_q07 = px.bar(
            q07_night,
            x="city",
            y="contribution_margin_per_order_inr",
            color_discrete_sequence=[PALETTE["negative"]],
            text="contribution_margin_per_order_inr",
        )
        fig_q07.update_traces(texttemplate="₹%{text:.2f}", textposition="outside")
        st.plotly_chart(style_plotly_fig(fig_q07, "Q07: Night Contribution Margin per Order by City (INR)"), use_container_width=True)

# Expandable SQL & Methodology per Question
st.subheader("Detailed SQL Queries & Methodology")
for _, row in answers_df.iterrows():
    with st.expander(f"{row['question_id']}: {row['question']} — {row['answer']}"):
        st.markdown(f"**Answer:** {row['answer']}")
        st.markdown(f"**Methodology:** {row['methodology']}")
        st.markdown(f"**Assumptions:** {row['assumptions']}")
        st.code(row["sql_query"], language="sql")
