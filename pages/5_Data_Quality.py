"""Page 5 — Data Quality."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.config import get_runtime_dirs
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
from src.validate_data import run_validations

st.title("Data Quality & Cleaning Audit")
st.caption("Reconciled row-count audit, anomaly resolution, and 18-point DuckDB validation results.")

render_global_filters(
    disable_order_filters=True,
    reason="Data quality audit reflects the full raw-to-cleaned pipeline.",
)

audit_df = run_sql_query("SELECT * FROM data_cleaning_audit ORDER BY step_order")
issues_df = load_report_csv("data_quality_issues.csv")
_, active_proc_dir, _ = get_runtime_dirs()
val_results = run_validations(db_path=active_proc_dir / "zippto.duckdb")

if audit_df.empty:
    st.error("Data cleaning audit table is empty.")
    st.stop()


def _audit_val(step: str, col: str) -> int:
    sub = audit_df.loc[audit_df["step_name"] == step, col]
    return int(sub.iloc[0]) if not sub.empty else 0


raw_cnt = _audit_val("raw_orders_loaded", "before_count")
city_cnt = _audit_val("standardize_city_names", "rows_affected")
utc_cnt = _audit_val("convert_utc_to_ist", "rows_affected")
test_cnt = _audit_val("exclude_test_orders", "rows_affected")
dup_cnt = _audit_val("remove_duplicate_orders", "rows_affected")
ref_cnt = _audit_val("separate_refund_records", "rows_affected")
deliv_cnt = _audit_val("filter_delivered_orders", "after_count")

render_kpi_grid(
    kpi_card_html('Raw Rows', f'{raw_cnt:,}'),
    kpi_card_html('Delivered Cleaned', f'{deliv_cnt:,}', delta_tone='pos'),
    kpi_card_html('Duplicates Removed', f'{dup_cnt:,}'),
    kpi_card_html('UTC -> IST Converted', f'{utc_cnt:,}'),
    kpi_card_html('City Corrections', f'{city_cnt:,}'),
    kpi_card_html('Test / Refunds', f'{test_cnt:,} / {ref_cnt:,}'),
)

fig_audit = px.bar(
    audit_df,
    x="step_name",
    y="after_count",
    text="after_count",
    color_discrete_sequence=[PALETTE["day"]],
)
fig_audit.update_traces(texttemplate="%{text:,}", textposition="outside")
st.plotly_chart(
    style_plotly_fig(fig_audit, "Sequential Cleaning Pipeline Row Count Reconciliation"),
    use_container_width=True,
)

st.subheader("Step-by-Step Cleaning Audit")
st.dataframe(audit_df, use_container_width=True, hide_index=True)
render_csv_download(audit_df, "data_cleaning_audit.csv", "Download Cleaning Audit CSV")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Automated Validation Suite (18 Checks)")
    import pandas as pd

    val_df = pd.DataFrame(val_results)
    st.dataframe(val_df, use_container_width=True, hide_index=True)
with col2:
    st.subheader("Identified Data Quality Issues & Strategies")
    if issues_df.empty:
        st.info("No data quality issues CSV available.")
    else:
        st.dataframe(issues_df, use_container_width=True, hide_index=True)

st.markdown(
    f"""
    <div class="section-card">
        <strong>Active Pipeline Cleaning Summary:</strong>
        <ul>
            <li><strong>City standardization</strong>: Normalized <strong>{city_cnt:,}</strong> rows with whitespace or city-alias variants to 4 canonical cities.</li>
            <li><strong>Timezone normalization</strong>: Converted <strong>{utc_cnt:,}</strong> UTC (<code>Z</code>) timestamps to IST (+05:30) prior to deduplication (<strong>{dup_cnt:,}</strong> duplicate rows removed).</li>
            <li><strong>Test &amp; Refund handling</strong>: Excluded <strong>{test_cnt:,}</strong> test orders and separated <strong>{ref_cnt:,}</strong> <code>REFUNDED</code> negative-GMV rows into <code>refunds</code> linked via <code>base_order_id</code>.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
