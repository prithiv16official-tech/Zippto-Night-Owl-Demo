"""Page 8 — Demand Forecast (Bonus B2)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import get_runtime_dirs
from src.dashboard_utils import (
    PALETTE,
    load_report_csv,
    render_csv_download,
    render_global_filters,
    kpi_card_html,
    render_kpi_grid,
    style_plotly_fig,
)
from src.forecast import load_post_launch_daily_night_demand

st.title("Demand Forecast — Next 28 Days (Night Orders)")
st.caption("Rolling-origin backtested time-series forecasts on post-launch night demand (Weeks 9–16).")

render_global_filters(
    disable_order_filters=True,
    reason="Use the City selector below to inspect network or city-level demand forecasts.",
)

comp_df = load_report_csv("model_comparison.csv")
fc_df = load_report_csv("forecast_results.csv")
_, active_proc_dir, _ = get_runtime_dirs()
hist_df = load_post_launch_daily_night_demand(db_path=active_proc_dir / "zippto.duckdb")

if comp_df.empty or fc_df.empty or hist_df.empty:
    st.error("Forecast reports or historical demand data are unavailable.")
    st.stop()

series_options = ["All Cities", "Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
selected_series = st.selectbox("Select Forecast Scope", options=series_options, index=0)

s_hist = hist_df[hist_df["series"] == selected_series].sort_values("order_date")
s_fc = fc_df[fc_df["series"] == selected_series].sort_values("forecast_date")
s_comp = comp_df[comp_df["series"] == selected_series].sort_values(["wape_pct", "rmse"])

sel_rows = s_comp[s_comp["is_selected"] == True]  # noqa: E712
if sel_rows.empty or s_fc.empty:
    st.warning(f"No forecast data available for {selected_series}.")
    st.stop()
best = sel_rows.iloc[0]
total_28d = float(s_fc["predicted_orders"].sum())
lo95_28d = float(s_fc["lower_95"].sum())
hi95_28d = float(s_fc["upper_95"].sum())

render_kpi_grid(
    kpi_card_html('Selected Model', str(best['model'])),
    kpi_card_html('28-Day Predicted Orders', f'{total_28d:,.0f}', f'Heuristic 95% bounds: {lo95_28d:,.0f} – {hi95_28d:,.0f}', delta_tone='night'),
    kpi_card_html('Backtest WAPE', f"{best['wape_pct']:.2f}%", f"MAE: {best['mae']:.1f} orders/day"),
    kpi_card_html('Backtest RMSE', f"{best['rmse']:.1f}", f"MAPE: {best['mape_pct']:.2f}%"),
)

# Historical vs Forecast Chart with 80% & 95% Uncertainty Bands
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=s_hist["order_date"],
        y=s_hist["night_orders"],
        mode="lines+markers",
        name="Historical Night Orders",
        line=dict(color=PALETTE["day"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=list(s_fc["forecast_date"]) + list(s_fc["forecast_date"])[::-1],
        y=list(s_fc["upper_95"]) + list(s_fc["lower_95"])[::-1],
        fill="toself",
        fillcolor="rgba(251, 191, 36, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Daily Prediction Bounds",
    )
)
fig.add_trace(
    go.Scatter(
        x=list(s_fc["forecast_date"]) + list(s_fc["forecast_date"])[::-1],
        y=list(s_fc["upper_80"]) + list(s_fc["lower_80"])[::-1],
        fill="toself",
        fillcolor="rgba(251, 191, 36, 0.28)",
        line=dict(color="rgba(255,255,255,0)"),
        name="80% Daily Prediction Bounds",
    )
)
fig.add_trace(
    go.Scatter(
        x=s_fc["forecast_date"],
        y=s_fc["predicted_orders"],
        mode="lines+markers",
        name=f"Forecast ({best['model']})",
        line=dict(color=PALETTE["night"], width=2.5, dash="dash"),
    )
)
st.plotly_chart(
    style_plotly_fig(fig, f"Night Order Demand: Historical vs 28-Day Forecast ({selected_series})"),
    use_container_width=True,
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Four-Week Demand Summary (Weeks 17–20)")
    st.caption("Weekly and 28-day bounds sum daily prediction bounds: heuristic ranges, not calibrated aggregate intervals.")
    wk_sum = (
        s_fc.groupby("forecast_week", as_index=False)
        .agg(
            predicted_orders=("predicted_orders", "sum"),
            lower_80=("lower_80", "sum"),
            upper_80=("upper_80", "sum"),
            lower_95=("lower_95", "sum"),
            upper_95=("upper_95", "sum"),
        )
    )
    st.dataframe(wk_sum, use_container_width=True, hide_index=True)

with col2:
    st.subheader("Rolling-Origin Model Comparison")
    st.dataframe(s_comp, use_container_width=True, hide_index=True)

render_csv_download(s_fc, f"forecast_{selected_series.lower().replace(' ', '_')}.csv", "Download Forecast CSV")

avg_daily = float(s_hist["night_orders"].mean()) if not s_hist.empty else 0.0
ue_df = load_report_csv("unit_economics.csv")
night_ue = ue_df[ue_df["is_night"] == True] if not ue_df.empty else ue_df  # noqa: E712
act_sn = float(night_ue["orders_per_store_night"].iloc[0]) if not night_ue.empty else 0.0
be_sn = float(night_ue["breakeven_orders_per_store_night"].iloc[0]) if not night_ue.empty else 0.0

st.markdown(
    f"""
    <div class="section-card">
        <strong>Business Implications &amp; Forecast Limitations ({selected_series}):</strong>
        <ul>
            <li>Pre-launch weeks (Weeks 1–8) had zero night service by design and are excluded from training.</li>
            <li>Only 56 days (8 weeks) of post-launch history exist; weekly seasonality is captured, while monthly/annual cycles cannot be estimated.</li>
            <li>Historical average for <strong>{selected_series}</strong> is <strong>{avg_daily:.1f} orders/day</strong>; network-wide store utilization is <strong>{act_sn:.1f}</strong> vs break-even <strong>{be_sn:.1f} orders/store-night</strong>.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
