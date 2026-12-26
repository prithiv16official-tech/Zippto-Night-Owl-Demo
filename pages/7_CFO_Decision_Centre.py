"""Page 7 — CFO Decision Centre."""

from __future__ import annotations

import streamlit as st

from src.config import is_demo_mode
from src.dashboard_utils import (
    format_inr,
    format_inr_compact,
    load_report_csv,
    render_csv_download,
    render_global_filters,
    kpi_card_html,
    run_sql_query,
    render_kpi_grid,
)
from src.scenario_simulator import ScenarioInputs, simulate_scenario

st.title("CFO Decision Centre")
st.caption("Rule-based executive recommendations, financial drivers, and interactive What-If simulator.")

render_global_filters(
    disable_order_filters=True,
    reason="Executive summary reflects active-dataset post-launch baselines and full-network simulations.",
)

ue_df = load_report_csv("unit_economics.csv")
dec_df = load_report_csv("decision_recommendations.csv")
fc_df = load_report_csv("forecast_results.csv")

if ue_df.empty or dec_df.empty:
    st.error("Required unit economics or decision recommendation CSVs are missing or empty.")
    st.stop()

night_rows = ue_df[ue_df["is_night"] == True]  # noqa: E712
day_rows = ue_df[ue_df["is_night"] == False]  # noqa: E712
if night_rows.empty or day_rows.empty:
    st.error("Unit economics CSV is missing Night or Day summary rows.")
    st.stop()

night = night_rows.iloc[0]
day = day_rows.iloc[0]
net_fc = fc_df[fc_df["series"] == "All Cities"] if not fc_df.empty else fc_df
fc_28d = float(net_fc["predicted_orders"].sum()) if not net_fc.empty else 0.0
fc_model_name = str(net_fc["model_used"].iloc[0]) if not net_fc.empty else "N/A"
calendar = run_sql_query(
    "SELECT COUNT(DISTINCT store_id) AS stores, COUNT(DISTINCT night_date) AS nights, "
    "COUNT(*) AS store_nights FROM night_store_calendar"
).iloc[0]
active_stores = int(calendar["stores"])
history_nights = int(calendar["nights"])
if active_stores <= 0 or history_nights <= 0:
    st.error("No active night-store calendar is available.")
    st.stop()
fc_daily_per_store = fc_28d / (28.0 * active_stores) if fc_28d > 0 else 0.0

overall_dec = dec_df[dec_df["scope"] == "Network"]
overall_label = str(overall_dec["decision"].iloc[0]).upper() if not overall_dec.empty else "OPTIMISE"
overall_next = str(overall_dec["next_actions"].iloc[0]) if not overall_dec.empty else ""

render_kpi_grid(
    kpi_card_html('Overall Recommendation', overall_label, overall_next, delta_tone='night'),
    kpi_card_html('Night Total CM' + (' (Demo)' if is_demo_mode() else ' (Verified)'), format_inr_compact(night['total_contribution_margin_inr']), f"{format_inr(night['contribution_margin_per_order_inr'])} / order (vs Day {format_inr(day['contribution_margin_per_order_inr'])})", delta_tone='neg' if float(night['total_contribution_margin_inr']) < 0 else 'pos'),
    kpi_card_html('Night Break-Even Gap', f"{night['orders_per_store_night']:.1f} / {night['breakeven_orders_per_store_night']:.1f}", 'Actual vs Break-even orders/store-night', delta_tone='neg'),
    kpi_card_html(f'28-Day Forecast ({fc_model_name})', f'{fc_28d:,.0f} orders', f"~{fc_daily_per_store:.1f} orders/store-night (BE {night['breakeven_orders_per_store_night']:.1f})", delta_tone='night'),
)

st.subheader("Explainable Decision Engine Recommendations")
st.dataframe(
    dec_df[["entity", "scope", "decision", "supporting_metrics", "reasoning", "next_actions"]],
    use_container_width=True,
    hide_index=True,
)
render_csv_download(dec_df, "decision_recommendations.csv", "Download Decision Recommendations CSV")

# Compute exact active-mode baseline for the What-If Scenario Simulator
n_orders = max(float(night["orders"]), 1.0)
n_store_nights = max(int(night["store_nights"]), 1)
n_stores_active = active_stores
base_vol = n_orders / n_store_nights
base_aov = float(night["gross_gmv_inr"]) / n_orders
base_disc_pct = 100.0 * float(night["discounts_inr"]) / max(float(night["gross_gmv_inr"]), 1.0)
base_fee = float(night["delivery_fee_revenue_inr"]) / n_orders
base_rider = float(night["rider_cost_inr"]) / n_orders
base_pkg = float(night["packaging_cost_inr"]) / n_orders
base_store_cost = float(night["night_store_cost_inr"]) / n_store_nights

base_inputs = ScenarioInputs(
    night_orders_per_store_night=base_vol,
    aov_inr=base_aov,
    discount_pct=base_disc_pct,
    delivery_fee_inr=base_fee,
    rider_cost_inr=base_rider,
    packaging_cost_inr=base_pkg,
    night_store_cost_inr=base_store_cost,
    active_night_stores=n_stores_active,
    horizon_nights=history_nights,
    gross_margin_rate=0.22,
)
baseline_res = simulate_scenario(base_inputs, is_hypothetical=False)

st.divider()
st.subheader("Interactive What-If Scenario Simulator (Hypothetical Projections)")
st.info(
    f"{'Synthetic Demo' if is_demo_mode() else 'Official'} Baseline (Weeks 9–16): {base_vol:.2f} orders/store-night, AOV {format_inr(base_aov)}, "
    f"avg delivery fee {format_inr(base_fee)}, rider {format_inr(base_rider)}/order, packaging {format_inr(base_pkg)}/order, "
    f"store fixed cost {format_inr(base_store_cost)}/night across {n_stores_active} stores "
    f"(CM: {format_inr(night['total_contribution_margin_inr'])})."
)

s1, s2, s3, s4 = st.columns(4)
with s1:
    sim_vol = st.slider("Night Orders / Store-Night", min_value=0.0, max_value=max(80.0, base_vol), value=base_vol, step=0.01, format="%.2f")
    sim_stores = st.slider("Active Night Stores", min_value=1, max_value=max(28, n_stores_active), value=n_stores_active, step=1)
with s2:
    sim_aov = st.slider("Average Order Value (₹)", min_value=min(200.0, base_aov), max_value=max(800.0, base_aov), value=base_aov, step=0.01, format="%.2f")
    sim_fee = st.slider("Avg Delivery Fee (₹)", min_value=min(0.0, base_fee), max_value=max(40.0, base_fee), value=base_fee, step=0.01, format="%.2f")
with s3:
    sim_rider = st.slider("Night Rider Cost / Order (₹)", min_value=min(30.0, base_rider), max_value=max(80.0, base_rider), value=base_rider, step=0.01, format="%.2f")
    sim_pkg = st.slider("Packaging Cost / Order (₹)", min_value=min(3.0, base_pkg), max_value=max(15.0, base_pkg), value=base_pkg, step=0.01, format="%.2f")
with s4:
    sim_store_cost = st.slider("Night Store Cost / Night (₹)", min_value=min(1000.0, base_store_cost), max_value=max(3500.0, base_store_cost), value=base_store_cost, step=1.0, format="%.2f")
    sim_nights = st.number_input("Horizon (Nights)", min_value=7, max_value=365, value=history_nights, step=7)

sim_res = simulate_scenario(
    ScenarioInputs(
        night_orders_per_store_night=sim_vol,
        aov_inr=sim_aov,
        discount_pct=base_disc_pct,
        delivery_fee_inr=sim_fee,
        rider_cost_inr=sim_rider,
        packaging_cost_inr=sim_pkg,
        night_store_cost_inr=sim_store_cost,
        active_night_stores=int(sim_stores),
        horizon_nights=int(sim_nights),
        gross_margin_rate=0.22,
    ),
    is_hypothetical=True,
)

be_txt = f"{sim_res['breakeven_orders_per_store_night']:.1f}" if sim_res['breakeven_orders_per_store_night'] else 'Unachievable (Var CM <= 0)'
render_kpi_grid(
    kpi_card_html('Simulated Orders', f"{round(sim_res['total_orders']):,}", sim_res['scenario_type']),
    kpi_card_html('Projected Total CM', format_inr_compact(sim_res['total_cm_inr']), f"vs Baseline: {format_inr_compact(night['total_contribution_margin_inr'])}", delta_tone='pos' if sim_res['total_cm_inr'] >= 0 else 'neg'),
    kpi_card_html('Projected CM / Order', format_inr(sim_res['cm_per_order_inr']), f"Var CM/order: {format_inr(sim_res['variable_cm_per_order_inr'])}", delta_tone='pos' if sim_res['cm_per_order_inr'] >= 0 else 'neg'),
    kpi_card_html('Simulated Break-Even', be_txt, 'Orders / store-night required'),
)

st.caption(
    f"Assumptions & Limitations: Simulator holds gross margin at 22% and the active baseline discount rate at {base_disc_pct:.2f}% of GMV, "
    "and assumes demand volume is independent of delivery-fee or store-count changes."
)
