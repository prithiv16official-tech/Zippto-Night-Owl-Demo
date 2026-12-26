"""Page 2 — Unit Economics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import is_demo_mode

from src.dashboard_utils import (
    PALETTE,
    build_where_clause,
    format_inr,
    format_inr_compact,
    load_report_csv,
    render_csv_download,
    render_global_filters,
    kpi_card_html,
    render_kpi_grid,
    run_sql_query,
    should_include_night_fixed_cost,
    style_plotly_fig,
)

st.title("Unit Economics & Profitability")
st.caption("Revenue, variable costs, night-store fixed costs, and break-even economics.")

filters = render_global_filters()
where_sql = build_where_clause(filters, table_alias="o")
d_start, d_end = filters["date_range"]
w_start, w_end = filters["week_range"]
cities_sql = ", ".join(f"'{c}'" for c in filters["cities"])
stores_sql = ", ".join(f"'{s}'" for s in filters["stores"])
include_night_fixed = should_include_night_fixed_cost(filters)

econ_df = run_sql_query(
    f"""
    WITH ord AS (
        SELECT
            o.*,
            0.22 * (o.gmv - o.discount) AS goods_margin,
            0.22 * (o.gmv - o.discount) + o.delivery_fee AS net_revenue,
            c.rider_cost_per_order AS rider_cost,
            7.0 AS pkg_cost
        FROM delivered_orders o
        JOIN cost_rider_by_hour c ON o.order_hour = c.hour
        WHERE {where_sql}
    ),
    fixed AS (
        SELECT
            COALESCE(SUM(night_store_cost_inr), 0.0) AS night_store_cost,
            COUNT(*) AS store_nights,
            SUM(CASE WHEN night_order_count = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights
        FROM night_store_calendar
        WHERE city IN ({cities_sql})
          AND store_id IN ({stores_sql})
          AND night_date BETWEEN DATE '{d_start}' AND DATE '{d_end}'
          AND order_week BETWEEN {int(w_start)} AND {int(w_end)}
    )
    SELECT
        COUNT(*) AS orders,
        COALESCE(SUM(gmv), 0.0) AS gross_gmv,
        COALESCE(SUM(refund_amount), 0.0) AS refunded_gmv,
        COALESCE(SUM(net_gmv), 0.0) AS net_gmv,
        COALESCE(SUM(goods_margin), 0.0) AS goods_margin,
        COALESCE(SUM(delivery_fee), 0.0) AS delivery_fee,
        COALESCE(SUM(net_revenue), 0.0) AS net_revenue,
        COALESCE(SUM(rider_cost), 0.0) AS rider_cost,
        COALESCE(SUM(pkg_cost), 0.0) AS pkg_cost,
        (SELECT night_store_cost FROM fixed) AS night_store_cost,
        (SELECT store_nights FROM fixed) AS store_nights,
        (SELECT zero_order_store_nights FROM fixed) AS zero_order_store_nights
    FROM ord
    """
)

if econ_df.empty or pd.isna(econ_df.iloc[0]["orders"]) or int(econ_df.iloc[0]["orders"]) == 0:
    st.warning("No orders match the current filter selection.")
    st.stop()
econ_df = econ_df.iloc[0]

fixed_cost = float(econ_df["night_store_cost"]) if include_night_fixed else 0.0
total_cm = float(econ_df["net_revenue"]) - float(econ_df["rider_cost"]) - float(econ_df["pkg_cost"]) - fixed_cost
cm_label = "Total Contribution Margin" if include_night_fixed else "Variable Contribution Margin"
if not include_night_fixed:
    st.caption("Fixed night-store costs are excluded under this filter scope.")

render_kpi_grid(
    kpi_card_html('Net Revenue', format_inr_compact(econ_df['net_revenue']), format_inr(econ_df['net_revenue'])),
    kpi_card_html('Rider + Packaging Cost', format_inr_compact(econ_df['rider_cost'] + econ_df['pkg_cost'])),
    kpi_card_html('Night Store Fixed Cost', format_inr_compact(fixed_cost), f"{int(econ_df['store_nights']):,} store-nights" if include_night_fixed else 'Excluded for this scope'),
    kpi_card_html(cm_label, format_inr_compact(total_cm), f"{format_inr(total_cm / int(econ_df['orders']))} / order", delta_tone='pos' if total_cm >= 0 else 'neg'),
)

# Contribution Margin Waterfall
fig_wf = go.Figure(
    go.Waterfall(
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "relative", "total"],
        x=[
            "Goods Margin (22%)",
            "Delivery Fees",
            "Rider Cost",
            "Packaging Cost",
            "Night Store Cost",
            "Contribution Margin",
        ],
        y=[
            float(econ_df["goods_margin"]),
            float(econ_df["delivery_fee"]),
            -float(econ_df["rider_cost"]),
            -float(econ_df["pkg_cost"]),
            -fixed_cost,
            0.0,
        ],
        increasing=dict(marker=dict(color=PALETTE["positive"])),
        decreasing=dict(marker=dict(color=PALETTE["negative"])),
        totals=dict(marker=dict(color=PALETTE["day"])),
    )
)
st.plotly_chart(style_plotly_fig(fig_wf, "Contribution Margin Waterfall (INR)"), use_container_width=True)

# City-wise & Store-wise Night Profitability (Post-Launch Official)
col_a, col_b = st.columns(2)

with col_a:
    city_dyn_df = run_sql_query(
        f"""
        WITH city_ord AS (
            SELECT
                o.city,
                COUNT(*) AS orders,
                SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0) AS var_cm
            FROM delivered_orders o
            JOIN cost_rider_by_hour c ON o.order_hour = c.hour
            WHERE {where_sql}
            GROUP BY o.city
        ),
        city_fix AS (
            SELECT city, COALESCE(SUM(night_store_cost_inr), 0.0) AS fixed_cost
            FROM night_store_calendar
            WHERE city IN ({cities_sql})
              AND store_id IN ({stores_sql})
              AND night_date BETWEEN DATE '{d_start}' AND DATE '{d_end}'
              AND order_week BETWEEN {int(w_start)} AND {int(w_end)}
            GROUP BY city
        )
        SELECT
            co.city,
            co.orders,
            ROUND((co.var_cm - {'COALESCE(cf.fixed_cost, 0.0)' if include_night_fixed else '0.0'}) / co.orders, 2) AS cm_per_order_inr
        FROM city_ord co
        LEFT JOIN city_fix cf ON co.city = cf.city
        ORDER BY cm_per_order_inr ASC
        """
    )
    fig_city = px.bar(
        city_dyn_df,
        x="city",
        y="cm_per_order_inr",
        color="cm_per_order_inr",
        color_continuous_scale=[PALETTE["negative"], PALETTE["night"], PALETTE["positive"]],
        text=[format_inr(v) for v in city_dyn_df["cm_per_order_inr"]],
    )
    fig_city.update_layout(coloraxis_showscale=False)
    st.plotly_chart(
        style_plotly_fig(fig_city, "Filtered CM per Order by City (INR)"),
        use_container_width=True,
    )

with col_b:
    store_df = run_sql_query(
        f"""
        WITH store_orders AS (
            SELECT
                o.store_id,
                o.city,
                COUNT(*) AS orders,
                SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0) AS var_cm
            FROM delivered_orders o
            JOIN cost_rider_by_hour c ON o.order_hour = c.hour
            WHERE {where_sql}
            GROUP BY o.store_id, o.city
        ),
        store_cal AS (
            SELECT
                store_id,
                city,
                COUNT(*) AS store_nights,
                SUM(night_store_cost_inr) AS fixed_cost
            FROM night_store_calendar
            WHERE city IN ({cities_sql})
              AND store_id IN ({stores_sql})
              AND night_date BETWEEN DATE '{d_start}' AND DATE '{d_end}'
              AND order_week BETWEEN {int(w_start)} AND {int(w_end)}
            GROUP BY store_id, city
        )
        SELECT
            so.store_id,
            so.city,
            so.orders,
            COALESCE(sc.store_nights, 0) AS store_nights,
            ROUND(so.var_cm - {'COALESCE(sc.fixed_cost, 0.0)' if include_night_fixed else '0.0'}, 2) AS total_cm_inr
        FROM store_orders so
        LEFT JOIN store_cal sc ON so.store_id = sc.store_id
        ORDER BY total_cm_inr ASC
        """
    )
    fig_store = px.bar(
        store_df,
        x="store_id",
        y="total_cm_inr",
        color="city",
        hover_data=["orders", "store_nights"],
    )
    st.plotly_chart(
        style_plotly_fig(fig_store, "Filtered Store Profitability (Total CM, INR)"),
        use_container_width=True,
    )

# Hourly Profitability Heatmap (Hour x City)
hourly_city = run_sql_query(
    f"""
    SELECT
        o.city,
        o.order_hour,
        AVG(0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0) AS var_cm_per_order
    FROM delivered_orders o
    JOIN cost_rider_by_hour c ON o.order_hour = c.hour
    WHERE {where_sql}
    GROUP BY o.city, o.order_hour
    ORDER BY o.city, o.order_hour
    """
)
pivot_hm = hourly_city.pivot(index="city", columns="order_hour", values="var_cm_per_order")
fig_hm = px.imshow(
    pivot_hm,
    aspect="auto",
    color_continuous_scale=[PALETTE["negative"], PALETTE["night"], PALETTE["positive"]],
    labels=dict(x="IST Hour (0–23)", y="City", color="Var CM/Order (₹)"),
)
st.plotly_chart(
    style_plotly_fig(fig_hm, "Hourly Variable Contribution Margin per Order (City × IST Hour)", height=340),
    use_container_width=True,
)

# Break-Even Analysis & Store Table
ue_official = load_report_csv("unit_economics.csv")
st.subheader("Synthetic Demo Break-Even & Store-Night Summary" if is_demo_mode() else "Official Break-Even & Store-Night Fixed Cost Summary")
st.caption("Full post-launch dataset baseline; not affected by sidebar filters.")
if ue_official.empty:
    st.info("Unit economics summary CSV is not available.")
else:
    st.dataframe(ue_official, use_container_width=True, hide_index=True)
render_csv_download(store_df, "store_night_profitability.csv", "Download Store Profitability CSV")
