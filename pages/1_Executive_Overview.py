"""Page 1 — Executive Overview."""

from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_utils import (
    PALETTE,
    build_where_clause,
    format_inr,
    format_inr_compact,
    render_csv_download,
    render_global_filters,
    kpi_card_html,
    render_kpi_grid,
    run_sql_query,
    should_include_night_fixed_cost,
    style_plotly_fig,
)

st.title("Executive Overview")
st.caption("Service performance across cleaned delivered orders (IST) with dynamic filters.")

filters = render_global_filters()
where_sql = build_where_clause(filters, table_alias="o")

# Build store-night fixed cost filter matching selected cities, stores, dates, weeks, and daypart
d_start, d_end = filters["date_range"]
w_start, w_end = filters["week_range"]
cities_sql = ", ".join(f"'{c}'" for c in filters["cities"])
stores_sql = ", ".join(f"'{s}'" for s in filters["stores"])
include_night_fixed = should_include_night_fixed_cost(filters)

kpi_df = run_sql_query(
    f"""
    WITH filtered_orders AS (
        SELECT
            o.*,
            (0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0) AS var_cm
        FROM delivered_orders o
        JOIN cost_rider_by_hour c ON o.order_hour = c.hour
        WHERE {where_sql}
    ),
    cust_counts AS (
        SELECT customer_id, COUNT(*) AS n_orders
        FROM filtered_orders
        GROUP BY customer_id
    ),
    fixed_cost AS (
        SELECT COALESCE(SUM(night_store_cost_inr), 0.0) AS store_cost
        FROM night_store_calendar
        WHERE city IN ({cities_sql})
          AND store_id IN ({stores_sql})
          AND night_date BETWEEN DATE '{d_start}' AND DATE '{d_end}'
          AND order_week BETWEEN {int(w_start)} AND {int(w_end)}
    )
    SELECT
        COUNT(*) AS delivered_orders,
        SUM(net_gmv) AS net_gmv,
        AVG(gmv) AS aov,
        SUM(var_cm) AS total_var_cm,
        (SELECT store_cost FROM fixed_cost) AS night_store_cost,
        100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END) AS on_time_pct,
        (SELECT 100.0 * AVG(CASE WHEN n_orders >= 2 THEN 1.0 ELSE 0.0 END) FROM cust_counts) AS repeat_rate_pct
    FROM filtered_orders
    """
)

if kpi_df.empty or pd.isna(kpi_df.iloc[0]["delivered_orders"]) or int(kpi_df.iloc[0]["delivered_orders"]) == 0:
    st.warning("No delivered orders match the selected filters. Adjust or reset filters in the sidebar.")
    st.stop()
k = kpi_df.iloc[0]

fixed_cost_val = float(k["night_store_cost"]) if include_night_fixed else 0.0
total_cm = float(k["total_var_cm"]) - fixed_cost_val
cm_per_order = total_cm / int(k["delivered_orders"])
cm_label = "CM / Order" if include_night_fixed else "Variable CM / Order"
if not include_night_fixed:
    st.caption("Variable contribution margin: shared night-store fixed costs are excluded under this filter scope.")

render_kpi_grid(
    kpi_card_html('Delivered Orders', f"{int(k['delivered_orders']):,}"),
    kpi_card_html('Net GMV', format_inr_compact(k['net_gmv']), format_inr(k['net_gmv'])),
    kpi_card_html('Avg Order Value', format_inr(k['aov'])),
    kpi_card_html(cm_label, format_inr(cm_per_order), f'Total: {format_inr_compact(total_cm)}', delta_tone='pos' if cm_per_order >= 0 else 'neg'),
    kpi_card_html('Repeat Rate', f"{k['repeat_rate_pct']:.2f}%"),
    kpi_card_html('On-Time Delivery', f"{k['on_time_pct']:.2f}%"),
)

# Day vs Night & Weekly Trends
col_left, col_right = st.columns(2)

with col_left:
    daypart_df = run_sql_query(
        f"""
        SELECT
            CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS daypart,
            COUNT(*) AS orders,
            SUM(o.net_gmv) AS net_gmv,
            AVG(o.gmv) AS aov,
            100.0 * AVG(CASE WHEN o.is_on_time THEN 1.0 ELSE 0.0 END) AS on_time_pct,
            SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0) AS var_cm
        FROM delivered_orders o
        JOIN cost_rider_by_hour c ON o.order_hour = c.hour
        WHERE {where_sql}
        GROUP BY o.is_night
        ORDER BY o.is_night DESC
        """
    )
    daypart_df["night_store_cost"] = daypart_df["daypart"].apply(
        lambda d: fixed_cost_val if d == "Night" else 0.0
    )
    daypart_df["total_cm"] = daypart_df["var_cm"] - daypart_df["night_store_cost"]
    daypart_df["cm_per_order"] = daypart_df["total_cm"] / daypart_df["orders"]

    fig_dp = go.Figure(
        data=[
            go.Bar(
                x=daypart_df["daypart"],
                y=daypart_df["cm_per_order"],
                marker_color=[
                    PALETTE["night"] if d == "Night" else PALETTE["day"]
                    for d in daypart_df["daypart"]
                ],
                text=[format_inr(v) for v in daypart_df["cm_per_order"]],
                textposition="auto",
            )
        ]
    )
    st.plotly_chart(
        style_plotly_fig(fig_dp, "Contribution Margin per Order: Night vs Day (INR)"),
        use_container_width=True,
    )

with col_right:
    weekly_df = run_sql_query(
        f"""
        SELECT
            o.order_week,
            CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS daypart,
            COUNT(*) AS orders,
            SUM(o.net_gmv) AS net_gmv
        FROM delivered_orders o
        WHERE {where_sql}
        GROUP BY o.order_week, o.is_night
        ORDER BY o.order_week, o.is_night DESC
        """
    )
    fig_wk = px.line(
        weekly_df,
        x="order_week",
        y="orders",
        color="daypart",
        markers=True,
        color_discrete_map={"Night": PALETTE["night"], "Day": PALETTE["day"]},
    )
    st.plotly_chart(
        style_plotly_fig(fig_wk, "Weekly Delivered Orders Trend (Weeks 1–16)"),
        use_container_width=True,
    )

# City Profitability Summary
city_df = run_sql_query(
    f"""
    WITH city_orders AS (
        SELECT
            o.city,
            COUNT(*) AS orders,
            SUM(o.net_gmv) AS net_gmv,
            AVG(o.gmv) AS aov,
            100.0 * AVG(CASE WHEN o.is_on_time THEN 1.0 ELSE 0.0 END) AS on_time_pct,
            SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0) AS var_cm
        FROM delivered_orders o
        JOIN cost_rider_by_hour c ON o.order_hour = c.hour
        WHERE {where_sql}
        GROUP BY o.city
    ),
    city_fixed AS (
        SELECT city, COALESCE(SUM(night_store_cost_inr), 0.0) AS store_cost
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
        co.net_gmv,
        co.aov,
        co.on_time_pct,
        co.var_cm - { 'COALESCE(cf.store_cost, 0.0)' if include_night_fixed else '0.0' } AS total_cm,
        (co.var_cm - { 'COALESCE(cf.store_cost, 0.0)' if include_night_fixed else '0.0' }) / co.orders AS cm_per_order
    FROM city_orders co
    LEFT JOIN city_fixed cf ON co.city = cf.city
    ORDER BY net_gmv DESC
    """
)

st.subheader("City Profitability Summary")
st.dataframe(city_df, use_container_width=True, hide_index=True)
render_csv_download(city_df, "executive_city_summary.csv", "Download City Summary CSV")

night_dp = daypart_df[daypart_df["daypart"] == "Night"]
day_dp = daypart_df[daypart_df["daypart"] == "Day"]
total_filt_orders = int(k["delivered_orders"])
night_ord_cnt = int(night_dp["orders"].iloc[0]) if not night_dp.empty else 0
night_share_pct = (100.0 * night_ord_cnt / total_filt_orders) if total_filt_orders > 0 else 0.0
night_cm_ord = float(night_dp["cm_per_order"].iloc[0]) if not night_dp.empty else None
day_cm_ord = float(day_dp["cm_per_order"].iloc[0]) if not day_dp.empty else None
night_sla = f"{float(night_dp['on_time_pct'].iloc[0]):.2f}%" if not night_dp.empty else "N/A"
day_sla = f"{float(day_dp['on_time_pct'].iloc[0]):.2f}%" if not day_dp.empty else "N/A"

st.markdown(
    f"""
    <div class="section-card">
        <strong>Filtered Selection Summary:</strong>
        <ul>
            <li>Night orders account for <strong>{night_share_pct:.2f}%</strong> of selected volume ({night_ord_cnt:,} / {total_filt_orders:,}), with <strong>{night_sla}</strong> on-time SLA vs <strong>{day_sla}</strong> daytime.</li>
            <li>Contribution margin per order in current selection (unavailable segments are N/A): Night <strong>{format_inr(night_cm_ord) if night_cm_ord is not None else "N/A"}</strong> vs Day <strong>{format_inr(day_cm_ord) if day_cm_ord is not None else "N/A"}</strong> (night-store fixed cost applied: <strong>{format_inr(fixed_cost_val)}</strong>).</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
