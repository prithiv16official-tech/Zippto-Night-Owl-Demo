-- Q07: Which city has the most negative contribution margin per night order?
WITH city_night_orders AS (
    SELECT
        o.city,
        COUNT(*) AS night_orders,
        SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee) AS net_revenue_inr,
        SUM(c.rider_cost_per_order) AS rider_cost_inr,
        SUM(7.0) AS packaging_cost_inr
    FROM delivered_orders o
    JOIN cost_rider_by_hour c ON o.order_hour = c.hour
    WHERE o.is_post_launch = TRUE
      AND o.is_night = TRUE
    GROUP BY o.city
),
city_store_night_cost AS (
    SELECT
        city,
        SUM(night_store_cost_inr) AS night_store_cost_inr
    FROM night_store_calendar
    GROUP BY city
)
SELECT
    cno.city,
    cno.night_orders,
    ROUND(cno.net_revenue_inr, 2) AS net_revenue_inr,
    ROUND(cno.rider_cost_inr, 2) AS rider_cost_inr,
    ROUND(cno.packaging_cost_inr, 2) AS packaging_cost_inr,
    ROUND(csnc.night_store_cost_inr, 2) AS night_store_cost_inr,
    ROUND(
        cno.net_revenue_inr - cno.rider_cost_inr - cno.packaging_cost_inr - csnc.night_store_cost_inr,
        2
    ) AS total_contribution_margin_inr,
    ROUND(
        (cno.net_revenue_inr - cno.rider_cost_inr - cno.packaging_cost_inr - csnc.night_store_cost_inr)
        / NULLIF(cno.night_orders, 0),
        2
    ) AS contribution_margin_per_night_order_inr
FROM city_night_orders cno
JOIN city_store_night_cost csnc ON cno.city = csnc.city
ORDER BY contribution_margin_per_night_order_inr ASC;
