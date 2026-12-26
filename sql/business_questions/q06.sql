-- Q06: What is the contribution margin per order for night and for day orders since launch?
-- Official cost_sheet.json formula:
--   net_revenue = 0.22 * (gmv - discount) + delivery_fee
--   packaging_cost = 7.0 per order
--   rider_cost = cost_rider_by_hour.rider_cost_per_order by IST order_hour
--   night_store_cost = 2300.0 per night-enabled store per night since launch (from night_store_calendar, incl. 0-order store-nights)
WITH order_economics AS (
    SELECT
        o.is_night,
        COUNT(*) AS orders,
        SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee) AS net_revenue_inr,
        SUM(c.rider_cost_per_order) AS rider_cost_inr,
        SUM(7.0) AS packaging_cost_inr
    FROM delivered_orders o
    JOIN cost_rider_by_hour c ON o.order_hour = c.hour
    WHERE o.is_post_launch = TRUE
    GROUP BY o.is_night
),
store_night_cost AS (
    SELECT
        TRUE AS is_night,
        SUM(night_store_cost_inr) AS night_store_cost_inr
    FROM night_store_calendar
)
SELECT
    CASE WHEN oe.is_night THEN 'Night' ELSE 'Day' END AS daypart,
    oe.orders,
    ROUND(oe.net_revenue_inr, 2) AS net_revenue_inr,
    ROUND(oe.rider_cost_inr, 2) AS rider_cost_inr,
    ROUND(oe.packaging_cost_inr, 2) AS packaging_cost_inr,
    ROUND(COALESCE(snc.night_store_cost_inr, 0.0), 2) AS night_store_cost_inr,
    ROUND(
        oe.net_revenue_inr - oe.rider_cost_inr - oe.packaging_cost_inr - COALESCE(snc.night_store_cost_inr, 0.0),
        2
    ) AS total_contribution_margin_inr,
    ROUND(
        (oe.net_revenue_inr - oe.rider_cost_inr - oe.packaging_cost_inr - COALESCE(snc.night_store_cost_inr, 0.0))
        / NULLIF(oe.orders, 0),
        2
    ) AS contribution_margin_per_order_inr
FROM order_economics oe
LEFT JOIN store_night_cost snc ON oe.is_night = snc.is_night
ORDER BY oe.is_night DESC;
