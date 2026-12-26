-- Q03: What share of orders since launch are night orders (%)?
SELECT
    COUNT(*) AS post_launch_orders,
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    ROUND(
        100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        4
    ) AS night_order_share_pct
FROM delivered_orders
WHERE is_post_launch = TRUE;
