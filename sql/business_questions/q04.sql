-- Q04: What is the average order value (GMV) of night orders and of day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    COUNT(*) AS delivered_orders,
    ROUND(SUM(gmv), 2) AS total_gmv_inr,
    ROUND(AVG(gmv), 2) AS avg_order_value_inr
FROM delivered_orders
WHERE is_post_launch = TRUE
GROUP BY is_night
ORDER BY is_night DESC;
