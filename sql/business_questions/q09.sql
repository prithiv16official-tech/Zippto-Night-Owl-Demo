-- Q09: What is the refund rate (refunded GMV as % of GMV) for night and for day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    COUNT(*) AS delivered_orders,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv_inr,
    ROUND(
        100.0 * SUM(refund_amount) / NULLIF(SUM(gmv), 0),
        4
    ) AS refund_rate_pct
FROM delivered_orders
WHERE is_post_launch = TRUE
GROUP BY is_night
ORDER BY is_night DESC;
