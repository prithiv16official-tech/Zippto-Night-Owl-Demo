-- Zippto Night Owl Intelligence — Phase 4 Experiment Analysis SQL
-- Intention-to-Treat (ITT) user-level and weekly aggregates preserving the complete assigned-user population.

-- 1. User-level ITT summary (post-launch night & overall, plus pre-launch baseline)
WITH user_orders AS (
    SELECT
        o.customer_id,
        SUM(CASE WHEN NOT o.is_post_launch THEN 1 ELSE 0 END) AS pre_orders,
        SUM(CASE WHEN NOT o.is_post_launch THEN o.gmv ELSE 0.0 END) AS pre_gmv,
        SUM(CASE WHEN o.is_post_launch THEN 1 ELSE 0 END) AS post_orders,
        SUM(CASE WHEN o.is_post_launch AND o.is_night THEN 1 ELSE 0 END) AS post_night_orders,
        SUM(CASE WHEN o.is_post_launch AND NOT o.is_night THEN 1 ELSE 0 END) AS post_day_orders,
        SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.gmv ELSE 0.0 END) AS post_night_gmv,
        SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.refund_amount ELSE 0.0 END) AS post_night_refund,
        SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.net_gmv ELSE 0.0 END) AS post_night_net_gmv,
        SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.delivery_fee ELSE 0.0 END) AS post_night_delivery_fee,
        SUM(
            CASE
                WHEN o.is_post_launch AND o.is_night
                THEN (0.22 * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - 7.0)
                ELSE 0.0
            END
        ) AS post_night_variable_cm
    FROM delivered_orders o
    JOIN cost_rider_by_hour c ON o.order_hour = c.hour
    GROUP BY o.customer_id
)
SELECT
    e.experiment_group,
    COUNT(*) AS assigned_users,
    SUM(CASE WHEN COALESCE(u.post_night_orders, 0) >= 1 THEN 1 ELSE 0 END) AS night_converted_users,
    SUM(CASE WHEN COALESCE(u.post_night_orders, 0) >= 2 THEN 1 ELSE 0 END) AS night_repeat_users,
    SUM(COALESCE(u.post_night_orders, 0)) AS total_night_orders,
    SUM(COALESCE(u.post_orders, 0)) AS total_post_orders,
    ROUND(SUM(COALESCE(u.post_night_gmv, 0.0)), 2) AS total_night_gmv,
    ROUND(SUM(COALESCE(u.post_night_refund, 0.0)), 2) AS total_night_refund,
    ROUND(SUM(COALESCE(u.post_night_net_gmv, 0.0)), 2) AS total_night_net_gmv,
    ROUND(SUM(COALESCE(u.post_night_delivery_fee, 0.0)), 2) AS total_night_delivery_fee,
    ROUND(SUM(COALESCE(u.post_night_variable_cm, 0.0)), 2) AS total_night_variable_cm
FROM experiment_assignment e
LEFT JOIN user_orders u ON e.customer_id = u.customer_id
GROUP BY e.experiment_group
ORDER BY e.experiment_group;
