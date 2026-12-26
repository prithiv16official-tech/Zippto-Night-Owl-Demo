-- Q12: Experiment: how many night orders per assigned user did the free-delivery group and the control group place since launch, and what is the % lift?
WITH group_metrics AS (
    SELECT
        e.experiment_group,
        COUNT(DISTINCT e.customer_id) AS assigned_users,
        COUNT(o.order_id) AS night_orders,
        COUNT(o.order_id) * 1.0 / NULLIF(COUNT(DISTINCT e.customer_id), 0) AS night_orders_per_user
    FROM experiment_assignment e
    LEFT JOIN delivered_orders o
        ON e.customer_id = o.customer_id
        AND o.is_post_launch = TRUE
        AND o.is_night = TRUE
    GROUP BY e.experiment_group
),
pivoted AS (
    SELECT
        MAX(CASE WHEN experiment_group = 'free_delivery' THEN assigned_users END) AS free_delivery_users,
        MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders END) AS free_delivery_night_orders,
        MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END) AS free_delivery_orders_per_user,
        MAX(CASE WHEN experiment_group = 'control' THEN assigned_users END) AS control_users,
        MAX(CASE WHEN experiment_group = 'control' THEN night_orders END) AS control_night_orders,
        MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) AS control_orders_per_user
    FROM group_metrics
)
SELECT
    free_delivery_users,
    free_delivery_night_orders,
    ROUND(free_delivery_orders_per_user, 6) AS free_delivery_orders_per_user,
    control_users,
    control_night_orders,
    ROUND(control_orders_per_user, 6) AS control_orders_per_user,
    ROUND(
        100.0 * (free_delivery_orders_per_user - control_orders_per_user) / NULLIF(control_orders_per_user, 0),
        4
    ) AS pct_lift
FROM pivoted;
