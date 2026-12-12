
-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    AVG(s.monthly_charges_inr) AS avg_charges_inr,
    100.0 * SUM(CASE WHEN s.churned = 1 THEN 1 ELSE 0 END)
        / COUNT(s.subscriber_id) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents a
LEFT JOIN tickets t ON a.agent_id = t.agent_id
WHERE t.agent_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
)
SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        UNION ALL
        SELECT subscriber_id FROM router
    )) AS n_union_all,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        UNION
        SELECT subscriber_id FROM router
    )) AS n_union,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        INTERSECT
        SELECT subscriber_id FROM router
    )) AS n_intersect,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        EXCEPT
        SELECT subscriber_id FROM router
    )) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH subscriber_avg AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
overall_avg AS (
    SELECT AVG(resolution_hours) AS overall_avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM subscriber_avg
WHERE avg_hours > (SELECT overall_avg_hours FROM overall_avg)
ORDER BY avg_hours DESC, subscriber_id
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city, subscriber_id, monthly_charges_inr,
    row_num, rnk, dense_rnk, city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id ORDER BY month
        ) AS previous_usage,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_avg
    FROM monthly_usage
)
SELECT
    subscriber_id,
    MAX(CASE WHEN month = '2026-10' THEN data_gb END)
        AS usage_oct_gb,
    MAX(CASE WHEN month = '2026-09' THEN data_gb END)
        AS usage_sep_gb,
    ROUND(
        100.0 * (
            MAX(CASE WHEN month = '2026-10' THEN data_gb END)
            - MAX(CASE WHEN month = '2026-09' THEN data_gb END)
        ) / NULLIF(
            MAX(CASE WHEN month = '2026-09' THEN data_gb END), 0
        ), 2
    ) AS usage_change_pct,
    ROUND(MAX(CASE WHEN month = '2026-10' THEN moving_avg END), 2)
        AS usage_3m_avg_gb
FROM usage_window
GROUP BY subscriber_id
ORDER BY subscriber_id;

-- name: q09_features
WITH base_features AS (
    SELECT
        s.subscriber_id,
        p.line,
        s.contract,
        s.tenure_months,
        s.monthly_charges_inr,
        s.support_calls_30d,
        s.autopay,
        u.usage_change_pct,
        u.usage_3m_avg_gb,
        s.cancellation_reason,
        s.retention_offer_declined,
        s.churned
    FROM subscribers s
    INNER JOIN plans p
        ON s.plan_id = p.plan_id
    INNER JOIN (
        SELECT
            subscriber_id,
            ROUND(
                100.0 * (
                    MAX(CASE WHEN month = '2026-10' THEN data_gb END)
                    - MAX(CASE WHEN month = '2026-09' THEN data_gb END)
                ) / NULLIF(
                    MAX(CASE WHEN month = '2026-09' THEN data_gb END), 0
                ), 2
            ) AS usage_change_pct,
            ROUND(
                MAX(CASE WHEN month = '2026-10' THEN moving_avg END), 2
            ) AS usage_3m_avg_gb
        FROM (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id ORDER BY month
                ) AS previous_usage,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS moving_avg
            FROM monthly_usage
        ) usage_window
        GROUP BY subscriber_id
    ) u
        ON s.subscriber_id = u.subscriber_id
),
ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
)
SELECT
    b.subscriber_id,
    b.line,
    b.contract,
    b.tenure_months,
    b.monthly_charges_inr,
    b.support_calls_30d,
    b.autopay,
    ts.tickets_90d,
    ts.avg_resolution_hours,
    hp.high_priority_tickets,
    b.usage_change_pct,
    b.usage_3m_avg_gb,
    b.cancellation_reason,
    b.retention_offer_declined,
    b.churned
FROM base_features b
LEFT JOIN ticket_summary ts
    ON b.subscriber_id = ts.subscriber_id
LEFT JOIN high_priority hp
    ON b.subscriber_id = hp.subscriber_id
ORDER BY b.subscriber_id;
