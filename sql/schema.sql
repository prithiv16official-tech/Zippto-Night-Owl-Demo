-- Zippto Night Owl Intelligence — DuckDB Analytical Schema (Phase 2)

CREATE OR REPLACE TABLE customers (
    customer_id VARCHAR PRIMARY KEY,
    city VARCHAR NOT NULL,
    signup_date DATE NOT NULL
);

CREATE OR REPLACE TABLE stores (
    store_id VARCHAR PRIMARY KEY,
    city VARCHAR NOT NULL,
    night_enabled BOOLEAN NOT NULL
);

CREATE OR REPLACE TABLE riders (
    rider_id VARCHAR PRIMARY KEY,
    city VARCHAR NOT NULL
);

CREATE OR REPLACE TABLE experiment_assignment (
    customer_id VARCHAR PRIMARY KEY,
    experiment_group VARCHAR NOT NULL,
    assigned_at DATE NOT NULL
);

CREATE OR REPLACE TABLE cost_rider_by_hour (
    hour INTEGER PRIMARY KEY,
    rider_cost_per_order DOUBLE NOT NULL
);

CREATE OR REPLACE TABLE delivered_orders (
    order_id VARCHAR PRIMARY KEY,
    customer_id VARCHAR NOT NULL,
    store_id VARCHAR NOT NULL,
    rider_id VARCHAR NOT NULL,
    city VARCHAR NOT NULL,
    created_at_ist TIMESTAMP NOT NULL,
    order_date DATE NOT NULL,
    order_hour INTEGER NOT NULL,
    order_week INTEGER NOT NULL,
    is_night BOOLEAN NOT NULL,
    is_post_launch BOOLEAN NOT NULL,
    source_system VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    gmv DOUBLE NOT NULL,
    discount DOUBLE NOT NULL,
    delivery_fee DOUBLE NOT NULL,
    promo_code VARCHAR,
    promised_minutes INTEGER NOT NULL,
    delivered_minutes DOUBLE NOT NULL,
    is_on_time BOOLEAN NOT NULL,
    refund_amount DOUBLE NOT NULL,
    net_gmv DOUBLE NOT NULL,
    is_test BOOLEAN NOT NULL
);

CREATE OR REPLACE TABLE refunds (
    refund_order_id VARCHAR PRIMARY KEY,
    base_order_id VARCHAR NOT NULL,
    customer_id VARCHAR NOT NULL,
    store_id VARCHAR NOT NULL,
    rider_id VARCHAR NOT NULL,
    city VARCHAR NOT NULL,
    created_at_ist TIMESTAMP NOT NULL,
    order_date DATE NOT NULL,
    order_hour INTEGER NOT NULL,
    order_week INTEGER NOT NULL,
    is_night BOOLEAN NOT NULL,
    is_post_launch BOOLEAN NOT NULL,
    source_system VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    refund_gmv DOUBLE NOT NULL,
    refund_amount DOUBLE NOT NULL,
    discount DOUBLE NOT NULL,
    delivery_fee DOUBLE NOT NULL,
    promo_code VARCHAR
);

CREATE OR REPLACE TABLE night_store_calendar (
    store_id VARCHAR NOT NULL,
    city VARCHAR NOT NULL,
    night_date DATE NOT NULL,
    order_week INTEGER NOT NULL,
    night_order_count INTEGER NOT NULL,
    night_store_cost_inr DOUBLE NOT NULL,
    PRIMARY KEY (store_id, night_date)
);

CREATE OR REPLACE TABLE data_cleaning_audit (
    step_order INTEGER PRIMARY KEY,
    step_name VARCHAR NOT NULL,
    before_count INTEGER NOT NULL,
    after_count INTEGER NOT NULL,
    rows_affected INTEGER NOT NULL,
    notes VARCHAR NOT NULL
);
