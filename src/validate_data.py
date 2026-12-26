"""Phase 2 Data Validation Module for Zippto Night Owl Intelligence.

Runs schema, referential integrity, business-rule, and completeness checks
against data/processed/zippto.duckdb.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from src.config import PROCESSED_DATA_DIR

CANONICAL_CITIES = ("Bengaluru", "Mumbai", "Gurugram", "Hyderabad")


def run_validations(db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb") -> list[dict[str, Any]]:
    """Run all data quality and integrity checks on the DuckDB database."""
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB database not found: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    checks: list[dict[str, Any]] = []

    def check_zero(name: str, sql: str, description: str) -> None:
        val = int(con.execute(sql).fetchone()[0])
        checks.append(
            {
                "check": name,
                "passed": val == 0,
                "violation_count": val,
                "description": description,
            }
        )

    try:
        # 1. Primary key uniqueness
        check_zero(
            "unique_delivered_order_id",
            "SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM delivered_orders",
            "delivered_orders.order_id must be unique",
        )
        check_zero(
            "unique_refund_order_id",
            "SELECT COUNT(*) - COUNT(DISTINCT refund_order_id) FROM refunds",
            "refunds.refund_order_id must be unique",
        )
        check_zero(
            "unique_experiment_customer_id",
            "SELECT COUNT(*) - COUNT(DISTINCT customer_id) FROM experiment_assignment",
            "experiment_assignment.customer_id must be unique",
        )

        # 2. No test orders
        check_zero(
            "no_test_orders_in_delivered",
            "SELECT COUNT(*) FROM delivered_orders WHERE is_test = TRUE",
            "Test orders must be excluded from delivered_orders",
        )

        # 3. Canonical city names
        city_list = ", ".join(f"'{c}'" for c in CANONICAL_CITIES)
        check_zero(
            "valid_cities_delivered_orders",
            f"SELECT COUNT(*) FROM delivered_orders WHERE city NOT IN ({city_list})",
            "delivered_orders.city must be canonical",
        )
        check_zero(
            "valid_cities_refunds",
            f"SELECT COUNT(*) FROM refunds WHERE city NOT IN ({city_list})",
            "refunds.city must be canonical",
        )

        # 4. Referential integrity
        check_zero(
            "fk_orders_customers",
            "SELECT COUNT(*) FROM delivered_orders o LEFT JOIN customers c ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL",
            "All delivered_orders.customer_id must exist in customers",
        )
        check_zero(
            "fk_orders_stores",
            "SELECT COUNT(*) FROM delivered_orders o LEFT JOIN stores s ON o.store_id = s.store_id WHERE s.store_id IS NULL",
            "All delivered_orders.store_id must exist in stores",
        )
        check_zero(
            "fk_orders_riders",
            "SELECT COUNT(*) FROM delivered_orders o LEFT JOIN riders r ON o.rider_id = r.rider_id WHERE r.rider_id IS NULL",
            "All delivered_orders.rider_id must exist in riders",
        )
        check_zero(
            "fk_refunds_delivered_orders",
            "SELECT COUNT(*) FROM refunds r LEFT JOIN delivered_orders o ON r.base_order_id = o.order_id WHERE o.order_id IS NULL",
            "All refunds.base_order_id must link to delivered_orders.order_id",
        )
        check_zero(
            "fk_experiment_customers",
            "SELECT COUNT(*) FROM experiment_assignment e LEFT JOIN customers c ON e.customer_id = c.customer_id WHERE c.customer_id IS NULL",
            "All experiment_assignment.customer_id must exist in customers",
        )

        # 5. Business logic & sign handling
        check_zero(
            "night_hour_consistency",
            "SELECT COUNT(*) FROM delivered_orders WHERE is_night != (order_hour >= 0 AND order_hour < 4)",
            "is_night must equal (0 <= order_hour < 4)",
        )
        check_zero(
            "post_launch_consistency",
            "SELECT COUNT(*) FROM delivered_orders WHERE is_post_launch != (created_at_ist >= TIMESTAMP '2026-09-28 00:00:00')",
            "is_post_launch must equal (created_at_ist >= 2026-09-28 00:00:00)",
        )
        check_zero(
            "delivered_positive_gmv",
            "SELECT COUNT(*) FROM delivered_orders WHERE gmv <= 0 OR discount < 0 OR discount > gmv OR delivery_fee < 0",
            "delivered_orders financial amounts must be valid (gmv > 0, 0 <= discount <= gmv, delivery_fee >= 0)",
        )
        check_zero(
            "refund_negative_gmv",
            "SELECT COUNT(*) FROM refunds WHERE refund_gmv >= 0 OR refund_amount <= 0",
            "refunds.refund_gmv must be negative and refund_amount positive",
        )
        check_zero(
            "net_gmv_formula",
            "SELECT COUNT(*) FROM delivered_orders WHERE ABS(net_gmv - (gmv - refund_amount)) > 1e-6",
            "net_gmv must equal gmv - refund_amount",
        )

        # 6. Zero-order users & zero-order store-nights preserved
        zero_order_users = int(
            con.execute(
                """
                SELECT COUNT(*)
                FROM experiment_assignment e
                LEFT JOIN delivered_orders o ON e.customer_id = o.customer_id
                WHERE o.order_id IS NULL
                """
            ).fetchone()[0]
        )
        checks.append(
            {
                "check": "preserve_zero_order_experiment_users",
                "passed": zero_order_users > 0,
                "violation_count": 0 if zero_order_users > 0 else 1,
                "description": f"Assigned experiment users with 0 delivered orders preserved ({zero_order_users:,} users)",
            }
        )

        expected_cal_rows, actual_cal_rows = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM stores WHERE night_enabled) *
                (DATEDIFF('day', DATE '2026-09-28', (SELECT MAX(order_date) FROM delivered_orders)) + 1),
                COUNT(*)
            FROM night_store_calendar
            """
        ).fetchone()
        cal_complete = (expected_cal_rows == actual_cal_rows) and (actual_cal_rows > 0)
        checks.append(
            {
                "check": "complete_night_store_calendar",
                "passed": cal_complete,
                "violation_count": abs(int(expected_cal_rows) - int(actual_cal_rows)),
                "description": f"Complete night-enabled store calendar ({actual_cal_rows:,} / {expected_cal_rows:,} store-nights; includes zero-order capability)",
            }
        )
    finally:
        con.close()

    return checks


def main() -> None:
    """Run validations and exit with non-zero code if any check fails."""
    results = run_validations()
    failed = [r for r in results if not r["passed"]]
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['check']}: {r['description']} (violations={r['violation_count']})")
    if failed:
        raise SystemExit(1)
    print(f"All {len(results)} validation checks passed.")


if __name__ == "__main__":
    main()
