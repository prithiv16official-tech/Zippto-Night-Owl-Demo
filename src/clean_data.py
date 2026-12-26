"""Phase 2 Data Cleaning Pipeline for Zippto Night Owl Intelligence.

Reads raw datasets from data/raw/ (without modifying them), applies deterministic
cleaning and feature engineering, builds data/processed/zippto.duckdb, and writes
the cleaning audit log to reports/data_cleaning_audit.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    IST_TIMEZONE,
    NIGHT_END_HOUR_IST,
    NIGHT_START_HOUR_IST,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
)

# Dataset week 1 start date (2026-08-03) and Night Owl launch timestamp (Week 9)
DATASET_START_DATE = pd.Timestamp("2026-08-03")
LAUNCH_NAIVE_IST = pd.Timestamp("2026-09-28 00:00:00")

CITY_CANONICAL_MAP: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "banglore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def standardize_city(series: pd.Series) -> pd.Series:
    """Strip whitespace and map known city aliases to canonical names."""
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(CITY_CANONICAL_MAP).fillna(series.astype(str).str.strip())


def convert_mixed_timestamps_to_ist(df: pd.DataFrame) -> tuple[pd.Series, int]:
    """Convert mixed UTC ('Z' / legacy_pos) and naive IST ('app') timestamps to naive IST.

    Returns:
        (naive_ist_series, utc_row_count)
    """
    raw_ts = df["created_at"].astype(str)
    is_utc = raw_ts.str.endswith("Z") | (df["source_system"] == "legacy_pos")
    utc_count = int(is_utc.sum())

    result = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    if is_utc.any():
        utc_parsed = pd.to_datetime(raw_ts[is_utc], utc=True, errors="raise")
        ist_converted = utc_parsed.dt.tz_convert(IST_TIMEZONE).dt.tz_localize(None)
        result.loc[is_utc] = ist_converted

    is_ist = ~is_utc
    if is_ist.any():
        ist_parsed = pd.to_datetime(raw_ts[is_ist], format="%Y-%m-%d %H:%M:%S", errors="raise")
        result.loc[is_ist] = ist_parsed

    return result, utc_count


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add official IST calendar and Night Owl classification columns."""
    out = df.copy()
    ts = out["created_at_ist"]
    out["order_date"] = ts.dt.date
    out["order_hour"] = ts.dt.hour.astype(int)
    out["order_week"] = (((ts.dt.normalize() - DATASET_START_DATE).dt.days // 7) + 1).astype(int)
    out["is_night"] = (
        (out["order_hour"] >= NIGHT_START_HOUR_IST)
        & (out["order_hour"] < NIGHT_END_HOUR_IST)
    )
    out["is_post_launch"] = ts >= LAUNCH_NAIVE_IST
    return out


def clean_orders(raw_orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Execute deterministic cleaning pipeline on raw orders.csv.

    Returns:
        (delivered_orders, refunds, audit_rows)
    """
    audit: list[dict[str, Any]] = []
    step = 0

    def log_step(name: str, before: int, after: int, affected: int, notes: str) -> None:
        nonlocal step
        step += 1
        audit.append(
            {
                "step_order": step,
                "step_name": name,
                "before_count": int(before),
                "after_count": int(after),
                "rows_affected": int(affected),
                "notes": notes,
            }
        )

    n_raw = len(raw_orders)
    log_step("raw_orders_loaded", n_raw, n_raw, 0, "Raw orders.csv loaded read-only.")

    df = raw_orders.copy()

    # 1. Standardize city names
    canonical_cities = {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}
    non_canonical_count = int((~df["city"].isin(canonical_cities)).sum())
    df["city"] = standardize_city(df["city"])
    log_step(
        "standardize_city_names",
        n_raw,
        len(df),
        non_canonical_count,
        "Stripped whitespace and mapped aliases (BLR, Bombay, Gurgaon, Hyd, lowercase variants) to 4 canonical cities.",
    )

    # 2. Convert mixed UTC/IST timestamps to naive IST
    df["created_at_ist"], utc_count = convert_mixed_timestamps_to_ist(df)
    log_step(
        "convert_utc_to_ist",
        len(df),
        len(df),
        utc_count,
        "Converted legacy_pos/Z UTC timestamps to Asia/Kolkata (+05:30); preserved app naive IST timestamps.",
    )

    # 3. Exclude test orders (is_test == True)
    before_test = len(df)
    is_test_mask = df["is_test"] == True  # noqa: E712
    test_count = int(is_test_mask.sum())
    df = df[~is_test_mask].copy()
    log_step(
        "exclude_test_orders",
        before_test,
        len(df),
        test_count,
        "Excluded internal QA/test orders (is_test == True, synthetic illustration: C_SYNTH_QA).",
    )

    # 4. Remove duplicate order rows (exact + cross-system app/legacy_pos duplicates)
    # Sort so 'app' is deterministically preferred over 'legacy_pos' when deduplicating
    before_dedup = len(df)
    df = df.sort_values(
        by=["order_id", "status", "source_system", "created_at_ist"],
        ascending=[True, True, True, True],
    )
    df = df.drop_duplicates(subset=["order_id", "status"], keep="first").copy()
    dups_removed = before_dedup - len(df)
    log_step(
        "remove_duplicate_orders",
        before_dedup,
        len(df),
        dups_removed,
        "Deduplicated on (order_id, status) after city & IST normalization (removes exact and app/legacy_pos duplicates while keeping separate REFUNDED rows).",
    )

    # 5. Add time features
    df = add_time_features(df)

    # 6. Separate REFUNDED rows from original orders
    before_split = len(df)
    refund_mask = df["status"] == "REFUNDED"
    refunds_raw = df[refund_mask].copy()
    non_refunds = df[~refund_mask].copy()

    refunds = pd.DataFrame(
        {
            "refund_order_id": refunds_raw["order_id"],
            "base_order_id": refunds_raw["order_id"].astype(str).str.removesuffix("-R"),
            "customer_id": refunds_raw["customer_id"],
            "store_id": refunds_raw["store_id"],
            "rider_id": refunds_raw["rider_id"],
            "city": refunds_raw["city"],
            "created_at_ist": refunds_raw["created_at_ist"],
            "order_date": refunds_raw["order_date"],
            "order_hour": refunds_raw["order_hour"],
            "order_week": refunds_raw["order_week"],
            "is_night": refunds_raw["is_night"],
            "is_post_launch": refunds_raw["is_post_launch"],
            "source_system": refunds_raw["source_system"],
            "status": refunds_raw["status"],
            "refund_gmv": refunds_raw["gmv"].astype(float),
            "refund_amount": refunds_raw["gmv"].abs().astype(float),
            "discount": refunds_raw["discount"].astype(float),
            "delivery_fee": refunds_raw["delivery_fee"].astype(float),
            "promo_code": refunds_raw["promo_code"],
        }
    )
    log_step(
        "separate_refund_records",
        before_split,
        len(non_refunds),
        len(refunds),
        "Moved REFUNDED negative-GMV rows to dedicated refunds table linked via base_order_id = order_id without '-R'.",
    )

    # 7. Exclude CANCELLED / non-DELIVERED orders from delivered_orders
    before_deliv = len(non_refunds)
    deliv_mask = non_refunds["status"] == "DELIVERED"
    undelivered_count = int((~deliv_mask).sum())
    delivered = non_refunds[deliv_mask].copy()
    log_step(
        "filter_delivered_orders",
        before_deliv,
        len(delivered),
        undelivered_count,
        "Filtered to status == 'DELIVERED' for business metrics (excluded CANCELLED orders).",
    )

    # 8. Link refunds to delivered orders and compute derived metrics
    refund_by_order = (
        refunds.groupby("base_order_id", as_index=False)["refund_amount"]
        .sum()
        .rename(columns={"base_order_id": "order_id"})
    )
    delivered = delivered.merge(refund_by_order, on="order_id", how="left")
    delivered["refund_amount"] = delivered["refund_amount"].fillna(0.0).astype(float)
    delivered["net_gmv"] = (delivered["gmv"] - delivered["refund_amount"]).astype(float)
    delivered["is_on_time"] = (
        delivered["delivered_minutes"] <= delivered["promised_minutes"]
    )
    delivered["promised_minutes"] = delivered["promised_minutes"].astype(int)
    delivered["delivered_minutes"] = delivered["delivered_minutes"].astype(float)

    # Reorder columns cleanly to match sql/schema.sql
    delivered_cols = [
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "city",
        "created_at_ist",
        "order_date",
        "order_hour",
        "order_week",
        "is_night",
        "is_post_launch",
        "source_system",
        "status",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_on_time",
        "refund_amount",
        "net_gmv",
        "is_test",
    ]
    delivered = delivered[delivered_cols].reset_index(drop=True)
    refunds = refunds.reset_index(drop=True)

    return delivered, refunds, audit


def build_night_store_calendar(
    stores: pd.DataFrame,
    delivered_orders: pd.DataFrame,
    night_store_cost_inr: float,
) -> pd.DataFrame:
    """Build complete store-night calendar for all night-enabled stores since launch."""
    night_stores = stores[stores["night_enabled"] == True][["store_id", "city"]].copy()  # noqa: E712

    max_order_date = pd.Timestamp(delivered_orders["order_date"].max())
    launch_date = LAUNCH_NAIVE_IST.normalize()
    all_dates = pd.date_range(start=launch_date, end=max_order_date, freq="D")

    cal = night_stores.merge(
        pd.DataFrame({"night_date_ts": all_dates}),
        how="cross",
    )
    cal["night_date"] = cal["night_date_ts"].dt.date
    cal["order_week"] = (
        ((cal["night_date_ts"] - DATASET_START_DATE).dt.days // 7) + 1
    ).astype(int)

    # Count post-launch night delivered orders per store_id and order_date
    post_night = delivered_orders[
        delivered_orders["is_post_launch"] & delivered_orders["is_night"]
    ]
    counts = (
        post_night.groupby(["store_id", "order_date"], as_index=False)["order_id"]
        .count()
        .rename(columns={"order_date": "night_date", "order_id": "night_order_count"})
    )

    cal = cal.merge(counts, on=["store_id", "night_date"], how="left")
    cal["night_order_count"] = cal["night_order_count"].fillna(0).astype(int)
    cal["night_store_cost_inr"] = float(night_store_cost_inr)

    return cal[
        [
            "store_id",
            "city",
            "night_date",
            "order_week",
            "night_order_count",
            "night_store_cost_inr",
        ]
    ].reset_index(drop=True)


def run_cleaning_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    schema_path: Path = PROJECT_ROOT / "sql" / "schema.sql",
) -> dict[str, Any]:
    """Run full cleaning pipeline, create DuckDB database, and save audit CSV."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_orders = pd.read_csv(raw_dir / "orders.csv", low_memory=False)
    customers = pd.read_csv(raw_dir / "customers.csv")
    stores = pd.read_csv(raw_dir / "stores.csv")
    riders = pd.read_csv(raw_dir / "riders.csv")
    experiment = pd.read_csv(raw_dir / "experiment_assignment.csv")
    rider_costs = pd.read_csv(raw_dir / "cost_rider_by_hour.csv")
    cost_sheet = json.loads((raw_dir / "cost_sheet.json").read_text(encoding="utf-8"))

    customers["signup_date"] = pd.to_datetime(customers["signup_date"]).dt.date
    experiment["assigned_at"] = pd.to_datetime(experiment["assigned_at"]).dt.date

    delivered_orders, refunds, audit_rows = clean_orders(raw_orders)
    night_calendar = build_night_store_calendar(
        stores=stores,
        delivered_orders=delivered_orders,
        night_store_cost_inr=float(cost_sheet["night_store_cost_per_store_per_night_inr"]),
    )
    audit_df = pd.DataFrame(audit_rows)

    # Save audit CSV
    audit_csv_path = reports_dir / "data_cleaning_audit.csv"
    audit_df.to_csv(audit_csv_path, index=False)

    # Create / replace DuckDB database
    db_path = processed_dir / "zippto.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        schema_sql = schema_path.read_text(encoding="utf-8")
        con.execute(schema_sql)

        table_map = {
            "customers": customers,
            "stores": stores,
            "riders": riders,
            "experiment_assignment": experiment,
            "cost_rider_by_hour": rider_costs,
            "delivered_orders": delivered_orders,
            "refunds": refunds,
            "night_store_calendar": night_calendar,
            "data_cleaning_audit": audit_df,
        }
        for table_name, df in table_map.items():
            con.register("_tmp_df", df)
            con.execute(f"INSERT INTO {table_name} SELECT * FROM _tmp_df")
            con.unregister("_tmp_df")
    finally:
        con.close()

    return {
        "db_path": str(db_path),
        "audit_csv_path": str(audit_csv_path),
        "row_counts": {
            "delivered_orders": len(delivered_orders),
            "refunds": len(refunds),
            "customers": len(customers),
            "stores": len(stores),
            "riders": len(riders),
            "experiment_assignment": len(experiment),
            "cost_rider_by_hour": len(rider_costs),
            "night_store_calendar": len(night_calendar),
        },
        "audit": audit_rows,
    }


def main() -> None:
    """CLI entry point for Phase 2 data cleaning."""
    result = run_cleaning_pipeline()
    print("Cleaning pipeline completed successfully.")
    print(f"Database: {result['db_path']}")
    print(f"Audit CSV: {result['audit_csv_path']}")
    for tbl, cnt in result["row_counts"].items():
        print(f"  {tbl}: {cnt:,} rows")


if __name__ == "__main__":
    main()
