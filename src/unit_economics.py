"""Phase 3 Unit Economics Module for Zippto Night Owl Intelligence.

Computes official revenue, costs, contribution margin, break-even night order
volume, and profitability breakdowns by daypart, city, store, hour band, and week
from data/processed/zippto.duckdb and data/raw/cost_sheet.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR


def load_cost_config(raw_dir: Path = RAW_DATA_DIR) -> dict[str, Any]:
    """Load official cost_sheet.json parameters."""
    return json.loads((raw_dir / "cost_sheet.json").read_text(encoding="utf-8"))


def assign_hour_band(hour: int) -> str:
    """Map IST hour (0-23) to operational rider-cost hour bands."""
    if 0 <= hour < 4:
        return "00:00-03:59 (Night)"
    if 4 <= hour < 6:
        return "04:00-05:59 (Early Morning)"
    if 6 <= hour < 22:
        return "06:00-21:59 (Day)"
    return "22:00-23:59 (Late Evening)"


def _compute_order_level_economics(
    orders: pd.DataFrame,
    rider_costs: pd.DataFrame,
    cost_sheet: dict[str, Any],
) -> pd.DataFrame:
    """Attach official revenue and variable cost columns to each delivered order."""
    gross_margin = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])

    df = orders.merge(
        rider_costs.rename(columns={"hour": "order_hour"}),
        on="order_hour",
        how="left",
    )
    df["goods_margin_inr"] = gross_margin * (df["gmv"] - df["discount"])
    df["net_revenue_inr"] = df["goods_margin_inr"] + df["delivery_fee"]
    df["rider_cost_inr"] = df["rider_cost_per_order"].astype(float)
    df["packaging_cost_inr"] = pkg_cost
    df["variable_cost_inr"] = df["rider_cost_inr"] + df["packaging_cost_inr"]
    df["variable_cm_inr"] = df["net_revenue_inr"] - df["variable_cost_inr"]
    df["hour_band"] = df["order_hour"].apply(assign_hour_band)
    return df


def _aggregate_economics(
    df: pd.DataFrame,
    group_cols: list[str],
    store_night_costs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate order-level economics and merge night store fixed costs safely."""
    agg = (
        df.groupby(group_cols, as_index=False)
        .agg(
            orders=("order_id", "count"),
            gross_gmv_inr=("gmv", "sum"),
            refunded_gmv_inr=("refund_amount", "sum"),
            net_gmv_inr=("net_gmv", "sum"),
            discounts_inr=("discount", "sum"),
            delivery_fee_revenue_inr=("delivery_fee", "sum"),
            net_revenue_inr=("net_revenue_inr", "sum"),
            rider_cost_inr=("rider_cost_inr", "sum"),
            packaging_cost_inr=("packaging_cost_inr", "sum"),
            variable_cm_inr=("variable_cm_inr", "sum"),
        )
    )

    if store_night_costs is not None:
        agg = agg.merge(store_night_costs, on=group_cols, how="left")
        agg["night_store_cost_inr"] = agg["night_store_cost_inr"].fillna(0.0)
    else:
        agg["night_store_cost_inr"] = 0.0

    agg["total_contribution_margin_inr"] = (
        agg["variable_cm_inr"] - agg["night_store_cost_inr"]
    )
    agg["aov_inr"] = np.where(agg["orders"] > 0, agg["gross_gmv_inr"] / agg["orders"], 0.0)
    agg["variable_cm_per_order_inr"] = np.where(
        agg["orders"] > 0, agg["variable_cm_inr"] / agg["orders"], 0.0
    )
    agg["contribution_margin_per_order_inr"] = np.where(
        agg["orders"] > 0, agg["total_contribution_margin_inr"] / agg["orders"], 0.0
    )
    return agg


def compute_all_unit_economics(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    raw_dir: Path = RAW_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Compute unit economics and all profitability breakdowns from DuckDB."""
    cost_sheet = load_cost_config(raw_dir)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        orders = con.execute("SELECT * FROM delivered_orders").fetchdf()
        rider_costs = con.execute("SELECT * FROM cost_rider_by_hour").fetchdf()
        cal = con.execute("SELECT * FROM night_store_calendar").fetchdf()
    finally:
        con.close()

    enriched = _compute_order_level_economics(orders, rider_costs, cost_sheet)
    post_launch = enriched[enriched["is_post_launch"] == True].copy()  # noqa: E712

    # 1. Daypart (Night vs Day) since launch
    cal_daypart = pd.DataFrame(
        {
            "is_night": [True, False],
            "night_store_cost_inr": [float(cal["night_store_cost_inr"].sum()), 0.0],
            "store_nights": [int(len(cal)), 0],
        }
    )
    unit_econ = _aggregate_economics(
        post_launch, ["is_night"], store_night_costs=cal_daypart[["is_night", "night_store_cost_inr"]]
    ).merge(cal_daypart[["is_night", "store_nights"]], on="is_night", how="left")
    unit_econ["daypart"] = np.where(unit_econ["is_night"], "Night (00:00-03:59)", "Day (04:00-23:59)")
    unit_econ["orders_per_store_night"] = np.where(
        unit_econ["store_nights"] > 0, unit_econ["orders"] / unit_econ["store_nights"], np.nan
    )
    unit_econ["breakeven_orders_per_store_night"] = np.where(
        (unit_econ["store_nights"] > 0) & (unit_econ["variable_cm_per_order_inr"] > 0),
        float(cost_sheet["night_store_cost_per_store_per_night_inr"])
        / unit_econ["variable_cm_per_order_inr"],
        np.nan,
    )
    unit_econ = unit_econ.sort_values("is_night", ascending=False).reset_index(drop=True)

    # 2. City profitability (since launch, by city x is_night)
    cal_city = (
        cal.groupby("city", as_index=False)
        .agg(night_store_cost_inr=("night_store_cost_inr", "sum"), store_nights=("night_date", "count"))
    )
    cal_city["is_night"] = True
    city_prof = _aggregate_economics(
        post_launch,
        ["city", "is_night"],
        store_night_costs=cal_city[["city", "is_night", "night_store_cost_inr"]],
    ).merge(cal_city[["city", "is_night", "store_nights"]], on=["city", "is_night"], how="left")
    city_prof["store_nights"] = city_prof["store_nights"].fillna(0).astype(int)
    city_prof["daypart"] = np.where(city_prof["is_night"], "Night", "Day")
    city_prof["orders_per_store_night"] = np.where(
        city_prof["store_nights"] > 0, city_prof["orders"] / city_prof["store_nights"], np.nan
    )
    city_prof["breakeven_orders_per_store_night"] = np.where(
        (city_prof["store_nights"] > 0) & (city_prof["variable_cm_per_order_inr"] > 0),
        float(cost_sheet["night_store_cost_per_store_per_night_inr"])
        / city_prof["variable_cm_per_order_inr"],
        np.nan,
    )
    city_prof = city_prof.sort_values(["is_night", "city"], ascending=[False, True]).reset_index(drop=True)

    # 3. Hourly & Hour-band profitability (since launch)
    # Note: night_store_cost is a store-night fixed cost across hours 0..3; report variable CM by hour
    # and allocate night_store_cost in hour_band summary for Night.
    hourly_prof = _aggregate_economics(post_launch, ["order_hour", "hour_band"])
    hourly_prof = hourly_prof.sort_values("order_hour").reset_index(drop=True)

    cal_band = pd.DataFrame(
        {
            "hour_band": ["00:00-03:59 (Night)"],
            "night_store_cost_inr": [float(cal["night_store_cost_inr"].sum())],
        }
    )
    hour_band_prof = _aggregate_economics(
        post_launch, ["hour_band"], store_night_costs=cal_band
    ).sort_values("hour_band").reset_index(drop=True)

    # 4. Store profitability (post-launch night orders for night-enabled stores)
    cal_store = (
        cal.groupby(["store_id", "city"], as_index=False)
        .agg(night_store_cost_inr=("night_store_cost_inr", "sum"), store_nights=("night_date", "count"))
    )
    post_night = post_launch[post_launch["is_night"] == True].copy()  # noqa: E712
    store_night_prof = _aggregate_economics(
        post_night, ["store_id", "city"], store_night_costs=cal_store[["store_id", "city", "night_store_cost_inr"]]
    ).merge(cal_store[["store_id", "city", "store_nights"]], on=["store_id", "city"], how="left")
    store_night_prof["orders_per_store_night"] = (
        store_night_prof["orders"] / store_night_prof["store_nights"]
    )
    store_night_prof["breakeven_orders_per_store_night"] = np.where(
        store_night_prof["variable_cm_per_order_inr"] > 0,
        float(cost_sheet["night_store_cost_per_store_per_night_inr"])
        / store_night_prof["variable_cm_per_order_inr"],
        np.nan,
    )
    store_night_prof = store_night_prof.sort_values("total_contribution_margin_inr").reset_index(drop=True)

    # 5. Weekly profitability (all 16 weeks, by order_week x is_night)
    cal_week = (
        cal.groupby("order_week", as_index=False)
        .agg(night_store_cost_inr=("night_store_cost_inr", "sum"))
    )
    cal_week["is_night"] = True
    weekly_prof = _aggregate_economics(
        enriched,
        ["order_week", "is_night"],
        store_night_costs=cal_week,
    )
    weekly_prof["daypart"] = np.where(weekly_prof["is_night"], "Night", "Day")
    weekly_prof = weekly_prof.sort_values(["order_week", "is_night"]).reset_index(drop=True)

    return {
        "unit_economics": unit_econ,
        "city_profitability": city_prof,
        "hourly_profitability": hourly_prof,
        "hour_band_profitability": hour_band_prof,
        "store_night_profitability": store_night_prof,
        "weekly_profitability": weekly_prof,
    }


def main() -> None:
    """Compute unit economics and export CSV reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tables = compute_all_unit_economics()

    tables["unit_economics"].to_csv(REPORTS_DIR / "unit_economics.csv", index=False)
    tables["city_profitability"].to_csv(REPORTS_DIR / "city_profitability.csv", index=False)
    tables["hour_band_profitability"].to_csv(REPORTS_DIR / "hour_band_profitability.csv", index=False)
    hourly_out = tables["hourly_profitability"].drop(
        columns=["night_store_cost_inr", "total_contribution_margin_inr", "contribution_margin_per_order_inr"]
    )
    hourly_out.to_csv(REPORTS_DIR / "hourly_profitability.csv", index=False)
    print("Unit economics CSV reports written to reports/.")


if __name__ == "__main__":
    main()
