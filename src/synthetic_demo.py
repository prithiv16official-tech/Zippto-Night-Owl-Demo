"""Deterministic Synthetic Demonstration Dataset Generator (ZIPPTO_DEMO_MODE=true).

Generates completely independent synthetic CSV/JSON files using DEMO_* identifiers
so no competition records or identifiers are copied. Runs through the exact same
cleaning, SQL, unit-economics, experiment, forecasting, and decision pipelines.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEMO_RAW_DIR


def generate_synthetic_dataset(output_dir: Path = DEMO_RAW_DIR, seed: int = 2026) -> Path:
    """Generate deterministic synthetic raw data in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cities = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
    city_aliases = {
        "Bengaluru": ["Bengaluru", "bengaluru ", "Bangalore", "BLR"],
        "Mumbai": ["Mumbai", "mumbai", "Bombay"],
        "Gurugram": ["Gurugram", "gurugram", "Gurgaon"],
        "Hyderabad": ["Hyderabad", "hyderabad ", "Hyd"],
    }

    # 1. Stores (12 stores: 3 per city, 2 night-enabled per city = 8 night-enabled)
    store_rows = []
    for c in cities:
        code = c[:3].upper()
        for i in range(3):
            store_rows.append(
                {
                    "store_id": f"DEMO_S_{code}{i:02d}",
                    "city": c,
                    "night_enabled": i < 2,
                }
            )
    stores_df = pd.DataFrame(store_rows)
    stores_df.to_csv(output_dir / "stores.csv", index=False)

    # 2. Riders (40 riders: 10 per city)
    rider_rows = []
    for c in cities:
        code = c[:3].upper()
        for i in range(10):
            rider_rows.append({"rider_id": f"DEMO_R_{code}{i:02d}", "city": c})
    riders_df = pd.DataFrame(rider_rows)
    riders_df.to_csv(output_dir / "riders.csv", index=False)

    # 3. Customers (1,200 synthetic users) & Experiment Assignment (50/50)
    n_users = 1200
    cust_ids = [f"DEMO_C_{i:05d}" for i in range(n_users)]
    cust_cities = rng.choice(cities, size=n_users, p=[0.35, 0.30, 0.18, 0.17])
    signup_offsets = rng.integers(1, 300, size=n_users)
    signup_dates = [(pd.Timestamp("2026-08-01") - pd.Timedelta(days=int(d))).date() for d in signup_offsets]
    customers_df = pd.DataFrame(
        {"customer_id": cust_ids, "city": cust_cities, "signup_date": signup_dates}
    )
    customers_df.to_csv(output_dir / "customers.csv", index=False)

    groups = rng.choice(["free_delivery", "control"], size=n_users, p=[0.5, 0.5])
    exp_df = pd.DataFrame(
        {
            "customer_id": cust_ids,
            "experiment_group": groups,
            "assigned_at": ["2026-09-28"] * n_users,
        }
    )
    exp_df.to_csv(output_dir / "experiment_assignment.csv", index=False)

    # 4. Cost files (official structure)
    cost_sheet = {
        "gross_margin_on_goods": 0.22,
        "packaging_cost_per_order": 7.0,
        "night_store_cost_per_store_per_night_inr": 2300.0,
        "notes": "Synthetic demonstration cost sheet.",
    }
    (output_dir / "cost_sheet.json").write_text(json.dumps(cost_sheet, indent=2), encoding="utf-8")

    # Illustrative hourly rates deliberately distinct from competition input schedule.
    rider_cost_rows = []
    for h in range(24):
        if 0 <= h < 4:
            rc = 61.0
        elif h in (4, 5, 22, 23):
            rc = 45.0
        else:
            rc = 36.0
        rider_cost_rows.append({"hour": h, "rider_cost_per_order": rc})
    pd.DataFrame(rider_cost_rows).to_csv(output_dir / "cost_rider_by_hour.csv", index=False)

    # 5. Synthetic Orders (~9,000 rows over 16 weeks: 2026-08-03 to 2026-11-22)
    start_ts = pd.Timestamp("2026-08-03 00:00:00")
    launch_ts = pd.Timestamp("2026-09-28 00:00:00")
    end_ts = pd.Timestamp("2026-11-22 23:59:59")
    total_days = (end_ts - start_ts).days + 1  # 112 days

    order_rows = []
    ord_idx = 0
    active_user_pool = cust_ids[:1120]  # leave ~80 zero-order users for ITT denominator checks

    for day_offset in range(total_days):
        cur_date = start_ts + pd.Timedelta(days=day_offset)
        is_post = cur_date >= launch_ts

        # Daytime orders (~55/day)
        n_day = int(rng.integers(48, 65))
        for _ in range(n_day):
            ord_idx += 1
            uid = active_user_pool[int(rng.integers(0, len(active_user_pool)))]
            u_idx = int(uid.split("_")[-1])
            city = cust_cities[u_idx]
            city_stores = stores_df[stores_df["city"] == city]["store_id"].tolist()
            city_riders = riders_df[riders_df["city"] == city]["rider_id"].tolist()
            hour = int(rng.integers(6, 23))
            ts_ist = cur_date + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
            use_utc = bool(rng.random() < 0.25)
            created_str = (ts_ist - pd.Timedelta(minutes=330)).strftime("%Y-%m-%dT%H:%M:%SZ") if use_utc else ts_ist.strftime("%Y-%m-%d %H:%M:%S")
            src_sys = "legacy_pos" if use_utc else "app"
            raw_city = str(rng.choice(city_aliases[city])) if rng.random() < 0.25 else city
            gmv = round(float(rng.uniform(220.0, 950.0)), 2)
            disc = round(gmv * 0.1, 2) if rng.random() < 0.15 else 0.0
            status = "CANCELLED" if rng.random() < 0.03 else "DELIVERED"
            promised = 10
            delivered_m = float(rng.integers(6, 16)) if status == "DELIVERED" else np.nan
            oid = f"DEMO_O_{ord_idx:07d}"
            order_rows.append(
                {
                    "order_id": oid,
                    "customer_id": uid,
                    "store_id": str(rng.choice(city_stores)),
                    "rider_id": str(rng.choice(city_riders)),
                    "city": raw_city,
                    "created_at": created_str,
                    "source_system": src_sys,
                    "status": status,
                    "gmv": gmv,
                    "discount": disc,
                    "delivery_fee": 15.0,
                    "promo_code": "DEMO10" if disc > 0 else np.nan,
                    "promised_minutes": promised,
                    "delivered_minutes": delivered_m,
                    "is_test": False,
                }
            )
            if status == "DELIVERED" and rng.random() < 0.02:
                order_rows.append(
                    {
                        "order_id": f"{oid}-R",
                        "customer_id": uid,
                        "store_id": order_rows[-1]["store_id"],
                        "rider_id": order_rows[-1]["rider_id"],
                        "city": city,
                        "created_at": ts_ist.strftime("%Y-%m-%d %H:%M:%S"),
                        "source_system": "app",
                        "status": "REFUNDED",
                        "gmv": -gmv,
                        "discount": 0.0,
                        "delivery_fee": 0.0,
                        "promo_code": np.nan,
                        "promised_minutes": promised,
                        "delivered_minutes": np.nan,
                        "is_test": False,
                    }
                )

        # Post-launch night orders (00:00-03:59 IST)
        if is_post:
            n_night = int(rng.integers(24, 38))
            for _ in range(n_night):
                ord_idx += 1
                uid = active_user_pool[int(rng.integers(0, len(active_user_pool)))]
                u_idx = int(uid.split("_")[-1])
                city = cust_cities[u_idx]
                night_stores = stores_df[(stores_df["city"] == city) & (stores_df["night_enabled"])]["store_id"].tolist()
                city_riders = riders_df[riders_df["city"] == city]["rider_id"].tolist()
                hour = int(rng.integers(0, 4))
                ts_ist = cur_date + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
                gmv = round(float(rng.uniform(200.0, 820.0)), 2)
                fee = 0.0 if groups[u_idx] == "free_delivery" else 25.0
                oid = f"DEMO_O_{ord_idx:07d}"
                order_rows.append(
                    {
                        "order_id": oid,
                        "customer_id": uid,
                        "store_id": str(rng.choice(night_stores)),
                        "rider_id": str(rng.choice(city_riders)),
                        "city": city,
                        "created_at": ts_ist.strftime("%Y-%m-%d %H:%M:%S"),
                        "source_system": "app",
                        "status": "DELIVERED",
                        "gmv": gmv,
                        "discount": 0.0,
                        "delivery_fee": fee,
                        "promo_code": np.nan,
                        "promised_minutes": 15,
                        "delivered_minutes": float(rng.integers(8, 20)),
                        "is_test": False,
                    }
                )
                if rng.random() < 0.03:
                    order_rows.append(
                        {
                            "order_id": f"{oid}-R",
                            "customer_id": uid,
                            "store_id": order_rows[-1]["store_id"],
                            "rider_id": order_rows[-1]["rider_id"],
                            "city": city,
                            "created_at": ts_ist.strftime("%Y-%m-%d %H:%M:%S"),
                            "source_system": "app",
                            "status": "REFUNDED",
                            "gmv": -gmv,
                            "discount": 0.0,
                            "delivery_fee": 0.0,
                            "promo_code": np.nan,
                            "promised_minutes": 15,
                            "delivered_minutes": np.nan,
                            "is_test": False,
                        }
                    )

    # Add a few synthetic duplicates and test orders so cleaning audit is exercised realistically
    for dup_row in order_rows[:15]:
        order_rows.append(dict(dup_row))
    order_rows.append(
        {
            "order_id": "DEMO_T_0000001",
            "customer_id": "DEMO_TEST_QA",
            "store_id": stores_df["store_id"].iloc[0],
            "rider_id": riders_df["rider_id"].iloc[0],
            "city": "Bengaluru",
            "created_at": "2026-10-01 01:15:00",
            "source_system": "app",
            "status": "DELIVERED",
            "gmv": 1.0,
            "discount": 0.0,
            "delivery_fee": 0.0,
            "promo_code": np.nan,
            "promised_minutes": 15,
            "delivered_minutes": 10.0,
            "is_test": True,
        }
    )

    pd.DataFrame(order_rows).to_csv(output_dir / "orders.csv", index=False)
    return output_dir
