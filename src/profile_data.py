"""Phase 1 Data Profiling Script for Zippto Night Owl Intelligence.

Inspects all raw datasets in data/raw/, profiles schemas, data quality issues,
referential integrity, order anomalies, experiment assignments, and cost
definitions, and writes all Phase 1 reports to reports/.

Does NOT modify any files in data/raw/.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    IST_TIMEZONE,
    LAUNCH_TIMESTAMP_IST,
    NIGHT_END_HOUR_IST,
    NIGHT_START_HOUR_IST,
    RAW_DATA_DIR,
    REPORTS_DIR,
)


def _human_size(num_bytes: int) -> str:
    """Format byte count as a human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def _classify_timestamp_format(val: Any) -> str:
    """Classify a timestamp/date string into a structural pattern."""
    if pd.isna(val):
        return "MISSING"
    s = str(val)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", s):
        return "ISO_UTC_Z (YYYY-MM-DDTHH:MM:SSZ)"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", s):
        return "SPACE_NAIVE (YYYY-MM-DD HH:MM:SS)"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}", s):
        return "ISO_OFFSET"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return "DATE_ONLY (YYYY-MM-DD)"
    return f"OTHER ({s[:30]})"


def _json_safe(obj: Any) -> Any:
    """Convert numpy/pandas scalars and Path objects for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if pd.isna(obj):
        return None
    return obj


def profile_dataframe(
    name: str,
    df: pd.DataFrame,
    file_path: Path,
    id_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    ts_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Compute generic structural and statistical profile for a DataFrame."""
    id_cols = id_cols or []
    cat_cols = cat_cols or []
    ts_cols = ts_cols or []

    file_size_bytes = file_path.stat().st_size
    n_rows, n_cols = df.shape
    exact_dups = int(df.duplicated(keep="first").sum())

    columns_info: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        missing_cnt = int(s.isna().sum())
        unique_cnt = int(s.nunique(dropna=True))
        col_info: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "missing_count": missing_cnt,
            "missing_pct": round((missing_cnt / n_rows * 100.0) if n_rows else 0.0, 4),
            "unique_non_null": unique_cnt,
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            non_null = s.dropna()
            if len(non_null) > 0:
                col_info["numeric_stats"] = {
                    "min": float(non_null.min()),
                    "p25": float(non_null.quantile(0.25)),
                    "median": float(non_null.median()),
                    "mean": float(non_null.mean()),
                    "p75": float(non_null.quantile(0.75)),
                    "max": float(non_null.max()),
                    "negative_count": int((non_null < 0).sum()),
                    "zero_count": int((non_null == 0).sum()),
                }
        columns_info.append(col_info)

    dup_ids: dict[str, Any] = {}
    for col in id_cols:
        if col in df.columns:
            vc = df[col].value_counts(dropna=False)
            dup_keys = vc[vc > 1]
            dup_ids[col] = {
                "duplicate_key_count": int(len(dup_keys)),
                "extra_rows_with_dup_key": int((dup_keys - 1).sum()),
            }

    categorical_values: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        if col in df.columns:
            vc = df[col].fillna("<MISSING>").astype(str).value_counts()
            categorical_values[col] = {str(k): int(v) for k, v in vc.items()}

    timestamp_formats: dict[str, dict[str, int]] = {}
    for col in ts_cols:
        if col in df.columns:
            fmt_vc = df[col].apply(_classify_timestamp_format).value_counts()
            timestamp_formats[col] = {str(k): int(v) for k, v in fmt_vc.items()}

    try:
        rel_path = str(file_path.relative_to(RAW_DATA_DIR.parent.parent))
    except ValueError:
        rel_path = str(file_path.name)

    return {
        "dataset": name,
        "file_path": rel_path,
        "file_size_bytes": file_size_bytes,
        "file_size_human": _human_size(file_size_bytes),
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "exact_duplicate_rows": exact_dups,
        "columns": columns_info,
        "duplicate_identifiers": dup_ids,
        "categorical_values": categorical_values,
        "timestamp_formats": timestamp_formats,
    }


def profile_orders_specifics(orders: pd.DataFrame) -> dict[str, Any]:
    """Deep-dive profiling specific to orders.csv."""
    # 1. City spellings
    raw_city_vc = orders["city"].fillna("<MISSING>").astype(str).value_counts()
    canonical_cities = {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}
    non_canonical_city_rows = int(
        (~orders["city"].isin(canonical_cities)).sum()
    )

    # 2. Timestamps & source_system
    src_vc = orders["source_system"].fillna("<MISSING>").astype(str).value_counts()
    fmt_series = orders["created_at"].apply(_classify_timestamp_format)
    src_fmt_ct = (
        pd.crosstab(
            orders["source_system"].fillna("<MISSING>"),
            fmt_series,
        )
        .to_dict()
    )
    utc_z_count = int(
        orders["created_at"].astype(str).str.endswith("Z", na=False).sum()
    )
    legacy_pos_count = int((orders["source_system"] == "legacy_pos").sum())

    # Parse timestamps in IST to inspect date range
    # Note: legacy_pos / Z timestamps are UTC; naive timestamps are IST (or verify via crosstab)
    parsed_utc = pd.to_datetime(orders["created_at"], utc=True, errors="coerce")
    min_raw_ts = str(orders["created_at"].min())
    max_raw_ts = str(orders["created_at"].max())

    # 3. Order statuses & test orders
    status_vc = orders["status"].fillna("<MISSING>").astype(str).value_counts()
    is_test_vc = orders["is_test"].fillna("<MISSING>").astype(str).value_counts()
    test_true_count = int((orders["is_test"] == True).sum())  # noqa: E712

    # 4. Duplicate orders vs legitimate refund rows
    exact_dup_rows = int(orders.duplicated(keep="first").sum())
    dup_order_id_status = int(
        orders.duplicated(subset=["order_id", "status"], keep="first").sum()
    )

    order_id_counts = orders["order_id"].value_counts()
    multi_row_order_ids = order_id_counts[order_id_counts > 1].index
    multi_df = orders[orders["order_id"].isin(multi_row_order_ids)]

    # Group statuses per multi-row order_id
    status_sets = (
        multi_df.groupby("order_id")["status"]
        .apply(lambda s: "+".join(sorted(s.astype(str).tolist())))
        .value_counts()
    )

    # 5. Refund records investigation
    refund_df = orders[orders["status"] == "REFUNDED"]
    delivered_order_ids = set(
        orders.loc[orders["status"] == "DELIVERED", "order_id"].dropna()
    )
    refund_linked_to_delivered = int(
        refund_df["order_id"].isin(delivered_order_ids).sum()
    )
    refund_unlinked = int(len(refund_df) - refund_linked_to_delivered)

    # 6. Suspicious / invalid values
    delivered_df = orders[orders["status"] == "DELIVERED"]
    cancelled_df = orders[orders["status"] == "CANCELLED"]

    suspicious = {
        "delivered_with_gmv_le_0": int((delivered_df["gmv"] <= 0).sum()),
        "delivered_with_negative_discount": int((delivered_df["discount"] < 0).sum()),
        "delivered_with_discount_gt_gmv": int(
            (delivered_df["discount"] > delivered_df["gmv"]).sum()
        ),
        "delivered_with_negative_delivery_fee": int(
            (delivered_df["delivery_fee"] < 0).sum()
        ),
        "delivered_with_missing_delivered_minutes": int(
            delivered_df["delivered_minutes"].isna().sum()
        ),
        "delivered_with_delivered_minutes_le_0": int(
            (delivered_df["delivered_minutes"] <= 0).sum()
        ),
        "delivered_with_delivered_minutes_gt_120": int(
            (delivered_df["delivered_minutes"] > 120).sum()
        ),
        "delivered_with_promised_minutes_le_0": int(
            (delivered_df["promised_minutes"] <= 0).sum()
        ),
        "delivered_with_missing_rider_id": int(
            delivered_df["rider_id"].isna().sum()
        ),
        "cancelled_with_non_null_delivered_minutes": int(
            cancelled_df["delivered_minutes"].notna().sum()
        ),
        "refunded_with_gmv_ge_0": int((refund_df["gmv"] >= 0).sum()),
        "refunded_with_positive_discount": int((refund_df["discount"] > 0).sum()),
        "refunded_with_positive_delivery_fee": int(
            (refund_df["delivery_fee"] > 0).sum()
        ),
        "unparseable_created_at": int(parsed_utc.isna().sum()),
    }

    return {
        "city_spellings": {str(k): int(v) for k, v in raw_city_vc.items()},
        "non_canonical_city_rows": non_canonical_city_rows,
        "source_system_counts": {str(k): int(v) for k, v in src_vc.items()},
        "source_system_vs_timestamp_format": _json_safe(src_fmt_ct),
        "utc_z_suffix_count": utc_z_count,
        "legacy_pos_count": legacy_pos_count,
        "raw_created_at_min": min_raw_ts,
        "raw_created_at_max": max_raw_ts,
        "status_counts": {str(k): int(v) for k, v in status_vc.items()},
        "is_test_counts": {str(k): int(v) for k, v in is_test_vc.items()},
        "test_orders_count": test_true_count,
        "exact_duplicate_rows": exact_dup_rows,
        "duplicate_order_id_status_rows": dup_order_id_status,
        "multi_row_order_id_patterns": {
            str(k): int(v) for k, v in status_sets.items()
        },
        "refund_rows_total": int(len(refund_df)),
        "refund_rows_linked_to_delivered_order_id": refund_linked_to_delivered,
        "refund_rows_not_linked_to_delivered": refund_unlinked,
        "suspicious_values": suspicious,
    }


def profile_experiment_specifics(
    exp: pd.DataFrame, orders: pd.DataFrame, customers: pd.DataFrame
) -> dict[str, Any]:
    """Deep-dive profiling specific to experiment_assignment.csv."""
    group_vc = exp["experiment_group"].fillna("<MISSING>").astype(str).value_counts()
    assigned_at_vc = exp["assigned_at"].fillna("<MISSING>").astype(str).value_counts()

    unique_users = int(exp["customer_id"].nunique(dropna=True))
    dup_user_rows = int(exp["customer_id"].duplicated(keep=False).sum())
    conflicting_groups = int(
        (exp.groupby("customer_id")["experiment_group"].nunique() > 1).sum()
    )

    exp_users = set(exp["customer_id"].dropna())
    cust_users = set(customers["customer_id"].dropna())
    order_users_all = set(orders["customer_id"].dropna())
    order_users_delivered = set(
        orders.loc[orders["status"] == "DELIVERED", "customer_id"].dropna()
    )

    users_with_any_order = len(exp_users & order_users_all)
    users_without_any_order = len(exp_users - order_users_all)
    users_with_delivered_order = len(exp_users & order_users_delivered)
    users_without_delivered_order = len(exp_users - order_users_delivered)

    return {
        "total_rows": int(len(exp)),
        "unique_assigned_users": unique_users,
        "duplicate_customer_id_rows": dup_user_rows,
        "conflicting_group_assignments": conflicting_groups,
        "group_counts": {str(k): int(v) for k, v in group_vc.items()},
        "assigned_at_counts": {str(k): int(v) for k, v in assigned_at_vc.items()},
        "assigned_users_in_customers_table": int(len(exp_users & cust_users)),
        "assigned_users_missing_from_customers": int(len(exp_users - cust_users)),
        "customers_missing_from_experiment": int(len(cust_users - exp_users)),
        "assigned_users_with_any_order": users_with_any_order,
        "assigned_users_without_any_order": users_without_any_order,
        "assigned_users_with_delivered_order": users_with_delivered_order,
        "assigned_users_without_delivered_order": users_without_delivered_order,
    }


def profile_referential_integrity(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    stores: pd.DataFrame,
    riders: pd.DataFrame,
    exp: pd.DataFrame,
) -> dict[str, Any]:
    """Check foreign key coverage and cross-table city consistency."""
    cust_ids = set(customers["customer_id"].dropna())
    store_ids = set(stores["store_id"].dropna())
    rider_ids = set(riders["rider_id"].dropna())

    ord_cust = set(orders["customer_id"].dropna())
    ord_store = set(orders["store_id"].dropna())
    ord_rider = set(orders["rider_id"].dropna())
    exp_cust = set(exp["customer_id"].dropna())

    # Check city consistency between orders (stripped/title-cased) and stores
    store_city_map = stores.set_index("store_id")["city"].to_dict()
    rider_city_map = riders.set_index("rider_id")["city"].to_dict()

    ord_clean_city = orders["city"].astype(str).str.strip().str.title()
    ord_clean_city = ord_clean_city.replace(
        {
            "Bangalore": "Bengaluru",
            "Banglore": "Bengaluru",
            "Blr": "Bengaluru",
            "Bombay": "Mumbai",
            "Gurgaon": "Gurugram",
            "Hyd": "Hyderabad",
        }
    )
    mapped_store_city = orders["store_id"].map(store_city_map)
    store_city_mismatch = int(
        (
            mapped_store_city.notna()
            & (ord_clean_city != mapped_store_city)
        ).sum()
    )

    mapped_rider_city = orders["rider_id"].map(rider_city_map)
    rider_city_mismatch = int(
        (
            mapped_rider_city.notna()
            & (ord_clean_city != mapped_rider_city)
        ).sum()
    )

    return {
        "orders_customer_id_orphans": int(len(ord_cust - cust_ids)),
        "orders_store_id_orphans": int(len(ord_store - store_ids)),
        "orders_rider_id_orphans": int(len(ord_rider - rider_ids)),
        "experiment_customer_id_orphans": int(len(exp_cust - cust_ids)),
        "orders_with_missing_rider_id": int(orders["rider_id"].isna().sum()),
        "orders_vs_store_city_mismatches_after_norm": store_city_mismatch,
        "orders_vs_rider_city_mismatches_after_norm": rider_city_mismatch,
    }


def build_quality_issues(
    orders: pd.DataFrame,
    orders_spec: dict[str, Any],
    exp_spec: dict[str, Any],
    ref_integrity: dict[str, Any],
    profiles: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compile structured list of identified data quality issues and cleaning strategies."""
    issues: list[dict[str, Any]] = []

    def add_issue(
        issue_id: str,
        dataset: str,
        column: str,
        issue_type: str,
        severity: str,
        affected_count: int,
        description: str,
        strategy: str,
    ) -> None:
        if affected_count > 0:
            issues.append(
                {
                    "issue_id": issue_id,
                    "dataset": dataset,
                    "column": column,
                    "issue_type": issue_type,
                    "severity": severity,
                    "affected_count": int(affected_count),
                    "description": description,
                    "proposed_cleaning_strategy": strategy,
                }
            )

    add_issue(
        "DQ-001",
        "orders.csv",
        "ALL",
        "exact_duplicate_rows",
        "HIGH",
        orders_spec["exact_duplicate_rows"],
        "Exact duplicate rows in orders.csv inflate order counts, GMV, and revenue.",
        "Drop exact duplicate rows (keep='first') and also deduplicate on (order_id, status) after verifying identical attributes.",
    )

    dup_oid_status_extra = (
        orders_spec["duplicate_order_id_status_rows"]
        - orders_spec["exact_duplicate_rows"]
    )
    if dup_oid_status_extra > 0:
        add_issue(
            "DQ-002",
            "orders.csv",
            "order_id, status",
            "near_duplicate_order_status",
            "HIGH",
            dup_oid_status_extra,
            "Rows sharing the same (order_id, status) but differing in other columns.",
            "Inspect differing columns and retain canonical record per (order_id, status) while preserving separate REFUNDED rows.",
        )

    add_issue(
        "DQ-003",
        "orders.csv",
        "is_test",
        "test_orders",
        "HIGH",
        orders_spec["test_orders_count"],
        "Internal QA/test orders flagged with is_test == True.",
        "Exclude all rows where is_test == True from cleaned analytical tables.",
    )

    add_issue(
        "DQ-004",
        "orders.csv",
        "city",
        "inconsistent_city_spellings",
        "MEDIUM",
        orders_spec["non_canonical_city_rows"],
        "City names contain trailing whitespace, lowercase variants, or alternate spellings (e.g., 'bengaluru ', 'mumbai', 'Bangalore', 'Gurgaon').",
        "Strip whitespace, normalize casing, and map aliases (e.g., Bangalore->Bengaluru, Gurgaon->Gurugram) to match stores.csv canonical city names.",
    )

    add_issue(
        "DQ-005",
        "orders.csv",
        "created_at, source_system",
        "mixed_timezones_and_formats",
        "HIGH",
        orders_spec["utc_z_suffix_count"],
        "Timestamps mix UTC ISO-8601 ('...Z' from legacy_pos) with naive IST ('YYYY-MM-DD HH:MM:SS' from app).",
        "Parse 'Z'/legacy_pos timestamps as UTC and convert to Asia/Kolkata (+05:30); localize naive app timestamps directly to Asia/Kolkata.",
    )

    add_issue(
        "DQ-006",
        "orders.csv",
        "status",
        "non_delivered_orders",
        "INFO",
        orders_spec["status_counts"].get("CANCELLED", 0),
        "Cancelled orders present in raw orders table.",
        "Retain in raw audit layer; filter to status == 'DELIVERED' for delivered order metrics and link REFUNDED rows separately by order_id.",
    )

    add_issue(
        "DQ-007",
        "orders.csv",
        "status, gmv",
        "negative_refund_rows",
        "INFO",
        orders_spec["refund_rows_total"],
        "Refunds are recorded as separate negative-GMV rows with status == 'REFUNDED' sharing order_id with the original order.",
        "Keep REFUNDED rows in a dedicated refunds table/CTE linked by order_id so delivered order counts are not double-counted while net GMV & refund rate subtract refunds.",
    )

    add_issue(
        "DQ-008",
        "orders.csv",
        "delivered_minutes",
        "missing_delivered_minutes_on_cancelled",
        "LOW",
        orders["delivered_minutes"].isna().sum(),
        "Missing delivered_minutes values (primarily on CANCELLED/REFUNDED rows).",
        "Verify missingness is restricted to non-DELIVERED rows; require non-null delivered_minutes for on-time SLA calculations on DELIVERED orders.",
    )

    add_issue(
        "DQ-009",
        "orders.csv",
        "rider_id",
        "missing_rider_id",
        "LOW",
        ref_integrity["orders_with_missing_rider_id"],
        "Missing rider_id values in orders.csv (e.g., cancelled before rider dispatch).",
        "Verify missing rider_id occurs only on non-DELIVERED orders; flag any DELIVERED order missing rider_id.",
    )

    add_issue(
        "DQ-010",
        "orders.csv",
        "promo_code",
        "missing_promo_code",
        "INFO",
        int(orders["promo_code"].isna().sum()),
        "Null/empty promo_code for orders without a promotional code.",
        "Keep as NULL/empty string or label 'NONE' in reporting; not an error.",
    )

    # Check suspicious delivered values
    susp = orders_spec["suspicious_values"]
    for key, label in [
        ("delivered_with_gmv_le_0", "Delivered orders with GMV <= 0"),
        ("delivered_with_discount_gt_gmv", "Delivered orders with discount > GMV"),
        ("delivered_with_delivered_minutes_le_0", "Delivered orders with delivered_minutes <= 0"),
        ("delivered_with_delivered_minutes_gt_120", "Delivered orders with delivered_minutes > 120"),
    ]:
        add_issue(
            f"DQ-SUSP-{key[:8].upper()}",
            "orders.csv",
            key,
            "suspicious_numeric_value",
            "MEDIUM",
            susp.get(key, 0),
            label,
            "Inspect affected rows and document whether to cap, exclude, or retain per business rules.",
        )

    add_issue(
        "DQ-011",
        "experiment_assignment.csv",
        "customer_id",
        "duplicate_experiment_assignments",
        "HIGH",
        exp_spec["duplicate_customer_id_rows"],
        "Duplicate customer_id entries in experiment_assignment.csv.",
        "Deduplicate by customer_id (verify whether group assignments conflict before deduplicating).",
    )

    add_issue(
        "DQ-012",
        "experiment_assignment.csv",
        "customer_id",
        "assigned_users_with_zero_orders",
        "INFO",
        exp_spec["assigned_users_without_delivered_order"],
        "Assigned experiment users who placed zero delivered orders.",
        "Preserve all unique assigned users in the experiment denominator (LEFT JOIN orders onto experiment_assignment).",
    )

    add_issue(
        "DQ-013",
        "orders.csv",
        "customer_id",
        "orphan_customer_id",
        "MEDIUM",
        ref_integrity["orders_customer_id_orphans"],
        "customer_id in orders.csv not found in customers.csv.",
        "Check if orphan customer_id belongs to is_test == True orders; exclude test orders or handle via LEFT JOIN.",
    )

    return issues


def write_reports(
    profiles: dict[str, Any],
    orders_spec: dict[str, Any],
    exp_spec: dict[str, Any],
    ref_integrity: dict[str, Any],
    cost_sheet: dict[str, Any],
    rider_costs: pd.DataFrame,
    stores: pd.DataFrame,
    issues: list[dict[str, Any]],
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Write all required Phase 1 report artifacts to reports_dir."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    full_json = _json_safe(
        {
            "datasets": profiles,
            "orders_investigation": orders_spec,
            "experiment_investigation": exp_spec,
            "referential_integrity": ref_integrity,
            "cost_definitions": {
                "cost_sheet": cost_sheet,
                "rider_cost_by_hour": rider_costs.to_dict(orient="records"),
                "night_enabled_stores_total": int(stores["night_enabled"].sum()),
                "total_stores": int(len(stores)),
                "night_enabled_stores_by_city": {
                    str(k): int(v)
                    for k, v in stores[stores["night_enabled"]]
                    .groupby("city")["store_id"]
                    .count()
                    .items()
                },
            },
            "data_quality_issues": issues,
        }
    )

    # 1. reports/data_profile.json
    (reports_dir / "data_profile.json").write_text(
        json.dumps(full_json, indent=2), encoding="utf-8"
    )

    # 2. reports/data_quality_issues.csv
    dq_fields = [
        "issue_id",
        "dataset",
        "column",
        "issue_type",
        "severity",
        "affected_count",
        "description",
        "proposed_cleaning_strategy",
    ]
    with (reports_dir / "data_quality_issues.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=dq_fields)
        writer.writeheader()
        for row in issues:
            writer.writerow(row)

    # 3. reports/data_profile.md
    md_lines: list[str] = [
        "# Zippto Night Owl — Phase 1 Data Profile",
        "",
        "## 1. Dataset Inventory",
        "",
        "| Dataset | File Size | Rows | Columns | Exact Duplicate Rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for ds_name, prof in profiles.items():
        md_lines.append(
            f"| `{ds_name}` | {prof['file_size_human']} ({prof['file_size_bytes']:,} B) "
            f"| {prof['row_count']:,} | {prof['column_count']} | {prof['exact_duplicate_rows']:,} |"
        )

    md_lines.extend(["", "## 2. Column Profiles by Dataset", ""])
    for ds_name, prof in profiles.items():
        md_lines.extend(
            [
                f"### `{ds_name}`",
                "",
                "| Column | Dtype | Missing | Missing % | Unique (Non-Null) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for c in prof["columns"]:
            md_lines.append(
                f"| `{c['name']}` | `{c['dtype']}` | {c['missing_count']:,} "
                f"| {c['missing_pct']:.2f}% | {c['unique_non_null']:,} |"
            )
        md_lines.append("")
        if prof["duplicate_identifiers"]:
            md_lines.append("**Identifier Duplication:**")
            for k, v in prof["duplicate_identifiers"].items():
                md_lines.append(
                    f"- `{k}`: {v['duplicate_key_count']:,} duplicated keys "
                    f"({v['extra_rows_with_dup_key']:,} extra rows)"
                )
            md_lines.append("")

    md_lines.extend(
        [
            "## 3. Orders Deep-Dive (`orders.csv`)",
            "",
            f"- **Exact duplicate rows**: {orders_spec['exact_duplicate_rows']:,}",
            f"- **Duplicate `(order_id, status)` rows**: {orders_spec['duplicate_order_id_status_rows']:,}",
            f"- **Test orders (`is_test == True`)**: {orders_spec['test_orders_count']:,}",
            f"- **UTC (`Z` suffix) timestamps**: {orders_spec['utc_z_suffix_count']:,} (all `legacy_pos`? see crosstab below)",
            f"- **Non-canonical city rows**: {orders_spec['non_canonical_city_rows']:,}",
            f"- **Refund rows (`REFUNDED`)**: {orders_spec['refund_rows_total']:,} "
            f"(linked to `DELIVERED` order_id: {orders_spec['refund_rows_linked_to_delivered_order_id']:,}, "
            f"unlinked: {orders_spec['refund_rows_not_linked_to_delivered']:,})",
            "",
            "### Order Status Counts",
            "",
            "| Status | Count |",
            "|---|---:|",
        ]
    )
    for k, v in orders_spec["status_counts"].items():
        md_lines.append(f"| `{k}` | {v:,} |")

    md_lines.extend(
        [
            "",
            "### City Spelling Variants",
            "",
            "| Raw `city` Value | Row Count |",
            "|---|---:|",
        ]
    )
    for k, v in orders_spec["city_spellings"].items():
        md_lines.append(f"| `{repr(k)}` | {v:,} |")

    md_lines.extend(
        [
            "",
            "### Source System vs Timestamp Format",
            "",
            "```json",
            json.dumps(orders_spec["source_system_vs_timestamp_format"], indent=2),
            "```",
            "",
            "### Multi-Row `order_id` Status Patterns",
            "",
            "| Status Combination | `order_id` Count |",
            "|---|---:|",
        ]
    )
    for k, v in orders_spec["multi_row_order_id_patterns"].items():
        md_lines.append(f"| `{k}` | {v:,} |")

    md_lines.extend(
        [
            "",
            "## 4. Experiment Deep-Dive (`experiment_assignment.csv`)",
            "",
            f"- **Total rows**: {exp_spec['total_rows']:,}",
            f"- **Unique assigned users**: {exp_spec['unique_assigned_users']:,}",
            f"- **Duplicate `customer_id` rows**: {exp_spec['duplicate_customer_id_rows']:,}",
            f"- **Conflicting group assignments**: {exp_spec['conflicting_group_assignments']:,}",
            f"- **Assigned users with >= 1 delivered order (all 16 weeks)**: {exp_spec['assigned_users_with_delivered_order']:,}",
            f"- **Assigned users with 0 delivered orders (all 16 weeks)**: {exp_spec['assigned_users_without_delivered_order']:,}",
            "",
            "| Group | Assigned Count |",
            "|---|---:|",
        ]
    )
    for k, v in exp_spec["group_counts"].items():
        md_lines.append(f"| `{k}` | {v:,} |")

    md_lines.extend(
        [
            "",
            "## 5. Referential Integrity",
            "",
            "| Check | Orphan / Mismatch Count |",
            "|---|---:|",
        ]
    )
    for k, v in ref_integrity.items():
        md_lines.append(f"| `{k}` | {v:,} |")

    (reports_dir / "data_profile.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    # 4. reports/data_dictionary.md
    dd_lines: list[str] = [
        "# Zippto Night Owl — Data Dictionary",
        "",
        "Generated from raw files in `data/raw/`.",
        "",
        "## Relationships & Keys",
        "",
        "- `orders.customer_id` -> `customers.customer_id` (Many-to-One)",
        "- `orders.store_id` -> `stores.store_id` (Many-to-One)",
        "- `orders.rider_id` -> `riders.rider_id` (Many-to-One, nullable on cancelled/non-dispatched orders)",
        "- `experiment_assignment.customer_id` -> `customers.customer_id` (One-to-One after deduplication)",
        "- `orders.created_at` (IST hour 0–23) -> `cost_rider_by_hour.hour` (Many-to-One)",
        "",
        "## Table Schemas",
        "",
    ]
    for ds_name, prof in profiles.items():
        dd_lines.extend(
            [
                f"### `{ds_name}`",
                "",
                "| Column | Observed Dtype | Missing % | Unique Values | Notes |",
                "|---|---|---:|---:|---|",
            ]
        )
        for c in prof["columns"]:
            note = ""
            if "numeric_stats" in c:
                ns = c["numeric_stats"]
                note = f"range [{ns['min']}, {ns['max']}]"
            dd_lines.append(
                f"| `{c['name']}` | `{c['dtype']}` | {c['missing_pct']:.2f}% "
                f"| {c['unique_non_null']:,} | {note} |"
            )
        dd_lines.append("")

    (reports_dir / "data_dictionary.md").write_text(
        "\n".join(dd_lines) + "\n", encoding="utf-8"
    )

    # 5. reports/phase_1_summary.md
    night_stores_total = int(stores["night_enabled"].sum())
    summary_lines: list[str] = [
        "# Phase 1 Summary — Zippto Night Owl Intelligence",
        "",
        "## 1. Official Business & Cost Definitions",
        "",
        f"- **Night window**: `{NIGHT_START_HOUR_IST:02d}:00` inclusive to `{NIGHT_END_HOUR_IST:02d}:00` exclusive `{IST_TIMEZONE}` (hours 0, 1, 2, 3 IST).",
        f"- **Since launch**: `>= {LAUNCH_TIMESTAMP_IST}` (Week 9 onward).",
        "- **Net revenue formula**: `0.22 * (gmv - discount) + delivery_fee` (`gross_margin_on_goods = 0.22`).",
        f"- **Packaging cost**: ₹{cost_sheet['packaging_cost_per_order']:.2f} per order.",
        f"- **Night store operating cost**: ₹{cost_sheet['night_store_cost_per_store_per_night_inr']:.2f} per night-enabled store per night (all {night_stores_total} night-enabled stores, including store-nights with 0 orders).",
        "- **Rider cost by hour (IST)**: ₹58/order (hours 0–3), ₹42/order (hours 4–5, 22–23), ₹34/order (hours 6–21).",
        "- **Refunds**: Separate negative-value rows with `status == 'REFUNDED'` linked by `order_id`.",
        "",
        "## 2. Dataset Row Counts",
        "",
    ]
    for ds_name, prof in profiles.items():
        summary_lines.append(
            f"- `{ds_name}`: **{prof['row_count']:,}** rows × {prof['column_count']} columns ({prof['file_size_human']})"
        )

    summary_lines.extend(
        [
            "",
            "## 3. Key Data Quality Findings",
            "",
            f"- **{orders_spec['exact_duplicate_rows']:,}** exact duplicate rows in `orders.csv`.",
            f"- **{orders_spec['test_orders_count']:,}** test orders (`is_test == True`).",
            f"- **{orders_spec['non_canonical_city_rows']:,}** rows with non-canonical `city` spellings/whitespace.",
            f"- **{orders_spec['utc_z_suffix_count']:,}** rows with UTC (`Z`) timestamps (`legacy_pos`).",
            f"- **{orders_spec['refund_rows_total']:,}** `REFUNDED` negative rows (distinct from duplicate orders).",
            f"- **{exp_spec['duplicate_customer_id_rows']:,}** duplicate `customer_id` rows in `experiment_assignment.csv`.",
            "",
            "See `reports/data_quality_issues.csv` for full issue inventory and proposed cleaning strategies.",
            "",
            "## 4. Next Steps (Phase 2 — Pending Review)",
            "",
            "1. Implement `src/clean_data.py` to normalize timestamps to IST, standardize city names, remove test orders and duplicates, separate `REFUNDED` rows cleanly, and write Parquet/CSV outputs to `data/processed/`.",
            "2. Implement `src/validate_data.py` and `tests/` to enforce schema, referential integrity, and business-rule assertions.",
            "3. Answer the 12 business questions in DuckDB SQL (`sql/business_questions/`).",
        ]
    )
    (reports_dir / "phase_1_summary.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )


def main(
    raw_dir: Path = RAW_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Run full Phase 1 profiling pipeline."""
    orders_path = raw_dir / "orders.csv"
    customers_path = raw_dir / "customers.csv"
    stores_path = raw_dir / "stores.csv"
    riders_path = raw_dir / "riders.csv"
    exp_path = raw_dir / "experiment_assignment.csv"
    rider_cost_path = raw_dir / "cost_rider_by_hour.csv"
    cost_sheet_path = raw_dir / "cost_sheet.json"

    orders = pd.read_csv(orders_path, low_memory=False)
    customers = pd.read_csv(customers_path)
    stores = pd.read_csv(stores_path)
    riders = pd.read_csv(riders_path)
    exp = pd.read_csv(exp_path)
    rider_costs = pd.read_csv(rider_cost_path)
    cost_sheet = json.loads(cost_sheet_path.read_text(encoding="utf-8"))

    profiles = {
        "orders.csv": profile_dataframe(
            "orders.csv",
            orders,
            orders_path,
            id_cols=["order_id"],
            cat_cols=["city", "source_system", "status", "promo_code", "is_test"],
            ts_cols=["created_at"],
        ),
        "customers.csv": profile_dataframe(
            "customers.csv",
            customers,
            customers_path,
            id_cols=["customer_id"],
            cat_cols=["city"],
            ts_cols=["signup_date"],
        ),
        "stores.csv": profile_dataframe(
            "stores.csv",
            stores,
            stores_path,
            id_cols=["store_id"],
            cat_cols=["city", "night_enabled"],
        ),
        "riders.csv": profile_dataframe(
            "riders.csv",
            riders,
            riders_path,
            id_cols=["rider_id"],
            cat_cols=["city"],
        ),
        "experiment_assignment.csv": profile_dataframe(
            "experiment_assignment.csv",
            exp,
            exp_path,
            id_cols=["customer_id"],
            cat_cols=["experiment_group"],
            ts_cols=["assigned_at"],
        ),
        "cost_rider_by_hour.csv": profile_dataframe(
            "cost_rider_by_hour.csv",
            rider_costs,
            rider_cost_path,
            id_cols=["hour"],
        ),
    }

    orders_spec = profile_orders_specifics(orders)
    exp_spec = profile_experiment_specifics(exp, orders, customers)
    ref_integrity = profile_referential_integrity(
        orders, customers, stores, riders, exp
    )
    issues = build_quality_issues(
        orders, orders_spec, exp_spec, ref_integrity, profiles
    )

    write_reports(
        profiles=profiles,
        orders_spec=orders_spec,
        exp_spec=exp_spec,
        ref_integrity=ref_integrity,
        cost_sheet=cost_sheet,
        rider_costs=rider_costs,
        stores=stores,
        issues=issues,
        reports_dir=reports_dir,
    )
    print("Phase 1 profiling completed successfully. Reports written to reports/.")


if __name__ == "__main__":
    main()
