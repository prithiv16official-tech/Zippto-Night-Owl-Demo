"""Phase 4 Customer Behaviour & Bonus B1 Analysis for Zippto Night Owl Intelligence.

Investigates:
1. Pre-launch (Weeks 1-8) vs Post-launch (Weeks 9-16) daytime ordering frequency
   for Night Adopters vs Non-Night customers (observational cohort comparison).
2. Causal spillover check: Treatment (free_delivery) vs Control daytime ordering.
3. Customer repeat behaviour and weekly retention across Weeks 9-16.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR


def build_customer_cohort_frame(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build active-dataset customer cohort table and weekly night retention table."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cust_df = con.execute(
            """
            WITH cust_orders AS (
                SELECT
                    customer_id,
                    SUM(CASE WHEN NOT is_post_launch AND NOT is_night THEN 1 ELSE 0 END) AS pre_day_orders,
                    SUM(CASE WHEN NOT is_post_launch AND NOT is_night THEN gmv ELSE 0.0 END) AS pre_day_gmv,
                    SUM(CASE WHEN is_post_launch AND NOT is_night THEN 1 ELSE 0 END) AS post_day_orders,
                    SUM(CASE WHEN is_post_launch AND NOT is_night THEN gmv ELSE 0.0 END) AS post_day_gmv,
                    SUM(CASE WHEN is_post_launch AND is_night THEN 1 ELSE 0 END) AS post_night_orders,
                    SUM(CASE WHEN is_post_launch AND is_night THEN gmv ELSE 0.0 END) AS post_night_gmv,
                    COUNT(DISTINCT CASE WHEN is_post_launch THEN order_week END) AS post_active_weeks,
                    COUNT(DISTINCT CASE WHEN is_post_launch AND is_night THEN order_week END) AS post_night_active_weeks
                FROM delivered_orders
                GROUP BY customer_id
            )
            SELECT
                e.customer_id,
                e.experiment_group,
                c.city,
                COALESCE(o.pre_day_orders, 0) AS pre_day_orders,
                COALESCE(o.pre_day_gmv, 0.0) AS pre_day_gmv,
                COALESCE(o.post_day_orders, 0) AS post_day_orders,
                COALESCE(o.post_day_gmv, 0.0) AS post_day_gmv,
                COALESCE(o.post_night_orders, 0) AS post_night_orders,
                COALESCE(o.post_night_gmv, 0.0) AS post_night_gmv,
                COALESCE(o.post_active_weeks, 0) AS post_active_weeks,
                COALESCE(o.post_night_active_weeks, 0) AS post_night_active_weeks
            FROM experiment_assignment e
            JOIN customers c ON e.customer_id = c.customer_id
            LEFT JOIN cust_orders o ON e.customer_id = o.customer_id
            """
        ).fetchdf()

        retention_df = con.execute(
            """
            WITH wk9_night AS (
                SELECT DISTINCT customer_id
                FROM delivered_orders
                WHERE is_post_launch = TRUE AND is_night = TRUE AND order_week = 9
            )
            SELECT
                o.order_week,
                COUNT(DISTINCT o.customer_id) AS active_night_customers,
                COUNT(DISTINCT CASE WHEN w9.customer_id IS NOT NULL THEN o.customer_id END) AS retained_from_wk9
            FROM delivered_orders o
            LEFT JOIN wk9_night w9 ON o.customer_id = w9.customer_id
            WHERE o.is_post_launch = TRUE AND o.is_night = TRUE
            GROUP BY o.order_week
            ORDER BY o.order_week
            """
        ).fetchdf()
    finally:
        con.close()

    cust_df["night_cohort"] = np.where(
        cust_df["post_night_orders"] >= 1, "Night Adopter (>=1 Night Order)", "Non-Night (0 Night Orders)"
    )
    cust_df["delta_day_orders"] = cust_df["post_day_orders"] - cust_df["pre_day_orders"]
    return cust_df, retention_df


def summarize_cohorts(cust_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize pre/post daytime ordering by Night Cohort and by Experiment Group."""
    rows: list[dict[str, Any]] = []

    for cohort_type, col in [("Observational Night Cohort", "night_cohort"), ("Causal Experiment Group", "experiment_group")]:
        for val, grp in cust_df.groupby(col):
            rows.append(
                {
                    "cohort_dimension": cohort_type,
                    "cohort_name": str(val),
                    "customers": int(len(grp)),
                    "pre_day_orders_per_user": float(grp["pre_day_orders"].mean()),
                    "post_day_orders_per_user": float(grp["post_day_orders"].mean()),
                    "delta_day_orders_per_user": float(grp["delta_day_orders"].mean()),
                    "post_night_orders_per_user": float(grp["post_night_orders"].mean()),
                    "post_active_weeks_mean": float(grp["post_active_weeks"].mean()),
                    "day_repeat_rate_pct": float(100.0 * (grp["post_day_orders"] >= 2).mean()),
                    "night_repeat_rate_pct": float(100.0 * (grp["post_night_orders"] >= 2).mean()),
                }
            )
    return pd.DataFrame(rows)


def main(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Run Bonus B1 customer behaviour analysis and write reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    cust_df, retention_df = build_customer_cohort_frame(db_path=db_path)
    cohort_summary = summarize_cohorts(cust_df)
    cohort_summary.to_csv(reports_dir / "customer_cohorts.csv", index=False)

    # Observational Welch test on delta_day_orders (Night Adopters vs Non-Night)
    na = cust_df[cust_df["post_night_orders"] >= 1]
    nn = cust_df[cust_df["post_night_orders"] == 0]
    _, p_obs_delta = stats.ttest_ind(na["delta_day_orders"], nn["delta_day_orders"], equal_var=False)
    did_obs = float(na["delta_day_orders"].mean() - nn["delta_day_orders"].mean())

    # Causal Welch test on post_day_orders & delta_day_orders (free_delivery vs control)
    tr = cust_df[cust_df["experiment_group"] == "free_delivery"]
    ct = cust_df[cust_df["experiment_group"] == "control"]
    _, p_causal_post = stats.ttest_ind(tr["post_day_orders"], ct["post_day_orders"], equal_var=False)
    _, p_causal_delta = stats.ttest_ind(tr["delta_day_orders"], ct["delta_day_orders"], equal_var=False)
    causal_diff = float(tr["post_day_orders"].mean() - ct["post_day_orders"].mean())

    wk9_base = int(retention_df.loc[retention_df["order_week"] == 9, "retained_from_wk9"].iloc[0])
    retention_df["wk9_retention_pct"] = 100.0 * retention_df["retained_from_wk9"] / max(wk9_base, 1)

    lines = [
        "# Phase 4 — Customer Behaviour & Daytime Spillover (Bonus B1)",
        "",
        "## 1. Observational Cohort Comparison (Night Adopters vs Non-Night)",
        "",
        "- **Observation periods**: 8-week Pre-Launch (Weeks 1–8) vs 8-week Post-Launch (Weeks 9–16).",
        f"- **Night Adopters** ({len(na):,} users): Pre-day = {na['pre_day_orders'].mean():.4f} → Post-day = {na['post_day_orders'].mean():.4f} (Δ = {na['delta_day_orders'].mean():+.4f} orders/user).",
        f"- **Non-Night Users** ({len(nn):,} users): Pre-day = {nn['pre_day_orders'].mean():.4f} → Post-day = {nn['post_day_orders'].mean():.4f} (Δ = {nn['delta_day_orders'].mean():+.4f} orders/user).",
        f"- **Observational Difference-in-Differences**: {did_obs:+.4f} daytime orders/user (Welch p = {p_obs_delta:.4g}).",
        "- *Note*: Observational comparison is subject to self-selection (heavier users are more likely to adopt night delivery).",
        "",
        "## 2. Causal Experiment Spillover (Free Delivery vs Control Daytime Ordering)",
        "",
        f"- **Free Delivery** ({len(tr):,} users): Post-day = {tr['post_day_orders'].mean():.4f} (Δ = {tr['delta_day_orders'].mean():+.4f}).",
        f"- **Control** ({len(ct):,} users): Post-day = {ct['post_day_orders'].mean():.4f} (Δ = {ct['delta_day_orders'].mean():+.4f}).",
        f"- **Causal Daytime Effect**: {causal_diff:+.4f} orders/user (post-day Welch p = {p_causal_post:.4f}; Δ-day Welch p = {p_causal_delta:.4f}).",
        "",
        "## 3. Cohort Summary Table",
        "",
        "| Dimension | Cohort | Users | Pre-Day/User | Post-Day/User | Δ Day/User | Post-Night/User |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in cohort_summary.iterrows():
        lines.append(
            f"| {r['cohort_dimension']} | {r['cohort_name']} | {int(r['customers']):,} "
            f"| {r['pre_day_orders_per_user']:.4f} | {r['post_day_orders_per_user']:.4f} "
            f"| {r['delta_day_orders_per_user']:+.4f} | {r['post_night_orders_per_user']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Weekly Night Retention (Week 9 Cohort)",
            "",
            "| Order Week | Active Night Customers | Retained from Week 9 | Week 9 Retention % |",
            "|---:|---:|---:|---:|",
        ]
    )
    for _, r in retention_df.iterrows():
        lines.append(
            f"| {int(r['order_week'])} | {int(r['active_night_customers']):,} "
            f"| {int(r['retained_from_wk9']):,} | {r['wk9_retention_pct']:.2f}% |"
        )

    (reports_dir / "customer_behaviour.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Phase 4 customer behaviour analysis completed successfully.")


if __name__ == "__main__":
    main()
