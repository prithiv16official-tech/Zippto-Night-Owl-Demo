"""Phase 7 Explainable Business Decision Engine for Zippto Night Owl Intelligence.

Evaluates verified analytical outputs (unit economics, city/store profitability,
experiment results, customer behaviour, and demand forecasts) against explicit,
financially grounded rules to produce auditable recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR

VALID_DECISIONS = (
    "Expand",
    "Continue",
    "Optimise",
    "Discontinue",
    "Insufficient evidence",
)


@dataclass(frozen=True)
class DecisionRule:
    """Documents the exact threshold and rationale for a decision."""

    rule_id: str
    threshold_description: str
    financial_rationale: str


RULES: dict[str, DecisionRule] = {
    "CITY_BREAK_EVEN": DecisionRule(
        rule_id="CITY_BREAK_EVEN",
        threshold_description=(
            "Expand: coverage >= 1.10 & CM/order > 0; "
            "Continue: 1.00 <= coverage < 1.10 & CM/order >= 0; "
            "Optimise: 0.75 <= coverage < 1.00; "
            "Discontinue: coverage < 0.75 (coverage = actual / breakeven orders/store-night)"
        ),
        financial_rationale=(
            "Fixed store-night cost (₹2,300/night) requires >=100% break-even coverage to avoid losses; "
            "cities within 25% of break-even (0.75-1.00) can plausibly reach profitability via store/fee optimisation, "
            "whereas cities below 75% require >33% volume growth that historical trends and forecasts do not support."
        ),
    ),
    "PROMO_ROI": DecisionRule(
        rule_id="PROMO_ROI",
        threshold_description=(
            "Continue/Expand only if incremental variable CM/user > 0 (p < 0.05) AND Week 16 lift > 0; "
            "Discontinue if incremental variable CM/user < 0 (p < 0.05) and lift decayed to <= 0."
        ),
        financial_rationale=(
            "Shared night-store fixed costs are invariant to treatment assignment; therefore, a promotion must "
            "generate positive incremental variable margin and sustained (non-novelty) demand lift."
        ),
    ),
    "UNTESTED_LEVER": DecisionRule(
        rule_id="UNTESTED_LEVER",
        threshold_description="Classify untested policy proposals (e.g., MOV threshold) as 'Insufficient evidence'.",
        financial_rationale="Only observed causal or unit-economic evidence warrants a deployment decision.",
    ),
}


def classify_city_decision(
    orders_per_store_night: float,
    breakeven_orders_per_store_night: float,
    cm_per_order: float,
) -> str:
    """Classify a city's night operation using explicit break-even coverage rules."""
    if pd.isna(breakeven_orders_per_store_night) or breakeven_orders_per_store_night <= 0:
        return "Discontinue"
    coverage = orders_per_store_night / breakeven_orders_per_store_night
    if coverage >= 1.10 and cm_per_order > 0:
        return "Expand"
    if coverage >= 1.00 and cm_per_order >= 0:
        return "Continue"
    if coverage >= 0.75:
        return "Optimise"
    return "Discontinue"


def generate_decisions(
    reports_dir: Path = REPORTS_DIR,
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
) -> pd.DataFrame:
    """Build recommendations exclusively from the active analytical outputs."""
    ue_df = pd.read_csv(reports_dir / "unit_economics.csv")
    city_df = pd.read_csv(reports_dir / "city_profitability.csv")
    exp_df = pd.read_csv(reports_dir / "experiment_results.csv")
    wk_df = pd.read_csv(reports_dir / "weekly_treatment_effect.csv")
    fc_df = pd.read_csv(reports_dir / "forecast_results.csv")
    cohorts = pd.read_csv(reports_dir / "customer_cohorts.csv")

    night_ue = ue_df[ue_df["is_night"] == True].iloc[0]  # noqa: E712
    night_cities = city_df[city_df["is_night"] == True].copy()  # noqa: E712
    night_cities = night_cities.sort_values("city")
    # Infer the active cost definitions from the reconciled active summary.
    goods_base = float(night_ue["gross_gmv_inr"] - night_ue["discounts_inr"])
    gm = float((night_ue["net_revenue_inr"] - night_ue["delivery_fee_revenue_inr"]) / goods_base) if goods_base > 0 else 0.0
    pkg = float(night_ue["packaging_cost_inr"] / night_ue["orders"]) if night_ue["orders"] > 0 else 0.0
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        store_summary = con.execute(
            """
            WITH so AS (
                SELECT o.store_id, o.city, COUNT(*) AS orders,
                    SUM(?*(o.gmv-o.discount)+o.delivery_fee-c.rider_cost_per_order-?) AS var_cm
                FROM delivered_orders o
                JOIN cost_rider_by_hour c ON o.order_hour = c.hour
                WHERE o.is_post_launch AND o.is_night
                GROUP BY o.store_id, o.city
            ), sc AS (
                SELECT store_id, city, SUM(night_store_cost_inr) AS fixed_cost
                FROM night_store_calendar GROUP BY store_id, city
            )
            SELECT sc.city, COUNT(*) AS total_night_stores,
                SUM(CASE WHEN COALESCE(so.var_cm, 0) - sc.fixed_cost >= 0 THEN 1 ELSE 0 END) AS profitable_stores
            FROM sc LEFT JOIN so ON sc.store_id = so.store_id
            GROUP BY sc.city ORDER BY sc.city
            """, [gm, pkg]
        ).fetchdf().set_index("city")
    finally:
        con.close()

    def metric(name: str) -> pd.Series:
        return exp_df.loc[exp_df["metric"].eq(name)].iloc[0]

    ord_lift = metric("Night Orders per Assigned User")
    cm_user = metric("Night Variable CM per Assigned User (INR, pre-store-fixed-cost)")
    conversion = metric("Night Conversion Rate (>=1 Night Order)")
    aov = metric("Night Average Order Value (INR)")
    last_week = wk_df.sort_values("order_week").iloc[-1]
    if cm_user["p_value"] < .05 and cm_user["abs_diff"] < 0:
        promo_decision = "Discontinue" if last_week["pct_lift"] <= 0 else "Optimise"
        promo_action = ("End blanket free night delivery; monitor demand at standard fees."
                        if promo_decision == "Discontinue" else
                        "Pause blanket subsidy and test narrower eligibility or fees; monitor margin and demand.")
    elif cm_user["p_value"] < .05 and cm_user["abs_diff"] > 0 and last_week["pct_lift"] > 0:
        promo_decision = "Continue"
        promo_action = "Continue a monitored pilot; test incremental margin and sustained demand before scaling."
    else:
        promo_decision = "Insufficient evidence"
        promo_action = "Gather additional randomized evidence before expanding the promotion."

    city_choices = {}
    records: list[dict[str, Any]] = []
    # Derive city narratives and recommendation from the active statistics.
    for _, r in night_cities.iterrows():
        city = str(r["city"])
        actual, be = float(r["orders_per_store_night"]), float(r["breakeven_orders_per_store_night"])
        cm_ord, tot_cm = float(r["contribution_margin_per_order_inr"]), float(r["total_contribution_margin_inr"])
        cov = actual / be if pd.notna(be) and be > 0 else 0.0
        prof_stores = int(store_summary.loc[city, "profitable_stores"]) if city in store_summary.index else 0
        tot_stores = int(store_summary.loc[city, "total_night_stores"]) if city in store_summary.index else 0
        decision = classify_city_decision(actual, be, cm_ord)
        city_choices[city] = decision
        base_reason = (f"Coverage {cov*100:.1f}% of break-even ({actual:.1f} vs {be:.1f} orders/store-night); "
                       f"{prof_stores}/{tot_stores} stores profitable (CM INR {tot_cm:,.0f}).")
        if decision in {"Expand", "Continue"}:
            actions = "Retain profitable coverage; validate utilization and service levels before expansion."
        elif decision == "Optimise":
            actions = f"Retain or optimize the {tot_stores} night stores; test fees or basket-size changes."
        else:
            actions = f"Pilot consolidation or pausing of underutilized {city} stores, monitoring SLA and displaced demand."
        records.append({
            "entity": f"City: {city}", "scope": "City Night Ops", "decision": decision,
            "rule_id": "CITY_BREAK_EVEN",
            "supporting_metrics": (
                f"CM/order: INR {cm_ord:.2f}; Total CM: INR {tot_cm:,.2f}; "
                f"Orders/store-night: {actual:.2f} (BE {be:.2f}, {cov*100:.1f}%); "
                f"Profitable stores: {prof_stores}/{tot_stores}"
            ),
            "reasoning": base_reason,
            "risks": "Store consolidation could increase delivery times if remaining stores cover wider radii.",
            "next_actions": actions,
        })

    total_cm = float(night_ue["total_contribution_margin_inr"])
    var_cm = float(night_ue["variable_cm_per_order_inr"])
    repeat_row = cohorts.loc[cohorts["cohort_name"].str.startswith("Night Adopter", na=False)]
    repeat_pct = float(repeat_row.iloc[0]["night_repeat_rate_pct"]) if not repeat_row.empty else float("nan")
    prof = int(store_summary["profitable_stores"].sum())
    total_stores = int(store_summary["total_night_stores"].sum())
    net_fc_28d = float(fc_df.loc[fc_df["series"].eq("All Cities"), "predicted_orders"].sum())
    weak_cities = ", ".join(city for city, choice in city_choices.items() if choice == "Discontinue")
    viable_cities = ", ".join(city for city, choice in city_choices.items() if choice != "Discontinue")
    if total_cm >= 0:
        network_decision = "Continue"
        network_actions = "Maintain profitable service and validate demand before further expansion."
    elif var_cm > 0 and viable_cities:
        network_decision = "Optimise"
        network_actions = f"Halt expansion; pilot consolidation in {weak_cities or 'underutilized locations'}; optimize {viable_cities}."
    else:
        network_decision = "Discontinue"
        network_actions = "Pause or consolidate structurally unprofitable operations through controlled pilots."
    records.insert(0, {
        "entity": "Night Owl Service (Overall)", "scope": "Network", "decision": network_decision,
        "rule_id": "CITY_BREAK_EVEN",
        "supporting_metrics": (
            f"CM/order: INR {night_ue['contribution_margin_per_order_inr']:.2f}; "
            f"Total CM: INR {total_cm:,.2f}; "
            f"Volume: {night_ue['orders_per_store_night']:.2f} vs BE {night_ue['breakeven_orders_per_store_night']:.2f} orders/store-night; "
            f"28d Forecast: {net_fc_28d:,.0f} orders"
        ),
        "reasoning": (
            f"Network night CM is INR {total_cm:,.2f}; {prof}/{total_stores} stores profitable. "
            f"Variable margin is INR {var_cm:.2f}/order; repeat rate {repeat_pct:.2f}%. "
            f"Promotion recommendation: {promo_decision}."
        ),
        "risks": "Pausing stores may reduce coverage; forecast assumes stable policy.",
        "next_actions": network_actions + " " + promo_action,
    })
    records.append({
        "entity": "Free Night Delivery Promotion", "scope": "Experiment", "decision": promo_decision,
        "rule_id": "PROMO_ROI",
        "supporting_metrics": (
            f"Orders/user lift: {ord_lift['pct_lift']:+.2f}% (p={ord_lift['p_value']:.2e}); "
            f"Var CM/user: INR {cm_user['abs_diff']:+.2f} (p={cm_user['p_value']:.2e}); "
            f"Week {int(last_week['order_week'])} lift: {last_week['pct_lift']:+.2f}% (p={last_week['p_value']:.3f})"
        ),
        "reasoning": (
            f"Incremental variable CM per assigned user: INR {cm_user['abs_diff']:+.2f}. "
            f"Observed night-order lift {ord_lift['pct_lift']:+.2f}% (p={ord_lift['p_value']:.4f}); "
            f"conversion p={conversion['p_value']:.4f}, conditional AOV p={aov['p_value']:.4f}. "
            f"Final measured weekly lift {last_week['pct_lift']:+.2f}%."
        ),
        "risks": "Short-term frequency changes when promotion terms change.",
        "next_actions": promo_action,
    })
    records.append({
        "entity": "Minimum Order Value (MOV) Free-Delivery Threshold", "scope": "Untested Proposal",
        "decision": "Insufficient evidence", "rule_id": "UNTESTED_LEVER",
        "supporting_metrics": (
            f"Current Night AOV: INR {night_ue['aov_inr']:.2f}; "
            f"Variable CM/order: INR {var_cm:.2f}"
        ),
        "reasoning": "No historical MOV-gated experiment was evaluated. Observational high-AOV orders cannot establish the causal impact of a threshold nudge.",
        "risks": "Setting MOV too high may suppress night conversion.",
        "next_actions": "Design a controlled four-week test of an illustrative MOV threshold before committing.",
    })
    out_df = pd.DataFrame(records)
    out_df.to_csv(reports_dir / "decision_recommendations.csv", index=False)
    return out_df


def main(
    reports_dir: Path = REPORTS_DIR,
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
) -> None:
    df = generate_decisions(reports_dir=reports_dir, db_path=db_path)
    print(f"Decision engine generated {len(df)} recommendations -> {reports_dir / 'decision_recommendations.csv'}")


if __name__ == "__main__":
    main()
