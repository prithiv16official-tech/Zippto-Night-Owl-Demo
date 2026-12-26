"""Phase 7 Interactive What-If Scenario Simulator for Zippto Night Owl Intelligence.

Strictly separates verified historical baselines from hypothetical management
projections and explicitly computes break-even volume and contribution margin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScenarioInputs:
    """Adjustable levers with illustrative defaults; derive historical inputs from the active report."""

    night_orders_per_store_night: float = 30.0  # illustrative scenario, not historical data
    aov_inr: float = 450.0
    discount_pct: float = 2.0
    delivery_fee_inr: float = 10.0
    rider_cost_inr: float = 58.0
    packaging_cost_inr: float = 7.0
    night_store_cost_inr: float = 2300.0
    active_night_stores: int = 8
    horizon_nights: int = 56
    gross_margin_rate: float = 0.22


def simulate_scenario(inputs: ScenarioInputs, is_hypothetical: bool = True) -> dict[str, Any]:
    """Compute projected unit economics and break-even volume for a scenario."""
    store_nights = max(int(inputs.active_night_stores), 0) * max(int(inputs.horizon_nights), 0)
    total_orders = inputs.night_orders_per_store_night * store_nights

    gross_gmv = total_orders * inputs.aov_inr
    discounts = gross_gmv * (inputs.discount_pct / 100.0)
    goods_margin = inputs.gross_margin_rate * (gross_gmv - discounts)
    delivery_fee_rev = total_orders * inputs.delivery_fee_inr
    net_revenue = goods_margin + delivery_fee_rev

    rider_cost = total_orders * inputs.rider_cost_inr
    packaging_cost = total_orders * inputs.packaging_cost_inr
    variable_cost = rider_cost + packaging_cost
    variable_cm = net_revenue - variable_cost
    variable_cm_per_order = (variable_cm / total_orders) if total_orders > 0 else (
        inputs.gross_margin_rate * inputs.aov_inr * (1.0 - inputs.discount_pct / 100.0)
        + inputs.delivery_fee_inr
        - inputs.rider_cost_inr
        - inputs.packaging_cost_inr
    )

    fixed_store_cost = store_nights * inputs.night_store_cost_inr
    total_cm = variable_cm - fixed_store_cost
    cm_per_order = (total_cm / total_orders) if total_orders > 0 else 0.0

    breakeven_orders_per_store_night = (
        inputs.night_store_cost_inr / variable_cm_per_order
        if variable_cm_per_order > 0
        else None
    )

    return {
        "scenario_type": "Hypothetical Projection" if is_hypothetical else "Historical Baseline",
        "store_nights": store_nights,
        "total_orders": total_orders,
        "gross_gmv_inr": gross_gmv,
        "net_revenue_inr": net_revenue,
        "variable_cost_inr": variable_cost,
        "fixed_store_cost_inr": fixed_store_cost,
        "variable_cm_per_order_inr": variable_cm_per_order,
        "total_cm_inr": total_cm,
        "cm_per_order_inr": cm_per_order,
        "breakeven_orders_per_store_night": breakeven_orders_per_store_night,
        "is_profitable": total_cm > 0,
    }
