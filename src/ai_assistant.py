"""Phase 6/8.2 Module B — Ask the Data AI Assistant (Bonus B3).

Public natural-language router over reviewed aggregate SQL templates only.
No user or model-generated SQL is executed; no external API is called.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, SQL_DIR, get_runtime_dirs
from src.sql_validator import APPROVED_TABLES, SENSITIVE_ID_COLUMNS, SQLValidationError, validate_and_limit_sql

CITY_ALIASES: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

ID_VALUE_PATTERN = re.compile(r"^(C\d{6}|[OT]\d{7}(-R)?|R[A-Z]{3}\d{3})$", re.IGNORECASE)


@dataclass
class AssistantResponse:
    """Structured response from Ask the Data assistant."""

    answer: str
    sql_query: str
    data: pd.DataFrame
    source_mode: str
    error: str | None = None


def _assert_no_pii_in_result(df: pd.DataFrame) -> None:
    """Defense-in-depth check ensuring no protected identifiers appear in query output."""
    for col in df.columns:
        if str(col).lower() in SENSITIVE_ID_COLUMNS:
            raise SQLValidationError(f"Output column '{col}' is a protected identifier.")
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            sample = df[col].dropna().astype(str)
            if sample.apply(lambda v: bool(ID_VALUE_PATTERN.match(v))).any():
                raise SQLValidationError(f"Output column '{col}' contains protected identifier values.")


def _execute_readonly_sql(sql: str, db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb", *, trusted_city_cohort: bool = False) -> pd.DataFrame:
    allowed = APPROVED_TABLES | {"customers"} if trusted_city_cohort else APPROVED_TABLES
    validated_sql = validate_and_limit_sql(sql, approved_tables=allowed)
    con = duckdb.connect(
        str(db_path),
        read_only=True,
        config={
            "enable_external_access": False,
            "allow_community_extensions": False,
            "threads": 1,
            "max_memory": "512MB",
        },
    )
    try:
        df = con.execute(validated_sql).fetchdf()
    finally:
        con.close()
    _assert_no_pii_in_result(df)
    return df


def _extract_scope(q_lower: str) -> dict[str, Any]:
    """Extract city, daypart, week, and experiment_group qualifiers from question."""
    city = None
    for alias, canonical in CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q_lower):
            city = canonical
            break

    daypart = None
    has_night = bool(re.search(r"\bnight\b", q_lower))
    has_day = bool(re.search(r"\b(day|daytime)\b", q_lower))
    if has_night and not has_day:
        daypart = "Night"
    elif has_day and not has_night:
        daypart = "Day"

    wk_match = re.search(r"\bweek\s*(\d{1,2})\b", q_lower)
    week = int(wk_match.group(1)) if wk_match else None

    exp_group = None
    has_treat = any(k in q_lower for k in ("free delivery group", "free-delivery group", "free_delivery", "treatment group"))
    has_ctrl = "control group" in q_lower
    if has_treat and not has_ctrl:
        exp_group = "free_delivery"
    elif has_ctrl and not has_treat:
        exp_group = "control"

    all_16_weeks = any(k in q_lower for k in ("all 16 weeks", "16 weeks", "overall"))
    post_launch = any(k in q_lower for k in ("since launch", "post-launch", "post launch", "after launch"))
    return {
        "city": city,
        "daypart": daypart,
        "week": week,
        "experiment_group": exp_group,
        "all_16_weeks": all_16_weeks,
        "post_launch": post_launch,
    }


def _build_order_where(scope: dict[str, Any], default_post_launch: bool = True, alias: str = "o") -> str:
    p = f"{alias}." if alias else ""
    clauses: list[str] = []
    if scope["week"] is not None:
        clauses.append(f"{p}order_week = {int(scope['week'])}")
    elif (default_post_launch or scope.get("post_launch")) and not scope["all_16_weeks"]:
        clauses.append(f"{p}is_post_launch = TRUE")

    if scope["city"]:
        clauses.append(f"{p}city = '{scope['city']}'")
    if scope["daypart"] == "Night":
        clauses.append(f"{p}is_night = TRUE")
    elif scope["daypart"] == "Day":
        clauses.append(f"{p}is_night = FALSE")
    if scope["experiment_group"]:
        clauses.append(
            f"{p}customer_id IN (SELECT customer_id FROM experiment_assignment WHERE experiment_group = '{scope['experiment_group']}')"
        )
    return " AND ".join(clauses) if clauses else "1=1"


def _scope_label(scope: dict[str, Any], default_period: str = "Post-Launch (Weeks 9–16)") -> str:
    parts = [
        scope["city"] or "All Cities",
        scope["daypart"] or "Night & Day",
        f"Week {scope['week']}" if scope["week"] is not None else ("All 16 Weeks" if scope["all_16_weeks"] else default_period),
    ]
    if scope["experiment_group"]:
        parts.append(f"Group={scope['experiment_group']}")
    return " | ".join(parts)


def _match_deterministic_fallback(
    question: str,
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    sql_dir: Path = SQL_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> AssistantResponse | None:
    q_lower = question.lower().strip()
    scope = _extract_scope(q_lower)
    def unsupported(message: str) -> AssistantResponse:
        return AssistantResponse(message, "", pd.DataFrame(), "Deterministic Fallback (Unsupported Scope)")

    cities = {canonical for alias, canonical in CITY_ALIASES.items()
              if re.search(rf"\b{re.escape(alias)}\b", q_lower)}
    unsupported_places = re.search(r"\b(delhi|new delhi|chennai|pune|kolkata|ahmedabad|noida|jaipur|lucknow|kochi|coimbatore|madurai|surat|nagpur|indore|patna|bhopal|london|singapore)\b", q_lower)
    explicit_city = re.search(r"\b(?:city named|city of|city:)\s*([a-z]+(?:\s+[a-z]+)?)", q_lower)
    years = re.findall(r"\b(?:19|20)\d{2}\b", q_lower)
    if any(year != "2026" for year in years):
        return unsupported("The available dataset and four-week forecast cover 2026 only. Please choose a supported week.")
    if unsupported_places or (explicit_city and not cities):
        return unsupported("That city is not supported. Available cities are Bengaluru, Mumbai, Gurugram and Hyderabad.")
    weeks = re.findall(r"\bweek\s*(\d{1,2})\b", q_lower)
    if len(cities) > 1 or len(set(weeks)) > 1 or re.search(r"\bweeks?\s*\d+\s*(?:-|–|to|through)\s*\d+", q_lower):
        return unsupported("Please select one city and one week, or ask for the whole network/period.")
    if scope["all_16_weeks"] and scope["post_launch"]:
        return unsupported("Please choose either all 16 weeks or since launch.")
    if re.search(r"\b(customer|order|rider|refund)\s*(?:_?ids?|identifiers?)\b", q_lower):
        return unsupported("Individual identifiers are not available. Ask for aggregate business metrics.")

    # Open-ended recommendations are grounded in the existing verified aggregate reports.
    recommendation = bool(re.search(r"\b(improv\w*|increas\w*|boost\w*|reduc\w*|optimi[sz]\w*|recommend\w*|strateg\w*|suggest\w*|break.even)\b", q_lower))
    profit_context = bool(re.search(r"\b(profit\w*|margin|loss\w*|cost\w*|business|night owl|this|service)\b", q_lower))
    if (recommendation and profit_context and "experiment" not in q_lower and "free delivery increase" not in q_lower) or re.search(r"\bwhat should (we|zippto) do\b", q_lower):
        if scope["week"] is not None or scope["experiment_group"] or scope["daypart"] == "Day" or scope["all_16_weeks"]:
            return unsupported("Strategic recommendations use the full post-launch night period; weekly, single-arm, daytime and pre-launch recommendations are not available. Ask for the corresponding metric instead.")
        economics = pd.read_csv(reports_dir / "unit_economics.csv")
        network = economics[economics["is_night"] == True].iloc[0]
        cities = pd.read_csv(reports_dir / "city_profitability.csv")
        cities = cities[cities["is_night"] == True].sort_values("contribution_margin_per_order_inr")
        experiment = pd.read_csv(reports_dir / "experiment_results.csv")
        margin_effect = experiment[experiment["metric"].str.startswith("Night Variable CM per Assigned User")].iloc[0]
        lift = experiment[experiment["metric"] == "Night Orders per Assigned User"].iloc[0]
        if scope["city"]:
            selected = cities[cities["city"] == scope["city"]]
            if selected.empty:
                return unsupported("No verified city recommendation is available.")
            r = selected.iloc[0]
            action = ("Pilot consolidation of underutilized stores; measure delivery times and displaced orders."
                      if r["orders_per_store_night"] < 0.70 * r["breakeven_orders_per_store_night"]
                      else "Keep service operating, test profitable fee/basket-size changes and improve volume per store.")
            answer = (
                f"**How to improve night profitability in {scope['city']} (Weeks 9-16):**\n\n"
                f"- Current contribution margin: INR {r['contribution_margin_per_order_inr']:,.2f}/order; total INR {r['total_contribution_margin_inr']:,.2f}.\n"
                f"- Volume: {r['orders_per_store_night']:.2f} orders/store-night vs {r['breakeven_orders_per_store_night']:.2f} needed to break even.\n"
                f"- {action}\n"
                "- Test changes rather than assuming demand will stay constant. Network-level experiment evidence is not a city-specific causal effect."
            )
            data = selected
        else:
            worst = cities.head(2)
            names = " and ".join(worst["city"])
            answer = (
                "**How Zippto can improve night profitability (Weeks 9-16):**\n\n"
                f"Night contribution margin is INR {network['contribution_margin_per_order_inr']:,.2f}/order "
                f"(total INR {network['total_contribution_margin_inr']:,.2f}), even though variable margin is positive at INR {network['variable_cm_per_order_inr']:,.2f}/order.\n\n"
                f"1. **End blanket free delivery.** It increased night orders per assigned user by {lift['pct_lift']:.2f}%, but reduced variable contribution margin by INR {abs(margin_effect['abs_diff']):.2f} per assigned user. Monitor demand after changing fees.\n"
                f"2. **Pilot store consolidation in {names}.** They have the worst night CM/order. Closing stores can save fixed cost but may reduce coverage; test SLA and lost orders.\n"
                f"3. **Improve store utilization and basket economics.** Current volume is {network['orders_per_store_night']:.2f} vs {network['breakeven_orders_per_store_night']:.2f} orders/store-night needed to break even. Test a minimum-order threshold and fee changes in stronger cities before expanding.\n\n"
                "These are evidence-based recommendations, not guaranteed future savings."
            )
            data = cities
        cols = ["city", "orders", "contribution_margin_per_order_inr", "total_contribution_margin_inr", "orders_per_store_night", "breakeven_orders_per_store_night"]
        return AssistantResponse(answer, "-- Derived from reports/unit_economics.csv, city_profitability.csv and experiment_results.csv; underlying SQL q06/q07 and ITT analysis.", data[cols], "Verified aggregate recommendations")

    # 1. Forecast questions (Weeks 17-20)
    if any(k in q_lower for k in ("forecast", "next week", "expected", "predict")):
        fc_path = reports_dir / "forecast_results.csv"
        if not fc_path.exists():
            return None
        if scope["experiment_group"] or scope["daypart"] == "Day":
            return AssistantResponse(
                answer="Demand forecasts are only generated for total Night orders (All Cities or by City) for Weeks 17–20; daytime or experiment-group forecasts are not available.",
                sql_query="",
                data=pd.DataFrame(),
                source_mode="Deterministic Fallback (Unsupported Scope)",
            )
        req_wk = scope["week"] if scope["week"] is not None else 17
        if req_wk not in (17, 18, 19, 20):
            return AssistantResponse(
                answer=f"Forecasts are only available for Weeks 17–20 (next 28 days); Week {req_wk} is outside the forecast horizon.",
                sql_query="",
                data=pd.DataFrame(),
                source_mode="Deterministic Fallback (Forecast Scope)",
            )
        target_series = scope["city"] or "All Cities"
        fc_df = pd.read_csv(fc_path)
        sub = fc_df[(fc_df["series"] == target_series) & (fc_df["forecast_week"] == req_wk)]
        total_pred = float(sub["predicted_orders"].sum())
        lo95 = float(sub["lower_95"].sum())
        hi95 = float(sub["upper_95"].sum())
        model_used = str(sub["model_used"].iloc[0])
        return AssistantResponse(
            answer=(
                f"Based on the {model_used} forecast for **{target_series}** in **Week {req_wk}**, "
                f"**{total_pred:,.0f}** night orders are expected (heuristic 95% interval sum: {lo95:,.0f}–{hi95:,.0f})."
            ),
            sql_query=f"-- Served from reports/forecast_results.csv (series='{target_series}', forecast_week={req_wk})",
            data=sub,
            source_mode="Deterministic Fallback (Forecast)",
        )

    # Reject invalid historical week numbers
    if scope["week"] is not None and not (1 <= scope["week"] <= 16):
        return AssistantResponse(
            answer=f"Historical data only covers Weeks 1–16 (2026-08-03 to 2026-11-22 IST); Week {scope['week']} is out of range.",
            sql_query="",
            data=pd.DataFrame(),
            source_mode="Deterministic Fallback (Unsupported Scope)",
        )

    # A single explicit net-GMV intent wins over bare "refund" mentions
    # in its definition; requests for both metrics need clarification.
    net_gmv_intent = bool(re.search(r"\bnet[\s_-]+gmv\b|\bgmv\s+(?:minus|less|after)\s+(?:the\s+)?refunds?\b", q_lower))
    refund_rate_intent = bool(re.search(r"\brefund(?:ed)?\s+rate\b|\brefund(?:ed)?\s+(?:percentage|percent)\b", q_lower))
    if net_gmv_intent and refund_rate_intent:
        return unsupported("Please ask for either ranked net GMV or refund rate separately.")

    # 2. Refund rate (Q09, scope-aware). The reviewed net-GMV intent wins
    # even when the question includes a parenthetical refund definition.
    if "refund" in q_lower and not net_gmv_intent:
        where_sql = _build_order_where(scope, default_post_launch=True, alias="o")
        sql = (
            "SELECT CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS daypart, "
            "COUNT(*) AS delivered_orders, ROUND(SUM(o.gmv), 2) AS gross_gmv_inr, "
            "ROUND(SUM(o.refund_amount), 2) AS refunded_gmv_inr, "
            "ROUND(100.0 * SUM(o.refund_amount) / NULLIF(SUM(o.gmv), 0), 4) AS refund_rate_pct "
            f"FROM delivered_orders o WHERE {where_sql} GROUP BY o.is_night ORDER BY o.is_night DESC"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        if df.empty:
            return AssistantResponse("No orders matched the requested scope.", validate_and_limit_sql(sql), df, "Deterministic Fallback (SQL)")
        parts = [f"{r['daypart']}: {r['refund_rate_pct']:.4f}%" for _, r in df.iterrows()]
        return AssistantResponse(
            answer=f"Refund rate ({_scope_label(scope)}): " + "; ".join(parts) + ".",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 3. AOV (Q04, scope-aware)
    if "average order value" in q_lower or re.search(r"\baov\b", q_lower):
        where_sql = _build_order_where(scope, default_post_launch=True, alias="o")
        sql = (
            "SELECT CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS daypart, "
            "COUNT(*) AS delivered_orders, ROUND(AVG(o.gmv), 2) AS avg_order_value_inr "
            f"FROM delivered_orders o WHERE {where_sql} GROUP BY o.is_night ORDER BY o.is_night DESC"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        if df.empty:
            return AssistantResponse("No orders matched the requested scope.", validate_and_limit_sql(sql), df, "Deterministic Fallback (SQL)")
        parts = [f"{r['daypart']}: INR {r['avg_order_value_inr']:,.2f}" for _, r in df.iterrows()]
        return AssistantResponse(
            answer=f"Average Order Value ({_scope_label(scope)}): " + "; ".join(parts) + ".",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 4. On-time % (Q05, scope-aware)
    if "on-time" in q_lower or "on time" in q_lower or "sla" in q_lower:
        where_sql = _build_order_where(scope, default_post_launch=True, alias="o")
        sql = (
            "SELECT CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS daypart, "
            "COUNT(*) AS delivered_orders, "
            "ROUND(100.0 * SUM(CASE WHEN o.is_on_time THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 4) AS on_time_pct "
            f"FROM delivered_orders o WHERE {where_sql} GROUP BY o.is_night ORDER BY o.is_night DESC"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        if df.empty:
            return AssistantResponse("No orders matched the requested scope.", validate_and_limit_sql(sql), df, "Deterministic Fallback (SQL)")
        parts = [f"{r['daypart']}: {r['on_time_pct']:.4f}%" for _, r in df.iterrows()]
        return AssistantResponse(
            answer=f"On-time delivery ({_scope_label(scope)}): " + "; ".join(parts) + ".",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 5. Night repeat rate (Q08, scope-aware)
    if "repeat" in q_lower:
        night_scope = {**scope, "daypart": "Night" if scope["daypart"] is None else scope["daypart"]}
        where_sql = _build_order_where(night_scope, default_post_launch=True, alias="o")
        sql = (
            "WITH cust_counts AS ("
            f"SELECT o.customer_id, COUNT(*) AS n_orders FROM delivered_orders o WHERE {where_sql} GROUP BY o.customer_id"
            ") SELECT COUNT(*) AS buyers, "
            "SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) AS repeat_buyers, "
            "ROUND(100.0 * SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 4) AS repeat_rate_pct "
            "FROM cust_counts"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        r = df.iloc[0]
        if int(r["buyers"]) == 0:
            return AssistantResponse("No matching buyers found for the requested scope.", validate_and_limit_sql(sql), df, "Deterministic Fallback (SQL)")
        return AssistantResponse(
            answer=f"Repeat rate ({_scope_label(night_scope)}): {r['repeat_rate_pct']:.4f}% ({int(r['repeat_buyers']):,} / {int(r['buyers']):,} buyers).",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 6. Experiment lift (Q12, city/week-aware)
    if ("lift" in q_lower or "experiment" in q_lower or ("free delivery" in q_lower and "increase" in q_lower)) and not any(k in q_lower for k in ("contribution margin", "profitability", "cost driver")):
        if scope["week"] is not None and scope["week"] < 9:
            return AssistantResponse(
                answer=f"Night Owl and the free-delivery experiment launched in Week 9; Week {scope['week']} is pre-launch.",
                sql_query="",
                data=pd.DataFrame(),
                source_mode="Deterministic Fallback (Unsupported Scope)",
            )
        if scope["daypart"] == "Day" or scope["experiment_group"] or scope["all_16_weeks"]:
            return unsupported("Experiment lift compares both assigned arms for post-launch night orders. Select a post-launch week or city, not a single arm or daytime.")
        city_join = f"JOIN customers c ON e.customer_id = c.customer_id WHERE c.city = '{scope['city']}'" if scope["city"] else ""
        ord_week_clause = f"AND o.order_week = {int(scope['week'])}" if scope["week"] is not None else "AND o.is_post_launch = TRUE"
        sql = (
            "SELECT e.experiment_group, COUNT(DISTINCT e.customer_id) AS assigned_users, "
            "COUNT(o.order_id) AS night_orders, "
            "ROUND(COUNT(o.order_id) * 1.0 / NULLIF(COUNT(DISTINCT e.customer_id), 0), 6) AS night_orders_per_user "
            "FROM experiment_assignment e "
            "LEFT JOIN delivered_orders o ON e.customer_id = o.customer_id "
            f"{ord_week_clause} AND o.is_night = TRUE "
            f"{city_join} GROUP BY e.experiment_group ORDER BY e.experiment_group"
        )
        df = _execute_readonly_sql(sql, db_path=db_path, trusted_city_cohort=bool(scope["city"]))
        by_g = df.set_index("experiment_group")
        # Calculate relative lift from unrounded ITT rates. Displayed group
        # rates are six-decimal rounded SQL outputs, not the lift inputs.
        t_users = int(by_g.loc["free_delivery", "assigned_users"])
        c_users = int(by_g.loc["control", "assigned_users"])
        if t_users <= 0 or c_users <= 0:
            return unsupported("At least one experiment arm has no assigned users in the requested scope.")
        t_rate = int(by_g.loc["free_delivery", "night_orders"]) / t_users
        c_rate = int(by_g.loc["control", "night_orders"]) / c_users
        if c_rate <= 0:
            return unsupported("Control has zero night orders per assigned user; relative lift is undefined.")
        lift = 100.0 * (t_rate - c_rate) / c_rate
        return AssistantResponse(
            answer=(
                f"Experiment ({_scope_label({**scope, 'daypart': 'Night'})}; city means assigned customer home city): free_delivery = {t_rate:.6f} vs "
                f"control = {c_rate:.6f} night orders/assigned user ({lift:+.4f}% lift)."
            ),
            sql_query=validate_and_limit_sql(sql, approved_tables=APPROVED_TABLES | {"customers"} if scope["city"] else APPROVED_TABLES),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 7. Full contribution margin: scope orders and fixed calendar separately.
    if any(k in q_lower for k in ("worst", "most negative", "night profitability", "contribution margin", "profitability", "cost driver", "night profit", "day profit", "night loss", "day loss", "making money", "losing money")) or re.search(r"\b(profit|profits|loss|losses)\b", q_lower):
        if scope["experiment_group"]:
            return unsupported("Shared night-store fixed costs cannot be allocated to a single experiment group. Remove the group filter for full contribution margin.")
        ranking = "worst" in q_lower or "most negative" in q_lower
        if ranking and scope["daypart"] == "Day":
            return unsupported("Worst-city ranking is defined for night orders. Ask for daytime contribution margin separately.")
        if ranking:
            scope = {**scope, "daypart": "Night"}
        where_sql = _build_order_where(scope, default_post_launch=True, alias="o")
        cal_conditions = ["1=1"]
        if scope["city"]:
            cal_conditions.append(f"city = '{scope['city']}'")
        if scope["week"] is not None:
            cal_conditions.append(f"order_week = {int(scope['week'])}")
        cal_where = " AND ".join(cal_conditions)
        sql = (
            "WITH oe AS (SELECT o.city, o.is_night, COUNT(*) AS orders, "
            "SUM(0.22*(o.gmv-o.discount)+o.delivery_fee) AS net_revenue_inr, "
            "SUM(c.rider_cost_per_order) AS rider_cost_inr, SUM(7.0) AS packaging_cost_inr "
            f"FROM delivered_orders o JOIN cost_rider_by_hour c ON o.order_hour=c.hour WHERE {where_sql} "
            "GROUP BY o.city, o.is_night), "
            f"fc AS (SELECT city, SUM(night_store_cost_inr) AS fixed_cost FROM night_store_calendar WHERE {cal_where} GROUP BY city), "
            "econ AS (SELECT oe.city, oe.is_night, orders, net_revenue_inr, rider_cost_inr, packaging_cost_inr, "
            "CASE WHEN oe.is_night THEN COALESCE(fc.fixed_cost,0) ELSE 0 END AS night_store_cost_inr "
            "FROM oe LEFT JOIN fc ON oe.city=fc.city) "
        )
        # City ranking preserves city rows; ordinary network questions aggregate the selected scope.
        grouping = "city, is_night" if ranking or scope["city"] else "is_night"
        city_col = "city, " if ranking or scope["city"] else ""
        sql += (
            f"SELECT {city_col}CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart, SUM(orders) AS orders, "
            "ROUND(SUM(net_revenue_inr),2) AS net_revenue_inr, ROUND(SUM(rider_cost_inr),2) AS rider_cost_inr, "
            "ROUND(SUM(packaging_cost_inr),2) AS packaging_cost_inr, ROUND(SUM(night_store_cost_inr),2) AS night_store_cost_inr, "
            "ROUND(SUM(net_revenue_inr-rider_cost_inr-packaging_cost_inr-night_store_cost_inr),2) AS total_cm_inr, "
            "ROUND(SUM(net_revenue_inr-rider_cost_inr-packaging_cost_inr-night_store_cost_inr)/NULLIF(SUM(orders),0),2) AS cm_per_order_inr "
            f"FROM econ GROUP BY {grouping} ORDER BY cm_per_order_inr ASC"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        if df.empty:
            return AssistantResponse("No orders matched the requested scope.", validate_and_limit_sql(sql), df, "Deterministic Fallback (SQL)")
        parts = []
        for _, r in df.iterrows():
            name = f"{r['city']} {r['daypart']}" if "city" in df.columns else r["daypart"]
            if "cost driver" in q_lower:
                parts.append(f"{name}: rider INR {r['rider_cost_inr']:,.2f}, packaging INR {r['packaging_cost_inr']:,.2f}, fixed INR {r['night_store_cost_inr']:,.2f}")
            else:
                parts.append(f"{name}: INR {r['cm_per_order_inr']:,.2f}/order (Total: INR {r['total_cm_inr']:,.2f})")
        return AssistantResponse(f"Contribution margin ({_scope_label(scope)}): " + "; ".join(parts) + ".", validate_and_limit_sql(sql), df, "Deterministic Fallback (SQL)")

    # 8. Net GMV (Q02, scope-aware)
    if net_gmv_intent or ("gmv" in q_lower and "city" in q_lower and "refund" not in q_lower):
        where_sql = _build_order_where(scope, default_post_launch=True, alias="o")
        sql = (
            "SELECT ROW_NUMBER() OVER (ORDER BY SUM(o.net_gmv) DESC) AS city_rank, "
            "o.city, COUNT(*) AS delivered_orders, ROUND(SUM(o.net_gmv), 2) AS net_gmv_inr "
            f"FROM delivered_orders o WHERE {where_sql} GROUP BY o.city ORDER BY net_gmv_inr DESC"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        parts = [f"#{int(r['city_rank'])} {r['city']}: INR {r['net_gmv_inr']:,.2f}" for _, r in df.iterrows()]
        return AssistantResponse(
            answer=f"Net GMV ({_scope_label(scope)}): " + "; ".join(parts) + ".",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 9. Night share (Q03, scope-aware)
    if "share" in q_lower or "percentage of orders" in q_lower:
        where_sql = _build_order_where({**scope, "daypart": None}, default_post_launch=True, alias="o")
        sql = (
            "SELECT COUNT(*) AS total_orders, SUM(CASE WHEN o.is_night THEN 1 ELSE 0 END) AS night_orders, "
            "ROUND(100.0 * SUM(CASE WHEN o.is_night THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 4) AS night_order_share_pct "
            f"FROM delivered_orders o WHERE {where_sql}"
        )
        df = _execute_readonly_sql(sql, db_path=db_path)
        r = df.iloc[0]
        return AssistantResponse(
            answer=f"Night order share ({_scope_label({**scope, 'daypart': None})}): {r['night_order_share_pct']:.4f}% ({int(r['night_orders']):,} / {int(r['total_orders']):,}).",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 10. Delivered orders count (Q01, scope-aware)
    if "how many delivered" in q_lower or "total delivered" in q_lower or "delivered orders" in q_lower:
        where_sql = _build_order_where(scope, default_post_launch=False, alias="o")
        sql = f"SELECT COUNT(*) AS total_delivered_orders FROM delivered_orders o WHERE {where_sql}"
        df = _execute_readonly_sql(sql, db_path=db_path)
        return AssistantResponse(
            answer=f"Delivered orders ({_scope_label(scope, 'Post-Launch (Weeks 9-16)' if scope.get('post_launch') else 'All 16 Weeks')}): {int(df['total_delivered_orders'].iloc[0]):,}.",
            sql_query=validate_and_limit_sql(sql),
            data=df,
            source_mode="Deterministic Fallback (SQL)",
        )

    # 11. Audit queries (Q10 duplicates, Q11 UTC)
    if "duplicate" in q_lower:
        if scope["city"] or scope["week"] or scope["daypart"] or scope["experiment_group"] or scope["post_launch"]:
            return unsupported("Duplicate removal audit is available only for the full raw dataset.")
        raw_sql = (sql_dir / "q10.sql").read_text(encoding="utf-8")
        df = _execute_readonly_sql(raw_sql, db_path=db_path)
        return AssistantResponse(
            answer=f"{int(df['duplicate_rows_removed'].iloc[0]):,} duplicate order rows were removed.",
            sql_query=validate_and_limit_sql(raw_sql),
            data=df,
            source_mode="Deterministic Fallback (q10.sql)",
        )
    if "utc" in q_lower or "timestamp" in q_lower:
        if scope["city"] or scope["week"] or scope["daypart"] or scope["experiment_group"] or scope["post_launch"]:
            return unsupported("UTC timestamp audit is available only for the full raw dataset.")
        raw_sql = (sql_dir / "q11.sql").read_text(encoding="utf-8")
        df = _execute_readonly_sql(raw_sql, db_path=db_path)
        return AssistantResponse(
            answer=f"{int(df['raw_utc_timestamp_rows'].iloc[0]):,} raw rows had timestamps stamped in UTC.",
            sql_query=validate_and_limit_sql(raw_sql),
            data=df,
            source_mode="Deterministic Fallback (q11.sql)",
        )

    return None


def ask_data(
    question: str,
    db_path: Path | None = None,
    reports_dir: Path | None = None,
) -> AssistantResponse:
    """Route public questions to reviewed aggregate templates only; fail closed."""
    if db_path is None or reports_dir is None:
        _, active_proc, active_rep = get_runtime_dirs()
        db_path = db_path or (active_proc / "zippto.duckdb")
        reports_dir = reports_dir or active_rep
    if not question or not question.strip():
        return AssistantResponse("Please enter a business question.", "", pd.DataFrame(), "Validation", "Empty question.")
    if len(question) > 500:
        return AssistantResponse("Please ask one short business question (maximum 500 characters).", "", pd.DataFrame(), "Validation")
    normalized = question.lower()
    prohibited = re.search(
        r"\b(?:read_csv(?:_auto)?|read_parquet|read_json(?:_auto)?|duckdb_secrets|query_table|httpfs)\b"
        r"|\bselect\b[^\n;]*\bfrom\b"
        r"|\b(?:drop|alter|create|truncate|delete|insert|update|attach|copy|pragma)\s+(?:table|database|from|into|delivered_orders|\w+\s+to)\b"
        r"|\b(?:customer|rider)\s+(?:emails?|phones?|addresses?|passwords?)\b"
        r"|\b(?:show|list|dump|export|return|retrieve)\b.{0,60}\b(?:customer|rider|order|refund)\s+(?:records|rows|details)\b"
        r"|(?:[a-z]:[\\/]|/etc/|\.\.[\\/])", normalized
    )
    if prohibited:
        return AssistantResponse("Only reviewed aggregate business questions are supported; raw SQL, private records and external file access are not available.", "", pd.DataFrame(), "Deterministic Fallback (Unsupported Scope)")
    try:
        result = _match_deterministic_fallback(question, db_path=db_path, reports_dir=reports_dir)
        if result is not None:
            return result
    except (SQLValidationError, duckdb.Error, KeyError, IndexError, ValueError, OSError):
        return AssistantResponse("This question or scope could not be answered safely. Try a suggested question or a supported city/week/metric.", "", pd.DataFrame(), "Deterministic Fallback (Unsupported Scope)")
    return AssistantResponse("This question is outside the supported aggregate metrics. Try delivered orders, net GMV, night share, AOV, on-time delivery, contribution margin, repeat rate, refund rate, data audit, experiment lift or night forecast.", "", pd.DataFrame(), "Deterministic Fallback (Unmatched)")
