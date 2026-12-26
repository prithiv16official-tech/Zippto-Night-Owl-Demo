"""Strict AST-based SQL validator for Ask the Data AI Assistant (Bonus B3).

Enforces fail-closed read-only analytics over approved tables:
- Single SELECT / UNION statement parsed by SQLGlot (DuckDB dialect).
- Approved analytical tables only (excludes PII table `customers` and external schemas).
- Strict function allowlist; rejects all `exp.Anonymous` and dynamic SQL/table functions
  such as `query(...)`, `query_table(...)`, `read_csv*`, `duckdb_*`, `http_*`, `getenv`.
- Rejects `SELECT *` (while allowing `COUNT(*)`).
- Tracks sensitive identifier columns (`customer_id`, `order_id`, `refund_order_id`,
  `base_order_id`, `rider_id`) across CTEs, subqueries, aliases, and expressions:
  only `COUNT(...)` may consume them; `MAX`, `MIN`, `COALESCE`, `CAST`, string/window
  functions, or indirect projections cannot expose them in the final query output.
- Enforces `LIMIT <= 200`.
"""

from __future__ import annotations

import re
from typing import Iterable

import sqlglot
from sqlglot import exp

APPROVED_TABLES: frozenset[str] = frozenset(
    {
        "delivered_orders",
        "refunds",
        "stores",
        "riders",
        "experiment_assignment",
        "cost_rider_by_hour",
        "night_store_calendar",
        "data_cleaning_audit",
    }
)

SENSITIVE_ID_COLUMNS: frozenset[str] = frozenset(
    {
        "customer_id",
        "order_id",
        "refund_order_id",
        "base_order_id",
        "rider_id",
    }
)

ALLOWED_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs",
        "avg",
        "case",
        "cast",
        "ceil",
        "coalesce",
        "count",
        "date_diff",
        "datediff",
        "date_trunc",
        "extract",
        "floor",
        "greatest",
        "if",
        "least",
        "lower",
        "max",
        "min",
        "nullif",
        "round",
        "row_number",
        "rank",
        "dense_rank",
        "sum",
        "trim",
        "upper",
    }
)

FORBIDDEN_NODE_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Set,
    exp.Copy,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Anonymous,
)

MAX_ROWS_LIMIT = 200


class SQLValidationError(ValueError):
    """Raised when a generated or user-supplied SQL query violates safety rules."""


def _collect_cte_names(tree: exp.Expression) -> set[str]:
    ctes: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            ctes.add(alias.lower())
    return ctes


def _expr_has_taint(expr: exp.Expression, tainted_cols: set[str]) -> bool:
    """Return True if an expression can leak a sensitive identifier.

    `exp.Count` untaints its argument because COUNT(...) returns an integer.
    Any other function (MAX, MIN, COALESCE, CAST, etc.) or bare column preserves taint.
    """
    if isinstance(expr, exp.Count):
        return False
    if isinstance(expr, exp.Column):
        return expr.name.lower() in tainted_cols
    for child in expr.iter_expressions():
        if _expr_has_taint(child, tainted_cols):
            return True
    return False


def _projection_output_name(proj: exp.Expression) -> str | None:
    if isinstance(proj, exp.Alias):
        return proj.alias.lower()
    if isinstance(proj, exp.Column):
        return proj.name.lower()
    return None


def _validate_no_identifier_leakage(tree: exp.Expression) -> None:
    """Propagate taint from sensitive ID columns through CTEs/subqueries to final output."""
    tainted_cols: set[str] = set(SENSITIVE_ID_COLUMNS)

    # Process CTEs in definition order so downstream CTEs & outer SELECT see tainted aliases
    for cte in tree.find_all(exp.CTE):
        cte_query = cte.this
        if isinstance(cte_query, exp.Select):
            for proj in cte_query.expressions:
                if _expr_has_taint(proj, tainted_cols):
                    out_name = _projection_output_name(proj)
                    if out_name:
                        tainted_cols.add(out_name)

    # Also check any non-CTE subqueries for tainted aliases
    for subq in tree.find_all(exp.Subquery):
        sub_sel = subq.this
        if isinstance(sub_sel, exp.Select):
            for proj in sub_sel.expressions:
                if _expr_has_taint(proj, tainted_cols):
                    out_name = _projection_output_name(proj)
                    if out_name:
                        tainted_cols.add(out_name)

    # Check outer SELECT(s) — zero tainted projections allowed in final output
    outer_selects = (
        [s for s in tree.find_all(exp.Select) if not isinstance(s.parent, (exp.CTE, exp.Subquery))]
        if isinstance(tree, exp.Union)
        else [tree]
    )
    for sel in outer_selects:
        if not isinstance(sel, exp.Select):
            continue
        for proj in sel.expressions:
            if _expr_has_taint(proj, tainted_cols):
                raise SQLValidationError(
                    "Query cannot expose protected row-level identifiers (directly, via alias, CTE, subquery, or non-COUNT aggregate)."
                )


def validate_and_limit_sql(
    sql: str,
    approved_tables: Iterable[str] = APPROVED_TABLES,
    max_limit: int = MAX_ROWS_LIMIT,
) -> str:
    """Validate that SQL is a single, safe, read-only aggregate-oriented SELECT."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL query.")

    cleaned = sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed_list = sqlglot.parse(cleaned, read="duckdb")
    except Exception as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc

    statements = [s for s in parsed_list if s is not None]
    if len(statements) != 1:
        raise SQLValidationError("Exactly one SQL statement is allowed.")

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise SQLValidationError(
            f"Only read-only SELECT queries are allowed (got {type(tree).__name__})."
        )

    cte_names = _collect_cte_names(tree)
    allowed = {t.lower() for t in approved_tables}

    for node in tree.walk():
        # Explicit positional column renaming loses lineage in this validator.
        # Reviewed templates do not require it; fail closed.
        if isinstance(node, exp.TableAlias) and node.args.get("columns"):
            raise SQLValidationError("Positional column aliases are not allowed.")
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            raise SQLValidationError(
                f"Forbidden SQL operation or unapproved function detected: {type(node).__name__}"
            )

        if isinstance(node, exp.Func) and not isinstance(node, (exp.Binary, exp.Unary)):
            fn_name = (node.sql_name() if hasattr(node, "sql_name") else "").lower()
            if fn_name not in ALLOWED_SQL_FUNCTIONS:
                raise SQLValidationError(
                    f"Function '{fn_name}' is not in the approved SQL function allowlist."
                )

        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier):
                raise SQLValidationError(
                    f"Dynamic or table-valued FROM expressions are not allowed: {node.sql()}"
                )
            if node.db or node.catalog:
                raise SQLValidationError(
                    f"External schema/database qualifiers are not allowed: {node.sql()}"
                )
            t_name = node.name.lower()
            if t_name not in cte_names and t_name not in allowed:
                raise SQLValidationError(
                    f"Table '{node.name}' is not in the approved analytical schema."
                )

        if isinstance(node, exp.Star) and isinstance(node.parent, exp.Select):
            raise SQLValidationError(
                "SELECT * is not allowed; specify explicit aggregated or non-PII columns."
            )

    _validate_no_identifier_leakage(tree)

    # Enforce row limit
    limit_node = tree.args.get("limit")
    if limit_node is None:
        tree = tree.limit(max_limit)
    else:
        expr = limit_node.expression
        if isinstance(expr, exp.Literal) and expr.is_int:
            if int(expr.this) > max_limit:
                tree.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
        else:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))

    return tree.sql(dialect="duckdb")
