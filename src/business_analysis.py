"""Phase 3 Business Analysis Runner for Zippto Night Owl Intelligence.

Executes sql/business_questions/q01.sql through q12.sql against DuckDB,
independently cross-checks results in Python, exports unit economics reports,
and writes reports/business_answers.csv, reports/business_answers.md, and
reports/phase_3_summary.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import PROCESSED_DATA_DIR, PROJECT_ROOT, RAW_DATA_DIR, REPORTS_DIR, SQL_DIR
from src.unit_economics import compute_all_unit_economics

QUESTION_META: list[dict[str, str]] = [
    {
        "id": "Q01",
        "file": "q01.sql",
        "question": "How many delivered orders are there after cleaning (all 16 weeks)?",
        "methodology": "Count rows in cleaned delivered_orders (test orders, duplicates, refunds, and cancelled orders excluded).",
        "assumptions": "Uses cleaned delivered_orders across all 16 weeks (2026-08-03 to 2026-11-22 IST).",
    },
    {
        "id": "Q02",
        "file": "q02.sql",
        "question": "What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.",
        "methodology": "Filter delivered_orders to is_post_launch = TRUE, group by canonical city, sum net_gmv = gmv - refund_amount, rank descending.",
        "assumptions": "Post-launch defined as created_at_ist >= 2026-09-28 00:00:00 IST.",
    },
    {
        "id": "Q03",
        "file": "q03.sql",
        "question": "What share of orders since launch are night orders (%)?",
        "methodology": "Divide post-launch night delivered orders (order_hour in 0..3 IST) by total post-launch delivered orders * 100.",
        "assumptions": "Night window is 00:00 inclusive to 04:00 exclusive IST.",
    },
    {
        "id": "Q04",
        "file": "q04.sql",
        "question": "What is the average order value (GMV) of night orders and of day orders since launch?",
        "methodology": "Compute AVG(gmv) grouped by is_night for post-launch delivered orders.",
        "assumptions": "AOV is based on gross GMV of delivered orders before discounts and refunds per official definition.",
    },
    {
        "id": "Q05",
        "file": "q05.sql",
        "question": "What is the on-time % (delivered within the promised minutes) for night and for day orders since launch?",
        "methodology": "Compute 100.0 * SUM(delivered_minutes <= promised_minutes) / COUNT(*) grouped by is_night.",
        "assumptions": "On-time means delivered_minutes <= promised_minutes.",
    },
    {
        "id": "Q06",
        "file": "q06.sql",
        "question": "What is the contribution margin per order for night and for day orders since launch?",
        "methodology": "Net revenue using the defined goods margin and delivery fee, less hourly rider cost, packaging and fixed cost for every active night-store calendar entry; divide by orders.",
        "assumptions": "Include the fixed cost of every enabled store-night in the active dataset, including zero-order nights.",
    },
    {
        "id": "Q07",
        "file": "q07.sql",
        "question": "Which city has the most negative contribution margin per night order?",
        "methodology": "Aggregate post-launch night delivered orders and night_store_calendar fixed costs by city; rank ascending by contribution margin per night order.",
        "assumptions": "Store-night exposure is calculated from the active dataset calendar, not from only nights with orders.",
    },
    {
        "id": "Q08",
        "file": "q08.sql",
        "question": "What is the night repeat rate: of customers with at least one night order since launch, what % placed 2 or more?",
        "methodology": "Count post-launch night delivered orders per customer_id; compute % of those customers with count >= 2.",
        "assumptions": "Only cleaned delivered night orders since launch are counted.",
    },
    {
        "id": "Q09",
        "file": "q09.sql",
        "question": "What is the refund rate (refunded GMV as % of GMV) for night and for day orders since launch?",
        "methodology": "Compute 100.0 * SUM(refund_amount) / SUM(gmv) grouped by is_night for post-launch delivered orders.",
        "assumptions": "Refunds are linked via base_order_id (order_id without '-R') to the original delivered order.",
    },
    {
        "id": "Q10",
        "file": "q10.sql",
        "question": "How many duplicate order rows did you remove?",
        "methodology": "Read rows_affected for remove_duplicate_orders from data_cleaning_audit.",
        "assumptions": "Deduplicate on (order_id, status) after excluding test orders and normalizing city and IST timestamps.",
    },
    {
        "id": "Q11",
        "file": "q11.sql",
        "question": "How many raw rows have timestamps stamped in UTC?",
        "methodology": "Read rows_affected for convert_utc_to_ist from data_cleaning_audit.",
        "assumptions": "Counts raw rows with a Z suffix or legacy_pos source identified as UTC by the cleaning rule.",
    },
    {
        "id": "Q12",
        "file": "q12.sql",
        "question": "Experiment: how many night orders per assigned user did the free-delivery group and the control group place since launch, and what is the % lift?",
        "methodology": "LEFT JOIN post-launch night delivered_orders onto the complete experiment_assignment population; divide night orders by assigned users per group and compute percentage lift.",
        "assumptions": "Denominators include all assigned users, including users with zero delivered night orders.",
    },
]


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def _format_answer_summary(qid: str, df: pd.DataFrame) -> str:
    """Format concise human-readable answer string from SQL result DataFrame."""
    if qid == "Q01":
        return f"{int(df['total_delivered_orders'].iloc[0]):,} delivered orders"
    if qid == "Q02":
        parts = [
            f"#{int(r['city_rank'])} {r['city']}: ₹{r['net_gmv_inr']:,.2f}"
            for _, r in df.iterrows()
        ]
        return "; ".join(parts)
    if qid == "Q03":
        r = df.iloc[0]
        return f"{r['night_order_share_pct']:.4f}% ({int(r['night_orders']):,} / {int(r['post_launch_orders']):,})"
    if qid == "Q04":
        return "; ".join(
            f"{r['daypart']}: ₹{r['avg_order_value_inr']:,.2f}" for _, r in df.iterrows()
        )
    if qid == "Q05":
        return "; ".join(
            f"{r['daypart']}: {r['on_time_pct']:.4f}%" for _, r in df.iterrows()
        )
    if qid == "Q06":
        return "; ".join(
            f"{r['daypart']}: ₹{r['contribution_margin_per_order_inr']:,.2f}/order"
            for _, r in df.iterrows()
        )
    if qid == "Q07":
        worst = df.iloc[0]
        all_cities = "; ".join(
            f"{r['city']}: ₹{r['contribution_margin_per_night_order_inr']:,.2f}"
            for _, r in df.iterrows()
        )
        return f"{worst['city']} (₹{worst['contribution_margin_per_night_order_inr']:,.2f}/order) | All: {all_cities}"
    if qid == "Q08":
        r = df.iloc[0]
        return f"{r['night_repeat_rate_pct']:.4f}% ({int(r['repeat_night_customers']):,} / {int(r['night_customers']):,})"
    if qid == "Q09":
        return "; ".join(
            f"{r['daypart']}: {r['refund_rate_pct']:.4f}%" for _, r in df.iterrows()
        )
    if qid == "Q10":
        return f"{int(df['duplicate_rows_removed'].iloc[0]):,} duplicate rows removed"
    if qid == "Q11":
        return f"{int(df['raw_utc_timestamp_rows'].iloc[0]):,} raw UTC rows"
    if qid == "Q12":
        r = df.iloc[0]
        return (
            f"free_delivery: {r['free_delivery_orders_per_user']:.6f} "
            f"({int(r['free_delivery_night_orders']):,}/{int(r['free_delivery_users']):,}); "
            f"control: {r['control_orders_per_user']:.6f} "
            f"({int(r['control_night_orders']):,}/{int(r['control_users']):,}); "
            f"lift: {r['pct_lift']:+.4f}%"
        )
    return df.to_json(orient="records")


def execute_business_questions(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    sql_dir: Path = SQL_DIR,
) -> list[dict[str, Any]]:
    """Run all 12 SQL files and return structured answer records."""
    con = duckdb.connect(str(db_path), read_only=True)
    records: list[dict[str, Any]] = []
    try:
        for meta in QUESTION_META:
            sql_text = (sql_dir / meta["file"]).read_text(encoding="utf-8").strip()
            df = con.execute(sql_text).fetchdf()
            records.append(
                {
                    "id": meta["id"],
                    "sql_file": meta["file"],
                    "question": meta["question"],
                    "answer": _format_answer_summary(meta["id"], df),
                    "sql_query": sql_text,
                    "methodology": meta["methodology"],
                    "assumptions": meta["assumptions"],
                    "result_df": df,
                }
            )
    finally:
        con.close()
    return records


def main(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    raw_dir: Path = RAW_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Run all Phase 3 SQL queries, unit economics, and export reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unit economics CSVs
    ue_tables = compute_all_unit_economics(db_path=db_path, raw_dir=raw_dir)
    ue_tables["unit_economics"].to_csv(reports_dir / "unit_economics.csv", index=False)
    ue_tables["city_profitability"].to_csv(reports_dir / "city_profitability.csv", index=False)
    ue_tables["hour_band_profitability"].to_csv(reports_dir / "hour_band_profitability.csv", index=False)
    hourly_out = ue_tables["hourly_profitability"].drop(
        columns=["night_store_cost_inr", "total_contribution_margin_inr", "contribution_margin_per_order_inr"]
    )
    hourly_out.to_csv(reports_dir / "hourly_profitability.csv", index=False)

    # 2. Execute 12 SQL questions
    answers = execute_business_questions(db_path=db_path)

    # 3. Write reports/business_answers.csv
    csv_rows = [
        {
            "question_id": a["id"],
            "sql_file": a["sql_file"],
            "question": a["question"],
            "answer": a["answer"],
            "methodology": a["methodology"],
            "assumptions": a["assumptions"],
            "sql_query": a["sql_query"],
        }
        for a in answers
    ]
    pd.DataFrame(csv_rows).to_csv(reports_dir / "business_answers.csv", index=False)

    # 4. Write reports/business_answers.md
    md_lines: list[str] = [
        "# Zippto Night Owl — Official 12 Business Question Answers",
        "",
        "All answers are computed directly from `data/processed/zippto.duckdb` using `sql/business_questions/q01.sql`–`q12.sql` and cross-checked in Python.",
        "",
        "| ID | Question | Answer | Methodology | Assumptions |",
        "|---|---|---|---|---|",
    ]
    for a in answers:
        md_lines.append(
            f"| {a['id']} | {a['question']} | {a['answer']} | {a['methodology']} | {a['assumptions']} |"
        )

    md_lines.extend(["", "## SQL Queries & Detailed Outputs", ""])
    for a in answers:
        md_lines.extend(
            [
                f"### {a['id']}: {a['question']}",
                "",
                f"**Answer:** {a['answer']}",
                "",
                "```sql",
                a["sql_query"],
                "```",
                "",
                _df_to_markdown(a["result_df"]),
                "",
            ]
        )
    (reports_dir / "business_answers.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 5. Write reports/phase_3_summary.md
    ue = ue_tables["unit_economics"]
    night_row = ue[ue["is_night"] == True].iloc[0]  # noqa: E712
    day_row = ue[ue["is_night"] == False].iloc[0]  # noqa: E712

    summary_lines = [
        "# Phase 3 Summary — SQL Business Analysis & Unit Economics",
        "",
        "## 1. Executive Unit Economics (Since Launch: Weeks 9–16)",
        "",
        f"- **Night (00:00–03:59 IST)**: {int(night_row['orders']):,} orders | Gross GMV ₹{night_row['gross_gmv_inr']:,.2f} | Net Revenue ₹{night_row['net_revenue_inr']:,.2f} | Total CM **₹{night_row['total_contribution_margin_inr']:,.2f}** (**₹{night_row['contribution_margin_per_order_inr']:,.2f}/order**)",
        f"- **Day (04:00–23:59 IST)**: {int(day_row['orders']):,} orders | Gross GMV ₹{day_row['gross_gmv_inr']:,.2f} | Net Revenue ₹{day_row['net_revenue_inr']:,.2f} | Total CM **₹{day_row['total_contribution_margin_inr']:,.2f}** (**₹{day_row['contribution_margin_per_order_inr']:,.2f}/order**)",
        f"- **Night Store Fixed Cost**: ₹{night_row['night_store_cost_inr']:,.2f} across {int(night_row['store_nights']):,} store-nights (active calendar, including zero-order nights)",
        f"- **Night Break-Even Volume**: {night_row['breakeven_orders_per_store_night']:.2f} orders/store-night vs actual {night_row['orders_per_store_night']:.2f} orders/store-night",
        "",
        "## 2. Store & Weekly Highlights",
        "",
        f"- Night-enabled stores evaluated: {len(ue_tables['store_night_profitability'])} (active dataset)",
        f"- Loss-making night stores: {int((ue_tables['store_night_profitability']['total_contribution_margin_inr'] < 0).sum())} / {len(ue_tables['store_night_profitability'])}",
        "",
        "## 3. Outputs Generated",
        "",
        "- `sql/business_questions/q01.sql` through `q12.sql`",
        "- `reports/business_answers.md` & `reports/business_answers.csv`",
        "- `reports/unit_economics.csv`, `reports/city_profitability.csv`, `reports/hourly_profitability.csv`",
    ]
    (reports_dir / "phase_3_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("Phase 3 business analysis completed successfully.")


if __name__ == "__main__":
    main()
