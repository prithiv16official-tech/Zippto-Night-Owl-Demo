"""Shared utilities, theme styling, DuckDB queries, and UI components for the dashboard."""

from __future__ import annotations

from datetime import date
from html import escape
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, SQL_DIR, get_runtime_dirs, is_demo_mode

PALETTE = {
    "bg_primary": "#0B1120",
    "bg_secondary": "#111827",
    "bg_card": "#172033",
    "night": "#FBBF24",
    "day": "#3B82F6",
    "positive": "#22C55E",
    "negative": "#EF4444",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "border": "#334155",
}

HOUR_BAND_OPTIONS: list[str] = [
    "All",
    "00:00-03:59 (Night)",
    "04:00-05:59 (Early Morning)",
    "06:00-21:59 (Day)",
    "22:00-23:59 (Late Evening)",
]

EXPERIMENT_GROUP_OPTIONS: list[str] = [
    "All",
    "free_delivery",
    "control",
]

DB_PATH: Path = PROCESSED_DATA_DIR / "zippto.duckdb"


def format_inr(value: float | int | None, decimals: int = 2) -> str:
    """Format a number in Indian numbering system with ₹ symbol (e.g., ₹1,23,456.78)."""
    if value is None or pd.isna(value):
        return "—"
    sign = "-" if value < 0 else ""
    num = abs(float(value))
    formatted = f"{num:.{decimals}f}"
    if "." in formatted:
        int_part, dec_part = formatted.split(".")
        dec_str = f".{dec_part}"
    else:
        int_part, dec_str = formatted, ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        grouped = ",".join(reversed(parts)) + "," + last3

    return f"{sign}₹{grouped}{dec_str}"


def format_inr_compact(value: float | int | None) -> str:
    """Format large INR values concisely in Cr / L / K."""
    if value is None or pd.isna(value):
        return "—"
    sign = "-" if value < 0 else ""
    num = abs(float(value))
    if num >= 1e7:
        return f"{sign}₹{num / 1e7:.2f} Cr"
    if num >= 1e5:
        return f"{sign}₹{num / 1e5:.2f} L"
    if num >= 1e3:
        return f"{sign}₹{num / 1e3:.1f} K"
    return f"{sign}₹{num:,.2f}"


def inject_theme_css() -> None:
    """Inject executive dark-theme CSS consistent with the design system."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE['bg_primary']};
            color: {PALETTE['text_primary']};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE['bg_secondary']};
            border-right: 1px solid {PALETTE['border']};
        }}
        .kpi-grid-wrap {{
            container-type: inline-size;
            width: 100%;
            min-width: 0;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 165px), 1fr));
            gap: 12px;
            align-items: stretch;
            margin: 4px 0 14px;
        }}
        .kpi-grid.count-6 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        .kpi-grid.count-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        .kpi-grid.count-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        @container (min-width: 1080px) {{
            .kpi-grid.count-6 {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
        }}
        @container (min-width: 740px) {{
            .kpi-grid.count-4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
        }}
        @container (max-width: 560px) {{
            .kpi-grid.count-6,
            .kpi-grid.count-3 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        @container (max-width: 350px) {{
            .kpi-grid.count-6,
            .kpi-grid.count-4,
            .kpi-grid.count-3 {{ grid-template-columns: 1fr; }}
        }}
        .kpi-card {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            box-sizing: border-box;
            container-type: inline-size;
            padding: 14px 16px;
            min-width: 0;
            min-height: 126px;
            display: grid;
            grid-template-rows: auto 1fr auto;
            gap: 6px;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETTE['text_secondary']};
            line-height: 1.25;
            min-height: 2.5em;
            overflow-wrap: anywhere;
        }}
        .kpi-value {{
            font-size: clamp(1.0rem, 10cqi, 1.5rem);
            font-weight: 700;
            color: {PALETTE['text_primary']};
            line-height: 1.2;
            min-width: 0;
            word-break: normal;
            overflow-wrap: normal;
            align-self: center;
        }}
        .kpi-value.numeric {{
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-delta {{
            font-size: 0.78rem;
            color: {PALETTE['text_secondary']};
            line-height: 1.3;
            overflow-wrap: anywhere;
            min-height: 1.3em;
        }}
        .stButton > button,
        .stDownloadButton > button {{
            white-space: normal !important;
            height: auto !important;
            min-height: 44px;
            line-height: 1.3 !important;
            padding: 8px 12px !important;
        }}
        .stButton > button p,
        .stDownloadButton > button p {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            text-wrap: balance;
        }}
        [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"],
        [data-testid="stDataFrame"],
        [data-testid="stPlotlyChart"] {{
            min-width: 0;
            max-width: 100%;
        }}
        @media (max-width: 768px) {{
            .kpi-card {{ padding: 12px; min-height: 108px; }}
            section[data-testid="stMain"] .block-container {{
                padding-left: 12px;
                padding-right: 12px;
            }}
            [data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap;
            }}
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                flex: 1 1 100%;
                width: 100% !important;
            }}
        }}
        .kpi-delta.pos {{ color: {PALETTE['positive']}; }}
        .kpi-delta.neg {{ color: {PALETTE['negative']}; }}
        .kpi-delta.night {{ color: {PALETTE['night']}; }}
        .section-card {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 16px;
        }}
        .badge-causal {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 600;
            background-color: rgba(34, 197, 94, 0.15);
            color: {PALETTE['positive']};
            border: 1px solid {PALETTE['positive']};
        }}
        .badge-obs {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 600;
            background-color: rgba(251, 191, 36, 0.15);
            color: {PALETTE['night']};
            border: 1px solid {PALETTE['night']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card_html(
    label: str,
    value: str,
    delta: str = "",
    delta_tone: str = "neutral",
) -> str:
    """Render sanitized HTML for a KPI; numeric strings never split across lines."""
    tone_cls = delta_tone if delta_tone in ("pos", "neg", "night") else ""
    value_text = str(value)
    numeric = bool(re.fullmatch(r"[-+]?₹?[0-9][0-9,.]*%?(?: [CLK]| Cr)?", value_text))
    value_cls = "kpi-value numeric" if numeric else "kpi-value"
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{escape(str(label))}</div>'
        f'<div class="{value_cls}">{escape(value_text)}</div>'
        f'<div class="kpi-delta {tone_cls}">{escape(str(delta))}</div>'
        '</div>'
    )


def render_kpi_grid(*cards: str) -> None:
    """Place KPI cards in one equal-height responsive grid, not fixed Streamlit columns."""
    if not cards:
        return
    st.markdown(
        f'<div class="kpi-grid-wrap"><div class="kpi-grid count-{len(cards)}">'
        + "".join(cards)
        + '</div></div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    delta_tone: str = "neutral",
) -> None:
    """Render a single styled KPI card for existing callers."""
    render_kpi_grid(kpi_card_html(label, value, delta, delta_tone))


def style_plotly_fig(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent executive dark styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(color=PALETTE["text_primary"], size=15)),
        paper_bgcolor=PALETTE["bg_card"],
        plot_bgcolor=PALETTE["bg_card"],
        font=dict(color=PALETTE["text_primary"], size=12),
        height=height,
        margin=dict(l=48, r=24, t=48, b=44),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=PALETTE["text_secondary"]),
        ),
        xaxis=dict(
            gridcolor=PALETTE["border"],
            zerolinecolor=PALETTE["border"],
            tickfont=dict(color=PALETTE["text_secondary"]),
        ),
        yaxis=dict(
            gridcolor=PALETTE["border"],
            zerolinecolor=PALETTE["border"],
            tickfont=dict(color=PALETTE["text_secondary"]),
        ),
    )
    return fig


def render_demo_banner() -> None:
    """Display a prominent persistent banner on every page in Synthetic Demo Mode."""
    if is_demo_mode():
        st.warning(
            "**SYNTHETIC DEMONSTRATION DATA — NOT ACTUAL COMPETITION RESULTS.** "
            "Running in isolated `ZIPPTO_DEMO_MODE=true` using generated sample data.",
        )


def get_db_connection() -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection for the active mode, bootstrapping if needed."""
    _, processed_dir, _ = get_runtime_dirs()
    db_path = processed_dir / "zippto.duckdb"
    if not db_path.exists():
        from src.bootstrap import ensure_data_ready

        ok, msg = ensure_data_ready()
        if not ok:
            raise FileNotFoundError(msg)
    return duckdb.connect(
        str(db_path),
        read_only=True,
        config={"enable_external_access": False, "allow_community_extensions": False},
    )


@st.cache_data(show_spinner=False)
def _run_sql_query_cached(sql: str, demo_mode: bool, db_path: Path, version: int) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False, "allow_community_extensions": False})
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def run_sql_query(sql: str) -> pd.DataFrame:
    """Execute a read-only SQL query against DuckDB and cache per mode."""
    _, processed_dir, _ = get_runtime_dirs()
    db_path = processed_dir / "zippto.duckdb"
    if not db_path.exists():
        get_db_connection().close()
    return _run_sql_query_cached(sql, is_demo_mode(), db_path, db_path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def _load_filter_metadata_cached(demo_mode: bool, db_path: Path, version: int) -> dict[str, Any]:
    """Load distinct cities, stores, date bounds, and week bounds for sidebar filters."""
    stores_df = run_sql_query("SELECT store_id, city, night_enabled FROM stores ORDER BY city, store_id")
    bounds = run_sql_query(
        """
        SELECT
            MIN(order_date) AS min_date,
            MAX(order_date) AS max_date,
            MIN(order_week) AS min_week,
            MAX(order_week) AS max_week
        FROM delivered_orders
        """
    ).iloc[0]
    return {
        "stores_df": stores_df,
        "cities": sorted(stores_df["city"].unique().tolist()),
        "min_date": pd.Timestamp(bounds["min_date"]).date(),
        "max_date": pd.Timestamp(bounds["max_date"]).date(),
        "min_week": int(bounds["min_week"]),
        "max_week": int(bounds["max_week"]),
    }


def load_filter_metadata() -> dict[str, Any]:
    """Load sidebar filter metadata for the active mode."""
    _, processed_dir, _ = get_runtime_dirs()
    db_path = processed_dir / "zippto.duckdb"
    if not db_path.exists():
        get_db_connection().close()
    return _load_filter_metadata_cached(is_demo_mode(), db_path, db_path.stat().st_mtime_ns)


def render_global_filters(disable_order_filters: bool = False, reason: str = "") -> dict[str, Any]:
    """Render sidebar filters with city-to-store drill-down and a reset button."""
    # Every dashboard page calls this helper; show provenance on direct page entry too.
    render_demo_banner()
    meta = load_filter_metadata()
    stores_df = meta["stores_df"]

    st.sidebar.markdown("### Filters")
    if disable_order_filters:
        st.sidebar.info(reason or "Order-level filters are disabled on this page to preserve statistical validity.")
        return {
            "cities": meta["cities"],
            "stores": stores_df["store_id"].tolist(),
            "date_range": (meta["min_date"], meta["max_date"]),
            "daypart": "All",
            "hour_band": "All",
            "experiment_group": "All",
            "week_range": (meta["min_week"], meta["max_week"]),
        }

    if st.sidebar.button("Reset Filters", use_container_width=True):
        st.session_state["flt_cities"] = meta["cities"]
        st.session_state["flt_daypart"] = "All"
        st.session_state["flt_hour_band"] = "All"
        st.session_state["flt_exp_group"] = "All"
        st.session_state["flt_dates"] = (meta["min_date"], meta["max_date"])
        st.session_state["flt_weeks"] = (meta["min_week"], meta["max_week"])
        st.session_state["flt_stores"] = stores_df["store_id"].tolist()

    selected_cities = st.sidebar.multiselect(
        "City",
        options=meta["cities"],
        default=st.session_state.get("flt_cities", meta["cities"]),
        key="flt_cities",
    )
    active_cities = selected_cities if selected_cities else meta["cities"]

    available_stores = stores_df[stores_df["city"].isin(active_cities)]["store_id"].tolist()
    prev_stores = [s for s in st.session_state.get("flt_stores", available_stores) if s in available_stores]
    selected_stores = st.sidebar.multiselect(
        "Store (City Drill-Down)",
        options=available_stores,
        default=prev_stores if prev_stores else available_stores,
        key="flt_stores",
    )
    active_stores = selected_stores if selected_stores else available_stores

    daypart = st.sidebar.radio(
        "Day / Night",
        options=["All", "Night (00:00-03:59)", "Day (04:00-23:59)"],
        index=0,
        key="flt_daypart",
    )

    hour_band = st.sidebar.selectbox(
        "Hour Band (IST)",
        options=HOUR_BAND_OPTIONS,
        index=0,
        key="flt_hour_band",
    )

    exp_group = st.sidebar.selectbox(
        "Experiment Group",
        options=EXPERIMENT_GROUP_OPTIONS,
        index=0,
        key="flt_exp_group",
    )
    if exp_group != "All":
        st.sidebar.caption(
            "Note: When filtering to a single experiment group, shared night-store fixed costs "
            "are not allocated to one arm; variable CM is shown."
        )

    date_range = st.sidebar.date_input(
        "Date Range (IST)",
        value=st.session_state.get("flt_dates", (meta["min_date"], meta["max_date"])),
        min_value=meta["min_date"],
        max_value=meta["max_date"],
        key="flt_dates",
    )
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        date_range = (meta["min_date"], meta["max_date"])

    week_range = st.sidebar.slider(
        "Order Week (1-16)",
        min_value=meta["min_week"],
        max_value=meta["max_week"],
        value=st.session_state.get("flt_weeks", (meta["min_week"], meta["max_week"])),
        key="flt_weeks",
    )

    return {
        "cities": active_cities,
        "stores": active_stores,
        "date_range": date_range,
        "daypart": daypart,
        "hour_band": hour_band,
        "experiment_group": exp_group,
        "week_range": week_range,
    }


def should_include_night_fixed_cost(filters: dict[str, Any]) -> bool:
    """Include shared night-store fixed costs only when Night hours & All experiment groups are active."""
    if filters.get("experiment_group", "All") != "All":
        return False
    if filters.get("daypart", "All").startswith("Day"):
        return False
    hb = filters.get("hour_band", "All")
    if hb != "All" and not hb.startswith("00:00-03:59"):
        return False
    return True


def build_where_clause(filters: dict[str, Any], table_alias: str = "o") -> str:
    """Build a safe SQL WHERE clause from the global filter dictionary."""
    p = f"{table_alias}." if table_alias else ""
    cities_sql = ", ".join(f"'{c}'" for c in filters["cities"])
    stores_sql = ", ".join(f"'{s}'" for s in filters["stores"])
    d_start, d_end = filters["date_range"]
    w_start, w_end = filters["week_range"]

    clauses = [
        f"{p}city IN ({cities_sql})",
        f"{p}store_id IN ({stores_sql})",
        f"{p}order_date BETWEEN DATE '{d_start}' AND DATE '{d_end}'",
        f"{p}order_week BETWEEN {int(w_start)} AND {int(w_end)}",
    ]
    if filters["daypart"].startswith("Night"):
        clauses.append(f"{p}is_night = TRUE")
    elif filters["daypart"].startswith("Day"):
        clauses.append(f"{p}is_night = FALSE")

    hb = filters.get("hour_band", "All")
    if hb == "00:00-03:59 (Night)":
        clauses.append(f"{p}order_hour BETWEEN 0 AND 3")
    elif hb == "04:00-05:59 (Early Morning)":
        clauses.append(f"{p}order_hour BETWEEN 4 AND 5")
    elif hb == "06:00-21:59 (Day)":
        clauses.append(f"{p}order_hour BETWEEN 6 AND 21")
    elif hb == "22:00-23:59 (Late Evening)":
        clauses.append(f"{p}order_hour BETWEEN 22 AND 23")

    exp_grp = filters.get("experiment_group", "All")
    if exp_grp in ("free_delivery", "control"):
        clauses.append(
            f"{p}customer_id IN (SELECT customer_id FROM experiment_assignment WHERE experiment_group = '{exp_grp}')"
        )

    return " AND ".join(clauses)


def render_csv_download(df: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    """Render a CSV download button for a DataFrame."""
    export_df = df
    if is_demo_mode():
        export_df = df.assign(data_mode="SYNTHETIC_DEMO_NOT_COMPETITION_RESULTS")
        filename = filename if filename.startswith("demo_") else f"demo_{filename}"
        label = label if "synthetic demo" in label.lower() else f"{label} (Synthetic Demo)"
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
    )


@st.cache_data(show_spinner=False)
def _load_report_csv_cached(path: Path, demo_mode: bool, version: int) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def load_report_csv(filename: str) -> pd.DataFrame:
    """Load a precomputed report CSV from the active mode's reports directory."""
    _, _, reports_dir = get_runtime_dirs()
    path = reports_dir / filename
    return _load_report_csv_cached(path, is_demo_mode(), path.stat().st_mtime_ns if path.exists() else 0)
