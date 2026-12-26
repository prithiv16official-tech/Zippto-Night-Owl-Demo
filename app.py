"""Zippto Night Owl Intelligence — Executive BI Dashboard Entry Point."""

from __future__ import annotations

import streamlit as st

from src.bootstrap import ensure_data_ready
from src.config import is_demo_mode
from src.dashboard_utils import inject_theme_css

st.set_page_config(
    page_title="Zippto Night Owl Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()


@st.cache_resource(show_spinner="Initializing analytical database and reports...")
def _initialize_app_data(demo_mode: bool) -> tuple[bool, str]:
    return ensure_data_ready()


db_ok, db_msg = _initialize_app_data(is_demo_mode())
if not db_ok:
    st.title("Zippto Night Owl Intelligence")
    st.error(db_msg)
    st.stop()


pages = [
    st.Page("pages/1_Executive_Overview.py", title="Executive Overview", default=True),
    st.Page("pages/2_Unit_Economics.py", title="Unit Economics"),
    st.Page("pages/3_Experiment_Lab.py", title="Experiment Lab"),
    st.Page("pages/4_Customer_Behaviour.py", title="Customer Behaviour"),
    st.Page("pages/5_Data_Quality.py", title="Data Quality"),
    st.Page("pages/6_Business_Questions.py", title="Business Questions"),
    st.Page("pages/7_CFO_Decision_Centre.py", title="CFO Decision Centre"),
    st.Page("pages/8_Demand_Forecast.py", title="Demand Forecast"),
    st.Page("pages/9_Ask_the_Data.py", title="Ask the Data"),
]

st.sidebar.markdown("## Zippto Night Owl")
st.sidebar.caption("Synthetic Demo Mode" if is_demo_mode() else "Business Intelligence System")

pg = st.navigation(pages)
pg.run()
