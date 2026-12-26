"""Portable project configuration and official business constants."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root resolved relative to this file (src/config.py -> project root)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
SQL_DIR: Path = PROJECT_ROOT / "sql" / "business_questions"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Isolated directories for explicit Synthetic Demonstration Mode (ZIPPTO_DEMO_MODE=true)
DEMO_RAW_DIR: Path = DATA_DIR / "demo_raw"
DEMO_PROCESSED_DIR: Path = DATA_DIR / "demo_processed"
DEMO_REPORTS_DIR: Path = REPORTS_DIR / "demo"

# Official dataset archive pattern
DATASET_ZIP_GLOB: str = "*zippto_night_owl*.zip"

# Official business definitions (Phase 1 baseline)
IST_TIMEZONE: str = "Asia/Kolkata"
NIGHT_START_HOUR_IST: int = 0   # 00:00 inclusive
NIGHT_END_HOUR_IST: int = 4     # 04:00 exclusive
LAUNCH_TIMESTAMP_IST: str = "2026-09-28 00:00:00+05:30"

# Optional API key for future AI integration
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")


def get_config_value(key: str, default: str = "") -> str:
    """Safely read a config/secret value from env vars or Streamlit Secrets without caching or exposing it."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def is_demo_mode() -> bool:
    """Return True only when ZIPPTO_DEMO_MODE is explicitly enabled."""
    val = get_config_value("ZIPPTO_DEMO_MODE", "false").lower()
    return val in ("1", "true", "yes")


def get_runtime_dirs() -> tuple[Path, Path, Path]:
    """Return isolated (raw_dir, processed_dir, reports_dir) for the active mode."""
    if is_demo_mode():
        return DEMO_RAW_DIR, DEMO_PROCESSED_DIR, DEMO_REPORTS_DIR
    return RAW_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
