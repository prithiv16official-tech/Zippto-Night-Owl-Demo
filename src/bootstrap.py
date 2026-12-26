"""Production & Cloud Bootstrapper for Zippto Night Owl Intelligence.

Supports dual-mode operation with strict isolation:
1. Official Mode (default): Uses data/raw/, data/processed/zippto.duckdb, reports/.
   - Never falls back to synthetic data automatically.
   - Supports local raw files, local official ZIP, or authorized ZIPPTO_DATA_URL
     via environment variables or Streamlit Secrets.
2. Explicit Synthetic Demo Mode (ZIPPTO_DEMO_MODE=true):
   - Uses isolated data/demo_raw/, data/demo_processed/zippto.duckdb, reports/demo/.
   - Generates deterministic synthetic data and runs the full analytical pipeline.

Thread-safe initialization lock + table/report integrity validation prevent
partial or corrupted initialization across Streamlit reruns.
"""

from __future__ import annotations

import shutil
import threading
import urllib.request
import zipfile
from pathlib import Path

import duckdb

from src.config import (
    DATASET_ZIP_GLOB,
    PROJECT_ROOT,
    get_config_value,
    get_runtime_dirs,
    is_demo_mode,
)

_INIT_LOCK = threading.Lock()

REQUIRED_TABLES: tuple[str, ...] = (
    "delivered_orders",
    "refunds",
    "customers",
    "stores",
    "riders",
    "experiment_assignment",
    "cost_rider_by_hour",
    "night_store_calendar",
    "data_cleaning_audit",
)

REQUIRED_REPORTS: tuple[str, ...] = (
    "unit_economics.csv",
    "city_profitability.csv",
    "hourly_profitability.csv",
    "hour_band_profitability.csv",
    "business_answers.csv",
    "experiment_results.csv",
    "randomisation_checks.csv",
    "experiment_sensitivity.csv",
    "weekly_treatment_effect.csv",
    "customer_cohorts.csv",
    "forecast_results.csv",
    "model_comparison.csv",
    "decision_recommendations.csv",
    "data_quality_issues.csv",
    "data_cleaning_audit.csv",
)


def _db_is_valid(db_path: Path) -> bool:
    """Return True if DuckDB exists and contains all required tables with >0 orders."""
    if not db_path.exists() or db_path.stat().st_size == 0:
        return False
    try:
        con = duckdb.connect(
            str(db_path),
            read_only=True,
            config={"enable_external_access": False, "allow_community_extensions": False},
        )
        try:
            tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
            if not set(REQUIRED_TABLES).issubset(tables):
                return False
            cnt = int(con.execute("SELECT COUNT(*) FROM delivered_orders").fetchone()[0])
            return cnt > 0
        finally:
            con.close()
    except Exception:
        return False


def _reports_are_valid(reports_dir: Path) -> bool:
    """Return True if all required CSV reports exist and are non-empty."""
    for name in REQUIRED_REPORTS:
        p = reports_dir / name
        if not p.exists() or p.stat().st_size == 0:
            return False
    return True


def _provision_official_raw(raw_dir: Path) -> tuple[bool, str]:
    """Ensure official raw CSVs exist via local files, local ZIP, or authorized ZIPPTO_DATA_URL."""
    if (raw_dir / "orders.csv").exists():
        return True, "Official raw data present."

    zips = list(PROJECT_ROOT.glob(DATASET_ZIP_GLOB))
    downloaded_tmp: Path | None = None

    if not zips:
        data_url = get_config_value("ZIPPTO_DATA_URL", "")
        if data_url:
            if not (data_url.startswith("https://") or data_url.startswith("http://")):
                return False, "Invalid ZIPPTO_DATA_URL scheme; expected http(s)://."
            downloaded_tmp = raw_dir.parent / "_tmp_authorized_dataset.zip"
            try:
                urllib.request.urlretrieve(data_url, downloaded_tmp)
                zips = [downloaded_tmp]
            except Exception:
                if downloaded_tmp.exists():
                    downloaded_tmp.unlink()
                return False, "Failed to download authorized dataset from ZIPPTO_DATA_URL."

    if zips:
        tmp_extract = raw_dir.parent / "_tmp_extract"
        try:
            if tmp_extract.exists():
                shutil.rmtree(tmp_extract)
            tmp_extract.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zips[0], "r") as zf:
                zf.extractall(tmp_extract)
            if not (tmp_extract / "orders.csv").exists():
                return False, "Dataset archive does not contain orders.csv."
            for item in tmp_extract.iterdir():
                dest = raw_dir / item.name
                if item.is_file():
                    shutil.copy2(item, dest)
        finally:
            if tmp_extract.exists():
                shutil.rmtree(tmp_extract, ignore_errors=True)
            if downloaded_tmp and downloaded_tmp.exists():
                downloaded_tmp.unlink(missing_ok=True)

    if (raw_dir / "orders.csv").exists():
        return True, "Official raw data extracted."

    return (
        False,
        "Analytical database (`data/processed/zippto.duckdb`) and raw dataset (`data/raw/orders.csv`) "
        "are not present. Provide the authorized dataset in `data/raw/`, configure `ZIPPTO_DATA_URL` in "
        "Streamlit Secrets / environment variables, or set `ZIPPTO_DEMO_MODE=true` for synthetic demonstration mode.",
    )


def ensure_data_ready() -> tuple[bool, str]:
    """Thread-safe idempotent bootstrapper for Official or Synthetic Demo mode."""
    demo = is_demo_mode()
    raw_dir, processed_dir, reports_dir = get_runtime_dirs()
    db_path = processed_dir / "zippto.duckdb"

    with _INIT_LOCK:
        db_ok = _db_is_valid(db_path)
        rep_ok = _reports_are_valid(reports_dir)
        if db_ok and rep_ok:
            return True, "Synthetic demo ready." if demo else "Database and reports ready."

        raw_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        if demo:
            if not (raw_dir / "orders.csv").exists():
                from src.synthetic_demo import generate_synthetic_dataset

                generate_synthetic_dataset(output_dir=raw_dir)
        else:
            ok, msg = _provision_official_raw(raw_dir)
            if not ok:
                return False, msg

        from src.business_analysis import main as run_business
        from src.clean_data import run_cleaning_pipeline
        from src.customer_behaviour import main as run_behaviour
        from src.decision_engine import main as run_decisions
        from src.experiment import main as run_experiment
        from src.forecast import main as run_forecast
        from src.profile_data import main as run_profile
        from src.validate_data import run_validations

        if not _db_is_valid(db_path):
            run_profile(raw_dir=raw_dir, reports_dir=reports_dir)
            run_cleaning_pipeline(
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                reports_dir=reports_dir,
            )
            val_checks = run_validations(db_path=db_path)
            failed = [c for c in val_checks if not c["passed"]]
            if failed:
                if db_path.exists():
                    db_path.unlink()
                return False, f"Data validation failed during initialization: {failed[0]['check']}"

        if not (reports_dir / "data_quality_issues.csv").exists():
            run_profile(raw_dir=raw_dir, reports_dir=reports_dir)

        if not _reports_are_valid(reports_dir):
            run_business(db_path=db_path, raw_dir=raw_dir, reports_dir=reports_dir)
            run_experiment(db_path=db_path, raw_dir=raw_dir, reports_dir=reports_dir)
            run_behaviour(db_path=db_path, reports_dir=reports_dir)
            run_forecast(db_path=db_path, reports_dir=reports_dir)
            run_decisions(reports_dir=reports_dir, db_path=db_path)

        if not (_db_is_valid(db_path) and _reports_are_valid(reports_dir)):
            return False, "Initialization completed with missing tables or report artifacts."

        return True, (
            "Synthetic demonstration data initialized."
            if demo
            else "Database and analytical reports initialized."
        )
