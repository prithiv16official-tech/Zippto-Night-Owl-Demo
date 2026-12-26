"""Automated Pytest suite for Phase 9.3 dual-mode deployment, bootstrap, and resilience."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd
import pytest

from src import bootstrap, config
from src.dashboard_utils import load_report_csv
from src.synthetic_demo import generate_synthetic_dataset
from src.validate_data import run_validations


def test_missing_secrets_handled_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZIPPTO_DATA_URL", raising=False)
    monkeypatch.delenv("ZIPPTO_DEMO_MODE", raising=False)
    assert config.get_config_value("NONEXISTENT_KEY_XYZ", "fallback") == "fallback"
    assert not config.is_demo_mode()


def test_official_mode_does_not_fallback_to_synthetic_when_data_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    monkeypatch.setenv("ZIPPTO_DEMO_MODE", "false")
    monkeypatch.delenv("ZIPPTO_DATA_URL", raising=False)
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(bootstrap, "get_runtime_dirs", lambda: (raw_dir, proc_dir, rep_dir))

    ok, msg = bootstrap.ensure_data_ready()
    assert not ok
    assert "not present" in msg
    assert not (proc_dir / "zippto.duckdb").exists()


def test_synthetic_demo_mode_isolated_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo_raw = tmp_path / "demo_raw"
    demo_proc = tmp_path / "demo_processed"
    demo_rep = tmp_path / "demo_reports"

    monkeypatch.setenv("ZIPPTO_DEMO_MODE", "true")
    monkeypatch.setattr(bootstrap, "get_runtime_dirs", lambda: (demo_raw, demo_proc, demo_rep))

    ok, msg = bootstrap.ensure_data_ready()
    assert ok, msg
    db_path = demo_proc / "zippto.duckdb"
    assert bootstrap._db_is_valid(db_path)
    assert bootstrap._reports_are_valid(demo_rep)

    # Verify all 18 DuckDB validations pass on synthetic demo data
    checks = run_validations(db_path=db_path)
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]

    # Verify synthetic IDs are isolated and never copy official competition IDs
    raw_orders = pd.read_csv(demo_raw / "orders.csv")
    assert raw_orders["order_id"].astype(str).str.startswith("DEMO_").all()
    assert raw_orders["customer_id"].astype(str).str.startswith("DEMO_").all()


def test_bootstrap_regenerates_missing_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo_raw = tmp_path / "demo_raw"
    demo_proc = tmp_path / "demo_processed"
    demo_rep = tmp_path / "demo_reports"
    generate_synthetic_dataset(output_dir=demo_raw)

    monkeypatch.setenv("ZIPPTO_DEMO_MODE", "true")
    monkeypatch.setattr(bootstrap, "get_runtime_dirs", lambda: (demo_raw, demo_proc, demo_rep))

    ok, _ = bootstrap.ensure_data_ready()
    assert ok
    # Delete a required report and verify bootstrap regenerates it cleanly
    target_csv = demo_rep / "experiment_results.csv"
    target_csv.unlink()
    assert not bootstrap._reports_are_valid(demo_rep)

    ok2, _ = bootstrap.ensure_data_ready()
    assert ok2
    assert target_csv.exists() and target_csv.stat().st_size > 0


def test_missing_report_csv_returns_empty_dataframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.dashboard_utils.get_runtime_dirs", lambda: (tmp_path, tmp_path, tmp_path))
    df = load_report_csv("does_not_exist_xyz.csv")
    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_deployment_modules_compile_cleanly() -> None:
    for rel in ["src/bootstrap.py", "src/synthetic_demo.py", "src/config.py", "app.py"]:
        py_compile.compile(str(config.PROJECT_ROOT / rel), doraise=True)
