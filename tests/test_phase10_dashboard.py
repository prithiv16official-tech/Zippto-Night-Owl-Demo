
"""Phase 10: real rendered dashboard regressions and synthetic-mode exports."""
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src import bootstrap, config, dashboard_utils as du


def test_kpi_markup_keeps_numeric_values_intact_and_escapes_text():
    html = du.kpi_card_html("<script>invalid</script>", "₹565.54")
    assert 'class="kpi-value numeric">₹565.54<' in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert 'class="kpi-delta ' in html


def test_demo_csv_export_labels_provenance(monkeypatch):
    monkeypatch.setenv("ZIPPTO_DEMO_MODE", "true")
    seen = {}
    monkeypatch.setattr(du.st, "download_button", lambda **kw: seen.update(kw))
    original = pd.DataFrame({"orders": [3]})
    du.render_csv_download(original, "test.csv")
    assert seen["file_name"] == "demo_test.csv"
    assert seen["label"].endswith("(Synthetic Demo)")
    assert "SYNTHETIC_DEMO_NOT_COMPETITION_RESULTS" in seen["data"].decode()
    assert list(original.columns) == ["orders"]


def test_render_real_demo_pages_and_active_mode_baselines(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ZIPPTO_DEMO_MODE", "true")
    monkeypatch.setattr(config, "DEMO_RAW_DIR", tmp_path / "demo_raw")
    monkeypatch.setattr(config, "DEMO_PROCESSED_DIR", tmp_path / "demo_proc")
    monkeypatch.setattr(config, "DEMO_REPORTS_DIR", tmp_path / "demo_reports")
    ok, msg = bootstrap.ensure_data_ready()
    assert ok, msg
    reports = config.DEMO_REPORTS_DIR
    for p in sorted((config.PROJECT_ROOT / "pages").glob("[1-9]*.py")):
        app = AppTest.from_file(str(p), default_timeout=60).run()
        assert len(app.exception) == 0, (p.name, [e.message for e in app.exception])
        assert len(app.error) == 0, (p.name, [e.value for e in app.error])
        markdown = " ".join(x.value for x in app.markdown)
        if p.name.startswith("3"):
            sr = pd.read_csv(reports / "randomisation_checks.csv").iloc[0]
            n = int(sr.free_delivery_value + sr.control_value)
            assert f"{n:,}" in markdown
        if p.name.startswith("6"):
            assert "Synthetic Demo Output" in app.title[0].value
        if p.name.startswith("7"):
            night = pd.read_csv(reports / "unit_economics.csv").query("is_night == True").iloc[0]
            expected = float(night.orders) / float(night.store_nights)
            assert app.slider[0].label == "Night Orders / Store-Night"
            assert float(app.slider[0].value) == pytest.approx(expected, abs=0.011)
            disc = 100 * float(night.discounts_inr) / float(night.gross_gmv_inr)
            assert f"{disc:.2f}% of GMV" in app.caption[-1].value
            assert any("Synthetic Demo Baseline" in item.value for item in app.info)
        if p.name.startswith("1"):
            app.radio[0].set_value("Night (00:00-03:59)").run()
            assert not app.exception
            assert "vs Day <strong>N/A" in " ".join(m.value for m in app.markdown)

        if p.name.startswith("9"):
            assert "synthetic demonstration data" in app.caption[0].value
            assert not any("Gemini API key" in x.label for x in app.text_input)
            next(x for x in app.button if x.label == "Which city has the worst night profitability?").click().run()
            assert len(app.exception) == 0, [e.message for e in app.exception]
            assert len(app.error) == 0, [e.value for e in app.error]
            assert any("Synthetic demonstration, not actual results" in x.value for x in app.caption)
            assert any("Executed SQL Query" == x.label for x in app.expander)
