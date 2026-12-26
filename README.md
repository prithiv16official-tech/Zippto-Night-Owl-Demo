# Zippto Night Owl Intelligence

A business intelligence application developed for AccioJob India AI Open Round 2. It evaluates an overnight delivery service and a randomized free-delivery experiment using DuckDB, Python and a nine-page Streamlit dashboard.

> **Data boundary:** The public demonstration uses generated synthetic data only. It is not the competition dataset and its statistics are not official competition results. Keep the actual dataset, database, report outputs and audit records private; the earlier public release included some official report contents, and historical exposure handling remains pending. Use official mode only with independently authorized data access. No official results or cost-sheet values are reproduced in this README.

## What it does

- Audited ETL: normalizes timestamps, city spellings, test and duplicate records and linked refunds.
- Twelve business-question SQL templates under sql/business_questions/, with explicit scope and reproducible methodology.
- Unit economics: evaluates revenue, refunds, discounts, rider and packaging costs and store-night fixed expenses, including zero-order store-nights.
- Experiment analysis: intention-to-treat with all assigned users; randomization and baseline checks, Welch's t-tests, proportion tests and user-clustered bootstrap confidence intervals.
- Customer behavior: retention, repeat purchase, cohort comparison and possible daytime spillover.
- Forecasting: chronological rolling-origin backtesting of Naive, Seasonal Naive, Holt-Winters and SARIMA models; four-week forecast with uncertainty, explicitly distinguishing heuristic aggregate bounds.
- Decision center: explainable recommendations and a what-if simulator.
- Ask the Data: deterministic natural-language routing to reviewed aggregate SQL and forecast templates. Unsupported requests decline rather than invent results.
- Reports: local data-pipeline outputs; the complete official PDF report builder and grading tests are kept in the separate authorized private project.

## Architecture

The application entry point is app.py. Nine Streamlit pages are in pages/; analytical pipelines, configuration, bootstrap and security checks are in src/; reviewed SQL is in sql/; synthetic deployment tests are in tests/.

Python, DuckDB, Pandas, NumPy, SciPy, Statsmodels, Streamlit, Plotly, SQLGlot, ReportLab and Pytest are used. Dependencies with supported bounds are in requirements.txt. Use Python 3.12 for Streamlit hosting; re-run tests in the actual deployment environment.

## Run the synthetic demonstration (no competition dataset or API key)

From a clean copy of this source tree, on Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    $env:ZIPPTO_DEMO_MODE="true"
    $env:ZIPPTO_ALLOW_SYNTHETIC_GEMINI="false"
    python -m streamlit run app.py

Linux/macOS equivalent:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    export ZIPPTO_DEMO_MODE=true
    export ZIPPTO_ALLOW_SYNTHETIC_GEMINI=false
    python -m streamlit run app.py

The bootstrap generates synthetic fixtures and builds a local synthetic database and reports in data/demo_raw/, data/demo_processed/, and reports/demo/. The app displays a persistent synthetic demonstration warning. No private data files need to be copied into a synthetic deployment.

## Authorized official dataset mode (private full project only)

This deploy-only source distribution intentionally omits the official PDF generator and official-data grading tests because those files contain dataset-derived competition results. The full private project retains them along with the official inputs and outputs. Official and synthetic modes use separate paths. The default official mode never silently falls back to synthetic data. Obtain the provided competition dataset directly from the authorized organizer portal; do not redistribute it from this repository. Place the authorized extracted files in data/raw/ locally, or use the authorized dataset archive locally. Set ZIPPTO_DEMO_MODE=false before running locally.

    python -m src.profile_data
    python -m src.clean_data
    python -m src.validate_data
    python -m src.business_analysis
    python -m src.experiment
    python -m src.customer_behaviour
    python -m src.forecast
    python -m src.decision_engine
    # In the full authorized private project only: python -m src.build_reports
    python -m streamlit run app.py

Official database and generated reports remain under data/processed/ and reports/; they are excluded from the public release candidate. The official final report and CFO memorandum are not part of the public code-only distribution. Share them with judges only through an approved route.

## AI and data access

The deterministic assistant does not send data to external AI providers and works without an API key.

- External Gemini reasoning is disabled by default, and is hard-disabled for official data while organizer authorization remains pending.
- For an expressly authorized synthetic-only test, use ZIPPTO_DEMO_MODE=true and ZIPPTO_ALLOW_SYNTHETIC_GEMINI=true. Supply a session-only key or a private local environment value. Never use a shared server key in the public demonstration.
- The .env.example file contains placeholders only. Never add .env, Streamlit secrets, credentials or dataset URLs to Git.
- SQL is restricted to the reviewed aggregate query interface; unsupported, row-level or unsafe requests are rejected.

## Testing

Run the included synthetic deployment/bootstrap and dashboard smoke tests from this data-free candidate:

    python -m pytest tests/test_deployment.py tests/test_phase10_dashboard.py -q

The remaining official-data regression modules are intentionally omitted from this deploy-only candidate and retained in the full local project. They require an authorized local dataset. A synthetic-only test run is not a substitute for checking the official analytics. See the latest actual test results in the private audit rather than treating old counts as current verification.

## Deployment and submission status

For a synthetic-only Streamlit Community Cloud deployment of a newly reviewed sanitized source tree, the entry point is app.py; configure ZIPPTO_DEMO_MODE=true and leave ZIPPTO_ALLOW_SYNTHETIC_GEMINI=false. Do not include actual dataset files, derived official reports, private audit notes, credentials or a real database.

A synthetic dashboard demonstrates the workflow only; the organizer has not confirmed that it satisfies the official live-dashboard requirement. Public hosting of the official dataset or official aggregates and external-AI processing of competition data await explicit organizer approval. Do not present demonstration results as official competition evidence.

The existing repository history has been flagged for a separate owner-authorized privacy cleanup; adding ignore rules does not remove files already tracked or previously published. Do not push this working tree as a shortcut. Release only a separately reviewed code-only candidate after resolving the historical exposure with the owner.
