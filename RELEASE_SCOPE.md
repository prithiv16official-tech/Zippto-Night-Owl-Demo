# Deploy-only candidate (review copy; not public-cleared)

This source-only distribution demonstrates the synthetic workflow. It is not an official-data submission or permission to redistribute competition data.

Included: application pages, reviewed SQL, the runtime Python modules, dependencies and settings templates, and the synthetic deployment/bootstrap and dashboard smoke tests. Data and reports are generated at runtime exclusively in the selected mode.

Not included: the original competition inputs, any generated datasets or reports, private audit notes, local credentials, virtual environment, Git history, src/build_reports.py (official-only result narrative/PDF generator), or the other official regression test modules. The complete private project retains those files for authorized judging and local regression verification.

For synthetic testing set ZIPPTO_DEMO_MODE=true and ZIPPTO_ALLOW_SYNTHETIC_GEMINI=false. Do not add an external AI credential or official data. Use the README synthetic startup instructions and python -m pytest tests/test_deployment.py tests/test_phase10_dashboard.py -q.

Public deployment and submission remain conditional on the organizer confirming the acceptable data-hosting and judging mode, and owner-directed handling of historical public exposure. Do not push this review copy or deploy until authorized separately.
