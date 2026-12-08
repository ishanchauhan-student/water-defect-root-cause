# Water Manufacturing Defect Root-Cause Detection

Time-series sensor logs -> rolling-window features -> dimensionality reduction (none / SelectKBest / PCA)
-> Stage A defect detection -> leakage-safe threshold tuning -> Stage B root-cause classification -> SHAP explanations.
Everything runs as plain Python scripts plus a Streamlit dashboard (no Jupyter, no database).

## Windows (easiest)
1. Install Python 3.12 from python.org (tick "Add to PATH").
2. Double-click `setup.bat` (creates `.venv`, installs packages, runs a self-check).
3. Double-click `run_tests.bat`, `run_cli.bat`, or `run_dashboard.bat`.

PowerShell users can run the same files, e.g. `.\setup.bat`, `.\run_dashboard.bat`.

## Manual (any OS)
    python -m venv .venv
    .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python doctor.py                # diagnoses setup problems
    python -m pytest -v             # tests
    python run_ts_pipeline.py       # CLI; writes CSVs to outputs/
    python run_ts_pipeline.py --min-recall 0.9 --windows 6 18 36 --test-size 0.4
    python -m streamlit run dashboard.py   # http://localhost:8501

Run everything from this folder (the one containing `src/`).

## Layout
    dashboard.py          Streamlit dashboard (5 tabs)
    run_ts_pipeline.py    CLI entry point
    doctor.py             setup self-check
    src/ts_data_gen.py    synthetic sensor logs, 16 fault episodes over 4 root causes
    src/window_features.py trailing rolling mean/std/min/max/delta + lag diff (no future leakage)
    src/pipeline.py       preprocessing, dimensionality reduction, LightGBM models
    src/evaluate.py       TimeSeriesSplit CV
    src/threshold_tuning.py out-of-fold threshold sweep and selection
    src/explain.py        SHAP drivers + healthy z-score shifts
    src/runner.py         shared end-to-end run used by the dashboard
    tests/                pytest suite

## Notes
- The split is chronological: the holdout is always the future, and the threshold is chosen on train only.
- If the holdout is easy, default 0.50 and tuned rows can match; raise "Holdout share" in the dashboard.
- First dashboard run takes 1-3 minutes (results are cached afterwards). More windows = slower.
