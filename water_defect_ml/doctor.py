"""Self-check: run `python doctor.py` to find out exactly what is wrong with your setup."""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ok_all = True


def check(label, ok, fix=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"\n       -> {fix}" if not ok and fix else ""))


print(f"Python {sys.version.split()[0]} at {sys.executable}\n")
check("Python 3.10 - 3.12 recommended", (3, 10) <= sys.version_info[:2] <= (3, 12),
      "3.13+ can fail to install shap/lightgbm; install Python 3.12 and rerun setup.bat")

for f in ["dashboard.py", "run_ts_pipeline.py", "requirements.txt",
          "src/__init__.py", "src/pipeline.py", "src/explain.py", "src/runner.py",
          "src/ts_data_gen.py", "src/evaluate.py", "src/threshold_tuning.py",
          "src/window_features.py"]:
    check(f"file {f}", os.path.exists(os.path.join(ROOT, f)), "file is missing or in the wrong folder")

for m in ["numpy", "pandas", "sklearn", "lightgbm", "shap", "streamlit", "plotly"]:
    try:
        mod = importlib.import_module(m)
        check(f"import {m} ({getattr(mod, '__version__', '?')})", True)
    except Exception as exc:
        check(f"import {m}", False, f"{type(exc).__name__}: {exc}  | run: pip install -r requirements.txt")

if ok_all:
    sys.path.insert(0, ROOT)
    try:
        from src.ts_data_gen import generate_timeseries_water_logs
        from src.window_features import build_rolling_window_features
        df = generate_timeseries_water_logs(1200)
        feats, cols = build_rolling_window_features(df)
        check(f"smoke test: {len(df)} rows -> {len(cols)} window features", True)
    except Exception as exc:
        check("smoke test", False, f"{type(exc).__name__}: {exc}")

print("\nEVERYTHING OK - run run_cli.bat or run_dashboard.bat" if ok_all else "\nFix the FAIL lines above, then run doctor.py again.")
sys.exit(0 if ok_all else 1)
