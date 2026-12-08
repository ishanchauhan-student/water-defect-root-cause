import numpy as np
import pandas as pd
import pytest

from src.runner import run_full_pipeline
from src.threshold_tuning import metrics_at_threshold, select_threshold, sweep_thresholds
from src.ts_data_gen import SENSOR_COLS, generate_timeseries_water_logs
from src.window_features import build_rolling_window_features

CAUSES = {"filtration_clogging", "ph_drift", "contamination", "thermal_excursion"}


def test_data_generation():
    df = generate_timeseries_water_logs(1800, "5min", 1)
    assert len(df) == 1800
    assert set(SENSOR_COLS).issubset(df.columns)
    assert df["defect"].isin([0, 1]).all()
    assert 0.05 < df["defect"].mean() < 0.30
    assert set(df.loc[df.defect == 1, "root_cause"]) == CAUSES


def test_too_few_steps_rejected():
    with pytest.raises(ValueError):
        generate_timeseries_water_logs(500)


def test_window_features_have_no_future_leakage():
    df = generate_timeseries_water_logs(1800, "5min", 2)
    a, cols = build_rolling_window_features(df, windows=(6, 18))
    df2 = df.copy()
    df2.loc[df2.index[-50:], SENSOR_COLS] = 999.0  # corrupt the future only
    b, _ = build_rolling_window_features(df2, windows=(6, 18))
    pd.testing.assert_frame_equal(a.iloc[:-50][cols], b.iloc[:-50][cols])


def test_threshold_selection():
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0.0, 0.4, 90), np.linspace(0.6, 0.95, 10)])
    sweep = sweep_thresholds(y, p)
    thr = select_threshold(sweep)
    assert 0.1 <= thr <= 0.9
    assert metrics_at_threshold(y, p, thr)["f1"] > 0.9
    thr_r = select_threshold(sweep, min_recall=0.9)
    assert metrics_at_threshold(y, p, thr_r)["recall"] >= 0.9


def test_end_to_end():
    R = run_full_pipeline(n_steps=2400, seed=42, windows=(6, 18),
                          n_components=10, n_splits=3, test_size=0.25)
    assert R["best_mode"] in {"none", "select_k", "pca"}
    assert 0.0 <= R["best_thr"] <= 1.0
    assert len(R["train_df"]) + len(R["test_df"]) == len(R["win_df"])
    assert R["train_df"]["timestamp"].max() < R["test_df"]["timestamp"].min()  # chronological
    assert {"precision", "recall", "f1"} <= set(R["holdout"].columns)
    assert not R["explanations"].empty
