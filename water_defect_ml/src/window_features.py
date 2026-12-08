"""Module 2: leakage-safe trailing rolling-window features."""
import pandas as pd

from src.ts_data_gen import SENSOR_COLS


def build_rolling_window_features(
    df: pd.DataFrame,
    windows: tuple = (6, 18),
    lag_steps: int = 1,
    sensor_cols: list = None,
) -> tuple:
    """Compute trailing rolling statistics and lag deltas per contiguous line run.

    Windows only look backward (up to and including time t). Rolling state is reset
    whenever the operating line changes, so a window never spans two different
    non-adjacent runs of the same line_id.
    """
    sensor_cols = list(sensor_cols) if sensor_cols is not None else SENSOR_COLS
    ordered = df.sort_values("timestamp").reset_index(drop=True).copy()

    # Contiguous run id: increments each time line_id changes
    run_id = (ordered["line_id"] != ordered["line_id"].shift()).cumsum()
    grouped = ordered.groupby(run_id, sort=False)

    new_cols = {}
    for col in sensor_cols:
        s_group = grouped[col]
        new_cols[f"{col}_lag{lag_steps}_diff"] = s_group.diff(lag_steps)

        for w in windows:
            rolled = s_group.rolling(window=w, min_periods=1)
            r_mean = rolled.mean().reset_index(level=0, drop=True).sort_index()
            r_std = rolled.std().reset_index(level=0, drop=True).sort_index().fillna(0.0)
            r_min = rolled.min().reset_index(level=0, drop=True).sort_index()
            r_max = rolled.max().reset_index(level=0, drop=True).sort_index()

            new_cols[f"{col}_roll{w}_mean"] = r_mean
            new_cols[f"{col}_roll{w}_std"] = r_std
            new_cols[f"{col}_roll{w}_min"] = r_min
            new_cols[f"{col}_roll{w}_max"] = r_max
            new_cols[f"{col}_roll{w}_delta"] = ordered[col] - r_mean

    feat_df = pd.concat([ordered, pd.DataFrame(new_cols, index=ordered.index)], axis=1)
    return feat_df, list(new_cols.keys())
