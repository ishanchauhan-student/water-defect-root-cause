"""Module 1: ordered time-series sensor logs with contiguous fault episodes."""
import numpy as np
import pandas as pd

SENSOR_COLS = [
    "flow_rate",
    "flow_rate_backup",
    "inlet_pressure",
    "outlet_pressure",
    "pressure_diff",
    "temperature",
    "ph",
    "conductivity",
    "conductivity_raw",
    "turbidity",
    "dosing_ppm",
    "dissolved_o2",
]

_CAUSES = ["filtration_clogging", "ph_drift", "contamination", "thermal_excursion"]

# (start, end_exclusive, cause): 16 episodes cycling through all 4 causes, so even early
# time-ordered CV folds and the future holdout see a mix of fault types.
# Scaled to n_steps when n_steps != 3600.
_BASE_EPISODES = [
    (150 + i * 210, 150 + i * 210 + 30 + (i * 7) % 11, _CAUSES[i % 4])
    for i in range(16)
]


def generate_timeseries_water_logs(
    n_steps: int = 3600,
    freq: str = "5min",
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate ordered time-series water telemetry with contiguous defect episodes."""
    if n_steps < 1200:
        raise ValueError("n_steps must be >= 1200 so every fault type can appear.")
    rng = np.random.default_rng(random_state)
    idx = np.arange(n_steps)
    timestamps = pd.date_range(start="2026-01-01 00:00:00", periods=n_steps, freq=freq)

    # Slow operating regimes across time (a new line every 600 steps)
    line_choices = np.array(["LINE_A", "LINE_B", "LINE_C"])
    line_id = line_choices[(idx // 600) % len(line_choices)]
    batch_id = np.array([f"B{b:04d}" for b in idx // 48])  # ~4h batches at 5min

    hour_of_day = timestamps.hour.to_numpy()
    shift = np.where(
        (hour_of_day >= 6) & (hour_of_day < 14),
        "MORNING",
        np.where((hour_of_day >= 14) & (hour_of_day < 22), "EVENING", "NIGHT"),
    )

    # Filter age resets every 900 steps
    filter_age_hr = ((idx % 900) * 0.25) + 5.0

    diurnal = np.sin(2.0 * np.pi * idx / 288.0)
    flow_rate = 120.0 - 0.025 * (filter_age_hr - 100.0) + 3.0 * diurnal + rng.normal(0.0, 4.5, n_steps)
    inlet_pressure = 4.2 + 0.0018 * filter_age_hr + 0.08 * diurnal + rng.normal(0.0, 0.15, n_steps)
    outlet_pressure = inlet_pressure - (0.45 + rng.normal(0.0, 0.04, n_steps))
    temperature = 24.0 + 1.8 * diurnal + rng.normal(0.0, 0.8, n_steps)
    ph = 7.2 + 0.05 * diurnal + rng.normal(0.0, 0.10, n_steps)
    conductivity = 450.0 + 12.0 * diurnal + rng.normal(0.0, 20.0, n_steps)
    turbidity = 0.8 + 0.08 * np.maximum(0.0, diurnal) + rng.normal(0.0, 0.12, n_steps)
    dosing_ppm = 2.5 + rng.normal(0.0, 0.12, n_steps)
    dissolved_o2 = 8.1 - 0.04 * (temperature - 24.0) + rng.normal(0.0, 0.25, n_steps)

    # Collinear / redundant sensors
    flow_rate_backup = 0.98 * flow_rate + rng.normal(0.0, 1.2, n_steps)
    pressure_diff = inlet_pressure - outlet_pressure
    conductivity_raw = 1.04 * conductivity + rng.normal(0.0, 6.0, n_steps)

    defect_flag = np.zeros(n_steps, dtype=int)
    root_cause = np.array(["none"] * n_steps, dtype=object)

    scale = n_steps / 3600.0
    for start, end, cause in _BASE_EPISODES:
        start, end = int(start * scale), min(int(end * scale), n_steps)
        length = end - start
        if length <= 0:
            continue
        defect_flag[start:end] = 1
        root_cause[start:end] = cause

        if cause == "filtration_clogging":
            ramp = np.linspace(0.4, 1.0, length)
            outlet_pressure[start:end] -= ramp * rng.uniform(0.6, 0.95)
            flow_rate[start:end] -= ramp * rng.uniform(18.0, 30.0)
            pressure_diff[start:end] = inlet_pressure[start:end] - outlet_pressure[start:end]
            flow_rate_backup[start:end] = 0.98 * flow_rate[start:end] + rng.normal(0.0, 1.2, length)
        elif cause == "ph_drift":
            direction = rng.choice([-1.0, 1.0])
            ph[start:end] += direction * rng.uniform(0.65, 1.05)
            dosing_ppm[start:end] += rng.uniform(0.5, 1.1)
        elif cause == "contamination":
            turbidity[start:end] += rng.uniform(1.8, 3.4)
            conductivity[start:end] += rng.uniform(110.0, 200.0)
            conductivity_raw[start:end] = 1.04 * conductivity[start:end] + rng.normal(0.0, 6.0, length)
        elif cause == "thermal_excursion":
            temperature[start:end] += rng.uniform(7.5, 13.5)
            dissolved_o2[start:end] -= rng.uniform(1.2, 2.0)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "batch_id": batch_id,
        "line_id": line_id,
        "shift": shift,
        "filter_age_hr": filter_age_hr,
        "flow_rate": flow_rate,
        "flow_rate_backup": flow_rate_backup,
        "inlet_pressure": inlet_pressure,
        "outlet_pressure": outlet_pressure,
        "pressure_diff": pressure_diff,
        "temperature": temperature,
        "ph": ph,
        "conductivity": conductivity,
        "conductivity_raw": conductivity_raw,
        "turbidity": turbidity,
        "dosing_ppm": dosing_ppm,
        "dissolved_o2": dissolved_o2,
        "defect": defect_flag,
        "root_cause": root_cause,
    })

    # Occasional sensor dropouts and spikes
    for col in ["turbidity", "ph", "temperature", "flow_rate"]:
        miss_idx = rng.choice(n_steps, size=35, replace=False)
        df.loc[miss_idx, col] = np.nan

    spike_idx = rng.choice(n_steps, size=12, replace=False)
    df.loc[spike_idx, "conductivity"] *= 3.2
    df.loc[spike_idx, "conductivity_raw"] = df.loc[spike_idx, "conductivity"] * 1.04

    return df
