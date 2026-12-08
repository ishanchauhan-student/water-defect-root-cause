"""Shared end-to-end runner used by the dashboard (CLI keeps its own printing flow)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.evaluate import evaluate_timeseries_cv
from src.explain import explain_defective_samples, global_shap_importance
from src.pipeline import (
    DEFAULT_CATEGORICAL_COLS, build_defect_detector, build_root_cause_classifier,
)
from src.threshold_tuning import metrics_at_threshold, tune_threshold
from src.ts_data_gen import SENSOR_COLS, generate_timeseries_water_logs
from src.window_features import build_rolling_window_features


def run_full_pipeline(
    n_steps: int = 3600,
    seed: int = 42,
    windows: tuple = (6, 18),
    n_components: int = 20,
    n_splits: int = 5,
    test_size: float = 0.25,
    min_recall: float = None,
    top_k: int = 3,
    n_explain: int = 10,
    freq: str = "5min",
) -> dict:
    raw_df = generate_timeseries_water_logs(n_steps, freq, seed)
    win_df, engineered_cols = build_rolling_window_features(raw_df, windows=tuple(windows), lag_steps=1)
    all_num = SENSOR_COLS + engineered_cols
    features = all_num + DEFAULT_CATEGORICAL_COLS

    # Chronological split first; everything below tunes on train only
    train_df, test_df = train_test_split(win_df, test_size=test_size, shuffle=False)

    raw_cv = evaluate_timeseries_cv(train_df, SENSOR_COLS, modes=("none",),
                                    n_splits=n_splits, random_state=seed)
    raw_cv.insert(0, "feature_set", "raw_sensors")
    win_cv = evaluate_timeseries_cv(train_df, all_num, modes=("none", "select_k", "pca"),
                                    n_components=n_components, n_splits=n_splits, random_state=seed)
    win_cv.insert(0, "feature_set", "rolling_windows")
    comparison = pd.concat([raw_cv, win_cv], ignore_index=True)

    valid = win_cv.dropna(subset=["f1_mean"])
    if valid.empty:
        raise RuntimeError("Cross-validation produced no valid folds. Increase the number of time steps.")
    best_mode = str(valid.sort_values("f1_mean", ascending=False).iloc[0]["dim_mode"])

    best_thr, sweep, _ = tune_threshold(
        train_df, all_num, dim_mode=best_mode, n_components=n_components,
        n_splits=n_splits, min_recall=min_recall, random_state=seed,
    )

    defect_model = build_defect_detector(all_num, DEFAULT_CATEGORICAL_COLS, dim_mode=best_mode,
                                         n_components=n_components, random_state=seed)
    defect_model.fit(train_df[features], train_df["defect"])
    test_probs = defect_model.predict_proba(test_df[features])[:, 1]
    y_test = test_df["defect"].to_numpy()

    holdout = pd.DataFrame([
        dict(setting="default 0.50", **metrics_at_threshold(y_test, test_probs, 0.5)),
        dict(setting="tuned", **metrics_at_threshold(y_test, test_probs, best_thr)),
    ])
    auc = float(roc_auc_score(y_test, test_probs)) if len(np.unique(y_test)) > 1 else float("nan")
    test_preds = (test_probs >= best_thr).astype(int)
    cm_defect = confusion_matrix(y_test, test_preds, labels=[0, 1])

    # Stage B
    train_defects = train_df[train_df["defect"] == 1]
    cause_model = build_root_cause_classifier(all_num, DEFAULT_CATEGORICAL_COLS, random_state=seed)
    cause_model.fit(train_defects[features], train_defects["root_cause"])

    test_defects = test_df[test_df["defect"] == 1]
    cause_report, cm_cause, cause_labels = None, None, []
    if not test_defects.empty:
        cp = cause_model.predict(test_defects[features])
        rep = classification_report(test_defects["root_cause"], cp, zero_division=0, output_dict=True)
        cause_report = pd.DataFrame(rep).T.round(3)
        cause_labels = sorted(set(test_defects["root_cause"]) | set(cp))
        cm_cause = confusion_matrix(test_defects["root_cause"], cp, labels=cause_labels)

    # SHAP
    flagged = test_df[test_preds == 1]
    if len(flagged):
        flagged = flagged.iloc[:: max(1, len(flagged) // n_explain)].head(n_explain)
    explanations = explain_defective_samples(cause_model, train_df, flagged,
                                             numeric_cols=all_num, top_k=top_k)
    global_imp = global_shap_importance(
        cause_model, test_defects[features] if not test_defects.empty else test_defects, top_n=15)

    test_view = test_df[["timestamp", "defect", "root_cause"]].copy()
    test_view["prob"] = test_probs
    test_view["pred"] = test_preds

    return dict(
        raw_df=raw_df, win_df=win_df, train_df=train_df, test_df=test_df,
        n_raw_features=len(SENSOR_COLS), n_window_features=len(all_num),
        comparison=comparison, best_mode=best_mode, sweep=sweep, best_thr=best_thr,
        holdout=holdout, auc=auc, cm_defect=cm_defect,
        cause_report=cause_report, cm_cause=cm_cause, cause_labels=cause_labels,
        explanations=explanations, global_imp=global_imp, test_view=test_view,
    )
