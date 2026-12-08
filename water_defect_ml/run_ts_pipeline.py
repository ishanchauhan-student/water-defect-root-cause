"""CLI entry point: raw vs rolling-window features, CV, threshold tuning, holdout, SHAP."""
import argparse
import os
import warnings

import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from src.evaluate import evaluate_timeseries_cv
from src.explain import explain_defective_samples
from src.pipeline import (
    DEFAULT_CATEGORICAL_COLS,
    build_defect_detector,
    build_root_cause_classifier,
)
from src.threshold_tuning import metrics_at_threshold, tune_threshold
from src.ts_data_gen import SENSOR_COLS, generate_timeseries_water_logs
from src.window_features import build_rolling_window_features

warnings.filterwarnings("ignore", category=UserWarning)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Water defect root-cause time-series pipeline")
    p.add_argument("--n-steps", type=int, default=3600)
    p.add_argument("--freq", default="5min")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--windows", type=int, nargs="+", default=[6, 18])
    p.add_argument("--n-components", type=int, default=20)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--min-recall", type=float, default=None,
                   help="Optional recall floor for threshold selection (e.g. 0.9)")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--out-dir", default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", None)

    raw_df = generate_timeseries_water_logs(args.n_steps, args.freq, args.seed)
    win_df, engineered_cols = build_rolling_window_features(
        raw_df, windows=tuple(args.windows), lag_steps=1
    )
    all_num_cols = SENSOR_COLS + engineered_cols
    raw_df.to_csv(os.path.join(args.out_dir, "sensor_logs.csv"), index=False)
    print(f"Rows: {len(win_df)} | defect rate: {win_df['defect'].mean():.3f} | "
          f"raw features: {len(SENSOR_COLS)} | window features: {len(all_num_cols)}")

    # Chronological split FIRST: all tuning below touches train only
    train_df, test_df = train_test_split(win_df, test_size=args.test_size, shuffle=False)
    features = all_num_cols + DEFAULT_CATEGORICAL_COLS

    print("\n=== 1. TimeSeriesSplit CV (train period): Raw Sensors vs. Rolling Windows ===")
    raw_cv = evaluate_timeseries_cv(train_df, SENSOR_COLS, modes=("none",),
                                    n_splits=args.n_splits, random_state=args.seed)
    raw_cv.insert(0, "feature_set", "raw_sensors")
    win_cv = evaluate_timeseries_cv(train_df, all_num_cols, modes=("none", "select_k", "pca"),
                                    n_components=args.n_components, n_splits=args.n_splits,
                                    random_state=args.seed)
    win_cv.insert(0, "feature_set", "rolling_windows")
    comparison = pd.concat([raw_cv, win_cv], ignore_index=True)
    print(comparison.to_string(index=False))
    comparison.to_csv(os.path.join(args.out_dir, "cv_comparison.csv"), index=False)

    valid = win_cv.dropna(subset=["f1_mean"])
    if valid.empty:
        raise RuntimeError("CV produced no valid folds; increase --n-steps.")
    best_mode = str(valid.sort_values("f1_mean", ascending=False).iloc[0]["dim_mode"])
    print(f"\nBest rolling-window dimensionality mode: {best_mode}")

    print("\n=== 2. Threshold Tuning (out-of-fold, train period only) ===")
    best_thr, sweep, _ = tune_threshold(
        train_df, all_num_cols, dim_mode=best_mode, n_components=args.n_components,
        n_splits=args.n_splits, min_recall=args.min_recall, random_state=args.seed,
    )
    print(sweep.to_string(index=False))
    print(f"\nSelected threshold: {best_thr:.2f}")
    sweep.to_csv(os.path.join(args.out_dir, "threshold_sweep.csv"), index=False)

    defect_model = build_defect_detector(
        all_num_cols, DEFAULT_CATEGORICAL_COLS, dim_mode=best_mode,
        n_components=args.n_components, random_state=args.seed,
    )
    defect_model.fit(train_df[features], train_df["defect"])
    test_probs = defect_model.predict_proba(test_df[features])[:, 1]

    print("\n=== 3. Holdout Future Windows (Stage A): default 0.50 vs tuned threshold ===")
    rows = [dict(setting="default_0.50", **metrics_at_threshold(test_df["defect"], test_probs, 0.5)),
            dict(setting="tuned", **metrics_at_threshold(test_df["defect"], test_probs, best_thr))]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"ROC-AUC: {roc_auc_score(test_df['defect'], test_probs):.4f}")

    train_defects = train_df[train_df["defect"] == 1]
    cause_model = build_root_cause_classifier(all_num_cols, DEFAULT_CATEGORICAL_COLS,
                                              random_state=args.seed)
    cause_model.fit(train_defects[features], train_defects["root_cause"])

    test_defects = test_df[test_df["defect"] == 1]
    if not test_defects.empty:
        print("\n=== 4. Holdout Future Windows (Stage B: Root Cause, on true defects) ===")
        print(classification_report(test_defects["root_cause"],
                                    cause_model.predict(test_defects[features]),
                                    zero_division=0))

    print("=== 5. SHAP Root-Cause Explanations on Flagged Future Windows ===")
    flagged = test_df[test_probs >= best_thr]
    flagged = flagged.iloc[:: max(1, len(flagged) // 8)].head(8)  # spread across episodes
    explanations = explain_defective_samples(cause_model, train_df, flagged,
                                             numeric_cols=all_num_cols, top_k=args.top_k)
    if explanations.empty:
        print("No windows flagged.")
    else:
        print(explanations.to_string(index=False))
        explanations.to_csv(os.path.join(args.out_dir, "shap_explanations.csv"), index=False)
    print(f"\nArtifacts saved to ./{args.out_dir}/")


if __name__ == "__main__":
    main()
