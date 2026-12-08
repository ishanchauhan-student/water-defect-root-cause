"""Module 4: time-ordered cross-validation and metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.pipeline import DEFAULT_CATEGORICAL_COLS, build_defect_detector


def evaluate_timeseries_cv(
    df: pd.DataFrame,
    numeric_cols: list,
    categorical_cols: list = DEFAULT_CATEGORICAL_COLS,
    modes: tuple = ("none", "select_k", "pca"),
    n_components: int = 16,
    n_splits: int = 5,
    threshold: float = 0.5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate defect detection across dimensionality modes using TimeSeriesSplit."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    X = ordered[list(numeric_cols) + list(categorical_cols)]
    y = ordered["defect"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for mode in modes:
        f1s, aucs, precs, recs = [], [], [], []
        for train_idx, val_idx in tscv.split(X):
            y_train, y_val = y[train_idx], y[val_idx]
            if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
                continue
            model = build_defect_detector(
                numeric_cols, categorical_cols, dim_mode=mode,
                n_components=n_components, random_state=random_state,
            )
            model.fit(X.iloc[train_idx], y_train)
            probs = model.predict_proba(X.iloc[val_idx])[:, 1]
            preds = (probs >= threshold).astype(int)

            f1s.append(f1_score(y_val, preds, zero_division=0))
            aucs.append(roc_auc_score(y_val, probs))
            precs.append(precision_score(y_val, preds, zero_division=0))
            recs.append(recall_score(y_val, preds, zero_division=0))

        rows.append({
            "dim_mode": mode,
            "n_valid_folds": len(f1s),
            "f1_mean": round(float(np.mean(f1s)), 4) if f1s else np.nan,
            "roc_auc_mean": round(float(np.mean(aucs)), 4) if aucs else np.nan,
            "precision_mean": round(float(np.mean(precs)), 4) if precs else np.nan,
            "recall_mean": round(float(np.mean(recs)), 4) if recs else np.nan,
        })
    return pd.DataFrame(rows)
