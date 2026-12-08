"""Module 6: leakage-safe decision-threshold tuning on out-of-fold probabilities."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

from src.pipeline import DEFAULT_CATEGORICAL_COLS, build_defect_detector

DEFAULT_THRESHOLDS = tuple(np.round(np.linspace(0.10, 0.90, 17), 2))


def oof_defect_probabilities(
    df: pd.DataFrame,
    numeric_cols: list,
    categorical_cols: list = DEFAULT_CATEGORICAL_COLS,
    dim_mode: str = "select_k",
    n_components: int = 16,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Out-of-fold probabilities: each row is scored by a model trained only on earlier rows.

    The earliest chunk (first training fold) never gets a prediction, by design.
    """
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    X = ordered[list(numeric_cols) + list(categorical_cols)]
    y = ordered["defect"].to_numpy()

    parts = []
    for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X)):
        if len(np.unique(y[tr])) < 2:
            continue
        model = build_defect_detector(
            numeric_cols, categorical_cols, dim_mode=dim_mode,
            n_components=n_components, random_state=random_state,
        )
        model.fit(X.iloc[tr], y[tr])
        parts.append(pd.DataFrame({
            "row_pos": va,
            "fold": fold,
            "y_true": y[va],
            "prob": model.predict_proba(X.iloc[va])[:, 1],
        }))
    if not parts:
        raise ValueError("No usable folds: training folds never contained both classes.")
    return pd.concat(parts, ignore_index=True)


def metrics_at_threshold(y_true, probs, threshold: float) -> dict:
    preds = (np.asarray(probs) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "n_alerts": int(preds.sum()),
    }


def sweep_thresholds(y_true, probs, thresholds=DEFAULT_THRESHOLDS) -> pd.DataFrame:
    """Compare F1 / Recall / Precision across candidate thresholds."""
    return pd.DataFrame([metrics_at_threshold(y_true, probs, t) for t in thresholds])


def select_threshold(
    sweep: pd.DataFrame,
    min_recall: float = None,
    min_precision: float = None,
) -> float:
    """Pick the operating threshold.

    - No constraints: maximise F1 (ties -> closest to 0.5).
    - min_recall: among thresholds meeting it, maximise precision.
    - min_precision: among thresholds meeting it, maximise recall.
    If a constraint cannot be met, fall back to max F1.
    """
    s = sweep.copy()
    s["dist_to_half"] = (s["threshold"] - 0.5).abs()

    def _pick(frame, primary, secondary):
        return float(frame.sort_values([primary, secondary, "dist_to_half"],
                                       ascending=[False, False, True]).iloc[0]["threshold"])

    if min_recall is not None:
        ok = s[s["recall"] >= min_recall]
        if not ok.empty:
            return _pick(ok, "precision", "f1")
    if min_precision is not None:
        ok = s[s["precision"] >= min_precision]
        if not ok.empty:
            return _pick(ok, "recall", "f1")
    return _pick(s, "f1", "recall")


def tune_threshold(
    train_df: pd.DataFrame,
    numeric_cols: list,
    categorical_cols: list = DEFAULT_CATEGORICAL_COLS,
    dim_mode: str = "select_k",
    n_components: int = 16,
    n_splits: int = 5,
    thresholds=DEFAULT_THRESHOLDS,
    min_recall: float = None,
    min_precision: float = None,
    random_state: int = 42,
) -> tuple:
    """Return (best_threshold, sweep_table, oof_probabilities). Uses TRAIN data only."""
    oof = oof_defect_probabilities(
        train_df, numeric_cols, categorical_cols, dim_mode, n_components, n_splits, random_state
    )
    sweep = sweep_thresholds(oof["y_true"], oof["prob"], thresholds)
    best = select_threshold(sweep, min_recall=min_recall, min_precision=min_precision)
    return best, sweep, oof
