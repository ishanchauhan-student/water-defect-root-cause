"""Module 5: SHAP attribution and healthy z-score shifts for windowed models."""
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def explain_defective_samples(
    root_cause_pipeline: Pipeline,
    raw_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    numeric_cols: list,
    top_k: int = 3,
) -> pd.DataFrame:
    """Rank top SHAP drivers and healthy z-score shifts for flagged rows.

    raw_df must be the TRAINING data (healthy baseline), never future rows.
    """
    if sample_df.empty:
        return pd.DataFrame()

    prep = root_cause_pipeline.named_steps["prep"]
    clf = root_cause_pipeline.named_steps["clf"]

    X_trans = prep.transform(sample_df)
    feature_names = prep.get_feature_names_out()
    pred_causes = root_cause_pipeline.predict(sample_df)
    pred_probs = root_cause_pipeline.predict_proba(sample_df).max(axis=1)

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_trans)

    healthy_df = raw_df[raw_df["defect"] == 0]
    healthy_mean = healthy_df[numeric_cols].mean()
    healthy_std = healthy_df[numeric_cols].std().replace(0, 1.0).fillna(1.0)

    class_to_idx = {cls: i for i, cls in enumerate(clf.classes_)}
    records = []

    for row_pos, (orig_idx, row) in enumerate(sample_df.iterrows()):
        cause = pred_causes[row_pos]
        cls_idx = class_to_idx[cause]

        if isinstance(shap_vals, list):
            row_shap = shap_vals[cls_idx][row_pos]
        elif np.ndim(shap_vals) == 3:
            row_shap = shap_vals[row_pos, :, cls_idx]
        else:
            row_shap = shap_vals[row_pos]

        top_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]
        drivers = []
        for f_idx in top_indices:
            clean_name = feature_names[f_idx].split("__", 1)[-1]
            z_info = ""
            if clean_name in healthy_mean.index and pd.notna(row[clean_name]):
                z = (row[clean_name] - healthy_mean[clean_name]) / healthy_std[clean_name]
                z_info = f" (z={z:+.2f})"
            drivers.append(f"{clean_name}{z_info}: shap={row_shap[f_idx]:+.3f}")

        records.append({
            "timestamp": row["timestamp"] if "timestamp" in row.index else orig_idx,
            "predicted_cause": cause,
            "cause_confidence": round(float(pred_probs[row_pos]), 3),
            "top_drivers": " | ".join(drivers),
        })
    return pd.DataFrame(records)


def global_shap_importance(
    root_cause_pipeline: Pipeline,
    sample_df: pd.DataFrame,
    top_n: int = 15,
) -> pd.DataFrame:
    """Mean |SHAP| per feature (averaged over classes) for a global importance view."""
    if sample_df.empty:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    prep = root_cause_pipeline.named_steps["prep"]
    clf = root_cause_pipeline.named_steps["clf"]
    X_trans = prep.transform(sample_df)
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    sv = shap.TreeExplainer(clf).shap_values(X_trans)
    if isinstance(sv, list):
        arr = np.mean([np.abs(s) for s in sv], axis=0)
    elif np.ndim(sv) == 3:
        arr = np.abs(sv).mean(axis=2)
    else:
        arr = np.abs(sv)
    out = pd.DataFrame({"feature": names, "mean_abs_shap": arr.mean(axis=0)})
    return out.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)
