"""Streamlit dashboard: run with `streamlit run dashboard.py`."""
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.runner import run_full_pipeline
from src.ts_data_gen import SENSOR_COLS

st.set_page_config(page_title="Water Defect Root-Cause Dashboard", layout="wide", page_icon="💧")

NAVY, TEAL, RED, AMBER, GREY = "#1f3a5f", "#1a9988", "#d64545", "#e8a33d", "#8a94a6"


@st.cache_data(show_spinner=False)
def cached_run(n_steps, seed, windows, n_components, n_splits, test_size, min_recall, top_k):
    return run_full_pipeline(
        n_steps=n_steps, seed=seed, windows=windows, n_components=n_components,
        n_splits=n_splits, test_size=test_size, min_recall=min_recall, top_k=top_k,
    )


def defect_spans(df: pd.DataFrame) -> list:
    flag = df["defect"].to_numpy()
    ts = pd.to_datetime(df["timestamp"]).reset_index(drop=True)
    spans, start = [], None
    for i, f in enumerate(flag):
        if f == 1 and start is None:
            start = i
        elif f == 0 and start is not None:
            spans.append((ts[start], ts[i - 1]))
            start = None
    if start is not None:
        spans.append((ts[start], ts[len(ts) - 1]))
    return spans


def shade(fig: go.Figure, df: pd.DataFrame) -> go.Figure:
    for x0, x1 in defect_spans(df):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=RED, opacity=0.15, line_width=0, layer="below")
    return fig


def heatmap(cm, labels, title):
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale="Blues", showscale=False,
        text=cm, texttemplate="%{text}", textfont={"size": 16},
    ))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis_autorange="reversed", height=360, margin=dict(t=50, b=10))
    return fig


# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Settings")
with st.sidebar.form("controls"):
    n_steps = st.slider("Time steps (5-min each)", 1800, 7200, 3600, step=600)
    windows = st.multiselect("Rolling windows (steps)", [3, 6, 12, 18, 36], default=[6, 18])
    n_components = st.slider("Dimensionality (k / PCA comps)", 5, 40, 20)
    test_size = st.slider("Holdout share (future)", 0.15, 0.50, 0.25, step=0.05)
    use_recall = st.checkbox("Require a minimum recall", value=False)
    min_recall = st.slider("Minimum recall", 0.50, 0.99, 0.90, step=0.01)
    top_k = st.slider("SHAP drivers per window", 2, 6, 3)
    seed = st.number_input("Random seed", 0, 9999, 42)
    st.form_submit_button("▶ Run pipeline", type="primary")

if not windows:
    st.warning("Pick at least one rolling window in the sidebar.")
    st.stop()

try:
    with st.spinner("Running pipeline (first run can take 1-3 minutes; cached afterwards)…"):
        R = cached_run(int(n_steps), int(seed), tuple(sorted(windows)), int(n_components),
                       5, float(test_size), float(min_recall) if use_recall else None, int(top_k))
except Exception as exc:  # show a readable message instead of a stack trace
    st.error(f"Pipeline failed: {exc}")
    st.stop()

# ---------------- Header + KPIs ----------------
st.title("💧 Water Manufacturing Defect Root-Cause Dashboard")
st.caption("Time-series sensor logs → rolling-window features → dimensionality reduction → "
           "defect detection → root cause → SHAP explanations")

hold = R["holdout"].set_index("setting")
tuned = hold.loc["tuned"]
c = st.columns(6)
c[0].metric("Rows", f"{len(R['win_df']):,}")
c[1].metric("Defect rate", f"{R['win_df']['defect'].mean():.1%}")
c[2].metric("Features", f"{R['n_raw_features']} → {R['n_window_features']}")
c[3].metric("Best reducer", R["best_mode"].upper())
c[4].metric("Threshold", f"{R['best_thr']:.2f}")
c[5].metric("Holdout ROC-AUC", "n/a" if np.isnan(R["auc"]) else f"{R['auc']:.3f}")
c = st.columns(3)
c[0].metric("Holdout F1", f"{tuned['f1']:.3f}")
c[1].metric("Holdout precision", f"{tuned['precision']:.3f}")
c[2].metric("Holdout recall", f"{tuned['recall']:.3f}")

tabs = st.tabs(["📈 Sensor timeline", "🧪 Model comparison", "🎚️ Threshold tuning",
                "🔮 Holdout results", "🧠 Root cause & SHAP"])

# ---------------- Tab 1 ----------------
with tabs[0]:
    sensors = st.multiselect("Sensors to plot", SENSOR_COLS, default=["turbidity", "ph", "temperature"])
    df = R["raw_df"]
    for s in sensors:
        fig = go.Figure(go.Scatter(x=df["timestamp"], y=df[s], mode="lines", line=dict(color=NAVY, width=1), name=s))
        shade(fig, df)
        fig.update_layout(title=f"{s}  (red bands = true fault episodes)", height=260,
                          margin=dict(t=40, b=10), showlegend=False)
        st.plotly_chart(fig)
    ep = (df[df["defect"] == 1].groupby("root_cause")
          .agg(rows=("defect", "size"), first=("timestamp", "min"), last=("timestamp", "max")).reset_index())
    st.subheader("Fault episodes in the data")
    st.dataframe(ep)

# ---------------- Tab 2 ----------------
with tabs[1]:
    st.subheader("Time-ordered CV (training period only)")
    comp = R["comparison"].copy()
    comp["label"] = comp["feature_set"] + " / " + comp["dim_mode"]
    fig = go.Figure()
    for m, col in [("f1_mean", NAVY), ("roc_auc_mean", TEAL), ("precision_mean", AMBER), ("recall_mean", RED)]:
        fig.add_bar(x=comp["label"], y=comp[m], name=m.replace("_mean", ""), marker_color=col)
    fig.update_layout(barmode="group", height=420, yaxis_range=[0, 1.05], margin=dict(t=20))
    st.plotly_chart(fig)
    st.dataframe(R["comparison"])
    st.info("Early CV folds have only seen one or two fault types, so supervised selection (select_k) "
            "can overfit to them, while PCA stays unsupervised and generalizes to unseen fault types.")

# ---------------- Tab 3 ----------------
with tabs[2]:
    sw = R["sweep"]
    fig = go.Figure()
    for m, col in [("precision", AMBER), ("recall", RED), ("f1", NAVY)]:
        fig.add_scatter(x=sw["threshold"], y=sw[m], mode="lines+markers", name=m, line=dict(color=col))
    fig.add_vline(x=R["best_thr"], line_dash="dash", line_color=TEAL)
    fig.add_annotation(x=R["best_thr"], y=1.02, text=f"selected {R['best_thr']:.2f}", showarrow=False)
    fig.update_layout(xaxis_title="Threshold", height=420, yaxis_range=[0, 1.08], margin=dict(t=30))
    st.plotly_chart(fig)
    st.caption("Out-of-fold probabilities on the training period; the holdout is never used to choose the threshold.")
    st.dataframe(sw)

# ---------------- Tab 4 ----------------
with tabs[3]:
    tv = R["test_view"]
    fig = go.Figure(go.Scatter(x=tv["timestamp"], y=tv["prob"], mode="lines", line=dict(color=NAVY), name="P(defect)"))
    shade(fig, R["test_df"])
    fig.add_hline(y=R["best_thr"], line_dash="dash", line_color=TEAL)
    fig.update_layout(title="Predicted defect probability on future windows (red = true faults, dashed = threshold)",
                      yaxis_range=[0, 1.05], height=380, margin=dict(t=50))
    st.plotly_chart(fig)
    a, b = st.columns(2)
    with a:
        st.plotly_chart(heatmap(R["cm_defect"], ["healthy", "defect"], "Stage A confusion matrix"))
    with b:
        st.subheader("Default 0.50 vs tuned threshold")
        st.dataframe(R["holdout"])
        st.caption("If both rows match, the holdout is too easy to show a difference. "
                   "Try a larger holdout share in the sidebar.")

# ---------------- Tab 5 ----------------
with tabs[4]:
    a, b = st.columns(2)
    with a:
        st.subheader("Stage B: root-cause report")
        if R["cause_report"] is None:
            st.write("No defects in the holdout period.")
        else:
            st.dataframe(R["cause_report"])
            st.caption(f"Holdout contains only: {', '.join(R['cause_labels'])}")
    with b:
        if R["cm_cause"] is not None:
            st.plotly_chart(heatmap(R["cm_cause"], R["cause_labels"], "Stage B confusion matrix"))

    gi = R["global_imp"]
    if len(gi):
        fig = go.Figure(go.Bar(x=gi["mean_abs_shap"][::-1], y=gi["feature"][::-1], orientation="h",
                               marker_color=TEAL))
        fig.update_layout(title="Global SHAP importance (mean |SHAP|, holdout defects)",
                          height=480, margin=dict(t=50, l=10))
        st.plotly_chart(fig)

    st.subheader("Per-window explanation")
    ex = R["explanations"]
    if ex.empty:
        st.write("No windows were flagged.")
    else:
        ex = ex.copy()
        ex["timestamp"] = ex["timestamp"].astype(str)
        pick = st.selectbox("Flagged window", ex["timestamp"])
        row = ex[ex["timestamp"] == pick].iloc[0]
        st.write(f"**Predicted cause:** {row['predicted_cause']}  |  **confidence:** {row['cause_confidence']}")
        pat = re.compile(r"^(.*?)(?: \(z=([+-][\d.]+)\))?: shap=([+-][\d.]+)$")
        parsed = [pat.match(p.strip()) for p in row["top_drivers"].split(" | ")]
        parsed = [m for m in parsed if m]
        if parsed:
            names = [f"{m.group(1)}" + (f" (z={m.group(2)})" if m.group(2) else "") for m in parsed]
            vals = [float(m.group(3)) for m in parsed]
            fig = go.Figure(go.Bar(x=vals[::-1], y=names[::-1], orientation="h",
                                   marker_color=[TEAL if v >= 0 else RED for v in vals[::-1]]))
            fig.update_layout(title="Top SHAP drivers (z = shift vs healthy baseline)",
                              height=260, margin=dict(t=50, l=10))
            st.plotly_chart(fig)
        st.dataframe(ex)
