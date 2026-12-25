from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "reports" / "metrics.json"
PROCESSED_PATH = ROOT / "data" / "processed" / "windows.npz"
METADATA_PATH = ROOT / "data" / "processed" / "metadata.json"

st.set_page_config(page_title="Exoplanet Finder", page_icon="*", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #080d18; color: #e8edf7; }
    section[data-testid="stSidebar"] { background: #101725; }
    .metric-card { background:#111a2b; border:1px solid #263650; border-radius:10px; padding:14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_results() -> tuple[dict, dict]:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return metrics, metadata


try:
    metrics, metadata = load_results()
    with np.load(PROCESSED_PATH, allow_pickle=True) as data:
        windows = data["x"]
        labels = data["y"]
        targets = data["target"]
except FileNotFoundError:
    st.error(
        "Processed data and metrics are missing. Run the download and training pipeline first."
    )
    st.stop()

page = st.sidebar.radio(
    "Views",
    ["Overview", "Light-curve explorer", "Benchmark", "Method & limits"],
)

st.sidebar.caption("Leakage-safe target holdout")
st.sidebar.markdown("**Data:** NASA Exoplanet Archive + MAST/Kepler")

if page == "Overview":
    st.title("Kepler Transit Detection")
    st.caption("A measured three-model comparison on targets held out from training.")

    cols = st.columns(4)
    headline = metrics["cnn"]
    cols[0].metric("CNN PR-AUC", f"{headline['pr_auc']:.3f}")
    cols[1].metric("CNN ROC-AUC", f"{headline['roc_auc']:.3f}")
    cols[2].metric("Held-out windows", f"{metadata['window_count']}")
    cols[3].metric("Held-out targets", f"{len(metrics['test_targets'])}")

    left, right = st.columns([1.25, 1])
    with left:
        rows = [
            {"Model": name, **values}
            for name, values in (
                ("BLS", metrics["BLS"]),
                ("Features + logistic", metrics["feature_logistic"]),
                ("1D CNN", metrics["cnn"]),
            )
        ]
        table = pd.DataFrame(rows)
        st.subheader("Held-out benchmark")
        st.dataframe(
            table[
                [
                    "Model",
                    "roc_auc",
                    "pr_auc",
                    "precision",
                    "recall",
                    "f1",
                    "balanced_accuracy",
                ]
            ].round(3),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.subheader("Class balance")
        split_rows = []
        for split_name in ("train", "validation", "test"):
            split_rows.append(
                {
                    "Split": split_name,
                    "Positive": metrics["class_balance"][f"{split_name}_positive"],
                    "Negative": metrics["class_balance"][f"{split_name}_negative"],
                }
            )
        st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

elif page == "Light-curve explorer":
    st.title("Light-curve explorer")
    unique_targets = sorted(set(targets.tolist()))
    selected = st.selectbox("Target", unique_targets)
    indices = np.flatnonzero(targets == selected)
    window_idx = st.slider("Window", 0, len(indices) - 1, 0)
    series = windows[indices[window_idx]]
    label = int(labels[indices[window_idx]])

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=series, mode="lines", name="Normalized flux"))
    fig.update_layout(
        template="plotly_dark",
        height=420,
        xaxis_title="Interpolated sample",
        yaxis_title="Flux (standardized)",
        paper_bgcolor="#080d18",
        plot_bgcolor="#111827",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Catalog label: {'confirmed planet host' if label else 'control target'} "
        f"| Target: {selected}. This label is a catalog result, not a new discovery."
    )
    col1, col2 = st.columns(2)
    col1.info(
        "A catalog host may contain real transits; an 8-day window may not include a transit."
    )
    col2.warning(
        "The control set is not a list of injected negative labels. It is based on the absence of a confirmed Kepler planet association."
    )

elif page == "Benchmark":
    st.title("Model benchmark")
    threshold = st.slider(
        "Decision threshold",
        0.0,
        1.0,
        float(metrics["cnn"]["threshold"]),
        0.01,
    )
    names = ["BLS", "feature_logistic", "cnn"]
    display_names = ["BLS", "Features + logistic", "1D CNN"]
    rows = []
    for name, display in zip(names, display_names, strict=True):
        rows.append({"Model": display, **metrics[name]})
    st.dataframe(
        pd.DataFrame(rows)[
            [
                "Model",
                "roc_auc",
                "pr_auc",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
            ]
        ].round(3),
        use_container_width=True,
        hide_index=True,
    )
    for name, display in zip(names, display_names, strict=True):
        cm = np.asarray(metrics[name]["confusion_matrix"])
        fig = px.imshow(
            cm,
            text_auto=True,
            labels={"x": "Predicted", "y": "Actual"},
            x=["Control", "Host"],
            y=["Control", "Host"],
            color_contiguous_scale="Blues",
        )
        fig.update_layout(
            template="plotly_dark",
            height=260,
            title=display,
            paper_bgcolor="#080d18",
            plot_bgcolor="#111827",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"The reported CNN threshold was selected on validation at 5% FPR: {metrics['cnn']['threshold']:.3f}."
    )

else:
    st.title("Method & limits")
    st.markdown(
        """
        **Method.** Real Kepler light curves are detrended, normalized, windowed into 8-day fixed-length
        segments, and split by target. A BLS statistic, engineered-window logistic regression, and a modest
        1D CNN are compared on the same held-out targets.

        **What prevents leakage.** The split is fixed by star name, and no target in validation or test is
        used to fit preprocessing or models. Catalog planet parameters are used only to identify confirmed
        hosts and to describe the task; they are not input features.

        **Limits.** Confirmed-host/control labels do not prove that every window contains a transit.
        Control stars have no confirmed Kepler planet association in this subset, but they may contain
        undiscovered planets or catalog false positives. BLS and CNN results are a reproducible research
        baseline, not a planet-discovery claim.
        """
    )
