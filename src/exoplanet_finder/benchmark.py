"""Benchmark lab: threshold playground, discrimination curves and subgroup errors."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .ui import (
    AMBER,
    COHORTS,
    MODELS,
    base_figure,
    esc,
    fmt,
    md,
    show_chart,
)

LAB_MODELS = ["bls_baseline", "feature_logistic", "cnn_window"]


def _metrics_at(frame: pd.DataFrame, score_col: str, threshold: float, probabilities: bool) -> dict:
    y = frame["label"].to_numpy(dtype=int)
    scores = frame[score_col].to_numpy(dtype=float)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    out = {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float((pred == y).mean()),
        "brier": float(brier_score_loss(y, np.clip(scores, 1e-6, 1 - 1e-6)))
        if probabilities
        else None,
    }
    return out


def _split_card_html(name: str, metrics: dict, probabilities: bool) -> str:
    accent = AMBER if name == "test" else "#5fd4ff"
    n = metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"]
    mini = [
        ("Precision", fmt(metrics["precision"])),
        ("Recall", fmt(metrics["recall"])),
        ("Specificity", fmt(metrics["specificity"])),
        ("F1", fmt(metrics["f1"])),
        ("Balanced acc.", fmt(metrics["balanced_accuracy"])),
        ("Brier", fmt(metrics["brier"]) if probabilities else "n/a"),
    ]
    mini_html = "".join(
        f'<div class="mini"><div class="mv">{value}</div><div class="ml">{label}</div></div>'
        for label, value in mini
    )
    fp_cls = "fp zero" if metrics["fp"] == 0 else "fp"
    fn_cls = "fn zero" if metrics["fn"] == 0 else "fn"
    return (
        '<div class="split-card">'
        '<div class="split-head">'
        f'<h3 style="color:{accent}">{esc(name.capitalize())} split</h3>'
        f"<span>{n} stars</span></div>"
        '<div class="cm">'
        '<div></div><div class="h">call non-host</div><div class="h">call host</div>'
        '<div class="rl">actual<br>non-host</div>'
        f'<div class="cell tn"><div class="cv">{metrics["tn"]}</div><div class="cl">True non-host</div></div>'
        f'<div class="cell {fp_cls}"><div class="cv">{metrics["fp"]}</div><div class="cl">False alarm</div></div>'
        '<div class="rl">actual<br>host</div>'
        f'<div class="cell {fn_cls}"><div class="cv">{metrics["fn"]}</div><div class="cl">Missed host</div></div>'
        f'<div class="cell tp"><div class="cv">{metrics["tp"]}</div><div class="cl">True host</div></div>'
        "</div>"
        f'<div class="mini-stats">{mini_html}</div>'
        "</div>"
    )


def _curves_figure(predictions: pd.DataFrame, kind: str) -> go.Figure:
    fig = base_figure(height=372, margin={"l": 6, "r": 12, "t": 8, "b": 88})
    if kind == "roc":
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line={"color": "rgba(147,165,194,.4)", "width": 1, "dash": "dash"},
                name="Chance (0.50)",
                hoverinfo="skip",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0.5, 0.5],
                mode="lines",
                line={"color": "rgba(147,165,194,.4)", "width": 1, "dash": "dash"},
                name="Prevalence (0.50)",
                hoverinfo="skip",
            )
        )
    for split in ("test", "validation"):
        part = predictions[predictions["split"] == split]
        y_true = part["label"].to_numpy(dtype=int)
        for key in LAB_MODELS:
            meta = MODELS[key]
            score = part[meta["score_col"]].to_numpy(dtype=float)
            color = meta["color"]
            if kind == "roc":
                x, y, _ = roc_curve(y_true, score)
                value = roc_auc_score(y_true, score)
                x_title, y_title = "False positive rate", "True positive rate"
            else:
                precision, recall, _ = precision_recall_curve(y_true, score)
                x, y = recall, precision
                value = average_precision_score(y_true, score)
                x_title, y_title = "Recall (hosts)", "Precision"
            is_test = split == "test"
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    line={
                        "color": color,
                        "width": 2.4 if is_test else 1.4,
                        "dash": "solid" if is_test else "dot",
                    },
                    marker={"size": 5 if is_test else 4, "color": color},
                    opacity=1.0 if is_test else 0.6,
                    name=f"{meta['short']} \u00b7 {split} ({value:.2f})",
                    hovertemplate="%{x:.2f}, %{y:.2f}<extra>" + f"{meta['short']} {split}</extra>",
                )
            )
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.2,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 10.5, "color": "#a9b8d0"},
        },
        xaxis_title=x_title,
        yaxis_title=y_title,
        xaxis_range=[-0.02, 1.02],
        yaxis_range=[-0.02, 1.04],
    )
    return fig


def _subgroup_table_html(metrics: dict) -> str:
    cols = [
        ("Validation", "val_host_recall", "Host recall", "recall_host"),
        (
            "Validation",
            "val_fp_flag",
            "KOI-FP flag rate",
            "false_positive_rate_on_koi_false_positives",
        ),
        ("Validation", "val_quiet_flag", "Quiet flag rate", "false_positive_rate_on_quiet"),
        ("Validation", "val_hvf", "Host vs FP AUC", "host_vs_false_positive_roc_auc"),
        ("Test", "test_host_recall", "Host recall", "recall_host"),
        ("Test", "test_fp_flag", "KOI-FP flag rate", "false_positive_rate_on_koi_false_positives"),
        ("Test", "test_quiet_flag", "Quiet flag rate", "false_positive_rate_on_quiet"),
        ("Test", "test_hvf", "Host vs FP AUC", "host_vs_false_positive_roc_auc"),
        ("Test", "test_hvq", "Host vs quiet AUC", "host_vs_quiet_roc_auc"),
    ]
    head1 = (
        "<tr>"
        '<th class="l" rowspan="2">Model</th>'
        '<th colspan="4" style="text-align:center;border-left:1px solid var(--line)">Validation split (12 stars)</th>'
        '<th colspan="5" style="text-align:center;border-left:1px solid var(--line);color:var(--amber)">Test split (12 stars)</th>'
        "</tr>"
    )
    head2 = (
        "<tr>"
        + "".join(
            f'<th style="border-left:1px solid var(--line)">{label}</th>'
            if i in (0, 4)
            else f"<th>{label}</th>"
            for i, (_, _, label, _) in enumerate(cols)
        )
        + "</tr>"
    )
    rows: list[str] = []
    for key in LAB_MODELS:
        meta = MODELS[key]
        model_metrics = metrics["models"][key]
        cells: list[str] = []
        for i, (split, _, _, metric_key) in enumerate(cols):
            source = "validation_subgroups" if split == "Validation" else "test_subgroups"
            value = model_metrics[source].get(metric_key)
            style = ' style="border-left:1px solid var(--line)"' if i in (0, 4) else ""
            text = fmt(value, 2) if value is not None else "\u2014"
            cells.append(f"<td{style}>{text}</td>")
        rows.append(
            "<tr>"
            f'<td class="l"><span class="model-name"><span class="swatch" style="background:{meta["color"]}"></span>{meta["label"]}</span></td>'
            + "".join(cells)
            + "</tr>"
        )
    return f'<div class="table-wrap"><table class="rank compact">{head1}{head2}{"".join(rows)}</table></div>'


def _calibration_table_html(metrics: dict) -> str:
    rows: list[str] = []
    for key in ("feature_logistic", "cnn_window"):
        meta = MODELS[key]
        model_metrics = metrics["models"][key]
        val = model_metrics["validation"]
        test = model_metrics["test"]
        rows.append(
            "<tr>"
            f'<td class="l"><span class="model-name"><span class="swatch" style="background:{meta["color"]}"></span>{meta["label"]}</span></td>'
            f"<td>{fmt(val['brier'])}</td><td>{fmt(val['log_loss'])}</td><td>{fmt(val['ece'])}</td>"
            f'<td style="border-left:1px solid var(--line)">{fmt(test["brier"])}</td>'
            f"<td>{fmt(test['log_loss'])}</td><td>{fmt(test['ece'])}</td>"
            "</tr>"
        )
    head = (
        "<tr>"
        '<th class="l" rowspan="2">Model</th>'
        '<th colspan="3" style="text-align:center;border-left:1px solid var(--line)">Validation</th>'
        '<th colspan="3" style="text-align:center;border-left:1px solid var(--line);color:var(--amber)">Test</th>'
        "</tr>"
        "<tr>"
        '<th style="border-left:1px solid var(--line)">Brier</th><th>Log loss</th><th>ECE</th>'
        '<th style="border-left:1px solid var(--line)">Brier</th><th>Log loss</th><th>ECE</th>'
        "</tr>"
    )
    return f'<div class="table-wrap"><table class="rank">{head}{"".join(rows)}</table></div>'


def render_benchmark(bundle: dict) -> None:
    metrics = bundle["metrics"]
    predictions = bundle["predictions"]
    metadata = bundle["metadata"]
    model_metrics = metrics["models"]

    md(
        '<div style="margin:6px 0 12px">'
        "<div style=\"font:600 10px 'JetBrains Mono',monospace;letter-spacing:.16em;"
        'text-transform:uppercase;color:var(--cyan)">BENCHMARK LAB</div>'
        "<h2 style=\"font:600 26px/1.15 'Sora',sans-serif;letter-spacing:-.025em;color:#f1f5fc;margin:6px 0 4px\">"
        "Move the threshold. Watch the trade-off.</h2>"
        '<p style="font-size:13.5px;color:#93a5c2;line-height:1.6;margin:0;max-width:84ch">'
        "All three rungs share one decision rule: pick the threshold that maximises balanced accuracy on the 12 "
        "validation stars (ties broken by F1, then the midpoint of the winning interval). Test stars were scored "
        "once. Drag the threshold to see exactly what that rule buys &mdash; and what it costs."
        "</p></div>"
    )

    options = [MODELS[key]["label"] for key in LAB_MODELS]
    choice = st.segmented_control(
        "Model", options, default=MODELS["cnn_window"]["label"], key="lab_model"
    )
    if choice is None:
        choice = MODELS["cnn_window"]["label"]
    model_key = next(key for key in LAB_MODELS if MODELS[key]["label"] == choice)
    meta = MODELS[model_key]
    selected_threshold = float(model_metrics[model_key]["threshold"])
    if meta["probabilities"]:
        threshold = st.slider(
            "Decision threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(np.clip(selected_threshold, 0.0, 1.0)),
            step=0.005,
            format="%.3f",
            key=f"lab_thr_{model_key}",
        )
    else:
        top = math.ceil(float(predictions[meta["score_col"]].max()) / 10.0) * 10.0
        threshold = st.slider(
            "Decision threshold",
            min_value=0.0,
            max_value=float(top),
            value=float(np.clip(selected_threshold, 0.0, top)),
            step=0.5,
            format="%.1f",
            key=f"lab_thr_{model_key}",
        )
    threshold_text = (
        f"{selected_threshold:.1f}" if not meta["probabilities"] else f"{selected_threshold:.3f}"
    )
    moved = abs(float(threshold) - selected_threshold) > 1e-9
    md(
        "<div style=\"margin:-6px 0 12px;font:500 11px 'JetBrains Mono',monospace;color:#61738f\">"
        f'Validation-selected threshold for {esc(meta["label"])}: <span style="color:var(--amber)">{threshold_text}</span> '
        f'&middot; exploring <span style="color:{"#ffb0b8" if moved else "#9fe8bf"}">{float(threshold):.3f}</span>'
        + (" (moved away from the published rule)" if moved else " (published rule)")
        + "</div>"
    )

    split_frames = {
        name: predictions[predictions["split"] == name] for name in ("validation", "test")
    }
    val_metrics = _metrics_at(
        split_frames["validation"], meta["score_col"], float(threshold), meta["probabilities"]
    )
    test_metrics = _metrics_at(
        split_frames["test"], meta["score_col"], float(threshold), meta["probabilities"]
    )
    md(
        '<div class="lab-grid">'
        + _split_card_html("validation", val_metrics, meta["probabilities"])
        + _split_card_html("test", test_metrics, meta["probabilities"])
        + "</div>"
    )

    feature_count = len(metadata["feature_names"])
    md(
        '<div class="note warm"><b>Why one rule for every rung.</b> '
        f"The validation set is only 12 stars, so a tuned threshold is noisy. Using the same rule for BLS, the "
        f"{feature_count}-feature logistic model and the CNN keeps the comparison fair. Moving the slider is an "
        "exploration <i>after</i> the fact, not a new headline result; the published table in the Overview always "
        "uses the validation-selected thresholds.</div>"
    )

    md(
        '<div class="section-head"><div><div class="kicker" style="color:var(--cyan)">DISCRIMINATION</div>'
        "<h2>Ranking across every threshold</h2></div>"
        '<div class="aside">Validation = dotted, test = solid &middot; 12 stars per split<br>'
        "Curves recomputed from committed star-level scores</div></div>"
    )
    left, right = st.columns(2)
    with left:
        md('<div class="panel-title"><h3>ROC curves</h3><span>TPR vs FPR</span></div>')
        show_chart(_curves_figure(predictions, "roc"), key="lab_roc")
    with right:
        md(
            '<div class="panel-title"><h3>Precision&ndash;recall curves</h3><span>positive class = confirmed host</span></div>'
        )
        show_chart(_curves_figure(predictions, "pr"), key="lab_pr")

    md(
        '<div class="section-head"><div><div class="kicker" style="color:var(--cyan)">ERROR BREAKDOWN</div>'
        "<h2>Where each model slips</h2></div>"
        '<div class="aside">Cohort-level rates at the validation-selected thresholds<br>'
        "KOI false positives and quiet stars are different failure modes</div></div>"
    )
    md(_subgroup_table_html(metrics))
    md(
        '<div class="note"><b>The hard negative is the KOI false positive.</b> Quiet stars are rarely flagged, '
        "but KOI false positives still carry transit-like signals &mdash; odd&ndash;even depth differences, secondary "
        "eclipses or a V-shaped profile. On validation both the logistic model and the CNN flag "
        f"{int(round(100 * model_metrics['feature_logistic']['validation_subgroups']['false_positive_rate_on_koi_false_positives']))}% "
        "of KOI false positives as hosts. The CNN&rsquo;s test ranking is perfect (host-vs-FP AUC 1.00), but at its "
        "validation-selected threshold it still flags all three test false positives. Ranking and thresholding are "
        "different problems.</div>"
    )

    md(
        '<div class="section-head"><div><div class="kicker" style="color:var(--cyan)">CALIBRATION</div>'
        "<h2>Good ranking, honest probabilities?</h2></div>"
        '<div class="aside">Brier and log loss in probability units; ECE over five equal-width bins<br>'
        "Lower is better; BLS is an uncalibrated SNR statistic</div></div>"
    )
    md(_calibration_table_html(metrics))
    logistic_test_ece = model_metrics["feature_logistic"]["test"]["ece"]
    cnn_test_ece = model_metrics["cnn_window"]["test"]["ece"]
    md(
        '<div class="note"><b>Not calibrated out of the box.</b> The logistic model ranks the 12 test stars '
        f'perfectly but has test ECE <span class="mono">{logistic_test_ece:.3f}</span> and Brier '
        f'<span class="mono">{model_metrics["feature_logistic"]["test"]["brier"]:.3f}</span>; the CNN is better '
        f'calibrated (ECE <span class="mono">{cnn_test_ece:.3f}</span>, Brier '
        f'<span class="mono">{model_metrics["cnn_window"]["test"]["brier"]:.3f}</span>). Read model outputs as '
        "review-priority scores, not literal probabilities of a planet.</div>"
    )

    with st.expander("All 48 star scores (committed predictions)", expanded=False):
        table = predictions.copy()
        call = {1: "HOST", 0: "NON-HOST"}
        table["Cohort"] = table["group"].map(lambda g: COHORTS[str(g)]["label"])
        table["Split"] = table["split"].str.capitalize()
        table["BLS call"] = table["bls_pred"].map(call)
        table["Logistic call"] = table["feature_logistic_pred"].map(call)
        table["CNN call"] = table["cnn_pred"].map(call)
        table["BLS SNR"] = table["bls_power"]
        table["Logistic p"] = table["feature_logistic_prob"]
        table["CNN p"] = table["cnn_prob"]
        order = {"test": 0, "validation": 1, "train": 2}
        table["_o"] = table["split"].map(order)
        table = table.sort_values(["_o", "cnn_prob"], ascending=[True, False])
        display = table[
            [
                "target",
                "Cohort",
                "Split",
                "label",
                "BLS SNR",
                "Logistic p",
                "CNN p",
                "BLS call",
                "Logistic call",
                "CNN call",
            ]
        ].rename(columns={"target": "Star", "label": "Label"})
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            height=420,
            column_config={
                "BLS SNR": st.column_config.NumberColumn(format="%.1f"),
                "Logistic p": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "CNN p": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=1.0, format="%.3f"
                ),
            },
        )
        md(
            "<div style=\"font:400 11px 'JetBrains Mono',monospace;color:#61738f;margin-top:6px\">"
            "Sorted by split (test, validation, train) and CNN probability. Test stars are never used for fitting "
            "or threshold selection.</div>"
        )
