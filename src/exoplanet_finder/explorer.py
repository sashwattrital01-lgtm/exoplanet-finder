"""Signal explorer view: inspect one star's real light curve and model evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .ui import (
    AMBER,
    COHORT_ORDER,
    COHORTS,
    CORAL,
    FEATURE_LABELS,
    MODELS,
    SPLIT_ORDER,
    base_figure,
    esc,
    fmt_int,
    md,
    show_chart,
)


def _ordered(stars: pd.DataFrame) -> pd.DataFrame:
    frame = stars.copy()
    frame["_cohort"] = frame["group"].map(COHORT_ORDER)
    frame["_split"] = frame["split"].map(SPLIT_ORDER)
    return frame.sort_values(["_cohort", "_split", "kepid"]).reset_index(drop=True)


def _option_label(row: pd.Series) -> str:
    cohort = COHORTS[str(row["group"])]["short"]
    return f"{row['target']}  \u00b7  {cohort}  \u00b7  {row['split']}"


def _verdicts_html(pred: pd.Series, model_metrics: dict) -> str:
    label = int(pred["label"])
    tiles: list[str] = []
    for key in ("bls_baseline", "feature_logistic", "cnn_window"):
        meta = MODELS[key]
        score = float(pred[meta["score_col"]])
        threshold = float(model_metrics[key]["threshold"])
        called_host = score >= threshold
        correct = called_host == (label == 1)
        scale = 600.0 if key == "bls_baseline" else 1.0
        width = float(np.clip(score / scale, 0.0, 1.0) * 100.0)
        tick = float(np.clip(threshold / scale, 0.0, 1.0) * 100.0)
        value = f"{score:.1f}" if key == "bls_baseline" else f"{score:.3f}"
        thr_text = f"thr {threshold:.2f}" if key == "bls_baseline" else f"thr {threshold:.3f}"
        call = "HOST" if called_host else "NON-HOST"
        pill = (
            f'<span class="tag good">CALL {call} &middot; CORRECT</span>'
            if correct
            else f'<span class="tag bad">CALL {call} &middot; MISS</span>'
        )
        tiles.append(
            '<div class="verdict">'
            f'<div class="vname">{esc(meta["short"])}</div>'
            f'<div class="vscore">{value}</div>'
            f'<div class="vthr">{thr_text}</div>'
            '<div class="vbar">'
            f'<i style="width:{width:.1f}%;background:{meta["color"]}"></i>'
            f'<span style="position:absolute;left:{tick:.1f}%;top:-2px;bottom:-2px;width:1px;background:rgba(233,239,250,.65)"></span>'
            "</div>"
            f'<div class="vpill">{pill}</div>'
            "</div>"
        )
    return "".join(tiles)


def _star_card_html(
    row: pd.Series, pred: pd.Series, model_metrics: dict, baseline_days: float
) -> str:
    cohort = COHORTS[str(row["group"])]
    color = cohort["color"]
    koi = str(row["koi_name"]) if isinstance(row["koi_name"], str) and row["koi_name"] else ""
    kepler = (
        str(row["kepler_name"])
        if isinstance(row["kepler_name"], str) and row["kepler_name"]
        else ""
    )
    if row["group"] == "host":
        subtitle = " \u00b7 ".join(part for part in (kepler, koi, "CONFIRMED") if part)
    elif row["group"] == "false_positive":
        subtitle = f"{koi} \u00b7 KOI FALSE POSITIVE".strip(" \u00b7")
    else:
        subtitle = "No KOI in cumulative table \u00b7 Kepler DR25 stellar target"

    period = (
        "not in KOI table" if pd.isna(row["period_days"]) else f"{float(row['period_days']):.3f} d"
    )
    depth = "\u2014" if pd.isna(row["depth_ppm"]) else f"{fmt_int(float(row['depth_ppm']))} ppm"
    chips = (
        f'<span class="chip" style="border-color:{color}55;color:{color}">{esc(cohort["label"])}</span>'
        f'<span class="chip">{esc(row["split"])} split</span>'
        f'<span class="chip">label = {int(row["label"])}</span>'
    )
    facts = (
        f'<div class="fact">Kp mag<b>{float(row["kepmag"]):.2f}</b></div>'
        f'<div class="fact">KOI period<b>{period}</b></div>'
        f'<div class="fact">KOI depth<b>{depth}</b></div>'
        f'<div class="fact">Blind BLS period<b>{float(row["bls_period"]):.4f} d</b></div>'
        f'<div class="fact">Cadences<b>{fmt_int(float(row["cadences"]))} \u00b7 {baseline_days:.1f} d</b></div>'
        f'<div class="fact">Blind BLS SNR<b>{float(row["bls_power"]):.1f}</b></div>'
    )
    return (
        '<div class="star-card">'
        "<div>"
        f'<div class="star-name">{esc(row["target"])}</div>'
        f'<div class="star-sub">{esc(subtitle)}</div>'
        f'<div class="star-chips">{chips}</div>'
        f'<div class="star-facts">{facts}</div>'
        "</div>"
        f'<div class="verdicts">{_verdicts_html(pred, model_metrics)}</div>'
        "</div>"
    )


def _feature_audit_html(star: pd.Series, stars: pd.DataFrame, feature_names: list[str]) -> str:
    train_hosts = stars[(stars["group"] == "host") & (stars["split"] == "train")]
    mu = train_hosts[list(feature_names)].astype(float).mean()
    sd = train_hosts[list(feature_names)].astype(float).std(ddof=0).replace(0.0, 1.0)
    z = (star[list(feature_names)].astype(float) - mu) / sd
    order = z.abs().sort_values(ascending=False).index[:10]
    rows: list[str] = []
    for name in order:
        raw = float(star[name])
        value = (
            f"{raw:.0f}" if abs(raw) >= 100 else (f"{raw:.2f}" if abs(raw) >= 1 else f"{raw:.3f}")
        )
        zv = float(z[name])
        width = min(abs(zv), 4.0) / 4.0 * 50.0
        left = 50.0 if zv >= 0 else 50.0 - width
        color = AMBER if abs(zv) <= 1.5 else CORAL
        label = FEATURE_LABELS.get(name, name)
        rows.append(
            '<div class="audit-row">'
            f'<span class="aname" title="{esc(name)}">{esc(label)}</span>'
            f'<span class="zbar"><span class="axis"></span><i style="left:{left:.1f}%;width:{max(width, 1.5):.1f}%;background:{color}"></i></span>'
            f'<span class="aval">{value}</span>'
            "</div>"
        )
    legend = (
        '<div class="audit-legend">'
        f'<span><i style="background:{AMBER}"></i>within 1.5 sigma of training hosts</span>'
        f'<span><i style="background:{CORAL}"></i>outside 1.5 sigma</span>'
        "<span>bars clipped at &plusmn;4 sigma</span>"
        "</div>"
    )
    return (
        '<div class="panel" style="height:100%">'
        '<div class="panel-title"><h3>Feature audit</h3><span>top 10 &middot; z vs train hosts</span></div>'
        f'<div class="audit">{"".join(rows)}</div>'
        f"{legend}</div>"
    )


def render_explorer(bundle: dict) -> None:
    metrics = bundle["metrics"]
    metadata = bundle["metadata"]
    stars = bundle["stars"]
    predictions = bundle["predictions"]
    window_predictions = bundle["window_predictions"]
    windows = bundle["windows"]
    curves = bundle["curves"]
    model_metrics = metrics["models"]

    md(
        '<div style="margin:6px 0 12px">'
        '<div class="kicker" style="font:600 10px \'JetBrains Mono\',monospace;letter-spacing:.16em;'
        'text-transform:uppercase;color:var(--cyan)">SIGNAL EXPLORER</div>'
        "<h2 style=\"font:600 26px/1.15 'Sora',sans-serif;letter-spacing:-.025em;color:#f1f5fc;margin:6px 0 4px\">"
        "Open a star. Read its evidence.</h2>"
        '<p style="font-size:13.5px;color:#93a5c2;line-height:1.6;margin:0;max-width:80ch">'
        "Each star below is a real Kepler long-cadence quarter. Pick a cohort, choose a target, then move the "
        "window slider to see what the blind BLS search, the 22-feature logistic model and the window CNN see."
        "</p></div>"
    )

    filter_labels = ["All cohorts", "Confirmed hosts", "KOI false positives", "Quiet stars"]
    filter_map = {
        "All cohorts": None,
        "Confirmed hosts": "host",
        "KOI false positives": "false_positive",
        "Quiet stars": "quiet",
    }
    control_col, select_col = st.columns([1.25, 1.75], vertical_alignment="bottom")
    with control_col:
        choice = st.segmented_control(
            "Cohort filter",
            filter_labels,
            default="All cohorts",
            key="explorer_cohort",
            label_visibility="visible",
        )
    group = filter_map.get(choice or "All cohorts")
    frame = _ordered(stars)
    if group is not None:
        frame = frame[frame["group"] == group].reset_index(drop=True)
    labels = [_option_label(row) for _, row in frame.iterrows()]
    default_target = "KIC 11804465"
    default_index = next(
        (i for i, label in enumerate(labels) if label.startswith(default_target + "  ")), 0
    )
    with select_col:
        selected_label = st.selectbox(
            "Kepler target",
            labels,
            index=default_index,
            key=f"explorer_target_{group or 'all'}",
        )
    target = selected_label.split("  \u00b7  ")[0]
    star = stars.loc[stars["target"] == target].iloc[0]
    position = int(stars.index[stars["target"] == target][0])
    pred = predictions.loc[predictions["target"] == target].iloc[0]
    cohort = COHORTS[str(star["group"])]
    color = cohort["color"]

    curve_mask = curves["star_index"] == position
    time = curves["time"][curve_mask].astype(float)
    flux = curves["flux"][curve_mask].astype(float)
    deviation = (flux - 1.0) * 100.0
    baseline_days = float(time.max() - time.min())
    md(_star_card_html(star, pred, model_metrics, baseline_days))

    star_windows = window_predictions.loc[window_predictions["target"] == target].reset_index(
        drop=True
    )
    star_windows = star_windows.sort_values("window_start").reset_index(drop=True)
    window_days = float(metadata["window_days"])
    default_window = int(np.argmax(star_windows["cnn_prob"].to_numpy()))
    slider_col, readout_col = st.columns([1.55, 1.45], vertical_alignment="bottom")
    with slider_col:
        window_number = st.slider(
            "8-day window (in time order)",
            1,
            len(star_windows),
            default_window + 1,
            key=f"explorer_window_{position}",
        )
    window_index = int(window_number) - 1
    ws = float(star_windows.loc[window_index, "window_start"])
    we = ws + window_days
    window_prob = float(star_windows.loc[window_index, "cnn_prob"])
    match = (windows["target"] == target) & np.isclose(windows["window_start"], ws)
    window_vector = windows["x"][np.flatnonzero(match)[0]].astype(float)
    with readout_col:
        state = "above 0.5" if window_prob >= 0.5 else "below 0.5"
        md(
            '<div style="display:flex;justify-content:space-between;gap:12px;align-items:center;'
            "border:1px solid var(--line);border-radius:12px;padding:9px 13px;margin-bottom:13px;"
            "background:rgba(11,18,32,.7);font:500 11px 'JetBrains Mono',monospace;color:#93a5c2\">"
            f"<span>Window {window_index + 1:02d}/{len(star_windows):02d} &nbsp;&middot;&nbsp; BKJD {ws:.1f} &rarr; {we:.1f}</span>"
            f'<span style="color:{AMBER if window_prob >= 0.5 else "#93a5c2"}">CNN p {window_prob:.3f} &middot; {state}</span>'
            "</div>"
        )

    # Full-quarter light curve with the selected window highlighted.
    md(
        '<div class="chart-title"><h3>Full-quarter light curve</h3>'
        f"<span>Kepler long cadence &middot; {fmt_int(len(time))} points &middot; selected window shaded</span></div>"
    )
    fig = base_figure(height=295, margin={"l": 6, "r": 10, "t": 10, "b": 4})
    fig.add_vrect(
        x0=ws,
        x1=we,
        fillcolor="rgba(255,180,84,.10)",
        line_width=1,
        line_color="rgba(255,180,84,.55)",
        line_dash="dot",
        layer="below",
    )
    fig.add_trace(
        go.Scattergl(
            x=time,
            y=deviation,
            mode="lines",
            line={"color": color, "width": 1.15},
            name="Flux",
            hovertemplate="BKJD %{x:.2f}<br>flux &minus; 1: %{y:.3f}%<extra></extra>",
        )
    )
    fig.update_layout(showlegend=False, xaxis_title="BKJD (days)", yaxis_title="flux \u2212 1 (%)")
    show_chart(fig, key="explorer_full")

    # Selected window, phase fold and feature audit.
    left, middle, right = st.columns([1.02, 1.02, 0.84])
    with left:
        md(
            '<div class="chart-title"><h3>Selected window</h3>'
            "<span>512 bins &middot; median / MAD standardised</span></div>"
        )
        fig = base_figure(height=292, margin={"l": 6, "r": 8, "t": 8, "b": 4})
        fig.add_hline(y=0.0, line_width=1, line_color="rgba(126,156,214,.22)", line_dash="dot")
        fig.add_trace(
            go.Scatter(
                x=np.linspace(0.0, window_days, len(window_vector)),
                y=window_vector,
                mode="lines",
                line={"color": color, "width": 1.6},
                hovertemplate="t = %{x:.2f} d<br>robust z = %{y:.2f}<extra></extra>",
            )
        )
        fig.update_layout(
            showlegend=False, xaxis_title="days into window", yaxis_title="robust z-score"
        )
        show_chart(fig, key="explorer_window_chart")

    with middle:
        period = float(star["bls_period"])
        t0 = float(star["bls_t0"])
        duration = float(star["bls_duration"])
        phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
        edges = np.linspace(-0.5, 0.5, 181)
        bin_index = np.clip(np.digitize(phase, edges) - 1, 0, len(edges) - 2)
        centers = 0.5 * (edges[:-1] + edges[1:])
        binned = np.array(
            [
                np.median(deviation[bin_index == k]) if np.any(bin_index == k) else np.nan
                for k in range(len(centers))
            ],
            dtype=float,
        )
        md(
            '<div class="chart-title"><h3>Phase-folded curve</h3>'
            f"<span>blind BLS period {period:.4f} d</span></div>"
        )
        fig = base_figure(height=292, margin={"l": 6, "r": 8, "t": 8, "b": 4})
        fig.add_vrect(
            x0=-duration / (2.0 * period),
            x1=duration / (2.0 * period),
            fillcolor="rgba(255,180,84,.08)",
            line_width=1,
            line_color="rgba(255,180,84,.45)",
            line_dash="dot",
            layer="below",
        )
        fig.add_trace(
            go.Scattergl(
                x=phase,
                y=deviation,
                mode="markers",
                marker={"size": 2.4, "color": "rgba(147,165,194,.35)"},
                name="Cadences",
                hovertemplate="phase %{x:.3f}<br>flux &minus; 1: %{y:.3f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=centers,
                y=binned,
                mode="lines",
                line={"color": color, "width": 1.8},
                name="Binned median",
                hovertemplate="phase %{x:.3f}<br>median %{y:.3f}%<extra></extra>",
            )
        )
        fig.update_layout(
            showlegend=False,
            xaxis_title="phase (periods from mid-transit)",
            yaxis_title="flux \u2212 1 (%)",
            xaxis_range=[-0.5, 0.5],
        )
        show_chart(fig, key="explorer_phase")

    with right:
        feature_names = list(metadata["feature_names"])
        md(_feature_audit_html(star, stars, feature_names))

    # Window-by-window CNN scan.
    centers_time = star_windows["window_start"].to_numpy(dtype=float) + window_days / 2.0
    probabilities = star_windows["cnn_prob"].to_numpy(dtype=float)
    marker_colors = [AMBER if p >= 0.5 else "#4c6385" for p in probabilities]
    sizes = [10.0] * len(probabilities)
    sizes[window_index] = 16.0
    md(
        '<div class="chart-title"><h3>Window scan</h3>'
        f"<span>{len(probabilities)} overlapping windows &middot; amber when CNN p &ge; 0.5 &middot; ring marks the selected window</span></div>"
    )
    fig = base_figure(height=225, margin={"l": 6, "r": 10, "t": 8, "b": 4})
    fig.add_vrect(
        x0=ws,
        x1=we,
        fillcolor="rgba(255,180,84,.08)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(y=0.5, line_width=1, line_color="rgba(126,156,214,.3)", line_dash="dash")
    fig.add_trace(
        go.Scatter(
            x=centers_time,
            y=probabilities,
            mode="markers",
            marker={
                "size": sizes,
                "color": marker_colors,
                "line": {
                    "color": [
                        "#f2f6fd" if i == window_index else "rgba(7,11,19,.9)"
                        for i in range(len(sizes))
                    ],
                    "width": [2.2 if i == window_index else 1.0 for i in range(len(sizes))],
                },
            },
            customdata=np.column_stack(
                [
                    star_windows["window_start"].to_numpy(),
                    star_windows["window_start"].to_numpy() + window_days,
                ]
            ),
            hovertemplate="window %{customdata[0]:.1f} &rarr; %{customdata[1]:.1f}<br>CNN p = %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="BKJD (window midpoint)",
        yaxis_title="window p",
        yaxis_range=[-0.06, 1.08],
    )
    show_chart(fig, key="explorer_scan")

    md(
        '<div class="note"><b>How to read this view.</b> Labels are catalog dispositions, not proof about any '
        "single window: a confirmed host may have quiet 8-day windows, and a KOI false positive can still show "
        "transit-like dips (odd-even depth differences, secondary eclipses or a V-shape). &ldquo;Quiet&rdquo; "
        "means no KOI in the NASA Exoplanet Archive cumulative table &mdash; not a guarantee of an empty sky. "
        'The feature audit compares this star with the <span class="mono">12 training hosts</span> '
        "using the same 22 features the logistic model sees; bars are clipped at &plusmn;4&sigma;.</div>"
    )
