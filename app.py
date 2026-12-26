"""Explore the measured 48-star benchmark and run isolated transit injections."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from exoplanet_finder import __version__
from exoplanet_finder.benchmark import render_benchmark
from exoplanet_finder.explorer import render_explorer
from exoplanet_finder.lab import render_lab
from exoplanet_finder.ui import (
    AMBER,
    COHORTS,
    CORAL,
    FONT_MONO,
    MODELS,
    base_figure,
    esc,
    fmt,
    fmt_int,
    footer_html,
    hero_eyebrow,
    inject_theme,
    md,
    section_head,
    show_chart,
    sparkline_svg,
    tag,
    topbar_html,
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(
    page_title="Kepler Vetting Console \u00b7 Exoplanet Finder",
    page_icon="\u25d0",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()


@st.cache_data(show_spinner=False)
def load_bundle() -> dict:
    paths = {
        "metrics": REPORTS / "metrics.json",
        "metadata": PROCESSED / "metadata.json",
        "stars": PROCESSED / "stars.csv",
        "predictions": REPORTS / "star_predictions.csv",
        "window_predictions": REPORTS / "window_predictions.csv",
    }
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing processed artifacts: " + ", ".join(missing) + ". Run the pipeline first."
        )
    bundle: dict = {
        "metrics": json.loads(paths["metrics"].read_text(encoding="utf-8")),
        "metadata": json.loads(paths["metadata"].read_text(encoding="utf-8")),
        "stars": pd.read_csv(paths["stars"]),
        "predictions": pd.read_csv(paths["predictions"]),
        "window_predictions": pd.read_csv(paths["window_predictions"]),
    }
    with np.load(PROCESSED / "windows.npz", allow_pickle=False) as archive:
        bundle["windows"] = {key: np.asarray(archive[key]) for key in archive.files}
    with np.load(PROCESSED / "curves.npz", allow_pickle=False) as archive:
        bundle["curves"] = {key: np.asarray(archive[key]) for key in archive.files}
    return bundle


try:
    BUNDLE = load_bundle()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

METRICS = BUNDLE["metrics"]
METADATA = BUNDLE["metadata"]
STARS = BUNDLE["stars"]
PREDICTIONS = BUNDLE["predictions"]
WINDOW_PREDICTIONS = BUNDLE["window_predictions"]
WINDOWS = BUNDLE["windows"]
CURVES = BUNDLE["curves"]
MODEL_METRICS = METRICS["models"]


# --------------------------------------------------------------------------- overview pieces
def _specimen_window(target: str) -> tuple[np.ndarray, float]:
    rows = WINDOW_PREDICTIONS.loc[WINDOW_PREDICTIONS["target"] == target]
    best = rows.loc[rows["cnn_prob"].idxmax()]
    start = float(best["window_start"])
    match = (WINDOWS["target"] == target) & np.isclose(WINDOWS["window_start"], start)
    vector = WINDOWS["x"][np.flatnonzero(match)[0]].astype(float)
    return vector, start


def _specimen_html() -> str:
    host_rows = STARS[(STARS["group"] == "host") & (STARS["split"] == "test")].sort_values("kepid")
    fp_rows = STARS[(STARS["group"] == "false_positive") & (STARS["split"] == "test")].sort_values(
        "kepid"
    )
    host_target = (
        "KIC 11804465"
        if "KIC 11804465" in set(host_rows["target"])
        else str(host_rows.iloc[0]["target"])
    )
    fp_target = (
        "KIC 3335813" if "KIC 3335813" in set(fp_rows["target"]) else str(fp_rows.iloc[0]["target"])
    )
    parts: list[str] = []
    for target, cohort, color, css in (
        (host_target, "host", AMBER, ""),
        (fp_target, "false_positive", CORAL, " coral"),
    ):
        vector, _ = _specimen_window(target)
        pred = PREDICTIONS.loc[PREDICTIONS["target"] == target].iloc[0]
        label = COHORTS[cohort]["label"]
        parts.append(
            '<div class="spec-row">'
            '<div class="spec-top">'
            f'<div class="spec-name{css}">{esc(label)} &middot; <b>{esc(target)}</b></div>'
            f'<div class="spec-prob" style="color:{color}">CNN star p {float(pred["cnn_prob"]):.3f}</div>'
            "</div>"
            f"{sparkline_svg(vector, color, height=64)}"
            "</div>"
        )
    return (
        '<div class="specimen">'
        '<div class="specimen-head"><span>Real signal specimens</span>'
        '<span class="live">Test split &middot; window &uarr; CNN p</span></div>'
        + "".join(parts)
        + '<div class="specimen-foot">'
        "The most host-like 8-day window of each held-out star, plotted as its 512-bin robust z-score. "
        "Wide dips are transit candidates; the CNN still ranks both hosts above the false positive."
        "</div></div>"
    )


def _hero_html() -> str:
    return (
        '<section class="hero">'
        '<div class="hero-copy">'
        + hero_eyebrow(f"Kepler transit vetting benchmark · v{__version__}")
        + '<h1 class="display">Separating real transits<br><span>from look-alikes.</span></h1>'
        '<p class="lede">48 Kepler stars, one full quarter each, a blind Box Least Squares search and three '
        "rungs of models &mdash; judged only on stars that neither the scaler, the logistic fit nor the "
        "network ever saw.</p>"
        '<div class="chip-row">'
        '<span class="chip">NASA Exoplanet Archive TAP</span>'
        '<span class="chip">MAST Kepler long-cadence</span>'
        '<span class="chip">Star-level holdout &middot; 24 / 12 / 12</span>'
        "</div></div>" + _specimen_html() + "</section>"
    )


def _stats_html() -> str:
    cnn = MODEL_METRICS["cnn_window"]
    logistic = MODEL_METRICS["feature_logistic"]
    stats = [
        (
            "48",
            "",
            "Kepler stars &middot; 3 cohorts",
            "24 confirmed hosts &middot; 12 KOI false positives &middot; 12 quiet (no KOI)",
        ),
        (
            fmt_int(METRICS["dataset"]["windows"]),
            "",
            "8-day windows",
            "512 bins each &middot; 4-day stride &middot; 21&ndash;22 windows per star",
        ),
        (
            fmt_int(cnn["parameters"]),
            "",
            "CNN parameters",
            f"Four-block 1D CNN &middot; early-stopped at epoch {cnn['best_epoch']} of {cnn['epochs_run']}",
        ),
        (
            fmt(cnn["test"]["roc_auc"]),
            " accent",
            "CNN test ROC-AUC",
            f"n = 12 test stars &middot; validation {fmt(cnn['validation']['roc_auc'])} "
            f"(logistic {fmt(logistic['validation']['roc_auc'])})",
        ),
    ]
    tiles = "".join(
        '<div class="stat">'
        f'<div class="stat-value{cls}">{value}</div>'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-sub">{sub}</div>'
        "</div>"
        for value, cls, label, sub in stats
    )
    return f'<div class="stats">{tiles}</div>'


def _barcell(value: float | None, color: str) -> str:
    if value is None:
        return "\u2014"
    width = max(min(float(value), 1.0), 0.0) * 100.0
    return (
        f'<div class="barcell"><span>{fmt(value)}</span>'
        f'<span class="bar"><i style="width:{width:.1f}%;background:{color}"></i></span></div>'
    )


def _leaderboard_html() -> str:
    rows_spec: list[tuple[str, str, str]] = []
    for key in ("bls_baseline", "feature_logistic", "cnn_window", "constant"):
        meta = MODELS[key]
        entry = MODEL_METRICS[key]
        val, test = entry["validation"], entry["test"]
        row_class = "best" if key == "feature_logistic" else ("dim" if key == "constant" else "")
        if key == "feature_logistic":
            badge = tag("best test bal. acc.", "best")
        elif key == "cnn_window":
            badge = tag("tied test AUC", "neutral")
        elif key == "bls_baseline":
            badge = tag("no training", "neutral")
        else:
            badge = tag("reference", "neutral")
        rows_spec.append(
            (
                row_class,
                f'<td><span class="model-name"><span class="swatch" style="background:{meta["color"]}"></span>'
                f'{esc(meta["label"])}</span> {badge}<div class="model-desc">{esc(meta["desc"])}</div></td>',
                f"<td>{_barcell(val['roc_auc'], meta['color'])}</td>"
                f"<td>{_barcell(test['roc_auc'], meta['color'])}</td>"
                f"<td>{fmt(test['pr_auc'])}</td>"
                f"<td>{fmt(test['balanced_accuracy'])}</td>"
                f"<td>{fmt(test['brier'])}</td>"
                f"<td>{fmt(test['ece'])}</td>",
            )
        )
    body = "".join(
        f'<tr class="{row_class}">{first}{rest}</tr>' for row_class, first, rest in rows_spec
    )
    return (
        '<div class="table-wrap"><table class="rank">'
        "<thead><tr>"
        "<th>Model</th><th>Val ROC-AUC</th><th>Test ROC-AUC</th><th>Test PR-AUC</th>"
        "<th>Test bal. acc.</th><th>Test Brier</th><th>Test ECE</th>"
        "</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def _bls_figure() -> go.Figure:
    fig = base_figure(height=356, margin={"l": 6, "r": 12, "t": 34, "b": 6})
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.15, 0.15, len(STARS))
    row_for = {"quiet": 0.0, "false_positive": 1.0, "host": 2.0}
    for group in ("host", "false_positive", "quiet"):
        mask = (STARS["group"] == group).to_numpy()
        part = STARS.loc[mask]
        fig.add_trace(
            go.Scatter(
                x=part["bls_power"].to_numpy(dtype=float),
                y=row_for[group] + jitter[mask],
                mode="markers",
                marker={
                    "color": COHORTS[group]["color"],
                    "size": 9,
                    "opacity": 0.9,
                    "line": {"width": 1, "color": "rgba(7,11,19,.85)"},
                },
                name=COHORTS[group]["label"],
                customdata=np.column_stack([part["target"].to_numpy(), part["split"].to_numpy()]),
                hovertemplate="%{customdata[0]} &middot; %{customdata[1]}<br>blind BLS power %{x:.1f}<extra></extra>",
            )
        )
    test_mask = (STARS["split"] == "test").to_numpy()
    test = STARS.loc[test_mask]
    fig.add_trace(
        go.Scatter(
            x=test["bls_power"].to_numpy(dtype=float),
            y=[row_for[g] for g in test["group"]] + jitter[test_mask],
            mode="markers",
            marker={
                "symbol": "diamond-open",
                "size": 15,
                "color": "#f2f6fd",
                "line": {"width": 1.5},
            },
            name="test star (held out)",
            hoverinfo="skip",
        )
    )
    threshold = float(MODEL_METRICS["bls_baseline"]["threshold"])
    fig.add_vline(x=threshold, line_width=1, line_dash="dash", line_color="rgba(255,180,84,.5)")
    fig.add_annotation(
        x=math.log10(threshold),
        y=2.72,
        xref="x",
        yref="y",
        text=f"BLS val. threshold {threshold:.1f}",
        showarrow=False,
        font={"family": FONT_MONO, "size": 10, "color": AMBER},
        bgcolor="rgba(7,11,19,.78)",
        bordercolor="rgba(255,180,84,.3)",
        borderpad=4,
    )
    quiet = STARS.loc[STARS["group"] == "quiet"].sort_values("bls_power", ascending=False).iloc[0]
    q_idx = int(quiet.name)
    fig.add_annotation(
        x=float(quiet["bls_power"]),
        y=float(jitter[q_idx]),
        xref="x",
        yref="y",
        text=f"{quiet['target']} &middot; &lsquo;quiet&rsquo;, power {float(quiet['bls_power']):.0f}",
        showarrow=True,
        arrowhead=2,
        arrowwidth=1,
        arrowcolor="rgba(233,239,250,.55)",
        ax=-118,
        ay=-38,
        font={"family": FONT_MONO, "size": 10, "color": "#dfe8f6"},
        bgcolor="rgba(7,11,19,.82)",
        bordercolor="rgba(126,156,214,.3)",
        borderpad=4,
    )
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.05,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 10.5, "color": "#a9b8d0"},
        },
        xaxis_title="blind BLS peak SNR (log scale)",
        yaxis={
            "tickvals": [0.0, 1.0, 2.0],
            "ticktext": ["Quiet", "KOI false positive", "Confirmed host"],
            "range": [-0.55, 2.85],
            "gridcolor": "rgba(126,156,214,.07)",
            "tickfont": {"family": FONT_MONO, "size": 10.5, "color": "#8ea3c0"},
        },
    )
    fig.update_xaxes(
        type="log",
        range=[math.log10(4.5), math.log10(780)],
        tickvals=[5, 10, 20, 50, 100, 200, 500],
        ticktext=["5", "10", "20", "50", "100", "200", "500"],
    )
    return fig


def _field_notes_html() -> str:
    test_hosts = STARS[(STARS["split"] == "test") & (STARS["group"] == "host")]
    test_fps = STARS[(STARS["split"] == "test") & (STARS["group"] == "false_positive")]
    quiet = STARS.loc[STARS["group"] == "quiet"].sort_values("bls_power", ascending=False).iloc[0]
    val = MODEL_METRICS["feature_logistic"]["validation_subgroups"]
    n_val_fp = int(METRICS["splits"]["validation"]["false_positives"])
    flagged = int(round(val["false_positive_rate_on_koi_false_positives"] * n_val_fp))
    p_value = float(MODEL_METRICS["feature_logistic"]["test"]["roc_auc_permutation_p"])
    notes = [
        (
            "01 / The look-alikes",
            "False positives look like transits, not noise",
            f"On the test split the median blind BLS power of KOI false positives is "
            f"<b>{test_fps['bls_power'].median():.1f}</b>, close to <b>{test_hosts['bls_power'].median():.1f}</b> "
            "for confirmed hosts, and their depths overlap. On validation, both learned models still called "
            f"<b>{flagged} of {n_val_fp}</b> KOI false positives hosts. Amplitude alone is not enough; "
            "odd&ndash;even depth and secondary-eclipse checks are what separate the classes.",
        ),
        (
            "02 / The pseudo-label",
            "&ldquo;Quiet&rdquo; is catalog absence, not proof",
            f"<b>{esc(quiet['target'])}</b> ({esc(quiet['split'])}, no KOI in the cumulative table) still yields "
            f"blind BLS power <b>{float(quiet['bls_power']):.1f}</b> at depth "
            f"<b>{fmt_int(float(quiet['bls_depth_ppm']))} ppm</b>. A no-KOI label does not guarantee an empty sky; "
            "the quiet cohort is a pseudo-label with its own false negatives.",
        ),
        (
            "03 / The small sample",
            f"{int(METRICS['splits']['test']['stars'])} test stars, wide uncertainty",
            f"A perfect ranking of 6 hosts against 6 negatives gives an exact one-sided permutation "
            f"p = <b>{p_value:.4f}</b> (1 in 924 label permutations) &mdash; encouraging, but the validation "
            f"ROC-AUC of <b>{fmt(MODEL_METRICS['feature_logistic']['validation']['roc_auc'])}</b> (logistic) and "
            f"<b>{fmt(MODEL_METRICS['cnn_window']['validation']['roc_auc'])}</b> (CNN) shows how much one split "
            "matters. Read the test score as a signal, not proof.",
        ),
    ]
    cards = "".join(
        f'<div class="field-note"><div class="num">{num}</div><h4>{title}</h4><p>{body}</p></div>'
        for num, title, body in notes
    )
    return f'<div class="field-notes">{cards}</div>'


def _pipeline_html() -> str:
    steps = [
        (
            "01",
            "Download",
            "NASA Exoplanet Archive TAP selects 48 stars; one full long-cadence Kepler quarter per star "
            "is cleaned and flattened from MAST via lightkurve.",
        ),
        (
            "02",
            "Blind search",
            "Box Least Squares over 0.8&ndash;10 d (a grid based on observation span, 7 durations, SNR objective) finds a period, "
            "depth and epoch without ever reading the catalog period.",
        ),
        (
            "03",
            "Represent",
            "22 star-level features from the blind ephemeris, phase profile and harmonic fit; plus 1,014 "
            "overlapping 8-day windows binned to 512 and self-standardised.",
        ),
        (
            "04",
            "Benchmark",
            "BLS peak SNR, class-balanced L2 logistic regression and a four-block 1D CNN share one "
            "validation-selected threshold rule and a constant-0.5 chance reference.",
        ),
    ]
    return (
        '<div class="pipeline">'
        + "".join(
            f'<div class="pipe-step"><div class="n">{n}</div><h4>{title}</h4><p>{body}</p></div>'
            for n, title, body in steps
        )
        + "</div>"
    )


# --------------------------------------------------------------------------- method tab
def _method_html() -> str:
    steps = [
        (
            "01",
            "Select the 48 stars",
            "NASA Exoplanet Archive TAP (<code>cumulative</code>, <code>keplerstellar</code>): "
            "<b>24 confirmed hosts</b> &mdash; the 24 deepest unique CONFIRMED KOIs with period 1&ndash;8 d, depth "
            "800&ndash;30,000 ppm and Kp 11.5&ndash;14.5; <b>12 KOI false positives</b> &mdash; the first 12 unique "
            "FALSE POSITIVE KOIs by KIC in period 1&ndash;8 d, depth 3,000&ndash;30,000 ppm, Kp 11.5&ndash;14.5; "
            "<b>12 quiet stars</b> &mdash; no-KOI Kepler DR25 stars with Kp 13.2&ndash;14.5, "
            "T<sub>eff</sub> 5,200&ndash;6,200 K, log g 4.1&ndash;4.6.",
        ),
        (
            "02",
            "One real quarter per star",
            "Long-cadence light curves come from MAST/Kepler via lightkurve (preferred quarter Q6; the "
            "downloader falls back to the next available full quarter when a candidate lacks one). Each curve is "
            "cleaned with <code>remove_nans</code>, median-normalised, 10&sigma; outlier-clipped and flattened with "
            "a 401-cadence Savitzky&ndash;Golay filter. Typical baseline: ~90 days, 4,108&ndash;4,486 cadences.",
        ),
        (
            "03",
            "Window and blind-search features",
            "Each quarter is cut into overlapping <b>8-day windows every 4 days</b> (21&ndash;22 per star), binned "
            "to 512 uniform bins and standardised by its own median and MAD. Separately, a blind BLS search "
            "(&lambda;&nbsp;0.8&ndash;10&nbsp;d, frequency factor 20, variable grid size, 7 durations "
            "0.03&ndash;0.22&nbsp;d, constant dy = &sigma; of first differences / &radic;2) produces the ephemeris "
            "for 22 star-level features: depth, SNR, odd&ndash;even and secondary tests, harmonic sinusoid fit, "
            "phase-profile shape and variability.",
        ),
        (
            "04",
            "Three rungs, one chance reference",
            "<b>BLS SNR</b>: raw peak power, no training. <b>Feature logistic</b>: StandardScaler (fit on training "
            "stars only) + class-balanced L2 logistic regression, C chosen from {0.01, 0.03, 0.1, 0.3, 1, 3, 10} by "
            "validation ROC-AUC (selected C = 0.01). <b>Window CNN</b>: four convolutional blocks "
            "(16/32/48/48 channels, batch norm, dropout 0.3, 24,529 parameters) over single 512-bin windows; "
            "star probability = unweighted mean of window probabilities; early stopping on validation star "
            "ROC-AUC (best epoch 24 of 39).",
        ),
        (
            "05",
            "One verdict rule",
            "All models use the threshold that maximises balanced accuracy on the 12 validation stars; ties go to "
            "higher F1, then the midpoint of the winning threshold interval. Test stars (12) are scored once at the "
            "end. Exact permutation p-values (924 label assignments for 6 vs 6) are reported next to ROC-AUC so a "
            "perfect small-sample score is not over-read.",
        ),
    ]
    step_html = "".join(
        f'<div class="step-item"><div class="sn">{n}</div><div><h4>{title}</h4><p>{body}</p></div></div>'
        for n, title, body in steps
    )
    checks = [
        (
            "Star-level split",
            "Stratified by cohort 50/25/25 with seed 42; zero stars shared across splits.",
        ),
        (
            "Scaler on train only",
            "Means and standard deviations for the logistic pipeline never see validation or test.",
        ),
        (
            "C on validation only",
            "Regularisation strength chosen on validation ROC-AUC; test never consulted.",
        ),
        (
            "CNN early stop on val",
            "Epoch chosen by validation star ROC-AUC (tie: lower val star BCE); patience 15.",
        ),
        (
            "One threshold rule",
            "Max validation balanced accuracy, tie F1, midpoint &mdash; identical for every model.",
        ),
        (
            "Test scored once",
            "Star scores, thresholds and predictions were written once and committed.",
        ),
        (
            "No catalog period input",
            "BLS is blind; catalog period and depth are display metadata only.",
        ),
        (
            "Labels are explicit",
            "Host = CONFIRMED KOI; negative = KOI FALSE POSITIVE or no KOI in cumulative.",
        ),
    ]
    check_html = "".join(
        f'<div class="check"><span class="tick">&#10003;</span><div><b>{title}</b>{body}</div></div>'
        for title, body in checks
    )
    val = MODEL_METRICS["feature_logistic"]["validation"]
    test = MODEL_METRICS["feature_logistic"]["test"]
    cnn = MODEL_METRICS["cnn_window"]
    limits = [
        (
            "Small sample",
            "48 stars total and 12 test stars (6 hosts, 3 KOI false positives, 3 quiet). One star moves a cohort "
            "rate by 1/6 or 1/3, so exact permutation p-values are reported and validation is shown next to test.",
        ),
        (
            "Catalog labels, not injected truth",
            "&ldquo;Quiet&rdquo; is the absence of a KOI in the cumulative table, not proof of no transit. "
            "KIC 3342210 (quiet, validation) shows a 10,669 ppm blind BLS signal; KOI false positives are also a "
            "mixed class of eclipsing binaries, blends and odd&ndash;even impostors.",
        ),
        (
            "One quarter, one cadence",
            "Each star contributes a single long-cadence quarter (~90 days). There is no multi-quarter stitching, "
            "short-cadence photometry, centroid or pixel-level vetting, and no transit injection&ndash;recovery study.",
        ),
        (
            "Ranks well, not calibrated",
            f"The logistic model has perfect test ranking but test ECE {fmt(test['ece'])} (validation ECE "
            f"{fmt(val['ece'])}); the CNN test ECE is {fmt(cnn['test']['ece'])}. Treat outputs as review-priority "
            "scores rather than literal probabilities of a planet.",
        ),
        (
            "Window metrics are secondary",
            "Windows inherit their star's catalog label, so a host's 8-day window may contain no transit. CNN "
            f"window ROC-AUC (validation {fmt(cnn['window_level_secondary']['validation']['roc_auc'])}, test "
            f"{fmt(cnn['window_level_secondary']['test']['roc_auc'])}) is descriptive, never used for selection.",
        ),
        (
            "Not a discovery claim",
            "No new planet is claimed and no telescope follow-up should be triggered from these scores. This is a "
            "research benchmark. Recovery tests a simulated dip after flattening. It cannot measure "
            "preprocessing losses or the search completeness of a multi-quarter sample.",
        ),
    ]
    limit_html = "".join(
        f'<div class="limit"><b>{title}</b><span>{body}</span></div>' for title, body in limits
    )
    descriptions = METADATA.get("feature_descriptions", {})
    features = "".join(
        f'<div class="feat"><code>{esc(name)}</code><span>{esc(descriptions.get(name, ""))}</span></div>'
        for name in METADATA["feature_names"]
    )
    commands = (
        "uv sync --locked --extra dev --python 3.11\n"
        "uv run --locked python scripts/download_data.py\n"
        "uv run --locked python scripts/build_features.py\n"
        "uv run --locked python scripts/train_models.py\n"
        "uv run --locked python scripts/make_report.py\n"
        "uv run --locked streamlit run app.py"
    )
    return (
        section_head(
            "METHOD",
            "From archive to verdict",
            "Every step below is implemented in <code style=\"font-family:'JetBrains Mono',monospace;color:var(--cyan)\">src/exoplanet_finder</code> "
            "and <code style=\"font-family:'JetBrains Mono',monospace;color:var(--cyan)\">scripts/</code>; rerun it with the commands at the bottom.",
        )
        + '<div class="method-grid">'
        f'<div class="step-list">{step_html}</div>'
        '<div style="display:flex;flex-direction:column;gap:12px">'
        '<div class="panel"><div class="panel-title"><h3>Leakage controls</h3><span>what is fitted where</span></div>'
        f'<div class="checks" style="margin-top:10px">{check_html}</div></div>'
        '<div class="panel"><div class="panel-title"><h3>Provenance &amp; reproduce</h3><span>snapshot &middot; seed 42</span></div>'
        '<p class="body">Committed artifacts: <b>data/processed</b> (catalog, stars, windows, curves, metadata), '
        "<b>models</b> (feature_logistic.joblib, transit_cnn.pt) and <b>reports</b> (metrics.json, predictions, "
        "coefficients, training history, PDF). The app reads them offline.</p>"
        f'<div class="cmd">{commands}</div>'
        '<p class="body">Sources: NASA Exoplanet Archive TAP (<code>cumulative</code>, <code>keplerstellar</code>); '
        "MAST/Kepler long-cadence light curves via lightkurve; Astropy BoxLeastSquares.</p></div>"
        "</div></div>"
        + section_head(
            "FEATURE DICTIONARY",
            "22 signals per star",
            "All computed from the blind BLS ephemeris, the phase profile and the full-quarter flux. "
            "Catalog period and depth are never model inputs.",
        )
        + f'<div class="panel"><div class="feat-grid">{features}</div></div>'
        + section_head(
            "LIMITS", "What this benchmark does not prove", "Read these before quoting any number."
        )
        + '<div class="panel">'
        + limit_html
        + "</div>"
    )


# --------------------------------------------------------------------------- layout
md(topbar_html(f"v{__version__}"))
explorer_tab, recovery_tab, bench_tab, overview_tab, method_tab = st.tabs(
    ["Signals", "Recovery", "Scores", "Overview", "Method"],
    key="view",
    on_change="rerun",
    bind="query-params",
)


def render_overview():
    md(_hero_html())
    md(_stats_html())
    md(
        section_head(
            "HELD-OUT BENCHMARK",
            "Four rungs, one shared threshold rule",
            "Star-level test split, n = 12 (6 hosts &middot; 3 KOI false positives &middot; 3 quiet)<br>"
            "Thresholds fixed on the 12 validation stars &middot; test stars scored once",
        )
    )
    md(_leaderboard_html())
    md(
        '<div class="note"><b>Read the perfect test score carefully.</b> Both learned models rank all 6 hosts above '
        "all 6 negatives on test (ROC-AUC 1.000, exact one-sided permutation p = 0.0011 for 6 vs 6). Validation "
        "tells a harder story &mdash; ROC-AUC 0.583 for the logistic model and 0.667 for the CNN &mdash; and at the "
        "CNN&rsquo;s validation-selected threshold (0.188) four of six test negatives are still flagged, so its "
        "test balanced accuracy is 0.667. With 12 test stars, treat the test column as a small-sample confirmation, "
        "not proof of generalization.</div>"
    )
    md(
        section_head(
            "SIGNAL &amp; NOISE",
            "Where the separation comes from",
            "Blind BLS peak SNR per star &middot; data/processed/stars.csv<br>"
            "Diamonds mark held-out test stars",
        )
    )
    left, right = st.columns([1.18, 0.82])
    with left:
        show_chart(_bls_figure(), key="overview_bls")
    with right:
        md(_field_notes_html())

    md(
        section_head(
            "PIPELINE",
            "How the verdict is built",
            "Four stages, all reproducible from public NASA data",
        )
    )
    md(_pipeline_html())


if explorer_tab.open:
    with explorer_tab:
        render_explorer(BUNDLE)
elif recovery_tab.open:
    with recovery_tab:
        render_lab(BUNDLE)
elif bench_tab.open:
    with bench_tab:
        render_benchmark(BUNDLE)
elif overview_tab.open:
    with overview_tab:
        render_overview()
elif method_tab.open:
    with method_tab:
        md(_method_html())
md(footer_html())
