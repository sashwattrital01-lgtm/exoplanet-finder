"""Visualize blind recovery of an artificial transit on measured Kepler cadences."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .recovery import Scan, Transit, inject, overlap, scan, verdict
from .ui import AMBER, CYAN, base_figure, show_chart


@st.cache_data(max_entries=36, show_spinner=False)
def cached_scan(time: np.ndarray, flux: np.ndarray) -> Scan:
    # Hash the arrays including all cadences, never key by target name alone.
    return scan(time, flux)


def _fold_figure(time, signal, flux, trial):
    hours = signal.offset(time) * 24
    half_width = min(signal.period * 12, signal.duration * 24 * 2.5)
    edges = np.linspace(-half_width, half_width, 61)
    bins = np.digitize(hours, edges)
    fig = base_figure(height=315)
    for values, label, color in ((flux, "Observed", CYAN), (trial, "With dip", AMBER)):
        ppm = (values - 1) * 1e6
        medians = [
            np.median(ppm[bins == i]) if np.any(bins == i) else np.nan for i in range(1, len(edges))
        ]
        fig.add_trace(
            go.Scatter(
                x=(edges[1:] + edges[:-1]) / 2,
                y=medians,
                name=label,
                mode="lines+markers",
                line=dict(width=2, color=color),
                marker=dict(size=4),
                hovertemplate="%{x:.2f} h · %{y:.0f} ppm<extra>%{fullData.name}</extra>",
            )
        )
    fig.add_vrect(
        x0=-signal.duration * 12,
        x1=signal.duration * 12,
        fillcolor=AMBER,
        opacity=0.08,
        line_width=0,
        layer="below",
    )
    fig.update_layout(
        xaxis_title="Hours from injected center",
        yaxis_title="Median flux offset (ppm)",
        hovermode="x unified",
    )
    return fig


def _spectrum(control: Scan, trial: Scan, signal: Transit):
    fig = base_figure(height=315)
    for result, label, color in ((control, "Observed", CYAN), (trial, "With dip", AMBER)):
        fig.add_trace(
            go.Scattergl(
                x=result.periods,
                y=result.scores,
                mode="lines",
                name=label,
                line=dict(color=color, width=1.2),
                opacity=0.8,
                hovertemplate="%{x:.5f} days · %{y:.2f} SNR<extra>%{fullData.name}</extra>",
            )
        )
    fig.add_vline(x=signal.period, line_color="#c5d2df", line_dash="dot", line_width=1)
    fig.add_trace(
        go.Scatter(
            x=[trial.best.period],
            y=[trial.snr],
            mode="markers",
            marker=dict(
                size=10, color=AMBER, symbol="diamond", line=dict(width=1, color="#fff2dc")
            ),
            showlegend=False,
            hovertemplate="Best fit · %{x:.5f} days<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Trial period (days)", yaxis_title="BLS signal-to-noise")
    return fig


def render_lab(bundle: dict) -> None:
    stars = bundle["stars"]
    curves = bundle["curves"]
    controls = stars.loc[stars.group == "quiet", "target"].tolist()
    st.subheader("Can the search recover your transit?")
    st.caption(
        "Experiment  /  Add a simulated box transit to a copy of a real light curve. The search uses the same settings as the benchmark. It has no access to your chosen period."
    )
    select, rate, depth, duration, phase = st.columns(
        [1.28, 1, 1, 1, 1], vertical_alignment="bottom"
    )
    target = select.selectbox(
        "No-KOI star",
        controls,
        index=controls.index("KIC 2422886"),
        key="control_star",
        bind="query-params",
    )
    period = rate.slider(
        "Period · days", 1.0, 9.5, 3.2, 0.1, key="period_days", bind="query-params"
    )
    ppm = depth.slider("Depth · ppm", 0, 3000, 350, 25, key="depth_ppm", bind="query-params")
    hours = duration.slider(
        "Duration · hours", 1.0, 5.0, 3.0, 0.25, key="duration_hours", bind="query-params"
    )
    fraction = phase.slider(
        "First center · orbit", 0, 95, 25, 5, format="%d%%", key="phase_pct", bind="query-params"
    )
    mask = curves["star_index"] == stars.index[stars.target == target][0]
    time = curves["time"][mask].astype(float)
    flux = curves["flux"][mask].astype(float)
    signal = Transit(period, hours / 24, float(time[0]) + period * fraction / 100)
    trial, inside = inject(time, flux, signal, ppm)
    with st.spinner("Searching the original and modified observations over 0.8–10 days…"):
        before = cached_scan(time, flux)
        after = cached_scan(time, trial) if ppm else before
    outcome = verdict(time, signal, ppm, before.best, after.best)
    status, best, baseline, fit = st.columns([1.35, 1, 1, 1])
    status.metric("Recovery", outcome)
    best.metric("Strongest period", f"{after.best.period:.4f} d")
    baseline.metric("Original peak SNR", f"{before.snr:.2f}")
    fit.metric("New peak SNR", f"{after.snr:.2f}")
    notes = {
        "Recovered": f"The new peak matches the injected period and timing. The fitted dip is {after.depth_ppm:,.0f} ppm deep.",
        "Control only": "Depth is zero. The curves coincide and the search uses the unmodified observations.",
        "Already present": "The original peak already matches the chosen period and timing. This run cannot establish independent recovery.",
        "Timing mismatch": "The strongest period agrees, but the fitted transit misses too many of the injected samples.",
        "Half-period peak": "The strongest period is near half the injected period. An extra dip per orbit would fit this spacing.",
        "Double-period peak": "The strongest period is near twice the input. The fit may be skipping alternate dips.",
        "Different peak": "Another period wins the search. Increase the dip depth or try a different star to see what changes.",
    }
    st.write(notes[outcome])
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**Folded at the input period**")
        show_chart(
            _fold_figure(time, signal, flux, trial),
            key="trial_fold",
            alt="Median observed and modified flux around the simulated transit center.",
        )
        st.caption(
            f"{inside.sum() if ppm else 0:,} of {len(time):,} samples modified. Shading marks the selected transit window."
        )
    with right:
        st.markdown("**Blind period search**")
        show_chart(
            _spectrum(before, after, signal),
            key="trial_spectrum",
            alt=f"Signal-to-noise across the trial periods. Strongest modified peak at {after.best.period:.5f} days.",
        )
        st.caption(
            f"Tested {len(after.periods):,} periods. The dotted line marks your input. The diamond marks the strongest peak."
        )
    st.markdown("**Inspect the fit**")
    table = pd.DataFrame(
        [
            {
                "series": name,
                "period_days": s.period,
                "epoch_bkjd": s.epoch,
                "duration_hours": s.duration * 24,
                "depth_ppm": dep,
                "peak_snr": snr,
                "timing_f1": overlap(time, signal, s) if ppm else None,
            }
            for name, s, dep, snr in [
                ("Injected", signal, ppm, None),
                ("Observed", before.best, before.depth_ppm, before.snr),
                ("With dip", after.best, after.depth_ppm, after.snr),
            ]
        ]
    )
    display = table.round(5).rename(
        columns={
            "series": "Series",
            "period_days": "Period (d)",
            "epoch_bkjd": "Center (BKJD)",
            "duration_hours": "Duration (h)",
            "depth_ppm": "Depth (ppm)",
            "peak_snr": "Peak SNR",
            "timing_f1": "Timing F1",
        }
    )
    st.dataframe(display, hide_index=True, width="stretch", placeholder="—")
    st.caption(
        "Recovery requires a period within 1% and at least 0.50 F1 overlap between the fitted and injected in-transit samples. A matching original peak is flagged separately. No KOI means no listed Kepler Object of Interest. Other signals can still be present."
    )
    st.caption(
        "Box depth is subtracted after flattening. This isolates the search stage and cannot measure losses during preprocessing, establish a population recovery rate or confirm a planet."
    )
    samples = pd.DataFrame(
        {
            "time_bkjd": time,
            "observed_flux": flux,
            "trial_flux": trial,
            "injected": inside & (ppm > 0),
            "fitted_in_transit": after.best.mask(time),
        }
    )
    with st.container(horizontal=True):
        st.download_button(
            "Experiment summary",
            table.assign(target=target, result=outcome).to_csv(index=False),
            f"{target}-recovery.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
        st.download_button(
            "Paired observations",
            samples.to_csv(index=False),
            f"{target}-cadences.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
        grid = pd.DataFrame(
            {"period_days": after.periods, "observed_snr": before.scores, "trial_snr": after.scores}
        )
        st.download_button(
            "Full period search",
            grid.to_csv(index=False),
            f"{target}-periods.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
