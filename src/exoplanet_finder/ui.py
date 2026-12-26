"""Design system and shared rendering helpers for the Kepler Vetting Console."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

INK = "#070b13"
TEXT = "#e9effa"
MUTED = "#93a5c2"
FAINT = "#61738f"
AMBER = "#ffb454"
CYAN = "#5fd4ff"
CORAL = "#ff6b7a"
BLUE = "#6aa9ff"
GREEN = "#7ee2a8"
SLATE = "#8ea3c0"

FONT_SANS = "Inter, 'Segoe UI', sans-serif"
FONT_DISPLAY = "Sora, Inter, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Code', Consolas, monospace"

COHORTS: dict[str, dict[str, str]] = {
    "host": {"label": "Confirmed host", "short": "Host", "color": AMBER},
    "false_positive": {"label": "KOI false positive", "short": "KOI FP", "color": CORAL},
    "quiet": {"label": "Quiet star - no KOI", "short": "Quiet", "color": BLUE},
}
COHORT_ORDER: dict[str, int] = {"host": 0, "false_positive": 1, "quiet": 2}
SPLIT_ORDER: dict[str, int] = {"test": 0, "validation": 1, "train": 2}

MODELS: dict[str, dict[str, Any]] = {
    "bls_baseline": {
        "label": "BLS SNR baseline",
        "short": "BLS",
        "desc": "Blind Box Least Squares peak SNR; no training.",
        "color": SLATE,
        "score_col": "bls_power",
        "probabilities": False,
    },
    "feature_logistic": {
        "label": "22 features + logistic",
        "short": "Logistic",
        "desc": "Standardised BLS, shape and variability features, L2 logistic.",
        "color": CYAN,
        "score_col": "feature_logistic_prob",
        "probabilities": True,
    },
    "cnn_window": {
        "label": "Window 1D CNN",
        "short": "1D CNN",
        "desc": "Four-block 1D CNN over 512-bin windows; star score = mean window probability.",
        "color": AMBER,
        "score_col": "cnn_prob",
        "probabilities": True,
    },
    "constant": {
        "label": "Constant 0.5 (chance)",
        "short": "Chance",
        "desc": "Chance-level reference; no information.",
        "color": "#55657d",
        "score_col": None,
        "probabilities": True,
    },
}

FEATURE_LABELS: dict[str, str] = {
    "log10_bls_depth_ppm": "log depth (ppm)",
    "bls_depth_snr": "depth SNR",
    "bls_period": "BLS period (d)",
    "bls_duration": "duration (d)",
    "bls_duty_cycle": "duty cycle",
    "odd_even_sigma": "odd-even sigma",
    "odd_even_rel": "odd-even rel",
    "secondary_sigma": "secondary sigma",
    "secondary_rel": "secondary rel",
    "harmonic_dll_log": "harmonic DLL",
    "harmonic_amp_ratio": "harmonic amp ratio",
    "log1p_n_transits": "log transits",
    "frac_transits_positive": "transit consistency",
    "v_shape": "V-shape ratio",
    "flat_ratio": "flat-bottom ratio",
    "profile_secondary_rel": "profile secondary",
    "flux_skew": "flux skew",
    "flux_kurtosis": "flux kurtosis",
    "dip_fraction": "dip fraction",
    "log10_flux_std": "log flux std",
    "log10_abs_q01": "log deep dip",
    "log10_diff_rms": "log diff RMS",
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Sora:wght@500;600;700&display=swap');
.stApp {
  --bg: #070b13; --panel: #0d1524; --panel2: #111c30;
  --line: rgba(126,156,214,.16); --line-strong: rgba(126,156,214,.32);
  --text: #e9effa; --muted: #93a5c2; --faint: #61738f;
  --amber: #ffb454; --cyan: #5fd4ff; --coral: #ff6b7a; --blue: #6aa9ff; --green: #7ee2a8;
  background:
    radial-gradient(1100px 520px at 84% -10%, rgba(255,180,84,.11), transparent 62%),
    radial-gradient(900px 520px at -8% 2%, rgba(95,212,255,.09), transparent 58%),
    radial-gradient(700px 500px at 50% 110%, rgba(106,169,255,.06), transparent 60%),
    #070b13 !important;
  color: var(--text);
}
[data-testid="stHeader"] { display: none; }
[data-testid="stToolbar"] { display: none; }
footer { display: none; }
.block-container { max-width: 1400px !important; padding-top: 1.0rem !important; padding-bottom: 2.2rem !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stMarkdown { color: var(--text); }

/* ---------- brand bar ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 18px; padding: 4px 2px 14px; flex-wrap: wrap; }
.brand { display: flex; align-items: center; gap: 12px; }
.brand svg { width: 36px; height: 36px; flex: none; }
.brand-name { font: 600 15px/1.1 'Sora', sans-serif; letter-spacing: -.01em; color: #f3f7fd; }
.brand-sub { font: 500 10px/1.3 'JetBrains Mono', monospace; letter-spacing: .14em; text-transform: uppercase; color: var(--faint); margin-top: 4px; }
.topbar-meta { display: flex; align-items: center; gap: 10px; font: 500 10.5px 'JetBrains Mono', monospace; letter-spacing: .06em; color: var(--faint); }
.topbar-meta .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--green); box-shadow: 0 0 0 4px rgba(126,226,168,.12); }
.topbar-meta .sep { width: 1px; height: 12px; background: var(--line-strong); }

/* ---------- tabs as segmented navigation ---------- */
.stTabs [role="tablist"] { gap: 4px; background: rgba(12,20,35,.78); border: 1px solid var(--line); padding: 5px; border-radius: 15px; width: fit-content; margin-bottom: 6px; display: inline-flex; align-items: center; }
.stTabs [role="tablist"] > div:not([data-testid="stTab"]) { display: none !important; }
.stTabs [data-testid="stTab"] { height: 36px; padding: 0 18px; border-radius: 10px; background: transparent; border: none; display: flex; align-items: center; cursor: pointer; transition: background .15s ease; }
.stTabs [data-testid="stTab"] .react-aria-SelectionIndicator { display: none !important; }
.stTabs [data-testid="stTab"] p { font: 600 13px/1 'Inter', sans-serif !important; letter-spacing: .01em; color: var(--muted) !important; margin: 0; }
.stTabs [data-testid="stTab"][aria-selected="true"] { background: linear-gradient(180deg, rgba(255,180,84,.20), rgba(255,180,84,.07)); box-shadow: inset 0 0 0 1px rgba(255,180,84,.36); }
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: #ffd9a6 !important; }
.stTabs [data-testid="stTab"]:hover p { color: var(--text) !important; }

/* ---------- hero ---------- */
.hero { display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(0, .88fr); gap: 26px; padding: 28px 30px 30px; margin: 12px 0 16px; border: 1px solid var(--line); border-radius: 24px; background: linear-gradient(155deg, rgba(17,28,48,.9), rgba(8,13,24,.94)); position: relative; overflow: hidden; box-shadow: 0 30px 80px rgba(0,0,0,.35); }
.hero:before { content: ""; position: absolute; right: -120px; top: -200px; width: 560px; height: 560px; background: radial-gradient(circle, rgba(255,180,84,.16), transparent 64%); pointer-events: none; }
.hero:after { content: ""; position: absolute; left: 38%; bottom: -220px; width: 520px; height: 520px; background: radial-gradient(circle, rgba(95,212,255,.09), transparent 64%); pointer-events: none; }
.hero > * { position: relative; z-index: 1; }
.hero-copy { display: flex; flex-direction: column; justify-content: center; min-width: 0; }
.eyebrow { display: flex; align-items: center; gap: 10px; font: 600 10.5px 'JetBrains Mono', monospace; letter-spacing: .16em; text-transform: uppercase; color: var(--amber); }
.eyebrow .pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--amber); box-shadow: 0 0 0 4px rgba(255,180,84,.14); }
.eyebrow.cyan { color: var(--cyan); }
.eyebrow.cyan .pulse { background: var(--cyan); box-shadow: 0 0 0 4px rgba(95,212,255,.14); }
h1.display { font-family: 'Sora', 'Inter', sans-serif; font-weight: 600; font-size: clamp(2.25rem, 3.7vw, 3.5rem); line-height: 1.04; letter-spacing: -.035em; margin: 14px 0 14px; color: #f4f7fd; }
h1.display span { background: linear-gradient(92deg, #ffe3ba, #ffb454 55%, #ff8a5c); -webkit-background-clip: text; background-clip: text; color: transparent; }
.lede { font-size: 16px; line-height: 1.62; color: #a9b8d0; max-width: 62ch; margin: 0 0 18px; }
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { font: 500 10.5px 'JetBrains Mono', monospace; letter-spacing: .02em; padding: 6px 10px; border-radius: 999px; border: 1px solid var(--line); background: rgba(13,22,38,.66); color: #b7c6dd; white-space: nowrap; }

/* ---------- specimen card ---------- */
.specimen { border: 1px solid var(--line); border-radius: 18px; background: rgba(5,9,17,.66); padding: 15px 16px 12px; display: flex; flex-direction: column; gap: 9px; min-width: 0; }
.specimen-head { display: flex; justify-content: space-between; align-items: center; font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .14em; text-transform: uppercase; color: var(--faint); }
.specimen-head .live { color: var(--cyan); }
.spec-row { padding-top: 2px; }
.spec-top { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 3px; }
.spec-name { font: 600 11.5px 'Inter', sans-serif; color: #dbe5f5; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.spec-name b { color: var(--amber); font-weight: 600; }
.spec-name.coral b { color: var(--coral); }
.spec-prob { font: 600 11.5px 'JetBrains Mono', monospace; white-space: nowrap; }
.specimen svg { width: 100%; height: 68px; display: block; }
.specimen-foot { font: 400 10px/1.5 'JetBrains Mono', monospace; color: var(--faint); border-top: 1px solid var(--line); padding-top: 9px; }

/* ---------- stat strip ---------- */
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0 0 8px; }
.stat { border: 1px solid var(--line); border-radius: 17px; padding: 15px 16px 13px; background: linear-gradient(180deg, rgba(16,27,46,.8), rgba(10,17,30,.8)); min-width: 0; }
.stat-value { font: 600 28px/1.05 'Sora', sans-serif; letter-spacing: -.02em; color: #f2f6fd; }
.stat-value.accent { color: var(--amber); }
.stat-value small { font: 500 12px 'JetBrains Mono', monospace; color: var(--faint); margin-left: 4px; }
.stat-label { margin-top: 8px; font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .12em; text-transform: uppercase; color: var(--faint); }
.stat-sub { margin-top: 4px; font: 400 11.5px/1.42 'Inter', sans-serif; color: var(--muted); }

/* ---------- section heads ---------- */
.section-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 18px; margin: 28px 0 12px; flex-wrap: wrap; }
.section-head .kicker { font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .16em; text-transform: uppercase; color: var(--cyan); }
.section-head h2 { font: 600 23px/1.15 'Sora', sans-serif; letter-spacing: -.02em; color: #f1f5fc; margin: 5px 0 0; }
.section-head .aside { font: 400 11.5px/1.55 'JetBrains Mono', monospace; color: var(--faint); text-align: right; max-width: 50ch; }

/* ---------- panels & tables ---------- */
.panel { border: 1px solid var(--line); border-radius: 18px; background: rgba(11,18,32,.74); padding: 16px 18px 12px; min-width: 0; }
.panel-title { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin: 0 0 4px; }
.panel-title h3 { font: 600 14px 'Inter', sans-serif; color: #eaf1fb; margin: 0; }
.panel-title span { font: 500 10px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }
.panel p.body { font-size: 12.5px; line-height: 1.62; color: #9fb0c9; margin: 8px 0 6px; }
.panel p.body b { color: #e8effa; font-weight: 600; }
.table-wrap { border: 1px solid var(--line); border-radius: 18px; overflow-x: auto; background: rgba(11,18,32,.74); }
table.rank { width: 100%; border-collapse: collapse; font-size: 13px; }
table.rank th { text-align: right; padding: 11px 14px; font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .1em; text-transform: uppercase; color: var(--faint); background: rgba(8,13,24,.7); border-bottom: 1px solid var(--line); white-space: nowrap; }
table.rank td { padding: 12px 14px; border-bottom: 1px solid rgba(126,156,214,.09); text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: #cfdbee; vertical-align: middle; white-space: nowrap; }
table.rank th:first-child, table.rank td:first-child, table.rank .l { text-align: left; }
table.rank tr:last-child td { border-bottom: none; }
table.rank tr.best td { background: rgba(255,180,84,.045); }
table.rank tr.dim td { color: #7c8ea9; }
table.rank.compact th { padding: 10px 9px; letter-spacing: .06em; }
table.rank.compact td { padding: 10px 9px; font-size: 12px; }
table.rank.compact .model-name { font-size: 12px; }
.model-name { font: 600 13px 'Inter', sans-serif; color: #f0f4fb; display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.swatch { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }
.model-desc { font: 400 11.5px/1.42 'Inter', sans-serif; color: var(--muted); margin-top: 3px; white-space: normal; min-width: 230px; max-width: 360px; }
.barcell { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }
.bar { width: 48px; height: 5px; border-radius: 99px; background: rgba(126,156,214,.14); overflow: hidden; flex: none; }
.bar i { display: block; height: 100%; border-radius: 99px; }
.tag { display: inline-block; padding: 2px 7px; border-radius: 6px; font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; white-space: nowrap; }
.tag.best { color: #ffd9a6; background: rgba(255,180,84,.14); border: 1px solid rgba(255,180,84,.32); }
.tag.good { color: #9fe8bf; background: rgba(126,226,168,.12); border: 1px solid rgba(126,226,168,.25); }
.tag.bad { color: #ffb0b8; background: rgba(255,107,122,.12); border: 1px solid rgba(255,107,122,.3); }
.tag.neutral { color: #a9b8d0; background: rgba(126,156,214,.10); border: 1px solid var(--line); }
.tag.num { color: #c6d5ea; background: rgba(126,156,214,.10); border: 1px solid var(--line); }
.note { margin-top: 12px; padding: 13px 16px; border-radius: 14px; border: 1px solid rgba(95,212,255,.2); background: rgba(95,212,255,.05); font-size: 12.8px; line-height: 1.64; color: #b9c9df; }
.note b { color: #eaf2fc; }
.note .mono { font-family: 'JetBrains Mono', monospace; color: var(--cyan); font-size: 12px; }
.note.warm { border-color: rgba(255,180,84,.24); background: rgba(255,180,84,.055); }
.note.warm .mono { color: var(--amber); }

/* ---------- field notes & pipeline ---------- */
.field-notes { display: flex; flex-direction: column; gap: 10px; }
.field-note { border: 1px solid var(--line); border-radius: 16px; padding: 12px 15px; background: rgba(11,18,32,.7); }
.field-note .num { font: 600 9.5px 'JetBrains Mono', monospace; letter-spacing: .14em; color: var(--amber); }
.field-note h4 { font: 600 13.5px 'Inter', sans-serif; margin: 3px 0 4px; color: #eef3fb; }
.field-note p { font-size: 12.4px; line-height: 1.58; color: #9fb0c9; margin: 0; }
.field-note p b { color: #dfe8f6; font-weight: 600; }
.pipeline { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.pipe-step { border: 1px solid var(--line); border-radius: 16px; padding: 13px 15px; background: rgba(11,18,32,.66); min-width: 0; }
.pipe-step .n { font: 600 10px 'JetBrains Mono', monospace; color: var(--cyan); letter-spacing: .12em; }
.pipe-step h4 { font: 600 13.5px 'Inter', sans-serif; margin: 6px 0 4px; color: #edf3fb; }
.pipe-step p { font-size: 11.8px; line-height: 1.5; color: var(--muted); margin: 0; }

/* ---------- explorer ---------- */
.star-card { display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(0, 1fr); gap: 20px; border: 1px solid var(--line); border-radius: 20px; padding: 19px 22px; background: linear-gradient(150deg, rgba(16,27,47,.86), rgba(8,13,24,.92)); margin: 4px 0 12px; }
.star-name { font: 600 29px/1.05 'Sora', sans-serif; letter-spacing: -.025em; color: #f4f7fd; }
.star-sub { font: 400 12px 'JetBrains Mono', monospace; color: var(--muted); margin-top: 5px; }
.star-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 11px; }
.star-facts { display: flex; flex-wrap: wrap; gap: 8px 20px; margin-top: 13px; }
.fact { font: 500 9.5px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }
.fact b { display: block; font: 600 12.5px 'Inter', sans-serif; letter-spacing: 0; text-transform: none; color: #e2eaf7; margin-top: 3px; }
.verdicts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px; align-content: center; }
.verdict { border: 1px solid var(--line); border-radius: 14px; padding: 11px 12px 10px; background: rgba(5,9,17,.6); min-width: 0; }
.verdict .vname { font: 600 9.5px 'JetBrains Mono', monospace; letter-spacing: .12em; text-transform: uppercase; color: var(--faint); }
.verdict .vscore { font: 600 19px 'Sora', sans-serif; margin-top: 5px; color: #f1f5fc; line-height: 1.1; }
.verdict .vthr { font: 400 10px 'JetBrains Mono', monospace; color: var(--faint); margin-top: 3px; }
.verdict .vpill { margin-top: 8px; }
.vbar { height: 4px; border-radius: 99px; background: rgba(126,156,214,.15); margin-top: 8px; position: relative; overflow: hidden; }
.vbar i { display: block; height: 100%; border-radius: 99px; }
.chart-title { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; margin: 10px 0 0; }
.chart-title h3 { font: 600 13.5px 'Inter', sans-serif; color: #e9f0fa; margin: 0; }
.chart-title span { font: 500 10px 'JetBrains Mono', monospace; color: var(--faint); letter-spacing: .05em; text-align: right; }
.audit { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }
.audit-row { display: grid; grid-template-columns: 122px minmax(0, 1fr) 58px; align-items: center; gap: 8px; font: 500 10px 'JetBrains Mono', monospace; color: #b3c3da; }
.audit-row .aname { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c6d3e6; }
.audit-row .aval { text-align: right; color: var(--muted); }
.zbar { position: relative; height: 8px; border-radius: 99px; background: rgba(126,156,214,.10); }
.zbar .axis { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: rgba(200,215,240,.25); }
.zbar i { position: absolute; top: 1px; height: 6px; border-radius: 99px; }
.audit-legend { display: flex; gap: 14px; margin-top: 10px; font: 500 9.5px 'JetBrains Mono', monospace; color: var(--faint); flex-wrap: wrap; }
.audit-legend i { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 5px; }

/* ---------- benchmark lab ---------- */
.lab-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 4px; }
.split-card { border: 1px solid var(--line); border-radius: 18px; padding: 15px 16px 13px; background: rgba(11,18,32,.74); min-width: 0; }
.split-card .split-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 11px; }
.split-card .split-head h3 { font: 600 14px 'Inter', sans-serif; color: #eef3fb; margin: 0; }
.split-card .split-head span { font: 500 10px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }
.cm { display: grid; grid-template-columns: 66px minmax(0, 1fr) minmax(0, 1fr); gap: 6px; align-items: stretch; }
.cm .h { font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .1em; text-transform: uppercase; color: var(--faint); text-align: center; padding: 2px 0 3px; }
.cm .rl { font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .07em; text-transform: uppercase; color: var(--faint); display: flex; align-items: center; justify-content: flex-end; padding-right: 5px; text-align: right; line-height: 1.35; }
.cm .cell { border-radius: 12px; padding: 9px 11px 8px; border: 1px solid var(--line); background: rgba(6,10,19,.55); min-width: 0; }
.cm .cell .cv { font: 600 21px/1.1 'Sora', sans-serif; color: #d6e1f0; }
.cm .cell .cl { font: 500 9px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-top: 3px; }
.cm .cell.tp { border-color: rgba(126,226,168,.34); background: rgba(126,226,168,.075); }
.cm .cell.tp .cv { color: #9fe8bf; }
.cm .cell.fp, .cm .cell.fn { border-color: rgba(255,107,122,.3); background: rgba(255,107,122,.065); }
.cm .cell.fp .cv, .cm .cell.fn .cv { color: #ffb0b8; }
.cm .cell.zero { border-color: var(--line); background: rgba(6,10,19,.55); }
.cm .cell.zero .cv { color: #61738f; }
.mini-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; margin-top: 10px; }
.mini { border: 1px solid var(--line); border-radius: 12px; padding: 8px 10px 7px; background: rgba(6,10,19,.45); min-width: 0; }
.mini .mv { font: 600 16px/1.1 'Sora', sans-serif; color: #eef3fb; }
.mini .ml { font: 500 9px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ---------- method ---------- */
.method-grid { display: grid; grid-template-columns: minmax(0, 1.04fr) minmax(0, .96fr); gap: 14px; align-items: start; }
.step-list { display: flex; flex-direction: column; gap: 9px; }
.step-item { display: grid; grid-template-columns: 30px minmax(0, 1fr); gap: 11px; border: 1px solid var(--line); border-radius: 15px; padding: 12px 14px; background: rgba(11,18,32,.66); }
.step-item .sn { font: 600 11.5px 'JetBrains Mono', monospace; color: var(--amber); padding-top: 2px; }
.step-item h4 { font: 600 13.5px 'Inter', sans-serif; margin: 0 0 4px; color: #edf3fb; }
.step-item p { font: 400 12.4px/1.6 'Inter', sans-serif; color: #9fb0c9; margin: 0; }
.step-item p b { color: #dfe8f6; font-weight: 600; }
.checks { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.check { display: flex; gap: 9px; border: 1px solid var(--line); border-radius: 13px; padding: 10px 11px; background: rgba(11,18,32,.6); font-size: 12px; line-height: 1.5; color: #a9b8d0; }
.check b { color: #e8effa; display: block; font-weight: 600; margin-bottom: 1px; }
.check .tick { color: var(--green); font: 600 12px 'JetBrains Mono', monospace; }
.limit { border-left: 2px solid rgba(255,107,122,.55); padding: 3px 0 3px 12px; margin: 0 0 11px; }
.limit b { display: block; color: #f0f4fb; font-size: 12.8px; margin-bottom: 2px; }
.limit span { font-size: 12.4px; line-height: 1.58; color: #9fb0c9; }
.feat-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 16px; }
.feat { display: grid; grid-template-columns: minmax(0, 150px) minmax(0, 1fr); gap: 9px; padding: 5px 0; border-bottom: 1px solid rgba(126,156,214,.08); font-size: 11.8px; line-height: 1.45; }
.feat code { font: 500 10.5px 'JetBrains Mono', monospace; color: var(--cyan); background: none; padding: 0; white-space: normal; overflow-wrap: anywhere; }
.feat span { color: var(--muted); }
.cmd { font: 500 11.5px/1.75 'JetBrains Mono', monospace; color: #cfe0f5; background: rgba(5,9,17,.8); border: 1px solid var(--line); border-radius: 13px; padding: 12px 15px; white-space: pre-wrap; overflow-wrap: anywhere; }
.app-foot { display: flex; justify-content: space-between; gap: 16px; margin-top: 26px; padding-top: 13px; border-top: 1px solid var(--line); font: 400 10.5px 'JetBrains Mono', monospace; color: var(--faint); flex-wrap: wrap; }

/* ---------- native Streamlit controls ---------- */
[data-testid="stWidgetLabel"] p { font: 600 10px 'JetBrains Mono', monospace !important; letter-spacing: .1em; text-transform: uppercase; color: var(--faint) !important; }
[data-testid="stSelectbox"] > div > div { background: rgba(11,18,32,.88) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; min-height: 42px; color: var(--text) !important; }
[data-testid="stSelectbox"] > div > div:hover { border-color: var(--line-strong) !important; }
[data-testid="stSelectbox"] svg { color: var(--muted); }
[data-baseweb="popover"], [data-baseweb="menu"], [data-baseweb="select"] ul { background: #0d1626 !important; }
[data-baseweb="menu"] li, [data-baseweb="popover"] li { color: #dfe8f6 !important; }
[data-baseweb="menu"] li:hover { background: rgba(255,180,84,.10) !important; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"], [data-testid="stSlider"] [data-testid="stTickBar"] { display: none; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: rgba(126,156,214,.18) !important; }
[data-testid="stSlider"] [role="slider"] { border-color: var(--amber) !important; background: var(--amber) !important; box-shadow: 0 0 0 4px rgba(255,180,84,.16) !important; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stSliderTickBarMin"], [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] { font-family: 'JetBrains Mono', monospace !important; color: var(--amber) !important; }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 16px !important; background: rgba(11,18,32,.6) !important; }
[data-testid="stExpander"] summary p { font: 600 12.5px 'Inter', sans-serif !important; color: #dfe8f6 !important; }
[data-testid="stButtonGroup"] [role="radiogroup"] { gap: 4px; background: rgba(12,20,35,.7); border: 1px solid var(--line); border-radius: 12px; padding: 4px; width: fit-content; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] { border-radius: 9px !important; border: 1px solid transparent !important; background: transparent !important; color: var(--muted) !important; min-height: 32px; padding: 4px 12px !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p { font: 600 12px 'Inter', sans-serif !important; color: var(--muted) !important; margin: 0; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover p { color: var(--text) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"], [data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-pressed="true"] { background: rgba(255,180,84,.16) !important; border-color: rgba(255,180,84,.36) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] p { color: #ffd9a6 !important; }
.stDataFrame { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }

@media (max-width: 1080px) {
  .hero, .star-card, .method-grid { grid-template-columns: 1fr; }
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""


def inject_theme() -> None:
    """Inject the console stylesheet once per rerun."""

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def md(fragment: str) -> None:
    """Render an HTML fragment with indentation stripped so Markdown never turns it into code."""

    cleaned = "\n".join(line.strip() for line in fragment.strip().splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


def esc(value: Any) -> str:
    return html.escape(str(value))


def tag(text: str, kind: str = "neutral") -> str:
    return f'<span class="tag {kind}">{esc(text)}</span>'


def dotted_line() -> str:
    return (
        '<svg width="30" height="8" viewBox="0 0 30 8" style="vertical-align:middle;margin:0 8px">'
        '<line x1="0" y1="4" x2="30" y2="4" stroke="rgba(126,156,214,.45)" stroke-width="1.5" '
        'stroke-dasharray="2 4"/></svg>'
    )


def mark_svg() -> str:
    return (
        '<svg viewBox="0 0 40 40" aria-hidden="true">'
        '<defs><radialGradient id="glow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#ffb454" stop-opacity=".35"/>'
        '<stop offset="100%" stop-color="#ffb454" stop-opacity="0"/></radialGradient></defs>'
        '<circle cx="20" cy="20" r="18" fill="url(#glow)"/>'
        '<circle cx="20" cy="20" r="12.5" fill="none" stroke="#ffb454" stroke-width="1.5"/>'
        '<line x1="8" y1="26" x2="32" y2="14" stroke="#5fd4ff" stroke-width="1.5" stroke-dasharray="2 3"/>'
        '<circle cx="24.5" cy="17.6" r="2.7" fill="#ffb454"/>'
        "</svg>"
    )


def topbar_html(version: str = "v0.2.0") -> str:
    return (
        '<div class="topbar">'
        f'<div class="brand">{mark_svg()}'
        '<div><div class="brand-name">Kepler Vetting Console</div>'
        f'<div class="brand-sub">Exoplanet Finder &middot; {esc(version)}</div></div></div>'
        '<div class="topbar-meta"><span class="dot"></span>48 stars &middot; 3 cohorts'
        '<span class="sep"></span>NASA Exoplanet Archive &times; MAST Kepler</div>'
        "</div>"
    )


def footer_html() -> str:
    return (
        '<div class="app-foot">'
        "<span>Data: NASA Exoplanet Archive TAP &middot; MAST/Kepler long-cadence via lightkurve</span>"
        "<span>Offline cockpit &middot; every number is read from committed artifacts</span>"
        "</div>"
    )


def section_head(kicker: str, title: str, aside: str = "", *, cyan: bool = True) -> str:
    return (
        '<div class="section-head"><div>'
        f'<div class="kicker" style="color:{"var(--cyan)" if cyan else "var(--amber)"}">{esc(kicker)}</div>'
        f"<h2>{title}</h2></div>"
        + (f'<div class="aside">{aside}</div>' if aside else "")
        + "</div>"
    )


def hero_eyebrow(text: str, *, cyan: bool = False) -> str:
    cls = "eyebrow cyan" if cyan else "eyebrow"
    return f'<div class="{cls}"><span class="pulse"></span>{esc(text)}</div>'


def base_figure(*, height: int = 320, margin: dict[str, int] | None = None) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template=None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_SANS, "color": "#b9c9df", "size": 12},
        margin=margin or {"l": 6, "r": 10, "t": 14, "b": 6},
        hoverlabel={
            "bgcolor": "#0f1a2d",
            "bordercolor": "rgba(126,156,214,.35)",
            "font": {"color": "#e9effa", "family": FONT_MONO, "size": 11},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#a9b8d0"},
        },
    )
    axis = {
        "gridcolor": "rgba(126,156,214,.10)",
        "zeroline": False,
        "linecolor": "rgba(126,156,214,.22)",
        "tickfont": {"family": FONT_MONO, "size": 10.5, "color": "#7c8ea9"},
        "title_font": {"family": FONT_MONO, "size": 10.5, "color": "#7c8ea9"},
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart(fig: go.Figure, *, key: str | None = None) -> None:
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True},
        key=key,
    )


def sparkline_svg(values: np.ndarray, color: str, *, width: int = 320, height: int = 68) -> str:
    """Render a compact real-data sparkline (used for the hero signal specimens)."""

    values = np.asarray(values, dtype=float)
    n = len(values)
    lo = float(np.min(values))
    hi = float(np.max(values))
    span = max(hi - lo, 1e-6)
    pad_x, pad_y = 2.0, 5.0
    xs = np.linspace(pad_x, width - pad_x, n)
    ys = pad_y + (hi - values) / span * (height - 2 * pad_y)
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    area = f"{pad_x:.1f},{height - pad_y:.1f} {line} {width - pad_x:.1f},{height - pad_y:.1f}"
    return (
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
        f'<line x1="0" y1="{height - pad_y:.1f}" x2="{width}" y2="{height - pad_y:.1f}" '
        'stroke="rgba(126,156,214,.16)" stroke-width="1"/>'
        f'<polygon points="{area}" fill="{color}" fill-opacity=".10"/>'
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.7" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
        "</svg>"
    )


def fmt_int(value: float) -> str:
    return f"{int(round(value)):,}"


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return f"{float(value):.{digits}f}"
