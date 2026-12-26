# Changelog

## 0.3.0 - 2026-12-26

- Added controlled box-transit injection on copies of twelve real no-KOI light curves, with an original-curve control and independent period and timing checks.
- Added CSV downloads for observed signals, trial results, paired flux and complete period grids.
- Open directly on a measured quarter. Navigate with linkable tabs and controls, keep observation gaps visible and use offline fonts.
- Corrected an earlier description of the search grid. Its size ranges from 15,303 to 17,173 periods by target. The original search, trained weights and reported scores are unchanged.
- Updated the executive brief and added regression checks for aliases, control signals and real-data recovery.

## 0.2.0 - 2026-12-26

Complete rebuild around a 48-star, 1,014-window Kepler transit-vetting benchmark.

- Added deterministic NASA Exoplanet Archive TAP selection of 48 Kepler stars: 24 confirmed KOI hosts, 12 KOI false positives and 12 no-KOI quiet stars, each with one real MAST long-cadence quarter.
- Added a blind Box Least Squares search (15,466 periods, 0.8-10 d) with no catalog periods or depths in any model input, plus 22 star-level features.
- Added four rungs scored under one validation-selected threshold rule: blind BLS SNR, L2 logistic regression, a 24,529-parameter four-block 1D CNN over 1,014 self-standardised 8-day windows, and a constant 0.5 chance reference.
- Added exact one-sided permutation p-values for ROC-AUC (1/924 resolution), subgroup error rates (host / KOI false positive / quiet), calibration (Brier, log loss, ECE) and window-level secondary metrics.
- Rebuilt the Streamlit app as the offline four-tab **Kepler Vetting Console** (Overview, Signal explorer, Benchmark lab, Method & limits) with a bespoke deep-space design system.
- Rebuilt the 5-page executive PDF with three figures, subgroup error analysis, leakage controls, decision memo and limits.
- Rewrote the 32-test suite (data, metrics, pipeline, CNN, app smoke tests) and refreshed the docs cards.
- Supersedes 0.1.0, whose 6-target sample caught zero held-out hosts; the v0.1.0 tag and release remain in history.

## 0.1.0 - 2026-12-25

- Added real Kepler/MAST and confirmed-planet catalog download pipeline.
- Added 8-day normalized window construction and target-disjoint splits.
- Added BLS, engineered-feature logistic regression, and 1D CNN benchmarks.
- Added an offline Streamlit cockpit and executive PDF report.
