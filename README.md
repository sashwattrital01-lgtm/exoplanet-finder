# Exoplanet Finder — Kepler Vetting Console

[![CI](https://github.com/sashwattrital01-lgtm/exoplanet-finder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sashwattrital01-lgtm/exoplanet-finder/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.3.0-ffb454)](https://github.com/sashwattrital01-lgtm/exoplanet-finder/releases/tag/v0.3.0)
[![License: MIT](https://img.shields.io/badge/code-MIT-5fd4ff)](LICENSE)

**48 real Kepler stars, one long-cadence quarter each, a blind Box Least Squares search, 22 star-level features, and a 1D CNN — judged only on stars that never touched the scaler, the fit, or the network.**

![Kepler Vetting Console](docs/assets/dashboard.png)

**New in v0.3.0**  ·  Open a real Kepler light curve, add a simulated dip to a copy of a control star, then check what a blind search recovers. The published 48-star benchmark and its held-out predictions remain unchanged.

## At a glance

Star-level test split, **n = 12** (6 confirmed hosts · 3 KOI false positives · 3 quiet stars). Every model uses the same rule: choose the threshold that maximises balanced accuracy on the 12 validation stars (ties → higher F1, then the midpoint of the winning interval). Test stars were scored once.

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test bal. acc. | Test Brier | Test ECE | Test perm. p |
|---|---:|---:|---:|---:|---:|---:|---:|
| BLS SNR baseline (no training) | 0.528 | 0.861 | 0.877 | 0.750 | — | — | 0.0206 |
| 22 features + L2 logistic (C = 0.01) | 0.583 | 1.000 | 1.000 | 1.000 | 0.170 | 0.406 | 0.0011 |
| Window 1D CNN (24,529 params) | 0.667 | 1.000 | 1.000 | 0.667 | 0.071 | 0.123 | 0.0011 |
| Constant 0.5 (chance reference) | 0.500 | 0.500 | 0.500 | 0.500 | 0.250 | 0.000 | 1.000 |

Brier, log loss and ECE are only reported for probability outputs; BLS SNR is an uncalibrated detection statistic. The one-sided ROC-AUC permutation p-value enumerates all 924 label assignments for 6 positives vs 6 negatives, so the smallest attainable exact test value is 1/924 ≈ 0.0011.

### Read the perfect test score carefully

- **Validation is harder than test.** The validation ROC-AUC is 0.583 (logistic) and 0.667 (CNN). The test split is 12 stars; one star moves a cohort rate by 1/6 or 1/3. Treat the test column as a small-sample confirmation, not proof of generalisation.
- **Ranking and thresholding are different problems.** The CNN ranks all 6 test hosts above all 6 test negatives (ROC-AUC 1.000), but at its validation-selected threshold (0.188) it flags 4 of 6 test negatives, giving balanced accuracy 0.667. The logistic model's threshold (0.565) flags none of the 6 negatives.
- **Good ranking is not good calibration.** The logistic model has test ECE 0.406 and Brier 0.170; the CNN is better calibrated (ECE 0.123, Brier 0.071). Read outputs as review-priority scores, not literal probabilities of a planet.
- **KOI false positives are the hard negative.** On validation both learned models flag 2 of 3 KOI false positives. On test the CNN flags all 3 KOI false positives plus quiet star KIC 3439745 at its validation threshold.
- **Quiet is a pseudo-label.** "Quiet" means no KOI in the NASA Exoplanet Archive cumulative table, not a guarantee of an empty sky. Validation quiet star **KIC 3342210** still shows blind BLS power 300.0 at depth 10,669 ppm.

## Data

All data are real NASA public data; no synthetic light curves or injected labels are used.

| Cohort | Stars | Label | Selection rule |
|---|---:|---:|---|
| Confirmed host | 24 | 1 | Deepest unique CONFIRMED KOIs (cumulative table), period 1–8 d, depth 800–30,000 ppm, Kp 11.5–14.5 |
| KOI false positive | 12 | 0 | First 12 unique FALSE POSITIVE KOIs by KIC, period 1–8 d, depth 3,000–30,000 ppm, Kp 11.5–14.5 |
| Quiet (no KOI) | 12 | 0 | Kepler DR25 stellar stars with no KOI in the cumulative table, Kp 13.2–14.5, T<sub>eff</sub> 5,200–6,200 K, log g 4.1–4.6 |

- **Light curves:** one full Kepler long-cadence quarter per star via MAST/`lightkurve` (preferred Q6, else the next available full quarter; Q4–Q7 in this snapshot). Each curve is cleaned (`remove_nans`), median-normalised, 10σ outlier-clipped and flattened with a 401-cadence Savitzky–Golay filter. 4,108–4,486 cadences per star (~90 days).
- **Windows:** overlapping 8-day windows every 4 days → 21–22 windows per star, **1,014 windows** total (506 labelled host, 508 non-host). Each window is binned to **512** uniform bins (empty bins interpolated) and standardised by its **own median and MAD**.
- **Snapshot:** `data/processed/` (catalog, stars, windows, curves, metadata) is committed; raw FITS/CSV downloads stay gitignored. Metadata records input SHA-256 hashes.

Sources: NASA Exoplanet Archive TAP (`cumulative`, `keplerstellar`) and MAST/Kepler. Full details and caveats: [data card](docs/data_card.md).

## Method

1. **Blind BLS search.** Period grid 0.8–10 d (frequency factor 20, 15,303–17,173 trial periods depending on observing span; 7 durations 0.03–0.22 d; `dy` = constant point-to-point scatter `std(diff(flux))/√2`; SNR objective). Catalog periods and depths are never model inputs; they are display metadata only.
2. **22 star-level features.** BLS depth/SNR/period/duration/duty cycle, odd–even depth tests, secondary-eclipse tests, harmonic sinusoid fit, transit consistency, phase-profile shape (V-shape, flat-bottom ratio, profile secondary), and full-quarter flux distribution/noise descriptors.
3. **Four rungs.**
   - **BLS SNR baseline:** peak blind BLS power, no training.
   - **22 features + logistic:** `StandardScaler` fit on training stars only + class-balanced L2 logistic regression; regularisation `C` chosen from {0.01, 0.03, 0.1, 0.3, 1, 3, 10} by validation ROC-AUC (selected **C = 0.01**).
   - **Window 1D CNN:** four convolutional blocks (16/32/48/48 channels, batch norm, pooling, dropout 0.3, **24,529 parameters**) over single 512-bin windows; a star's score is the unweighted mean of its window probabilities; early stopping on validation star ROC-AUC (best epoch 24 of 39).
   - **Constant 0.5:** chance reference.
4. **One verdict rule.** Threshold = maximum balanced accuracy on the 12 validation stars; ties broken by F1, then the median of the winning threshold interval. No model gets a bespoke threshold.
5. **One test pass.** Test stars are scored once at the fixed thresholds; exact permutation p-values and subgroup error rates are reported alongside.

### Leakage controls

- Star-level split, stratified by cohort, 50/25/25 seed 42 → 24 train / 12 validation / 12 test stars; zero stars shared between splits.
- Scaler and logistic fit on training stars only; `C` chosen on validation only; CNN epoch chosen on validation only; test never used for any choice.
- Window labels inherit their star's catalog label; window-level CNN metrics are secondary and never used for selection.
- Raw catalog period/depth are excluded from every model input.
- Committed artifacts (`reports/star_predictions.csv`, `metrics.json`) are re-checked in pytest against the validation-selected thresholds.

## The cockpit

The **Kepler Vetting Console** runs offline once dependencies are installed. Each tab loads on demand. Copy the URL to share the current signal or experiment settings.

- **Signals** opens a real quarter of flattened flux. Choose a cohort and star, move the eight-day window and inspect the phase fold, model scores and 22 features. Download the observed curve as CSV.
- **Recovery** lets you run the experiment below on any of 12 control stars.
- **Scores** shows how a decision threshold changes the validation and test confusion matrices. The published thresholds stay fixed.
- **Overview** compares the four scoring methods and shows examples of genuine transits and catalog false positives.
- **Method** covers data provenance, training controls and limitations.

### Run a recovery trial

![A 3.2-day injected transit and the original observations, with both period searches](docs/assets/recovery.png)

1. In **Recovery**, use the default KIC 2422886 star and set depth to 0 ppm. Both searches give the same peak.
2. Set the depth to 350 ppm, period to 3.2 days, duration to 3 hours and first center to 25% of an orbit. On the included light curve, the blind search recovers **3.2003 days**. Try reducing the depth until another peak wins.
3. Export the fit summary, the paired observations or the full search grid. Revisit the same case using the address bar.

The experiment subtracts a box from observed, already flattened samples. It runs the same blind Box Least Squares (BLS) search on the original curve and the altered copy. Recovery requires agreement within 1% in period and at least 0.50 F1 overlap in the affected timestamps. A matching original peak is flagged separately. Half and double periods are reported as possible aliases. A control star has no listed Kepler Object of Interest (KOI) and can still contain real signals. This test covers only the search stage, with no model retraining, population completeness estimate or discovery claim.

## Quickstart

```powershell
uv sync --locked --python 3.11
uv run --locked streamlit run app.py
```

Open `http://localhost:8501`. The app needs no network access.

### Reproduce from scratch

```powershell
uv sync --locked --extra dev --python 3.11
uv run --locked python scripts/download_data.py
uv run --locked python scripts/build_features.py
uv run --locked python scripts/train_models.py
uv run --locked python scripts/make_report.py
```

### Verify

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

### Docker

```powershell
docker build -t exoplanet-finder .
docker run --rm -p 8501:8501 exoplanet-finder
```

### Screenshot (optional, dev machine)

```powershell
python scripts/capture_screenshot.py
```

## What this does not prove

- **Small sample.** 48 stars total; 12 test stars (6 hosts, 3 KOI false positives, 3 quiet). Exact permutation p-values are shown because asymptotic confidence intervals would be misleading at this size.
- **Catalog labels, not injected truth.** KOI false positives are a mixed class (eclipsing binaries, blends, odd–even impostors); "quiet" is catalog absence, not proof of no transit.
- **One quarter, one cadence.** No multi-quarter stitching, short-cadence photometry, centroid or pixel-level vetting, and no population-level recovery study.
- **No discovery claim.** This is a leakage-controlled decision-support benchmark. No new planet is claimed and no telescope follow-up should be triggered from these scores.

## Report and docs

- [Executive brief (PDF)](reports/exoplanet_finder_executive_brief.pdf)
- [Data card](docs/data_card.md)
- [Model card](docs/model_card.md)
- [Evaluation protocol](docs/evaluation_protocol.md)
- [Business / decision case](docs/business_case.md)
- [Changelog](CHANGELOG.md)

## Repository map

```text
app.py                                  Streamlit console (5 tabs)
src/exoplanet_finder/
  config.py                             fixed experiment parameters
  data.py                               catalog validation, star-level splits, loaders
  features.py                           blind BLS, 22 star features, window resampling
  recovery.py / lab.py                  blind control experiment and linked charts
  model.py                              1D CNN, training and star-level evaluation
  metrics.py                            threshold rule, metrics, exact/permutation AUC p, calibration
  ui.py / explorer.py / benchmark.py    design system and tab renderers
scripts/download_data.py                NASA TAP selection + MAST light curves
scripts/build_features.py               cleaning, windows, features → data/processed
scripts/train_models.py                 three rungs + chance → models/ and reports/
scripts/make_report.py                  charts and 5-page executive PDF
scripts/capture_screenshot.py           Playwright screenshot of the live app
data/processed/                         committed compact snapshot (48 stars, 1,014 windows)
models/                                 feature_logistic.joblib, transit_cnn.pt
reports/                                metrics.json, predictions, coefficients, history, PDF, charts
tests/                                  data, metrics, recovery, CNN and app regression tests
docs/                                   cards, evaluation protocol, dashboard screenshot
```

## Citations and licenses

- NASA Exoplanet Archive (Caltech/IPAC) — `cumulative` and `keplerstellar` tables via TAP.
- NASA Kepler mission / MAST archive — long-cadence light curves via `lightkurve`.
- Astropy Collaboration — `astropy.timeseries.BoxLeastSquares`; Lightkurve Collaboration.
- Code: MIT (see [LICENSE](LICENSE)). Data: NASA public data; credit NASA, MAST and the NASA Exoplanet Archive and follow their terms.

See [CITATION.cff](CITATION.cff).
