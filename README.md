# Exoplanet Finder

[![Exoplanet Finder checks](https://github.com/sashwattrital01-lgtm/exoplanet-finder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sashwattrital01-lgtm/exoplanet-finder/actions/workflows/ci.yml)

**A leakage-safe Kepler light-curve prototype comparing BLS, window features and a 1D CNN on real NASA/MAST data.**

![Exoplanet Finder dashboard](docs/assets/dashboard.png)

## At a glance

| Result | BLS | Features + logistic | 1D CNN |
|---|---:|---:|---:|
| ROC-AUC | 0.000 | 0.500 | 0.375 |
| PR-AUC | 0.667 | 0.771 | 0.733 |
| Precision at 5% validation-FPR rule | 0.000 | 0.000 | 0.000 |
| Recall at 5% validation-FPR rule | 0.000 | 0.000 | 0.000 |
| F1 | 0.000 | 0.000 | 0.000 |
| Balanced accuracy | 0.500 | 0.500 | 0.500 |
| Brier score | 0.345 | 0.221 | 0.225 |
| ECE | 0.577 | 0.016 | 0.044 |

The result is a small research baseline, not a planet-discovery claim. The 1D CNN slightly trails the feature baseline on PR-AUC and both are weak on held-out recall.

## Decision

Use the app to inspect real targets and compare methods. The benchmark is intended to rank candidate light curves for review. It should not automatically classify an observation as a planet or trigger telescope follow-up.

## Data

- **Confirmed hosts:** 3 targets from the NASA Exoplanet Archive `ps` table: Kepler-10, Kepler-22 and Kepler-1649.
- **Controls:** 3 KIC targets without a selected confirmed-planet association: KIC 757450, KIC 6032981 and KIC 10264660.
- **Source:** NASA MAST/Kepler light curves accessed through `lightkurve`, plus NASA Exoplanet Archive TAP.
- **Snapshot:** 6 targets, 14 eight-day windows, 512 samples per window.
- **License:** Public-domain US government NASA/MAST data; see the [data card](docs/data_card.md).

The controls are catalog negatives, not proof of no undiscovered planet or absence of catalog false positives.

## Method

1. Stitch-free pipeline: download one Kepler quarter per target.
2. Remove NaNs, normalize, remove 5-sigma outliers and flatten with a 401-cadence Savitzky-Golay window.
3. Build 8-day windows resampled to 512 bins.
4. Split strictly by target: train = Kepler-10/KIC 757450, validation = Kepler-22/KIC 6032981, test = Kepler-1649/KIC 10264660.
5. Compare BLS maximum power, 10-window statistical features with balanced logistic regression, and a two-block 1D ConvNet.
6. Select the threshold on validation at an approximate 5% false-positive rate, then evaluate once on test.

## What works

- The app and full pipeline run offline after `uv sync` and committed artifacts are present.
- The split is explicit and target-disjoint.
- The same held-out sample is used for all three models.
- BLS, feature, CNN and test labels are committed as measured artifacts.

## What does not

- The snapshot is only 6 targets and 14 windows.
- Held-out recall is zero at the validation-selected threshold.
- The control label is catalog-based.
- No injection/recovery study, transit-parameter-independent phase labeling or bootstrap uncertainty is included.

## Quickstart

### Local

```powershell
uv sync --locked --python 3.11
uv run --locked streamlit run app.py --server.address=127.0.0.1
```

### Download and reproduce

```powershell
uv run --locked python scripts/download_data.py
uv run --locked python scripts/build_features.py
uv run --locked python scripts/train_models.py
uv run --locked python scripts/make_report.py
```

The app starts from committed `data/processed`, `models` and `reports` artifacts. It does not require network access.

### Docker

```powershell
docker build -t exoplanet-finder .
docker run --rm -p 8501:8501 exoplanet-finder
```

Open `http://localhost:8501`.

## Verification

```powershell
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

## Report and docs

- [Executive PDF](reports/exoplanet_finder_executive_brief.pdf)
- [Data card](docs/data_card.md)
- [Model card](docs/model_card.md)
- [Evaluation protocol](docs/evaluation_protocol.md)
- [Business/decision case](docs/business_case.md)

## Repository map

```text
app.py                         Streamlit cockpit
src/exoplanet_finder/          Data and package helpers
scripts/download_data.py       Public-source download
scripts/build_features.py      Window and feature snapshot
scripts/train_models.py        By-target model benchmark
scripts/make_report.py         Executive PDF
data/processed/                Committed compact snapshot
models/                        Trained offline artifacts
reports/metrics.json           Reproducible measured metrics
tests/                         pytest coverage
```

## Citations

- NASA Exoplanet Archive. Confirmed planet catalog data.
- NASA Kepler mission and MAST. Kepler light-curve products.
- Astropy Collaboration. Astropy and `astropy.timeseries.BoxLeastSquares`.
- Lightkurve Collaboration. `lightkurve`.

See [CITATION.cff](CITATION.cff).
