# Data card — Kepler Vetting Console v0.3.0

## Sources

| Source | What it supplies | Access |
|---|---|---|
| NASA Exoplanet Archive TAP | KOI dispositions (`cumulative`) and Kepler DR25 stellar properties (`keplerstellar`) | Public TAP sync endpoint |
| MAST / Kepler | One real long-cadence light curve per star | `lightkurve.search_lightcurve` / `download` |

Data are publicly produced by NASA missions and archives. Credit NASA, MAST, the Kepler mission and the NASA Exoplanet Archive and follow their terms. Source code in this repository is MIT-licensed; the data are not relicensed here.

## Selection (48 stars)

Selection is deterministic and implemented in `scripts/download_data.py`; the downloaded manifest is gitignored, and the resulting 48-star catalog is committed as `data/processed/catalog.csv`.

| Cohort | Stars | Label | Rule |
|---|---:|---:|---|
| Confirmed host | 24 | 1 | Deepest unique CONFIRMED KOIs from `cumulative`, period 1–8 d, depth 800–30,000 ppm, Kp 11.5–14.5, one KOI per KIC (24 deepest after deduplication) |
| KOI false positive | 12 | 0 | First 12 unique FALSE POSITIVE KOIs ordered by KIC, period 1–8 d, depth 3,000–30,000 ppm, Kp 11.5–14.5 |
| Quiet (no KOI) | 12 | 0 | Kepler DR25 stars (`keplerstellar`) with no KOI in `cumulative`, Kp 13.2–14.5, T<sub>eff</sub> 5,200–6,200 K, log g 4.1–4.6; drawn from a 60-star fallback pool only when a quarter download fails |

Notes and known caveats:

- **Label meaning.** `host = 1` means the star has a CONFIRMED KOI in the cumulative table. `false_positive` and `quiet` are both label 0, but for different reasons: a KOI false positive has a transit-like signal that was vetted as non-planetary; a quiet star simply has no KOI in the table.
- **Quiet is a pseudo-label.** Absence from the KOI table is not proof of no transit. Validation star KIC 3342210 (quiet) has blind BLS power 300.0 at depth 10,669 ppm.
- **KOI false positives are heterogeneous.** They include eclipsing binaries, blended sources, odd–even depth impostors and V-shaped events. The models see only the photometric features.
- **Single planet per star.** Hosts carry one confirmed KOI each; multi-planet systems and alternative ephemerides are not modelled.

## Light curves and windows

- **Quarter:** one full long-cadence quarter per star, preferring Q6 and falling back to the next available full quarter. The snapshot spans Q4–Q7 (BKJD ≈ 352–750); each star contributes 4,108–4,486 cadences (≈ 87–92 days).
- **Cleaning:** `remove_nans`, median normalisation to 1.0, 10σ outlier clipping, Savitzky–Golay flattening with a 401-cadence window.
- **Windows:** starts every 4 days, 8-day width; windows with fewer than 120 cadences or under 30% occupied bins are skipped → 21–22 windows per star, **1,014 windows** in total.
- **Window representation:** 512 uniform bins, mean flux per bin, empty bins linearly interpolated, then standardised by the window's own median and MAD (`1.4826 × MAD`). No statistics cross stars or splits, and no labels are used.
- **Window labels:** every window inherits its star's catalog label, so many windows of a host star contain no transit and some windows of a false positive do. Window-level metrics are secondary only.
- **Splits:** star-level, stratified by cohort, 50/25/25 with seed 42 → train 508 windows / 24 stars, validation 253 / 12, test 253 / 12.

## Snapshot inventory (SHA-256)

| File | Bytes | SHA-256 |
|---|---:|---|
| `data/processed/catalog.csv` | 4,534 | `63f8c3078b27d49195003838d09f33e82a23d5aa69564a93f7c0c208aefc8c02` |
| `data/processed/stars.csv` | 50,888 | `0d885a10e5131e784a1e36880c3f26165bd7b0875387659deea9abe7db51cf5a` |
| `data/processed/windows.npz` | 1,924,768 | `7974f6ca798f00704c16dd2790db7dc298be523c7ee6ef8d2890d6d6394032e4` |
| `data/processed/curves.npz` | 980,596 | `b902936e704c893a476b879c5c5e325aaf8e769da1cb2f08d3ec991afaec7d28` |
| `data/processed/metadata.json` | 6,992 | `919ae86fe4838d3bbbd2953cee1df7d920e34f55b5751cc05669ddbf7823774f` |
| `models/feature_logistic.joblib` | 2,855 | `2b524ed0a2e9e0927da9a87acbf33cdcc6f303f3cf249f476d4d5ec3a561eb7c` |
| `models/transit_cnn.pt` | 109,593 | `3d3f8d051df79b15bf6901445921df9bdf4a0b94de2e72962fed8da4d07e0e48` |

Source-input hashes recorded at feature-build time: raw catalog `d196def96548c454a7fbd912c46c7d16212b625c0455b9fe2dc4ae37abf66a9d`, download manifest `9ea1081c69f441a77ab66dca15afa6f3f146d90eb5b99fb56ce440dbdc36fe89`.

## Reproduction

`scripts/download_data.py` rebuilds the raw catalog, manifest and cleaned light curves under `data/raw/` (gitignored). `scripts/build_features.py` rebuilds `data/processed/` from those raw files; rerunning it on freshly downloaded raw data may produce different exact cadences if MAST products change, while the committed snapshot keeps the app and tests deterministic.

## Known gaps

The Recovery tab simulates dips on a copy after flattening. None of these trials enter the benchmark. No multi-quarter stitching, no short-cadence photometry, no pixel/centroid vetting, no Gaia contamination check, no alternative-label sensitivity analysis. The quiet cohort is a catalog-absence pseudo-label.
