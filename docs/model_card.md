# Model card — Kepler Vetting Console v0.3.0

## Intended use

**Use:** a leakage-controlled research benchmark and decision-support demo that ranks Kepler stars by how transit-host-like their quarter-long light curve looks. Reviewers can inspect any star's light curve, blind BLS ephemeris, features and CNN window scores in the offline cockpit.

**Do not use:** planet discovery, automated vetting decisions, or triggering telescope follow-up. Outputs are not calibrated probabilities of a planet, and no new planet is claimed.

## Decision unit and labels

- Unit: one star (KIC), 48 stars total.
- Positive label: CONFIRMED KOI in the NASA Exoplanet Archive cumulative table (24 stars).
- Negative label: KOI FALSE POSITIVE (12) or no KOI in the cumulative table ("quiet", 12; catalog-absence pseudo-label).

## Models

| Rung | Inputs | Fitting | Threshold |
|---|---|---|---|
| BLS SNR baseline | Peak blind BLS power | None | Same rule (validation max balanced accuracy) |
| 22 features + logistic | 22 star-level BLS, shape and variability features | `StandardScaler` on training stars + class-balanced L2 logistic regression; `C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10}` selected by validation ROC-AUC → **0.01** | Same rule |
| Window 1D CNN | Single 512-bin 8-day windows standardised by own median/MAD | Four conv blocks (16/32/48/48 channels, batch norm, ReLU, max pool, adaptive avg pool), dropout 0.3, linear logit; **24,529 parameters**; AdamW lr 1e-3, weight decay 1e-3, batch 32, max 80 epochs, early stop patience 15 on validation star ROC-AUC (tie: lower validation star BCE) → **best epoch 24 of 39** | Same rule |
| Constant 0.5 | None | None | Fixed chance reference |

- Star-level CNN score = unweighted mean of its window probabilities.
- Threshold rule: maximise balanced accuracy on the 12 validation stars; ties broken by higher F1, then the median of the winning threshold interval.
- Blind BLS grid: 0.8–10 d, frequency factor 20 (15,303–17,173 periods depending on observing span), 7 durations 0.03–0.22 d, `dy = std(diff(flux))/√2`, SNR objective. Catalog periods/depths are never inputs.

## Measured results

Validation n = 12 (6 hosts, 3 KOI FP, 3 quiet); test n = 12 (6/3/3). Test stars were scored once at the validation-selected thresholds.

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test bal. acc. | Test precision | Test recall | Test specificity | Test Brier | Test ECE | Test perm. p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BLS SNR | 0.528 | 0.861 | 0.877 | 0.750 | 0.667 | 1.000 | 0.500 | — | — | 0.0206 |
| 22 features + logistic | 0.583 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.170 | 0.406 | 0.0011 |
| Window 1D CNN | 0.667 | 1.000 | 1.000 | 0.667 | 0.600 | 1.000 | 0.333 | 0.071 | 0.123 | 0.0011 |
| Constant 0.5 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.250 | 0.000 | 1.000 |

Thresholds: BLS 57.55, logistic 0.5646, CNN 0.1882, constant −0.5.

Test confusion matrices (rows actual non-host/host, columns call non-host/host):

- BLS: `[[3, 3], [0, 6]]`
- Logistic: `[[6, 0], [0, 6]]`
- CNN: `[[2, 4], [0, 6]]`
- Constant: `[[0, 6], [0, 6]]`

### Subgroup error rates

| Model | Split | Host recall | KOI-FP flag rate | Quiet flag rate | Host vs KOI-FP AUC | Host vs quiet AUC |
|---|---|---:|---:|---:|---:|---:|
| BLS SNR | validation | 1.000 | 1.000 | 0.333 | 0.389 | 0.667 |
| BLS SNR | test | 1.000 | 1.000 | 0.000 | 0.722 | 1.000 |
| Logistic | validation | 0.833 | 0.667 | 0.000 | 0.333 | 0.833 |
| Logistic | test | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| CNN | validation | 1.000 | 0.667 | 0.333 | 0.389 | 0.944 |
| CNN | test | 1.000 | 1.000 | 0.333 | 1.000 | 1.000 |

Validation thresholds are from the published table; subgroup AUCs in the app's Scores are recomputed live from committed star scores for any threshold you drag.

### Calibration

- Logistic: validation Brier 0.240, log loss 0.675, ECE 0.077; test Brier 0.170, log loss 0.529, ECE 0.406.
- CNN: validation Brier 0.218, log loss 0.945, ECE 0.298; test Brier 0.071, log loss 0.234, ECE 0.123.
- BLS SNR is an uncalibrated detection statistic; Brier, log loss and ECE are reported as not applicable.

Perfect test ranking does not imply calibrated probabilities: logistic test ECE 0.406 is a clear failure of calibration at n = 12.

### Window-level secondary metrics (CNN, threshold fixed at 0.5)

Windows inherit their star's label, so these numbers are descriptive only and are never used for selection.

| Split | Windows | ROC-AUC | PR-AUC | Balanced acc. | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 253 | 0.697 | 0.611 | 0.700 | 0.252 | 0.225 |
| Test | 253 | 0.957 | 0.968 | 0.874 | 0.093 | 0.089 |

## Known limitations and failure modes

- **Small sample:** 48 stars, 12 test stars; one star can move cohort rates by 1/6 or 1/3. Exact permutation p-values are reported for context; the minimum attainable one-sided p for 6 vs 6 is 1/924.
- **Unstable calibration:** logistic test ECE 0.406 vs validation 0.077 shows how brittle small-sample calibration is.
- **Catalog pseudo-labels:** "quiet" can contain real transits or undiscovered planets (KIC 3342210 shows blind BLS power 300.0 at 10,669 ppm); KOI false positives are a mixed class.
- **Label noise inside hosts:** a host star's individual 8-day windows may contain no transit; window labels are inherited.
- **Single quarter per star:** no multi-quarter agreement, centroid motion, pixel-level diagnostics, odd–even vetting by analysts, or population-level recovery calibration. The Recovery tab tests one post-flattening box injection at a time.
- **Cohort shift:** selection windows (Kp, depth, period) are matched approximately; models may exploit photometric systematics that correlate with cohort selection. This is not an all-sky validation.
- **Comparison fairness:** C and early-stopping epoch were selected on the same 12 validation stars used for threshold selection, and the logistic model's validation AUC 0.583 is near chance. The validation split is small.

## Provenance

Every reported number is produced by `scripts/train_models.py` and stored in `reports/metrics.json`, `reports/star_predictions.csv`, `reports/window_predictions.csv`, `reports/feature_coefficients.csv` and `reports/cnn_training_history.csv`. Tests in `tests/test_metrics.py` recompute test metrics, thresholds and window-to-star aggregation from the committed artifacts.

Seeds: split 42; model logistic `random_state=42`; CNN `torch.manual_seed(42)`. Training runtime recorded in `metrics.json` (~45 s, CPU).
