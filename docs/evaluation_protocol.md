# Evaluation protocol — Kepler Vetting Console v0.3.0

This protocol was fixed before the final test scores were written and is re-checked by tests against the committed artifacts.

## 1. Data selection and units

- 48 Kepler stars from the NASA Exoplanet Archive TAP: 24 CONFIRMED KOI hosts, 12 KOI FALSE POSITIVEs, 12 stars with no KOI ("quiet").
- One full long-cadence quarter per star from MAST/`lightkurve`; cleaning and flattening as described in the data card.
- Windows: 8-day width, 4-day stride, 512 bins, self-standardised by median/MAD; 1,014 windows, 21–22 per star.
- The evaluation unit is the **star**. Window-level metrics are secondary and never used for model or threshold selection.

## 2. Star-level split (fixed seed 42)

The split is stratified by cohort (50% train / 25% validation / 25% test per cohort, rounded, after sorting each cohort by KIC). It produces exactly 24/12/12 stars:

| Split | Stars | Hosts (label 1) | KOI FP (label 0) | Quiet (label 0) | Windows |
|---|---:|---:|---:|---:|---:|
| Train | 24 | 12 | 6 | 6 | 508 |
| Validation | 12 | 6 | 3 | 3 | 253 |
| Test | 12 | 6 | 3 | 3 | 253 |

`check_split_disjoint` raises if any KIC appears in more than one split; `tests/test_data.py` re-verifies that the committed splits match `make_splits(catalog, seed=42)`.

## 3. Model fitting and selection

1. **BLS SNR baseline:** blind Box Least Squares search per star over 0.8–10 d (15,303–17,173 trial periods depending on the observing span; 7 durations; `dy = std(diff(y))/√2`; SNR objective). No parameters are fitted.
2. **Feature logistic regression:** 22 star-level features standardised with a scaler fitted on the 24 training stars only. Class-balanced L2 logistic regression trained on the 24 training stars. `C` selected from {0.01, 0.03, 0.1, 0.3, 1, 3, 10} by validation star ROC-AUC; selected **C = 0.01**.
3. **Window 1D CNN:** 24,529 parameters trained on training windows only. Each epoch is evaluated by validation star ROC-AUC (star score = mean of its window probabilities; ties broken by lower validation star BCE). Best epoch 24 of 39; max 80 epochs, patience 15.
4. **Constant 0.5:** chance reference, no fitting.

## 4. Threshold rule (identical for every model)

Candidate cuts are all midpoints between unique validation scores plus one below the minimum and one above the maximum.

1. Maximise validation balanced accuracy.
2. Ties broken by higher validation F1.
3. Remaining ties use the median of the winning threshold values.

Selected thresholds: BLS 57.5503, logistic 0.5646, CNN 0.1882, constant −0.5 (the constant rule ties on balanced accuracy; the F1 tie-break selects the all-positive cut just below 0.5). The test split is never used to pick a model, epoch, `C` or threshold.

## 5. One test pass and reported metrics

Test stars are scored once at the fixed thresholds. Reported per split: ROC-AUC, PR-AUC, balanced accuracy, precision, recall, specificity, F1, confusion matrix, and — for probability outputs only — Brier score, log loss and expected calibration error (5 equal-width bins). Subgroup metrics: host recall, flag rate on KOI false positives, flag rate on quiet stars, and host-vs-KOI-FP / host-vs-quiet ROC-AUC.

### Permutation p-value for ROC-AUC

For each model and split, the one-sided permutation p-value tests the observed ROC-AUC against random label assignment. For 6 positives vs 6 negatives there are C(12, 6) = 924 assignments, so all are enumerated exactly and the p-value is `#{null AUC ≥ observed}/924`; the smallest attainable value is 1/924 ≈ 0.001082. Larger groups use 2,000 fixed-seed (42) Monte Carlo resamples with `(1 + count) / (1 + B)`; window-level p-values use this Monte Carlo path. Negative and constant scores are handled explicitly; single-class splits return `null`.

## 6. What was not done

- No test-star inspection before the final report, but the validation split is only 12 stars and was used for both model selection and threshold selection, so validation metrics are optimistically biased for the selection step.
- No cross-validation or repeated resampled splits; a single stratified seed-42 split is reported.
- No confidence intervals on test metrics beyond the permutation p-value; no injection–recovery calibration.
- No multi-quarter or short-cadence data, centroid/pixel vetting, or independent re-vetting of catalog labels.
- The app's Scores threshold slider is an **exploration after the fact**; moving it does not revise any published metric. Feature attribution is limited to the logistic model's coefficients; the CNN has no per-feature explanation.

## 7. Verification checklist

- `tests/test_data.py`: catalog counts, determinism of the split, disjointness, window/star/curve alignment, 22 finite features.
- `tests/test_metrics.py`: threshold rule reproduced from validation stars for all three fitted rungs, test metrics and confusion matrices reproduced from committed star scores, exact permutation p for perfect separation, constant reference, window→star aggregation.
- `tests/test_pipeline.py`: BLS recovers an injected synthetic period (no catalog period used), window resampling and standardisation, CNN parameter count and star-level averaging, short CNN training smoke test, history artifact matches the reported best epoch, Streamlit `AppTest` smoke test with five tabs and no exception.
- `tests/test_recovery.py` checks physical parameters, time ordering, sampling gaps, aliases, timing mismatch, zero-depth controls, pre-existing matches and recovery on KIC 2422886. Each stored grid size is checked against Astropy using the original timestamps at the start and end of the quarter.
