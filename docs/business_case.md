# Decision memo — Exoplanet Finder v0.3.0

## User

A Kepler/transit-survey analyst or citizen-science reviewer who receives a queue of candidate light curves and needs a transparent way to prioritise which ones deserve human vetting first.

## Decision

**Route a star to human review in priority order; never make an automated discovery or vetting decision.** In Signals each star shows three model verdicts beside its flattened quarter-long curve and blind BLS ephemeris, so a reviewer can see *why* a star was ranked highly or flagged despite its catalog label.

## Evidence

- Real NASA data: 48 stars (24 confirmed hosts, 12 KOI false positives, 12 no-KOI quiet stars), one quarter each, 1,014 eight-day windows.
- One shared, validation-selected decision rule across the BLS baseline, 22-feature logistic model and window CNN, plus a constant chance reference.
- Test n = 12: the two learned models rank all 6 hosts above all 6 negatives (ROC-AUC 1.000; exact one-sided permutation p = 1/924 ≈ 0.0011). BLS baseline test ROC-AUC 0.861.
- At the validation-selected thresholds, logistic test balanced accuracy is 1.000 and its precision and recall are both 1.000; CNN test balanced accuracy is 0.667 (recall 1.000, specificity 0.333). On validation the same models score ROC-AUC 0.583 and 0.667, showing how much one 12-star split can move.

## What the evidence does not support

- **No false-alert cost savings or discoverable-planet yield is claimed.** No labour, telescope-time or follow-up cost assumptions are invented; no monetary value is attached to a score.
- **Not calibrated for operational use.** Logistic test ECE 0.406 is poor despite perfect ranking; the CNN is better calibrated (ECE 0.123) but its validation-selected threshold produces 4 false alarms among 6 test negatives.
- **Hard negatives remain.** KOI false positives carry catalog-vetted transit-like signals. On validation both learned models flag 2 of 3 KOI false positives; on test the CNN flags all 3 plus one quiet star.
- **Small sample.** 12 test stars cannot establish generalisation to a full survey; the validation ranking (0.583/0.667) is the honest warning.

## Why it is useful anyway

1. **Leakage-controlled benchmark.** Star-level holdout, train-only scaling, validation-only model/threshold choice, one test pass, committed predictions re-verified by tests.
2. **A working review cockpit.** For any of the 48 stars a reviewer can inspect the full-quarter curve, the window the CNN liked most, the blind BLS ephemeris, a phase-folded curve, a 22-feature z-score audit and per-window CNN scores — offline from committed artifacts.
3. **A clear list of what to do next.** Repeated injection trials across depths, periods and observation gaps to estimate detection efficiency, multi-quarter agreement and centroid vetting, a larger cohort, repeated resampled splits, and probability calibration on bigger validation samples.

## Recommendation

Use the console to explain and prioritise candidates for human review and to teach the failure modes of transit-vetting models. Do not use any score here as evidence of a planet or as a trigger for telescope follow-up.
