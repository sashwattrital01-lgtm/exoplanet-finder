# Model card

## Intended use

This prototype demonstrates by-target transit classification on a small real Kepler subset. It may support method exploration and portfolio evaluation. It is not a planet-discovery or operational astrophysics system.

## Models

- BLS maximum detection power over a documented period/duration grid.
- Balanced logistic regression on 10 statistical windows features.
- A small 1D ConvNet with two convolutional blocks and one dense layer.

## Target unit

Every split is partitioned by star/KIC name. No target appears in more than one split. Catalog parameters are excluded from model inputs.

## Labels

Confirmed Kepler planet host = 1. A configured KIC control absent from the confirmed-host list = 0. The label is a catalog/selection rule and does not assert a transit in every host window.

## Metrics

The committed test artifact reports ROC-AUC, PR-AUC, precision, recall, F1, balanced accuracy, Brier score, ECE, and a confusion matrix.

## Failure modes

Small target count, target-specific systematics, cadence gaps, stellar variability, undiscovered planets in controls, false positives in hosts, and distribution shift in alternate surveys.
