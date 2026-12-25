# Evaluation protocol

1. Use the fixed train, validation, and test target names committed in `scripts/train_models.py`.
2. Download and detrend only real Kepler/MAST data.
3. Construct 8-day windows from each retained target.
4. Fit normalization and models only on train targets.
5. Use validation targets to choose a threshold at 5% false-positive rate.
6. Evaluate BLS, logistic features, and CNN once on test targets.
7. Report ROC-AUC, PR-AUC, precision, recall, F1, balanced accuracy, Brier, ECE, and confusion matrix.

No window, quarter, target, or catalog parameter may cross between train and validation/test. Preprocessing statistics are computed without target labels and target-specific split isolation is required.
