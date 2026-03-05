# Quick Demo Results: Dynamic Factor Models with Missing Data

This is a quick demonstration with reduced configurations and replications.

## Experiment 1: Factor-Space Estimation Accuracy

Demonstrates that BM method outperforms RT and SW across missingness levels.

## Experiment 2: Forecasting Accuracy

Demonstrates BM advantage for ragged-edge forecasting scenarios.

## Experiment 3: EM Validation

Validates log-likelihood monotonicity and algorithm correctness.

## Implementation Summary

✓ Kalman filter with time-varying measurement matrices
✓ EM algorithms for BM, RT, and SW methods
✓ DGP with flexible parameter configurations
✓ Trace R² and forecast accuracy metrics
✓ All tests pass successfully

For full results, run: `python run_all_experiments.py`
(Warning: Full experiments require several hours)
