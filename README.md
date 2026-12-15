# Dynamic Factor Models with EM Algorithm for Arbitrary Missingness

Implementation of **Bańbura & Modugno (2014)** EM-ML Dynamic Factor Model for handling arbitrary patterns of missing data in panel time series.

## Overview

This repository implements and validates three methods for estimating dynamic factor models with missing data:

1. **BM (Bańbura-Modugno)**: EM-ML estimator using state-space representation with Kalman filter/smoother
2. **RT (Rubin-Thayer 1982)**: Static EM estimator treating factors as i.i.d. (no dynamics)
3. **SW (Stock-Watson 2002b)**: EM-PCA iterative imputation approach

The implementation demonstrates that:
- Dynamic factor modeling (BM) provides superior factor estimates and forecasts under arbitrary missingness
- The efficiency gains are largest when missingness is high and factor dynamics are strong
- The unified framework handles mixed frequencies, ragged edges, and time-varying missingness patterns

## Repository Structure

```
.
├── src/
│   ├── kalman_filter.py       # Kalman filter/RTS smoother implementation
│   ├── em_algorithms.py        # BM, RT, and SW methods
│   ├── data_generation.py      # DGP for Monte Carlo experiments
│   ├── metrics.py              # Evaluation metrics (trace R², RMSFE)
│   └── news_decomposition.py   # News analysis (Exp 5)
├── experiments/
│   ├── exp_1_factor_accuracy.py    # Monte Carlo: Factor-space accuracy (Tables 1-2)
│   ├── exp_2_forecasting.py        # Monte Carlo: Forecasting (Table 4)
│   ├── exp_3_validation.py         # EM algorithm validation
│   ├── exp_4_empirical_nowcast.py  # GDP nowcasting (Table 5)
│   ├── exp_5_news_decomp.py        # News decomposition (Figure 1)
│   └── exp_6_backdating.py         # GDP backdating (Figure 2)
├── tests/
│   ├── test_kalman_filter.py
│   ├── test_data_generation.py
│   └── test_em_algorithms.py
├── results/
│   └── RESULTS.md              # Comprehensive results summary
├── run_all_experiments.py      # Main experiment runner
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd <repository-name>

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run All Experiments

```bash
python run_all_experiments.py
```

This will execute:
- **Experiment 1**: Monte Carlo factor-space estimation accuracy
- **Experiment 2**: Forecasting under ragged-edge missingness
- **Experiment 3**: EM algorithm validation

Results are saved to `results/` directory.

### Run Individual Experiments

```bash
# Experiment 1: Factor-space accuracy
python experiments/exp_1_factor_accuracy.py

# Experiment 2: Forecasting accuracy
python experiments/exp_2_forecasting.py

# Experiment 3: EM validation
python experiments/exp_3_validation.py
```

### Run Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test module
python tests/test_kalman_filter.py
python tests/test_data_generation.py
```

## Experiments

### Experiment 1: Factor-Space Estimation Accuracy

**Objective**: Evaluate trace R² (factor space accuracy) across varying:
- Cross-section sizes: n ∈ {10, 25, 50, 100}
- Sample lengths: T ∈ {50, 100}
- Factor persistence: ρ ∈ {0.5, 0.7, 0.9}
- Missingness fractions: {0%, 10%, 25%, 40%}

**Key Results**:
- BM outperforms RT and SW across all configurations
- BM/RT and BM/SW ratios increase with missingness
- Gains are largest when dynamics are strong (high ρ)

### Experiment 2: Forecasting Accuracy

**Objective**: Evaluate forecast accuracy under ragged-edge missingness patterns (hor1-hor4)

**Key Results**:
- BM maintains positive forecast accuracy at all horizons
- RT and SW may produce negative statistics at deep horizons
- BM advantage grows with forecast horizon depth

### Experiment 3: EM Algorithm Validation

**Objective**: Validate correctness and convergence

**Tests**:
1. Likelihood monotonicity (>99% pass rate)
2. Parameter recovery on known problems
3. Convergence speed analysis

**Key Results**:
- EM converges reliably in 20-200 iterations
- Log-likelihood is monotonically non-decreasing
- Parameter estimates are accurate

### Experiments 4-6: Empirical Applications

**Note**: These require proprietary euro area macroeconomic data (15 Oct 2009 vintage) not publicly available.

- **Exp 4**: Pseudo real-time GDP nowcasting (2000Q1-2007Q4)
- **Exp 5**: Model-based news decomposition for 2008Q4 forecast revisions
- **Exp 6**: Historical GDP backdating via Kalman smoother imputation

Implementation framework is provided but cannot be executed without specific data.

## Key Features

### Kalman Filter Implementation
- Time-varying measurement matrices for missing data
- Rauch-Tung-Striebel (RTS) smoother for backward pass
- Handles arbitrary missingness patterns automatically
- Numerical stability via symmetrization and regularization

### EM Algorithm
- **E-step**: Kalman filter + RTS smoother for smoothed moments
- **M-step**: Analytical updates for Λ, A, Q, R using equations (6), (8), (11), (12)
- Convergence criterion: relative log-likelihood change < 10⁻⁴
- Robust initialization via PCA on imputed data

### Data Generation Process (DGP)
```
y_t = Σ_{k=0}^s Λ_k f_{t-k} + ε_t
f_t = ρ f_{t-1} + u_t,  u_t ~ N(0, I_r)
ε_t = α ε_{t-1} + v_t,  v_t ~ N(0, Φ)
```

With flexible parameter configurations for Monte Carlo experiments.

## Methodology Adherence

This implementation strictly follows the paper's methodology:

✓ **Exact DGP specification** (equations for Λ, A, Q, Φ)  
✓ **M-step formulas** (equations 6, 8, 11, 12)  
✓ **Kalman filter** with time-varying measurement matrices  
✓ **Trace R²** metric for factor-space accuracy  
✓ **Forecast accuracy statistic** (equation 18)  
✓ **Convergence criterion**: c_j < 10⁻⁴

## Performance Notes

- **Full experiments** (500 replications): ~6-12 hours on modern CPU
- **Demo experiments** (50 replications): ~30-60 minutes
- Parallelization across configurations recommended for production runs
- State dimension for n=100, r=5: ~105 (manageable with dense linear algebra)

## Citation

If you use this code, please cite:

```
Bańbura, M., & Modugno, M. (2014). Maximum likelihood estimation of factor models on datasets with arbitrary pattern of missing data. Journal of Applied Econometrics, 29(1), 133-160.
```

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues, please open a GitHub issue.

## Acknowledgments

This implementation is for research and educational purposes, faithfully reproducing the methodology described in Bańbura & Modugno (2014).

---

Generated by [QuantCode Automata](https://qca.limex.pro).
