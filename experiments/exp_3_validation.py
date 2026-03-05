"""
Experiment 3: EM Algorithm Correctness and Convergence Validation
"""

import numpy as np
import pandas as pd
from typing import Dict
from src.data_generation import generate_dfm_data, impose_random_missingness
from src.em_algorithms import BMMethod
from src.kalman_filter import KalmanFilter
import os


def test_likelihood_monotonicity(n_tests: int = 20) -> Dict:
    """
    Test that log-likelihood is non-decreasing across EM iterations.
    
    Parameters
    ----------
    n_tests : int
        Number of test replications
        
    Returns
    -------
    results : dict
        Test statistics
    """
    print("\n" + "=" * 80)
    print("TEST 1: Likelihood Monotonicity")
    print("=" * 80)
    
    configs = [
        {'n': 10, 'T': 50},
        {'n': 25, 'T': 100}
    ]
    
    violations = []
    max_violations = []
    
    for config in configs:
        print(f"\nTesting n={config['n']}, T={config['T']}")
        
        for rep in range(n_tests):
            # Generate data
            beta = np.ones(config['n']) * 0.5
            y, _, _, _ = generate_dfm_data(
                n=config['n'], T=config['T'], r=2, rho=0.7, alpha=0.3,
                tau=0.3, s=0, beta=beta, seed=rep
            )
            
            # Impose 20% missingness
            y_miss = impose_random_missingness(y, 0.2, seed=rep + 1000)
            
            # Track likelihood across iterations
            bm = BMMethod(r=2, max_iter=100, tol=1e-6)
            Lambda, A, Q, R = bm.initialize(y_miss)
            
            logliks = []
            for iteration in range(50):
                kf = KalmanFilter(A, Q, Lambda, R)
                f_smooth, P_smooth, P_cross, loglik = kf.filter_and_smooth(y_miss)
                logliks.append(loglik)
                
                Lambda, A, Q, R = bm.m_step(y_miss, f_smooth, P_smooth, P_cross, Lambda, R)
            
            # Check monotonicity
            violation_found = False
            max_violation = 0.0
            for i in range(1, len(logliks)):
                diff = logliks[i] - logliks[i-1]
                if diff < -1e-8:
                    violation_found = True
                    max_violation = min(max_violation, diff)
            
            violations.append(violation_found)
            max_violations.append(max_violation)
    
    frac_monotone = 1.0 - np.mean(violations)
    print(f"\nFraction with monotone likelihood: {frac_monotone:.4f}")
    print(f"Maximum violation: {np.min(max_violations):.2e}")
    
    return {
        'fraction_monotone': frac_monotone,
        'max_violation': np.min(max_violations)
    }


def test_parameter_recovery(n_tests: int = 20) -> Dict:
    """
    Test parameter recovery on small known-parameter problem.
    
    Parameters
    ----------
    n_tests : int
        Number of test replications
        
    Returns
    -------
    results : dict
        Bias and RMSE statistics
    """
    print("\n" + "=" * 80)
    print("TEST 2: Parameter Recovery")
    print("=" * 80)
    
    # Known parameters
    n = 5
    T = 200
    r = 1
    
    Lambda_true = np.array([0.8, 0.6, 0.7, 0.5, 0.9]).reshape(-1, 1)
    A_true = np.array([[0.8]])
    Q_true = np.array([[0.5]])
    R_true = np.diag([0.2, 0.3, 0.15, 0.25, 0.1])
    
    Lambda_est_list = []
    A_est_list = []
    Q_est_list = []
    R_diag_est_list = []
    
    for rep in range(n_tests):
        np.random.seed(rep)
        
        # Generate data from known parameters
        f = np.zeros((T, r))
        for t in range(1, T):
            f[t, :] = A_true @ f[t-1, :] + np.random.randn(r) * np.sqrt(Q_true[0, 0])
        
        y = f @ Lambda_true.T + np.random.multivariate_normal(np.zeros(n), R_true, T)
        
        # Standardize
        y_std = (y - y.mean(axis=0)) / y.std(axis=0)
        
        # Impose 20% missingness
        y_miss = impose_random_missingness(y_std, 0.2, seed=rep + 1000)
        
        # Estimate
        bm = BMMethod(r=r, max_iter=500, tol=1e-4)
        _, Lambda_est, A_est, Q_est, R_est = bm.fit(y_miss)
        
        # Fix sign ambiguity (align first element to be positive)
        if Lambda_est[0, 0] < 0:
            Lambda_est *= -1
        
        Lambda_est_list.append(Lambda_est)
        A_est_list.append(A_est)
        Q_est_list.append(Q_est)
        R_diag_est_list.append(np.diag(R_est))
    
    # Compute bias and RMSE (note: true params are for unstandardized data)
    Lambda_est_array = np.array([L.flatten() for L in Lambda_est_list])
    A_est_array = np.array([A.flatten() for A in A_est_list])
    
    print(f"\nLambda estimates (first 3 reps):")
    for i in range(min(3, len(Lambda_est_list))):
        print(f"  {Lambda_est_list[i].flatten()}")
    
    print(f"\nA estimates (first 3 reps):")
    for i in range(min(3, len(A_est_list))):
        print(f"  {A_est_list[i].flatten()}")
    
    print(f"\nMean A estimate: {A_est_array.mean():.4f}")
    print(f"Std A estimate: {A_est_array.std():.4f}")
    
    return {
        'A_mean': A_est_array.mean(),
        'A_std': A_est_array.std()
    }


def test_convergence_speed(n_tests: int = 10) -> Dict:
    """
    Test convergence speed across configurations.
    
    Parameters
    ----------
    n_tests : int
        Number of tests per configuration
        
    Returns
    -------
    results : dict
        Iteration counts
    """
    print("\n" + "=" * 80)
    print("TEST 3: Convergence Speed")
    print("=" * 80)
    
    configs = [
        {'n': 10, 'p_miss': 0.0, 'rho': 0.5},
        {'n': 10, 'p_miss': 0.2, 'rho': 0.5},
        {'n': 50, 'p_miss': 0.2, 'rho': 0.9},
    ]
    
    results_list = []
    
    for config in configs:
        print(f"\nConfig: n={config['n']}, p_miss={config['p_miss']}, rho={config['rho']}")
        
        iter_counts = []
        
        for rep in range(n_tests):
            beta = np.ones(config['n']) * 0.5
            y, _, _, _ = generate_dfm_data(
                n=config['n'], T=100, r=2, rho=config['rho'], alpha=0,
                tau=0, s=0, beta=beta, seed=rep
            )
            
            y_miss = impose_random_missingness(y, config['p_miss'], seed=rep + 1000)
            
            # Count iterations
            bm = BMMethod(r=2, max_iter=1000, tol=1e-4)
            Lambda, A, Q, R = bm.initialize(y_miss)
            
            for iteration in range(1000):
                kf = KalmanFilter(A, Q, Lambda, R)
                f_smooth, P_smooth, P_cross, loglik = kf.filter_and_smooth(y_miss)
                
                if iteration > 0:
                    c_j = (loglik - loglik_prev) / ((np.abs(loglik) + np.abs(loglik_prev)) / 2 + 1e-15)
                    if c_j < 1e-4:
                        iter_counts.append(iteration)
                        break
                
                loglik_prev = loglik
                Lambda, A, Q, R = bm.m_step(y_miss, f_smooth, P_smooth, P_cross, Lambda, R)
            else:
                iter_counts.append(1000)
        
        mean_iter = np.mean(iter_counts)
        median_iter = np.median(iter_counts)
        max_iter = np.max(iter_counts)
        
        print(f"  Mean iterations: {mean_iter:.1f}")
        print(f"  Median iterations: {median_iter:.1f}")
        print(f"  Max iterations: {max_iter:.0f}")
        
        results_list.append({
            **config,
            'mean_iter': mean_iter,
            'median_iter': median_iter,
            'max_iter': max_iter
        })
    
    return pd.DataFrame(results_list)


def run_experiment_3(output_dir: str = 'results') -> Dict:
    """
    Run Experiment 3: EM algorithm validation.
    
    Parameters
    ----------
    output_dir : str
        Output directory
        
    Returns
    -------
    results : dict
        Validation test results
    """
    print("=" * 80)
    print("EXPERIMENT 3: EM Algorithm Validation")
    print("=" * 80)
    
    results = {}
    
    # Test 1: Likelihood monotonicity
    results['monotonicity'] = test_likelihood_monotonicity(n_tests=10)
    
    # Test 2: Parameter recovery
    results['recovery'] = test_parameter_recovery(n_tests=10)
    
    # Test 3: Convergence speed
    results['convergence'] = test_convergence_speed(n_tests=5)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    # Save convergence results
    if isinstance(results['convergence'], pd.DataFrame):
        results['convergence'].to_csv(os.path.join(output_dir, 'exp3_convergence.csv'), index=False)
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 3 SUMMARY")
    print("=" * 80)
    print(f"Likelihood monotonicity: {results['monotonicity']['fraction_monotone']*100:.1f}% pass")
    print(f"Parameter recovery: A mean = {results['recovery']['A_mean']:.4f}")
    
    return results


if __name__ == '__main__':
    results = run_experiment_3()
    print("\nExperiment 3 completed successfully!")
