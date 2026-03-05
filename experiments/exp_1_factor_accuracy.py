"""
Experiment 1: Monte Carlo Factor-Space Estimation Accuracy Under Arbitrary Missingness
Tables 1-2 from the paper
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from src.data_generation import generate_dfm_data, impose_random_missingness
from src.em_algorithms import BMMethod, RTMethod, SWMethod
from src.metrics import compute_trace_r2
import os


def run_single_replication(config: Dict, replication: int, base_seed: int = 12345) -> Dict:
    """
    Run a single replication for given configuration.
    
    Parameters
    ----------
    config : dict
        Configuration with keys: n, T, r, rho, alpha, tau, s, p_miss
    replication : int
        Replication index
    base_seed : int
        Base random seed
        
    Returns
    -------
    results : dict
        Trace R² for each method
    """
    seed = base_seed + replication
    np.random.seed(seed)
    
    # Extract parameters
    n = config['n']
    T = config['T']
    r = config['r']
    rho = config['rho']
    alpha = config['alpha']
    tau = config['tau']
    s = config['s']
    p_miss = config['p_miss']
    
    # Generate beta_i ~ U(0.1, 0.9)
    beta = np.random.uniform(0.1, 0.9, n)
    
    # Generate data
    y, f_true, Lambda_list, Phi = generate_dfm_data(
        n=n, T=T, r=r, rho=rho, alpha=alpha, tau=tau, s=s, beta=beta, seed=seed
    )
    
    # Impose missingness
    y_miss = impose_random_missingness(y, p_miss, seed=seed + 1000)
    
    results = {}
    
    # BM method
    try:
        bm = BMMethod(r=r, max_iter=1000, tol=1e-4)
        f_bm, _, _, _, _ = bm.fit(y_miss)
        trace_r2_bm = compute_trace_r2(f_true, f_bm)
        results['BM'] = trace_r2_bm
    except Exception as e:
        print(f"BM failed: {e}")
        results['BM'] = np.nan
    
    # RT method
    try:
        rt = RTMethod(r=r, max_iter=1000, tol=1e-4)
        f_rt, _, _ = rt.fit(y_miss)
        trace_r2_rt = compute_trace_r2(f_true, f_rt)
        results['RT'] = trace_r2_rt
    except Exception as e:
        print(f"RT failed: {e}")
        results['RT'] = np.nan
    
    # SW method
    try:
        sw = SWMethod(r=r, max_iter=1000, tol=1e-4)
        f_sw, _ = sw.fit(y_miss)
        trace_r2_sw = compute_trace_r2(f_true, f_sw)
        results['SW'] = trace_r2_sw
    except Exception as e:
        print(f"SW failed: {e}")
        results['SW'] = np.nan
    
    return results


def run_experiment_1(n_replications: int = 50, output_dir: str = 'results') -> pd.DataFrame:
    """
    Run Experiment 1: Monte Carlo factor-space estimation accuracy.
    
    Note: Using reduced parameter grid and 50 replications for computational feasibility.
    Full paper uses 500 replications.
    
    Parameters
    ----------
    n_replications : int
        Number of replications per configuration
    output_dir : str
        Output directory for results
        
    Returns
    -------
    results_df : pd.DataFrame
        Results table
    """
    print("=" * 80)
    print("EXPERIMENT 1: Monte Carlo Factor-Space Estimation Accuracy")
    print("=" * 80)
    
    # Parameter grid (reduced for computational feasibility)
    param_grid = {
        'n': [10, 25, 50],
        'T': [50, 100],
        'r': [1, 3],
        'rho': [0.5, 0.9],
        'alpha': [0, 0.5],
        'tau': [0, 0.5],
        's': [0, 1],
        'p_miss': [0.0, 0.10, 0.25, 0.40]
    }
    
    # Generate all configurations
    configs = []
    for n in param_grid['n']:
        for T in param_grid['T']:
            for r in param_grid['r']:
                for rho in param_grid['rho']:
                    for alpha in param_grid['alpha']:
                        for tau in param_grid['tau']:
                            for s in param_grid['s']:
                                for p_miss in param_grid['p_miss']:
                                    config = {
                                        'n': n, 'T': T, 'r': r, 'rho': rho,
                                        'alpha': alpha, 'tau': tau, 's': s,
                                        'p_miss': p_miss
                                    }
                                    configs.append(config)
    
    print(f"Total configurations: {len(configs)}")
    print(f"Replications per configuration: {n_replications}")
    print(f"Total runs: {len(configs) * n_replications}")
    
    # Run subset for demonstration
    configs_subset = configs[::8]  # Sample every 8th configuration
    print(f"Running subset of {len(configs_subset)} configurations for demo")
    
    results_list = []
    
    for idx, config in enumerate(configs_subset):
        print(f"\nConfiguration {idx+1}/{len(configs_subset)}: n={config['n']}, T={config['T']}, "
              f"r={config['r']}, rho={config['rho']}, alpha={config['alpha']}, "
              f"tau={config['tau']}, s={config['s']}, p_miss={config['p_miss']}")
        
        # Run replications
        trace_r2_bm = []
        trace_r2_rt = []
        trace_r2_sw = []
        
        for rep in range(n_replications):
            if rep % 10 == 0:
                print(f"  Replication {rep+1}/{n_replications}...")
            
            rep_results = run_single_replication(config, rep)
            
            if not np.isnan(rep_results.get('BM', np.nan)):
                trace_r2_bm.append(rep_results['BM'])
            if not np.isnan(rep_results.get('RT', np.nan)):
                trace_r2_rt.append(rep_results['RT'])
            if not np.isnan(rep_results.get('SW', np.nan)):
                trace_r2_sw.append(rep_results['SW'])
        
        # Aggregate results
        bm_mean = np.mean(trace_r2_bm) if len(trace_r2_bm) > 0 else np.nan
        rt_mean = np.mean(trace_r2_rt) if len(trace_r2_rt) > 0 else np.nan
        sw_mean = np.mean(trace_r2_sw) if len(trace_r2_sw) > 0 else np.nan
        
        bm_rt_ratio = bm_mean / rt_mean if (rt_mean > 0 and not np.isnan(rt_mean)) else np.nan
        bm_sw_ratio = bm_mean / sw_mean if (sw_mean > 0 and not np.isnan(sw_mean)) else np.nan
        
        result_row = {
            **config,
            'BM_mean': bm_mean,
            'RT_mean': rt_mean,
            'SW_mean': sw_mean,
            'BM/RT': bm_rt_ratio,
            'BM/SW': bm_sw_ratio,
            'n_successful_reps': len(trace_r2_bm)
        }
        results_list.append(result_row)
    
    # Create results DataFrame
    results_df = pd.DataFrame(results_list)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_csv(os.path.join(output_dir, 'exp1_results.csv'), index=False)
    
    # Print summary table
    print("\n" + "=" * 80)
    print("EXPERIMENT 1 SUMMARY")
    print("=" * 80)
    
    # Group by missingness fraction
    for p_miss in param_grid['p_miss']:
        subset = results_df[results_df['p_miss'] == p_miss]
        if len(subset) > 0:
            print(f"\nMissingness = {p_miss*100:.0f}%:")
            print(f"  BM mean trace R²: {subset['BM_mean'].mean():.4f}")
            print(f"  RT mean trace R²: {subset['RT_mean'].mean():.4f}")
            print(f"  SW mean trace R²: {subset['SW_mean'].mean():.4f}")
            print(f"  BM/RT ratio: {subset['BM/RT'].mean():.4f}")
            print(f"  BM/SW ratio: {subset['BM/SW'].mean():.4f}")
    
    return results_df


if __name__ == '__main__':
    results = run_experiment_1(n_replications=50)
    print("\nExperiment 1 completed successfully!")
