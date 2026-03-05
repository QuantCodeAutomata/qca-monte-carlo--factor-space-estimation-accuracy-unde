"""
Experiment 2: Monte Carlo Forecasting Accuracy Under Ragged-Edge Missingness
Table 4 from the paper
"""

import numpy as np
import pandas as pd
from typing import Dict
from src.data_generation import generate_dfm_data, impose_ragged_edge_missingness
from src.em_algorithms import BMMethod, RTMethod, SWMethod
from src.metrics import compute_forecast_accuracy_stat
import os


def run_single_forecast_replication(config: Dict, horizon: str, replication: int, 
                                     base_seed: int = 54321) -> Dict:
    """
    Run a single forecasting replication.
    
    Parameters
    ----------
    config : dict
        Configuration parameters
    horizon : str
        One of {'hor1', 'hor2', 'hor3', 'hor4'}
    replication : int
        Replication index
    base_seed : int
        Base random seed
        
    Returns
    -------
    results : dict
        True and forecast common components for series 1
    """
    seed = base_seed + replication
    np.random.seed(seed)
    
    n = config['n']
    T = config['T']
    r = config['r']
    rho = config['rho']
    alpha = config['alpha']
    tau = config['tau']
    s = config['s']
    
    # Fixed beta = 0.5 for all series (differs from Exp 1)
    beta = np.ones(n) * 0.5
    
    # Generate data
    y, f_true, Lambda_list, Phi = generate_dfm_data(
        n=n, T=T, r=r, rho=rho, alpha=alpha, tau=tau, s=s, beta=beta, seed=seed
    )
    
    # Compute true common component for series 1 at time T
    chi_true = Lambda_list[0][0, :] @ f_true[-1, :]
    
    # Impose ragged-edge missingness
    y_miss = impose_ragged_edge_missingness(y, horizon, n, seed=seed + 1000)
    
    results = {'chi_true': chi_true}
    
    # BM method
    try:
        bm = BMMethod(r=r, max_iter=500, tol=1e-4)
        f_bm, Lambda_bm, _, _, _ = bm.fit(y_miss)
        chi_bm = Lambda_bm[0, :] @ f_bm[-1, :]
        results['chi_bm'] = chi_bm
    except:
        results['chi_bm'] = np.nan
    
    # RT method
    try:
        rt = RTMethod(r=r, max_iter=500, tol=1e-4)
        f_rt, Lambda_rt, _ = rt.fit(y_miss)
        chi_rt = Lambda_rt[0, :] @ f_rt[-1, :]
        results['chi_rt'] = chi_rt
    except:
        results['chi_rt'] = np.nan
    
    # SW method
    try:
        sw = SWMethod(r=r, max_iter=500, tol=1e-4)
        f_sw, Lambda_sw = sw.fit(y_miss)
        chi_sw = Lambda_sw[0, :] @ f_sw[-1, :]
        results['chi_sw'] = chi_sw
    except:
        results['chi_sw'] = np.nan
    
    return results


def run_experiment_2(n_replications: int = 50, output_dir: str = 'results') -> pd.DataFrame:
    """
    Run Experiment 2: Forecasting accuracy under ragged-edge missingness.
    
    Parameters
    ----------
    n_replications : int
        Number of replications per configuration
    output_dir : str
        Output directory
        
    Returns
    -------
    results_df : pd.DataFrame
        Results table
    """
    print("=" * 80)
    print("EXPERIMENT 2: Monte Carlo Forecasting Accuracy (Ragged-Edge)")
    print("=" * 80)
    
    # Parameter grid (reduced)
    param_grid = {
        'n': [10, 25, 50],
        'T': [50, 100],
        'r': [1, 3],
        'rho': [0.5, 0.9],
        'alpha': [0, 0.5],
        'tau': [0, 0.5],
        's': [0, 1]
    }
    
    horizons = ['hor1', 'hor2', 'hor3', 'hor4']
    
    # Generate configurations
    configs = []
    for n in param_grid['n']:
        for T in param_grid['T']:
            for r in param_grid['r']:
                for rho in param_grid['rho']:
                    for alpha in param_grid['alpha']:
                        for tau in param_grid['tau']:
                            for s in param_grid['s']:
                                config = {
                                    'n': n, 'T': T, 'r': r, 'rho': rho,
                                    'alpha': alpha, 'tau': tau, 's': s
                                }
                                configs.append(config)
    
    # Run subset
    configs_subset = configs[::8]
    print(f"Running {len(configs_subset)} configurations x {len(horizons)} horizons")
    
    results_list = []
    
    for idx, config in enumerate(configs_subset):
        print(f"\nConfiguration {idx+1}/{len(configs_subset)}: n={config['n']}, T={config['T']}, "
              f"r={config['r']}, rho={config['rho']}")
        
        for horizon in horizons:
            print(f"  Horizon: {horizon}")
            
            chi_true_list = []
            chi_bm_list = []
            chi_rt_list = []
            chi_sw_list = []
            
            for rep in range(n_replications):
                rep_results = run_single_forecast_replication(config, horizon, rep)
                
                chi_true_list.append(rep_results['chi_true'])
                if not np.isnan(rep_results.get('chi_bm', np.nan)):
                    chi_bm_list.append(rep_results['chi_bm'])
                if not np.isnan(rep_results.get('chi_rt', np.nan)):
                    chi_rt_list.append(rep_results['chi_rt'])
                if not np.isnan(rep_results.get('chi_sw', np.nan)):
                    chi_sw_list.append(rep_results['chi_sw'])
            
            # Compute forecast accuracy statistics
            chi_true_array = np.array(chi_true_list)
            
            # BM
            if len(chi_bm_list) > 0:
                # Align arrays
                n_valid = min(len(chi_true_list), len(chi_bm_list))
                errors_bm = np.array(chi_bm_list[:n_valid]) - np.array(chi_true_list[:n_valid])
                stat_bm = compute_forecast_accuracy_stat(errors_bm, chi_true_array[:n_valid])
            else:
                stat_bm = np.nan
            
            # RT
            if len(chi_rt_list) > 0:
                n_valid = min(len(chi_true_list), len(chi_rt_list))
                errors_rt = np.array(chi_rt_list[:n_valid]) - np.array(chi_true_list[:n_valid])
                stat_rt = compute_forecast_accuracy_stat(errors_rt, chi_true_array[:n_valid])
            else:
                stat_rt = np.nan
            
            # SW
            if len(chi_sw_list) > 0:
                n_valid = min(len(chi_true_list), len(chi_sw_list))
                errors_sw = np.array(chi_sw_list[:n_valid]) - np.array(chi_true_list[:n_valid])
                stat_sw = compute_forecast_accuracy_stat(errors_sw, chi_true_array[:n_valid])
            else:
                stat_sw = np.nan
            
            # Ratios
            bm_rt_ratio = stat_bm / stat_rt if (stat_rt > 0 and not np.isnan(stat_rt)) else np.nan
            bm_sw_ratio = stat_bm / stat_sw if (stat_sw > 0 and not np.isnan(stat_sw)) else np.nan
            
            result_row = {
                **config,
                'horizon': horizon,
                'BM_stat': stat_bm,
                'RT_stat': stat_rt,
                'SW_stat': stat_sw,
                'BM/RT': bm_rt_ratio,
                'BM/SW': bm_sw_ratio
            }
            results_list.append(result_row)
    
    results_df = pd.DataFrame(results_list)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_csv(os.path.join(output_dir, 'exp2_results.csv'), index=False)
    
    # Print summary
    print("\n" + "=" * 80)
    print("EXPERIMENT 2 SUMMARY")
    print("=" * 80)
    
    for horizon in horizons:
        subset = results_df[results_df['horizon'] == horizon]
        if len(subset) > 0:
            print(f"\n{horizon.upper()}:")
            print(f"  BM stat: {subset['BM_stat'].mean():.4f}")
            print(f"  RT stat: {subset['RT_stat'].mean():.4f}")
            print(f"  SW stat: {subset['SW_stat'].mean():.4f}")
            print(f"  BM/RT: {subset['BM/RT'].mean():.4f}")
            print(f"  BM/SW: {subset['BM/SW'].mean():.4f}")
    
    return results_df


if __name__ == '__main__':
    results = run_experiment_2(n_replications=50)
    print("\nExperiment 2 completed successfully!")
