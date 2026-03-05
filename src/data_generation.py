"""
Data Generation Process (DGP) for Monte Carlo Experiments
"""

import numpy as np
from typing import Tuple, Optional


def generate_dfm_data(n: int, T: int, r: int, rho: float, alpha: float, tau: float, 
                      s: int, beta: np.ndarray, burn_in: int = 100,
                      seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate data from dynamic factor model DGP.
    
    DGP:
        y_t = sum_{k=0}^{s} Lambda_k * f_{t-k} + epsilon_t
        f_t = rho * f_{t-1} + u_t,  u_t ~ N(0, I_r)
        epsilon_t = alpha * epsilon_{t-1} + v_t,  v_t ~ N(0, Phi)
    
    Parameters
    ----------
    n : int
        Number of series (cross-section size)
    T : int
        Sample length
    r : int
        Number of factors
    rho : float
        Factor persistence (scalar AR(1) coefficient)
    alpha : float
        Idiosyncratic persistence (scalar AR(1) coefficient)
    tau : float
        Cross-sectional correlation parameter
    s : int
        Distributed lag order (0 or 1)
    beta : np.ndarray, shape (n,)
        Signal-to-noise ratios for each series
    burn_in : int, optional
        Burn-in periods to discard
    seed : int, optional
        Random seed
        
    Returns
    -------
    y : np.ndarray, shape (T, n)
        Generated data (standardized)
    f_true : np.ndarray, shape (T, r)
        True factors
    Lambda_list : list of np.ndarray
        Loading matrices [Lambda_0, ..., Lambda_s]
    Phi : np.ndarray, shape (n, n)
        Idiosyncratic covariance matrix
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate loading matrices Lambda_k for k=0..s
    Lambda_list = []
    for k in range(s + 1):
        Lambda_k = np.random.randn(n, r)
        Lambda_list.append(Lambda_k)
    
    # Compute gamma_i
    gamma = np.zeros(n)
    for i in range(n):
        sum_lambda_sq = 0.0
        for k in range(s + 1):
            for j in range(r):
                sum_lambda_sq += Lambda_list[k][i, j] ** 2
        gamma[i] = (beta[i] / (1 - beta[i])) * (1 / (1 - rho ** 2)) * sum_lambda_sq
    
    # Construct Phi matrix
    Phi = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Phi[i, j] = (tau ** abs(i - j)) * (1 - alpha ** 2) * np.sqrt(gamma[i] * gamma[j])
    
    # Ensure Phi is positive definite
    Phi = 0.5 * (Phi + Phi.T)
    eigvals = np.linalg.eigvalsh(Phi)
    if np.min(eigvals) < 1e-8:
        Phi += (1e-8 - np.min(eigvals)) * np.eye(n)
    
    # Generate factors with burn-in
    T_total = T + burn_in
    f = np.zeros((T_total, r))
    for t in range(1, T_total):
        u_t = np.random.randn(r)
        f[t, :] = rho * f[t - 1, :] + u_t
    
    # Generate idiosyncratic component with burn-in
    epsilon = np.zeros((T_total, n))
    for t in range(1, T_total):
        v_t = np.random.multivariate_normal(np.zeros(n), Phi)
        epsilon[t, :] = alpha * epsilon[t - 1, :] + v_t
    
    # Generate observations
    y = np.zeros((T_total, n))
    for t in range(s, T_total):
        for k in range(s + 1):
            y[t, :] += f[t - k, :] @ Lambda_list[k].T
        y[t, :] += epsilon[t, :]
    
    # Discard burn-in
    y = y[burn_in:, :]
    f_true = f[burn_in:, :]
    
    # Standardize each series
    y_std = np.zeros_like(y)
    for i in range(n):
        mu_i = np.mean(y[:, i])
        sigma_i = np.std(y[:, i])
        if sigma_i > 1e-10:
            y_std[:, i] = (y[:, i] - mu_i) / sigma_i
        else:
            y_std[:, i] = y[:, i] - mu_i
    
    return y_std, f_true, Lambda_list, Phi


def impose_random_missingness(y: np.ndarray, p_miss: float, seed: Optional[int] = None) -> np.ndarray:
    """
    Impose random missingness uniformly across all entries.
    
    Parameters
    ----------
    y : np.ndarray, shape (T, n)
        Data matrix
    p_miss : float
        Fraction of entries to set as missing (0 to 1)
    seed : int, optional
        Random seed
        
    Returns
    -------
    y_miss : np.ndarray, shape (T, n)
        Data with missing values (NaN)
    """
    if seed is not None:
        np.random.seed(seed)
    
    y_miss = y.copy()
    T, n = y.shape
    
    if p_miss > 0:
        mask = np.random.rand(T, n) < p_miss
        y_miss[mask] = np.nan
    
    return y_miss


def impose_ragged_edge_missingness(y: np.ndarray, horizon: str, n: int, 
                                    seed: Optional[int] = None) -> np.ndarray:
    """
    Impose ragged-edge missingness pattern at end of sample.
    
    Parameters
    ----------
    y : np.ndarray, shape (T, n)
        Data matrix
    horizon : str
        One of {'hor1', 'hor2', 'hor3', 'hor4'}
    n : int
        Number of series
    seed : int, optional
        Random seed
        
    Returns
    -------
    y_miss : np.ndarray, shape (T, n)
        Data with ragged-edge missing values
    """
    if seed is not None:
        np.random.seed(seed)
    
    y_miss = y.copy()
    T = y.shape[0]
    
    # Series 1 must always be missing in the target period
    if horizon == 'hor1':
        # At time T: 20% missing (including series 1)
        n_miss = max(1, int(0.20 * n))
        missing_series = np.random.choice(n, n_miss, replace=False)
        if 0 not in missing_series:
            missing_series[0] = 0
        y_miss[T - 1, missing_series] = np.nan
        
    elif horizon == 'hor2':
        # At T-1: 20% missing; at T: 40% missing
        n_miss_t1 = max(1, int(0.20 * n))
        n_miss_t = max(1, int(0.40 * n))
        
        missing_t1 = np.random.choice(n, n_miss_t1, replace=False)
        if 0 not in missing_t1:
            missing_t1[0] = 0
        y_miss[T - 2, missing_t1] = np.nan
        
        missing_t = np.random.choice(n, n_miss_t, replace=False)
        if 0 not in missing_t:
            missing_t[0] = 0
        y_miss[T - 1, missing_t] = np.nan
        
    elif horizon == 'hor3':
        # At T-2: 20%, T-1: 40%, T: 60% missing
        n_miss_t2 = max(1, int(0.20 * n))
        n_miss_t1 = max(1, int(0.40 * n))
        n_miss_t = max(1, int(0.60 * n))
        
        missing_t2 = np.random.choice(n, n_miss_t2, replace=False)
        if 0 not in missing_t2:
            missing_t2[0] = 0
        y_miss[T - 3, missing_t2] = np.nan
        
        missing_t1 = np.random.choice(n, n_miss_t1, replace=False)
        if 0 not in missing_t1:
            missing_t1[0] = 0
        y_miss[T - 2, missing_t1] = np.nan
        
        missing_t = np.random.choice(n, n_miss_t, replace=False)
        if 0 not in missing_t:
            missing_t[0] = 0
        y_miss[T - 1, missing_t] = np.nan
        
    elif horizon == 'hor4':
        # At T-3: 20%, T-2: 40%, T-1: 60%, T: 80% missing
        n_miss_t3 = max(1, int(0.20 * n))
        n_miss_t2 = max(1, int(0.40 * n))
        n_miss_t1 = max(1, int(0.60 * n))
        n_miss_t = max(1, int(0.80 * n))
        
        missing_t3 = np.random.choice(n, n_miss_t3, replace=False)
        if 0 not in missing_t3:
            missing_t3[0] = 0
        y_miss[T - 4, missing_t3] = np.nan
        
        missing_t2 = np.random.choice(n, n_miss_t2, replace=False)
        if 0 not in missing_t2:
            missing_t2[0] = 0
        y_miss[T - 3, missing_t2] = np.nan
        
        missing_t1 = np.random.choice(n, n_miss_t1, replace=False)
        if 0 not in missing_t1:
            missing_t1[0] = 0
        y_miss[T - 2, missing_t1] = np.nan
        
        missing_t = np.random.choice(n, n_miss_t, replace=False)
        if 0 not in missing_t:
            missing_t[0] = 0
        y_miss[T - 1, missing_t] = np.nan
    
    return y_miss
