"""
Evaluation Metrics for Factor Models
"""

import numpy as np
from typing import Tuple


def compute_trace_r2(f_true: np.ndarray, f_hat: np.ndarray) -> float:
    """
    Compute trace R² metric for factor space accuracy.
    
    Measures the fraction of true factor variance explained by estimated factor space.
    
    trace_R2 = Trace(F_true' * F_hat * (F_hat' * F_hat)^{-1} * F_hat' * F_true) / Trace(F_true' * F_true)
    
    Parameters
    ----------
    f_true : np.ndarray, shape (T, r)
        True factors
    f_hat : np.ndarray, shape (T, r_hat)
        Estimated factors
        
    Returns
    -------
    trace_r2 : float
        Trace R² (between 0 and 1)
    """
    T = f_true.shape[0]
    
    # Handle case where factors might have different dimensions
    r_true = f_true.shape[1]
    r_hat = f_hat.shape[1]
    
    # Compute projection matrix
    try:
        # P = F_hat * (F_hat' * F_hat)^{-1} * F_hat'
        FtF_inv = np.linalg.inv(f_hat.T @ f_hat + 1e-8 * np.eye(r_hat))
        
        # Numerator: Trace(F_true' * P * F_true)
        numerator = np.trace(f_true.T @ f_hat @ FtF_inv @ f_hat.T @ f_true)
        
        # Denominator: Trace(F_true' * F_true)
        denominator = np.trace(f_true.T @ f_true)
        
        if denominator > 1e-10:
            trace_r2 = numerator / denominator
        else:
            trace_r2 = 0.0
        
        # Clip to [0, 1] due to numerical errors
        trace_r2 = np.clip(trace_r2, 0.0, 1.0)
        
    except np.linalg.LinAlgError:
        trace_r2 = 0.0
    
    return trace_r2


def compute_forecast_accuracy_stat(errors: np.ndarray, true_values: np.ndarray) -> float:
    """
    Compute forecast accuracy statistic (eq. 18 from paper).
    
    stat = 1 - mean(error²) / var(true_values)
    
    Parameters
    ----------
    errors : np.ndarray, shape (n_replications,)
        Forecast errors across replications
    true_values : np.ndarray, shape (n_replications,)
        True values across replications
        
    Returns
    -------
    stat : float
        Accuracy statistic (can be negative if worse than zero forecast)
    """
    mse = np.mean(errors ** 2)
    var_true = np.var(true_values)
    
    if var_true > 1e-10:
        stat = 1.0 - mse / var_true
    else:
        stat = 0.0
    
    return stat


def compute_rmsfe(forecasts: np.ndarray, actuals: np.ndarray) -> float:
    """
    Compute root mean squared forecast error.
    
    Parameters
    ----------
    forecasts : np.ndarray
        Forecast values
    actuals : np.ndarray
        Actual/realized values
        
    Returns
    -------
    rmsfe : float
        RMSFE
    """
    errors = forecasts - actuals
    rmsfe = np.sqrt(np.mean(errors ** 2))
    return rmsfe


def compute_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute correlation between two arrays.
    
    Parameters
    ----------
    x : np.ndarray
        First array
    y : np.ndarray
        Second array
        
    Returns
    -------
    corr : float
        Correlation coefficient
    """
    # Remove any NaN pairs
    valid_idx = ~(np.isnan(x) | np.isnan(y))
    if np.sum(valid_idx) < 2:
        return 0.0
    
    x_valid = x[valid_idx]
    y_valid = y[valid_idx]
    
    corr = np.corrcoef(x_valid, y_valid)[0, 1]
    
    if np.isnan(corr):
        corr = 0.0
    
    return corr
