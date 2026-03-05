"""
Tests for Kalman filter implementation
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.kalman_filter import KalmanFilter, compute_smoothed_moments


def test_kalman_filter_basic():
    """Test basic Kalman filter functionality."""
    print("Testing Kalman filter basic functionality...")
    
    # Simple state-space model
    r = 2
    n = 3
    T = 50
    
    A = np.array([[0.8, 0.1], [0.0, 0.7]])
    Q = np.eye(r) * 0.1
    Lambda = np.random.randn(n, r)
    R = np.eye(n) * 0.2
    
    # Generate data
    f_true = np.zeros((T, r))
    for t in range(1, T):
        f_true[t, :] = A @ f_true[t-1, :] + np.random.randn(r) * 0.1
    
    y = f_true @ Lambda.T + np.random.randn(T, n) * 0.2
    
    # Run filter
    kf = KalmanFilter(A, Q, Lambda, R)
    f_smooth, P_smooth, P_cross, loglik = kf.filter_and_smooth(y)
    
    # Assertions
    assert f_smooth.shape == (T, r), "Smoothed factors shape mismatch"
    assert len(P_smooth) == T, "Smoothed covariances length mismatch"
    assert len(P_cross) == T - 1, "Cross-covariances length mismatch"
    assert not np.isnan(loglik), "Log-likelihood is NaN"
    assert np.isfinite(loglik), "Log-likelihood is not finite"
    
    # Check that smoothed factors are reasonable
    assert np.max(np.abs(f_smooth)) < 100, "Smoothed factors unreasonably large"
    
    print("✓ Basic Kalman filter test passed")


def test_kalman_filter_with_missing_data():
    """Test Kalman filter with missing observations."""
    print("Testing Kalman filter with missing data...")
    
    r = 2
    n = 4
    T = 30
    
    A = np.array([[0.9, 0.0], [0.0, 0.8]])
    Q = np.eye(r) * 0.05
    Lambda = np.random.randn(n, r) * 0.5
    R = np.eye(n) * 0.1
    
    # Generate data
    f_true = np.zeros((T, r))
    for t in range(1, T):
        f_true[t, :] = A @ f_true[t-1, :] + np.random.randn(r) * 0.2
    
    y = f_true @ Lambda.T + np.random.randn(T, n) * 0.3
    
    # Impose 30% random missingness
    np.random.seed(42)
    missing_mask = np.random.rand(T, n) < 0.3
    y_miss = y.copy()
    y_miss[missing_mask] = np.nan
    
    # Run filter
    kf = KalmanFilter(A, Q, Lambda, R)
    f_smooth, P_smooth, P_cross, loglik = kf.filter_and_smooth(y_miss)
    
    # Assertions
    assert f_smooth.shape == (T, r), "Smoothed factors shape mismatch"
    assert not np.any(np.isnan(f_smooth)), "Smoothed factors contain NaN"
    assert not np.isnan(loglik), "Log-likelihood is NaN"
    
    # Check that covariances are positive definite
    for t in range(T):
        eigvals = np.linalg.eigvalsh(P_smooth[t])
        assert np.all(eigvals > -1e-6), f"Covariance at t={t} not positive semi-definite"
    
    print("✓ Missing data Kalman filter test passed")


def test_smoothed_moments():
    """Test computation of smoothed moments."""
    print("Testing smoothed moments computation...")
    
    r = 2
    T = 20
    
    # Create dummy smoothed estimates
    f_smooth = np.random.randn(T, r)
    P_smooth = [np.eye(r) * 0.1 for _ in range(T)]
    P_cross = [np.eye(r) * 0.05 for _ in range(T - 1)]
    
    E_ff, E_ff_lag, E_ff_lag1 = compute_smoothed_moments(f_smooth, P_smooth, P_cross)
    
    # Assertions
    assert E_ff.shape == (r, r), "E_ff shape mismatch"
    assert E_ff_lag.shape == (r, r), "E_ff_lag shape mismatch"
    assert E_ff_lag1.shape == (r, r), "E_ff_lag1 shape mismatch"
    
    # Check symmetry
    assert np.allclose(E_ff, E_ff.T), "E_ff not symmetric"
    assert np.allclose(E_ff_lag1, E_ff_lag1.T), "E_ff_lag1 not symmetric"
    
    # Check positive definiteness
    eigvals = np.linalg.eigvalsh(E_ff)
    assert np.all(eigvals > -1e-6), "E_ff not positive semi-definite"
    
    print("✓ Smoothed moments test passed")


def test_complete_data_vs_missing_data():
    """Test that complete and imputed data give similar results."""
    print("Testing complete vs missing data consistency...")
    
    r = 2
    n = 3
    T = 40
    
    A = np.array([[0.7, 0.0], [0.0, 0.6]])
    Q = np.eye(r) * 0.1
    Lambda = np.random.randn(n, r)
    R = np.eye(n) * 0.15
    
    # Generate complete data
    np.random.seed(123)
    f_true = np.zeros((T, r))
    for t in range(1, T):
        f_true[t, :] = A @ f_true[t-1, :] + np.random.randn(r) * 0.3
    
    y = f_true @ Lambda.T + np.random.randn(T, n) * 0.4
    
    # Filter on complete data
    kf = KalmanFilter(A, Q, Lambda, R)
    f_smooth_complete, _, _, loglik_complete = kf.filter_and_smooth(y)
    
    # Filter on data with 5% missingness
    y_miss = y.copy()
    np.random.seed(456)
    missing_mask = np.random.rand(T, n) < 0.05
    y_miss[missing_mask] = np.nan
    
    f_smooth_miss, _, _, loglik_miss = kf.filter_and_smooth(y_miss)
    
    # Check that results are similar (not identical due to information loss)
    correlation = np.corrcoef(f_smooth_complete.flatten(), f_smooth_miss.flatten())[0, 1]
    assert correlation > 0.90, f"Correlation too low: {correlation}"
    
    print(f"  Correlation between complete and 5% missing: {correlation:.4f}")
    print("✓ Complete vs missing data test passed")


if __name__ == '__main__':
    test_kalman_filter_basic()
    test_kalman_filter_with_missing_data()
    test_smoothed_moments()
    test_complete_data_vs_missing_data()
    print("\n✓ All Kalman filter tests passed!")
