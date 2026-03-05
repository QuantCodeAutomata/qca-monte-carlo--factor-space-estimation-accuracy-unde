"""
Tests for data generation module
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generation import generate_dfm_data, impose_random_missingness, impose_ragged_edge_missingness


def test_generate_dfm_data():
    """Test DGP data generation."""
    print("Testing DGP data generation...")
    
    n = 10
    T = 50
    r = 2
    rho = 0.7
    alpha = 0.3
    tau = 0.5
    s = 1
    beta = np.ones(n) * 0.5
    
    y, f_true, Lambda_list, Phi = generate_dfm_data(
        n=n, T=T, r=r, rho=rho, alpha=alpha, tau=tau, s=s, beta=beta, seed=42
    )
    
    # Assertions
    assert y.shape == (T, n), f"Data shape mismatch: expected ({T}, {n}), got {y.shape}"
    assert f_true.shape == (T, r), f"Factors shape mismatch: expected ({T}, {r}), got {f_true.shape}"
    assert len(Lambda_list) == s + 1, f"Lambda list length mismatch: expected {s+1}, got {len(Lambda_list)}"
    assert Phi.shape == (n, n), f"Phi shape mismatch: expected ({n}, {n}), got {Phi.shape}"
    
    # Check standardization
    for i in range(n):
        assert np.abs(np.mean(y[:, i])) < 0.1, f"Series {i} not standardized (mean)"
        assert np.abs(np.std(y[:, i]) - 1.0) < 0.1, f"Series {i} not standardized (std)"
    
    # Check Phi is symmetric and positive semi-definite
    assert np.allclose(Phi, Phi.T), "Phi not symmetric"
    eigvals = np.linalg.eigvalsh(Phi)
    assert np.all(eigvals > -1e-6), "Phi not positive semi-definite"
    
    print("✓ DGP data generation test passed")


def test_impose_random_missingness():
    """Test random missingness imposition."""
    print("Testing random missingness...")
    
    T, n = 30, 5
    y = np.random.randn(T, n)
    
    p_miss = 0.25
    y_miss = impose_random_missingness(y, p_miss, seed=123)
    
    # Check that approximately p_miss fraction is missing
    n_missing = np.sum(np.isnan(y_miss))
    n_total = T * n
    actual_frac = n_missing / n_total
    
    assert y_miss.shape == y.shape, "Shape changed after missingness"
    assert 0.15 < actual_frac < 0.35, f"Missingness fraction {actual_frac} not close to {p_miss}"
    
    # Check that non-missing values are preserved
    non_missing_mask = ~np.isnan(y_miss)
    assert np.allclose(y[non_missing_mask], y_miss[non_missing_mask]), "Non-missing values changed"
    
    print(f"  Target missingness: {p_miss*100:.0f}%, Actual: {actual_frac*100:.1f}%")
    print("✓ Random missingness test passed")


def test_impose_ragged_edge_missingness():
    """Test ragged-edge missingness patterns."""
    print("Testing ragged-edge missingness...")
    
    T, n = 50, 20
    y = np.random.randn(T, n)
    
    # Test hor1
    y_hor1 = impose_ragged_edge_missingness(y, 'hor1', n, seed=42)
    n_miss_T = np.sum(np.isnan(y_hor1[-1, :]))
    expected_hor1 = int(0.20 * n)
    assert abs(n_miss_T - expected_hor1) <= 1, f"hor1: expected ~{expected_hor1} missing at T, got {n_miss_T}"
    assert np.isnan(y_hor1[-1, 0]), "Series 0 should be missing in hor1"
    
    # Test hor2
    y_hor2 = impose_ragged_edge_missingness(y, 'hor2', n, seed=42)
    n_miss_T1 = np.sum(np.isnan(y_hor2[-2, :]))
    n_miss_T = np.sum(np.isnan(y_hor2[-1, :]))
    expected_hor2_t1 = int(0.20 * n)
    expected_hor2_t = int(0.40 * n)
    assert abs(n_miss_T1 - expected_hor2_t1) <= 1, f"hor2 T-1: expected ~{expected_hor2_t1}, got {n_miss_T1}"
    assert abs(n_miss_T - expected_hor2_t) <= 1, f"hor2 T: expected ~{expected_hor2_t}, got {n_miss_T}"
    assert np.isnan(y_hor2[-1, 0]), "Series 0 should be missing in hor2"
    
    # Test hor3
    y_hor3 = impose_ragged_edge_missingness(y, 'hor3', n, seed=42)
    assert np.isnan(y_hor3[-1, 0]), "Series 0 should be missing in hor3"
    
    # Test hor4
    y_hor4 = impose_ragged_edge_missingness(y, 'hor4', n, seed=42)
    n_miss_T = np.sum(np.isnan(y_hor4[-1, :]))
    expected_hor4 = int(0.80 * n)
    assert abs(n_miss_T - expected_hor4) <= 1, f"hor4: expected ~{expected_hor4} missing at T, got {n_miss_T}"
    assert np.isnan(y_hor4[-1, 0]), "Series 0 should be missing in hor4"
    
    print("✓ Ragged-edge missingness test passed")


def test_reproducibility():
    """Test that setting seed produces reproducible results."""
    print("Testing reproducibility...")
    
    n, T, r = 5, 30, 2
    beta = np.ones(n) * 0.5
    
    y1, f1, _, _ = generate_dfm_data(n=n, T=T, r=r, rho=0.7, alpha=0, tau=0, s=0, beta=beta, seed=999)
    y2, f2, _, _ = generate_dfm_data(n=n, T=T, r=r, rho=0.7, alpha=0, tau=0, s=0, beta=beta, seed=999)
    
    assert np.allclose(y1, y2), "Data not reproducible with same seed"
    assert np.allclose(f1, f2), "Factors not reproducible with same seed"
    
    # Different seed should give different data
    y3, f3, _, _ = generate_dfm_data(n=n, T=T, r=r, rho=0.7, alpha=0, tau=0, s=0, beta=beta, seed=1000)
    assert not np.allclose(y1, y3), "Different seeds produced identical data"
    
    print("✓ Reproducibility test passed")


if __name__ == '__main__':
    test_generate_dfm_data()
    test_impose_random_missingness()
    test_impose_ragged_edge_missingness()
    test_reproducibility()
    print("\n✓ All data generation tests passed!")
