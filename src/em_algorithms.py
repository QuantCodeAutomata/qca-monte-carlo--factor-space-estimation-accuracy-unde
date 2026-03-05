"""
EM Algorithms for Dynamic Factor Models with Missing Data

Implements three methods:
- BM: Bańbura-Modugno (2014) EM-ML Dynamic Factor Model
- RT: Rubin-Thayer (1982) Static EM
- SW: Stock-Watson (2002b) EM PCA
"""

import numpy as np
from typing import Tuple, Optional
from sklearn.decomposition import PCA
from src.kalman_filter import KalmanFilter, compute_smoothed_moments


class BMMethod:
    """Bańbura-Modugno EM-ML Dynamic Factor Model"""
    
    def __init__(self, r: int, max_iter: int = 1000, tol: float = 1e-4):
        """
        Initialize BM method.
        
        Parameters
        ----------
        r : int
            Number of factors
        max_iter : int
            Maximum EM iterations
        tol : float
            Convergence tolerance
        """
        self.r = r
        self.max_iter = max_iter
        self.tol = tol
        
    def initialize(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Initialize parameters using PCA on filled data.
        
        Parameters
        ----------
        y : np.ndarray, shape (T, n)
            Data with missing values (NaN)
            
        Returns
        -------
        Lambda : np.ndarray, shape (n, r)
            Initial loadings
        A : np.ndarray, shape (r, r)
            Initial VAR(1) coefficient
        Q : np.ndarray, shape (r, r)
            Initial factor innovation covariance
        R : np.ndarray, shape (n, n)
            Initial idiosyncratic covariance (diagonal)
        """
        T, n = y.shape
        
        # Fill missing values with random draws from N(0,1)
        y_filled = y.copy()
        missing_mask = np.isnan(y)
        y_filled[missing_mask] = np.random.randn(np.sum(missing_mask))
        
        # PCA on filled data
        pca = PCA(n_components=self.r)
        f_init = pca.fit_transform(y_filled)  # T x r
        Lambda = pca.components_.T  # n x r
        
        # Normalize: scale Lambda so that Lambda'Lambda/n ~ I_r
        for j in range(self.r):
            scale = np.sqrt(np.sum(Lambda[:, j] ** 2) / n)
            if scale > 1e-10:
                Lambda[:, j] /= scale
                f_init[:, j] *= scale
        
        # Fit VAR(1) on factors
        A = np.linalg.lstsq(f_init[:-1, :], f_init[1:, :], rcond=None)[0].T  # r x r
        residuals = f_init[1:, :] - f_init[:-1, :] @ A.T
        Q = np.cov(residuals.T)
        Q = 0.5 * (Q + Q.T) + 1e-8 * np.eye(self.r)
        
        # Compute idiosyncratic variances
        R_diag = np.zeros(n)
        for i in range(n):
            obs_i = ~np.isnan(y[:, i])
            if np.sum(obs_i) > 0:
                resid_i = y[obs_i, i] - (f_init[obs_i, :] @ Lambda[i, :])
                R_diag[i] = np.var(resid_i) + 1e-8
            else:
                R_diag[i] = 1.0
        R = np.diag(R_diag)
        
        return Lambda, A, Q, R
    
    def m_step(self, y: np.ndarray, f_smooth: np.ndarray, P_smooth: list,
               P_cross: list, Lambda: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        EM M-step: update parameters.
        
        Parameters
        ----------
        y : np.ndarray, shape (T, n)
            Data with missing values
        f_smooth : np.ndarray, shape (T, r)
            Smoothed factor means
        P_smooth : list of np.ndarray
            Smoothed factor covariances
        P_cross : list of np.ndarray
            Cross-covariances
        Lambda : np.ndarray, shape (n, r)
            Current loadings
        R : np.ndarray, shape (n, n)
            Current idiosyncratic covariance
            
        Returns
        -------
        Lambda_new : np.ndarray
            Updated loadings
        A_new : np.ndarray
            Updated VAR coefficient
        Q_new : np.ndarray
            Updated factor covariance
        R_new : np.ndarray
            Updated idiosyncratic covariance
        """
        T, n = y.shape
        r = self.r
        
        # Compute sufficient statistics
        E_ff, E_ff_lag, E_ff_lag1 = compute_smoothed_moments(f_smooth, P_smooth, P_cross)
        
        # Update A (eq. 6)
        A_new = E_ff_lag @ np.linalg.inv(E_ff_lag1 + 1e-8 * np.eye(r))
        
        # Update Q (eq. 8)
        Q_new = (1 / T) * (E_ff - A_new @ E_ff_lag.T)
        Q_new = 0.5 * (Q_new + Q_new.T) + 1e-8 * np.eye(r)
        
        # Update Lambda (eq. 11) - series by series
        Lambda_new = np.zeros_like(Lambda)
        for i in range(n):
            obs_i = ~np.isnan(y[:, i])
            if np.sum(obs_i) > 0:
                y_i_obs = y[obs_i, i]
                f_i_obs = f_smooth[obs_i, :]
                P_i_obs = [P_smooth[t] for t in range(T) if obs_i[t]]
                
                # Sum E[f_t f_t'] over observed times
                sum_ff = np.zeros((r, r))
                sum_yf = np.zeros(r)
                for idx, t in enumerate(np.where(obs_i)[0]):
                    sum_ff += P_smooth[t] + np.outer(f_smooth[t, :], f_smooth[t, :])
                    sum_yf += y[t, i] * f_smooth[t, :]
                
                Lambda_new[i, :] = np.linalg.solve(sum_ff + 1e-8 * np.eye(r), sum_yf)
        
        # Update R (eq. 12)
        R_diag_new = np.zeros(n)
        for i in range(n):
            contrib = 0.0
            for t in range(T):
                if not np.isnan(y[t, i]):
                    resid = y[t, i] - Lambda_new[i, :] @ f_smooth[t, :]
                    contrib += resid ** 2 + Lambda_new[i, :] @ P_smooth[t] @ Lambda_new[i, :]
                else:
                    contrib += R[i, i]  # Previous iteration value
            R_diag_new[i] = contrib / T
            R_diag_new[i] = max(R_diag_new[i], 1e-8)
        
        R_new = np.diag(R_diag_new)
        
        return Lambda_new, A_new, Q_new, R_new
    
    def fit(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit BM model using EM algorithm.
        
        Parameters
        ----------
        y : np.ndarray, shape (T, n)
            Data with missing values
            
        Returns
        -------
        f_smooth : np.ndarray, shape (T, r)
            Smoothed factors
        Lambda : np.ndarray
            Estimated loadings
        A : np.ndarray
            Estimated VAR coefficient
        Q : np.ndarray
            Estimated factor covariance
        R : np.ndarray
            Estimated idiosyncratic covariance
        """
        # Initialize
        Lambda, A, Q, R = self.initialize(y)
        
        loglik_prev = -np.inf
        
        for iteration in range(self.max_iter):
            # E-step: Kalman filter and smoother
            kf = KalmanFilter(A, Q, Lambda, R)
            f_smooth, P_smooth, P_cross, loglik = kf.filter_and_smooth(y)
            
            # Check convergence
            if iteration > 0:
                c_j = (loglik - loglik_prev) / ((np.abs(loglik) + np.abs(loglik_prev)) / 2 + 1e-15)
                if c_j < self.tol:
                    break
            
            loglik_prev = loglik
            
            # M-step
            Lambda, A, Q, R = self.m_step(y, f_smooth, P_smooth, P_cross, Lambda, R)
        
        # Final E-step
        kf = KalmanFilter(A, Q, Lambda, R)
        f_smooth, P_smooth, P_cross, loglik = kf.filter_and_smooth(y)
        
        return f_smooth, Lambda, A, Q, R


class RTMethod:
    """Rubin-Thayer (1982) Static EM"""
    
    def __init__(self, r: int, max_iter: int = 1000, tol: float = 1e-4):
        self.r = r
        self.max_iter = max_iter
        self.tol = tol
    
    def initialize(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Initialize using PCA."""
        T, n = y.shape
        
        y_filled = y.copy()
        missing_mask = np.isnan(y)
        y_filled[missing_mask] = np.random.randn(np.sum(missing_mask))
        
        pca = PCA(n_components=self.r)
        pca.fit(y_filled)
        Lambda = pca.components_.T
        
        # Normalize
        for j in range(self.r):
            scale = np.sqrt(np.sum(Lambda[:, j] ** 2) / n)
            if scale > 1e-10:
                Lambda[:, j] /= scale
        
        R_diag = np.ones(n)
        R = np.diag(R_diag)
        
        return Lambda, R
    
    def fit(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit RT model.
        
        Returns
        -------
        f_est : np.ndarray, shape (T, r)
            Estimated factors (posterior means)
        Lambda : np.ndarray
            Estimated loadings
        R : np.ndarray
            Estimated idiosyncratic covariance
        """
        T, n = y.shape
        Lambda, R = self.initialize(y)
        
        loglik_prev = -np.inf
        
        for iteration in range(self.max_iter):
            # E-step: cross-sectional regression for each t
            f_est = np.zeros((T, self.r))
            loglik = 0.0
            
            for t in range(T):
                obs_t = ~np.isnan(y[t, :])
                if np.sum(obs_t) > 0:
                    y_obs = y[t, obs_t]
                    H_t = Lambda[obs_t, :]
                    R_t = np.diag(np.diag(R)[obs_t])
                    
                    # Posterior: N(mu_t, Sigma_t)
                    Sigma_t_inv = np.eye(self.r) + H_t.T @ np.linalg.inv(R_t + 1e-8 * np.eye(len(y_obs))) @ H_t
                    Sigma_t = np.linalg.inv(Sigma_t_inv + 1e-8 * np.eye(self.r))
                    mu_t = Sigma_t @ H_t.T @ np.linalg.solve(R_t + 1e-8 * np.eye(len(y_obs)), y_obs)
                    
                    f_est[t, :] = mu_t
                    
                    # Log-likelihood contribution
                    nu = y_obs - H_t @ mu_t
                    S_t = H_t @ H_t.T + R_t
                    try:
                        sign, logdet = np.linalg.slogdet(S_t)
                        if sign > 0:
                            loglik += -0.5 * (logdet + nu @ np.linalg.solve(S_t, nu) + len(y_obs) * np.log(2 * np.pi))
                    except:
                        pass
            
            # Check convergence
            if iteration > 0:
                c_j = (loglik - loglik_prev) / ((np.abs(loglik) + np.abs(loglik_prev)) / 2 + 1e-15)
                if c_j < self.tol:
                    break
            
            loglik_prev = loglik
            
            # M-step: update Lambda and R
            Lambda_new = np.zeros_like(Lambda)
            for i in range(n):
                obs_i = ~np.isnan(y[:, i])
                if np.sum(obs_i) > 0:
                    y_i_obs = y[obs_i, i]
                    f_i_obs = f_est[obs_i, :]
                    
                    sum_ff = np.sum([np.outer(f_i_obs[t, :], f_i_obs[t, :]) for t in range(len(f_i_obs))], axis=0)
                    sum_yf = f_i_obs.T @ y_i_obs
                    
                    Lambda_new[i, :] = np.linalg.solve(sum_ff + 1e-8 * np.eye(self.r), sum_yf)
            
            R_diag_new = np.zeros(n)
            for i in range(n):
                contrib = 0.0
                count = 0
                for t in range(T):
                    if not np.isnan(y[t, i]):
                        resid = y[t, i] - Lambda_new[i, :] @ f_est[t, :]
                        contrib += resid ** 2
                        count += 1
                    else:
                        contrib += R[i, i]
                        count += 1
                R_diag_new[i] = max(contrib / count, 1e-8)
            
            Lambda = Lambda_new
            R = np.diag(R_diag_new)
        
        return f_est, Lambda, R


class SWMethod:
    """Stock-Watson (2002b) EM PCA"""
    
    def __init__(self, r: int, max_iter: int = 1000, tol: float = 1e-4):
        self.r = r
        self.max_iter = max_iter
        self.tol = tol
    
    def fit(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit SW model.
        
        Returns
        -------
        f_est : np.ndarray, shape (T, r)
            Estimated factors
        Lambda : np.ndarray
            Estimated loadings
        """
        T, n = y.shape
        
        # Initialize with mean imputation
        y_filled = y.copy()
        for i in range(n):
            obs_i = ~np.isnan(y[:, i])
            if np.sum(obs_i) > 0:
                mean_i = np.mean(y[obs_i, i])
                y_filled[~obs_i, i] = mean_i
        
        Lambda_prev = None
        
        for iteration in range(self.max_iter):
            # PCA on filled data
            pca = PCA(n_components=self.r)
            f_est = pca.fit_transform(y_filled)
            Lambda = pca.components_.T
            
            # Check convergence
            if Lambda_prev is not None:
                change = np.linalg.norm(Lambda - Lambda_prev, 'fro') / (np.linalg.norm(Lambda_prev, 'fro') + 1e-15)
                if change < self.tol:
                    break
            
            Lambda_prev = Lambda.copy()
            
            # Impute missing values with fitted values
            y_fitted = f_est @ Lambda.T
            y_filled = y.copy()
            missing_mask = np.isnan(y)
            y_filled[missing_mask] = y_fitted[missing_mask]
        
        return f_est, Lambda
