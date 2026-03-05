"""
Kalman Filter and Rauch-Tung-Striebel Smoother with Time-Varying Missing Data
"""

import numpy as np
from typing import Tuple, List, Optional


class KalmanFilter:
    """
    Kalman filter with time-varying measurement matrices for handling missing data.
    """
    
    def __init__(self, A: np.ndarray, Q: np.ndarray, Lambda: np.ndarray, R: np.ndarray):
        """
        Initialize Kalman filter.
        
        Parameters
        ----------
        A : np.ndarray, shape (r, r)
            State transition matrix
        Q : np.ndarray, shape (r, r)
            State innovation covariance
        Lambda : np.ndarray, shape (n, r)
            Measurement matrix (loadings)
        R : np.ndarray, shape (n, n)
            Measurement noise covariance (diagonal)
        """
        self.A = A
        self.Q = Q
        self.Lambda = Lambda
        self.R = R
        self.r = A.shape[0]
        self.n = Lambda.shape[0]
        
    def filter(self, y: np.ndarray, f0: Optional[np.ndarray] = None, 
               P0: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List, List, List, List, float]:
        """
        Run Kalman filter on data with missing observations.
        
        Parameters
        ----------
        y : np.ndarray, shape (T, n)
            Observations (NaN for missing values)
        f0 : np.ndarray, shape (r,), optional
            Initial state mean
        P0 : np.ndarray, shape (r, r), optional
            Initial state covariance
            
        Returns
        -------
        f_filt : np.ndarray, shape (T, r)
            Filtered state means
        P_filt : list of np.ndarray
            Filtered state covariances
        f_pred : list of np.ndarray
            Predicted state means
        P_pred : list of np.ndarray
            Predicted state covariances
        K_list : list of np.ndarray
            Kalman gains
        loglik : float
            Log-likelihood
        """
        T = y.shape[0]
        
        if f0 is None:
            f0 = np.zeros(self.r)
        if P0 is None:
            P0 = np.eye(self.r) * 10.0
            
        f_filt = np.zeros((T, self.r))
        P_filt = []
        f_pred = []
        P_pred = []
        K_list = []
        
        loglik = 0.0
        
        # Initialize
        f_t = f0.copy()
        P_t = P0.copy()
        
        for t in range(T):
            # Prediction step
            f_pred_t = self.A @ f_t
            P_pred_t = self.A @ P_t @ self.A.T + self.Q
            P_pred_t = 0.5 * (P_pred_t + P_pred_t.T)  # Symmetrize
            
            f_pred.append(f_pred_t.copy())
            P_pred.append(P_pred_t.copy())
            
            # Identify observed entries at time t
            obs_idx = ~np.isnan(y[t, :])
            
            if np.any(obs_idx):
                # Update step
                y_obs = y[t, obs_idx]
                H_t = self.Lambda[obs_idx, :]
                R_t = np.diag(np.diag(self.R)[obs_idx])
                
                # Innovation
                nu_t = y_obs - H_t @ f_pred_t
                
                # Innovation covariance
                S_t = H_t @ P_pred_t @ H_t.T + R_t
                S_t = 0.5 * (S_t + S_t.T)  # Symmetrize
                
                # Kalman gain
                try:
                    K_t = P_pred_t @ H_t.T @ np.linalg.inv(S_t)
                except np.linalg.LinAlgError:
                    K_t = P_pred_t @ H_t.T @ np.linalg.pinv(S_t)
                
                # Updated state
                f_t = f_pred_t + K_t @ nu_t
                P_t = (np.eye(self.r) - K_t @ H_t) @ P_pred_t
                P_t = 0.5 * (P_t + P_t.T)  # Symmetrize
                
                # Log-likelihood contribution
                try:
                    sign, logdet = np.linalg.slogdet(S_t)
                    if sign > 0:
                        loglik += -0.5 * (logdet + nu_t @ np.linalg.solve(S_t, nu_t) + len(y_obs) * np.log(2 * np.pi))
                except:
                    pass
                    
                K_list.append(K_t)
            else:
                # No observations, skip update
                f_t = f_pred_t
                P_t = P_pred_t
                K_list.append(np.zeros((self.r, 0)))
            
            f_filt[t, :] = f_t
            P_filt.append(P_t.copy())
        
        return f_filt, P_filt, f_pred, P_pred, K_list, loglik
    
    def smooth(self, f_filt: np.ndarray, P_filt: List, P_pred: List) -> Tuple[np.ndarray, List, List]:
        """
        Rauch-Tung-Striebel (RTS) smoother.
        
        Parameters
        ----------
        f_filt : np.ndarray, shape (T, r)
            Filtered state means
        P_filt : list of np.ndarray
            Filtered state covariances
        P_pred : list of np.ndarray
            Predicted state covariances
            
        Returns
        -------
        f_smooth : np.ndarray, shape (T, r)
            Smoothed state means
        P_smooth : list of np.ndarray
            Smoothed state covariances
        P_cross : list of np.ndarray
            Cross-covariances E[f_t f_{t-1}' | Omega_T]
        """
        T = len(f_filt)
        f_smooth = np.zeros_like(f_filt)
        P_smooth = []
        P_cross = []
        
        # Initialize with filtered values at T
        f_smooth[-1, :] = f_filt[-1, :]
        P_smooth_t = P_filt[-1].copy()
        P_smooth.append(P_smooth_t)
        
        # Backward pass
        for t in range(T - 2, -1, -1):
            # Smoother gain
            try:
                J_t = P_filt[t] @ self.A.T @ np.linalg.inv(P_pred[t + 1])
            except np.linalg.LinAlgError:
                J_t = P_filt[t] @ self.A.T @ np.linalg.pinv(P_pred[t + 1])
            
            # Smoothed mean
            f_smooth[t, :] = f_filt[t, :] + J_t @ (f_smooth[t + 1, :] - self.A @ f_filt[t, :])
            
            # Smoothed covariance
            P_smooth_t = P_filt[t] + J_t @ (P_smooth[0] - P_pred[t + 1]) @ J_t.T
            P_smooth_t = 0.5 * (P_smooth_t + P_smooth_t.T)  # Symmetrize
            
            P_smooth.insert(0, P_smooth_t)
        
        # Cross-covariances
        for t in range(1, T):
            try:
                J_t = P_filt[t - 1] @ self.A.T @ np.linalg.inv(P_pred[t])
            except np.linalg.LinAlgError:
                J_t = P_filt[t - 1] @ self.A.T @ np.linalg.pinv(P_pred[t])
            
            P_cross_t = P_smooth[t] @ J_t.T
            P_cross.append(P_cross_t)
        
        return f_smooth, P_smooth, P_cross
    
    def filter_and_smooth(self, y: np.ndarray, f0: Optional[np.ndarray] = None,
                          P0: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List, List, float]:
        """
        Run full Kalman filter and smoother.
        
        Returns
        -------
        f_smooth : np.ndarray, shape (T, r)
            Smoothed state means
        P_smooth : list of np.ndarray
            Smoothed state covariances
        P_cross : list of np.ndarray
            Cross-covariances
        loglik : float
            Log-likelihood
        """
        f_filt, P_filt, f_pred, P_pred, K_list, loglik = self.filter(y, f0, P0)
        f_smooth, P_smooth, P_cross = self.smooth(f_filt, P_filt, P_pred)
        return f_smooth, P_smooth, P_cross, loglik


def compute_smoothed_moments(f_smooth: np.ndarray, P_smooth: List, 
                             P_cross: List) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute sufficient statistics from Kalman smoother output.
    
    Parameters
    ----------
    f_smooth : np.ndarray, shape (T, r)
        Smoothed state means
    P_smooth : list of np.ndarray
        Smoothed state covariances
    P_cross : list of np.ndarray
        Cross-covariances
        
    Returns
    -------
    E_ff : np.ndarray, shape (r, r)
        Sum of E[f_t f_t' | Omega_T]
    E_ff_lag : np.ndarray, shape (r, r)
        Sum of E[f_t f_{t-1}' | Omega_T]
    E_ff_lag1 : np.ndarray, shape (r, r)
        Sum of E[f_{t-1} f_{t-1}' | Omega_T]
    """
    T = len(f_smooth)
    r = f_smooth.shape[1]
    
    E_ff = np.zeros((r, r))
    E_ff_lag = np.zeros((r, r))
    E_ff_lag1 = np.zeros((r, r))
    
    for t in range(T):
        E_ff += P_smooth[t] + np.outer(f_smooth[t], f_smooth[t])
    
    for t in range(1, T):
        E_ff_lag += P_cross[t - 1] + np.outer(f_smooth[t], f_smooth[t - 1])
        E_ff_lag1 += P_smooth[t - 1] + np.outer(f_smooth[t - 1], f_smooth[t - 1])
    
    return E_ff, E_ff_lag, E_ff_lag1
