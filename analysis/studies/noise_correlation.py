"""
Noise correlation analysis utilities for cross-channel correlation effects.

Provides vectorized calculations for residual DA-SERO correlation after
CTRL subtraction and charge-domain QNSI sensitivity analysis. Correlation
coefficients are dimensionless and clipped to the valid interval [-1, 1].
"""

import math
import numpy as np
from typing import Optional, Tuple, Union
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


def sigma_I_diff_vec(sigma_da: Union[float, np.ndarray], 
                     sigma_sero: Union[float, np.ndarray], 
                     rho: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Differential-noise standard deviation with residual DA-SERO correlation.

    Args:
        sigma_da: DA channel noise standard deviation in charge domain (scalar or array)
        sigma_sero: SERO channel noise standard deviation in charge domain (scalar or array)
        rho: Cross-channel correlation coefficient (scalar or array)

    Returns:
        Combined differential noise standard deviation (scalar or array)
    """
    rho = np.clip(rho, -1.0, 1.0)
    var = sigma_da**2 + sigma_sero**2 - 2.0 * rho * sigma_da * sigma_sero
    return np.sqrt(np.maximum(var, 0.0))  # robust to tiny negatives from rounding


def sigma_I_diff_components(
    sigma_thermal: Union[float, np.ndarray],
    sigma_flicker: Union[float, np.ndarray],
    sigma_drift: Union[float, np.ndarray],
    rho: Union[float, np.ndarray]
) -> Union[float, np.ndarray]:
    """
    Differential sigma from component-wise noise with thermal uncorrelated
    and flicker/drift correlated by rho across channels.
    """
    rho = np.clip(rho, -1.0, 1.0)
    thermal_var = np.asarray(sigma_thermal, dtype=float) ** 2
    flicker_var = np.asarray(sigma_flicker, dtype=float) ** 2
    drift_var = np.asarray(sigma_drift, dtype=float) ** 2
    var = 2.0 * thermal_var + 2.0 * (1.0 - rho) * (flicker_var + drift_var)
    return np.sqrt(np.maximum(var, 0.0))


def onsi_curve(sigma_da: float, sigma_sero: float, 
               rho_min: float = -0.2, rho_max: float = 0.2, 
               n: int = 201) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns rho_grid, ONSI(ρ) = σ(I_diff; ρ)/σ(I_diff; 0).
    
    Args:
        sigma_da: DA channel noise (arbitrary units)
        sigma_sero: SERO channel noise (arbitrary units)
        rho_min: Minimum correlation to test
        rho_max: Maximum correlation to test
        n: Number of points in sweep
        
    Returns:
        Tuple of (rho_values, normalized_noise_values)
    """
    rhos = np.linspace(rho_min, rho_max, n)
    sigma0_raw = sigma_I_diff_vec(sigma_da, sigma_sero, 0.0)
    sigmas_raw = sigma_I_diff_vec(sigma_da, sigma_sero, rhos)
    
    # Normalize scalar and vector inputs to one return contract.
    sigma0 = np.asarray(sigma0_raw)
    sigmas = np.asarray(sigmas_raw)
    onsi = sigmas / sigma0
    
    return rhos, onsi


def onsi_curve_components(
    sigma_thermal: float,
    sigma_flicker: float,
    sigma_drift: float,
    rho_min: float = -0.2,
    rho_max: float = 0.2,
    n: int = 201
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ONSI using component-wise noise (thermal uncorrelated, flicker/drift correlated).
    """
    rhos = np.linspace(rho_min, rho_max, n)
    sigma0_raw = sigma_I_diff_components(sigma_thermal, sigma_flicker, sigma_drift, 0.0)
    sigmas_raw = sigma_I_diff_components(sigma_thermal, sigma_flicker, sigma_drift, rhos)
    sigma0 = np.asarray(sigma0_raw)
    sigmas = np.asarray(sigmas_raw)
    onsi = sigmas / sigma0
    return rhos, onsi


def onsi_curve_general(sigmas: np.ndarray, w: np.ndarray, rho_cc_grid: np.ndarray,
                      rho_gc: float = 0.0, rho_bc: float = 0.0) -> np.ndarray:
    """
    Generalized ONSI for tri-channel system with arbitrary linear combination weights.
    """
    sig = np.asarray(sigmas, dtype=float)
    w = np.asarray(w, dtype=float)
    
    def build_covariance_matrix(rho_gb: float) -> np.ndarray:
        """Build 3x3 covariance matrix with specified DA-SERO correlation."""
        S = np.diag(sig**2)
        S[0, 1] = S[1, 0] = rho_gb * sig[0] * sig[1]  # DA-SERO
        S[0, 2] = S[2, 0] = rho_gc * sig[0] * sig[2]  # DA-CTRL  
        S[1, 2] = S[2, 1] = rho_bc * sig[1] * sig[2]  # SERO-CTRL
        return S
    
    # Normalize to the zero-DA/SERO-correlation receiver with the same weights.
    cov_matrix_0 = build_covariance_matrix(0.0)
    variance_0 = w @ cov_matrix_0 @ w
    eps = 1e-12
    sigma0 = max(float(np.asarray(np.sqrt(np.maximum(variance_0, 0.0)))), eps)
    
    # Clip tiny negative variances caused by floating-point cancellation.
    result = []
    for rho_gb in rho_cc_grid:
        rho_gb_clipped = np.clip(rho_gb, -1.0, 1.0)
        cov_matrix = build_covariance_matrix(rho_gb_clipped)
        var = w @ cov_matrix @ w
        sigma = max(float(np.asarray(np.sqrt(np.maximum(var, 0.0)))), eps)
        result.append(sigma / sigma0)
    
    return np.asarray(result)

def optimal_ctrl_weight(cov_matrix: np.ndarray) -> float:
    """
    Calculate variance-minimizing CTRL weight β* for I_diff = I_DA - I_SERO - β*I_CTRL.
    
    Args:
        cov_matrix: 3x3 covariance matrix [DA, SERO, CTRL]
        
    Returns:
        Optimal β coefficient
    """
    # beta minimizes Var(I_DA - I_SERO - beta I_CTRL).
    cov_ctrl_da = cov_matrix[2, 0]  # Cov(I_CTRL, I_DA)
    cov_ctrl_sero = cov_matrix[2, 1]  # Cov(I_CTRL, I_SERO)
    var_ctrl = cov_matrix[2, 2]       # Var(I_CTRL)
    
    if var_ctrl < 1e-12:
        return 0.0
    
    # β* = Cov(I_CTRL, I_DA - I_SERO) / Var(I_CTRL)
    cov_ctrl_diff = cov_ctrl_da - cov_ctrl_sero
    beta_star = cov_ctrl_diff / var_ctrl
    
    return float(beta_star)

def onsi_curve_optimal_ctrl(sigmas: np.ndarray, rho_cc_grid: np.ndarray,
                           rho_gc: float = 0.0, rho_bc: float = 0.0) -> np.ndarray:
    """
    ONSI with optimal CTRL weighting: I_diff = I_DA - I_SERO - β*I_CTRL.
    """
    def build_cov(rho_gb: float) -> np.ndarray:
        sig = np.asarray(sigmas, dtype=float)
        S = np.diag(sig**2)
        S[0, 1] = S[1, 0] = rho_gb * sig[0] * sig[1]  # DA-SERO
        S[0, 2] = S[2, 0] = rho_gc * sig[0] * sig[2]  # DA-CTRL  
        S[1, 2] = S[2, 1] = rho_bc * sig[1] * sig[2]  # SERO-CTRL
        return S
    
    eps = 1e-12
    
    # Reference: optimal CTRL with no DA-SERO correlation
    cov_0 = build_cov(0.0)
    beta_0 = optimal_ctrl_weight(cov_0)
    w_0 = np.array([1.0, -1.0, -beta_0])
    variance_0 = w_0 @ cov_0 @ w_0
    sigma0 = np.sqrt(max(float(np.asarray(variance_0)), eps))
    
    # Compute ONSI for each correlation value
    result = []
    for rho_gb in rho_cc_grid:
        cov = build_cov(np.clip(rho_gb, -1.0, 1.0))
        beta = optimal_ctrl_weight(cov)
        w = np.array([1.0, -1.0, -beta])
        var = w @ cov @ w
        sigma = np.sqrt(max(float(np.asarray(var)), eps))
        result.append(sigma / sigma0)
    
    return np.asarray(result)


def compute_qnsi(
    delta_q_diff: Union[float, np.ndarray],
    sigma_da_Q: Union[float, np.ndarray],
    sigma_sero_Q: Union[float, np.ndarray],
    rho_post: Union[float, np.ndarray],
    sigma_q_diff: Optional[Union[float, np.ndarray]] = None
) -> Union[float, np.ndarray]:
    """Compute charge-domain QNSI = DeltaQ_diff / sigma_Q_diff with clipping safeguards.

    If sigma_q_diff is provided, it is used directly instead of recomputing from sigma_da/sero.
    """

    delta = np.asarray(delta_q_diff, dtype=float)
    if sigma_q_diff is None:
        sigma_da = np.asarray(sigma_da_Q, dtype=float)
        sigma_sero = np.asarray(sigma_sero_Q, dtype=float)
        rho = np.asarray(rho_post, dtype=float)
        sigma_q_diff_val = sigma_I_diff_vec(sigma_da, sigma_sero, rho)
    else:
        sigma_q_diff_val = np.asarray(sigma_q_diff, dtype=float)
    denom = np.maximum(sigma_q_diff_val, 1e-15)
    result = delta / denom

    if isinstance(result, np.ndarray):
        return np.asarray(result, dtype=float)
    if isinstance(result, (np.generic, float, int)):
        return float(result)
    raise TypeError(f"Unsupported QNSI result type: {type(result)!r}")

