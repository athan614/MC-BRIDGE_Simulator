"""OECT transduction and electrical-noise models for the receiver chain.

Bound-site trajectories are converted to signed drain-current changes through
``gm * q_eff * e / C_tot``. Noise components are kept separate until the final
sum so calibration and analysis code can audit their individual contributions.
"""

from __future__ import annotations

import math
import numpy as np
from typing import Dict, Optional, Tuple, Any, Union
from src.constants import get_nt_params, ELEMENTARY_CHARGE, BOLTZMANN
from src.mc_receiver.config_utils import deterministic_mode_enabled, resolve_oect_dc_current


DEFAULT_TAU_OECT_S = 1e-3


def _finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _resolve_equicorrelated_rho(noise_cfg: Dict[str, Any], default: float = 0.9) -> float:
    values: Dict[str, float] = {}
    for key in ("rho_corr", "rho_correlated"):
        if key in noise_cfg and noise_cfg.get(key) is not None:
            values[key] = _finite_float(noise_cfg.get(key), f"noise.{key}")

    if (
        "rho_corr" in values
        and "rho_correlated" in values
        and not math.isclose(values["rho_corr"], values["rho_correlated"], rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError("noise.rho_corr and noise.rho_correlated must match because they are aliases.")

    if "rho_corr" in values:
        return values["rho_corr"]
    if "rho_correlated" in values:
        return values["rho_correlated"]
    return float(default)


def _resolve_oect_tau_s(cfg: Dict[str, Any]) -> float:
    oect_cfg = cfg.get("oect", {})
    if not isinstance(oect_cfg, dict):
        oect_cfg = {}

    if "tau_OECT_s" in oect_cfg and oect_cfg.get("tau_OECT_s") is not None:
        tau = _finite_float(oect_cfg.get("tau_OECT_s"), "oect.tau_OECT_s")
        if tau <= 0.0:
            raise ValueError("oect.tau_OECT_s must be positive.")
        return tau

    resistance = oect_cfg.get("R_ch_Ohm")
    capacitance = oect_cfg.get("C_tot_F")
    try:
        rc_tau = (
            float(resistance) * float(capacitance)
            if resistance is not None and capacitance is not None
            else float("nan")
        )
    except (TypeError, ValueError):
        rc_tau = float("nan")
    if math.isfinite(rc_tau) and rc_tau > 0.0:
        return rc_tau

    return DEFAULT_TAU_OECT_S


def _resolve_detection_bandwidth_hz(cfg: Dict[str, Any], default: float = 50.0) -> float:
    noise_cfg = cfg.get("noise", {})
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}

    if "detection_bandwidth_Hz" in noise_cfg and noise_cfg.get("detection_bandwidth_Hz") is not None:
        value = noise_cfg.get("detection_bandwidth_Hz")
        name = "noise.detection_bandwidth_Hz"
    elif cfg.get("detection_bandwidth_Hz") is not None:
        value = cfg.get("detection_bandwidth_Hz")
        name = "detection_bandwidth_Hz"
    else:
        value = default
        name = "detection_bandwidth_Hz"

    bandwidth = _finite_float(value, name)
    if bandwidth <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return bandwidth


def _rfft_series_from_one_sided_psd(
    psd: np.ndarray,
    fs: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a zero-mean real series from a one-sided PSD envelope.

    The DC and Nyquist bins are set to zero explicitly; low-frequency drift is
    represented by the remaining positive-frequency bins.
    """
    psd = np.asarray(psd, dtype=float)
    if n <= 0 or psd.size == 0:
        return np.zeros(max(n, 0), dtype=float)
    coeffs = rng.normal(size=psd.size) + 1j * rng.normal(size=psd.size)
    scale = np.sqrt(np.maximum(psd, 0.0) * fs * n / 4.0)
    coeffs = coeffs * scale
    coeffs[0] = 0.0
    coeffs[-1] = 0.0
    return np.fft.irfft(coeffs, n=n)


def _cholesky_matrix(rho: float) -> np.ndarray:
    """Return the Cholesky factor of a three-channel equicorrelation matrix."""
    rho_value = float(rho)
    if not np.isfinite(rho_value) or not (-0.5 < rho_value < 1.0):
        raise ValueError("rho must satisfy -0.5 < rho < 1.0 for three-channel OECT noise.")
    return np.linalg.cholesky(np.array([[1.0, rho_value, rho_value],
                                        [rho_value, 1.0, rho_value],
                                        [rho_value, rho_value, 1.0]]))


def _generate_correlated_triplet(base_vec: np.ndarray,
                                rho: float,
                                rng: np.random.Generator) -> np.ndarray:
    """Shape three spectra like ``base_vec`` and impose correlation ``rho``."""
    n = base_vec.size
    L = _cholesky_matrix(rho)

    # Preserve the target spectral envelope while drawing independent phases.
    env_mag = np.abs(np.fft.rfft(base_vec))

    white_noise = rng.normal(size=(3, n))
    fft_white_all = np.fft.rfft(white_noise, axis=1)
    shaped_fft_all = env_mag[np.newaxis, :] * np.exp(1j * np.angle(fft_white_all))
    X = np.fft.irfft(shaped_fft_all, n=n, axis=1)

    return L @ X


def _generate_correlated_triplet_batch(base_vecs: np.ndarray,
                                      rho: float,
                                      rng: np.random.Generator) -> np.ndarray:
    """
    Generate a correlated three-channel trace for every batch row.
    
    Parameters
    ----------
    base_vecs : np.ndarray
        Shape (n_batch, n_time) base vectors
    rho : float
        Correlation coefficient
    rng : np.random.Generator
        Random generator
        
    Returns
    -------
    np.ndarray
        Shape (n_batch, 3, n_time) correlated traces
    """
    n_batch, n_time = base_vecs.shape
    L = _cholesky_matrix(rho)
    
    result = np.zeros((n_batch, 3, n_time))

    # Bound the temporary three-channel complex array for large sweeps.
    if n_batch * n_time < 1e6:
        env_mags = np.abs(np.fft.rfft(base_vecs, axis=1))
        white_noise = rng.normal(size=(n_batch, 3, n_time))
        fft_white_all = np.fft.rfft(white_noise, axis=2)
        shaped_fft_all = env_mags[:, np.newaxis, :] * np.exp(1j * np.angle(fft_white_all))
        X_all = np.fft.irfft(shaped_fft_all, n=n_time, axis=2)
        for i in range(n_batch):
            result[i] = L @ X_all[i]
    else:
        for i in range(n_batch):
            result[i] = _generate_correlated_triplet(base_vecs[i], rho, rng)
    
    return result


def oect_trio(bound_sites_trio: np.ndarray,
              nts: Tuple[str, str, str],
              cfg: Dict[str, Any],
              rng: np.random.Generator,
              rho: Optional[float] = None,
              return_components: bool = False,
              *,
              include_electrical_noise: bool = True
              ) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]]:
    """Return DA, SERO, and CTRL drain-current traces.

    Flicker and drift share the configured equicorrelation; thermal noise is
    independent between channels. Set ``return_components`` when downstream
    analysis needs the signal/noise decomposition. Sequence simulations set
    ``include_electrical_noise=False`` because their electrical noise is drawn
    once over the complete record on an independent electrical time grid.
    """
    if rho is None:
        rho = _resolve_equicorrelated_rho(cfg.get("noise", {}), default=0.9)

    assert rho is not None

    n = bound_sites_trio.shape[1]
    fs = 1 / cfg["sim"]["dt_s"]
    deterministic = deterministic_mode_enabled(cfg)
    
    freqs = np.fft.rfftfreq(n, 1/fs)
    freqs_safe = np.maximum(freqs, 1e-12)
    
    # Float coercion preserves compatibility with unprocessed YAML scalars.
    o = cfg.get('oect', {})
    gm = float(o.get("gm_S", cfg["oect"]["gm_S"]))
    C_tot = float(o.get("C_tot_F", cfg["oect"]["C_tot_F"]))
    
    if deterministic or not include_electrical_noise:
        thermal = np.zeros((3, n))
        flick_corr = np.zeros((3, n))
        drift_corr = np.zeros((3, n))
    else:
        alpha_H_raw = cfg["noise"]["alpha_H"]
        K_d_raw = cfg["noise"]["K_d_Hz"]
        N_c_raw = cfg["noise"]["N_c"]
        alpha_H = float(alpha_H_raw) if isinstance(alpha_H_raw, str) else float(alpha_H_raw)
        K_d = float(K_d_raw) if isinstance(K_d_raw, str) else float(K_d_raw)
        N_c = float(N_c_raw) if isinstance(N_c_raw, str) else N_c_raw
        T = float(cfg["sim"]["temperature_K"])
        B_det = _resolve_detection_bandwidth_hz(cfg)
        R_ch = float(o.get("R_ch_Ohm", cfg["oect"]["R_ch_Ohm"]))
        I_DC = float(resolve_oect_dc_current(o, gm_S=gm).resolved_A)

        N_c = float(cfg["noise"]["N_c"]) if isinstance(cfg["noise"]["N_c"], str) else cfg["noise"]["N_c"]
        K_f = alpha_H / N_c
        psd_flick = K_f * I_DC**2 / freqs_safe
        psd_drift = K_d * I_DC**2 / (freqs_safe ** 2)

        flick_base = _rfft_series_from_one_sided_psd(psd_flick, fs, n, rng)
        drift_base = _rfft_series_from_one_sided_psd(psd_drift, fs, n, rng)
        
        flick_corr = _generate_correlated_triplet(flick_base, rho, rng)
        drift_corr = _generate_correlated_triplet(drift_base, rho, rng)
        
        # White thermal noise is bandwidth-limited but not common-mode correlated.
        psd_th = 4 * BOLTZMANN * T / R_ch
        effective_B = min(B_det, fs / 2)
        thermal_scale = np.sqrt(psd_th * effective_B)
        thermal = rng.normal(scale=thermal_scale, size=(3, n))

    # q_eff carries the accumulation/depletion polarity; CTRL has no receptor signal.
    q_eff_array = np.array([
        float(get_nt_params(cfg, nt)["q_eff_e"])
        if str(nt).strip().upper() not in {"CTRL", "CONTROL"} and nt in cfg.get("neurotransmitters", {})
        else 0.0
        for nt in nts
    ])
    # Effective charge carries the configured channel polarity into the current.
    signal = gm * q_eff_array[:, np.newaxis] * ELEMENTARY_CHARGE * bound_sites_trio / C_tot
    
    total = signal + thermal + flick_corr + drift_corr

    result = {}
    for i, nt in enumerate(nts):
        result[nt] = total[i]

    if return_components:
        components = {
            'signal': signal,
            'thermal': thermal,
            'flicker': flick_corr,
            'drift': drift_corr,
        }
        return result, components
    
    return result



def oect_current(
    bound_sites_t: np.ndarray,
    nt: str,
    cfg: Dict[str, Any],
    seed: Optional[int] = None
) -> Dict[str, np.ndarray]:
    """Convert one bound-site trajectory to signed OECT current components.

    Returned arrays are amperes and contain ``signal``, ``thermal``,
    ``flicker``, ``drift``, and their sum in ``total``.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    bound_sites = np.asarray(bound_sites_t, dtype=float)

    oect_cfg = cfg.get('oect', cfg)
    noise_cfg = cfg.get('noise', {})
    gm = float(oect_cfg['gm_S'])
    C_tot = float(oect_cfg['C_tot_F'])
    R_ch = float(oect_cfg['R_ch_Ohm'])
    alpha_H = float(oect_cfg.get('alpha_H', noise_cfg.get('alpha_H', 0.0)) or 0.0)
    N_c = float(oect_cfg.get('N_c', noise_cfg.get('N_c', 1.0)) or 1.0)
    if not np.isfinite(N_c) or N_c == 0.0:
        N_c = 1.0
    K_d = float(oect_cfg.get('K_d_Hz', noise_cfg.get('K_d_Hz', 0.0)) or 0.0)
    T = float(cfg['sim'].get('temperature_K', 310.0))

    dt = float(cfg['sim']['dt_s'])
    fs = 1.0 / dt
    B_det = _resolve_detection_bandwidth_hz(cfg)
    n_samples = bound_sites.size
    if n_samples == 0:
        zeros = np.zeros(0, dtype=float)
        return {
            'signal': zeros,
            'thermal': zeros,
            'flicker': zeros,
            'drift': zeros,
            'total': zeros,
        }
    duration = n_samples * dt

    q_eff = float(get_nt_params(cfg, nt)["q_eff_e"]) if nt != "CTRL" else 0.0
    i_signal = gm * q_eff * ELEMENTARY_CHARGE * bound_sites / C_tot

    I_DC = float(resolve_oect_dc_current(oect_cfg, gm_S=gm).resolved_A)

    freqs = np.fft.rfftfreq(n_samples, dt)
    if duration > 0.0:
        freqs[0] = 1.0 / duration
    freqs_safe = np.maximum(freqs, 1e-12)
    n_freqs = freqs_safe.size

    if deterministic_mode_enabled(cfg):
        i_thermal = np.zeros(n_samples, dtype=float)
        i_flicker = np.zeros(n_samples, dtype=float)
        i_drift = np.zeros(n_samples, dtype=float)
    else:
        # White thermal PSD up to the detection bandwidth, synthesised like the
        # other components, so the series variance is psd_thermal * effective_B.
        psd_thermal = 4.0 * BOLTZMANN * T / R_ch
        effective_B = min(B_det, fs / 2.0)
        psd_thermal_band = np.where(freqs <= effective_B, psd_thermal, 0.0)
        i_thermal = _rfft_series_from_one_sided_psd(psd_thermal_band, fs, n_samples, rng)

        K_f = alpha_H / N_c
        psd_flicker = K_f * I_DC**2 / freqs_safe
        i_flicker = _rfft_series_from_one_sided_psd(psd_flicker, fs, n_samples, rng)

        psd_drift = K_d * I_DC**2 / (freqs_safe ** 2)
        i_drift = _rfft_series_from_one_sided_psd(psd_drift, fs, n_samples, rng)

    i_total = i_signal + i_thermal + i_flicker + i_drift

    return {
        'signal': i_signal,
        'thermal': i_thermal,
        'flicker': i_flicker,
        'drift': i_drift,
        'total': i_total,
    }

def oect_current_batch(
    bound_sites_batch: np.ndarray,
    nt: str,
    cfg: Dict[str, Any],
    seed: Optional[int] = None
) -> Dict[str, np.ndarray]:
    """Convert a ``(batch, time)`` bound-site array to current components."""
    bound_sites_batch = np.asarray(bound_sites_batch, dtype=float)
    n_batch, n_time = bound_sites_batch.shape
    
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()
    
    nt_params = get_nt_params(cfg, nt)
    q_eff = nt_params["q_eff_e"] if nt != "CTRL" else 0.0
    
    # The flat mapping is retained for direct calls made with older configs.
    oect = cfg.get('oect', cfg)
    noise_cfg = cfg.get('noise', {})
    gm = float(oect['gm_S'])
    C_tot = float(oect['C_tot_F'])
    R_ch = float(oect['R_ch_Ohm'])
    alpha_H = float(oect.get('alpha_H', noise_cfg.get('alpha_H', 0.0)) or 0.0)
    N_c = float(oect.get('N_c', noise_cfg.get('N_c', 1.0)) or 1.0)
    if not np.isfinite(N_c) or N_c == 0.0:
        N_c = 1.0
    K_d = float(oect.get('K_d_Hz', noise_cfg.get('K_d_Hz', 0.0)) or 0.0)
    T = float(cfg['sim'].get('temperature_K', 310.0))
    
    dt = float(cfg['sim']['dt_s'])
    fs = 1.0 / dt
    B_det = _resolve_detection_bandwidth_hz(cfg)
    duration = n_time * dt
    
    i_signal_batch = gm * q_eff * ELEMENTARY_CHARGE * bound_sites_batch / C_tot

    if deterministic_mode_enabled(cfg):
        return {
            'signal': i_signal_batch,
            'thermal': np.zeros_like(i_signal_batch),
            'flicker': np.zeros_like(i_signal_batch),
            'drift': np.zeros_like(i_signal_batch),
            'total': i_signal_batch
        }
    
    # A shared configured operating point sets the PSD scale for every batch row.
    I_DC = float(resolve_oect_dc_current(oect, gm_S=gm).resolved_A)
    
    freqs = np.fft.rfftfreq(n_time, dt)
    if duration > 0.0:
        freqs[0] = 1.0 / duration
    freqs_safe = np.maximum(freqs, 1e-12)
    n_freqs = len(freqs_safe)
    
    # Independent spectra are drawn for thermal, flicker, and drift components.
    complex_noise_all = rng.normal(size=(n_batch, 3, n_freqs)) + 1j * rng.normal(size=(n_batch, 3, n_freqs))

    # White thermal PSD up to the detection bandwidth, synthesised like flicker
    # and drift, so the series variance is psd_thermal * effective_B.
    psd_thermal = 4 * BOLTZMANN * T / R_ch
    effective_B = min(B_det, fs / 2)
    psd_thermal_band = np.where(freqs <= effective_B, psd_thermal, 0.0)
    thermal_scale = np.sqrt(psd_thermal_band * fs * n_time / 4.0)
    
    thermal_fft_batch = complex_noise_all[:, 0, :] * thermal_scale[np.newaxis, :]
    thermal_fft_batch[:, 0] = 0.0
    thermal_fft_batch[:, -1] = 0.0
    i_thermal_batch = np.fft.irfft(thermal_fft_batch, n=n_time, axis=1)
    
    # Flicker and drift use the same PSD shape for each batch, with independent draws.
    K_f = alpha_H / N_c
    psd_flicker = K_f * I_DC**2 / freqs_safe
    flicker_scale = np.sqrt(np.maximum(psd_flicker, 0.0) * fs * n_time / 4.0)
    
    flicker_fft_batch = complex_noise_all[:, 1, :] * flicker_scale[np.newaxis, :]
    flicker_fft_batch[:, 0] = 0.0
    flicker_fft_batch[:, -1] = 0.0
    i_flicker_batch = np.fft.irfft(flicker_fft_batch, n=n_time, axis=1)
    
    psd_drift = K_d * I_DC**2 / (freqs_safe**2)
    drift_scale = np.sqrt(np.maximum(psd_drift, 0.0) * fs * n_time / 4.0)
    
    drift_fft_batch = complex_noise_all[:, 2, :] * drift_scale[np.newaxis, :]
    drift_fft_batch[:, 0] = 0.0
    drift_fft_batch[:, -1] = 0.0
    i_drift_batch = np.fft.irfft(drift_fft_batch, n=n_time, axis=1)
    
    i_total_batch = i_signal_batch + i_thermal_batch + i_flicker_batch + i_drift_batch
    
    return {
        'signal': i_signal_batch,
        'thermal': i_thermal_batch,
        'flicker': i_flicker_batch,
        'drift': i_drift_batch,
        'total': i_total_batch
    }


def oect_static_gain(N_b: float, nt: str, cfg: Dict[str, Any]) -> float:
    """Return the signed drain-current change for ``N_b`` occupied sites."""
    q_eff = float(get_nt_params(cfg, nt)["q_eff_e"]) if nt != "CTRL" else 0.0
    gm = float(cfg['oect']['gm_S'])
    C_tot = float(cfg['oect']['C_tot_F'])
    
    delta_I = gm * q_eff * ELEMENTARY_CHARGE * N_b / C_tot
    
    return delta_I


def oect_impulse_response(
    dt_s: float,
    n_samples: int,
    cfg: Dict[str, Any],
) -> np.ndarray:
    """
    Discrete-time first-order OECT impulse response.

    tau is resolved from explicit oect.tau_OECT_s, then from R_ch_Ohm*C_tot_F,
    then from DEFAULT_TAU_OECT_S. Larger tau broadens the response tail and can
    increase ISI if a stage convolves symbol currents with this impulse response.
    The standard Monte Carlo path currently exports this response without
    convolving it into each symbol trace, leaving dynamic OECT filtering as an
    explicit extension point.
    """
    dt = _finite_float(dt_s, "dt_s")
    if dt <= 0.0:
        raise ValueError("dt_s must be positive.")
    try:
        n_int = int(n_samples)
    except (TypeError, ValueError) as exc:
        raise ValueError("n_samples must be a non-negative integer.") from exc
    if n_int != n_samples or n_int < 0:
        raise ValueError("n_samples must be a non-negative integer.")
    tau = _resolve_oect_tau_s(cfg)
    t = np.arange(n_int) * dt
    return (1.0 / tau) * np.exp(-t / tau)


def differential_channels(
    i_da: np.ndarray,
    i_sero: np.ndarray,
    i_ctrl: np.ndarray,
    rho: float
) -> Dict[str, Any]:
    """Compute CTRL-referenced currents and report their measured correlation.

    ``rho`` remains in the signature for compatibility; correlation is measured
    from the supplied traces rather than imposed by this post-processing step.
    """

    diff_da = i_da - i_ctrl
    diff_sero = i_sero - i_ctrl
    
    current_matrix = np.vstack([i_da, i_sero, i_ctrl])
    corr_matrix = np.corrcoef(current_matrix)
    rho_da_ctrl = corr_matrix[0, 2]
    rho_sero_ctrl = corr_matrix[1, 2]
    rho_achieved = np.mean([rho_da_ctrl, rho_sero_ctrl])
    
    return {
        'diff_da': diff_da,
        'diff_sero': diff_sero,
        'rho_achieved': rho_achieved
    }


def generate_correlated_noise(
    n_samples: int,
    rho: float,
    n_channels: int = 3,
    seed: Optional[int] = None
) -> np.ndarray:
    """Generate unit-variance Gaussian traces with a shared common component."""
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()
    
    n_common = rng.normal(0, 1, n_samples)
    n_independent = rng.normal(0, 1, (n_channels, n_samples))

    correlated_noise = np.sqrt(rho) * n_common + np.sqrt(1 - rho) * n_independent
    
    return correlated_noise


def calculate_noise_metrics(
    current_dict: Dict[str, np.ndarray],
    cfg: Dict[str, Any]
) -> Dict[str, float]:
    """Summarize signal and noise current components in amperes and decibels."""

    signal_rms = np.sqrt(np.mean(current_dict['signal']**2))
    thermal_rms = np.std(current_dict['thermal'])
    flicker_rms = np.std(current_dict['flicker'])
    drift_rms = np.std(current_dict['drift'])
    
    noise_total = current_dict['total'] - current_dict['signal']
    total_noise_rms = np.std(noise_total)
    
    # SNR is undefined without modeled noise; avoid reporting +inf for zero-noise edge cases.
    snr_db = 20 * np.log10(signal_rms / total_noise_rms) if total_noise_rms > 0 else np.nan
    
    return {
        'signal_rms_A': float(signal_rms),
        'thermal_rms_A': float(thermal_rms),
        'flicker_rms_A': float(flicker_rms),
        'drift_rms_A': float(drift_rms),
        'total_noise_rms_A': float(total_noise_rms),
        'snr_db': float(snr_db)
    }


def calculate_noise_metrics_batch(
    current_dict_batch: Dict[str, np.ndarray],
    cfg: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """
    Calculate noise metrics for multiple trajectories.
    
    Parameters
    ----------
    current_dict_batch : dict
        Dictionary with arrays of shape (n_batch, n_time)
    cfg : dict
        Configuration
        
    Returns
    -------
    dict
        Dictionary with arrays of shape (n_batch,) for each metric
    """
    n_batch = current_dict_batch['signal'].shape[0]
    
    results = {
        'signal_rms_A': np.zeros(n_batch),
        'thermal_rms_A': np.zeros(n_batch),
        'flicker_rms_A': np.zeros(n_batch),
        'drift_rms_A': np.zeros(n_batch),
        'total_noise_rms_A': np.zeros(n_batch),
        'snr_db': np.zeros(n_batch)
    }
    
    results['signal_rms_A'] = np.sqrt(np.mean(current_dict_batch['signal']**2, axis=1))
    results['thermal_rms_A'] = np.std(current_dict_batch['thermal'], axis=1)
    results['flicker_rms_A'] = np.std(current_dict_batch['flicker'], axis=1)
    results['drift_rms_A'] = np.std(current_dict_batch['drift'], axis=1)
    
    noise_total = current_dict_batch['total'] - current_dict_batch['signal']
    results['total_noise_rms_A'] = np.std(noise_total, axis=1)
    
    # SNR is undefined without modeled noise; avoid reporting +inf for zero-noise edge cases.
    results['snr_db'] = np.full(n_batch, np.nan, dtype=float)
    valid_noise = results['total_noise_rms_A'] > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        results['snr_db'][valid_noise] = 20 * np.log10(
            results['signal_rms_A'][valid_noise] / results['total_noise_rms_A'][valid_noise]
        )
    
    return results


def rms_in_band(x: np.ndarray, fs: float, f_cut: float = 5.0) -> float:
    """Return RMS after zero-phase fourth-order Bessel low-pass filtering."""
    from scipy.signal import bessel, sosfiltfilt    #type: ignore
    sos = bessel(4, f_cut/(fs/2), btype="low", output="sos")
    x_filt = sosfiltfilt(sos, x)
    return np.sqrt(np.mean(x_filt**2))


def default_params():
    """Return a compact OECT-parameter example for direct API use."""
    return {
        'gm_S': 0.002,
        'C_tot_F': 18e-9,
        'R_ch_Ohm': 200,
        'alpha_H': 3.0e-3,
        'N_c': 3.0e14,
        'K_d_Hz': 1.3e-4,
        'tau_OECT_s': DEFAULT_TAU_OECT_S,
    }
