"""Symbol decisions and analytical error metrics for OECT current traces.

The detector boundary consumes current in amperes or integrated charge in
coulombs. Polarity is never discarded: accumulation and depletion devices are
handled through calibrated orientation or the sign of ``q_eff``.
"""

import math

import numpy as np
from typing import Dict, Any, Tuple, List, Optional, Union
from scipy.special import erfc # type: ignore[import]
from scipy.stats import norm # type: ignore[import]


def _window_sample_count(win_s: float, dt: float) -> int:
    """Return the number of ``dt`` samples in a window of ``win_s`` seconds.

    A quotient within floating-point tolerance of an integer counts as that
    integer: ``n * dt / dt`` can evaluate just below ``n`` (for example
    ``n = 29`` at ``dt = 0.01``), and truncation would drop the last sample.
    Other quotients are truncated.
    """
    samples = float(win_s) / float(dt)
    rounded = round(samples)
    if abs(samples - rounded) <= max(1e-9, 1e-12 * max(abs(samples), 1.0)):
        return int(rounded)
    return int(samples)


def _offset_start_samples(start_s: Any, dt: float, name: str) -> int:
    """Return the first sample of an ``offset`` decision window.

    The engine refuses a missing start and a start that is not on the ``dt``
    grid; the direct helpers apply the same rules instead of rounding.
    """
    if start_s is None:
        raise ValueError(f"{name} is required when the decision window anchor is 'offset'.")
    try:
        start = float(start_s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} (the start of the offset window) must be a finite non-negative number.") from exc
    if not math.isfinite(start) or start < 0.0:
        raise ValueError(f"{name} (the start of the offset window) must be a finite non-negative number.")
    samples = start / float(dt)
    rounded = round(samples)
    if abs(samples - rounded) > max(1e-9, 1e-12 * max(abs(samples), 1.0)):
        raise ValueError(
            f"{name} (the start of the offset window, {start:.12g} s) must be an integer multiple of dt "
            f"({float(dt):.12g} s)."
        )
    return int(rounded)


def integrate_current(
    i_t: np.ndarray,
    dt: float,
    win_s: float,
    anchor: str = "start",
    start_s: Optional[float] = None,
) -> float:
    """
    Integrate current over decision window to get charge.
    
    Parameters
    ----------
    i_t : np.ndarray
        Current time series [A]
    dt : float
        Time step [s]
    win_s : float
        Integration window [s]
        
    anchor : str, optional
        'start' to integrate from the beginning, 'tail'/'end' for the most recent samples,
        'offset' to integrate ``win_s`` beginning ``start_s`` after the first sample.
    start_s : float, optional
        Window start [s] after the first sample; required by the 'offset'
        anchor, where it must be an integer multiple of ``dt``, and unused by
        the others.

    Returns
    -------
    float
        Integrated charge [C]
    """
    n_int = min(_window_sample_count(win_s, dt), len(i_t))
    if n_int <= 0:
        return 0.0
    anchor_norm = str(anchor).strip().lower()
    if anchor_norm in ("tail", "end"):
        start = max(len(i_t) - n_int, 0)
        slice_view = i_t[start:start + n_int]
    elif anchor_norm == "offset":
        if start_s is None:
            raise ValueError("The 'offset' decision window needs a start: pass start_s.")
        start = _offset_start_samples(start_s, dt, "start_s")
        if start < 0 or start + n_int > len(i_t):
            raise ValueError("Offset decision window lies outside the current trace.")
        slice_view = i_t[start:start + n_int]
    else:
        slice_view = i_t[:n_int]
    return dt * float(np.sum(slice_view))


def detect_mosk(
    i_da: np.ndarray,
    i_sero: np.ndarray,
    i_ctrl: np.ndarray,
    cfg: Dict[str, Any],
    use_differential: Optional[bool] = None,
    sigma_diff: Optional[float] = None,
    detector_mode: Optional[str] = None,
) -> int:
    """
    MoSK detector aligned with the end-to-end pipeline statistics.

    When ``use_differential`` is left as ``None`` it mirrors the simulator’s
    convention: MoSK statistics remain single-ended even if the control channel
    is enabled, while other modes default to CTRL-differential subtraction.
    """
    detection_cfg = cfg.get('detection', {})
    sim_cfg = cfg.get('sim', {})
    pipeline_cfg = cfg.get('pipeline', {})

    win = float(detection_cfg.get('decision_window_s', pipeline_cfg.get('symbol_period_s', 0.0)))
    dt = float(sim_cfg.get('dt_s', 1.0))
    anchor = str(detection_cfg.get('decision_window_anchor', 'start')).strip().lower()
    tail_mode = anchor in ('tail', 'end')

    detector_mode = detector_mode or str(pipeline_cfg.get('detector_mode', 'zscore')).lower()
    if detector_mode not in ('raw', 'zscore', 'whitened'):
        detector_mode = 'zscore'

    if use_differential is None:
        pipeline_mod = str(pipeline_cfg.get('modulation', 'MoSK')).upper()
        use_ctrl = bool(pipeline_cfg.get('use_control_channel', True))
        # MoSK compares the two sensing channels directly; CTRL subtraction is
        # reserved for amplitude detection in the default receiver policy.
        use_differential = use_ctrl and pipeline_mod != 'MOSK'

    if use_differential:
        i_da_use = i_da - i_ctrl
        i_sero_use = i_sero - i_ctrl
    else:
        i_da_use = i_da
        i_sero_use = i_sero

    n_int = min(_window_sample_count(win, dt), len(i_da_use))
    if n_int <= 0:
        return 1

    start = max(len(i_da_use) - n_int, 0) if tail_mode else 0
    if anchor == 'offset':
        start = _offset_start_samples(
            detection_cfg.get('decision_window_start_s'), dt, 'detection.decision_window_start_s'
        )
        if start < 0 or start + n_int > len(i_da_use):
            raise ValueError("Offset decision window lies outside the current trace.")
    end = start + n_int
    slice_da = i_da_use[start:end]
    slice_sero = i_sero_use[start:end]

    q_da = float(np.trapezoid(slice_da, dx=dt))
    q_sero = float(np.trapezoid(slice_sero, dx=dt))

    from src.constants import get_nt_params

    q_eff_da = get_nt_params(cfg, 'DA')['q_eff_e']
    q_eff_sero = get_nt_params(cfg, 'SERO')['q_eff_e']
    sign_da = 1.0 if q_eff_da >= 0 else -1.0
    sign_sero = 1.0 if q_eff_sero >= 0 else -1.0

    raw_stat = (sign_da * q_da) - (sign_sero * q_sero)

    if sigma_diff is None:
        diff_samples = (sign_da * slice_da) - (sign_sero * slice_sero)
        sigma_est = float(np.std(diff_samples, ddof=1) * np.sqrt(dt))
        sigma_diff = max(sigma_est, 1e-15)

    sigma_norm = max(float(sigma_diff), 1e-15)
    stat_zscore = raw_stat / sigma_norm
    stat_whitened = stat_zscore

    if detector_mode == 'raw':
        decision_stat = raw_stat
    elif detector_mode == 'whitened':
        decision_stat = stat_whitened
    else:
        decision_stat = stat_zscore

    return int(decision_stat < 0)


def calculate_ml_threshold(mu_0: float, mu_1: float, 
                          sigma_0: float, sigma_1: float) -> float:
    """
    Calculate the single adjacent-class threshold for binary detection.

    The runtime detectors that consume this value implement a monotone
    one-threshold rule.  For unequal Gaussian variances, the equal-density
    equation can have roots outside the interval spanned by the class means;
    those roots correspond to a two-sided QDA rule and are not valid adjacent
    thresholds for the runtime detector. Return an in-interval
    root when one exists, otherwise fall back to the midpoint.
    
    Parameters
    ----------
    mu_0, mu_1 : float
        Mean currents for symbols 0 and 1 [A]
    sigma_0, sigma_1 : float
        Noise standard deviations for symbols 0 and 1 [A]
        
    Returns
    -------
    float
        Decision threshold in the same units as the calibrated statistics
    """
    mu_0 = float(mu_0)
    mu_1 = float(mu_1)
    sigma_0 = float(sigma_0)
    sigma_1 = float(sigma_1)
    midpoint = 0.5 * (mu_0 + mu_1)

    values = (mu_0, mu_1, sigma_0, sigma_1)
    if not all(np.isfinite(v) for v in values) or sigma_0 <= 0.0 or sigma_1 <= 0.0:
        return float(midpoint)

    lo = min(mu_0, mu_1)
    hi = max(mu_0, mu_1)
    span = hi - lo
    if span <= 0.0:
        return float(midpoint)

    # Treat nearly equal variances as the equal-variance case.  In this
    # regime the unequal-variance quadratic is ill-conditioned and its
    # far-away roots do not improve the one-threshold adjacent detector.
    rel_sigma_delta = abs(sigma_0 - sigma_1) / max(sigma_0, sigma_1)
    if rel_sigma_delta < 1e-2:
        return float(midpoint)

    # Solve p(x | class 0) = p(x | class 1):
    # (x-mu1)^2/s1^2 - (x-mu0)^2/s0^2 + 2 log(s1/s0) = 0
    inv0 = 1.0 / (sigma_0 * sigma_0)
    inv1 = 1.0 / (sigma_1 * sigma_1)
    a = inv1 - inv0
    b = -2.0 * mu_1 * inv1 + 2.0 * mu_0 * inv0
    c = mu_1 * mu_1 * inv1 - mu_0 * mu_0 * inv0 + 2.0 * np.log(sigma_1 / sigma_0)

    eps = np.finfo(float).eps
    if abs(a) <= eps:
        if abs(b) <= eps:
            return float(midpoint)
        root = -c / b
        roots = [root]
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            return float(midpoint)
        sqrt_disc = float(np.sqrt(max(discriminant, 0.0)))
        roots = [
            (-b + sqrt_disc) / (2.0 * a),
            (-b - sqrt_disc) / (2.0 * a),
        ]

    boundary_tol = max(span, 1.0) * 1e-12
    candidates: List[float] = []
    for root in roots:
        root = float(root)
        if not np.isfinite(root):
            continue
        if (lo - boundary_tol) <= root <= (hi + boundary_tol):
            root = min(max(root, lo), hi)
            if not any(abs(root - existing) <= boundary_tol for existing in candidates):
                candidates.append(root)

    if not candidates:
        return float(midpoint)
    if len(candidates) == 1:
        return float(candidates[0])

    def monotone_error(threshold: float) -> float:
        if mu_0 <= mu_1:
            err0 = 1.0 - norm.cdf(threshold, loc=mu_0, scale=sigma_0)
            err1 = norm.cdf(threshold, loc=mu_1, scale=sigma_1)
        else:
            err0 = norm.cdf(threshold, loc=mu_0, scale=sigma_0)
            err1 = 1.0 - norm.cdf(threshold, loc=mu_1, scale=sigma_1)
        return 0.5 * (float(err0) + float(err1))

    return float(min(candidates, key=monotone_error))


def detect_csk_binary(i_ch: np.ndarray,
                     i_ctrl: np.ndarray,
                     threshold: float,
                     cfg: Dict[str, Any]) -> int:
    """
    Binary CSK detection with specified threshold.
    
    Parameters
    ----------
    i_ch : np.ndarray
        Channel current [A]
    i_ctrl : np.ndarray
        Control channel current [A]
    threshold : float
        Decision threshold [A]
    cfg : dict
        Configuration
        
    Returns
    -------
    int
        0 for low concentration, 1 for high concentration
    """
    win = float(cfg['detection']['decision_window_s'])
    dt = float(cfg['sim']['dt_s'])
    anchor = str(cfg['detection'].get('decision_window_anchor', 'start')).strip().lower()
    win_eff = max(win, dt)
    
    i_diff = i_ch - i_ctrl

    if anchor == 'offset':
        start_s = cfg['detection'].get('decision_window_start_s')
        _offset_start_samples(start_s, dt, 'detection.decision_window_start_s')
        q_avg = integrate_current(i_diff, dt, win_eff, anchor=anchor, start_s=start_s) / win_eff
    else:
        q_avg = integrate_current(i_diff, dt, win_eff, anchor=anchor) / win_eff

    # The legacy direct API assumes depletion-mode ordering; calibrated pipeline
    # detection stores its orientation explicitly.
    return int(q_avg < threshold)


def detect_csk_mary(i_ch: np.ndarray,
                   i_ctrl: np.ndarray,
                   thresholds: List[float],
                   cfg: Dict[str, Any]) -> int:
    """
    M-ary CSK detection with multiple thresholds.
    
    For M symbols, uses M-1 thresholds to divide the decision space.
    
    Parameters
    ----------
    i_ch : np.ndarray
        Channel current [A]
    i_ctrl : np.ndarray
        Control channel current [A]
    thresholds : List[float]
        M-1 ordered thresholds [A]
    cfg : dict
        Configuration
        
    Returns
    -------
    int
        Detected symbol (0 to M-1)
    """
    win = float(cfg['detection']['decision_window_s'])
    dt = float(cfg['sim']['dt_s'])
    anchor = str(cfg['detection'].get('decision_window_anchor', 'start')).strip().lower()
    win_eff = max(win, dt)
    
    i_diff = i_ch - i_ctrl

    # Retain the sign: a depletion-mode response becomes more negative at higher levels.
    if anchor == 'offset':
        start_s = cfg['detection'].get('decision_window_start_s')
        _offset_start_samples(start_s, dt, 'detection.decision_window_start_s')
        q_avg = integrate_current(i_diff, dt, win_eff, anchor=anchor, start_s=start_s) / win_eff
    else:
        q_avg = integrate_current(i_diff, dt, win_eff, anchor=anchor) / win_eff

    symbol = 0
    for threshold in thresholds:
        if q_avg < threshold:
            symbol += 1
        else:
            break
    
    return symbol


def ber_mosk_analytic(snr_da: Union[float, np.ndarray], 
                     snr_sero: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Symmetric-Gaussian BER approximation for binary MoSK.
    
    Pe = Q(|μ_I,diff,Glu - μ_I,diff,SERO| / sqrt(σ²_I,diff,Glu + σ²_I,diff,SERO))
    
    For equal noise powers and symmetric signals, this simplifies to standard form.
    
    Parameters
    ----------
    snr_da : float or array
        SNR for the dopamine channel (linear scale)
    snr_sero : float or array
        SNR for SERO channel (linear scale)
        
    Returns
    -------
    float or array
        Bit error rate
    """
    # Equal priors and equal channel-noise powers reduce to their mean SNR.
    snr_eff = (snr_da + snr_sero) / 2

    return 0.5 * erfc(np.sqrt(snr_eff) / np.sqrt(2))


def sep_csk_binary(snr: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Symbol error probability for binary CSK.
    
    Parameters
    ----------
    snr : float or array
        Signal-to-noise ratio (linear scale)
        
    Returns
    -------
    float or array
        Symbol error probability
    """
    return 0.5 * erfc(np.sqrt(snr) / np.sqrt(2))


def sep_csk_mary(
    snr: Union[float, np.ndarray],
    M: int,
    level_scheme: str = 'linear'
) -> Union[float, np.ndarray]:
    """
    Symbol error probability for M-ary CSK using Eq. (46).

    The analytical expression applies only to equally spaced levels.
    
    Parameters
    ----------
    snr : float or array
        Signal-to-noise ratio (linear scale)
    M : int
        Number of symbols
    level_scheme : str, optional
        The spacing scheme, by default 'linear'. If not 'linear',
        returns NaN as the formula does not apply.
        
    Returns
    -------
    float or array
        Symbol error probability
    """
    if level_scheme != 'linear':
        # A NaN makes unsupported level geometry explicit to sweep/plot callers.
        if isinstance(snr, np.ndarray):
            return np.full_like(snr, np.nan)
        return np.nan

    return (M - 1) / M * erfc(np.sqrt(snr / (2 * (M**2 - 1))))


def calculate_snr(mu_signal: float,
                 mu_reference: float,
                 noise_variance: float,
                 gm: float,
                 q_eff: float,
                 C_tot: float,
                 N_e: int = 1) -> float:
    """
    Calculate SNR from bound aptamer counts using Eq. (48).
    
    SNR = (gm * (μ_NB,m - μ_NB,0) * q_eff * e * N_e / C_tot)² / σ²_I,diff
    
    Parameters
    ----------
    mu_signal : float
        Mean bound aptamers for signal symbol
    mu_reference : float
        Mean bound aptamers for reference symbol
    noise_variance : float
        Total noise variance after differential measurement [A²]
    gm : float
        Transconductance [S]
    q_eff : float
        Effective charge [elementary charges]
    C_tot : float
        Total capacitance [F]
    N_e : int
        Number of electrons per charge (typically 1)
        
    Returns
    -------
    float
        Signal-to-noise ratio (linear scale)
    """
    from src.constants import ELEMENTARY_CHARGE # type: ignore[import]
    
    delta_I = gm * (mu_signal - mu_reference) * q_eff * ELEMENTARY_CHARGE * N_e / C_tot

    snr = (delta_I ** 2) / noise_variance
    
    return float(snr)


def snr_sweep(cfg: Dict[str, Any], 
              modulation: str = 'MoSK') -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate symmetric analytical BER/SEP curves over an SNR range.
    
    Parameters
    ----------
    cfg : dict
        Configuration with 'detection' section
    modulation : str
        'MoSK' or 'CSK-M' where M is the number of levels
        
    Returns
    -------
    snr_dB : np.ndarray
        SNR values in dB
    error_rate : np.ndarray
        BER or SEP values
    """
    snr_range = cfg['detection'].get('snr_dB_range', [-10, 20])
    snr_dB = np.linspace(snr_range[0], snr_range[1], 61)
    snr_lin = 10**(snr_dB / 10)
    
    if modulation == 'MoSK':
        error_rate = ber_mosk_analytic(snr_lin, snr_lin)
    elif modulation.startswith('CSK'):
        if '-' in modulation:
            M = int(modulation.split('-')[1])
        else:
            M = 2  # Default binary
        
        if M == 2:
            error_rate = sep_csk_binary(snr_lin)
        else:
            error_rate = sep_csk_mary(snr_lin, M)
    else:
        raise ValueError(f"Unknown modulation: {modulation}")
    
    error_rate = np.asarray(error_rate)
    
    return snr_dB, error_rate


def calculate_data_rate(symbol_period_s: float, 
                       modulation: str,
                       error_rate: float) -> Dict[str, float]:
    """
    Calculate raw rate and a simple error-discounted throughput proxy.

    ``effective_rate_bps = bit_rate_bps * (1 - error_rate)`` is not channel
    capacity or a coded achievable rate; it is a reporting convenience for
    comparing simulator operating points.
    
    Parameters
    ----------
    symbol_period_s : float
        Symbol period Ts [s]
    modulation : str
        Modulation scheme
    error_rate : float
        BER or SEP
        
    Returns
    -------
    dict
        Data rate metrics
    """
    Rs = 1 / symbol_period_s

    if modulation == 'MoSK':
        bits_per_symbol = 1  # Binary
    elif modulation.startswith('CSK'):
        M = int(modulation.split('-')[1]) if '-' in modulation else 2
        bits_per_symbol = np.log2(M)
    else:
        bits_per_symbol = 1
    
    Rb = Rs * bits_per_symbol

    Rb_eff = Rb * (1 - error_rate)
    
    return {
        'symbol_rate_Hz': Rs,
        'bits_per_symbol': bits_per_symbol,
        'bit_rate_bps': Rb,
        'effective_rate_bps': Rb_eff
    }


def monte_carlo_detection(
    cfg: Dict[str, Any],
    generate_signal_fn,
    n_trials: int = 1000,
    modulation: str = 'MoSK',
    symbols: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Reserved detector-level Monte Carlo extension hook.

    End-to-end Monte Carlo evaluation is implemented by
    :func:`src.pipeline.run_sequence`. This hook remains intentionally
    unimplemented until a detector-only signal-generator protocol is defined.
    
    Parameters
    ----------
    cfg : dict
        Configuration
    generate_signal_fn : callable
        Function that generates channel currents for a given symbol
    n_trials : int
        Number of Monte Carlo trials
    modulation : str
        Modulation scheme
    symbols : List[int], optional
        Sequence of transmitted symbols (generated randomly if None)
        
    Returns
    -------
    dict
        Performance metrics including error rates and confusion matrix
    """
    raise NotImplementedError(
        "Full Monte Carlo pipeline requires integration with "
        "diffusion, binding, and OECT modules"
    )
    
    
def default_params():
    """Return a compact detector example configuration."""

    return {
        'N_apt': 4e8,
        'DA': {'k_on_M_s': 5e4, 'k_off_s': 1.5, 'q_eff_e': 0.6},
        'SERO': {'k_on_M_s': 3e4, 'k_off_s': 0.9, 'q_eff_e': 0.2},
    }


__all__ = [
    'detect_mosk',
    'detect_csk_binary',
    'detect_csk_mary',
    'calculate_ml_threshold',
    'ber_mosk_analytic',
    'sep_csk_binary', 
    'sep_csk_mary',
    'calculate_snr',
    'calculate_data_rate',
    'snr_sweep',
    'monte_carlo_detection'
]
