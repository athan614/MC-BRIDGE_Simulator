"""Aptamer binding kinetics at the molecular-channel/OECT boundary.

Concentration inputs are molar. The stochastic and mean-field paths share the
same site-count, kinetic-rate, and Damkohler conventions so receiver models can
be exchanged without changing the transport layer.
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from scipy.integrate import odeint  #type: ignore
from src.constants import get_nt_params, ELEMENTARY_CHARGE
from src.mc_receiver.config_utils import deterministic_mode_enabled


MAX_BINDING_SITE_COUNT = 9_007_199_254_740_991  # 2**53 - 1; exact in deterministic float path.
MAX_INT32_SITE_COUNT = int(np.iinfo(np.int32).max)


def _coerce_site_count(value: Any, name: str) -> int:
    try:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            count = int(value)
        elif isinstance(value, str):
            text = value.replace("_", "").strip()
            if text.lstrip("+-").isdigit():
                count = int(text, 10)
            else:
                number = float(text)
                if not np.isfinite(number) or not float(number).is_integer():
                    raise ValueError
                count = int(number)
        else:
            number = float(value)
            if not np.isfinite(number) or not float(number).is_integer():
                raise ValueError
            count = int(number)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative integer") from exc
    if count < 0:
        raise ValueError(f"{name} must be a finite non-negative integer")
    if count > MAX_BINDING_SITE_COUNT:
        raise ValueError(f"{name} exceeds the maximum supported exact int64 site count")
    return count


def _binding_count_dtype(N_apt: int) -> np.dtype:
    return np.dtype(np.int64 if N_apt > MAX_INT32_SITE_COUNT else np.int32)


def _resolve_site_count(cfg: Dict[str, Any], nt: str) -> int:
    binding_cfg = cfg.get('binding', {}) if isinstance(cfg.get('binding', {}), dict) else {}
    nt_key = str(nt).strip().upper()
    channel_keys = {
        'DA': ('N_sites_da', 'N_sites_DA'),
        'SERO': ('N_sites_sero', 'N_sites_SERO', 'N_sites_5ht', 'N_sites_5HT'),
        '5HT': ('N_sites_sero', 'N_sites_SERO', 'N_sites_5ht', 'N_sites_5HT'),
        'CTRL': ('N_sites_ctrl', 'N_sites_CTRL'),
        'CONTROL': ('N_sites_ctrl', 'N_sites_CTRL'),
    }
    for key in channel_keys.get(nt_key, ()):
        if key in binding_cfg and binding_cfg.get(key) is not None:
            return _coerce_site_count(binding_cfg[key], f"binding.{key}")
    if nt_key not in {'CTRL', 'CONTROL'} and binding_cfg.get('N_sites') is not None:
        return _coerce_site_count(binding_cfg['N_sites'], 'binding.N_sites')
    return _coerce_site_count(cfg['N_apt'], 'N_apt')


def _binding_mode(cfg: Dict[str, Any]) -> str:
    binding_cfg = cfg.get('binding', {}) if isinstance(cfg.get('binding', {}), dict) else {}
    mode = str(binding_cfg.get('mode', 'reversible')).strip().lower()
    if mode not in {'reversible', 'irreversible_capture'}:
        raise ValueError(
            "binding.mode must be 'reversible' or 'irreversible_capture'"
        )
    return mode


def _validate_binding_rates(nt: str, cfg: Dict[str, Any], k_on: float, k_off: float, N_apt: int) -> None:
    if not np.isfinite(k_on):
        raise ValueError(f"{nt} k_on_M_s must be finite")
    if not np.isfinite(k_off):
        raise ValueError(f"{nt} k_off_s must be finite")

    mode = _binding_mode(cfg)
    nt_key = str(nt).strip().upper()
    if N_apt <= 0 or nt_key in {'CTRL', 'CONTROL'}:
        return
    if k_on <= 0:
        raise ValueError(f"{nt} k_on_M_s must be positive for receptor binding")
    if mode == 'irreversible_capture':
        if k_off != 0.0:
            raise ValueError(
                f"{nt} irreversible_capture requires k_off_s equal to zero"
            )
    elif k_off <= 0:
        raise ValueError(
            f"{nt} k_off_s must be positive for reversible OECT receptor binding; "
            "set binding.mode='irreversible_capture' for an explicit consuming receiver model."
        )


def _coerce_initial_bound(initial_bound: Optional[float], N_apt: int) -> Optional[float]:
    if initial_bound is None:
        return None
    try:
        value = float(initial_bound)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("initial_bound must be a finite numeric value or None") from exc
    if not np.isfinite(value):
        raise ValueError("initial_bound must be a finite numeric value or None")
    return float(np.clip(value, 0.0, float(N_apt)))


def _sanitize_concentration_trace(conc_time: np.ndarray) -> np.ndarray:
    """Validate molar concentrations and clip only roundoff-scale undershoot."""
    try:
        concentration = np.asarray(conc_time, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("concentration trace must contain finite numeric values") from exc
    if concentration.ndim != 1:
        raise ValueError("concentration trace must be one-dimensional")
    if concentration.size == 0:
        raise ValueError("concentration trace must not be empty")
    if np.any(~np.isfinite(concentration)):
        raise ValueError("concentration trace must contain finite numeric values")

    # Concentrations are expressed in mol/L. Sixty-four machine epsilons at a
    # 1 M reference scale admit interpolation roundoff (about 1.42e-14 M) but
    # reject negative values large enough to carry physical significance here.
    scale_M = max(1.0, float(np.max(np.abs(concentration))))
    tolerance_M = 64.0 * np.finfo(float).eps * scale_M
    minimum_M = float(np.min(concentration))
    if minimum_M < -tolerance_M:
        raise ValueError(
            "concentration values must be non-negative; "
            f"minimum {minimum_M:.6g} M exceeds the numerical tolerance "
            f"{tolerance_M:.6g} M"
        )
    if minimum_M < 0.0:
        concentration = concentration.copy()
        concentration[concentration < 0.0] = 0.0
    return concentration


def _initial_bound_count(
    conc0: float,
    *,
    k_on_eff: float,
    k_off: float,
    N_apt: int,
    initial_bound: Optional[float],
) -> float:
    explicit_bound = _coerce_initial_bound(initial_bound, N_apt)
    if explicit_bound is not None:
        return explicit_bound
    if conc0 > 0 and k_on_eff > 0 and k_off > 0:
        theta_init = k_on_eff * conc0 / (k_on_eff * conc0 + k_off)
        return float(N_apt) * float(theta_init)
    return 0.0


def calculate_effective_on_rate(k_on: float, damkohler: float) -> float:
    """Apply the configured Damkohler correction to the association rate."""
    try:
        k_on_value = float(k_on)
        damkohler_value = float(damkohler)
    except (TypeError, ValueError) as exc:
        raise ValueError("k_on and damkohler must be finite numbers") from exc
    if not np.isfinite(k_on_value) or k_on_value < 0.0:
        raise ValueError("k_on must be finite and non-negative")
    if not np.isfinite(damkohler_value) or damkohler_value < 0.0:
        raise ValueError("damkohler must be finite and non-negative")
    return k_on_value / (1.0 + damkohler_value)


def _two_state_transition_probabilities(
    association_rate_s: np.ndarray | float,
    dissociation_rate_s: float,
    dt_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact binding-state transition probabilities for one time step.

    Concentration is treated as constant over the sampled interval. The two
    returned probabilities include all possible state changes within that
    interval: unbound-to-bound and bound-to-unbound, respectively. This exact
    two-state continuous-time Markov-chain transition preserves the Langmuir
    equilibrium for any finite time step.
    """
    association_rate = np.asarray(association_rate_s, dtype=float)
    dissociation_rate = float(dissociation_rate_s)
    dt = float(dt_s)

    if np.any(~np.isfinite(association_rate)):
        raise ValueError("association rates must be finite")
    if not np.isfinite(dissociation_rate) or dissociation_rate < 0.0:
        raise ValueError("dissociation rate must be finite and non-negative")
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("binding time step must be finite and non-negative")

    # Small negative concentrations can arise from numerical interpolation.
    # They carry no association hazard at the receiver boundary.
    association_rate = np.maximum(association_rate, 0.0)
    rate_sum = association_rate + dissociation_rate
    transition_mass = -np.expm1(-rate_sum * dt)

    association_fraction = np.divide(
        association_rate,
        rate_sum,
        out=np.zeros_like(rate_sum, dtype=float),
        where=rate_sum > 0.0,
    )
    dissociation_fraction = np.divide(
        dissociation_rate,
        rate_sum,
        out=np.zeros_like(rate_sum, dtype=float),
        where=rate_sum > 0.0,
    )
    p_on = np.clip(association_fraction * transition_mass, 0.0, 1.0)
    p_off = np.clip(dissociation_fraction * transition_mass, 0.0, 1.0)
    return p_on, p_off


def bernoulli_binding(
    conc_time: np.ndarray,
    nt: str,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
    initial_bound: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate stochastic aptamer occupancy over a molar concentration trace.

    ``initial_bound`` supports state carry-over between symbol intervals. In
    deterministic mode the same interface returns the mean-field trajectory
    and a zero AC binding-noise component.
    """
    conc_time = _sanitize_concentration_trace(conc_time)

    nt_params = get_nt_params(cfg, nt)
    k_on = nt_params['k_on_M_s']
    k_off = nt_params['k_off_s']
    q_eff = nt_params['q_eff_e']
    damkohler = nt_params.get('damkohler', 0.0)
    
    N_apt = _resolve_site_count(cfg, nt)
    _validate_binding_rates(nt, cfg, float(k_on), float(k_off), N_apt)
    
    # Float coercion preserves compatibility with unprocessed YAML scalars.
    oect_cfg = cfg.get('oect', {})
    gm = float(oect_cfg.get('gm_S', cfg['oect']['gm_S']))
    C_tot = float(oect_cfg.get('C_tot_F', cfg['oect']['C_tot_F']))
    dt = float(cfg['sim']['dt_s'])
    
    if deterministic_mode_enabled(cfg):
        mean_bound = mean_binding(conc_time, nt, cfg, initial_bound=initial_bound)
        bound_sites_t = np.clip(mean_bound, 0.0, float(N_apt)).astype(float, copy=False)
        ibind_noise_t = gm * q_eff * ELEMENTARY_CHARGE * bound_sites_t / C_tot
        ibind_ac_t = np.zeros_like(ibind_noise_t)
        return bound_sites_t, ibind_noise_t, ibind_ac_t
    
    k_on_eff = calculate_effective_on_rate(k_on, damkohler)

    n_steps = len(conc_time)
    count_dtype = _binding_count_dtype(N_apt)
    bound_sites_t = np.zeros(n_steps, dtype=count_dtype)

    # Explicit state takes precedence; otherwise initialize at equilibrium when
    # a reversible receiver begins at nonzero concentration.
    explicit_bound = _coerce_initial_bound(initial_bound, N_apt)
    if explicit_bound is not None:
        bound_sites_t[0] = int(explicit_bound)
    elif conc_time[0] > 0 and k_off > 0:
        theta_init = k_on_eff * conc_time[0] / (k_on_eff * conc_time[0] + k_off)
        bound_sites_t[0] = rng.binomial(N_apt, theta_init)
    
    association_rate_all = k_on_eff * np.asarray(conc_time, dtype=float)
    p_on_all, p_off_all = _two_state_transition_probabilities(
        association_rate_all,
        float(k_off),
        dt,
    )
    
    for i in range(1, n_steps):
        N_bound = int(bound_sites_t[i-1])
        N_free = N_apt - N_bound
        
        p_on = float(p_on_all[i])
        p_off = float(p_off_all[i])
        association_hazard = max(float(association_rate_all[i]) * dt, 0.0)

        new_bindings = 0
        new_unbindings = 0
        
        if N_free > 0 and p_on > 0.0:
            # Preserve the established random-stream pathway while applying
            # the same exact transition probability in either draw method.
            if association_hazard > 0.1 or N_free > 1000:
                new_bindings = rng.binomial(N_free, p_on)
            else:
                randoms = rng.random(N_free)
                new_bindings = np.sum(randoms < p_on)
        
        if N_bound > 0 and p_off > 0.0:
            if N_bound > 1000:
                new_unbindings = rng.binomial(N_bound, p_off)
            else:
                randoms = rng.random(N_bound)
                new_unbindings = np.sum(randoms < p_off)
        
        bound_sites_t[i] = N_bound + new_bindings - new_unbindings
        bound_sites_t[i] = np.clip(bound_sites_t[i], 0, N_apt)

    if np.any(bound_sites_t > 0.9 * N_apt):
        max_occupancy = np.max(bound_sites_t) / N_apt
        print(f"Warning: Aptamer saturation detected! Max occupancy: {max_occupancy:.2%}")
    
    # q_eff carries the accumulation/depletion sign into the OECT current.
    ibind_noise_t = gm * q_eff * ELEMENTARY_CHARGE * bound_sites_t / C_tot
    
    ibind_ac_t = ibind_noise_t - np.mean(ibind_noise_t)
    
    return bound_sites_t, ibind_noise_t, ibind_ac_t


def bernoulli_binding_batch(
    conc_batch: np.ndarray,
    nt: str,
    cfg: Dict[str, Any],
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate independent concentration profiles through the same binding model.
    
    Parameters
    ----------
    conc_batch : np.ndarray
        Shape (n_batch, n_time) concentration profiles
    nt : str
        Neurotransmitter type
    cfg : dict
        Configuration
    rng : np.random.Generator
        Random generator
        
    Returns
    -------
    tuple of np.ndarray
        Each with shape (n_batch, n_time)
    """
    n_batch, n_time = conc_batch.shape
    
    count_dtype = float if deterministic_mode_enabled(cfg) else _binding_count_dtype(_resolve_site_count(cfg, nt))
    bound_sites_batch = np.zeros((n_batch, n_time), dtype=count_dtype)
    ibind_noise_batch = np.zeros((n_batch, n_time))
    ibind_ac_batch = np.zeros((n_batch, n_time))
    
    for i in range(n_batch):
        bound, i_noise, i_ac = bernoulli_binding(conc_batch[i], nt, cfg, rng)
        bound_sites_batch[i] = bound
        ibind_noise_batch[i] = i_noise
        ibind_ac_batch[i] = i_ac
    
    return bound_sites_batch, ibind_noise_batch, ibind_ac_batch


def mean_binding(
    conc_time: np.ndarray,
    nt: str,
    cfg: Dict[str, Any],
    initial_bound: Optional[float] = None
) -> np.ndarray:
    """Solve the deterministic Langmuir occupancy equation on the input grid.

    The concentration trace is linearly interpolated for the adaptive ODE
    solver. Returned values are expected occupied-site counts, not integers.
    """
    conc_time = _sanitize_concentration_trace(conc_time)

    nt_params = get_nt_params(cfg, nt)
    k_on = nt_params['k_on_M_s']
    k_off = nt_params['k_off_s']
    damkohler = nt_params.get('damkohler', 0.0)
    
    N_apt = _resolve_site_count(cfg, nt)
    _validate_binding_rates(nt, cfg, float(k_on), float(k_off), N_apt)
    
    k_on_eff = calculate_effective_on_rate(k_on, damkohler)

    dt = float(cfg['sim']['dt_s'])
    n_steps = len(conc_time)
    t_vec = np.arange(n_steps) * dt
    
    # Keep the continuous-time solver coupled to the sampled concentration grid.
    from scipy.interpolate import interp1d  #type: ignore
    conc_interp = interp1d(t_vec, conc_time, kind='linear', 
                          bounds_error=False, fill_value=conc_time[-1])
    
    def binding_ode(N_b, t):
        C_t = conc_interp(t)
        dN_dt = k_on_eff * C_t * (N_apt - N_b) - k_off * N_b
        dN_dt = np.clip(dN_dt, -N_apt / dt, N_apt / dt)
        return dN_dt
    
    N_b0 = _initial_bound_count(
        float(conc_time[0]),
        k_on_eff=k_on_eff,
        k_off=float(k_off),
        N_apt=N_apt,
        initial_bound=initial_bound,
    )
    
    N_b_mean = odeint(binding_ode, N_b0, t_vec, 
                     rtol=1e-6, atol=1e-9, hmax=dt*10)
    
    return N_b_mean.flatten()


def binding_noise_psd(
    nt: str,
    cfg: Dict[str, Any],
    f_vec: np.ndarray,
    C_eq: float = 10e-9
) -> np.ndarray:
    """Return the one-sided Lorentzian binding-current PSD in ``A^2/Hz``."""

    nt_params = get_nt_params(cfg, nt)
    k_on = nt_params['k_on_M_s']
    k_off = nt_params['k_off_s']
    q_eff = nt_params['q_eff_e']
    damkohler = nt_params.get('damkohler', 0.0)
    
    N_apt = _resolve_site_count(cfg, nt)
    _validate_binding_rates(nt, cfg, float(k_on), float(k_off), N_apt)
    
    oect_cfg = cfg.get('oect', {})
    gm = float(oect_cfg.get('gm_S', cfg['oect']['gm_S']))
    C_tot = float(oect_cfg.get('C_tot_F', cfg['oect']['C_tot_F']))
    
    k_on_eff = calculate_effective_on_rate(k_on, damkohler)
    
    rate_sum = k_on_eff * C_eq + k_off
    if rate_sum <= 0:
        return np.zeros_like(f_vec, dtype=float)
    if k_off <= 0 and N_apt > 0:
        raise ValueError("Binding PSD requires reversible binding with k_off_s > 0.")

    theta_inf = k_on_eff * C_eq / rate_sum
    tau_B = 1 / rate_sum
    var_NB = N_apt * theta_inf * (1 - theta_inf)

    prefactor = 4 * (q_eff * ELEMENTARY_CHARGE * gm / C_tot)**2 * var_NB * tau_B
    
    S_I_NB = prefactor / (1 + (2 * np.pi * f_vec * tau_B)**2)
    
    return S_I_NB


def calculate_equilibrium_metrics(
    C_eq: float,
    nt: str,
    cfg: Dict[str, Any]
) -> Dict[str, float]:
    """Calculate reversible-binding equilibrium metrics at concentration ``C_eq``."""

    nt_params = get_nt_params(cfg, nt)
    k_on = nt_params['k_on_M_s']
    k_off = nt_params['k_off_s']
    q_eff = nt_params['q_eff_e']
    damkohler = nt_params.get('damkohler', 0.0)
    
    N_apt = _resolve_site_count(cfg, nt)
    _validate_binding_rates(nt, cfg, float(k_on), float(k_off), N_apt)
    
    oect_cfg = cfg.get('oect', {})
    gm = float(oect_cfg.get('gm_S', cfg['oect']['gm_S']))
    C_tot = float(oect_cfg.get('C_tot_F', cfg['oect']['C_tot_F']))
    
    k_on_eff = calculate_effective_on_rate(k_on, damkohler)
    
    rate_sum = k_on_eff * C_eq + k_off
    if rate_sum <= 0:
        theta_inf = 0.0
        tau_B = float('inf')
    elif k_off <= 0 and N_apt > 0:
        raise ValueError("Equilibrium metrics require reversible binding with k_off_s > 0.")
    else:
        theta_inf = k_on_eff * C_eq / rate_sum
        tau_B = 1 / rate_sum
    
    mean_bound = N_apt * theta_inf
    variance = N_apt * theta_inf * (1 - theta_inf)
    
    # Current standard deviation is a magnitude, independent of q_eff sign.
    std_current = abs(gm * q_eff * ELEMENTARY_CHARGE / C_tot) * np.sqrt(variance)
    
    return {
        'theta_inf': theta_inf,
        'mean_bound': mean_bound,
        'variance': variance,
        'tau_B': tau_B,
        'std_current': std_current
    }


def calculate_equilibrium_metrics_batch(
    C_eq_array: np.ndarray,
    nt: str,
    cfg: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """
    Calculate equilibrium metrics for multiple concentrations.
    
    Parameters
    ----------
    C_eq_array : np.ndarray
        Array of equilibrium concentrations [M]
    nt : str
        Neurotransmitter type
    cfg : dict
        Configuration
        
    Returns
    -------
    dict
        Dictionary with arrays for each metric
    """
    nt_params = get_nt_params(cfg, nt)
    k_on = nt_params['k_on_M_s']
    k_off = nt_params['k_off_s']
    q_eff = nt_params['q_eff_e']
    damkohler = nt_params.get('damkohler', 0.0)
    
    N_apt = _resolve_site_count(cfg, nt)
    _validate_binding_rates(nt, cfg, float(k_on), float(k_off), N_apt)
    
    gm = cfg['oect']['gm_S']
    C_tot = cfg['oect']['C_tot_F']
    
    k_on_eff = calculate_effective_on_rate(k_on, damkohler)

    rate_sum = k_on_eff * C_eq_array + k_off
    if np.any(rate_sum <= 0):
        theta_inf = np.zeros_like(C_eq_array, dtype=float)
        tau_B = np.full_like(C_eq_array, np.inf, dtype=float)
    elif k_off <= 0 and N_apt > 0:
        raise ValueError("Equilibrium metrics require reversible binding with k_off_s > 0.")
    else:
        theta_inf = k_on_eff * C_eq_array / rate_sum
        tau_B = 1 / rate_sum
    mean_bound = N_apt * theta_inf
    variance = N_apt * theta_inf * (1 - theta_inf)
    std_current = abs(gm * q_eff * ELEMENTARY_CHARGE / C_tot) * np.sqrt(variance)
    
    return {
        'theta_inf': theta_inf,
        'mean_bound': mean_bound,
        'variance': variance,
        'tau_B': tau_B,
        'std_current': std_current
    }


def default_params():
    """Return a compact binding-parameter example for direct API use."""
    return {
        'N_apt': 4e8,
        'DA': {'k_on_M_s': 5e4, 'k_off_s': 1.5, 'q_eff_e': 0.6},
        'SERO': {'k_on_M_s': 3e4, 'k_off_s': 0.9, 'q_eff_e': 0.2},
    }
