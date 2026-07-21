"""Molecular release and diffusion models for brain extracellular space.

Public concentration functions accept molecule count, distance in metres, and
time in seconds, and return molar concentration. New release profiles should
preserve that unit contract so they can be composed with the binding models.
"""

from functools import lru_cache
from typing import Dict, Any, Tuple, Union
import numpy as np
from scipy import integrate #type: ignore
from scipy.stats import gamma as gamma_dist #type: ignore
from scipy.special import erfc, erfcx  #type: ignore

from src.constants import get_nt_params, MS_TO_S, AVOGADRO, resolve_transport_physics


_BURST_SHAPE_ALIASES = {
    "rect": "rect",
    "rectangular": "rect",
    "gamma": "gamma",
    "instant": "instant",
    "instantaneous": "instant",
    "dirac": "instant",
}

_OBSERVER_MODELS = {"point", "square_area_average"}

TRANSPORT_MODEL_VERSION = "rectangular_v3_observer"


def _resolve_burst_shape(config: Dict[str, Any]) -> str:
    """Resolve release-profile aliases to the internal model name."""

    pipeline_cfg = config.get("pipeline", {}) if isinstance(config.get("pipeline", {}), dict) else {}
    raw_shape = pipeline_cfg.get("burst_shape", config.get("burst_shape", "rect"))
    shape = str(raw_shape).strip().lower()
    if shape not in _BURST_SHAPE_ALIASES:
        allowed = ", ".join(sorted(_BURST_SHAPE_ALIASES))
        raise ValueError(f"burst_shape must be one of: {allowed}.")
    return _BURST_SHAPE_ALIASES[shape]


def _resolve_burst_parameter(config: Dict[str, Any], key: str) -> Any:
    """Read a release parameter, preferring the pipeline-scoped value."""

    pipeline_cfg = config.get("pipeline", {}) if isinstance(config.get("pipeline", {}), dict) else {}
    if key in pipeline_cfg and pipeline_cfg.get(key) is not None:
        return pipeline_cfg[key]
    return config[key]


def _resolve_observer_parameters(config: Dict[str, Any]) -> Tuple[str, float, int]:
    """Resolve the passive-observer model and square-gate quadrature settings.

    ``r`` remains the source-to-observer-center distance. For the square-area
    model it is interpreted as the axial separation from the source to the
    centered gate plane. The returned side length is in metres.
    """

    transport_cfg = config.get("transport", {})
    if transport_cfg is None:
        transport_cfg = {}
    if not isinstance(transport_cfg, dict):
        raise ValueError("transport must be a mapping when provided.")

    model = str(transport_cfg.get("observer_model", "point")).strip().lower()
    if model not in _OBSERVER_MODELS:
        allowed = ", ".join(sorted(_OBSERVER_MODELS))
        raise ValueError(f"transport.observer_model must be one of: {allowed}.")

    if model == "point":
        return model, 0.0, 1

    side_um = float(transport_cfg.get("gate_side_um", 200.0))
    if not np.isfinite(side_um) or side_um < 0.0:
        raise ValueError("transport.gate_side_um must be finite and non-negative.")

    order_raw = transport_cfg.get("observer_quadrature_order", 24)
    if isinstance(order_raw, bool):
        raise ValueError("transport.observer_quadrature_order must be an integer from 2 to 32.")
    order_float = float(order_raw)
    if not np.isfinite(order_float) or not order_float.is_integer():
        raise ValueError("transport.observer_quadrature_order must be an integer from 2 to 32.")
    order = int(order_float)
    if order < 2 or order > 32:
        raise ValueError("transport.observer_quadrature_order must be an integer from 2 to 32.")

    return model, side_um * 1e-6, order


@lru_cache(maxsize=32)
def _square_area_quadrature(gate_side_m: float, order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return squared radial offsets and normalized weights for a square gate.

    Tensor-product Gauss-Legendre nodes are mapped from ``[-1, 1]`` to the
    square. The area-normalization Jacobian leaves weights that sum to one.
    Symmetry-equivalent radii are combined to reduce the downstream broadcast.
    """

    side = float(gate_side_m)
    if side == 0.0:
        offsets = np.array([0.0], dtype=float)
        weights = np.array([1.0], dtype=float)
    else:
        nodes, weights_1d = np.polynomial.legendre.leggauss(int(order))
        offsets_1d = 0.5 * side * nodes
        offsets_2d = (
            offsets_1d[:, np.newaxis] ** 2 + offsets_1d[np.newaxis, :] ** 2
        ).ravel()
        weights_2d = (
            0.25 * weights_1d[:, np.newaxis] * weights_1d[np.newaxis, :]
        ).ravel()

        offsets, inverse = np.unique(offsets_2d, return_inverse=True)
        weights = np.bincount(inverse, weights=weights_2d, minlength=len(offsets))
        weights = weights / np.sum(weights)

    offsets.setflags(write=False)
    weights.setflags(write=False)
    return offsets, weights


def _observer_radial_distances(
    center_distance: Union[float, np.ndarray],
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return quadrature radii and normalized weights for the configured observer."""

    model, gate_side_m, order = _resolve_observer_parameters(config)
    center = np.asarray(center_distance, dtype=float)
    if model == "point" or gate_side_m == 0.0:
        return center[..., np.newaxis], np.array([1.0], dtype=float)

    radial_offsets_sq, weights = _square_area_quadrature(gate_side_m, order)
    distances = np.sqrt(center[..., np.newaxis] ** 2 + radial_offsets_sq)
    return distances, weights


def greens_function_3d(r: float, t: float, D: float, lam: float, 
                      alpha: float, k_clear: float) -> float:
    """Evaluate the restricted-space 3-D point-source Green's function.

    The result is number density per emitted molecule in ``m^-3``. Tortuosity
    enters through ``D / lam**2`` and ``k_clear`` is first-order clearance.
    """
    if t <= 0:
        return 0.0
    
    D_eff = D / (lam ** 2)
    prefactor = 1.0 / (alpha * (4 * np.pi * D_eff * t) ** 1.5)
    exp_diffusion = np.exp(-(r ** 2) / (4 * D_eff * t))
    exp_clearance = np.exp(-k_clear * t)
    
    return prefactor * exp_diffusion * exp_clearance


def greens_function_3d_vectorized(r: float, t_vec: np.ndarray, D: float, lam: float,
                                 alpha: float, k_clear: float) -> np.ndarray:
    """
    Vectorized 3D Green's function for multiple time points.
    
    Parameters
    ----------
    r : float
        Distance from source in meters
    t_vec : np.ndarray
        Array of time points in seconds
    D : float
        Free diffusion coefficient in m²/s
    lam : float
        Tortuosity factor (dimensionless)
    alpha : float
        ECS volume fraction (dimensionless)
    k_clear : float
        Clearance rate constant in s⁻¹
        
    Returns
    -------
    np.ndarray
        Concentration normalized per molecule (m⁻³) at each time point
    """
    mask = t_vec > 0
    t_pos = t_vec[mask]
    
    result = np.zeros_like(t_vec)
    
    if len(t_pos) == 0:
        return result
    
    D_eff = D / (lam ** 2)

    prefactor = 1.0 / (alpha * (4 * np.pi * D_eff * t_pos) ** 1.5)
    exp_diffusion = np.exp(-(r ** 2) / (4 * D_eff * t_pos))
    exp_clearance = np.exp(-k_clear * t_pos)
    
    result[mask] = prefactor * exp_diffusion * exp_clearance
    
    return result


def rectangular_release_rate(t: float, Nm: float, T_release: float) -> float:
    """Return a constant release rate in molecules per second during the burst."""
    if 0 <= t <= T_release:
        return Nm / T_release
    else:
        return 0.0


def gamma_release_rate(t: float, Nm: float, k: float, theta: float) -> float:
    """Return the gamma-profile release rate in molecules per second."""
    if t < 0:
        return 0.0
    # Explicit coercion preserves compatibility with unprocessed YAML scalar values.
    tau = float(t)
    shape = float(k)
    scale = float(theta)
    pdf = float(gamma_dist.pdf(tau, a=shape, scale=scale))
    Nm_val = float(Nm)
    return Nm_val * pdf


def _rectangular_release_number_density(
    Nm: Union[float, np.ndarray],
    r: Union[float, np.ndarray],
    t_age: Union[float, np.ndarray],
    D_eff: float,
    alpha: float,
    k_clear: float,
    T_rel: float,
) -> np.ndarray:
    """Analytic rectangular-release convolution of the restricted-space Green's function.

    Returns number density in molecules/m^3. Molar conversion is handled by the
    public transport helpers so batch and scalar paths use one unit convention.
    """
    Nm_b, r_b, t_b = np.broadcast_arrays(
        np.asarray(Nm, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(t_age, dtype=float),
    )
    out = np.zeros_like(t_b, dtype=float)

    D_eff = float(D_eff)
    alpha = float(alpha)
    k_clear = float(k_clear)
    T_rel = float(T_rel)

    if not np.isfinite(D_eff) or D_eff <= 0.0:
        raise ValueError("D_eff must be finite and positive.")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive.")
    if not np.isfinite(k_clear) or k_clear < 0.0:
        raise ValueError("k_clear must be finite and non-negative.")
    if not np.isfinite(T_rel) or T_rel <= 0.0:
        return out

    valid = (
        np.isfinite(Nm_b)
        & np.isfinite(r_b)
        & np.isfinite(t_b)
        & (Nm_b > 0.0)
        & (r_b > 0.0)
        & (t_b > 0.0)
    )
    if not np.any(valid):
        return out

    u1 = np.where(valid, t_b, 0.0)
    u0 = np.maximum(u1 - T_rel, 0.0)

    if k_clear <= 1e-14:
        def E(u: np.ndarray) -> np.ndarray:
            y = np.zeros_like(u, dtype=float)
            m = valid & (u > 0.0)
            if np.any(m):
                y[m] = erfc(r_b[m] / (2.0 * np.sqrt(D_eff * u[m])))
            return y

        pref = np.zeros_like(out, dtype=float)
        pref[valid] = Nm_b[valid] / (4.0 * np.pi * alpha * D_eff * r_b[valid] * T_rel)
        out[valid] = (pref * (E(u1) - E(u0)))[valid]
        return out

    k = k_clear

    def Phi(u: np.ndarray) -> np.ndarray:
        y = np.zeros_like(u, dtype=float)
        m = valid & (u > 0.0)
        if not np.any(m):
            return y
        um = u[m]
        rm = r_b[m]
        x = rm / (2.0 * np.sqrt(D_eff * um))
        z = np.sqrt(k * um)
        A = rm * np.sqrt(k / D_eff)

        # erfcx keeps the second term stable when x + z is large.
        term1 = np.exp(-A) * erfc(x - z)
        term2 = np.exp(-(x * x + z * z)) * erfcx(x + z)
        y[m] = term1 + term2
        return y

    pref = np.zeros_like(out, dtype=float)
    pref[valid] = Nm_b[valid] / (8.0 * np.pi * alpha * D_eff * r_b[valid] * T_rel)
    out[valid] = (pref * (Phi(u1) - Phi(u0)))[valid]
    return out


def finite_burst_concentration(
    Nm: float,
    r: float, 
    t_vec: np.ndarray,
    config: Dict[str, Any],
    nt_type: str
) -> np.ndarray:
    """
    Calculate concentration profile for finite-duration molecular release.

    Rectangular release uses the analytic age-domain convolution of the
    restricted-space Green's function, including first-order clearance when
    configured. ``transport.observer_model: square_area_average`` replaces the
    point sample by a passive surface average over a centered square gate while
    preserving the same molar-output and time-grid contract.
    """
    nt_params = get_nt_params(config, nt_type)
    D = nt_params['D_m2_s']
    lam = nt_params['lambda']
    
    alpha, k_clear = resolve_transport_physics(config)
    burst_shape = _resolve_burst_shape(config)
    
    D_eff = D / (lam ** 2)
    
    t_vec = np.asarray(t_vec, dtype=float)
    conc = np.zeros_like(t_vec, dtype=float)
    observer_distances, observer_weights = _observer_radial_distances(float(r), config)
    
    if burst_shape == 'rect':
        T_rel = float(_resolve_burst_parameter(config, 'T_release_ms')) * MS_TO_S
        conc_nodes = _rectangular_release_number_density(
            float(Nm),
            observer_distances[:, np.newaxis],
            t_vec[np.newaxis, :],
            D_eff,
            alpha,
            k_clear,
            T_rel,
        )
        conc = np.einsum("qt,q->t", conc_nodes, observer_weights, optimize=True)
    
    elif burst_shape == 'gamma':
        # The gamma profile has no closed-form path here; integrate the release
        # rate against the same Green's function used by the other profiles.
        k = float(_resolve_burst_parameter(config, 'gamma_shape_k'))
        theta = float(_resolve_burst_parameter(config, 'gamma_scale_theta'))
        
        def release_rate(tau):
            return gamma_release_rate(tau, Nm, k, theta)
        
        mask = t_vec > 0
        t_pos = t_vec[mask]
        
        if len(t_pos) > 0:
            sort_idx = np.argsort(t_pos)
            t_sorted = t_pos[sort_idx]
            
            results_sorted = np.zeros_like(t_sorted)

            for i, t in enumerate(t_sorted):
                def integrand(tau):
                    R_tau = release_rate(tau)
                    age = t - tau
                    if age <= 0.0:
                        return 0.0
                    prefactor = 1.0 / (alpha * (4.0 * np.pi * D_eff * age) ** 1.5)
                    green_nodes = prefactor * np.exp(
                        -(observer_distances ** 2) / (4.0 * D_eff * age) - k_clear * age
                    )
                    return R_tau * float(np.dot(observer_weights, green_nodes))
                
                try:
                    result, _ = integrate.quad(integrand, 0, t,
                                             limit=800,
                                             epsabs=1e-12, epsrel=1e-10)
                    results_sorted[i] = result
                except (integrate.IntegrationWarning, RuntimeError):
                    # Preserve a deterministic numerical fallback if adaptive
                    # quadrature cannot resolve a sharply peaked profile.
                    tau = np.linspace(0.0, t, 1500, dtype=float)
                    values = np.array([integrand(float(tau_i)) for tau_i in tau], dtype=float)
                    results_sorted[i] = np.trapezoid(values, tau)
            
            unsort_idx = np.empty_like(sort_idx)
            unsort_idx[sort_idx] = np.arange(len(sort_idx))
            conc[mask] = results_sorted[unsort_idx]
    
    elif burst_shape == 'instant':
        # An instantaneous release is Nm times the point-source response.
        mask = t_vec > 0
        t_pos = t_vec[mask]
        
        if len(t_pos) > 0:
            t_grid = t_pos[np.newaxis, :]
            r_grid = observer_distances[:, np.newaxis]
            prefactor = float(Nm) / (alpha * (4 * np.pi * D_eff * t_grid) ** 1.5)
            exponential = np.exp(-(r_grid ** 2) / (4 * D_eff * t_grid) - k_clear * t_grid)
            conc[mask] = np.einsum(
                "qt,q->t", prefactor * exponential, observer_weights, optimize=True
            )

    # 1 m^3 = 1000 L; divide number density by N_A and by 1000.
    conc_molar = conc / (AVOGADRO * 1000)
    
    return conc_molar


def finite_burst_concentration_batch(
    Nm_array: np.ndarray,
    r_array: Union[float, np.ndarray],
    t_vec: np.ndarray,
    config: Dict[str, Any],
    nt_type: str
) -> np.ndarray:
    """
    Evaluate multiple releases on a shared time grid.
    
    Parameters
    ----------
    Nm_array : np.ndarray
        Array of molecule counts for each release
    r_array : float or np.ndarray
        Distance(s) from source in meters
    t_vec : np.ndarray
        Time vector (same for all releases)
    config : dict
        Configuration dictionary
    nt_type : str
        Neurotransmitter type
        
    Returns
    -------
    np.ndarray
        Shape (len(Nm_array), len(t_vec)) concentration profiles
    """
    n_releases = len(Nm_array)
    n_times = len(t_vec)
    
    nt_params = get_nt_params(config, nt_type)
    D = nt_params['D_m2_s']
    lam = nt_params['lambda']
    alpha, k_clear = resolve_transport_physics(config)
    burst_shape = _resolve_burst_shape(config)
    
    D_eff = D / (lam ** 2)

    if np.isscalar(r_array):
        r_array_vec = np.full(n_releases, r_array, dtype=np.float64)
    else:
        r_array_vec = np.asarray(r_array, dtype=np.float64)
    
    Nm_array = np.asarray(Nm_array, dtype=float)
    t_vec = np.asarray(t_vec, dtype=float)

    conc_batch = np.zeros((n_releases, n_times))

    mask_t = t_vec > 0
    t_pos = t_vec[mask_t]
    n_pos = len(t_pos)
    
    if n_pos == 0:
        return conc_batch
    
    if burst_shape == 'rect':
        T_rel = float(_resolve_burst_parameter(config, 'T_release_ms')) * MS_TO_S
        observer_distances, observer_weights = _observer_radial_distances(r_array_vec, config)
        conc_number = _rectangular_release_number_density(
            Nm_array[:, np.newaxis, np.newaxis],
            observer_distances[:, :, np.newaxis],
            t_vec[np.newaxis, np.newaxis, :],
            D_eff,
            float(alpha),
            float(k_clear),
            T_rel,
        )
        conc_batch = np.einsum(
            "rqt,q->rt", conc_number, observer_weights, optimize=True
        ) / (AVOGADRO * 1000)
    
    else:
        # Non-rectangular profiles reuse the scalar reference implementation.
        for i in range(n_releases):
            conc_batch[i, :] = finite_burst_concentration(
                Nm_array[i], r_array_vec[i].item(), t_vec, config, nt_type
            )

    return conc_batch


def finite_burst_concentration_batch_time(
    Nm_array: np.ndarray,
    r: float,
    t_vec_base: np.ndarray,
    time_offsets: np.ndarray,
    config: Dict[str, Any],
    nt_type: str
) -> np.ndarray:
    """Evaluate releases of different ages on a common local time grid.

    ``time_offsets[i]`` is added to ``t_vec_base`` to obtain the age of release
    ``i``. The returned shape is ``(n_releases, n_times)`` in molar units.
    Rectangular releases use a broadcast analytical path; other profiles reuse
    :func:`finite_burst_concentration`.
    """
    n_releases = len(Nm_array)
    n_times = len(t_vec_base)
    
    nt_params = get_nt_params(config, nt_type)
    D = nt_params['D_m2_s']
    lam = nt_params['lambda']
    alpha, k_clear = resolve_transport_physics(config)
    burst_shape = _resolve_burst_shape(config)
    
    D_eff = D / (lam ** 2)
    
    Nm_array = np.asarray(Nm_array, dtype=float)
    t_vec_base = np.asarray(t_vec_base, dtype=float)
    time_offsets = np.asarray(time_offsets, dtype=float)

    # Keep the batch in number-density units until a single conversion below.
    conc_batch = np.zeros((n_releases, n_times))
    
    if burst_shape == 'rect':
        T_rel = float(_resolve_burst_parameter(config, 'T_release_ms')) * MS_TO_S
        
        t_vec_all = t_vec_base[np.newaxis, :] + time_offsets[:, np.newaxis]
        observer_distances, observer_weights = _observer_radial_distances(float(r), config)
        conc_nodes = _rectangular_release_number_density(
            Nm_array[:, np.newaxis, np.newaxis],
            observer_distances[np.newaxis, :, np.newaxis],
            t_vec_all[:, np.newaxis, :],
            D_eff,
            float(alpha),
            float(k_clear),
            T_rel,
        )
        conc_batch = np.einsum(
            "rqt,q->rt", conc_nodes, observer_weights, optimize=True
        )
        
    else:
        for i in range(n_releases):
            if Nm_array[i] > 0:
                t_vec = t_vec_base + time_offsets[i]
                conc_result = finite_burst_concentration(
                    Nm_array[i], r, t_vec, config, nt_type
                )
                conc_batch[i, :] = conc_result * (AVOGADRO * 1000)

    return conc_batch / (AVOGADRO * 1000)


def burst_profile(*a, **k):
    """Compatibility alias for :func:`finite_burst_concentration`."""
    return finite_burst_concentration(*a, **k)


__all__ = [
    "greens_function_3d",
    "greens_function_3d_vectorized",
    "rectangular_release_rate",
    "gamma_release_rate",
    "finite_burst_concentration",
    "finite_burst_concentration_batch",
    "finite_burst_concentration_batch_time",
    "burst_profile",
    "TRANSPORT_MODEL_VERSION",
]
