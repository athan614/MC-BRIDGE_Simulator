"""Molecular release and diffusion models for brain extracellular space.

Public concentration functions accept molecule count, distance in metres, and
time in seconds, and return molar concentration. New release profiles should
preserve that unit contract so they can be composed with the binding models.
"""

import hashlib
from collections import OrderedDict
from functools import lru_cache
from typing import Dict, Any, Tuple, Union
import numpy as np
from scipy.stats import gamma as gamma_dist #type: ignore
from scipy.special import erfc, erfcx, gammaln  #type: ignore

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
_BOUNDARY_MODELS = {"free_space", "reflecting_plane"}

TRANSPORT_MODEL_VERSION = "rectangular_v3_observer"

# Release mass of the gamma profile beyond the upper integration limit.
_GAMMA_RELEASE_TAIL_MASS = 1e-16

# Gauss-Kronrod 21-point rule on [-1, 1] (QUADPACK's QK21). The nodes with odd
# index are those of the embedded 10-point Gauss rule, whose difference from
# the 21-point value is the error estimate.
_GK21_NODES = np.array([
    0.995657163025808080735527280689003, 0.973906528517171720077964012084452,
    0.930157491355708226001207180059508, 0.865063366688984510732096688423493,
    0.780817726586416897063717578345042, 0.679409568299024406234327365114874,
    0.562757134668604683339000099272694, 0.433395394129247190799265943165784,
    0.294392862701460198131126603103866, 0.148874338981631210884826001129720,
    0.0,
    -0.148874338981631210884826001129720, -0.294392862701460198131126603103866,
    -0.433395394129247190799265943165784, -0.562757134668604683339000099272694,
    -0.679409568299024406234327365114874, -0.780817726586416897063717578345042,
    -0.865063366688984510732096688423493, -0.930157491355708226001207180059508,
    -0.973906528517171720077964012084452, -0.995657163025808080735527280689003,
])
_GK21_WEIGHTS = np.array([
    0.011694638867371874278064396062192, 0.032558162307964727478818972459390,
    0.054755896574351996031381300244580, 0.075039674810919952767043140916190,
    0.093125454583697605535065465083366, 0.109387158802297641899210590325805,
    0.123491976262065851077958109831074, 0.134709217311473325928054001771707,
    0.142775938577060080797094273138717, 0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
    0.147739104901338491374841515972068, 0.142775938577060080797094273138717,
    0.134709217311473325928054001771707, 0.123491976262065851077958109831074,
    0.109387158802297641899210590325805, 0.093125454583697605535065465083366,
    0.075039674810919952767043140916190, 0.054755896574351996031381300244580,
    0.032558162307964727478818972459390, 0.011694638867371874278064396062192,
])
_G10_WEIGHTS = np.zeros(21)
_G10_WEIGHTS[1::2] = [
    0.066671344308688137593568809893332, 0.149451349150580593145776339657697,
    0.219086362515982043995534934228163, 0.269266719309996355091226921569469,
    0.295524224714752870173892994651338, 0.295524224714752870173892994651338,
    0.269266719309996355091226921569469, 0.219086362515982043995534934228163,
    0.149451349150580593145776339657697, 0.066671344308688137593568809893332,
]
for _rule in (_GK21_NODES, _GK21_WEIGHTS, _G10_WEIGHTS):
    _rule.setflags(write=False)
del _rule

# Panels of the gamma-release integral. On the release side they are graded
# towards the release onset by this ratio over this many levels below theta;
# on the age side they double from this fraction of r_min^2 / (4 D_eff).
_GAMMA_ONSET_RATIO = 0.25
_GAMMA_ONSET_LEVELS = 15
_GAMMA_AGE_GRADING_START = 1.0 / 64.0
# A gamma-release value is refused when its estimated error exceeds this
# fraction of the value and this fraction of the peak point-source response.
_GAMMA_ERROR_RTOL = 1e-8
_GAMMA_ERROR_ATOL_OF_PEAK = 1e-13
# Unit-release responses are reused across calls up to this many bytes per
# process (the inter-symbol interference ages repeat from symbol to symbol).
_GAMMA_CACHE_MAX_BYTES = 32 * 1024 * 1024
_GAMMA_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_GAMMA_CACHE_BYTES = [0]


def _clear_gamma_release_cache() -> None:
    """Forget the reused gamma-release responses of this process."""

    _GAMMA_CACHE.clear()
    _GAMMA_CACHE_BYTES[0] = 0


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


def resolve_transport_boundary(config: Dict[str, Any]) -> str:
    """Resolve ``transport.boundary``: ``free_space`` or ``reflecting_plane``."""

    transport_cfg = config.get("transport", {})
    if transport_cfg is None:
        transport_cfg = {}
    if not isinstance(transport_cfg, dict):
        raise ValueError("transport must be a mapping when provided.")

    raw = transport_cfg.get("boundary", "free_space")
    if raw is None:
        return "free_space"
    model = str(raw).strip().lower()
    if model not in _BOUNDARY_MODELS:
        allowed = ", ".join(sorted(_BOUNDARY_MODELS))
        raise ValueError(f"transport.boundary must be one of: {allowed}.")
    return model


def _boundary_image_multiplicity(config: Dict[str, Any]) -> float:
    """Return the number of equidistant sources seen by a gate-plane observer.

    ``reflecting_plane`` places an impermeable plane coincident with the gate
    plane. By the method of images the no-flux condition is met by mirroring
    the source through that plane. Every observer node lies in the plane, so
    the image is exactly as far from each node as the real source and the
    concentration is twice the free-space value at all times.
    """

    return 2.0 if resolve_transport_boundary(config) == "reflecting_plane" else 1.0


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
    """Return quadrature radii and weights for the configured observer.

    The weights sum to one in free space. With ``transport.boundary:
    reflecting_plane`` they carry the image-source multiplicity and sum to
    two. Every transport evaluation obtains its weights here, so the boundary
    factor is applied exactly once on each path.
    """

    model, gate_side_m, order = _resolve_observer_parameters(config)
    image_multiplicity = _boundary_image_multiplicity(config)
    center = np.asarray(center_distance, dtype=float)
    if model == "point" or gate_side_m == 0.0:
        distances = center[..., np.newaxis]
        weights = np.array([1.0], dtype=float)
    else:
        radial_offsets_sq, weights = _square_area_quadrature(gate_side_m, order)
        distances = np.sqrt(center[..., np.newaxis] ** 2 + radial_offsets_sq)
    if image_multiplicity != 1.0:
        weights = weights * image_multiplicity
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


def _gamma_release_panel_edges(
    ages: np.ndarray,
    release_breaks: np.ndarray,
    age_breaks: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Return the sorted panel edges in release time for each age (one row per age).

    Each row runs from 0 to ``upper``. Break points outside that range are
    clipped to its ends and give panels of zero width.
    """

    candidates = np.concatenate(
        [
            np.broadcast_to(release_breaks, (ages.size, release_breaks.size)),
            ages[:, np.newaxis] - age_breaks[np.newaxis, :],
        ],
        axis=1,
    )
    candidates = np.clip(candidates, 0.0, upper[:, np.newaxis])
    candidates.sort(axis=1)
    return np.concatenate(
        [np.zeros((ages.size, 1)), candidates, upper[:, np.newaxis]], axis=1
    )


def _gamma_release_integrals(
    ages: np.ndarray,
    D_eff: float,
    alpha: float,
    k_clear: float,
    k: float,
    theta: float,
    distances: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the gamma release against the Green's function at positive ages.

    Returns the number density per released molecule (m^-3) and an error
    estimate for every age. The release time runs over [0, min(age, end of the
    release support)]. Panels are graded towards the release onset (where the
    density behaves as tau^(k-1)) and towards the age of the observation (where
    the Green's function vanishes); every panel uses the Gauss-Kronrod 21-point
    rule. On the first panel [0, b] the substitution tau = b s^(1/k) removes
    the onset singularity for every shape k. The value at an age does not depend
    on the other ages in the call.
    """

    tau_support = float(gamma_dist.isf(_GAMMA_RELEASE_TAIL_MASS, a=k, scale=theta))
    r_min = float(np.min(distances))
    if not (np.isfinite(tau_support) and tau_support > 0.0 and np.isfinite(r_min) and r_min > 0.0):
        nan = np.full(ages.shape, np.nan)
        return nan, nan

    onset = theta * _GAMMA_ONSET_RATIO ** np.arange(1, _GAMMA_ONSET_LEVELS + 1)
    body = theta * np.concatenate(
        [[1.0, 2.0, 3.0, 4.0], 4.0 * np.arange(2.0, np.ceil(tau_support / (4.0 * theta)) + 1.0)]
    )
    shape_points = theta * np.array([max(k - 1.0, 0.0), k])
    release_breaks = np.concatenate([onset, body, shape_points])
    release_breaks = np.unique(release_breaks[(release_breaks > 0.0) & (release_breaks < tau_support)])

    age_start = _GAMMA_AGE_GRADING_START * r_min * r_min / (4.0 * D_eff)
    n_age = int(np.ceil(np.log2(max(float(np.max(ages)), age_start) / age_start))) + 1
    age_breaks = age_start * 2.0 ** np.arange(n_age + 1)

    log_norm = float(gammaln(k) + k * np.log(theta))
    log_norm_onset = float(gammaln(k + 1.0))
    onset_nodes = (0.5 * (_GK21_NODES + 1.0)) ** (1.0 / k)
    sq_dist = np.asarray(distances, dtype=float).ravel() ** 2
    obs_weights = np.asarray(weights, dtype=float).ravel()

    values = np.zeros(ages.shape)
    errors = np.zeros(ages.shape)
    n_columns = release_breaks.size + age_breaks.size + 1
    chunk = max(1, 200_000 // (n_columns * 21))
    for start in range(0, ages.size, chunk):
        t = ages[start:start + chunk]
        upper = np.minimum(t, tau_support)
        edges = _gamma_release_panel_edges(t, release_breaks, age_breaks, upper)
        widths = np.diff(edges, axis=1)
        rows, cols = np.nonzero(widths > 0.0)
        left = edges[rows, cols]
        width = widths[rows, cols]
        first = left == 0.0

        half = 0.5 * width
        tau = (left + half)[:, np.newaxis] + half[:, np.newaxis] * _GK21_NODES
        tau[first] = width[first][:, np.newaxis] * onset_nodes
        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            # Release density times the panel Jacobian. The first panel carries
            # the exact factor F(b) ~ (b/theta)^k / Gamma(k+1) of its substitution.
            release = np.exp((k - 1.0) * np.log(tau) - tau / theta - log_norm) * half[:, np.newaxis]
            release[first] = 0.5 * np.exp(
                k * np.log(width[first] / theta) - log_norm_onset
            )[:, np.newaxis] * np.exp(-tau[first] / theta)

            age = t[rows][:, np.newaxis] - tau
            positive = age > 0.0
            safe_age = np.where(positive, age, 1.0)
            inv_4Da = 1.0 / (4.0 * D_eff * safe_age)
            green = np.zeros_like(safe_age)
            for r_sq, w_q in zip(sq_dist, obs_weights):
                green += w_q * np.exp(-r_sq * inv_4Da)
            green *= np.exp(-k_clear * safe_age) / (alpha * (4.0 * np.pi * D_eff * safe_age) ** 1.5)
            integrand = np.where(positive, release * green, 0.0)

        kronrod = np.zeros(rows.size)
        gauss = np.zeros(rows.size)
        for node in range(_GK21_NODES.size):
            kronrod += _GK21_WEIGHTS[node] * integrand[:, node]
            gauss += _G10_WEIGHTS[node] * integrand[:, node]
        values[start:start + chunk] = np.bincount(rows, weights=kronrod, minlength=t.size)
        errors[start:start + chunk] = np.bincount(rows, weights=np.abs(kronrod - gauss), minlength=t.size)
    return values, errors


def _point_source_peak(D_eff: float, alpha: float, distances: np.ndarray, weights: np.ndarray) -> float:
    """Upper bound of the observed point-source response per molecule (m^-3)."""

    sq_dist = np.asarray(distances, dtype=float).ravel() ** 2
    t_peak = sq_dist / (6.0 * D_eff)
    with np.errstate(divide="ignore"):
        peaks = np.exp(-1.5) / (alpha * (4.0 * np.pi * D_eff * t_peak) ** 1.5)
    return float(np.sum(np.asarray(weights, dtype=float).ravel() * peaks))


def _gamma_release_density_per_molecule(
    t_vec: np.ndarray,
    D_eff: float,
    alpha: float,
    k_clear: float,
    k: float,
    theta: float,
    distances: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Number density per released molecule (m^-3) of the gamma release profile.

    Ages that are not positive and finite give 0. A value whose estimated
    error exceeds ``_GAMMA_ERROR_RTOL`` of itself and
    ``_GAMMA_ERROR_ATOL_OF_PEAK`` of the peak point-source response is
    refused. Results are reused for repeated calls with the same inputs.
    """

    ages = np.ascontiguousarray(t_vec, dtype=float)
    distances = np.ascontiguousarray(distances, dtype=float)
    weights = np.ascontiguousarray(weights, dtype=float)
    key = (
        float(D_eff), float(alpha), float(k_clear), float(k), float(theta),
        distances.shape, distances.tobytes(), weights.tobytes(), ages.shape,
        hashlib.blake2b(ages.tobytes(), digest_size=16).digest(),
    )
    cached = _GAMMA_CACHE.get(key)
    if cached is not None:
        _GAMMA_CACHE.move_to_end(key)
        return cached

    density = np.zeros(ages.shape)
    valid = np.isfinite(ages) & (ages > 0.0)
    if np.any(valid):
        t_pos = ages[valid]
        values, errors = _gamma_release_integrals(
            t_pos, float(D_eff), float(alpha), float(k_clear), float(k), float(theta), distances, weights
        )
        floor = _GAMMA_ERROR_ATOL_OF_PEAK * _point_source_peak(float(D_eff), float(alpha), distances, weights)
        with np.errstate(invalid="ignore"):
            refused = ~(errors <= np.maximum(_GAMMA_ERROR_RTOL * np.abs(values), floor))
        if np.any(refused):
            bad = int(np.flatnonzero(refused)[0])
            raise RuntimeError(
                "Gamma release integration did not converge at release age "
                f"{float(t_pos[bad]):g} s (gamma_shape_k={float(k):g}, gamma_scale_theta={float(theta):g} s): "
                f"value {float(values[bad]):.6g}, estimated error {float(errors[bad]):.3g} per molecule."
            )
        density[valid] = values
    density.setflags(write=False)

    if density.nbytes <= _GAMMA_CACHE_MAX_BYTES:
        _GAMMA_CACHE[key] = density
        _GAMMA_CACHE_BYTES[0] += density.nbytes
        while _GAMMA_CACHE_BYTES[0] > _GAMMA_CACHE_MAX_BYTES:
            _, dropped = _GAMMA_CACHE.popitem(last=False)
            _GAMMA_CACHE_BYTES[0] -= dropped.nbytes
    return density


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
    ``transport.boundary: reflecting_plane`` adds the image source of an
    impermeable gate plane, which doubles the gate-plane concentration.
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

        # The release pdf is concentrated within a few theta of the origin, so
        # the integral runs over the release support only, which ends where the
        # remaining release mass is below _GAMMA_RELEASE_TAIL_MASS. The response
        # is linear in the molecule count; the unit response is computed once.
        conc = float(Nm) * _gamma_release_density_per_molecule(
            t_vec, D_eff, alpha, k_clear, k, theta, observer_distances, observer_weights
        )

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
    "resolve_transport_boundary",
    "TRANSPORT_MODEL_VERSION",
]
