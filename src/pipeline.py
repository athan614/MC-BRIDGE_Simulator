"""End-to-end molecular channel, binding, OECT, and detection pipeline.

This module composes the independently testable channel, receiver, and detector
components into symbol- and sequence-level simulations. Configuration-derived
quantities are resolved once and exported with each result so additional models
can be added without hiding changes in physical assumptions or units.
"""

from typing import Dict, Any, List, Tuple, Optional, cast
import numpy as np
from numpy.random import Generator, SeedSequence, default_rng
import math
import logging
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from collections import defaultdict
from decimal import Decimal, InvalidOperation

from .mc_channel.transport import (
    finite_burst_concentration,
    finite_burst_concentration_batch_time,
    resolve_transport_boundary,
)
from .mc_channel.isi_analytic import tail_threshold_isi_memory_symbols
from .mc_detection.algorithms import _window_sample_count
from .mc_receiver.binding import bernoulli_binding
from .mc_receiver.oect import oect_trio
from .mc_receiver.noise import (
    ELECTRICAL_NOISE_MODEL_VERSION,
    NOISE_COMPONENTS,
    OneSidedPSDSpec,
    analytical_charge_covariances,
    generate_sequence_noise_charges,
    validate_correlation_matrix,
)
from .mc_receiver.config_utils import deterministic_mode_enabled, resolve_oect_dc_current
from .constants import BOLTZMANN, get_nt_params, resolve_transport_physics
from .correlation_modes import normalize_correlation_mode

logger = logging.getLogger(__name__)

DEFAULT_MAX_SAMPLES_PER_SYMBOL = 2_000_000
DEFAULT_MAX_SEQUENCE_SAMPLES = 100_000_000
DEFAULT_MAX_ISI_WORK_SAMPLES_PER_SYMBOL = 50_000_000
DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ = 200.0
DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES = 20_000_000
DEFAULT_LOW_FREQUENCY_CUTOFF_HZ = 1.0e-3
RNG_STREAM_SCHEMA_VERSION = "seedsequence_symbols_release_binding_electrical_v1"
# Decision-window anchors; 'end' is an alias of 'tail'.
_DECISION_WINDOW_ANCHORS = ('start', 'tail', 'end', 'offset')
# Decision-window policies with their aliases, compared after strip() and lower().
_DECISION_WINDOW_FIXED_POLICIES = ('fixed', 'fixed_window', 'seconds')
_DECISION_WINDOW_FRACTION_POLICIES = ('fraction_of_ts', 'fraction', 'frac', 'tail', 'tail_fraction')
_DECISION_WINDOW_FULL_POLICIES = ('full_ts', 'full', 'ts')
_DECISION_WINDOW_POLICIES = (
    _DECISION_WINDOW_FIXED_POLICIES
    + _DECISION_WINDOW_FRACTION_POLICIES
    + _DECISION_WINDOW_FULL_POLICIES
)


def _spawn_sequence_rngs(seed: Any) -> Tuple[Generator, Generator, Generator, Generator]:
    """Return stable, independent RNG streams for the sequence simulation."""

    seed_sequence = SeedSequence(seed)
    children = seed_sequence.spawn(4)
    return tuple(default_rng(child) for child in children)  # type: ignore[return-value]


def _resolve_tx_symbols_override(
    pipeline_cfg: Dict[str, Any],
    *,
    sequence_length: int,
    alphabet_size: int,
) -> Optional[np.ndarray]:
    """Validate the internal fixed-symbol sequence used by calibration."""

    raw = pipeline_cfg.get("_tx_symbols_override")
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)):
        raise ValueError("pipeline._tx_symbols_override must be a one-dimensional sequence.")
    array = np.asarray(raw, dtype=object)
    if array.ndim != 1 or int(array.size) != int(sequence_length):
        raise ValueError(
            "pipeline._tx_symbols_override must be one-dimensional with length "
            "equal to pipeline.sequence_length."
        )
    symbols = np.empty(int(sequence_length), dtype=int)
    for index, value in enumerate(array.tolist()):
        symbol = _integer_count(value, f"pipeline._tx_symbols_override[{index}]")
        if symbol < 0 or symbol >= int(alphabet_size):
            raise ValueError(
                f"pipeline._tx_symbols_override[{index}]={symbol} lies outside "
                f"the modulation alphabet [0, {int(alphabet_size) - 1}]."
            )
        symbols[index] = symbol
    return symbols


def _resolve_warmup_symbols(pipeline_cfg: Dict[str, Any], *, sequence_length: int) -> int:
    """Validate ``pipeline.warmup_symbols``, the leading symbols left unscored."""

    raw = pipeline_cfg.get("warmup_symbols")
    if raw is None:
        return 0
    try:
        count = _integer_count(raw, "pipeline.warmup_symbols")
    except ValueError as exc:
        raise ValueError("pipeline.warmup_symbols must be a non-negative integer.") from exc
    if count < 0:
        raise ValueError("pipeline.warmup_symbols must be a non-negative integer.")
    if count >= int(sequence_length):
        raise ValueError(
            f"pipeline.warmup_symbols={count} must be smaller than "
            f"pipeline.sequence_length={int(sequence_length)}."
        )
    return count


def _rectangular_charge(samples: np.ndarray, start: int, end: int, dt_s: float) -> float:
    """Integrate a sampled current over ``[start, end)`` with exact box weights."""

    array = np.asarray(samples, dtype=float)
    start_idx = max(int(start), 0)
    end_idx = min(max(int(end), start_idx), int(array.size))
    if end_idx <= start_idx:
        return 0.0
    return float(np.sum(array[start_idx:end_idx], dtype=float) * float(dt_s))


def _equicorrelation_matrix(rho: float) -> np.ndarray:
    rho_value = float(rho)
    matrix = np.full((3, 3), rho_value, dtype=float)
    np.fill_diagonal(matrix, 1.0)
    return validate_correlation_matrix(matrix, name="legacy_equicorrelation")


def _resolve_component_correlation_matrices(cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Resolve component covariance structure with full-matrix and scalar fallbacks."""

    noise_cfg = cfg.get("noise", {})
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}
    nested = noise_cfg.get("correlation_matrices", {})
    if not isinstance(nested, dict):
        raise ValueError("noise.correlation_matrices must be a mapping when provided.")

    common = noise_cfg.get("correlation_matrix")
    legacy_rho = _resolve_noise_rho_alias(noise_cfg, default=0.9)
    legacy_colored = _equicorrelation_matrix(legacy_rho)
    identity = np.eye(3, dtype=float)
    resolved: Dict[str, np.ndarray] = {}
    for component in NOISE_COMPONENTS:
        candidate = nested.get(component, noise_cfg.get(f"{component}_correlation_matrix"))
        if candidate is None and component != "thermal":
            candidate = common
        if candidate is None:
            candidate = identity if component == "thermal" else legacy_colored
        resolved[component] = validate_correlation_matrix(
            candidate,
            name=f"noise.{component}_correlation_matrix",
        )
    return resolved


def _resolve_electrical_sample_rate_hz(cfg: Dict[str, Any]) -> float:
    noise_cfg = cfg.get("noise", {})
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}
    raw = noise_cfg.get(
        "sample_rate_Hz",
        noise_cfg.get("electrical_sample_rate_Hz", noise_cfg.get("sample_rate_hz")),
    )
    bandwidth = _resolve_detection_bandwidth_hz(cfg)
    if raw is None:
        raw = max(DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ, 2.0 * bandwidth)
    sample_rate = _positive_finite_float(raw, "noise.sample_rate_Hz")
    if sample_rate + 1e-12 < 2.0 * bandwidth:
        raise ValueError(
            "noise.sample_rate_Hz must be at least twice noise.detection_bandwidth_Hz."
        )
    return float(sample_rate)


def _resolve_low_frequency_cutoff_hz(cfg: Dict[str, Any]) -> float:
    noise_cfg = cfg.get("noise", {})
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}
    raw = noise_cfg.get(
        "low_frequency_cutoff_Hz",
        noise_cfg.get("low_frequency_cutoff_hz", DEFAULT_LOW_FREQUENCY_CUTOFF_HZ),
    )
    cutoff = _positive_finite_float(raw, "noise.low_frequency_cutoff_Hz")
    bandwidth = _resolve_detection_bandwidth_hz(cfg)
    if cutoff > bandwidth:
        raise ValueError(
            "noise.low_frequency_cutoff_Hz must not exceed noise.detection_bandwidth_Hz."
        )
    return float(cutoff)


def _validate_electrical_sampling_budget(
    cfg: Dict[str, Any], *, sequence_length: int
) -> Tuple[float, int, int]:
    """Validate the independent electrical grid and return rate and sample counts."""

    pipeline_cfg = cfg.get("pipeline", {})
    noise_cfg = cfg.get("noise", {})
    if not isinstance(pipeline_cfg, dict):
        pipeline_cfg = {}
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}
    symbol_period = _positive_finite_float(
        pipeline_cfg.get("symbol_period_s"), "pipeline.symbol_period_s"
    )
    sample_rate = _resolve_electrical_sample_rate_hz(cfg)
    samples_per_symbol_float = symbol_period * sample_rate
    samples_per_symbol = int(round(samples_per_symbol_float))
    if not math.isclose(
        samples_per_symbol_float,
        samples_per_symbol,
        rel_tol=0.0,
        abs_tol=max(1e-9, 1e-12 * max(abs(samples_per_symbol_float), 1.0)),
    ):
        raise ValueError(
            "pipeline.symbol_period_s must contain an integer number of electrical samples "
            "at noise.sample_rate_Hz."
        )
    sequence_count = _positive_integer_count(sequence_length, "pipeline.sequence_length")
    total_samples = samples_per_symbol * sequence_count
    maximum = _positive_int_budget(
        noise_cfg.get("max_electrical_sequence_samples"),
        "noise.max_electrical_sequence_samples",
        DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES,
    )
    if total_samples > maximum:
        raise ValueError(
            "Electrical sampling budget exceeded: "
            f"Ts*sample_rate*sequence_length={total_samples} samples exceeds "
            f"noise.max_electrical_sequence_samples={maximum}."
        )
    return float(sample_rate), int(samples_per_symbol), int(total_samples)


def _build_electrical_psd_spec(cfg: Dict[str, Any]) -> Tuple[OneSidedPSDSpec, Dict[str, Any]]:
    """Build the one-sided three-channel OECT current-noise PSD specification."""

    sim_cfg = cfg.get("sim", {}) if isinstance(cfg.get("sim", {}), dict) else {}
    oect_cfg = cfg.get("oect", {}) if isinstance(cfg.get("oect", {}), dict) else {}
    noise_cfg = cfg.get("noise", {}) if isinstance(cfg.get("noise", {}), dict) else {}
    temperature = _positive_finite_float(sim_cfg.get("temperature_K", 310.0), "sim.temperature_K")
    resistance = _positive_finite_float(oect_cfg.get("R_ch_Ohm", 100.0), "oect.R_ch_Ohm")
    gm = _positive_finite_float(oect_cfg.get("gm_S", 0.005), "oect.gm_S")
    capacitance = _positive_finite_float(oect_cfg.get("C_tot_F", 5e-8), "oect.C_tot_F")
    v_g_bias = float(oect_cfg.get("V_g_bias_V", -0.2))
    resolved_current = resolve_oect_dc_current(
        oect_cfg,
        gm_S=gm,
        default_v_g_bias_V=v_g_bias,
    )
    i_dc = float(resolved_current.resolved_A)
    alpha_h = float(noise_cfg.get("alpha_H", 1e-3))
    n_c = float(noise_cfg.get("N_c", 4e12))
    k_d = float(noise_cfg.get("K_d_Hz", 0.0) or 0.0)
    if not math.isfinite(alpha_h) or alpha_h < 0.0:
        raise ValueError("noise.alpha_H must be a finite non-negative number.")
    if not math.isfinite(n_c) or n_c <= 0.0:
        raise ValueError("noise.N_c must be a finite positive number.")
    if not math.isfinite(k_d) or k_d < 0.0:
        raise ValueError("noise.K_d_Hz must be a finite non-negative number.")
    thermal_psd = 4.0 * BOLTZMANN * temperature / resistance
    spec = OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=thermal_psd,
        flicker_coefficient_A2=(alpha_h / n_c) * i_dc * i_dc,
        drift_coefficient_A2_Hz=k_d * i_dc * i_dc,
        bandwidth_hz=_resolve_detection_bandwidth_hz(cfg),
        low_frequency_cutoff_hz=_resolve_low_frequency_cutoff_hz(cfg),
    )
    metadata: Dict[str, Any] = {
        "I_dc_used_A": i_dc,
        "I_dc_user_A": float(resolved_current.user_A) if resolved_current.user_A is not None else float("nan"),
        "I_dc_floor_A": float(resolved_current.floor_A),
        "I_dc_floor_applied": float(1.0 if resolved_current.floor_applied else 0.0),
        "I_dc_current_mode": resolved_current.mode,
        "I_dc_source": resolved_current.source,
        "V_g_bias_used_V": float(resolved_current.V_g_bias_V),
        "gm_S": gm,
        "C_tot_F": capacitance,
        "detection_bandwidth_Hz_used": float(spec.bandwidth_hz),
        "low_frequency_cutoff_Hz_used": float(spec.low_frequency_cutoff_hz),
    }
    return spec, metadata


def _correlation_from_covariance(covariance: np.ndarray, left: int, right: int) -> float:
    denom = math.sqrt(max(float(covariance[left, left] * covariance[right, right]), 0.0))
    if denom <= 0.0:
        return float("nan")
    return float(np.clip(covariance[left, right] / denom, -1.0, 1.0))


def _resolve_ctrl_reference_gain(cfg: Dict[str, Any]) -> float:
    pipeline_cfg = cfg.get("pipeline", {})
    if not isinstance(pipeline_cfg, dict):
        pipeline_cfg = {}
    raw = pipeline_cfg.get("ctrl_reference_gain", 1.0)
    try:
        gain = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("pipeline.ctrl_reference_gain must be finite and non-negative.") from exc
    if not math.isfinite(gain) or gain < 0.0:
        raise ValueError("pipeline.ctrl_reference_gain must be finite and non-negative.")
    return gain


def _project_ctrl_covariance(
    covariance: np.ndarray, *, ctrl_reference_gain: float = 1.0
) -> np.ndarray:
    gain = float(ctrl_reference_gain)
    projection = np.asarray([[1.0, 0.0, -gain], [0.0, 1.0, -gain]])
    projected = projection @ np.asarray(covariance, dtype=float) @ projection.T
    return 0.5 * (projected + projected.T)


def _variance_for_weights(covariance: np.ndarray, weights: np.ndarray) -> float:
    vector = np.asarray(weights, dtype=float)
    return float(max(vector @ np.asarray(covariance, dtype=float) @ vector, 0.0))


def _positive_finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")
    return number


def _integer_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    if isinstance(value, int):
        return int(value)
    text = str(value).strip().replace("_", "")
    if not text:
        raise ValueError(f"{name} must be an integer.")
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{name} must be an integer.")
    return int(number)


def _positive_int_budget(value: Any, name: str, default: int) -> int:
    count = _integer_count(default if value is None else value, name)
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return count


def _positive_integer_count(value: Any, name: str) -> int:
    count = _integer_count(value, name)
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return count


def _resolve_nm_per_symbol(cfg: Dict[str, Any]) -> int:
    """Resolve the molecule budget, allowing zero only for explicit noise probes."""
    pipeline_cfg = cfg.setdefault('pipeline', {})
    nm_per_symbol = _integer_count(pipeline_cfg.get('Nm_per_symbol'), 'pipeline.Nm_per_symbol')
    zero_signal_mode = bool(pipeline_cfg.get('_noise_only_run', False))
    if zero_signal_mode:
        if nm_per_symbol < 0:
            raise ValueError("pipeline.Nm_per_symbol must be a non-negative integer for noise-only runs.")
    elif nm_per_symbol <= 0:
        raise ValueError("pipeline.Nm_per_symbol must be a positive integer.")
    pipeline_cfg['Nm_per_symbol'] = int(nm_per_symbol)
    return int(nm_per_symbol)


def _integer_sample_count(period_s: float, dt_s: float, name: str, *, min_samples: int = 1) -> int:
    samples = period_s / dt_s
    if not math.isfinite(samples) or samples < float(min_samples):
        raise ValueError(f"Invalid sampling grid: {name} must produce at least {min_samples} finite sample(s).")
    rounded = int(round(samples))
    tolerance = max(1e-9, 1e-12 * max(abs(samples), 1.0))
    if abs(samples - rounded) > tolerance:
        raise ValueError(
            f"Invalid sampling grid: {name} must be an integer multiple of sim.dt_s "
            f"(got {samples:.12g} samples). Adjust pipeline.symbol_period_s or sim.dt_s."
        )
    return rounded


def _coerce_isi_history_symbols(value: Any, name: str) -> int:
    return _positive_integer_count(value, name)


def _isi_auto_memory_signature(
    cfg: Dict[str, Any],
    *,
    Ts: float,
    dt: float,
    W: float,
    distance_um: float,
    eps: float,
    cap: int,
) -> str:
    pipeline_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    nts = cfg.get('neurotransmitters', {}) if isinstance(cfg.get('neurotransmitters', {}), dict) else {}

    def _rounded(value: Any) -> float | str | None:
        number = _finite_float_or_none(value)
        if number is None:
            return None if value is None else str(value)
        return round(float(number), 15)

    nt_parts = []
    for channel in ('DA', 'SERO', 'CTRL'):
        nt_cfg = nts.get(channel, {}) if isinstance(nts.get(channel, {}), dict) else {}
        nt_parts.append(
            (
                channel,
                _rounded(nt_cfg.get('D_m2_s')),
                _rounded(nt_cfg.get('lambda', 1.0)),
            )
        )

    distances = pipeline_cfg.get('channel_distances')
    distance_source = 'pipeline.channel_distances'
    if isinstance(distances, dict):
        distance_items = tuple((str(key), _rounded(distances.get(key))) for key in sorted(distances))
    else:
        legacy_distances = cfg.get('channel_distances')
        if isinstance(legacy_distances, dict):
            distance_source = 'channel_distances'
            distance_items = tuple((str(key), _rounded(legacy_distances.get(key))) for key in sorted(legacy_distances))
        else:
            distance_items = ()
    distance_part = (distance_source, distance_items)

    alpha, clearance_rate = resolve_transport_physics(
        cfg,
        default_alpha=0.2,
        default_clearance_rate=0.1,
    )
    signature = (
        _rounded(Ts),
        _rounded(dt),
        _rounded(W),
        _rounded(distance_um),
        _rounded(eps),
        int(cap),
        str(pipeline_cfg.get('modulation', 'Hybrid')).strip().upper(),
        str(pipeline_cfg.get('channel_profile', 'tri')).strip().lower(),
        str(pipeline_cfg.get('csk_target_channel', 'DA')).strip().upper(),
        distance_part,
        _rounded(alpha),
        _rounded(clearance_rate),
        tuple(nt_parts),
    )
    detection_cfg = cfg.get('detection', {}) if isinstance(cfg.get('detection', {}), dict) else {}
    if str(detection_cfg.get('decision_window_anchor', '')).strip().lower() == 'offset':
        # The coefficient tail depends on where the window sits in the symbol.
        signature = signature + ('offset', _rounded(detection_cfg.get('decision_window_start_s')))
    return repr(signature)


def _finite_float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_float_from_mapping(mapping: Dict[str, Any], key: str, name: str) -> float | None:
    if key not in mapping or mapping.get(key) is None:
        return None
    number = _finite_float_or_none(mapping.get(key))
    if number is None:
        raise ValueError(f"{name} must be finite.")
    return number


def _resolve_noise_rho_alias(noise_cfg: Dict[str, Any], default: float = 0.9) -> float:
    values: Dict[str, float] = {}
    for key in ("rho_corr", "rho_correlated"):
        value = _finite_float_from_mapping(noise_cfg, key, f"noise.{key}")
        if value is not None:
            values[key] = value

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


def _resolve_detection_bandwidth_hz(cfg: Dict[str, Any], default: float = 50.0) -> float:
    noise_cfg = cfg.get('noise', {})
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}

    if 'detection_bandwidth_Hz' in noise_cfg and noise_cfg.get('detection_bandwidth_Hz') is not None:
        bandwidth = _positive_finite_float(noise_cfg['detection_bandwidth_Hz'], 'noise.detection_bandwidth_Hz')
    elif cfg.get('detection_bandwidth_Hz') is not None:
        bandwidth = _positive_finite_float(cfg.get('detection_bandwidth_Hz'), 'detection_bandwidth_Hz')
    else:
        bandwidth = _positive_finite_float(default, 'detection_bandwidth_Hz')

    return bandwidth


def _resolve_channel_distances_m(cfg: Dict[str, Any]) -> Tuple[float, float, float]:
    pipeline_cfg = cfg.get('pipeline', {})
    if not isinstance(pipeline_cfg, dict):
        pipeline_cfg = {}

    fallback_um = _positive_finite_float(pipeline_cfg.get('distance_um'), 'pipeline.distance_um')
    distances_cfg = pipeline_cfg.get('channel_distances')
    distance_source = 'pipeline.channel_distances'

    # Legacy compatibility for old ad-hoc configs. Validation remains centered
    # on pipeline.channel_distances so new configs do not rely on this path.
    if not isinstance(distances_cfg, dict):
        legacy_distances = cfg.get('channel_distances')
        if isinstance(legacy_distances, dict):
            distances_cfg = legacy_distances
            distance_source = 'channel_distances'
        else:
            distances_cfg = {}

    def _channel_distance(channel: str) -> float:
        value = distances_cfg.get(channel, fallback_um)
        return _positive_finite_float(value, f"{distance_source}.{channel}") * 1e-6

    return _channel_distance('DA'), _channel_distance('SERO'), _channel_distance('CTRL')


def _uses_measured_rho_mode(cfg: Dict[str, Any], pipeline_cfg: Dict[str, Any]) -> bool:
    mode = normalize_correlation_mode(cfg.get("_correlation_mode", pipeline_cfg.get("_correlation_mode", "legacy")))
    if mode == "legacy":
        return False
    if "_use_measured_rho" in pipeline_cfg:
        return bool(pipeline_cfg.get("_use_measured_rho"))
    if "_use_measured_rho" in cfg:
        return bool(cfg.get("_use_measured_rho"))
    return mode == "measured"


def _first_finite_pipeline_rho(pipeline_cfg: Dict[str, Any], keys: Tuple[str, ...]) -> float | None:
    for key in keys:
        value = _finite_float_or_none(pipeline_cfg.get(key))
        if value is not None:
            return value
    return None


def _resolve_signal_ctrl_rho(
    cfg: Dict[str, Any],
    noise_cfg: Dict[str, Any],
    pipeline_cfg: Dict[str, Any],
    rho_alias: float,
) -> float:
    measured_mode = _uses_measured_rho_mode(cfg, pipeline_cfg)

    applied_value = _first_finite_pipeline_rho(
        pipeline_cfg,
        ("rho_signal_ctrl_used", "rho_signal_ctrl_applied"),
    )
    if applied_value is not None:
        return float(np.clip(applied_value, -0.999, 0.999))

    noise_value = _finite_float_from_mapping(noise_cfg, "rho_signal_ctrl", "noise.rho_signal_ctrl")
    if noise_value is not None:
        return float(np.clip(noise_value, -0.999, 0.999))

    if measured_mode:
        measured = _first_finite_pipeline_rho(
            pipeline_cfg,
            ("rho_signal_ctrl_measured", "rho_signal_ctrl", "rho_cc_measured"),
        )
        if measured is not None:
            return float(np.clip(measured, -0.999, 0.999))

    pipeline_value = _first_finite_pipeline_rho(
        pipeline_cfg,
        ("rho_signal_ctrl", "rho_signal_ctrl_measured", "rho_cc_measured"),
    )
    if pipeline_value is not None:
        return float(np.clip(pipeline_value, -0.999, 0.999))

    return float(np.clip(rho_alias, -0.999, 0.999))


def _resolve_post_ctrl_rho(
    cfg: Dict[str, Any],
    noise_cfg: Dict[str, Any],
    pipeline_cfg: Dict[str, Any],
    rho_alias: float,
    default: float,
) -> float:
    measured_mode = _uses_measured_rho_mode(cfg, pipeline_cfg)

    applied_value = _first_finite_pipeline_rho(
        pipeline_cfg,
        ("rho_between_channels_after_ctrl_used", "rho_post_ctrl_used", "rho_cc_used"),
    )
    if applied_value is not None:
        return float(np.clip(applied_value, -0.999, 0.999))

    post_value = _finite_float_from_mapping(
        noise_cfg,
        "rho_between_channels_after_ctrl",
        "noise.rho_between_channels_after_ctrl",
    )
    if post_value is not None:
        return float(np.clip(post_value, -0.999, 0.999))

    if measured_mode:
        measured = _first_finite_pipeline_rho(
            pipeline_cfg,
            ("rho_between_channels_after_ctrl_measured", "rho_cc_measured"),
        )
        if measured is not None:
            return float(np.clip(measured, -0.999, 0.999))

    effective_value = _finite_float_from_mapping(noise_cfg, "effective_correlation", "noise.effective_correlation")
    if effective_value is not None:
        return float(np.clip(effective_value, -0.999, 0.999))

    return float(np.clip(default, -0.999, 0.999))


def _unit_interval_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite fraction between 0 and 1.") from exc
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must be a finite fraction between 0 and 1.")
    return number


def _resolve_isi_memory_symbols(cfg: Dict[str, Any], *, persist: bool = True) -> int:
    """Return the actual past-symbol history length used by ISI runtime work."""
    pipeline_cfg = cfg.setdefault('pipeline', {})
    auto_signature_key = '_isi_memory_auto_signature'
    auto_value_key = '_isi_memory_auto_value'
    existing_auto_signature = pipeline_cfg.get(auto_signature_key)
    existing_auto_value = pipeline_cfg.get(auto_value_key)
    if (
        'isi_memory_symbols' in pipeline_cfg
        and pipeline_cfg.get('isi_memory_symbols') is not None
        and existing_auto_signature is None
    ):
        return _coerce_isi_history_symbols(pipeline_cfg.get('isi_memory_symbols'), 'pipeline.isi_memory_symbols')
    if (
        'isi_memory_symbols' in pipeline_cfg
        and pipeline_cfg.get('isi_memory_symbols') is not None
        and existing_auto_signature is not None
        and existing_auto_value is not None
    ):
        current_memory = _coerce_isi_history_symbols(
            pipeline_cfg.get('isi_memory_symbols'),
            'pipeline.isi_memory_symbols',
        )
        auto_memory = _coerce_isi_history_symbols(existing_auto_value, 'pipeline._isi_memory_auto_value')
        if current_memory != auto_memory:
            pipeline_cfg.pop(auto_signature_key, None)
            pipeline_cfg.pop(auto_value_key, None)
            pipeline_cfg.pop('isi_memory_tail_start_k', None)
            return current_memory

    sim_cfg = cfg.get('sim', {})
    dt = _positive_finite_float(sim_cfg.get('dt_s'), 'sim.dt_s')
    Ts = _positive_finite_float(pipeline_cfg.get('symbol_period_s'), 'pipeline.symbol_period_s')
    # Resolve W through the same grid logic used by the detector so the
    # coefficient-tail rule budgets the same samples that runtime integrates.
    W = _resolve_decision_window(cfg, Ts, dt)
    distance_um = _positive_finite_float(pipeline_cfg.get('distance_um'), 'pipeline.distance_um')

    analysis_cfg = cfg.get('analysis', {}) if isinstance(cfg.get('analysis', {}), dict) else {}
    eps = _positive_finite_float(
        pipeline_cfg.get('isi_tail_eps', analysis_cfg.get('isi_tail_eps', 1e-3)),
        'pipeline.isi_tail_eps',
    )
    raw_cap = pipeline_cfg.get('isi_memory_cap_symbols', analysis_cfg.get('isi_memory_cap_symbols', 60))
    cap = _positive_int_budget(raw_cap, 'pipeline.isi_memory_cap_symbols', 60)

    auto_signature = _isi_auto_memory_signature(
        cfg,
        Ts=float(Ts),
        dt=float(dt),
        W=float(W),
        distance_um=float(distance_um),
        eps=float(eps),
        cap=int(cap),
    )
    if (
        'isi_memory_symbols' in pipeline_cfg
        and pipeline_cfg.get('isi_memory_symbols') is not None
        and existing_auto_signature == auto_signature
    ):
        return _coerce_isi_history_symbols(pipeline_cfg.get('isi_memory_symbols'), 'pipeline.isi_memory_symbols')

    tail_start_k = tail_threshold_isi_memory_symbols(
        cfg,
        float(distance_um),
        float(Ts),
        float(W),
        eps=float(eps),
        max_symbols=int(cap),
    )
    # Eq. (isi_memory_rule) truncates the tail from k=K onward. The runtime
    # generates k=0 separately, so it must keep past symbols k=1..K-1.
    history_symbols = max(1, int(tail_start_k) - 1)
    if persist:
        pipeline_cfg['isi_memory_symbols'] = int(history_symbols)
        pipeline_cfg['isi_memory_tail_start_k'] = int(tail_start_k)
        pipeline_cfg[auto_signature_key] = auto_signature
        pipeline_cfg[auto_value_key] = int(history_symbols)
    return int(history_symbols)


def _validate_sampling_budget(cfg: Dict[str, Any], *, sequence_length: int | None = None) -> int:
    sim_cfg = cfg.get('sim', {})
    pipeline_cfg = cfg.get('pipeline', {})
    dt = _positive_finite_float(sim_cfg.get('dt_s'), 'sim.dt_s')
    Ts = _positive_finite_float(pipeline_cfg.get('symbol_period_s'), 'pipeline.symbol_period_s')
    n_samples = _integer_sample_count(Ts, dt, 'pipeline.symbol_period_s / sim.dt_s')
    samples_estimate = float(n_samples)

    max_per_symbol = _positive_int_budget(
        pipeline_cfg.get('max_samples_per_symbol', cfg.get('analysis', {}).get('max_samples_per_symbol')),
        'pipeline.max_samples_per_symbol',
        DEFAULT_MAX_SAMPLES_PER_SYMBOL,
    )
    if samples_estimate > max_per_symbol:
        raise ValueError(
            f"Sampling budget exceeded: Ts/dt={samples_estimate:.3g} samples per symbol "
            f"(Ts={Ts:g}s, dt={dt:g}s) exceeds max_samples_per_symbol={max_per_symbol}."
        )

    if sequence_length is None:
        sequence_length = _positive_int_budget(
            pipeline_cfg.get('sequence_length', 1),
            'pipeline.sequence_length',
            1,
        )
    else:
        sequence_length = _positive_integer_count(sequence_length, 'pipeline.sequence_length')
    max_sequence_samples = _positive_int_budget(
        pipeline_cfg.get('max_total_sequence_samples', cfg.get('analysis', {}).get('max_total_sequence_samples')),
        'pipeline.max_total_sequence_samples',
        DEFAULT_MAX_SEQUENCE_SAMPLES,
    )
    total_samples = n_samples * sequence_length
    if total_samples > max_sequence_samples:
        raise ValueError(
            f"Sampling budget exceeded: Ts/dt * sequence_length={total_samples:.3g} samples "
            f"exceeds max_total_sequence_samples={max_sequence_samples}."
        )

    if bool(pipeline_cfg.get('enable_isi', False)):
        isi_memory = _resolve_isi_memory_symbols(cfg)
        max_isi_work = _positive_int_budget(
            pipeline_cfg.get('max_isi_work_samples_per_symbol', cfg.get('analysis', {}).get('max_isi_work_samples_per_symbol')),
            'pipeline.max_isi_work_samples_per_symbol',
            DEFAULT_MAX_ISI_WORK_SAMPLES_PER_SYMBOL,
        )
        isi_work = n_samples * isi_memory
        if isi_work > max_isi_work:
            raise ValueError(
                f"ISI sampling budget exceeded: Ts/dt * isi_memory={isi_work:.3g} samples per symbol "
                f"exceeds max_isi_work_samples_per_symbol={max_isi_work}."
            )

    return n_samples


class RunningStat:
    """Online mean/variance tracker (Welford)."""

    __slots__ = ("count", "mean", "_m2")

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self._m2: float = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self._m2 += delta * delta2

    def merge(self, other: "RunningStat") -> None:
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean
            self._m2 = other._m2
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self._m2 += other._m2 + delta * delta * self.count * other.count / total
        self.mean = (self.mean * self.count + other.mean * other.count) / total
        self.count = total

    @property
    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return self._m2 / (self.count - 1)

    def as_summary(self) -> Dict[str, float]:
        if self.count == 0:
            return {"count": 0, "mean": float("nan"), "var": float("nan")}
        return {
            "count": float(self.count),
            "mean": float(self.mean),
            "var": float(self.variance),
        }

def to_int(value):
    """Convert value to int, handling scientific notation strings"""
    return _integer_count(value, "value")

def _resolve_decision_window_start_samples(
    cfg: Dict[str, Any],
    *,
    dt: float,
    n_decision: int,
    n_symbol: int,
    requested_samples: int,
) -> int:
    """Validate ``detection.decision_window_start_s`` for the ``offset`` anchor.

    The readout interval ``[start, start + W]`` must lie inside one symbol and
    both edges must fall on the molecular grid ``sim.dt_s`` and on the
    electrical grid ``noise.sample_rate_Hz``, so the signal and the electrical
    noise are integrated over exactly the same interval.
    """

    detection = cfg.get('detection', {})
    raw = detection.get('decision_window_start_s')
    if raw is None:
        raise ValueError(
            "detection.decision_window_start_s is required when "
            "detection.decision_window_anchor is 'offset'."
        )
    try:
        start_s = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "detection.decision_window_start_s must be a finite non-negative number."
        ) from exc
    if not math.isfinite(start_s) or start_s < 0.0:
        raise ValueError(
            "detection.decision_window_start_s must be a finite non-negative number."
        )
    if n_decision != requested_samples:
        raise ValueError(
            "detection.decision_window_anchor 'offset' uses detection.decision_window_s "
            f"exactly, but {requested_samples} requested sample(s) resolved to {n_decision}. "
            "Lower detection.min_decision_samples or lengthen the window."
        )
    start_samples = _integer_sample_count(
        start_s,
        dt,
        'detection.decision_window_start_s / sim.dt_s',
        min_samples=0,
    )
    if start_samples + n_decision > n_symbol:
        raise ValueError(
            "detection.decision_window_start_s + detection.decision_window_s must not "
            "exceed pipeline.symbol_period_s "
            f"(got start={start_samples * dt:g}s, window={n_decision * dt:g}s, "
            f"symbol_period_s={n_symbol * dt:g}s)."
        )
    sample_rate = _resolve_electrical_sample_rate_hz(cfg)
    for name, duration_s in (
        ('detection.decision_window_start_s', start_samples * dt),
        ('detection.decision_window_s', n_decision * dt),
    ):
        electrical_samples = duration_s * sample_rate
        if not math.isclose(
            electrical_samples,
            round(electrical_samples),
            rel_tol=0.0,
            abs_tol=max(1e-9, 1e-12 * max(abs(electrical_samples), 1.0)),
        ):
            raise ValueError(
                f"{name} must contain an integer number of electrical samples at "
                f"noise.sample_rate_Hz when detection.decision_window_anchor is 'offset' "
                f"(got {electrical_samples:.12g} samples)."
            )
    return int(start_samples)


def _resolve_decision_window(cfg: Dict[str, Any], Ts: float, dt: float) -> float:
    """
    Resolve decision window based on policy: 'fixed', 'fraction_of_Ts', or 'full_Ts'.

    The simulator now defaults to integrating over the full symbol period so that
    analytics and Monte Carlo experiments share the same decision window policy.
    The resolved window is written back into ``cfg['detection']['decision_window_s']``
    so downstream code (noise model, logging, plotting) observes a consistent value.
    The policy is compared after ``strip()`` and ``lower()``; a missing policy means
    ``fraction_of_ts`` and any other token is refused.
    """
    detection = cfg.setdefault('detection', {})
    pipeline_cfg = cfg.setdefault('pipeline', {})
    raw_policy = detection.get('decision_window_policy', 'fraction_of_ts')
    policy = None if raw_policy is None else str(raw_policy).strip().lower()
    if policy not in _DECISION_WINDOW_POLICIES:
        raise ValueError(
            "detection.decision_window_policy must be one of: "
            f"{', '.join(_DECISION_WINDOW_POLICIES)} (got {raw_policy!r}). "
            "Omit the key to use fraction_of_ts."
        )
    fixed_policy = False
    requested_fraction = float('nan')

    # The anchor is normalised once and written back below, so every later
    # comparison sees the same token.
    raw_anchor = detection.get('decision_window_anchor', 'start')
    configured_anchor = 'start' if raw_anchor is None else str(raw_anchor).strip().lower()
    if configured_anchor not in _DECISION_WINDOW_ANCHORS:
        raise ValueError(
            "detection.decision_window_anchor must be one of: "
            f"{', '.join(_DECISION_WINDOW_ANCHORS)} (got {raw_anchor!r})."
        )

    if policy in _DECISION_WINDOW_FULL_POLICIES:
        win_s = Ts
        anchor = configured_anchor
    elif policy in _DECISION_WINDOW_FRACTION_POLICIES:
        requested_fraction = float(detection.get('decision_window_fraction', 0.9))
        frac = min(max(requested_fraction, 0.1), 1.0)
        win_s = frac * Ts
        anchor = 'tail'
    else:  # _DECISION_WINDOW_FIXED_POLICIES
        fixed_policy = True
        win_s = float(detection.get('decision_window_s', Ts))
        anchor = configured_anchor
        tolerance = max(1e-9, 1e-12 * max(abs(Ts), 1.0))
        if win_s > Ts + tolerance:
            raise ValueError(
                "detection.decision_window_s must not exceed pipeline.symbol_period_s "
                "when detection.decision_window_policy is fixed "
                f"(got decision_window_s={win_s:g}s, symbol_period_s={Ts:g}s). "
                "Use fraction_of_ts for symbol-relative timing or lower the fixed window."
            )

    requested_window_s = float(win_s)
    n_symbol = _integer_sample_count(Ts, dt, 'pipeline.symbol_period_s / sim.dt_s')
    if n_symbol < 2:
        raise ValueError(
            "Decision window is undersampled: "
            f"pipeline.symbol_period_s={Ts:g}, sim.dt_s={dt:g}. "
            "Reduce sim.dt_s or increase pipeline.symbol_period_s."
        )
    min_samples_raw = detection.get('min_decision_samples')
    min_samples = int(min_samples_raw) if min_samples_raw is not None else min(16, n_symbol)
    if min_samples <= 0:
        raise ValueError("detection.min_decision_samples must be a positive integer.")
    if min_samples_raw is not None and min_samples > n_symbol:
        raise ValueError(
            "Decision window requires more samples than one symbol contains: "
            f"pipeline.symbol_period_s={Ts:g}, sim.dt_s={dt:g}, "
            f"detection.min_decision_samples={min_samples}, symbol_samples={n_symbol}. "
            "Reduce sim.dt_s, increase pipeline.symbol_period_s, or lower min_decision_samples."
        )
    min_samples = min(min_samples, n_symbol)
    if fixed_policy:
        requested_samples = _integer_sample_count(
            win_s,
            dt,
            'detection.decision_window_s / sim.dt_s',
        )
    else:
        requested_samples = int(win_s / dt)
    n_decision = max(min_samples, min(requested_samples, n_symbol))
    win_s = n_decision * dt

    # The 'offset' anchor places a fixed window at an explicit start time.
    if configured_anchor == 'offset':
        if not fixed_policy:
            raise ValueError(
                "detection.decision_window_anchor 'offset' requires "
                "detection.decision_window_policy: fixed."
            )
        start_samples = _resolve_decision_window_start_samples(
            cfg,
            dt=dt,
            n_decision=n_decision,
            n_symbol=n_symbol,
            requested_samples=requested_samples,
        )
        detection['decision_window_start_s'] = start_samples * dt
        detection['decision_window_start_samples'] = int(start_samples)
    elif detection.get('decision_window_start_s') is not None:
        raise ValueError(
            "detection.decision_window_start_s is only used with "
            "detection.decision_window_anchor: offset "
            f"(resolved anchor: {str(anchor).lower()!r})."
        )

    detection['decision_window_requested_s'] = requested_window_s
    detection['decision_window_requested_samples'] = int(requested_samples)
    detection['decision_window_symbol_samples'] = int(n_symbol)
    detection['decision_window_clipped'] = bool(n_decision != requested_samples)
    if math.isfinite(requested_fraction):
        detection['decision_window_fraction_requested'] = requested_fraction
        detection['decision_window_fraction_used'] = float(win_s / Ts)
    detection['decision_window_s'] = win_s
    detection['decision_window_samples'] = int(n_decision)
    detection['decision_window_anchor'] = str(anchor).lower()
    if 'decision_window_policy' in detection:
        detection['decision_window_policy'] = policy

    # The generated interval spans one full symbol, including its tail.
    pipeline_cfg['symbol_period_s'] = Ts

    cfg['detection'] = detection
    cfg['pipeline'] = pipeline_cfg
    return win_s


def _resolve_release_metadata(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror transport release-parameter precedence for exported metadata."""
    pipeline_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    shape_from_pipeline = 'burst_shape' in pipeline_cfg and pipeline_cfg.get('burst_shape') is not None
    raw_shape = pipeline_cfg.get('burst_shape', cfg.get('burst_shape', 'rect'))
    shape = str(raw_shape or 'rect').strip().lower()
    if shape in ('rectangular',):
        shape = 'rect'
    elif shape in ('instantaneous', 'dirac'):
        shape = 'instant'

    release_from_pipeline = 'T_release_ms' in pipeline_cfg and pipeline_cfg.get('T_release_ms') is not None
    raw_release = pipeline_cfg.get('T_release_ms', cfg.get('T_release_ms', float('nan')))
    try:
        release_ms = float(raw_release)
    except (TypeError, ValueError):
        release_ms = float('nan')

    return {
        'burst_shape': shape,
        'T_release_ms': release_ms,
        'burst_shape_source': 'pipeline.burst_shape' if shape_from_pipeline else 'burst_shape',
        'T_release_ms_source': 'pipeline.T_release_ms' if release_from_pipeline else 'T_release_ms',
    }

def _csk_dual_channel_Q(
    q_da: float, q_sero: float,
    sigma_da: float, sigma_sero: float,
    rho_cc: float,
    combiner: str = "zscore",
    leakage_frac: float = 0.0,
    target: str = "DA",
    cfg: Optional[Dict[str, Any]] = None
) -> float:
    """Combine signed DA/SERO charge statistics for CSK amplitude detection.

    ``target`` selects the signal-bearing axis. ``leakage_frac`` defines the
    nominal mean direction on the other axis, while ``rho_cc`` describes the
    post-CTRL covariance used by the z-score and whitening combiners.
    """

    # The charge sign set by q_eff is retained throughout. For ideal CSK the
    # nominal mean direction is [mu_target, 0]; leakage adds the other-axis term.
    Qt, Qo = (q_da, q_sero) if target == "DA" else (q_sero, q_da)
    sg_t, sg_o = (sigma_da, sigma_sero) if target == "DA" else (sigma_sero, sigma_da)
    rho = float(np.clip(rho_cc, -0.999, 0.999))
    leakage = _unit_interval_float(leakage_frac, "pipeline.csk_leakage_frac")

    if combiner == "zscore":
        # Scale-free statistic: Qt/sigma_t - rho * Qo/sigma_o.
        return (Qt / max(sg_t, 1e-30)) - rho * (Qo / max(sg_o, 1e-30))

    elif combiner == "whitened":
        # Fisher direction w proportional to Sigma^-1 mu, expressed in a
        # scale-free form for the ideal mean direction [mu_target, 0].
        return (Qt / max(sg_t, 1e-30)) - rho * (Qo / max(sg_o, 1e-30))

    elif combiner == "leakage":
        # General Fisher direction with mu_other = leakage * mu_target.
        st2, so2 = sg_t*sg_t, sg_o*sg_o
        s_to = rho * sg_t * sg_o
        det = max(st2*so2 - s_to*s_to, 1e-60)
        inv00 =  so2 / det
        inv01 = -s_to / det
        inv10 = -s_to / det
        inv11 =  st2 / det
        mu_t = 1.0
        mu_o = leakage
        w_t = inv00 * mu_t + inv01 * mu_o
        w_o = inv10 * mu_t + inv11 * mu_o
        return w_t * Qt + w_o * Qo

    else:
        # Unknown combiner names retain the historical target-channel statistic.
        return Qt

def calculate_proper_noise_sigma(
    cfg: Dict[str, Any],
    detection_window_s: float,
    symbol_index: int = -1,
    components_out: Optional[Dict[str, Any]] = None
) -> Tuple[float, float]:
    """Return PSD-integrated detector-window charge scales for DA and 5-HT."""

    del symbol_index  # Retained in the public signature for compatibility.
    window = _positive_finite_float(detection_window_s, "detection_window_s")
    spec, metadata = _build_electrical_psd_spec(cfg)
    correlations = _resolve_component_correlation_matrices(cfg)
    component_covariances = analytical_charge_covariances(
        spec,
        decision_window_s=window,
        correlations=correlations,
    )
    covariance_single = np.asarray(component_covariances["total"], dtype=float)
    ctrl_reference_gain = _resolve_ctrl_reference_gain(cfg)
    component_ctrl = {
        component: _project_ctrl_covariance(
            component_covariances[component],
            ctrl_reference_gain=ctrl_reference_gain,
        )
        for component in NOISE_COMPONENTS
    }
    covariance_ctrl = _project_ctrl_covariance(
        covariance_single,
        ctrl_reference_gain=ctrl_reference_gain,
    )

    pipeline_cfg = cfg.get("pipeline", {})
    if not isinstance(pipeline_cfg, dict):
        pipeline_cfg = {}
    noise_cfg = cfg.get("noise", {})
    if not isinstance(noise_cfg, dict):
        noise_cfg = {}
    modulation = str(pipeline_cfg.get("modulation", "")).upper()
    use_ctrl = bool(pipeline_cfg.get("use_control_channel", True))
    use_ctrl_for_noise = bool(use_ctrl and modulation != "MOSK")
    effective_covariance = covariance_ctrl if use_ctrl_for_noise else covariance_single[:2, :2]
    effective_components = component_ctrl if use_ctrl_for_noise else {
        component: np.asarray(component_covariances[component], dtype=float)[:2, :2]
        for component in NOISE_COMPONENTS
    }

    sigma_da = max(math.sqrt(max(float(effective_covariance[0, 0]), 0.0)), 1e-15)
    sigma_sero = max(math.sqrt(max(float(effective_covariance[1, 1]), 0.0)), 1e-15)
    single_variance_mean = 0.5 * float(covariance_single[0, 0] + covariance_single[1, 1])
    single_sigma = max(math.sqrt(max(single_variance_mean, 0.0)), 1e-15)

    def _configured_charge_sign(neurotransmitter: str) -> float:
        try:
            q_eff = float(get_nt_params(cfg, neurotransmitter)["q_eff_e"])
        except (KeyError, TypeError, ValueError):
            # Noise-only utility configurations historically omitted the
            # neurotransmitter table. The sign is immaterial outside MoSK.
            return 1.0
        return 1.0 if q_eff >= 0.0 else -1.0

    sign_da = _configured_charge_sign("DA")
    sign_sero = _configured_charge_sign("SERO")
    if modulation == "MOSK":
        detector_weights = np.asarray([sign_da, -sign_sero, 0.0], dtype=float)
        detector_variance = _variance_for_weights(covariance_single, detector_weights)
    else:
        detector_weights = np.asarray([1.0, -1.0], dtype=float)
        detector_variance = _variance_for_weights(effective_covariance, detector_weights)
    sigma_diff_charge = max(math.sqrt(max(detector_variance, 0.0)), 1e-15)

    rho_alias = _resolve_noise_rho_alias(noise_cfg, default=0.9)
    rho_signal_configured = _resolve_signal_ctrl_rho(
        cfg, noise_cfg, pipeline_cfg, rho_alias
    )
    rho_post_configured = _resolve_post_ctrl_rho(
        cfg,
        noise_cfg,
        pipeline_cfg,
        rho_alias,
        default=0.5 if use_ctrl else 0.0,
    )
    rho_pre = _correlation_from_covariance(covariance_single, 0, 1)
    rho_da_ctrl = _correlation_from_covariance(covariance_single, 0, 2)
    rho_sero_ctrl = _correlation_from_covariance(covariance_single, 1, 2)
    rho_post = _correlation_from_covariance(covariance_ctrl, 0, 1)
    rho_used = rho_post if use_ctrl_for_noise else rho_pre

    component_variance_means = {
        component: 0.5 * float(
            effective_components[component][0, 0]
            + effective_components[component][1, 1]
        )
        for component in NOISE_COMPONENTS
    }
    total_effective_variance = sum(component_variance_means.values())

    if components_out is not None:
        components_out.clear()
        components_out.update(metadata)
        components_out.update(
            {
                "thermal_sigma": math.sqrt(max(component_variance_means["thermal"], 0.0)),
                "flicker_sigma": math.sqrt(max(component_variance_means["flicker"], 0.0)),
                "drift_sigma": math.sqrt(max(component_variance_means["drift"], 0.0)),
                "thermal_fraction": (
                    component_variance_means["thermal"] / total_effective_variance
                    if total_effective_variance > 0.0 else 0.0
                ),
                "flicker_fraction": (
                    component_variance_means["flicker"] / total_effective_variance
                    if total_effective_variance > 0.0 else 0.0
                ),
                "drift_fraction": (
                    component_variance_means["drift"] / total_effective_variance
                    if total_effective_variance > 0.0 else 0.0
                ),
                "total_sigma": math.sqrt(max(total_effective_variance, 0.0)),
                "single_ended_sigma": single_sigma,
                "sigma_effective": math.sqrt(max(total_effective_variance, 0.0)),
                "use_ctrl_for_noise": float(1.0 if use_ctrl_for_noise else 0.0),
                "rho_used": float(rho_used),
                "rho_pre_ctrl": float(rho_alias),
                "rho_pre_ctrl_total_covariance": float(rho_pre),
                "rho_signal_ctrl": float(rho_signal_configured),
                "rho_signal_ctrl_used": float(rho_signal_configured),
                "rho_signal_ctrl_total_covariance": float(np.nanmean([rho_da_ctrl, rho_sero_ctrl])),
                "rho_da_ctrl_total_covariance": float(rho_da_ctrl),
                "rho_sero_ctrl_total_covariance": float(rho_sero_ctrl),
                "rho_post_ctrl": float(rho_post_configured),
                "rho_post_ctrl_total_covariance": float(rho_post),
                "rho_post_ctrl_configured": float(rho_post_configured),
                "rho_for_diff_used": float(rho_used),
                "detection_window_s": float(window),
                "sigma_diff_charge": float(sigma_diff_charge),
                "sigma_mosk_stat_charge": float(
                    math.sqrt(
                        _variance_for_weights(
                            covariance_single,
                            np.asarray([sign_da, -sign_sero, 0.0]),
                        )
                    )
                ),
                "drift_charge_var": float(component_variance_means["drift"]),
                "K_d_Hz_used": float(noise_cfg.get("K_d_Hz", 0.0) or 0.0),
                "charge_covariance_single_C2": covariance_single.tolist(),
                "charge_covariance_referenced_C2": covariance_ctrl.tolist(),
                "thermal_charge_covariance_single_C2": np.asarray(
                    component_covariances["thermal"]
                ).tolist(),
                "flicker_charge_covariance_single_C2": np.asarray(
                    component_covariances["flicker"]
                ).tolist(),
                "drift_charge_covariance_single_C2": np.asarray(
                    component_covariances["drift"]
                ).tolist(),
                "component_correlation_matrices": {
                    key: value.tolist() for key, value in correlations.items()
                },
                "detector_noise_weights": detector_weights.tolist(),
                "ctrl_reference_gain": float(ctrl_reference_gain),
                "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
            }
        )

    return float(sigma_da), float(sigma_sero)


def _calculate_isi_vectorized(
    tx_history: List[Tuple[int, float]], 
    t_vec: np.ndarray,
    cfg: Dict[str, Any],
    distance_da_m: float,
    distance_sero_m: float,
    distance_ctrl_m: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return residual molar concentration from prior symbol releases.

    ``tx_history`` is ordered oldest to newest and stores realized molecule
    counts, so molecular emission noise propagates into subsequent ISI rather
    than being reconstructed from nominal symbol levels.
    """
    if not tx_history:
        return np.zeros_like(t_vec), np.zeros_like(t_vec), np.zeros_like(t_vec)
    
    mod = cfg['pipeline']['modulation']
    Ts = cfg['pipeline']['symbol_period_s']
    
    past_symbols = np.array([h[0] for h in tx_history], dtype=np.int32)
    Nm_history = np.array([h[1] for h in tx_history], dtype=np.float64)
    n_history = len(tx_history)
    
    conc_at_da_ch = np.zeros_like(t_vec)
    conc_at_sero_ch = np.zeros_like(t_vec)
    conc_at_ctrl_ch = np.zeros_like(t_vec)  # CTRL is a signal-free reference.
    
    # Calculate all time offsets at once.
    # tx_history is stored oldest -> newest, so newest symbol is 1*Ts ago.
    k_indices = np.arange(n_history, 0, -1, dtype=np.int32)
    time_offsets = k_indices * Ts
    
    if mod == "MoSK":
        da_mask = (past_symbols == 0)
        sero_mask = ~da_mask
        
        if np.any(da_mask):
            da_Nm = Nm_history[da_mask]
            da_offsets = time_offsets[da_mask]
            da_residuals = finite_burst_concentration_batch_time(
                da_Nm, distance_da_m, t_vec, da_offsets, cfg, 'DA'
            )
            conc_at_da_ch = np.sum(da_residuals, axis=0)
        
        if np.any(sero_mask):
            sero_Nm = Nm_history[sero_mask]
            sero_offsets = time_offsets[sero_mask]
            sero_residuals = finite_burst_concentration_batch_time(
                sero_Nm, distance_sero_m, t_vec, sero_offsets, cfg, 'SERO'
            )
            conc_at_sero_ch = np.sum(sero_residuals, axis=0)
                
    elif mod.startswith("CSK"):
        target_channel = cfg['pipeline'].get('csk_target_channel', 'DA')

        nonzero_mask = Nm_history > 0
        if np.any(nonzero_mask):
            active_Nm = Nm_history[nonzero_mask]
            active_offsets = time_offsets[nonzero_mask]
            
            if target_channel == 'DA':
                residuals = finite_burst_concentration_batch_time(
                    active_Nm, distance_da_m, t_vec, active_offsets, cfg, 'DA'
                )
                conc_at_da_ch = np.sum(residuals, axis=0)
            else:  # SERO
                residuals = finite_burst_concentration_batch_time(
                    active_Nm, distance_sero_m, t_vec, active_offsets, cfg, 'SERO'
                )
                conc_at_sero_ch = np.sum(residuals, axis=0)
                    
    elif mod == "Hybrid":
        mol_type_bits = past_symbols >> 1

        da_mask = (mol_type_bits == 0) & (Nm_history > 0)
        if np.any(da_mask):
            da_amps = Nm_history[da_mask]
            da_offsets = time_offsets[da_mask]
            da_residuals = finite_burst_concentration_batch_time(
                da_amps, distance_da_m, t_vec, da_offsets, cfg, 'DA'
            )
            conc_at_da_ch = np.sum(da_residuals, axis=0)
        
        sero_mask = (mol_type_bits == 1) & (Nm_history > 0)
        if np.any(sero_mask):
            sero_amps = Nm_history[sero_mask]
            sero_offsets = time_offsets[sero_mask]
            sero_residuals = finite_burst_concentration_batch_time(
                sero_amps, distance_sero_m, t_vec, sero_offsets, cfg, 'SERO'
            )
            conc_at_sero_ch = np.sum(sero_residuals, axis=0)
    
    return conc_at_da_ch, conc_at_sero_ch, conc_at_ctrl_ch


def _single_symbol_currents(
    s_tx: int,
    tx_history: List[Tuple[int, float]],
    cfg: Dict[str, Any],
    rng: Generator,
    binding_state: Optional[Dict[str, float]] = None,
    *,
    binding_rng: Optional[Generator] = None,
    include_electrical_noise: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Optional[Dict[str, np.ndarray]]]:
    """Generate DA, SERO, and CTRL current traces for one symbol interval.

    The configured molecule budget is preserved in expectation across CSK
    levels. Emission noise is sampled from the selected level, after that
    energy-fair scaling. Optional ISI diagnostics remain in the concentration
    domain and do not alter the receiver physics.
    """

    binding_generator = binding_rng if binding_rng is not None else rng

    dt = cfg['sim']['dt_s']
    n_samples = _validate_sampling_budget(cfg, sequence_length=1)
    t_vec = np.arange(0, n_samples, dtype=float) * dt
    
    conc_at_da_ch = np.zeros(n_samples)
    conc_at_sero_ch = np.zeros(n_samples)
    conc_at_ctrl_ch = np.zeros(n_samples)  # Pure-noise reference.
    
    # Separate current-symbol and residual profiles support the ISI diagnostic.
    isi_da = np.zeros(n_samples)
    isi_sero = np.zeros(n_samples)
    sym_da = np.zeros(n_samples)
    sym_sero = np.zeros(n_samples)
    
    # Get channel-specific distances from the pipeline config, falling back to
    # the scalar anchor distance for channels omitted from the map.
    distance_da_m, distance_sero_m, distance_ctrl_m = _resolve_channel_distances_m(cfg)
    
    profile = str(cfg['pipeline'].get('channel_profile', 'tri')).lower()
    sero_active = profile in ('dual', 'tri')
    ctrl_active = profile == 'tri'

    mod = cfg['pipeline']['modulation']
    level_scheme = str(cfg['pipeline'].get('csk_level_scheme', 'uniform')).strip().lower().replace('-', '_')
    M_levels = max(int(cfg['pipeline'].get('csk_levels', 4)), 1)
    nm_per_symbol = _resolve_nm_per_symbol(cfg)

    def _csk_level_fraction(level_idx: int, M: int, scheme: str) -> float:
        if scheme == 'uniform':
            return (level_idx + 1) / float(M)
        if scheme in ('zero_based', 'legacy_zero'):
            return 0.0 if M <= 1 else (level_idx / float(M - 1))
        raise ValueError(f"Unknown csk_level_scheme: {scheme}")
    
    # Scale the peak so the mean nominal release across levels equals the
    # configured molecule budget.
    if mod == "Hybrid":
        amp_levels = [_csk_level_fraction(idx, 2, level_scheme) for idx in range(2)]
        mean_amp = float(np.mean(amp_levels)) if amp_levels else 1.0
        if mean_amp <= 0:
            mean_amp = 1.0
        Nm_peak = nm_per_symbol / mean_amp
    elif mod.startswith("CSK"):
        level_fracs = [_csk_level_fraction(level_idx, M_levels, level_scheme) for level_idx in range(M_levels)]
        mean_amp = float(np.mean(level_fracs)) if level_fracs else 1.0
        if mean_amp <= 0:
            mean_amp = 1.0
        Nm_peak = nm_per_symbol / mean_amp
    else:  # MoSK
        Nm_peak = nm_per_symbol
    
    Nm_peak = float(Nm_peak)

    # Map the transmitted symbol to its nominal release level.
    if mod == "MoSK":
        Nm_level = Nm_peak
        
    elif mod.startswith("CSK"):
        frac = _csk_level_fraction(int(s_tx), M_levels, level_scheme)
        Nm_level = Nm_peak * frac
        
    elif mod == "Hybrid":
        mol_type_bit = s_tx >> 1
        amp_bit = s_tx & 1
        frac = _csk_level_fraction(int(amp_bit), 2, level_scheme)
        Nm_level = Nm_peak * frac
        
    else:
        Nm_level = Nm_peak
    
    # Emission noise belongs to the realized level, not to the peak scaling factor.
    if cfg['pipeline'].get('enable_molecular_noise', True):
        Nm_actual = float(rng.poisson(lam=max(Nm_level, 0.0)))
    else:
        Nm_actual = float(Nm_level)
    
    if cfg['pipeline'].get('enable_isi', False):
        isi_memory = _resolve_isi_memory_symbols(cfg)
        
        relevant_history = tx_history[-isi_memory:] if len(tx_history) >= isi_memory else tx_history
        
        if relevant_history:
            isi_da, isi_sero, _ = _calculate_isi_vectorized(
                relevant_history, t_vec, cfg, 
                distance_da_m, distance_sero_m, distance_ctrl_m
            )
            conc_at_da_ch += isi_da
            conc_at_sero_ch += isi_sero
    
    # Propagate the realized release through the selected transmitter channel.
    if mod == "MoSK":
        if s_tx == 0:  # DA
            conc_da = finite_burst_concentration(Nm_actual, distance_da_m, t_vec, cfg, 'DA')
            conc_at_da_ch += conc_da
            sym_da += conc_da
        else:  # SERO
            if sero_active:
                conc_sero = finite_burst_concentration(Nm_actual, distance_sero_m, t_vec, cfg, 'SERO')
                conc_at_sero_ch += conc_sero
                sym_sero += conc_sero
            
    elif mod.startswith("CSK"):
        target_channel = cfg['pipeline'].get('csk_target_channel', 'DA')
        if Nm_actual > 0:
            if target_channel == 'DA':
                conc_da = finite_burst_concentration(Nm_actual, distance_da_m, t_vec, cfg, 'DA')
                conc_at_da_ch += conc_da
                sym_da += conc_da
            else:  # SERO
                if sero_active:
                    conc_sero = finite_burst_concentration(Nm_actual, distance_sero_m, t_vec, cfg, 'SERO')
                    conc_at_sero_ch += conc_sero
                    sym_sero += conc_sero
            
    elif mod == "Hybrid":
        mol_type_bit = s_tx >> 1
        if mol_type_bit == 0:  # DA
            conc_da = finite_burst_concentration(Nm_actual, distance_da_m, t_vec, cfg, 'DA')
            conc_at_da_ch += conc_da
            sym_da += conc_da
        else:  # SERO
            if sero_active:
                conc_sero = finite_burst_concentration(Nm_actual, distance_sero_m, t_vec, cfg, 'SERO')
                conc_at_sero_ch += conc_sero
                sym_sero += conc_sero
    
    # Binding state is channel-local; optional carry-over couples adjacent symbols.
    cfg_da = cfg.copy()
    cfg_da['N_apt'] = cfg.get('binding', {}).get('N_sites_da', cfg.get('N_apt'))
    # A stateless symbol is the declared occupancy-reset benchmark: every
    # receptor population begins with all sites unbound. Stateful ISI runs
    # instead receive the preceding symbol's terminal occupancy.
    init_da = binding_state.get('DA') if binding_state is not None else 0.0
    init_sero = binding_state.get('SERO') if binding_state is not None else 0.0
    init_ctrl = binding_state.get('CTRL') if binding_state is not None else 0.0

    bound_da_ch, _, _ = bernoulli_binding(
        conc_at_da_ch, 'DA', cfg_da, binding_generator, initial_bound=init_da
    )

    if sero_active:
        cfg_sero = cfg.copy()
        cfg_sero['N_apt'] = cfg.get('binding', {}).get('N_sites_sero', cfg.get('N_apt'))
        bound_sero_ch, _, _ = bernoulli_binding(
            conc_at_sero_ch, 'SERO', cfg_sero, binding_generator, initial_bound=init_sero
        )
    else:
        bound_sero_ch = np.zeros(n_samples)

    if ctrl_active:
        cfg_ctrl = cfg.copy()
        cfg_ctrl['N_apt'] = 0  # The CTRL channel has no selective aptamer sites.
        bound_ctrl_ch, _, _ = bernoulli_binding(
            conc_at_ctrl_ch, 'CTRL', cfg_ctrl, binding_generator, initial_bound=init_ctrl
        )
    else:
        bound_ctrl_ch = np.zeros(n_samples)
    if binding_state is not None:
        binding_state['DA'] = float(bound_da_ch[-1]) if bound_da_ch.size else 0.0
        binding_state['SERO'] = float(bound_sero_ch[-1]) if bound_sero_ch.size else 0.0
        binding_state['CTRL'] = float(bound_ctrl_ch[-1]) if bound_ctrl_ch.size else 0.0

    bound_sites_trio = np.vstack([bound_da_ch, bound_sero_ch, bound_ctrl_ch])
    collect_components = bool(cfg.get('pipeline', {}).get('_collect_noise_components', False))
    noise_cfg = cfg.get('noise', {})
    rho_noise_val = _resolve_noise_rho_alias(noise_cfg, default=0.9)
    oect_result = oect_trio(
        bound_sites_trio,
        nts=("DA", "SERO", "CTRL"),
        cfg=cfg,
        rng=rng,
        rho=rho_noise_val,
        return_components=collect_components,
        include_electrical_noise=include_electrical_noise,
    )

    if collect_components:
        currents_dict_raw, component_traces = cast(Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]], oect_result)
    else:
        currents_dict_raw = cast(Dict[str, np.ndarray], oect_result)
        component_traces = None

    currents_dict = currents_dict_raw

    # This diagnostic is a decision-window concentration-mass ratio. It is a
    # proxy for residual-channel burden, not an electrical energy ratio.
    if cfg.get('collect_isi_metrics', False):
        try:
            dt = cfg['sim']['dt_s']
            win_s = cfg['detection'].get('decision_window_s', cfg['pipeline']['symbol_period_s'])
            anchor_token = str(cfg['detection'].get('decision_window_anchor', 'start')).lower()
            tail_mode = anchor_token in ('tail', 'end')
            n_int = min(_window_sample_count(win_s, dt), n_samples)
            if n_int > 1:
                start = max(n_samples - n_int, 0) if tail_mode else 0
                if anchor_token == 'offset':
                    start = int(cfg['detection'].get('decision_window_start_samples', 0))
                end = start + n_int
                isi_mass = float(np.trapezoid(isi_da[start:end], dx=dt) + np.trapezoid(isi_sero[start:end], dx=dt))
                sym_mass = float(np.trapezoid(sym_da[start:end], dx=dt) + np.trapezoid(sym_sero[start:end], dx=dt))
                denom = max(sym_mass, 1e-30)
                ratio = isi_mass / denom
                metrics = cfg.setdefault('_metrics', {})
                lst = metrics.setdefault('isi_ratio_values', [])
                lst.append(ratio)
        except Exception:
            pass
    return currents_dict["DA"], currents_dict["SERO"], currents_dict["CTRL"], Nm_actual, component_traces


def run_sequence(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Simulate one configured symbol sequence and return auditable metrics.

    The input mapping is updated with resolved runtime values such as the
    decision window and automatic ISI depth. Callers that require immutable
    configuration records should pass a deep copy.
    """
    
    profile = str(cfg.get('pipeline', {}).get('channel_profile', 'tri')).lower()
    if profile in ('single', 'dual'):
        cfg['pipeline']['use_control_channel'] = False

    cfg.setdefault('detection', {})

    pipeline_flags = cfg.get('pipeline', {})
    enable_isi = bool(pipeline_flags.get('enable_isi', False))
    binding_cfg = cfg.get('binding', {})
    binding_stateful = bool(
        binding_cfg.get('stateful', pipeline_flags.get('binding_stateful', True))
    ) and enable_isi
    binding_state: Optional[Dict[str, float]] = None
    if binding_stateful:
        binding_state = {"DA": 0, "SERO": 0, "CTRL": 0}
    suppress_threshold_warnings = bool(pipeline_flags.get('_suppress_threshold_warnings', False))
    noise_only_mode = bool(pipeline_flags.get('_noise_only_run', False))
    if noise_only_mode:
        cfg['disable_progress'] = True

    collect_psd = bool(pipeline_flags.get('_collect_psd', False))
    
    mod = cfg['pipeline']['modulation']
    L = _positive_integer_count(cfg['pipeline']['sequence_length'], 'pipeline.sequence_length')
    # Leading symbols that build transport and receptor state but are not scored.
    warmup_symbols = _resolve_warmup_symbols(cfg['pipeline'], sequence_length=L)
    transport_boundary = resolve_transport_boundary(cfg)
    _validate_sampling_budget(cfg, sequence_length=L)
    (
        electrical_sample_rate_hz,
        electrical_samples_per_symbol,
        electrical_sequence_samples,
    ) = _validate_electrical_sampling_budget(cfg, sequence_length=L)
    rng_symbols, rng_release, rng_binding, rng_electrical = _spawn_sequence_rngs(
        cfg['pipeline'].get('random_seed')
    )

    detector_mode = str(cfg['pipeline'].get('detector_mode', 'zscore')).lower()
    if detector_mode not in ('zscore', 'raw', 'whitened'):
        detector_mode = 'zscore'
    cfg['pipeline']['detector_mode'] = detector_mode

    tx_history: List[Tuple[int, float]] = []
    subsymbol_errors = {'mosk': 0, 'csk': 0}
    thresholds_used: Dict[str, Any] = {}
    mosk_correct = 0 
    
    if mod == 'MoSK':
        alphabet_size = 2
    elif mod.startswith('CSK'):
        alphabet_size = _positive_integer_count(
            cfg['pipeline']['csk_levels'], 'pipeline.csk_levels'
        )
    elif mod == 'Hybrid':
        alphabet_size = 4
    else:
        raise ValueError(f"Unknown modulation: {mod}")

    tx_symbols_override = _resolve_tx_symbols_override(
        cfg['pipeline'],
        sequence_length=L,
        alphabet_size=alphabet_size,
    )
    if tx_symbols_override is None:
        tx_symbols = rng_symbols.integers(0, alphabet_size, size=L)
    else:
        tx_symbols = tx_symbols_override
    
    rx_symbols = np.zeros(L, dtype=int)
    stats_da = []
    stats_sero = []
    stats_charge_da: List[float] = []
    stats_charge_sero: List[float] = []
    stats_current_da: List[float] = []
    stats_current_sero: List[float] = []
    stats_csk_levels: Optional[Dict[int, RunningStat]] = None
    stats_csk_levels_legacy: Optional[List[List[float]]] = None
    stats_hybrid_amp: Optional[Dict[Tuple[str, int], RunningStat]] = None
    stats_hybrid_amp_legacy: Optional[List[List[float]]] = None
    stats_hybrid_mosk: Optional[Dict[Tuple[str, int], RunningStat]] = None
    stats_hybrid_amp_raw_by_class: Optional[Dict[Tuple[str, int], List[float]]] = None
    stats_hybrid_identity_raw_by_class: Optional[Dict[Tuple[str, int], List[float]]] = None
    if mod == "CSK":
        level_count = int(cfg.get('pipeline', {}).get('csk_levels', 4))
        if level_count <= 0:
            level_count = 1
        stats_csk_levels = defaultdict(RunningStat)
        # Retain list payloads alongside online summaries for notebook compatibility.
        stats_csk_levels_legacy = [[] for _ in range(level_count)]
    elif mod == "Hybrid":
        stats_hybrid_amp = defaultdict(RunningStat)
        stats_hybrid_amp_legacy = [[], []]
        stats_hybrid_mosk = defaultdict(RunningStat)
        hybrid_classes = (
            ('DA', 0),
            ('DA', 1),
            ('SERO', 0),
            ('SERO', 1),
        )
        stats_hybrid_amp_raw_by_class = {key: [] for key in hybrid_classes}
        stats_hybrid_identity_raw_by_class = {key: [] for key in hybrid_classes}
    constellation_points: List[Dict[str, float]] = []
    mosk_stats_raw: List[float] = []
    mosk_stats_z: List[float] = []
    mosk_stats_whitened: List[float] = []
    noise_charge_da_samples: List[float] = []
    noise_charge_sero_samples: List[float] = []
    noise_charge_diff_samples: List[float] = []
    noise_window_samples: List[float] = []

    component_names = ('thermal', 'flicker', 'drift')
    component_diff_samples: Dict[str, List[float]] = {}
    component_single_da_samples: Dict[str, List[float]] = {}
    component_single_sero_samples: Dict[str, List[float]] = {}
    if noise_only_mode:
        component_diff_samples = {name: [] for name in component_names}
        component_single_da_samples = {name: [] for name in component_names}
        component_single_sero_samples = {name: [] for name in component_names}

    # Keep the diagnostic accumulator on cfg because symbol generation receives
    # the shared runtime mapping rather than a separate metrics object.
    cfg['collect_isi_metrics'] = True
    metrics_ref = cfg.setdefault('_metrics', {})
    metrics_ref.setdefault('isi_ratio_values', [])
    
    q_eff_da = get_nt_params(cfg, 'DA')['q_eff_e']
    q_eff_sero = get_nt_params(cfg, 'SERO')['q_eff_e']

    # Resolve analytical charge-noise scales once per stationary sequence.
    detection_window_s = _resolve_decision_window(
        cfg,
        cfg['pipeline']['symbol_period_s'],
        cfg['sim']['dt_s']
    )
    # With the 'offset' anchor the signal and the electrical noise share the
    # interval [start, start + W] of each symbol. The electrical noise is
    # stationary, so the charge sigma still depends on W only.
    offset_window_mode = (
        str(cfg['detection'].get('decision_window_anchor', 'start')).lower() == 'offset'
    )
    offset_window_start_samples = (
        int(cfg['detection']['decision_window_start_samples']) if offset_window_mode else 0
    )
    offset_window_start_s = (
        float(cfg['detection']['decision_window_start_s']) if offset_window_mode else None
    )
    # Other anchors call the noise generator exactly as before (tail window).
    noise_window_kwargs: Dict[str, Any] = (
        {'window_start_s': offset_window_start_s} if offset_window_mode else {}
    )
    noise_components: Dict[str, Any] = {}
    sigma_da, sigma_sero = calculate_proper_noise_sigma(cfg, detection_window_s, components_out=noise_components)

    from copy import deepcopy
    cfg_mosk = deepcopy(cfg)
    # Hybrid's molecule-type branch uses the same single-ended statistic as MoSK.
    cfg_mosk['pipeline']['modulation'] = 'MoSK'
    cfg_mosk['pipeline']['use_control_channel'] = False
    noise_components_mosk: Dict[str, Any] = {}
    sigma_da_mosk, sigma_sero_mosk = calculate_proper_noise_sigma(
        cfg_mosk, detection_window_s, components_out=noise_components_mosk
    )

    noise_cfg = cfg.get('noise', {})
    use_ctrl = bool(cfg['pipeline'].get('use_control_channel', True))
    ctrl_reference_gain = _resolve_ctrl_reference_gain(cfg)

    # Detector normalization comes from the same PSD-integrated covariance used
    # to synthesize the sequence record. Scalar rho values remain configuration
    # fallbacks only when covariance metadata is unavailable.
    rho_pre_fallback = float(
        np.clip(_resolve_noise_rho_alias(noise_cfg, default=0.9), -0.999, 0.999)
    )
    rho_pre = float(
        noise_components.get(
            'rho_pre_ctrl_total_covariance',
            noise_components.get('rho_pre_ctrl', rho_pre_fallback),
        )
    )
    rho_post_default = 0.5 if use_ctrl else 0.0
    rho_post_fallback = _resolve_post_ctrl_rho(
        cfg, noise_cfg, cfg['pipeline'], rho_pre, default=rho_post_default
    )
    rho_post = float(
        noise_components.get(
            'rho_post_ctrl_total_covariance',
            noise_components.get('rho_post_ctrl', rho_post_fallback),
        )
    )
    if mod == 'MoSK':
        rho_for_diff = rho_pre
    else:
        rho_for_diff = rho_post if use_ctrl else rho_pre

    rho_for_diff = max(-1.0, min(1.0, rho_for_diff))
    rho_cc_base = rho_post if use_ctrl else rho_pre

    sigma_diff = float(noise_components.get('sigma_diff_charge', float('nan')))
    if not (math.isfinite(sigma_diff) and sigma_diff > 0.0):
        var_diff = (sigma_da * sigma_da +
                    sigma_sero * sigma_sero -
                    2.0 * rho_for_diff * sigma_da * sigma_sero)
        sigma_diff = float(math.sqrt(max(var_diff, 0.0)))

    sigma_diff_mosk = float(
        noise_components_mosk.get(
            'sigma_mosk_stat_charge',
            noise_components_mosk.get('sigma_diff_charge', float('nan')),
        )
    )
    if not (math.isfinite(sigma_diff_mosk) and sigma_diff_mosk > 0.0):
        sigma_diff_mosk = float(math.sqrt(max(
            sigma_da_mosk*sigma_da_mosk + sigma_sero_mosk*sigma_sero_mosk
            - 2.0 * rho_pre * sigma_da_mosk * sigma_sero_mosk,
            0.0
        )))

    frozen_noise = cfg['pipeline'].get('_frozen_noise')
    if isinstance(frozen_noise, dict):
        detection_window_s = float(frozen_noise.get('detection_window_s', detection_window_s))
        cfg.setdefault('detection', {})['decision_window_s'] = detection_window_s
        sigma_da = float(frozen_noise.get('sigma_da', sigma_da))
        sigma_sero = float(frozen_noise.get('sigma_sero', sigma_sero))
        sigma_diff = float(frozen_noise.get('sigma_diff', sigma_diff))
        sigma_diff_mosk = float(frozen_noise.get('sigma_diff_mosk', sigma_diff_mosk))
        rho_for_diff = float(frozen_noise.get('rho_for_diff', rho_for_diff))
        rho_override = frozen_noise.get('rho_cc')
        if rho_override is not None:
            rho_cc_base = float(rho_override)
        noise_components = dict(frozen_noise.get('noise_components', noise_components))

    rho_cc = max(-1.0, min(1.0, rho_cc_base))
    rho_between_used_result = _finite_float_or_none(
        noise_components.get('rho_post_ctrl_total_covariance')
    )
    if rho_between_used_result is None:
        rho_between_used_result = _finite_float_or_none(noise_components.get('rho_post_ctrl'))
    if rho_between_used_result is None:
        rho_between_used_result = _finite_float_or_none(
            cfg['pipeline'].get('rho_between_channels_after_ctrl_used')
        )
    if isinstance(frozen_noise, dict) and mod in ("CSK", "Hybrid") and use_ctrl:
        rho_between_used_result = rho_cc
    if rho_between_used_result is None:
        rho_between_used_result = float('nan')

    sigma_da_measured = float('nan')
    sigma_sero_measured = float('nan')
    sigma_diff_charge_measured = float('nan')
    sigma_single_measured = float('nan')
    rho_measured = float('nan')
    noise_sample_size = float('nan')
    psd_payload: Optional[Dict[str, Any]] = None

    electrical_psd_spec, electrical_psd_metadata = _build_electrical_psd_spec(cfg)
    electrical_correlations = _resolve_component_correlation_matrices(cfg)
    if deterministic_mode_enabled(cfg):
        electrical_noise_charges_C = np.zeros((L, 3), dtype=float)
        electrical_component_charges_C = {
            component: np.zeros((L, 3), dtype=float)
            for component in NOISE_COMPONENTS
        }
    else:
        sequence_noise = generate_sequence_noise_charges(
            electrical_psd_spec,
            n_symbols=L,
            symbol_duration_s=float(cfg['pipeline']['symbol_period_s']),
            decision_window_s=float(detection_window_s),
            sample_rate_hz=electrical_sample_rate_hz,
            correlations=electrical_correlations,
            rng=rng_electrical,
            **noise_window_kwargs,
        )
        electrical_noise_charges_C = np.asarray(
            sequence_noise.total_charges_C, dtype=float
        )
        electrical_component_charges_C = {
            component: np.asarray(
                sequence_noise.component_charges_C[component], dtype=float
            )
            for component in NOISE_COMPONENTS
        }

    def _empirical_correlation(left: np.ndarray, right: np.ndarray) -> float:
        left_array = np.asarray(left, dtype=float)
        right_array = np.asarray(right, dtype=float)
        finite = np.isfinite(left_array) & np.isfinite(right_array)
        if int(np.count_nonzero(finite)) < 2:
            return float('nan')
        left_finite = left_array[finite]
        right_finite = right_array[finite]
        if np.std(left_finite) <= 0.0 or np.std(right_finite) <= 0.0:
            return float('nan')
        return float(np.corrcoef(left_finite, right_finite)[0, 1])

    # Generated-noise diagnostics cover the scored symbols only.
    scored_noise_charges_C = electrical_noise_charges_C[warmup_symbols:]
    rho_da_ctrl_generated = _empirical_correlation(
        scored_noise_charges_C[:, 0], scored_noise_charges_C[:, 2]
    )
    rho_sero_ctrl_generated = _empirical_correlation(
        scored_noise_charges_C[:, 1], scored_noise_charges_C[:, 2]
    )
    rho_signal_ctrl_generated = float(
        np.nanmean([rho_da_ctrl_generated, rho_sero_ctrl_generated])
    ) if np.any(np.isfinite([rho_da_ctrl_generated, rho_sero_ctrl_generated])) else float('nan')
    rho_cc_generated = _empirical_correlation(
        scored_noise_charges_C[:, 0]
        - ctrl_reference_gain * scored_noise_charges_C[:, 2],
        scored_noise_charges_C[:, 1]
        - ctrl_reference_gain * scored_noise_charges_C[:, 2],
    )

    isi_ratio_count_before = len(metrics_ref.get('isi_ratio_values', []))

    for i, s_tx in enumerate(tqdm(tx_symbols, desc=f"Simulating {mod}", disable=cfg.get('disable_progress', False))):
        if warmup_symbols and i == warmup_symbols:
            # Warm-up symbols only build transport history and receptor state.
            # Drop every statistic gathered from them; the per-symbol arrays
            # (symbols, constellation, MoSK statistics) keep their full length.
            for samples in (
                stats_da, stats_sero,
                stats_charge_da, stats_charge_sero,
                stats_current_da, stats_current_sero,
                noise_charge_da_samples, noise_charge_sero_samples,
                noise_charge_diff_samples, noise_window_samples,
            ):
                samples.clear()
            for grouped in (
                component_diff_samples,
                component_single_da_samples,
                component_single_sero_samples,
                stats_hybrid_amp_raw_by_class,
                stats_hybrid_identity_raw_by_class,
            ):
                for samples in (grouped or {}).values():
                    samples.clear()
            for legacy in (stats_csk_levels_legacy, stats_hybrid_amp_legacy):
                for samples in (legacy or []):
                    samples.clear()
            for running in (stats_csk_levels, stats_hybrid_amp, stats_hybrid_mosk):
                if running is not None:
                    running.clear()
            subsymbol_errors['mosk'] = 0
            subsymbol_errors['csk'] = 0
            mosk_correct = 0

        ig, ia, ic, Nm_realised, component_traces = _single_symbol_currents(
            int(s_tx),
            tx_history,
            cfg,
            rng_release,
            binding_state=binding_state,
            binding_rng=rng_binding,
            include_electrical_noise=False,
        )
        tx_history.append((s_tx, Nm_realised))
        
        dt = cfg['sim']['dt_s']

        n_total_samples = len(ig)
        n_detect_samples = min(_window_sample_count(detection_window_s, dt), n_total_samples)

        if n_detect_samples <= 1:
            raise ValueError(
                "Detection window is undersampled: "
                f"decision_window_s={detection_window_s:g}, dt_s={dt:g}, "
                f"n_detect_samples={n_detect_samples}. Reduce dt_s or increase symbol_period_s/decision_window_s."
            )
        
        anchor_token = str(cfg['detection'].get('decision_window_anchor', 'start')).lower()
        tail_mode = anchor_token in ('tail', 'end')
        offset_mode = anchor_token == 'offset'

        use_ctrl = bool(cfg['pipeline'].get('use_control_channel', True))
        # MoSK remains single-ended; CSK and Hybrid amplitude statistics follow
        # the configured CTRL-referenced receiver path.
        subtract_for_q = (mod != "MoSK") and use_ctrl

        sig_da = (ig - ctrl_reference_gain * ic) if subtract_for_q else ig
        sig_sero = (ia - ctrl_reference_gain * ic) if subtract_for_q else ia
        start_idx = max(n_total_samples - n_detect_samples, 0) if tail_mode else 0
        end_idx = n_total_samples if tail_mode else n_detect_samples
        if end_idx <= start_idx:
            start_idx = 0
            end_idx = min(n_detect_samples, n_total_samples)
        if offset_mode:
            # The offset window is validated to lie on the grid, so its sample
            # count is rounded; truncation can drop the last sample.
            n_detect_samples = min(int(round(detection_window_s / dt)), n_total_samples)
            start_idx = offset_window_start_samples
            end_idx = start_idx + n_detect_samples
            if end_idx > n_total_samples:
                raise ValueError(
                    "Offset decision window exceeds the symbol: "
                    f"start_samples={start_idx}, window_samples={n_detect_samples}, "
                    f"symbol_samples={n_total_samples}."
                )

        if collect_psd and psd_payload is None and n_total_samples >= 2:
            freq = np.fft.rfftfreq(n_total_samples, d=dt)

            def _series_to_psd(series: np.ndarray) -> np.ndarray:
                series = np.asarray(series, dtype=float)
                if series.size < 2:
                    return np.zeros(freq.shape, dtype=float)
                series = series - np.mean(series)
                spectrum = np.fft.rfft(series)
                # Periodogram scaling yields one-sided current PSD in A^2/Hz.
                psd = (np.abs(spectrum) ** 2) * dt / float(series.size)
                return psd

            psd_payload = {
                "frequency_hz": freq.tolist(),
                "total_diff": _series_to_psd(sig_da - sig_sero).tolist(),
                "total_da": _series_to_psd(sig_da).tolist(),
                "total_sero": _series_to_psd(sig_sero).tolist(),
            }

            if component_traces:
                for name, comp in component_traces.items():
                    if comp is None:
                        continue
                    comp_arr = np.asarray(comp)
                    if comp_arr.ndim != 2 or comp_arr.shape[0] < 2:
                        continue
                    comp_da = comp_arr[0]
                    comp_sero = comp_arr[1]
                    comp_ctrl = comp_arr[2] if comp_arr.shape[0] >= 3 else 0.0
                    comp_da_sig = (
                        comp_da - ctrl_reference_gain * comp_ctrl
                        if subtract_for_q else comp_da
                    )
                    comp_sero_sig = (
                        comp_sero - ctrl_reference_gain * comp_ctrl
                        if subtract_for_q else comp_sero
                    )
                    psd_payload[f"{name}_da"] = _series_to_psd(comp_da_sig).tolist()
                    psd_payload[f"{name}_sero"] = _series_to_psd(comp_sero_sig).tolist()
                    psd_payload[f"{name}_diff"] = _series_to_psd(comp_da_sig - comp_sero_sig).tolist()

        noise_charge_triplet = electrical_noise_charges_C[i]
        noise_charge_da = float(noise_charge_triplet[0])
        noise_charge_sero = float(noise_charge_triplet[1])
        noise_charge_ctrl = float(noise_charge_triplet[2])
        detector_noise_da = (
            noise_charge_da - ctrl_reference_gain * noise_charge_ctrl
            if subtract_for_q else noise_charge_da
        )
        detector_noise_sero = (
            noise_charge_sero - ctrl_reference_gain * noise_charge_ctrl
            if subtract_for_q else noise_charge_sero
        )
        q_da = _rectangular_charge(sig_da, start_idx, end_idx, dt) + detector_noise_da
        q_sero = _rectangular_charge(sig_sero, start_idx, end_idx, dt) + detector_noise_sero
        window_samples = max(end_idx - start_idx, 1)
        window_s = window_samples * dt
        mean_i_da = q_da / window_s if window_s > 0 else 0.0
        mean_i_sero = q_sero / window_s if window_s > 0 else 0.0

        if noise_only_mode:
            noise_charge_da_samples.append(q_da)
            noise_charge_sero_samples.append(q_sero)
            noise_charge_diff_samples.append(q_da - q_sero)
            noise_window_samples.append(window_s)

            for name in component_names:
                component_triplet = electrical_component_charges_C[name][i]
                comp_charge_da_single = float(component_triplet[0])
                comp_charge_sero_single = float(component_triplet[1])
                comp_charge_ctrl = float(component_triplet[2])
                comp_charge_da = (
                    comp_charge_da_single - ctrl_reference_gain * comp_charge_ctrl
                    if subtract_for_q else comp_charge_da_single
                )
                comp_charge_sero = (
                    comp_charge_sero_single - ctrl_reference_gain * comp_charge_ctrl
                    if subtract_for_q else comp_charge_sero_single
                )
                component_diff_samples.setdefault(name, []).append(
                    comp_charge_da - comp_charge_sero
                )
                component_single_da_samples.setdefault(name, []).append(
                    comp_charge_da_single
                )
                component_single_sero_samples.setdefault(name, []).append(
                    comp_charge_sero_single
                )

        constellation_points.append({
            "symbol_index": float(i),
            "symbol_tx": float(s_tx),
            "q_da": q_da,
            "q_sero": q_sero,
            "use_ctrl": 1.0 if use_ctrl else 0.0,
            "subtract_ctrl": 1.0 if subtract_for_q else 0.0,
        })

        # Optional heuristic tail cancellation. This post-detection correction is
        # separate from the physical ISI channel model and is disabled by default.
        if cfg['pipeline'].get('enable_isi_equalizer', False) and len(tx_history) > 1:
            K = cfg['pipeline'].get('isi_equalizer_taps', 3)  # 3-tap default
            alpha = cfg['pipeline'].get('isi_equalizer_alpha', 0.1)  # 10% cancellation
            
            recent_history = tx_history[:-1][-K:]
            
            for hist_symbol, hist_Nm in recent_history:
                isi_factor = alpha * (hist_Nm / cfg['pipeline']['Nm_per_symbol'])
                
                if hist_symbol == 0:  # Previous DA transmission
                    q_da -= isi_factor * abs(q_da)  # Subtract DA ISI
                else:  # Previous SERO transmission  
                    q_sero -= isi_factor * abs(q_sero)  # Subtract SERO ISI
        
        if mod == 'MoSK':
            # Use the same statistic family employed during calibration (sign-aware difference).
            q_eff_da = get_nt_params(cfg, 'DA')['q_eff_e']
            q_eff_sero = get_nt_params(cfg, 'SERO')['q_eff_e']
            sign_da = 1.0 if q_eff_da >= 0 else -1.0
            sign_sero = 1.0 if q_eff_sero >= 0 else -1.0

            raw_stat = (sign_da * q_da) - (sign_sero * q_sero)
            sigma_norm = sigma_diff if sigma_diff > 1e-15 else 1e-15
            stat_zscore = raw_stat / sigma_norm
            # In 1-D the whitened statistic collapses to the z-score.
            stat_whitened = stat_zscore

            if detector_mode == 'raw':
                decision_stat = raw_stat
            elif detector_mode == 'whitened':
                decision_stat = stat_whitened
            else:
                decision_stat = stat_zscore

            mosk_stats_raw.append(raw_stat)
            mosk_stats_z.append(stat_zscore)
            mosk_stats_whitened.append(stat_whitened)

            # Honor comparator direction saved by calibration (default to '>')
            threshold = float(cfg['pipeline'].get('mosk_threshold', 0.0))
            if 'mosk_comparator' in cfg['pipeline']:
                comparator = str(cfg['pipeline']['mosk_comparator'])
            else:
                comparator = '>'
                if i == 0 and not suppress_threshold_warnings:
                    logger.warning(
                        "MoSK comparator flag missing; falling back to default ('>'). "
                        "Recalibrate thresholds to persist mosk_comparator."
                    )
            if comparator not in ('<', '>'):
                if i == 0 and not suppress_threshold_warnings:
                    logger.warning(f"MoSK comparator '{comparator}' unsupported; defaulting to '>'.")
                comparator = '>'
            if comparator == '>':
                s_rx = 0 if decision_stat > threshold else 1  # DA when stat exceeds threshold
            else:
                s_rx = 0 if decision_stat < threshold else 1
            rx_symbols[i] = s_rx
            
            # Emit scale diagnostics once; unit mistakes otherwise produce
            # plausible-looking but unusable calibrated thresholds.
            if i == 0 and not suppress_threshold_warnings:
                stat_magnitude = abs(decision_stat)
                charge_magnitude = max(abs(q_da), abs(q_sero))

                if detector_mode == 'raw':
                    ref_scale = max(charge_magnitude * 10.0, 1e-21)
                    threshold_ref_scale = ref_scale
                else:
                    ref_scale = 50.0  # High-SNR dimensionless statistics can legitimately exceed 10.
                    threshold_ref_scale = 10.0

                if stat_magnitude > ref_scale:
                    logger.warning(
                        f"MoSK decision statistic suspiciously large: {decision_stat:.2e} "
                        f"vs expected scale ~{ref_scale:.1f}. Check for normalization error."
                    )

                threshold_magnitude = abs(threshold)
                if threshold_magnitude > threshold_ref_scale:
                    logger.warning(
                        f"MoSK threshold suspiciously large: {threshold:.2e} "
                        f"vs expected scale ~{threshold_ref_scale:.1f}. Check for units."
                    )

                logger.info(
                    f"MoSK decision ({detector_mode}): stat={decision_stat:.2e}, "
                    f"thresh={threshold:.2e}, charges=[{q_da:.2e}, {q_sero:.2e}]"
                )

            if s_tx == 0:
                stats_da.append(decision_stat)
                stats_charge_da.append(q_da)
                stats_current_da.append(mean_i_da)
            else:
                stats_sero.append(decision_stat)
                stats_charge_sero.append(q_sero)
                stats_current_sero.append(mean_i_sero)
          
        elif mod == 'CSK':
            M = cfg['pipeline']['csk_levels']
            target_channel = cfg['pipeline'].get('csk_target_channel', 'DA')
            combiner_cfg = cfg['pipeline'].get('csk_combiner', 'zscore')
            combiner = cfg['pipeline'].get('csk_selected_combiner', combiner_cfg)  # Use selected if present
            use_dual = bool(cfg['pipeline'].get('csk_dual_channel', True))
            leakage = _unit_interval_float(cfg['pipeline'].get('csk_leakage_frac', 0.0), 'pipeline.csk_leakage_frac')

            use_ctrl = bool(cfg['pipeline'].get('use_control_channel', True))
            sig_da = (ig - ctrl_reference_gain * ic) if use_ctrl else ig
            sig_sero = (ia - ctrl_reference_gain * ic) if use_ctrl else ia

            # Integrate the signal on the molecular grid and inject the one
            # sequence-level electrical-noise charge exactly once.
            if tail_mode or offset_mode:
                csk_start = start_idx
                csk_end = end_idx
            else:
                tail = float(cfg['pipeline'].get('csk_tail_fraction', 1.0))
                tail = min(max(tail, 0.1), 1.0)
                csk_start = int((1.0 - tail) * n_detect_samples)
                csk_start = max(csk_start, 0)
                csk_end = n_detect_samples
            q_da = _rectangular_charge(sig_da, csk_start, csk_end, dt) + detector_noise_da
            q_sero = _rectangular_charge(sig_sero, csk_start, csk_end, dt) + detector_noise_sero
            tail_samples = max(csk_end - csk_start, 0)
            tail_window_s = max(tail_samples * dt, dt)
            mean_i_da = q_da / tail_window_s if tail_window_s > 0 else 0.0
            mean_i_sero = q_sero / tail_window_s if tail_window_s > 0 else 0.0

            primary_is_da = target_channel.upper() == 'DA'
            primary_charge = q_da if primary_is_da else q_sero
            primary_current = mean_i_da if primary_is_da else mean_i_sero
            stat_raw = primary_charge

            if use_dual:
                stat_zscore = _csk_dual_channel_Q(
                    q_da=q_da, q_sero=q_sero,
                    sigma_da=sigma_da, sigma_sero=sigma_sero,
                    rho_cc=rho_cc, combiner=combiner, leakage_frac=leakage,
                    target=target_channel,
                    cfg=cfg
                )
                stat_whitened = _csk_dual_channel_Q(
                    q_da=q_da, q_sero=q_sero,
                    sigma_da=sigma_da, sigma_sero=sigma_sero,
                    rho_cc=rho_cc, combiner='whitened', leakage_frac=leakage,
                    target=target_channel,
                    cfg=cfg
                )
            else:
                sigma_primary = sigma_da if primary_is_da else sigma_sero
                sigma_primary = max(sigma_primary, 1e-15)
                stat_zscore = primary_charge / sigma_primary
                stat_whitened = stat_zscore

            stat_map = {
                'raw': stat_raw,
                'zscore': stat_zscore,
                'whitened': stat_whitened
            }
            decision_stat = stat_map.get(detector_mode, stat_zscore)

            threshold_key = f'csk_thresholds_{target_channel.lower()}'
            thresholds = cfg['pipeline'].get(threshold_key, [])
            if not thresholds:
                logger.warning(f"CSK thresholds missing for {threshold_key}. Symbol detection will default to level 0.")

            # Calibration orientation takes precedence over the q_eff-sign fallback.
            q_eff_target = get_nt_params(cfg, target_channel)['q_eff_e']
            if 'csk_thresholds_increasing' in cfg['pipeline']:
                increasing = bool(cfg['pipeline']['csk_thresholds_increasing'])
            else:
                increasing = True if q_eff_target > 0 else False
                if i == 0 and not suppress_threshold_warnings:
                    logger.warning(
                        "CSK orientation flag missing; falling back to q_eff sign. "
                        "Recalibrate thresholds to persist csk_thresholds_increasing."
                    )

            s_rx = 0
            for thresh in thresholds:
                if increasing:
                    if decision_stat > thresh:
                        s_rx += 1
                    else:
                        break
                else:
                    if decision_stat < thresh:
                        s_rx += 1
                    else:
                        break
            rx_symbols[i] = s_rx

            if s_tx < M/2:
                stats_da.append(decision_stat)
                stats_charge_da.append(primary_charge)
                stats_current_da.append(primary_current)
            else:
                stats_sero.append(decision_stat)
                stats_charge_sero.append(primary_charge)
                stats_current_sero.append(primary_current)

            true_level = int(s_tx)
            if stats_csk_levels is not None:
                stats_csk_levels[true_level].update(float(decision_stat))
            if stats_csk_levels_legacy is not None:
                try:
                    stats_csk_levels_legacy[true_level].append(float(decision_stat))
                except (ValueError, IndexError):
                    pass

            # Record the resolved detector contract once per sequence.
            if i == 0:
                cb = cfg['pipeline'].get('csk_selected_combiner', combiner)
                logger.info(
                    f"CSK combiner={cb}, dual={use_dual}, mode={detector_mode}, "
                    f"sigma=[{sigma_da:.2e},{sigma_sero:.2e}], rho_cc={rho_cc:+.2f}, "
                    f"increasing={increasing}, leakage={leakage:.2f}, stat={decision_stat:.2e}"
                )

        elif mod == 'Hybrid':
            # Use the calibration decision window for the molecule-type branch.
            if tail_mode or offset_mode:
                raw_start = start_idx
                raw_end = end_idx
            else:
                tail = float(cfg['pipeline'].get('csk_tail_fraction', 1.0))
                tail = min(max(tail, 0.1), 1.0)
                raw_start = int((1.0 - tail) * n_detect_samples)
                raw_start = max(raw_start, 0)
                raw_end = n_detect_samples

            q_da_raw = (
                _rectangular_charge(ig, raw_start, raw_end, dt) + noise_charge_da
            )
            q_sero_raw = (
                _rectangular_charge(ia, raw_start, raw_end, dt) + noise_charge_sero
            )
            tail_samples = max(raw_end - raw_start, 0)
            tail_window_s = max(tail_samples * dt, dt)
            mean_i_da_raw = q_da_raw / tail_window_s if tail_window_s > 0 else 0.0
            mean_i_sero_raw = q_sero_raw / tail_window_s if tail_window_s > 0 else 0.0

            sign_da = 1.0 if q_eff_da >= 0 else -1.0
            sign_sero = 1.0 if q_eff_sero >= 0 else -1.0
            raw_stat_mosk = (sign_da * q_da_raw) - (sign_sero * q_sero_raw)
            sigma_norm_mosk = sigma_diff_mosk if sigma_diff_mosk > 1e-15 else 1e-15
            zscore_mosk = raw_stat_mosk / sigma_norm_mosk
            whitened_mosk = zscore_mosk

            if detector_mode == 'raw':
                decision_stat_mosk = raw_stat_mosk
            elif detector_mode == 'whitened':
                decision_stat_mosk = whitened_mosk
            else:
                decision_stat_mosk = zscore_mosk

            threshold_mosk = float(cfg['pipeline'].get('mosk_threshold', 0.0))
            comparator = str(cfg['pipeline'].get('mosk_comparator', '>'))
            if comparator == '>':
                b_hat = 0 if (decision_stat_mosk > threshold_mosk) else 1
            else:
                b_hat = 0 if (decision_stat_mosk < threshold_mosk) else 1

            use_ctrl = bool(cfg['pipeline'].get('use_control_channel', True))

            sig_da_amp = (ig - ctrl_reference_gain * ic) if use_ctrl else ig
            sig_sero_amp = (ia - ctrl_reference_gain * ic) if use_ctrl else ia
            amplitude_noise_da = (
                noise_charge_da - ctrl_reference_gain * noise_charge_ctrl
                if use_ctrl else noise_charge_da
            )
            amplitude_noise_sero = (
                noise_charge_sero - ctrl_reference_gain * noise_charge_ctrl
                if use_ctrl else noise_charge_sero
            )
            q_da_amp = (
                _rectangular_charge(sig_da_amp, raw_start, raw_end, dt)
                + amplitude_noise_da
            )
            q_sero_amp = (
                _rectangular_charge(sig_sero_amp, raw_start, raw_end, dt)
                + amplitude_noise_sero
            )
            target = 'DA' if b_hat == 0 else 'SERO'
            if target == 'DA':
                q_sel = q_da_amp
                sigma_sel = sigma_da
            else:
                q_sel = q_sero_amp
                sigma_sel = sigma_sero
            sigma_sel = sigma_sel if math.isfinite(sigma_sel) and sigma_sel > 0 else 1e-30
            stat_raw_amp = q_sel
            stat_zscore_amp = q_sel / sigma_sel
            stat_whitened_amp = stat_zscore_amp

            stat_map_amp = {
                'raw': stat_raw_amp,
                'zscore': stat_zscore_amp,
                'whitened': stat_whitened_amp
            }
            decision_stat_amp = stat_map_amp.get(detector_mode, stat_zscore_amp)

            # Apply the threshold and orientation saved by amplitude calibration.
            if b_hat == 0:
                tau = float(cfg['pipeline'].get('hybrid_threshold_da', 0.0))
                inc_key = 'hybrid_threshold_da_increasing'
            else:
                tau = float(cfg['pipeline'].get('hybrid_threshold_sero', 0.0))
                inc_key = 'hybrid_threshold_sero_increasing'

            if inc_key in cfg['pipeline']:
                inc = bool(cfg['pipeline'][inc_key])
            else:
                q_eff_sel = q_eff_da if b_hat == 0 else q_eff_sero
                inc = True if q_eff_sel >= 0 else False
                if i == 0 and not suppress_threshold_warnings:
                    logger.warning(
                        f"Hybrid amplitude orientation flag missing; falling back to q_eff sign (increasing={inc}). "
                        "Recalibrate thresholds to persist hybrid_threshold_*_increasing."
                    )
            l_hat = 1 if ((decision_stat_amp > tau) if inc else (decision_stat_amp < tau)) else 0

            s_rx = (b_hat << 1) | l_hat
            rx_symbols[i] = s_rx

            # Condition diagnostics on the transmitted class, not the decoded class.
            true_mol_bit = (s_tx >> 1)
            if true_mol_bit == 0:
                stats_da.append(decision_stat_mosk)
                stats_charge_da.append(q_da_raw)
                stats_current_da.append(mean_i_da_raw)
            else:
                stats_sero.append(decision_stat_mosk)
                stats_charge_sero.append(q_sero_raw)
                stats_current_sero.append(mean_i_sero_raw)

            true_mol_bit = int(s_tx >> 1)
            true_amp_bit = int(s_tx & 1)
            mol_label = 'DA' if true_mol_bit == 0 else 'SERO'
            if stats_hybrid_mosk is not None:
                stats_hybrid_mosk[(mol_label, true_amp_bit)].update(float(decision_stat_mosk))
            if stats_hybrid_identity_raw_by_class is not None:
                stats_hybrid_identity_raw_by_class[(mol_label, true_amp_bit)].append(
                    float(decision_stat_mosk)
                )
            true_amp_charge = q_da_amp if true_mol_bit == 0 else q_sero_amp
            true_amp_sigma = sigma_da if true_mol_bit == 0 else sigma_sero
            true_amp_sigma = (
                true_amp_sigma
                if math.isfinite(true_amp_sigma) and true_amp_sigma > 0.0
                else 1e-30
            )
            true_amp_stat_map = {
                'raw': true_amp_charge,
                'zscore': true_amp_charge / true_amp_sigma,
                'whitened': true_amp_charge / true_amp_sigma,
            }
            if stats_hybrid_amp_raw_by_class is not None:
                stats_hybrid_amp_raw_by_class[(mol_label, true_amp_bit)].append(
                    float(true_amp_stat_map.get(detector_mode, true_amp_stat_map['zscore']))
                )
            # Only record amplitude statistics when MoSK is correct; the amplitude
            # detector is evaluated on the b_hat-selected axis.
            if b_hat == true_mol_bit:
                if stats_hybrid_amp is not None:
                    stats_hybrid_amp[(mol_label, true_amp_bit)].update(float(decision_stat_amp))
                if stats_hybrid_amp_legacy is not None:
                    try:
                        stats_hybrid_amp_legacy[true_amp_bit].append(float(decision_stat_amp))
                    except (ValueError, IndexError):
                        pass
            # Track molecule-type errors separately from amplitude errors exposed
            # only when the molecule-type branch is correct.
            if b_hat != true_mol_bit:
                subsymbol_errors['mosk'] += 1
            else:
                mosk_correct += 1                # Count symbols that pass MoSK and expose CSK
                if l_hat != true_amp_bit:
                    subsymbol_errors['csk'] += 1

    if noise_only_mode:
        arr_da = np.asarray(noise_charge_da_samples, dtype=float)
        arr_sero = np.asarray(noise_charge_sero_samples, dtype=float)
        arr_diff = np.asarray(noise_charge_diff_samples, dtype=float)
        arr_win = np.asarray(noise_window_samples, dtype=float)

        def _finite_std_local(values: np.ndarray) -> float:
            finite = values[np.isfinite(values)]
            if finite.size >= 2:
                return float(np.std(finite, ddof=1))
            return float('nan')

        sigma_da_measured = _finite_std_local(arr_da)
        sigma_sero_measured = _finite_std_local(arr_sero)
        sigma_diff_charge_measured = _finite_std_local(arr_diff)
        if np.isfinite(sigma_da_measured) and np.isfinite(sigma_sero_measured):
            sigma_single_measured = float(math.sqrt(max((sigma_da_measured ** 2 + sigma_sero_measured ** 2) / 2.0, 0.0)))
        else:
            sigma_single_measured = float('nan')
        finite_mask = np.isfinite(arr_da) & np.isfinite(arr_sero)
        if finite_mask.sum() >= 2:
            try:
                rho_measured = float(np.corrcoef(arr_da[finite_mask], arr_sero[finite_mask])[0, 1])
            except (FloatingPointError, ValueError):
                rho_measured = float('nan')
        else:
            rho_measured = float('nan')
        noise_sample_size = float(finite_mask.sum())
        mean_window = float(np.nanmedian(arr_win)) if arr_win.size else float('nan')
        if np.isfinite(mean_window) and mean_window > 0.0 and np.isfinite(sigma_diff_charge_measured):
            sigma_diff_current_measured = sigma_diff_charge_measured / mean_window
        else:
            sigma_diff_current_measured = float('nan')

        component_sigma_diff: Dict[str, float] = {}
        component_sigma_single: Dict[str, float] = {}
        for name in component_names:
            diff_list = component_diff_samples.get(name, [])
            da_list = component_single_da_samples.get(name, [])
            sero_list = component_single_sero_samples.get(name, [])
            diff_arr = np.asarray(diff_list, dtype=float)
            da_arr = np.asarray(da_list, dtype=float)
            sero_arr = np.asarray(sero_list, dtype=float)
            component_sigma_diff[name] = _finite_std_local(diff_arr)
            std_da = _finite_std_local(da_arr)
            std_sero = _finite_std_local(sero_arr)
            if np.isfinite(std_da) and np.isfinite(std_sero):
                component_sigma_single[name] = float(math.sqrt(max((std_da ** 2 + std_sero ** 2) / 2.0, 0.0)))
            else:
                component_sigma_single[name] = float('nan')

    else:
        sigma_diff_current_measured = float('nan')
        component_sigma_diff = {}
        component_sigma_single = {}

    # Error counting and every rate below exclude the warm-up symbols.
    scored_symbols = L - warmup_symbols
    errors = np.sum(tx_symbols[warmup_symbols:] != rx_symbols[warmup_symbols:])

    # Summarize the concentration-domain ISI diagnostic collected per symbol.
    isi_vals = metrics_ref.get('isi_ratio_values', [])
    if warmup_symbols and len(isi_vals) - isi_ratio_count_before == L:
        isi_vals = (
            isi_vals[:isi_ratio_count_before]
            + isi_vals[isi_ratio_count_before + warmup_symbols:]
        )
    isi_ratio_mean = float(np.mean(isi_vals)) if len(isi_vals) else float('nan')
    isi_ratio_median = float(np.median(isi_vals)) if len(isi_vals) else float('nan')
    
    release_metadata = _resolve_release_metadata(cfg)
    detection_cfg = cfg.get('detection', {}) if isinstance(cfg.get('detection', {}), dict) else {}
    pipeline_result_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    rho_signal_ctrl_measured_result = _finite_float_or_none(rho_signal_ctrl_generated)
    if rho_signal_ctrl_measured_result is None:
        rho_signal_ctrl_measured_result = _finite_float_or_none(
            pipeline_result_cfg.get('rho_signal_ctrl_measured')
        )
    rho_cc_measured_result = _finite_float_or_none(rho_cc_generated)
    if rho_cc_measured_result is None:
        rho_cc_measured_result = _finite_float_or_none(
            pipeline_result_cfg.get('rho_cc_measured')
        )
    if rho_cc_measured_result is None:
        rho_cc_measured_result = _finite_float_or_none(
            pipeline_result_cfg.get('rho_between_channels_after_ctrl_measured')
        )

    result = {
        "modulation": mod,
        "symbols_tx": tx_symbols.tolist(),
        "symbols_rx": rx_symbols.tolist(),
        "tx_symbols_overridden": bool(tx_symbols_override is not None),
        "tx_symbols_source": (
            "pipeline._tx_symbols_override"
            if tx_symbols_override is not None else "rng_symbols"
        ),
        "sequence_length": int(L),
        "warmup_symbols": int(warmup_symbols),
        "scored_symbols": int(scored_symbols),
        "errors": int(errors),
        "SER": errors / scored_symbols if scored_symbols > 0 else 0,
        "ser": errors / scored_symbols if scored_symbols > 0 else 0,
        "stats_da": stats_da,
        "stats_sero": stats_sero,
        "stats_charge_da": stats_charge_da,
        "stats_charge_sero": stats_charge_sero,
        "stats_current_da": stats_current_da,
        "stats_current_sero": stats_current_sero,
        "stats_csk_levels": stats_csk_levels_legacy if stats_csk_levels_legacy is not None else [],
        "csk_level_stats": {int(level): stat.as_summary() for level, stat in (stats_csk_levels or {}).items()},
        "stats_hybrid_amp": stats_hybrid_amp_legacy if stats_hybrid_amp_legacy is not None else [],
        "hybrid_amp_stats": {
            f"{mol}_{amp}": stat.as_summary()
            for (mol, amp), stat in (stats_hybrid_amp or {}).items()
        },
        "hybrid_mosk_stats": {
            f"{mol}_{amp}": stat.as_summary()
            for (mol, amp), stat in (stats_hybrid_mosk or {}).items()
        },
        "hybrid_identity_stats_raw_by_class": {
            f"{mol}_{amp}": list(values)
            for (mol, amp), values in (stats_hybrid_identity_raw_by_class or {}).items()
        },
        "hybrid_amplitude_stats_raw_by_class": {
            f"{mol}_{amp}": list(values)
            for (mol, amp), values in (stats_hybrid_amp_raw_by_class or {}).items()
        },
        "hybrid_amplitude_stats_conditioning": "true_identity_axis_unconditional",
        "constellation_points": constellation_points,
        "mosk_stats_raw": mosk_stats_raw,
        "mosk_stats_zscore": mosk_stats_z,
        "mosk_stats_whitened": mosk_stats_whitened,
        "subsymbol_errors": subsymbol_errors,
        "thresholds_used": thresholds_used,
        "isi_ratio_mean": isi_ratio_mean,
        "isi_ratio_median": isi_ratio_median,
        "detector_mode": detector_mode,
        # Resolved noise parameters make calibration runs reproducible and auditable.
        'noise_sigma_da': float(sigma_da),
        'noise_sigma_sero': float(sigma_sero),
        'noise_sigma_I_diff': float(sigma_diff),
        'noise_sigma_thermal': float(noise_components.get('thermal_sigma', float('nan'))),
        'noise_sigma_flicker': float(noise_components.get('flicker_sigma', float('nan'))),
        'noise_sigma_drift': float(noise_components.get('drift_sigma', float('nan'))),
        'noise_thermal_fraction': float(noise_components.get('thermal_fraction', float('nan'))),
        'noise_flicker_fraction': float(noise_components.get('flicker_fraction', float('nan'))),
        'noise_drift_fraction': float(noise_components.get('drift_fraction', float('nan'))),
        'noise_sigma_diff_charge': float(noise_components.get('sigma_diff_charge', float('nan'))),
        'noise_sigma_single': float(noise_components.get('single_ended_sigma', float('nan'))),
        'rho_pre_ctrl': float(noise_components.get('rho_pre_ctrl', float('nan'))),
        'rho_pre_ctrl_analytical': float(
            noise_components.get('rho_pre_ctrl_total_covariance', rho_pre)
        ),
        'rho_signal_ctrl': float(noise_components.get('rho_signal_ctrl', float('nan'))),
        'rho_signal_ctrl_analytical': float(
            noise_components.get('rho_signal_ctrl_total_covariance', float('nan'))
        ),
        'rho_da_ctrl_analytical': float(
            noise_components.get('rho_da_ctrl_total_covariance', float('nan'))
        ),
        'rho_sero_ctrl_analytical': float(
            noise_components.get('rho_sero_ctrl_total_covariance', float('nan'))
        ),
        'rho_post_ctrl': float(rho_between_used_result),
        'rho_post_ctrl_analytical': float(
            noise_components.get('rho_post_ctrl_total_covariance', rho_between_used_result)
        ),
        'rho_cc_used': float(rho_cc),
        'rho_cc': float(rho_cc),
        'rho_cc_reason': "ctrl_on_post" if (mod in ("CSK", "Hybrid") and use_ctrl) else "ctrl_off_pre",
        'rho_signal_ctrl_measured': (
            float(rho_signal_ctrl_measured_result)
            if rho_signal_ctrl_measured_result is not None else float('nan')
        ),
        'rho_cc_measured': (
            float(rho_cc_measured_result)
            if rho_cc_measured_result is not None else float('nan')
        ),
        'rho_between_channels_after_ctrl_measured': (
            float(rho_cc_measured_result)
            if rho_cc_measured_result is not None else float('nan')
        ),
        'rho_da_ctrl_measured': float(rho_da_ctrl_generated),
        'rho_sero_ctrl_measured': float(rho_sero_ctrl_generated),
        'I_dc_used_A': float(noise_components.get('I_dc_used_A', float('nan'))),
        'I_dc_user_A': float(noise_components.get('I_dc_user_A', float('nan'))),
        'I_dc_floor_A': float(noise_components.get('I_dc_floor_A', float('nan'))),
        'I_dc_floor_applied': float(noise_components.get('I_dc_floor_applied', float('nan'))),
        'I_dc_current_mode': str(noise_components.get('I_dc_current_mode', '')),
        'V_g_bias_V_used': float(noise_components.get('V_g_bias_used_V', float('nan'))),
        'gm_S': float(noise_components.get('gm_S', float('nan'))),
        'C_tot_F': float(noise_components.get('C_tot_F', float('nan'))),
        'detection_window_s': float(detection_window_s),
        'detection_window_requested_s': float(detection_cfg.get('decision_window_requested_s', detection_window_s)),
        'detection_window_samples': int(detection_cfg.get('decision_window_samples', 0) or 0),
        'detection_window_requested_samples': int(detection_cfg.get('decision_window_requested_samples', 0) or 0),
        'detection_window_symbol_samples': int(detection_cfg.get('decision_window_symbol_samples', 0) or 0),
        'detection_window_clipped': bool(detection_cfg.get('decision_window_clipped', False)),
        'detection_window_fraction_requested': float(detection_cfg.get('decision_window_fraction_requested', float('nan'))),
        'detection_window_fraction_used': float(detection_cfg.get('decision_window_fraction_used', float('nan'))),
        'burst_shape': str(release_metadata['burst_shape']),
        'T_release_ms': float(release_metadata['T_release_ms']),
        'burst_shape_source': str(release_metadata['burst_shape_source']),
        'T_release_ms_source': str(release_metadata['T_release_ms_source']),
        'release_metadata_precedence': 'pipeline_over_root',
        'rho_signal_ctrl_used': float(
            noise_components.get(
                'rho_signal_ctrl_total_covariance',
                pipeline_result_cfg.get(
                    'rho_signal_ctrl_used',
                    noise_components.get('rho_signal_ctrl', float('nan')),
                ),
            )
        ),
        'rho_between_channels_after_ctrl_used': float(rho_between_used_result),
        'rho_signal_ctrl_source': str(pipeline_result_cfg.get('rho_signal_ctrl_source', '')),
        'rho_between_channels_after_ctrl_source': str(pipeline_result_cfg.get('rho_between_channels_after_ctrl_source', '')),
        'rho_signal_ctrl_fallback_reason': str(pipeline_result_cfg.get('rho_signal_ctrl_fallback_reason', '')),
        'rho_between_channels_after_ctrl_fallback_reason': str(
            pipeline_result_cfg.get('rho_between_channels_after_ctrl_fallback_reason', '')
        ),
        'rho_signal_ctrl_fallback_applied': bool(pipeline_result_cfg.get('rho_signal_ctrl_fallback_applied', False)),
        'rho_between_channels_after_ctrl_fallback_applied': bool(
            pipeline_result_cfg.get('rho_between_channels_after_ctrl_fallback_applied', False)
        ),
        'noise_sigma_da_measured': float('nan'),
        'noise_sigma_sero_measured': float('nan'),
        'noise_sigma_I_diff_measured': float('nan'),
        'noise_sigma_diff_charge_measured': float('nan'),
        'noise_sigma_single_measured': float('nan'),
        'noise_sigma_thermal_measured': float('nan'),
        'noise_sigma_flicker_measured': float('nan'),
        'noise_sigma_drift_measured': float('nan'),
        'noise_thermal_fraction_measured': float('nan'),
        'noise_flicker_fraction_measured': float('nan'),
        'noise_drift_fraction_measured': float('nan'),
        'noise_sigma_thermal_single_measured': float('nan'),
        'noise_sigma_flicker_single_measured': float('nan'),
        'noise_sigma_drift_single_measured': float('nan'),
        'noise_component_variance_sum_fraction_measured': float('nan'),
        'noise_component_cross_covariance_fraction_measured': float('nan'),
        'noise_component_covariance_closure_error_measured': float('nan'),
        'noise_ctrl_reduction_fraction_thermal': float('nan'),
        'noise_ctrl_reduction_fraction_flicker': float('nan'),
        'noise_ctrl_reduction_fraction_drift': float('nan'),
        'noise_ctrl_reduction_fraction_mean': float('nan'),
        'noise_rho_measured': float('nan'),
        'noise_sigma_sample_size': float('nan'),
        'electrical_noise_model_version': ELECTRICAL_NOISE_MODEL_VERSION,
        'rng_stream_schema_version': RNG_STREAM_SCHEMA_VERSION,
        'electrical_sample_rate_Hz': float(electrical_sample_rate_hz),
        'electrical_samples_per_symbol': int(electrical_samples_per_symbol),
        'electrical_sequence_samples': int(electrical_sequence_samples),
        'max_electrical_sequence_samples': int(
            _positive_int_budget(
                noise_cfg.get('max_electrical_sequence_samples'),
                'noise.max_electrical_sequence_samples',
                DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES,
            )
        ),
        'electrical_sequence_duration_s': float(
            L * float(cfg['pipeline']['symbol_period_s'])
        ),
        'electrical_noise_window_anchor': 'offset' if offset_window_mode else 'tail',
        'electrical_noise_window_s': float(detection_window_s),
        'detection_window_anchor': str(detection_cfg.get('decision_window_anchor', '')),
        'detection_window_start_s': (
            float(offset_window_start_s) if offset_window_mode else float('nan')
        ),
        'transport_boundary': str(transport_boundary),
        'electrical_low_frequency_cutoff_Hz': float(
            electrical_psd_spec.low_frequency_cutoff_hz
        ),
        'electrical_detection_bandwidth_Hz': float(
            electrical_psd_spec.bandwidth_hz
        ),
        'electrical_psd_convention': 'one_sided_A2_per_Hz',
        'noise_component_correlation_matrices': {
            component: matrix.tolist()
            for component, matrix in electrical_correlations.items()
        },
        'charge_covariance_single_C2': noise_components.get(
            'charge_covariance_single_C2', []
        ),
        'charge_covariance_referenced_C2': noise_components.get(
            'charge_covariance_referenced_C2', []
        ),
        'detector_noise_weights': noise_components.get('detector_noise_weights', []),
        'ctrl_reference_gain': float(ctrl_reference_gain),
        'electrical_noise_deterministic_disabled': bool(deterministic_mode_enabled(cfg)),
        'electrical_noise_metadata': dict(electrical_psd_metadata),
    }

    # A frozen calibration payload can provide component-level defaults even
    # when this run did not collect component traces.
    if isinstance(noise_components, dict):
        val = noise_components.get('thermal_sigma_single')
        if val is not None:
            result['noise_sigma_thermal_single_measured'] = float(val)
        val = noise_components.get('flicker_sigma_single')
        if val is not None:
            result['noise_sigma_flicker_single_measured'] = float(val)
        val = noise_components.get('drift_sigma_single')
        if val is not None:
            result['noise_sigma_drift_single_measured'] = float(val)
        val = noise_components.get('ctrl_reduction_fraction_mean')
        if val is not None:
            result['noise_ctrl_reduction_fraction_mean'] = float(val)
        val = noise_components.get('ctrl_reduction_fraction_thermal')
        if val is not None:
            result['noise_ctrl_reduction_fraction_thermal'] = float(val)
        val = noise_components.get('ctrl_reduction_fraction_flicker')
        if val is not None:
            result['noise_ctrl_reduction_fraction_flicker'] = float(val)
        val = noise_components.get('ctrl_reduction_fraction_drift')
        if val is not None:
            result['noise_ctrl_reduction_fraction_drift'] = float(val)

    if psd_payload is not None:
        result['psd_payload'] = psd_payload

    if noise_only_mode:
        result['SER'] = float('nan')
        result['ser'] = float('nan')
        result['errors'] = 0
        result['noise_only'] = True
        if np.isfinite(sigma_da_measured):
            result['noise_sigma_da'] = float(sigma_da_measured)
            result['noise_sigma_da_measured'] = float(sigma_da_measured)
        if np.isfinite(sigma_sero_measured):
            result['noise_sigma_sero'] = float(sigma_sero_measured)
            result['noise_sigma_sero_measured'] = float(sigma_sero_measured)
        if np.isfinite(sigma_diff_charge_measured):
            result['noise_sigma_I_diff'] = float(sigma_diff_charge_measured)
            result['noise_sigma_diff_charge'] = float(sigma_diff_charge_measured)
            result['noise_sigma_I_diff_measured'] = float(sigma_diff_charge_measured)
            result['noise_sigma_diff_charge_measured'] = float(sigma_diff_charge_measured)
        if np.isfinite(sigma_single_measured):
            result['noise_sigma_single'] = float(sigma_single_measured)
            result['noise_sigma_single_measured'] = float(sigma_single_measured)
        sigma_thermal_diff = component_sigma_diff.get('thermal', float('nan'))
        sigma_flicker_diff = component_sigma_diff.get('flicker', float('nan'))
        sigma_drift_diff = component_sigma_diff.get('drift', float('nan'))

        result['noise_sigma_thermal'] = float(sigma_thermal_diff)
        result['noise_sigma_flicker'] = float(sigma_flicker_diff)
        result['noise_sigma_drift'] = float(sigma_drift_diff)
        result['noise_sigma_thermal_measured'] = float(sigma_thermal_diff)
        result['noise_sigma_flicker_measured'] = float(sigma_flicker_diff)
        result['noise_sigma_drift_measured'] = float(sigma_drift_diff)

        total_var_diff = (sigma_diff_charge_measured ** 2) if np.isfinite(sigma_diff_charge_measured) else float('nan')
        thermal_var = (sigma_thermal_diff ** 2) if np.isfinite(sigma_thermal_diff) else float('nan')
        flicker_var = (sigma_flicker_diff ** 2) if np.isfinite(sigma_flicker_diff) else float('nan')
        drift_var = (sigma_drift_diff ** 2) if np.isfinite(sigma_drift_diff) else float('nan')
        component_matrix_rows: List[np.ndarray] = []
        min_component_len: Optional[int] = None
        for name in component_names:
            arr_component = np.asarray(component_diff_samples.get(name, []), dtype=float)
            if arr_component.size == 0:
                component_matrix_rows = []
                break
            min_component_len = int(arr_component.size) if min_component_len is None else min(min_component_len, int(arr_component.size))
            component_matrix_rows.append(arr_component)

        def _fraction(component_var: float) -> float:
            if not np.isfinite(component_var) or not np.isfinite(total_var_diff) or total_var_diff <= 0.0:
                return float('nan')
            return float(component_var / total_var_diff)

        result['noise_thermal_fraction'] = _fraction(thermal_var)
        result['noise_flicker_fraction'] = _fraction(flicker_var)
        result['noise_drift_fraction'] = _fraction(drift_var)
        result['noise_thermal_fraction_measured'] = result['noise_thermal_fraction']
        result['noise_flicker_fraction_measured'] = result['noise_flicker_fraction']
        result['noise_drift_fraction_measured'] = result['noise_drift_fraction']
        if (
            component_matrix_rows
            and min_component_len is not None
            and min_component_len >= 2
            and np.isfinite(total_var_diff)
            and total_var_diff > 0.0
        ):
            component_stack = np.vstack([row[:min_component_len] for row in component_matrix_rows])
            finite_component_mask = np.all(np.isfinite(component_stack), axis=0)
            component_stack = component_stack[:, finite_component_mask]
            if component_stack.shape[1] >= 2:
                covariance_matrix = np.cov(component_stack, ddof=1)
                covariance_matrix = np.atleast_2d(covariance_matrix)
                variance_sum = float(np.trace(covariance_matrix))
                cross_covariance_sum = float(
                    2.0 * np.sum(np.triu(covariance_matrix, k=1))
                )
                covariance_closure = variance_sum + cross_covariance_sum
                result['noise_component_variance_sum_fraction_measured'] = float(variance_sum / total_var_diff)
                result['noise_component_cross_covariance_fraction_measured'] = float(cross_covariance_sum / total_var_diff)
                result['noise_component_covariance_closure_error_measured'] = float(
                    abs(covariance_closure / total_var_diff - 1.0)
                )

        # Preserve single-ended scales and CTRL-referenced reduction factors.
        single_thermal = component_sigma_single.get('thermal', float('nan'))
        single_flicker = component_sigma_single.get('flicker', float('nan'))
        single_drift = component_sigma_single.get('drift', float('nan'))

        result['noise_sigma_thermal_single_measured'] = float(single_thermal)
        result['noise_sigma_flicker_single_measured'] = float(single_flicker)
        result['noise_sigma_drift_single_measured'] = float(single_drift)

        def _ctrl_reduction(single_sigma: float, diff_sigma: float) -> float:
            if not np.isfinite(single_sigma) or single_sigma <= 0.0 or not np.isfinite(diff_sigma):
                return float('nan')
            return float(1.0 - (diff_sigma / single_sigma))

        thermal_reduction = _ctrl_reduction(single_thermal, sigma_thermal_diff)
        flicker_reduction = _ctrl_reduction(single_flicker, sigma_flicker_diff)
        drift_reduction = _ctrl_reduction(single_drift, sigma_drift_diff)

        result['noise_ctrl_reduction_fraction_thermal'] = thermal_reduction
        result['noise_ctrl_reduction_fraction_flicker'] = flicker_reduction
        result['noise_ctrl_reduction_fraction_drift'] = drift_reduction
        if np.isfinite(thermal_reduction) or np.isfinite(flicker_reduction) or np.isfinite(drift_reduction):
            reductions = [r for r in (thermal_reduction, flicker_reduction, drift_reduction) if np.isfinite(r)]
            if reductions:
                result['noise_ctrl_reduction_fraction_mean'] = float(np.mean(reductions))
            else:
                result['noise_ctrl_reduction_fraction_mean'] = float('nan')
        else:
            result['noise_ctrl_reduction_fraction_mean'] = float('nan')
        result['noise_rho_measured'] = float(rho_measured)
        result['noise_sigma_sample_size'] = float(noise_sample_size)
        result['noise_sigma_diff_current_measured'] = float(sigma_diff_current_measured)
        components_dict = result.get('noise_components')
        if isinstance(components_dict, dict):
            components_dict.update({
                'sigma_diff_charge': float(sigma_diff_charge_measured),
                'thermal_sigma': float(sigma_thermal_diff),
                'flicker_sigma': float(sigma_flicker_diff),
                'drift_sigma': float(sigma_drift_diff),
                'thermal_fraction': float(result['noise_thermal_fraction']),
                'flicker_fraction': float(result['noise_flicker_fraction']),
                'drift_fraction': float(result['noise_drift_fraction']),
                'thermal_sigma_single': float(single_thermal),
                'flicker_sigma_single': float(single_flicker),
                'drift_sigma_single': float(single_drift),
                'ctrl_reduction_fraction_thermal': float(thermal_reduction),
                'ctrl_reduction_fraction_flicker': float(flicker_reduction),
                'ctrl_reduction_fraction_drift': float(drift_reduction),
            })

    freeze_active = bool(cfg['pipeline'].get('_freeze_calibration_active', False))
    if freeze_active:
        result['calibration_frozen'] = True
        result['calibration_baseline_id'] = str(cfg['pipeline'].get('_freeze_baseline_id', ''))
    else:
        result['calibration_frozen'] = False
        result['calibration_baseline_id'] = ''

    # Hybrid reports branch-specific error and throughput diagnostics.
    if mod == 'Hybrid':
        mosk_errors = int(subsymbol_errors.get('mosk', 0))
        csk_errors = int(subsymbol_errors.get('csk', 0))
        mosk_ser = (mosk_errors / scored_symbols) if scored_symbols > 0 else float('nan')
        csk_ser = (csk_errors / scored_symbols) if scored_symbols > 0 else float('nan')
        mosk_exposure_frac = (mosk_correct / scored_symbols) if scored_symbols > 0 else 0.0
        conditional_csk_ser = (csk_errors / mosk_correct) if mosk_correct > 0 else float('nan')
        bits_per_symbol_csk_branch = 1.0
        correct_csk = max(mosk_correct - csk_errors, 0)
        bits_csk_realized = (
            correct_csk / scored_symbols * bits_per_symbol_csk_branch
        ) if scored_symbols > 0 else 0.0
        bits_mosk_realized = (1.0 - mosk_ser) if scored_symbols > 0 else float('nan')
        if scored_symbols == 0:
            bits_csk_realized = float('nan')

        result['mosk_sigma_diff_used'] = float(sigma_diff_mosk)
        if detector_mode == 'raw':
            result['mosk_stat_units'] = 'raw_charge'
        elif detector_mode == 'whitened':
            result['mosk_stat_units'] = 'whitened_sigma_diff'
        else:
            result['mosk_stat_units'] = 'normalized_sigma_diff'
        result['n_mosk_correct'] = int(mosk_correct)
        result['mosk_ser'] = float(mosk_ser)
        result['csk_ser'] = float(csk_ser)
        result['mosk_exposure_frac'] = float(mosk_exposure_frac)
        result['conditional_csk_ser'] = float(conditional_csk_ser) if not math.isnan(conditional_csk_ser) else float('nan')
        result['hybrid_bits_per_symbol_mosk'] = float(bits_mosk_realized) if not math.isnan(bits_mosk_realized) else float('nan')
        result['hybrid_bits_per_symbol_csk'] = float(bits_csk_realized) if not math.isnan(bits_csk_realized) else float('nan')
        bits_total_realized = bits_mosk_realized + bits_csk_realized
        if math.isnan(bits_mosk_realized) or math.isnan(bits_csk_realized):
            bits_total_realized = float('nan')
        result['hybrid_bits_per_symbol_total'] = float(bits_total_realized)

    return result


def run_sequence_batch(cfg: Dict[str, Any], batch_size: int = 50) -> Dict[str, Any]:
    """Compatibility wrapper for callers that previously requested one batch.

    ``batch_size`` is retained in the signature but does not alter the
    sequence-level result. Use :func:`run_sequence_batch_cpu` for independent
    configurations evaluated in parallel.
    """

    return run_sequence(cfg)


def run_sequence_batch_cpu(cfg_list: List[Dict[str, Any]], max_workers: Optional[int] = None) -> List[Dict[str, Any]]:
    """Evaluate independent configurations in worker processes.

    Results are appended as workers finish and therefore do not preserve input
    order. A failed configuration yields an error record instead of cancelling
    the remaining sweep.
    """

    if max_workers is None:
        max_workers = mp.cpu_count()
    
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_cfg = {executor.submit(run_sequence, cfg): cfg for cfg in cfg_list}
        
        for future in as_completed(future_to_cfg):
            try:
                result = future.result()
                results.append(result)
            except Exception as exc:
                cfg = future_to_cfg[future]
                print(f'Configuration generated an exception: {exc}')
                results.append({
                    'error': str(exc),
                    'modulation': cfg.get('pipeline', {}).get('modulation', 'unknown'),
                    'SER': 1.0
                })
    
    return results


__all__ = ["run_sequence", "run_sequence_batch", "run_sequence_batch_cpu", "calculate_proper_noise_sigma", "_single_symbol_currents"]
