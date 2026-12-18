"""Validate simulator configuration at physical and launch-time boundaries.

These checks deliberately precede expensive numerical work. Stage-specific
extensions should build on the shared scalar checks instead of silently coercing
invalid physical inputs in downstream models.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from src.constants import normalize_q_eff_tortuosity_policy, resolve_transport_physics
from src.mc_receiver.noise import NOISE_COMPONENTS, validate_correlation_matrix
from src.pipeline import (
    _DECISION_WINDOW_ANCHORS,
    _DECISION_WINDOW_FIXED_POLICIES,
    _DECISION_WINDOW_FRACTION_POLICIES,
    _DECISION_WINDOW_FULL_POLICIES,
    _DECISION_WINDOW_POLICIES,
)


class ConfigValidationError(ValueError):
    """Raised when a configuration is syntactically valid but physically invalid."""


DEFAULT_MAX_SAMPLES_PER_SYMBOL = 2_000_000
DEFAULT_MAX_TOTAL_SEQUENCE_SAMPLES = 100_000_000
DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ = 200.0
DEFAULT_LOW_FREQUENCY_CUTOFF_HZ = 1.0e-3
DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES = 20_000_000
MAX_BINDING_SITE_COUNT = 9_007_199_254_740_991  # 2**53 - 1; exact in deterministic float path.
ALLOWED_BURST_SHAPES = {"rect", "rectangular", "gamma", "instant", "instantaneous", "dirac"}
# Decision-window policies and anchors are taken from the sequence engine, so
# that validation accepts exactly the tokens the engine accepts (compared after
# strip() and lower()). The fixed policies integrate detection.decision_window_s.
NON_FIXED_DECISION_WINDOW_POLICIES = set(_DECISION_WINDOW_FULL_POLICIES) | set(_DECISION_WINDOW_FRACTION_POLICIES)
DECISION_WINDOW_POLICIES = NON_FIXED_DECISION_WINDOW_POLICIES | set(_DECISION_WINDOW_FIXED_POLICIES)
# 'end' is an alias of 'tail'; an explicit null anchor means 'start'.
DECISION_WINDOW_ANCHORS = set(_DECISION_WINDOW_ANCHORS)
ALLOWED_OECT_CURRENT_MODES = {
    "auto",
    "zero_current_ablation",
    "zero_current",
    "zero-current",
    "zero",
    "device_off",
    "device-off",
    "off",
    "ablation",
    "noise_ablation",
    "noise-ablation",
    "numerical_floor_override",
    "numerical_floor",
    "numerical-floor",
    "floor",
    "floor_override",
    "floor-override",
    "near_zero_floor",
    "near-zero-floor",
}
ACTIVE_Q_EFF_SIGN_BY_TRANSMITTER = {
    "DA": -1.0,
    "SERO": 1.0,
    "5HT": 1.0,
}
DASHBOARD_REQUIRED_SECTIONS = (
    "neurotransmitters",
    "binding",
    "oect",
    "noise",
    "sim",
    "detection",
    "pipeline",
)
DASHBOARD_REQUIRED_PIPELINE_KEYS = (
    "symbol_period_s",
    "distance_um",
    "Nm_per_symbol",
    "sequence_length",
    "modulation",
)
DASHBOARD_REQUIRED_OECT_KEYS = ("gm_S", "C_tot_F", "R_ch_Ohm")
DASHBOARD_REQUIRED_SIM_KEYS = ("dt_s", "temperature_K")
DASHBOARD_REQUIRED_NEUROTRANSMITTERS = ("DA", "SERO", "CTRL")


def _path(name: str, parent: str | None = None) -> str:
    return f"{parent}.{name}" if parent else name


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigValidationError(f"{name} must be a mapping.")
    return value


def _nested_value(mapping: Mapping[str, Any], *path: str) -> Any:
    cursor: Any = mapping
    for key in path:
        if not isinstance(cursor, Mapping) or key not in cursor:
            return None
        cursor = cursor[key]
    return cursor


def _reject_critical_numeric_strings(config: Mapping[str, Any], source: str) -> None:
    for path in (("sim", "dt_s"), ("pipeline", "symbol_period_s")):
        value = _nested_value(config, *path)
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text:
            continue
        try:
            number = float(text)
        except ValueError:
            continue
        if math.isfinite(number):
            joined = ".".join(path)
            raise ConfigValidationError(
                f"{source}.{joined} is a quoted numeric value. Use a YAML number instead of a string "
                "for dashboard launches."
            )


def _finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{name} must be a finite number.") from exc
    if not math.isfinite(number):
        raise ConfigValidationError(f"{name} must be finite.")
    return number


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ConfigValidationError(f"{name} must be positive.")
    return number


def _nonnegative_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0.0:
        raise ConfigValidationError(f"{name} must be non-negative.")
    return number


def _integer_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ConfigValidationError(f"{name} must be an integer.")
    if isinstance(value, int):
        return int(value)
    text = str(value).strip().replace("_", "")
    if not text:
        raise ConfigValidationError(f"{name} must be an integer.")
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ConfigValidationError(f"{name} must be an integer.") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ConfigValidationError(f"{name} must be an integer.")
    return int(number)


def _positive_int(value: Any, name: str) -> int:
    number = _integer_count(value, name)
    if number <= 0:
        raise ConfigValidationError(f"{name} must be positive.")
    return number


def _nonnegative_int(value: Any, name: str) -> int:
    number = _integer_count(value, name)
    if number < 0:
        raise ConfigValidationError(f"{name} must be non-negative.")
    return number


def _site_count(value: Any, name: str) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, int):
            count = int(value)
        elif isinstance(value, str):
            text = value.replace("_", "").strip()
            if text.lstrip("+-").isdigit():
                count = int(text, 10)
            else:
                number = float(text)
                if not math.isfinite(number) or not float(number).is_integer():
                    raise ValueError
                count = int(number)
        else:
            number = float(value)
            if not math.isfinite(number) or not float(number).is_integer():
                raise ValueError
            count = int(number)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{name} must be an integer.") from exc
    if count > MAX_BINDING_SITE_COUNT:
        raise ConfigValidationError(f"{name} exceeds the maximum supported exact int64 site count.")
    return count


def _bounded_positive_site_count(value: Any, name: str) -> int:
    count = _site_count(value, name)
    if count <= 0:
        raise ConfigValidationError(f"{name} must be positive.")
    return count


def _bounded_nonnegative_site_count(value: Any, name: str) -> int:
    count = _site_count(value, name)
    if count < 0:
        raise ConfigValidationError(f"{name} must be non-negative.")
    return count


def _optional_positive(mapping: Mapping[str, Any], key: str, parent: str) -> None:
    if key in mapping and mapping.get(key) is not None:
        _positive_float(mapping[key], _path(key, parent))


def _optional_nonnegative(mapping: Mapping[str, Any], key: str, parent: str) -> None:
    if key in mapping and mapping.get(key) is not None:
        _nonnegative_float(mapping[key], _path(key, parent))


def _optional_positive_int(mapping: Mapping[str, Any], key: str, parent: str) -> None:
    if key in mapping and mapping.get(key) is not None:
        _positive_int(mapping[key], _path(key, parent))


def _optional_nonnegative_int(mapping: Mapping[str, Any], key: str, parent: str) -> None:
    if key in mapping and mapping.get(key) is not None:
        _nonnegative_int(mapping[key], _path(key, parent))


def _optional_nonnegative_value(mapping: Mapping[str, Any], key: str, parent: str) -> float | None:
    if key not in mapping or mapping.get(key) is None:
        return None
    return _nonnegative_float(mapping[key], _path(key, parent))


def _truthy_config_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _validate_absorbing_binding_opt_in(k_off: float | None, *, allowed: bool, source: str) -> None:
    if k_off is not None and k_off <= 0.0 and not allowed:
        raise ConfigValidationError(
            f"{source}=0 in binding.mode='irreversible_capture' creates absorbing receptor memory; "
            "set binding.allow_absorbing_binding=true to opt into this advanced finite-frame/one-shot regime."
        )


def _optional_finite(mapping: Mapping[str, Any], key: str, parent: str) -> None:
    if key in mapping and mapping.get(key) is not None:
        _finite_float(mapping[key], _path(key, parent))


def _q_eff_float(mapping: Mapping[str, Any], key: str, parent: str) -> float:
    if key not in mapping or mapping.get(key) is None:
        raise ConfigValidationError(f"{_path(key, parent)} is required for an active OECT receiver channel.")
    return _finite_float(mapping[key], _path(key, parent))


def _validate_active_q_eff(nt_name: str, nt_cfg: Mapping[str, Any], nt_path: str) -> None:
    nt_key = str(nt_name).strip().upper()
    expected_sign = ACTIVE_Q_EFF_SIGN_BY_TRANSMITTER.get(nt_key)
    if expected_sign is None:
        _optional_finite(nt_cfg, "q_eff_e", nt_path)
        return
    q_eff = _q_eff_float(nt_cfg, "q_eff_e", nt_path)
    if q_eff == 0.0:
        raise ConfigValidationError(f"{_path('q_eff_e', nt_path)} must be nonzero for an active OECT receiver channel.")
    if expected_sign < 0.0 and q_eff > 0.0:
        raise ConfigValidationError(
            f"{_path('q_eff_e', nt_path)} must be negative for the default DA OECT sign convention."
        )
    if expected_sign > 0.0 and q_eff < 0.0:
        raise ConfigValidationError(
            f"{_path('q_eff_e', nt_path)} must be positive for the default serotonin OECT sign convention."
        )


def _correlation(value: Any, name: str, *, equicorrelated_triplet: bool = False) -> float:
    rho = _finite_float(value, name)
    if equicorrelated_triplet:
        if not (-0.5 < rho < 1.0):
            raise ConfigValidationError(f"{name} must satisfy -0.5 < rho < 1.0 for three-channel OECT noise.")
    elif not (-1.0 <= rho <= 1.0):
        raise ConfigValidationError(f"{name} must be between -1 and 1.")
    return rho


def _validate_component_correlation_matrices(noise_cfg: Mapping[str, Any]) -> None:
    """Validate every explicitly configured three-channel correlation matrix."""

    nested_payload = noise_cfg.get("correlation_matrices")
    if nested_payload is not None:
        nested = _as_mapping(nested_payload, "noise.correlation_matrices")
        unknown = set(nested) - set(NOISE_COMPONENTS)
        if unknown:
            names = ", ".join(sorted(str(item) for item in unknown))
            raise ConfigValidationError(
                f"noise.correlation_matrices contains unknown component(s): {names}."
            )
        for component, matrix in nested.items():
            _validate_correlation_matrix_value(
                matrix,
                f"noise.correlation_matrices.{component}",
            )

    if noise_cfg.get("correlation_matrix") is not None:
        _validate_correlation_matrix_value(
            noise_cfg["correlation_matrix"],
            "noise.correlation_matrix",
        )
    for component in NOISE_COMPONENTS:
        key = f"{component}_correlation_matrix"
        if noise_cfg.get(key) is not None:
            _validate_correlation_matrix_value(noise_cfg[key], f"noise.{key}")


def _validate_correlation_matrix_value(value: Any, name: str) -> None:
    try:
        validate_correlation_matrix(value, name=name)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(str(exc)) from exc


def _resolved_detection_bandwidth_hz(
    cfg: Mapping[str, Any],
    noise_cfg: Mapping[str, Any] | None,
) -> float:
    if noise_cfg is not None and noise_cfg.get("detection_bandwidth_Hz") is not None:
        return _positive_float(
            noise_cfg["detection_bandwidth_Hz"],
            "noise.detection_bandwidth_Hz",
        )
    if cfg.get("detection_bandwidth_Hz") is not None:
        return _positive_float(cfg["detection_bandwidth_Hz"], "detection_bandwidth_Hz")
    return 50.0


def _resolved_electrical_sample_rate_hz(
    noise_cfg: Mapping[str, Any],
    *,
    bandwidth_hz: float,
) -> float:
    for key in ("sample_rate_Hz", "electrical_sample_rate_Hz", "sample_rate_hz"):
        if noise_cfg.get(key) is not None:
            return _positive_float(noise_cfg[key], f"noise.{key}")
    return max(DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ, 2.0 * bandwidth_hz)


def _resolved_low_frequency_cutoff_hz(noise_cfg: Mapping[str, Any]) -> float:
    for key in ("low_frequency_cutoff_Hz", "low_frequency_cutoff_hz"):
        if noise_cfg.get(key) is not None:
            return _positive_float(noise_cfg[key], f"noise.{key}")
    return DEFAULT_LOW_FREQUENCY_CUTOFF_HZ


def _iter_sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ConfigValidationError(f"{name} must be a sequence.")
    return value


def _validate_distance_grid(value: Any, name: str) -> None:
    if isinstance(value, Mapping):
        for mode, distances in value.items():
            _validate_distance_grid(distances, f"{name}.{mode}")
        return
    for item in _iter_sequence(value, name):
        _positive_float(item, name)


def _validate_nm_grid(value: Any, name: str) -> None:
    if isinstance(value, Mapping):
        for mode, nm_values in value.items():
            _validate_nm_grid(nm_values, f"{name}.{mode}")
        return
    for item in _iter_sequence(value, name):
        _positive_int(item, name)


def _sample_budget_limit(primary: Mapping[str, Any], secondary: Mapping[str, Any], key: str, default: int) -> int:
    if key in primary and primary.get(key) is not None:
        return _positive_int(primary[key], f"pipeline.{key}")
    if key in secondary and secondary.get(key) is not None:
        return _positive_int(secondary[key], f"analysis.{key}")
    return int(default)


def _integer_sample_count(symbol_period_s: float, dt_s: float) -> int:
    samples = symbol_period_s / dt_s
    if not math.isfinite(samples) or samples < 1.0:
        raise ConfigValidationError("pipeline.symbol_period_s / sim.dt_s must produce at least one finite sample.")
    rounded = int(round(samples))
    tolerance = max(1e-9, 1e-12 * max(abs(samples), 1.0))
    if abs(samples - rounded) > tolerance:
        raise ConfigValidationError(
            "pipeline.symbol_period_s / sim.dt_s must be integer-compatible; "
            f"got {samples:.12g} samples per symbol."
        )
    return rounded


def _validate_grid_multiple(period_s: float, dt_s: float, name: str) -> None:
    samples = period_s / dt_s
    if not math.isfinite(samples) or samples < 1.0:
        raise ConfigValidationError(f"{name} / sim.dt_s must produce at least one finite sample.")
    rounded = int(round(samples))
    tolerance = max(1e-9, 1e-12 * max(abs(samples), 1.0))
    if abs(samples - rounded) > tolerance:
        raise ConfigValidationError(
            f"{name} / sim.dt_s must be integer-compatible; got {samples:.12g} samples."
        )


def _decision_window_anchor(detection_cfg: Mapping[str, Any]) -> str | None:
    raw = detection_cfg.get("decision_window_anchor")
    if raw is None:
        return None
    return str(raw).strip().lower()


def _validate_offset_decision_window(
    detection_cfg: Mapping[str, Any],
    *,
    symbol_period_s: float,
    dt_s: float,
    electrical_sample_rate_hz: float,
    min_decision_samples: int | None,
) -> None:
    """Apply the engine's run-time checks of the offset window before launch."""

    start_s = _nonnegative_float(detection_cfg["decision_window_start_s"], "detection.decision_window_start_s")
    window_s = symbol_period_s
    if detection_cfg.get("decision_window_s") is not None:
        window_s = _positive_float(detection_cfg["decision_window_s"], "detection.decision_window_s")
    start_ratio = start_s / dt_s
    start_samples = int(round(start_ratio))
    if abs(start_ratio - start_samples) > max(1e-9, 1e-12 * max(abs(start_ratio), 1.0)):
        raise ConfigValidationError(
            "detection.decision_window_start_s / sim.dt_s must be an integer multiple of sim.dt_s "
            f"(got {start_ratio:.12g} samples)."
        )
    window_samples = int(round(window_s / dt_s))
    symbol_samples = int(round(symbol_period_s / dt_s))
    min_samples = min(min_decision_samples or min(16, symbol_samples), symbol_samples)
    if min_samples > window_samples:
        raise ConfigValidationError(
            "detection.decision_window_anchor 'offset' uses detection.decision_window_s "
            f"exactly, but {window_samples} requested sample(s) resolved to {min_samples}. "
            "Lower detection.min_decision_samples or lengthen the window."
        )
    if start_samples + window_samples > symbol_samples:
        raise ConfigValidationError(
            "detection.decision_window_start_s + detection.decision_window_s must not "
            "exceed pipeline.symbol_period_s "
            f"(got start={start_samples * dt_s:g}s, window={window_samples * dt_s:g}s, "
            f"symbol_period_s={symbol_samples * dt_s:g}s)."
        )
    for name, duration_s in (
        ("detection.decision_window_start_s", start_samples * dt_s),
        ("detection.decision_window_s", window_samples * dt_s),
    ):
        electrical_samples = duration_s * electrical_sample_rate_hz
        if not math.isclose(
            electrical_samples,
            round(electrical_samples),
            rel_tol=0.0,
            abs_tol=max(1e-9, 1e-12 * max(abs(electrical_samples), 1.0)),
        ):
            raise ConfigValidationError(
                f"{name} must contain an integer number of electrical samples at "
                "noise.sample_rate_Hz when detection.decision_window_anchor is 'offset' "
                f"(got {electrical_samples:.12g} samples)."
            )


def _validate_burst_config(
    mapping: Mapping[str, Any],
    parent: str,
    *,
    fallback: Mapping[str, Any] | None = None,
) -> None:
    shape: str | None = None
    if "burst_shape" in mapping and mapping.get("burst_shape") is not None:
        shape = str(mapping.get("burst_shape")).strip().lower()
        if shape not in ALLOWED_BURST_SHAPES:
            raise ConfigValidationError(
                f"{_path('burst_shape', parent)} must be one of {sorted(ALLOWED_BURST_SHAPES)}."
            )

    if "T_release_ms" in mapping and mapping.get("T_release_ms") is not None:
        _positive_float(mapping["T_release_ms"], _path("T_release_ms", parent))

    gamma_keys = ("gamma_shape_k", "gamma_scale_theta")
    if shape == "gamma":
        for key in gamma_keys:
            if key in mapping and mapping.get(key) is not None:
                _positive_float(mapping[key], _path(key, parent))
            elif fallback is not None and key in fallback and fallback.get(key) is not None:
                _positive_float(fallback[key], key)
            else:
                raise ConfigValidationError(f"{_path(key, parent)} is required when burst_shape is 'gamma'.")
    else:
        for key in gamma_keys:
            if key in mapping and mapping.get(key) is not None:
                _positive_float(mapping[key], _path(key, parent))


def validate_physical_config(config: Mapping[str, Any], *, source: str = "configuration") -> None:
    """Reject nonfinite or physically impossible simulator settings."""
    cfg = _as_mapping(config, source)

    sim_for_transport = cfg.get("sim") if isinstance(cfg.get("sim"), Mapping) else {}
    if any(key in cfg for key in ("alpha", "clearance_rate")) or any(
        key in sim_for_transport for key in ("alpha", "clearance_rate")
    ):
        try:
            resolve_transport_physics(cfg, default_alpha=0.2, default_clearance_rate=0.0)
        except ValueError as exc:
            raise ConfigValidationError(str(exc)) from exc
    _optional_positive(cfg, "detection_bandwidth_Hz", "")
    _validate_burst_config(cfg, "")
    if "N_apt" in cfg and cfg.get("N_apt") is not None:
        _bounded_positive_site_count(cfg["N_apt"], "N_apt")

    if "q_eff_tortuosity_policy" in cfg and cfg.get("q_eff_tortuosity_policy") is not None:
        try:
            normalize_q_eff_tortuosity_policy(cfg.get("q_eff_tortuosity_policy"))
        except ValueError as exc:
            raise ConfigValidationError(str(exc)) from exc

    transduction_payload = cfg.get("transduction")
    if transduction_payload is not None:
        transduction_cfg = _as_mapping(transduction_payload, "transduction")
        if "q_eff_tortuosity_policy" in transduction_cfg and transduction_cfg.get("q_eff_tortuosity_policy") is not None:
            try:
                normalize_q_eff_tortuosity_policy(transduction_cfg.get("q_eff_tortuosity_policy"))
            except ValueError as exc:
                raise ConfigValidationError(str(exc)) from exc

    transport_payload = cfg.get("transport")
    if transport_payload is not None:
        transport_cfg = _as_mapping(transport_payload, "transport")
        observer_model = str(transport_cfg.get("observer_model", "point")).strip().lower()
        if observer_model not in {"point", "square_area_average"}:
            raise ConfigValidationError(
                "transport.observer_model must be 'point' or 'square_area_average'."
            )
        if transport_cfg.get("boundary") is not None:
            boundary = str(transport_cfg["boundary"]).strip().lower()
            if boundary not in {"free_space", "reflecting_plane"}:
                raise ConfigValidationError(
                    "transport.boundary must be 'free_space' or 'reflecting_plane'."
                )
        if transport_cfg.get("gate_side_um") is not None:
            _nonnegative_float(transport_cfg["gate_side_um"], "transport.gate_side_um")
        if transport_cfg.get("observer_quadrature_order") is not None:
            order = _integer_count(
                transport_cfg["observer_quadrature_order"],
                "transport.observer_quadrature_order",
            )
            if not (2 <= order <= 32):
                raise ConfigValidationError(
                    "transport.observer_quadrature_order must be an integer from 2 to 32."
                )

    binding_payload = cfg.get("binding")
    binding_mode = "reversible"
    allow_absorbing_binding = False
    if binding_payload is not None:
        binding_preview = _as_mapping(binding_payload, "binding")
        binding_mode = str(binding_preview.get("mode", "reversible")).strip().lower()
        if binding_mode not in {"reversible", "irreversible_capture"}:
            raise ConfigValidationError("binding.mode must be 'reversible' or 'irreversible_capture'.")
        allow_absorbing_binding = _truthy_config_flag(binding_preview.get("allow_absorbing_binding", False))

    nts = cfg.get("neurotransmitters")
    if nts is not None:
        nt_map = _as_mapping(nts, "neurotransmitters")
        for nt_name, nt_payload in nt_map.items():
            nt_path = f"neurotransmitters.{nt_name}"
            nt_cfg = _as_mapping(nt_payload, nt_path)
            _positive_float(nt_cfg.get("D_m2_s"), _path("D_m2_s", nt_path))
            tortuosity = _positive_float(nt_cfg.get("lambda"), _path("lambda", nt_path))
            if tortuosity < 1.0:
                raise ConfigValidationError(f"{_path('lambda', nt_path)} must be at least 1.0 for ECS tortuosity.")
            if str(nt_name).strip().upper() in {"CTRL", "CONTROL"}:
                _optional_nonnegative(nt_cfg, "k_on_M_s", nt_path)
                _optional_nonnegative(nt_cfg, "k_off_s", nt_path)
            else:
                _positive_float(nt_cfg.get("k_on_M_s"), _path("k_on_M_s", nt_path))
                if binding_mode == "irreversible_capture":
                    k_off = _optional_nonnegative_value(nt_cfg, "k_off_s", nt_path)
                    _validate_absorbing_binding_opt_in(
                        k_off,
                        allowed=allow_absorbing_binding,
                        source=_path("k_off_s", nt_path),
                    )
                else:
                    _positive_float(nt_cfg.get("k_off_s"), _path("k_off_s", nt_path))
            _validate_active_q_eff(str(nt_name), nt_cfg, nt_path)
            _optional_nonnegative(nt_cfg, "damkohler", nt_path)

    binding = binding_payload
    if binding is not None:
        binding_cfg = _as_mapping(binding, "binding")
        _optional_positive(binding_cfg, "k_on_M_s", "binding")
        if binding_mode == "irreversible_capture":
            k_off = _optional_nonnegative_value(binding_cfg, "k_off_s", "binding")
            _validate_absorbing_binding_opt_in(
                k_off,
                allowed=allow_absorbing_binding,
                source="binding.k_off_s",
            )
        else:
            _optional_positive(binding_cfg, "k_off_s", "binding")
        if "N_sites" in binding_cfg:
            _bounded_positive_site_count(binding_cfg["N_sites"], "binding.N_sites")
        for key in (
            "N_sites_da",
            "N_sites_DA",
            "N_sites_sero",
            "N_sites_SERO",
            "N_sites_5ht",
            "N_sites_5HT",
            "N_sites_ctrl",
            "N_sites_CTRL",
        ):
            if key in binding_cfg and binding_cfg.get(key) is not None:
                _bounded_nonnegative_site_count(binding_cfg[key], _path(key, "binding"))
        if cfg.get("N_apt") is not None and binding_cfg.get("N_sites") is not None:
            n_apt = _site_count(cfg["N_apt"], "N_apt")
            n_sites = _site_count(binding_cfg["N_sites"], "binding.N_sites")
            if n_apt != n_sites:
                raise ConfigValidationError(
                    f"N_apt ({n_apt}) and binding.N_sites ({n_sites}) differ. The engine uses "
                    "binding.N_sites for the DA and SERO channels and ignores N_apt when "
                    "binding.N_sites is set. Set both to the same value or remove one of them."
                )

    oect = cfg.get("oect")
    if oect is not None:
        oect_cfg = _as_mapping(oect, "oect")
        _optional_positive(oect_cfg, "gm_S", "oect")
        _optional_positive(oect_cfg, "C_tot_F", "oect")
        _optional_positive(oect_cfg, "R_ch_Ohm", "oect")
        _optional_nonnegative(oect_cfg, "I_dc_A", "oect")
        _optional_positive(oect_cfg, "I_dc_floor_A", "oect")
        for key in ("current_mode", "I_dc_mode"):
            if key in oect_cfg and oect_cfg.get(key) is not None:
                mode = str(oect_cfg.get(key)).strip().lower()
                if mode not in ALLOWED_OECT_CURRENT_MODES:
                    raise ConfigValidationError(
                        f"oect.{key} must be one of: " + ", ".join(sorted(ALLOWED_OECT_CURRENT_MODES))
                    )
        _optional_finite(oect_cfg, "V_g_bias_V", "oect")
        _optional_positive(oect_cfg, "tau_OECT_s", "oect")

    noise = cfg.get("noise")
    noise_cfg: Mapping[str, Any] | None = None
    if noise is not None:
        noise_cfg = _as_mapping(noise, "noise")
        rho_aliases: dict[str, float] = {}
        for key in ("rho_corr", "rho_correlated"):
            if key in noise_cfg:
                rho_aliases[key] = _correlation(noise_cfg[key], _path(key, "noise"), equicorrelated_triplet=True)
        if (
            "rho_corr" in rho_aliases
            and "rho_correlated" in rho_aliases
            and not math.isclose(rho_aliases["rho_corr"], rho_aliases["rho_correlated"], rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ConfigValidationError("noise.rho_corr and noise.rho_correlated must match because they are aliases.")
        if "effective_correlation" in noise_cfg:
            _correlation(noise_cfg["effective_correlation"], "noise.effective_correlation", equicorrelated_triplet=True)
        for key in ("rho_signal_ctrl", "rho_between_channels_after_ctrl"):
            if key in noise_cfg:
                _correlation(noise_cfg[key], _path(key, "noise"))
        _optional_nonnegative(noise_cfg, "alpha_H", "noise")
        _optional_nonnegative(noise_cfg, "K_d_Hz", "noise")
        _optional_positive(noise_cfg, "N_c", "noise")
        _optional_positive(noise_cfg, "detection_bandwidth_Hz", "noise")
        for key in ("sample_rate_Hz", "electrical_sample_rate_Hz", "sample_rate_hz"):
            _optional_positive(noise_cfg, key, "noise")
        for key in ("low_frequency_cutoff_Hz", "low_frequency_cutoff_hz"):
            _optional_positive(noise_cfg, key, "noise")
        _optional_positive_int(noise_cfg, "max_electrical_sequence_samples", "noise")
        _validate_component_correlation_matrices(noise_cfg)

        bandwidth_hz = _resolved_detection_bandwidth_hz(cfg, noise_cfg)
        sample_rate_hz = _resolved_electrical_sample_rate_hz(
            noise_cfg,
            bandwidth_hz=bandwidth_hz,
        )
        if sample_rate_hz + 1e-12 < 2.0 * bandwidth_hz:
            raise ConfigValidationError(
                "noise.sample_rate_Hz must be at least twice noise.detection_bandwidth_Hz."
            )
        cutoff_hz = _resolved_low_frequency_cutoff_hz(noise_cfg)
        if cutoff_hz > bandwidth_hz:
            raise ConfigValidationError(
                "noise.low_frequency_cutoff_Hz must not exceed noise.detection_bandwidth_Hz."
            )

    sim = cfg.get("sim")
    sim_cfg: Mapping[str, Any] | None = None
    if sim is not None:
        sim_cfg = _as_mapping(sim, "sim")
        _optional_positive(sim_cfg, "dt_s", "sim")
        _optional_positive(sim_cfg, "temperature_K", "sim")
        _optional_positive(sim_cfg, "time_window_s", "sim")

    detection = cfg.get("detection")
    detection_cfg: Mapping[str, Any] | None = None
    min_decision_samples: int | None = None
    if detection is not None:
        detection_cfg = _as_mapping(detection, "detection")
        _optional_positive(detection_cfg, "decision_window_s", "detection")
        if "decision_window_fraction" in detection_cfg and detection_cfg.get("decision_window_fraction") is not None:
            fraction = _finite_float(detection_cfg["decision_window_fraction"], "detection.decision_window_fraction")
            if not (0.1 <= fraction <= 1.0):
                raise ConfigValidationError("detection.decision_window_fraction must be in [0.1, 1].")
        _optional_nonnegative(detection_cfg, "decision_window_start_s", "detection")
        # A missing policy means fraction_of_ts; an explicit null is refused, as in the engine.
        if "decision_window_policy" in detection_cfg:
            raw_policy = detection_cfg.get("decision_window_policy")
            if raw_policy is None or str(raw_policy).strip().lower() not in DECISION_WINDOW_POLICIES:
                raise ConfigValidationError(
                    "detection.decision_window_policy must be one of: "
                    + ", ".join(_DECISION_WINDOW_POLICIES)
                    + f" (got {raw_policy!r}). Omit the key to use fraction_of_ts."
                )
        anchor = _decision_window_anchor(detection_cfg)
        if anchor is not None and anchor not in DECISION_WINDOW_ANCHORS:
            raise ConfigValidationError(
                "detection.decision_window_anchor must be one of: "
                + ", ".join(_DECISION_WINDOW_ANCHORS)
                + f" (got {detection_cfg.get('decision_window_anchor')!r})."
            )
        offset_anchor = anchor == "offset"
        if offset_anchor:
            if detection_cfg.get("decision_window_start_s") is None:
                raise ConfigValidationError(
                    "detection.decision_window_start_s is required when "
                    "detection.decision_window_anchor is 'offset'."
                )
            window_policy = str(
                detection_cfg.get("decision_window_policy", "fraction_of_ts")
            ).strip().lower()
            if window_policy in NON_FIXED_DECISION_WINDOW_POLICIES:
                raise ConfigValidationError(
                    "detection.decision_window_anchor 'offset' requires "
                    "detection.decision_window_policy: fixed."
                )
        elif detection_cfg.get("decision_window_start_s") is not None:
            raise ConfigValidationError(
                "detection.decision_window_start_s is only used with "
                "detection.decision_window_anchor: offset."
            )
        if "min_decision_samples" in detection_cfg and detection_cfg.get("min_decision_samples") is not None:
            min_decision_samples = _positive_int(
                detection_cfg["min_decision_samples"],
                "detection.min_decision_samples",
            )

    if "lod_distances_um" in cfg:
        _validate_distance_grid(cfg["lod_distances_um"], "lod_distances_um")
    if "distances_um" in cfg:
        _validate_distance_grid(cfg["distances_um"], "distances_um")
    if "Nm_range" in cfg:
        _validate_nm_grid(cfg["Nm_range"], "Nm_range")

    pipeline = cfg.get("pipeline")
    if pipeline is not None:
        pipe = _as_mapping(pipeline, "pipeline")
        _optional_positive(pipe, "symbol_period_s", "pipeline")
        _validate_burst_config(pipe, "pipeline", fallback=cfg)
        _optional_positive(pipe, "min_symbol_period_s", "pipeline")
        _optional_positive(pipe, "distance_um", "pipeline")
        _optional_positive_int(pipe, "Nm_per_symbol", "pipeline")
        if "sequence_length" in pipe:
            _positive_int(pipe["sequence_length"], "pipeline.sequence_length")
        if pipe.get("warmup_symbols") is not None:
            warmup_symbols = _nonnegative_int(pipe["warmup_symbols"], "pipeline.warmup_symbols")
            if "sequence_length" in pipe and warmup_symbols >= _positive_int(
                pipe["sequence_length"], "pipeline.sequence_length"
            ):
                raise ConfigValidationError(
                    "pipeline.warmup_symbols must be smaller than pipeline.sequence_length."
                )
        _optional_positive_int(pipe, "lod_nm_min", "pipeline")
        _optional_positive_int(pipe, "lod_nm_max", "pipeline")
        if "lod_nm_min" in pipe and "lod_nm_max" in pipe:
            if _finite_float(pipe["lod_nm_max"], "pipeline.lod_nm_max") <= _finite_float(pipe["lod_nm_min"], "pipeline.lod_nm_min"):
                raise ConfigValidationError("pipeline.lod_nm_max must exceed pipeline.lod_nm_min.")
        _optional_positive_int(pipe, "isi_memory", "pipeline")
        _optional_positive_int(pipe, "isi_memory_symbols", "pipeline")
        _optional_positive_int(pipe, "isi_memory_cap_symbols", "pipeline")
        _optional_positive_int(pipe, "max_isi_work_samples_per_symbol", "pipeline")
        _optional_nonnegative(pipe, "ctrl_reference_gain", "pipeline")
        for key in (
            "distance_warning_min_um",
            "distance_hard_safety_min_um",
            "distance_warning_threshold_um",
            "distance_hard_safety_max_um",
        ):
            _optional_positive(pipe, key, "pipeline")
        if (
            "distance_warning_min_um" in pipe
            and "distance_hard_safety_min_um" in pipe
            and pipe.get("distance_warning_min_um") is not None
            and pipe.get("distance_hard_safety_min_um") is not None
            and _finite_float(pipe["distance_warning_min_um"], "pipeline.distance_warning_min_um")
            <= _finite_float(pipe["distance_hard_safety_min_um"], "pipeline.distance_hard_safety_min_um")
        ):
            raise ConfigValidationError(
                "pipeline.distance_warning_min_um must exceed pipeline.distance_hard_safety_min_um."
            )
        if (
            "distance_warning_threshold_um" in pipe
            and "distance_hard_safety_max_um" in pipe
            and pipe.get("distance_warning_threshold_um") is not None
            and pipe.get("distance_hard_safety_max_um") is not None
            and _finite_float(pipe["distance_hard_safety_max_um"], "pipeline.distance_hard_safety_max_um")
            <= _finite_float(pipe["distance_warning_threshold_um"], "pipeline.distance_warning_threshold_um")
        ):
            raise ConfigValidationError(
                "pipeline.distance_hard_safety_max_um must exceed pipeline.distance_warning_threshold_um."
            )
        if "guard_factor" in pipe and pipe.get("guard_factor") is not None:
            guard_factor = _finite_float(pipe["guard_factor"], "pipeline.guard_factor")
            if guard_factor <= -1.0:
                raise ConfigValidationError("pipeline.guard_factor must be greater than -1.0.")
        if "csk_levels" in pipe:
            if _positive_int(pipe["csk_levels"], "pipeline.csk_levels") < 2:
                raise ConfigValidationError("pipeline.csk_levels must be at least 2.")
        if "csk_leakage_frac" in pipe and pipe.get("csk_leakage_frac") is not None:
            leakage_frac = _nonnegative_float(pipe["csk_leakage_frac"], "pipeline.csk_leakage_frac")
            if leakage_frac > 1.0:
                raise ConfigValidationError("pipeline.csk_leakage_frac must be between 0 and 1.")
        gate_dims = pipe.get("gate_dimensions_um")
        if gate_dims is not None:
            gate_cfg = _as_mapping(gate_dims, "pipeline.gate_dimensions_um")
            _optional_positive(gate_cfg, "width", "pipeline.gate_dimensions_um")
            _optional_positive(gate_cfg, "height", "pipeline.gate_dimensions_um")
        channel_distances = pipe.get("channel_distances")
        if channel_distances is not None:
            channel_map = _as_mapping(channel_distances, "pipeline.channel_distances")
            required_channels = {"DA", "SERO", "CTRL"}
            provided_channels = set(channel_map)
            unknown_channels = provided_channels - required_channels
            if unknown_channels:
                unknown = ", ".join(sorted(unknown_channels))
                raise ConfigValidationError(
                    "pipeline.channel_distances contains unknown channel key(s): "
                    f"{unknown}. Expected DA, SERO, and CTRL."
                )
            missing_channels = required_channels - provided_channels
            if missing_channels:
                missing = ", ".join(sorted(missing_channels))
                raise ConfigValidationError(
                    "pipeline.channel_distances must define DA, SERO, and CTRL; "
                    f"missing {missing}."
                )
            for channel, distance in channel_map.items():
                _positive_float(distance, f"pipeline.channel_distances.{channel}")

        if sim_cfg is not None and "dt_s" in sim_cfg and "symbol_period_s" in pipe:
            dt_s = _positive_float(sim_cfg["dt_s"], "sim.dt_s")
            symbol_period_s = _positive_float(pipe["symbol_period_s"], "pipeline.symbol_period_s")
            samples_per_symbol = _integer_sample_count(symbol_period_s, dt_s)
            if detection_cfg is not None and detection_cfg.get("decision_window_s") is not None:
                decision_window_policy = str(
                    detection_cfg.get("decision_window_policy", "fraction_of_ts")
                ).strip().lower()
                if decision_window_policy not in NON_FIXED_DECISION_WINDOW_POLICIES:
                    decision_window_s = _positive_float(
                        detection_cfg["decision_window_s"],
                        "detection.decision_window_s",
                    )
                    if decision_window_s > symbol_period_s:
                        raise ConfigValidationError(
                            "detection.decision_window_s must not exceed pipeline.symbol_period_s "
                            "when detection.decision_window_policy is fixed."
                        )
                    _validate_grid_multiple(
                        decision_window_s,
                        dt_s,
                        "detection.decision_window_s",
                    )
            if detection_cfg is not None and _decision_window_anchor(detection_cfg) == "offset":
                _validate_offset_decision_window(
                    detection_cfg,
                    symbol_period_s=symbol_period_s,
                    dt_s=dt_s,
                    electrical_sample_rate_hz=_resolved_electrical_sample_rate_hz(
                        noise_cfg or {},
                        bandwidth_hz=_resolved_detection_bandwidth_hz(cfg, noise_cfg),
                    ),
                    min_decision_samples=min_decision_samples,
                )
            if min_decision_samples is not None and symbol_period_s < min_decision_samples * dt_s:
                required_decision_window_s = min_decision_samples * dt_s
                raise ConfigValidationError(
                    "pipeline.symbol_period_s must be at least "
                    "detection.min_decision_samples * sim.dt_s "
                    f"({required_decision_window_s:.3g} s required, got {symbol_period_s:.3g} s)."
                )
            analysis_payload = cfg.get("analysis")
            analysis_map = _as_mapping(analysis_payload, "analysis") if analysis_payload is not None else {}
            max_samples_per_symbol = _sample_budget_limit(
                pipe,
                analysis_map,
                "max_samples_per_symbol",
                DEFAULT_MAX_SAMPLES_PER_SYMBOL,
            )
            if samples_per_symbol > max_samples_per_symbol:
                raise ConfigValidationError(
                    "sample budget exceeded: pipeline.symbol_period_s / sim.dt_s "
                    f"produces {samples_per_symbol:.3g} samples per symbol, above {max_samples_per_symbol}."
                )
            sequence_length = _positive_int(pipe.get("sequence_length", 1), "pipeline.sequence_length")
            max_total_samples = _sample_budget_limit(
                pipe,
                analysis_map,
                "max_total_sequence_samples",
                DEFAULT_MAX_TOTAL_SEQUENCE_SAMPLES,
            )
            if samples_per_symbol * sequence_length > max_total_samples:
                raise ConfigValidationError(
                    "sample budget exceeded: pipeline.symbol_period_s / sim.dt_s * sequence_length "
                    f"is {samples_per_symbol * sequence_length:.3g}, above {max_total_samples}."
                )
        if sim_cfg is not None and "dt_s" in sim_cfg and "min_symbol_period_s" in pipe:
            dt_s = _positive_float(sim_cfg["dt_s"], "sim.dt_s")
            min_symbol_period_s = _positive_float(pipe["min_symbol_period_s"], "pipeline.min_symbol_period_s")
            _validate_grid_multiple(min_symbol_period_s, dt_s, "pipeline.min_symbol_period_s")

        if noise_cfg is not None and pipe.get("symbol_period_s") is not None:
            bandwidth_hz = _resolved_detection_bandwidth_hz(cfg, noise_cfg)
            sample_rate_hz = _resolved_electrical_sample_rate_hz(
                noise_cfg,
                bandwidth_hz=bandwidth_hz,
            )
            symbol_period_s = _positive_float(
                pipe["symbol_period_s"],
                "pipeline.symbol_period_s",
            )
            exact_electrical_samples = symbol_period_s * sample_rate_hz
            samples_per_symbol = int(round(exact_electrical_samples))
            tolerance = max(1e-9, 1e-12 * max(abs(exact_electrical_samples), 1.0))
            if abs(exact_electrical_samples - samples_per_symbol) > tolerance:
                raise ConfigValidationError(
                    "pipeline.symbol_period_s must contain an integer number of electrical samples "
                    "at noise.sample_rate_Hz."
                )
            sequence_length = _positive_int(
                pipe.get("sequence_length", 1),
                "pipeline.sequence_length",
            )
            maximum = _positive_int(
                noise_cfg.get(
                    "max_electrical_sequence_samples",
                    DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES,
                ),
                "noise.max_electrical_sequence_samples",
            )
            total_samples = samples_per_symbol * sequence_length
            if total_samples > maximum:
                raise ConfigValidationError(
                    "electrical sample budget exceeded: pipeline.symbol_period_s * "
                    "noise.sample_rate_Hz * pipeline.sequence_length "
                    f"is {total_samples:.3g}, above {maximum}."
                )

    analysis = cfg.get("analysis")
    if analysis is not None:
        analysis_cfg = _as_mapping(analysis, "analysis")
        for key in ("anchor_distance_um", "device_anchor_distance_um", "isi_anchor_distance_um"):
            _optional_positive(analysis_cfg, key, "analysis")
        _optional_nonnegative(analysis_cfg, "ts_cap_s", "analysis")
        _optional_nonnegative_int(analysis_cfg, "guard_samples_cap", "analysis")
        _optional_nonnegative(analysis_cfg, "binding_tau_factor", "analysis")
        _optional_positive_int(analysis_cfg, "isi_memory_cap_symbols", "analysis")
        _optional_positive_int(analysis_cfg, "max_isi_work_samples_per_symbol", "analysis")

    dashboard = cfg.get("dashboard")
    if dashboard is not None:
        dashboard_cfg = _as_mapping(dashboard, "dashboard")
        for key in (
            "nm_warning_threshold",
            "nm_hard_safety_max",
            "distance_warning_min_um",
            "distance_hard_safety_min_um",
            "distance_warning_threshold_um",
            "distance_hard_safety_max_um",
            "oect_signal_current_warning_A",
            "oect_signal_current_hard_max_A",
            "release_duration_fraction_warning_threshold",
        ):
            _optional_positive(dashboard_cfg, key, "dashboard")
        if "max_distance_grid_points" in dashboard_cfg and dashboard_cfg.get("max_distance_grid_points") is not None:
            _positive_int(dashboard_cfg["max_distance_grid_points"], "dashboard.max_distance_grid_points")
        for key in (
            "dynamic_symbol_period_warning_s",
            "samples_per_symbol_warning_threshold",
            "dynamic_total_samples_warning_threshold",
            "binding_step_probability_warning_threshold",
            "unbinding_step_probability_warning_threshold",
            "binding_step_probability_hard_max",
            "unbinding_step_probability_hard_max",
        ):
            _optional_positive(dashboard_cfg, key, "dashboard")
        if (
            "nm_warning_threshold" in dashboard_cfg
            and "nm_hard_safety_max" in dashboard_cfg
            and dashboard_cfg.get("nm_warning_threshold") is not None
            and dashboard_cfg.get("nm_hard_safety_max") is not None
            and _finite_float(dashboard_cfg["nm_hard_safety_max"], "dashboard.nm_hard_safety_max")
            <= _finite_float(dashboard_cfg["nm_warning_threshold"], "dashboard.nm_warning_threshold")
        ):
            raise ConfigValidationError("dashboard.nm_hard_safety_max must exceed dashboard.nm_warning_threshold.")
        if (
            "distance_warning_min_um" in dashboard_cfg
            and "distance_hard_safety_min_um" in dashboard_cfg
            and dashboard_cfg.get("distance_warning_min_um") is not None
            and dashboard_cfg.get("distance_hard_safety_min_um") is not None
            and _finite_float(dashboard_cfg["distance_warning_min_um"], "dashboard.distance_warning_min_um")
            <= _finite_float(dashboard_cfg["distance_hard_safety_min_um"], "dashboard.distance_hard_safety_min_um")
        ):
            raise ConfigValidationError(
                "dashboard.distance_warning_min_um must exceed dashboard.distance_hard_safety_min_um."
            )
        if (
            "distance_warning_threshold_um" in dashboard_cfg
            and "distance_hard_safety_max_um" in dashboard_cfg
            and dashboard_cfg.get("distance_warning_threshold_um") is not None
            and dashboard_cfg.get("distance_hard_safety_max_um") is not None
            and _finite_float(dashboard_cfg["distance_hard_safety_max_um"], "dashboard.distance_hard_safety_max_um")
            <= _finite_float(dashboard_cfg["distance_warning_threshold_um"], "dashboard.distance_warning_threshold_um")
        ):
            raise ConfigValidationError(
                "dashboard.distance_hard_safety_max_um must exceed dashboard.distance_warning_threshold_um."
            )
        if (
            "oect_signal_current_warning_A" in dashboard_cfg
            and "oect_signal_current_hard_max_A" in dashboard_cfg
            and dashboard_cfg.get("oect_signal_current_warning_A") is not None
            and dashboard_cfg.get("oect_signal_current_hard_max_A") is not None
            and _finite_float(dashboard_cfg["oect_signal_current_hard_max_A"], "dashboard.oect_signal_current_hard_max_A")
            <= _finite_float(dashboard_cfg["oect_signal_current_warning_A"], "dashboard.oect_signal_current_warning_A")
        ):
            raise ConfigValidationError(
                "dashboard.oect_signal_current_hard_max_A must exceed dashboard.oect_signal_current_warning_A."
            )
        if (
            "binding_step_probability_warning_threshold" in dashboard_cfg
            and "binding_step_probability_hard_max" in dashboard_cfg
            and dashboard_cfg.get("binding_step_probability_warning_threshold") is not None
            and dashboard_cfg.get("binding_step_probability_hard_max") is not None
            and _finite_float(
                dashboard_cfg["binding_step_probability_hard_max"],
                "dashboard.binding_step_probability_hard_max",
            )
            < _finite_float(
                dashboard_cfg["binding_step_probability_warning_threshold"],
                "dashboard.binding_step_probability_warning_threshold",
            )
        ):
            raise ConfigValidationError(
                "dashboard.binding_step_probability_hard_max must be at least "
                "dashboard.binding_step_probability_warning_threshold."
            )
        if (
            "unbinding_step_probability_warning_threshold" in dashboard_cfg
            and "unbinding_step_probability_hard_max" in dashboard_cfg
            and dashboard_cfg.get("unbinding_step_probability_warning_threshold") is not None
            and dashboard_cfg.get("unbinding_step_probability_hard_max") is not None
            and _finite_float(
                dashboard_cfg["unbinding_step_probability_hard_max"],
                "dashboard.unbinding_step_probability_hard_max",
            )
            < _finite_float(
                dashboard_cfg["unbinding_step_probability_warning_threshold"],
                "dashboard.unbinding_step_probability_warning_threshold",
            )
        ):
            raise ConfigValidationError(
                "dashboard.unbinding_step_probability_hard_max must be at least "
                "dashboard.unbinding_step_probability_warning_threshold."
            )
        if (
            "release_duration_fraction_warning_threshold" in dashboard_cfg
            and dashboard_cfg.get("release_duration_fraction_warning_threshold") is not None
            and _finite_float(
                dashboard_cfg["release_duration_fraction_warning_threshold"],
                "dashboard.release_duration_fraction_warning_threshold",
            )
            > 1.0
        ):
            raise ConfigValidationError("dashboard.release_duration_fraction_warning_threshold must not exceed 1.0.")


def _require_keys(mapping: Mapping[str, Any], keys: Sequence[str], parent: str) -> None:
    missing = [key for key in keys if key not in mapping or mapping.get(key) is None]
    if missing:
        joined = ", ".join(f"{parent}.{key}" for key in missing)
        raise ConfigValidationError(f"Dashboard launch configuration is missing required field(s): {joined}.")


def validate_launch_config_schema(config: Mapping[str, Any], *, source: str = "configuration") -> None:
    """Require a complete config shape before the dashboard offers a launch."""
    cfg = _as_mapping(config, source)
    missing_sections = [key for key in DASHBOARD_REQUIRED_SECTIONS if key not in cfg or cfg.get(key) is None]
    if missing_sections:
        joined = ", ".join(missing_sections)
        raise ConfigValidationError(f"Dashboard launch configuration is missing required section(s): {joined}.")

    _require_keys(_as_mapping(cfg["pipeline"], "pipeline"), DASHBOARD_REQUIRED_PIPELINE_KEYS, "pipeline")
    _require_keys(_as_mapping(cfg["oect"], "oect"), DASHBOARD_REQUIRED_OECT_KEYS, "oect")
    _require_keys(_as_mapping(cfg["sim"], "sim"), DASHBOARD_REQUIRED_SIM_KEYS, "sim")

    nts = _as_mapping(cfg["neurotransmitters"], "neurotransmitters")
    missing_nts = [name for name in DASHBOARD_REQUIRED_NEUROTRANSMITTERS if name not in nts]
    if missing_nts:
        joined = ", ".join(f"neurotransmitters.{name}" for name in missing_nts)
        raise ConfigValidationError(f"Dashboard launch configuration is missing required transmitter section(s): {joined}.")

    validate_physical_config(cfg, source=source)
    reject_engine_warmup_symbols(cfg)
    detection = cfg.get("detection")
    if isinstance(detection, Mapping) and _decision_window_anchor(detection) == "offset":
        raise ConfigValidationError(
            "detection.decision_window_anchor 'offset' (a fixed readout window) is supported for "
            "runs at a fixed symbol period only, such as direct src.pipeline.run_sequence calls. "
            "The packaged analysis stages derive pipeline.symbol_period_s per point (distance, "
            "guard-factor and symbol-period sweeps), where a fixed window cannot stay inside "
            "every symbol. Use the 'tail' or 'start' anchor for stage runs."
        )


def reject_engine_warmup_symbols(config: Mapping[str, Any]) -> None:
    """Refuse ``pipeline.warmup_symbols`` > 0 where the analysis layer would run the engine.

    The packaged analysis stages count errors and fit thresholds over every
    simulated symbol, so they do not support engine warm-up symbols.
    """
    pipeline = config.get("pipeline") if isinstance(config, Mapping) else None
    if not isinstance(pipeline, Mapping) or pipeline.get("warmup_symbols") is None:
        return
    warmup_symbols = _nonnegative_int(pipeline["warmup_symbols"], "pipeline.warmup_symbols")
    if warmup_symbols > 0:
        raise ConfigValidationError(
            f"pipeline.warmup_symbols={warmup_symbols} is not supported by the packaged analysis "
            "stages of this release; it is supported for direct src.pipeline.run_sequence calls. "
            "Remove it or set it to 0 for stage runs. The stages' own calibration warm-up is "
            "set with analysis.calibration_warmup_symbols."
        )


def validate_dashboard_launch_config(config: Mapping[str, Any], *, source: str = "configuration") -> None:
    """Apply the complete schema and physical checks required for a dashboard run."""
    validate_launch_config_schema(config, source=source)
    cfg = _as_mapping(config, source)
    _reject_critical_numeric_strings(cfg, source)
    oect = _as_mapping(cfg["oect"], "oect")
    if "tau_OECT_s" in oect and oect.get("tau_OECT_s") is not None:
        raise ConfigValidationError(
            "oect.tau_OECT_s is experimental/helper-only and is not used by the standard dashboard "
            "Monte Carlo receiver path. Remove it for dashboard launches."
        )
