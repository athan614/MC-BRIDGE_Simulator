"""Evaluate physical plausibility and workload limits before dashboard launches.

This layer reports errors, confirmable warnings, and bounded run-once overrides;
it does not mutate the user's saved configuration. New physical models should add
their checks here so every dashboard launch follows one auditable policy path.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import gamma as gamma_dist  # type: ignore

from analysis.common.config_validation import (
    DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ,
    DEFAULT_LOW_FREQUENCY_CUTOFF_HZ,
    DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES,
    DEFAULT_MAX_SAMPLES_PER_SYMBOL,
    DEFAULT_MAX_TOTAL_SEQUENCE_SAMPLES,
)
from analysis.dashboard.process import LaunchSpec
from analysis.services import selection
from src.constants import BOLTZMANN, get_nt_params, q_eff_tortuosity_policy, resolve_transport_physics
from src.mc_channel.timing import active_transmitter_channels, worst_active_channel_tail_s
from src.mc_channel.transport import resolve_transport_boundary
from src.mc_receiver.config_utils import resolve_oect_dc_current
from src.mc_receiver.noise import NOISE_COMPONENTS, validate_correlation_matrix

DEFAULT_NM_WARNING_THRESHOLD = 1_000_000.0
DEFAULT_NM_HARD_SAFETY_MAX = 1_000_000_000_000.0
DEFAULT_DISTANCE_WARNING_MIN_UM = 1.0
DEFAULT_DISTANCE_HARD_SAFETY_MIN_UM = 1e-3
DEFAULT_DISTANCE_WARNING_THRESHOLD_UM = 250.0
DEFAULT_DISTANCE_HARD_SAFETY_MAX_UM = 10_000.0
DEFAULT_MAX_DISTANCE_GRID_POINTS = 60
DEFAULT_DYNAMIC_SYMBOL_PERIOD_WARNING_S = 600.0
DEFAULT_SAMPLES_PER_SYMBOL_WARNING_THRESHOLD = 1_000_000.0
DEFAULT_DYNAMIC_TOTAL_SAMPLES_WARNING_THRESHOLD = 100_000_000_000.0
DEFAULT_BINDING_STEP_PROBABILITY_WARNING_THRESHOLD = 0.1
DEFAULT_UNBINDING_STEP_PROBABILITY_WARNING_THRESHOLD = 0.1
DEFAULT_BINDING_STEP_PROBABILITY_HARD_MAX = 0.1
DEFAULT_UNBINDING_STEP_PROBABILITY_HARD_MAX = 0.1
DEFAULT_OECT_SIGNAL_CURRENT_WARNING_A = 1e-2
DEFAULT_OECT_SIGNAL_CURRENT_HARD_MAX_A = 1.0
DEFAULT_OECT_SIGNAL_CURRENT_HEADROOM_WARNING_FRACTION = 0.1
DEFAULT_OECT_SIGNAL_CURRENT_HEADROOM_HARD_MAX = 1.0
DEFAULT_OECT_NOISE_CURRENT_WARNING_A = 1e-2
DEFAULT_OECT_NOISE_CURRENT_HARD_MAX_A = 1.0
DEFAULT_RELEASE_DURATION_FRACTION_WARNING_THRESHOLD = 0.05
DEFAULT_GAMMA_RELEASE_TAIL_QUANTILE = 0.99
DEFAULT_DIFFUSION_WARNING_MIN_M2_S = 1e-12
DEFAULT_DIFFUSION_WARNING_MAX_M2_S = 5e-9
DEFAULT_TORTUOSITY_WARNING_MIN = 1.0
DEFAULT_TORTUOSITY_WARNING_MAX = 4.0
DEFAULT_K_ON_WARNING_MIN_M_S = 1e2
DEFAULT_K_ON_WARNING_MAX_M_S = 1e8
DEFAULT_K_OFF_WARNING_MIN_S = 1e-5
DEFAULT_K_OFF_WARNING_MAX_S = 10.0
DEFAULT_TEMPERATURE_WARNING_MIN_K = 250.0
DEFAULT_TEMPERATURE_WARNING_MAX_K = 330.0
DEFAULT_TEMPERATURE_CELSIUS_LIKE_MAX = 100.0
DEFAULT_OECT_GM_WARNING_MIN_S = 1e-6
DEFAULT_OECT_GM_WARNING_MAX_S = 0.1
DEFAULT_OECT_CAPACITANCE_WARNING_MIN_F = 1e-12
DEFAULT_OECT_CAPACITANCE_WARNING_MAX_F = 1e-3
DEFAULT_OECT_RESISTANCE_WARNING_MIN_OHM = 1.0
DEFAULT_OECT_RESISTANCE_WARNING_MAX_OHM = 1e9
LOG_FLOAT_MAX = math.log(sys.float_info.max)
AVOGADRO = 6.02214076e23
ELEMENTARY_CHARGE_C = 1.602176634e-19
UM_TO_M = 1e-6
ACTIVE_RECEIVER_CHANNELS = frozenset({"DA", "SERO", "5HT"})
EXPECTED_Q_EFF_SIGN_BY_CHANNEL = {
    "DA": -1.0,
    "SERO": 1.0,
    "5HT": 1.0,
}
RELEASE_OVERLAP_CHOICE_ID = "release_duration_isi_off"

NM_VALUE_FLAGS = frozenset(
    {
        "--fixed-nm",
        "--nm",
        "--bias-nm",
        "--qeff-nm",
        "--distance-sweep-nm",
        "--lod-max-nm",
    }
)
NM_GRID_FLAGS = frozenset({"--nm-grid", "--nm-grid-mosk", "--nm-grid-csk", "--nm-grid-hybrid"})
DISTANCE_VALUE_FLAGS = frozenset({"--distance-um"})
DISTANCE_GRID_FLAGS = frozenset({"--distances"})
NM_SWEEP_STAGE_IDS = frozenset({1, 12})
LOD_NM_STAGE_IDS = frozenset({2, 4, 12})
DISTANCE_SWEEP_STAGE_IDS = frozenset({2, 4, 12})
DISTANCE_GRID_SOURCE_MARKERS = (
    "distance grid",
    "lod_distances_um",
    "distances_um",
    "--distances",
)


@dataclass(frozen=True)
class DashboardSafetyLimits:
    """Configurable warning and hard-stop thresholds for launch evaluation."""
    nm_warning_threshold: float = DEFAULT_NM_WARNING_THRESHOLD
    nm_hard_safety_max: float = DEFAULT_NM_HARD_SAFETY_MAX
    distance_warning_min_um: float = DEFAULT_DISTANCE_WARNING_MIN_UM
    distance_hard_safety_min_um: float = DEFAULT_DISTANCE_HARD_SAFETY_MIN_UM
    distance_warning_threshold_um: float = DEFAULT_DISTANCE_WARNING_THRESHOLD_UM
    distance_hard_safety_max_um: float = DEFAULT_DISTANCE_HARD_SAFETY_MAX_UM
    max_distance_grid_points: int = DEFAULT_MAX_DISTANCE_GRID_POINTS
    dynamic_symbol_period_warning_s: float = DEFAULT_DYNAMIC_SYMBOL_PERIOD_WARNING_S
    samples_per_symbol_warning_threshold: float = DEFAULT_SAMPLES_PER_SYMBOL_WARNING_THRESHOLD
    dynamic_total_samples_warning_threshold: float = DEFAULT_DYNAMIC_TOTAL_SAMPLES_WARNING_THRESHOLD
    max_samples_per_symbol: int = DEFAULT_MAX_SAMPLES_PER_SYMBOL
    max_total_sequence_samples: int = DEFAULT_MAX_TOTAL_SEQUENCE_SAMPLES
    binding_step_probability_warning_threshold: float = DEFAULT_BINDING_STEP_PROBABILITY_WARNING_THRESHOLD
    unbinding_step_probability_warning_threshold: float = DEFAULT_UNBINDING_STEP_PROBABILITY_WARNING_THRESHOLD
    binding_step_probability_hard_max: float = DEFAULT_BINDING_STEP_PROBABILITY_HARD_MAX
    unbinding_step_probability_hard_max: float = DEFAULT_UNBINDING_STEP_PROBABILITY_HARD_MAX
    oect_signal_current_warning_A: float = DEFAULT_OECT_SIGNAL_CURRENT_WARNING_A
    oect_signal_current_hard_max_A: float = DEFAULT_OECT_SIGNAL_CURRENT_HARD_MAX_A
    oect_signal_current_headroom_warning_fraction: float = DEFAULT_OECT_SIGNAL_CURRENT_HEADROOM_WARNING_FRACTION
    oect_signal_current_headroom_hard_max: float = DEFAULT_OECT_SIGNAL_CURRENT_HEADROOM_HARD_MAX
    oect_noise_current_warning_A: float = DEFAULT_OECT_NOISE_CURRENT_WARNING_A
    oect_noise_current_hard_max_A: float = DEFAULT_OECT_NOISE_CURRENT_HARD_MAX_A
    release_duration_fraction_warning_threshold: float = DEFAULT_RELEASE_DURATION_FRACTION_WARNING_THRESHOLD
    gamma_release_tail_quantile: float = DEFAULT_GAMMA_RELEASE_TAIL_QUANTILE


@dataclass(frozen=True)
class _SymbolPeriodCandidate:
    symbol_period_s: float
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class _ElectricalNoiseLaunchModel:
    sample_rate_hz: float
    bandwidth_hz: float
    low_frequency_cutoff_hz: float
    symbol_period_s: float
    sequence_length: int
    samples_per_symbol: int
    total_samples: int
    maximum_samples: int
    correlations: Mapping[str, np.ndarray]
    ctrl_reference_gain: float

    @property
    def sequence_duration_s(self) -> float:
        return self.symbol_period_s * self.sequence_length


@dataclass(frozen=True)
class LaunchSafetyReport:
    """Immutable decision record presented before a process may be started."""
    errors: tuple[dict[str, str], ...] = ()
    warnings: tuple[dict[str, str], ...] = ()
    choice_warnings: tuple[dict[str, str], ...] = ()
    override_warnings: tuple[dict[str, str], ...] = ()
    run_once_overrides: Mapping[str, int] | None = None
    run_once_config_overrides: Mapping[str, Any] | None = None

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    @property
    def needs_confirmation(self) -> bool:
        return bool(self.warnings or self.choice_warnings or self.override_warnings)

    @property
    def needs_budget_override(self) -> bool:
        return bool(self.override_warnings and self.run_once_overrides)

    @property
    def needs_run_once_override(self) -> bool:
        return bool(self.run_once_overrides or self.run_once_config_overrides)


def _positive_float(value: Any, *, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")
    return number


def _positive_int(value: Any, *, name: str) -> int:
    number = _positive_float(value, name=name)
    if not float(number).is_integer():
        raise ValueError(f"{name} must be a positive integer.")
    return int(number)


def safety_limits_from_config(config: Mapping[str, Any] | None) -> DashboardSafetyLimits:
    """Resolve safety thresholds from trusted configuration with validated defaults."""
    cfg = config if isinstance(config, Mapping) else {}
    dashboard_cfg = cfg.get("dashboard")
    dashboard = dashboard_cfg if isinstance(dashboard_cfg, Mapping) else {}
    pipeline_cfg = cfg.get("pipeline")
    pipeline = pipeline_cfg if isinstance(pipeline_cfg, Mapping) else {}
    analysis_cfg = cfg.get("analysis")
    analysis = analysis_cfg if isinstance(analysis_cfg, Mapping) else {}

    nm_warning = _positive_float(
        dashboard.get("nm_warning_threshold", pipeline.get("nm_warning_threshold", DEFAULT_NM_WARNING_THRESHOLD)),
        name="dashboard.nm_warning_threshold",
    )
    nm_hard = _positive_float(
        dashboard.get("nm_hard_safety_max", pipeline.get("nm_hard_safety_max", DEFAULT_NM_HARD_SAFETY_MAX)),
        name="dashboard.nm_hard_safety_max",
    )
    distance_warning = _positive_float(
        dashboard.get(
            "distance_warning_threshold_um",
            pipeline.get("distance_warning_threshold_um", DEFAULT_DISTANCE_WARNING_THRESHOLD_UM),
        ),
        name="dashboard.distance_warning_threshold_um",
    )
    distance_warning_min = _positive_float(
        dashboard.get(
            "distance_warning_min_um",
            pipeline.get("distance_warning_min_um", DEFAULT_DISTANCE_WARNING_MIN_UM),
        ),
        name="dashboard.distance_warning_min_um",
    )
    distance_hard_min = _positive_float(
        dashboard.get(
            "distance_hard_safety_min_um",
            pipeline.get("distance_hard_safety_min_um", DEFAULT_DISTANCE_HARD_SAFETY_MIN_UM),
        ),
        name="dashboard.distance_hard_safety_min_um",
    )
    distance_hard = _positive_float(
        dashboard.get(
            "distance_hard_safety_max_um",
            pipeline.get("distance_hard_safety_max_um", DEFAULT_DISTANCE_HARD_SAFETY_MAX_UM),
        ),
        name="dashboard.distance_hard_safety_max_um",
    )
    max_distance_grid_points = _positive_int(
        dashboard.get("max_distance_grid_points", DEFAULT_MAX_DISTANCE_GRID_POINTS),
        name="dashboard.max_distance_grid_points",
    )
    dynamic_symbol_period_warning_s = _positive_float(
        dashboard.get("dynamic_symbol_period_warning_s", DEFAULT_DYNAMIC_SYMBOL_PERIOD_WARNING_S),
        name="dashboard.dynamic_symbol_period_warning_s",
    )
    samples_per_symbol_warning_threshold = _positive_float(
        dashboard.get("samples_per_symbol_warning_threshold", DEFAULT_SAMPLES_PER_SYMBOL_WARNING_THRESHOLD),
        name="dashboard.samples_per_symbol_warning_threshold",
    )
    dynamic_total_samples_warning_threshold = _positive_float(
        dashboard.get("dynamic_total_samples_warning_threshold", DEFAULT_DYNAMIC_TOTAL_SAMPLES_WARNING_THRESHOLD),
        name="dashboard.dynamic_total_samples_warning_threshold",
    )
    max_samples_per_symbol = _positive_int(
        pipeline.get(
            "max_samples_per_symbol",
            analysis.get("max_samples_per_symbol", DEFAULT_MAX_SAMPLES_PER_SYMBOL),
        ),
        name="pipeline.max_samples_per_symbol",
    )
    max_total_sequence_samples = _positive_int(
        pipeline.get(
            "max_total_sequence_samples",
            analysis.get("max_total_sequence_samples", DEFAULT_MAX_TOTAL_SEQUENCE_SAMPLES),
        ),
        name="pipeline.max_total_sequence_samples",
    )
    binding_step_probability_warning_threshold = _positive_float(
        dashboard.get("binding_step_probability_warning_threshold", DEFAULT_BINDING_STEP_PROBABILITY_WARNING_THRESHOLD),
        name="dashboard.binding_step_probability_warning_threshold",
    )
    unbinding_step_probability_warning_threshold = _positive_float(
        dashboard.get(
            "unbinding_step_probability_warning_threshold",
            DEFAULT_UNBINDING_STEP_PROBABILITY_WARNING_THRESHOLD,
        ),
        name="dashboard.unbinding_step_probability_warning_threshold",
    )
    binding_step_probability_hard_max = _positive_float(
        dashboard.get("binding_step_probability_hard_max", DEFAULT_BINDING_STEP_PROBABILITY_HARD_MAX),
        name="dashboard.binding_step_probability_hard_max",
    )
    unbinding_step_probability_hard_max = _positive_float(
        dashboard.get("unbinding_step_probability_hard_max", DEFAULT_UNBINDING_STEP_PROBABILITY_HARD_MAX),
        name="dashboard.unbinding_step_probability_hard_max",
    )
    oect_signal_current_warning = _positive_float(
        dashboard.get("oect_signal_current_warning_A", DEFAULT_OECT_SIGNAL_CURRENT_WARNING_A),
        name="dashboard.oect_signal_current_warning_A",
    )
    oect_signal_current_hard = _positive_float(
        dashboard.get("oect_signal_current_hard_max_A", DEFAULT_OECT_SIGNAL_CURRENT_HARD_MAX_A),
        name="dashboard.oect_signal_current_hard_max_A",
    )
    oect_signal_current_headroom_warning = _positive_float(
        dashboard.get(
            "oect_signal_current_headroom_warning_fraction",
            DEFAULT_OECT_SIGNAL_CURRENT_HEADROOM_WARNING_FRACTION,
        ),
        name="dashboard.oect_signal_current_headroom_warning_fraction",
    )
    oect_signal_current_headroom_hard = _positive_float(
        dashboard.get(
            "oect_signal_current_headroom_hard_max",
            DEFAULT_OECT_SIGNAL_CURRENT_HEADROOM_HARD_MAX,
        ),
        name="dashboard.oect_signal_current_headroom_hard_max",
    )
    oect_noise_current_warning = _positive_float(
        dashboard.get("oect_noise_current_warning_A", DEFAULT_OECT_NOISE_CURRENT_WARNING_A),
        name="dashboard.oect_noise_current_warning_A",
    )
    oect_noise_current_hard = _positive_float(
        dashboard.get("oect_noise_current_hard_max_A", DEFAULT_OECT_NOISE_CURRENT_HARD_MAX_A),
        name="dashboard.oect_noise_current_hard_max_A",
    )
    release_duration_fraction_warning = _positive_float(
        dashboard.get(
            "release_duration_fraction_warning_threshold",
            DEFAULT_RELEASE_DURATION_FRACTION_WARNING_THRESHOLD,
        ),
        name="dashboard.release_duration_fraction_warning_threshold",
    )
    gamma_release_tail_quantile = _positive_float(
        dashboard.get(
            "gamma_release_tail_quantile",
            DEFAULT_GAMMA_RELEASE_TAIL_QUANTILE,
        ),
        name="dashboard.gamma_release_tail_quantile",
    )
    if nm_hard <= nm_warning:
        raise ValueError("dashboard.nm_hard_safety_max must exceed dashboard.nm_warning_threshold.")
    if distance_warning_min <= distance_hard_min:
        raise ValueError("dashboard.distance_warning_min_um must exceed dashboard.distance_hard_safety_min_um.")
    if distance_hard <= distance_warning:
        raise ValueError(
            "dashboard.distance_hard_safety_max_um must exceed dashboard.distance_warning_threshold_um."
        )
    if oect_signal_current_hard <= oect_signal_current_warning:
        raise ValueError("dashboard.oect_signal_current_hard_max_A must exceed dashboard.oect_signal_current_warning_A.")
    if binding_step_probability_hard_max < binding_step_probability_warning_threshold:
        raise ValueError(
            "dashboard.binding_step_probability_hard_max must be at least "
            "dashboard.binding_step_probability_warning_threshold."
        )
    if unbinding_step_probability_hard_max < unbinding_step_probability_warning_threshold:
        raise ValueError(
            "dashboard.unbinding_step_probability_hard_max must be at least "
            "dashboard.unbinding_step_probability_warning_threshold."
        )
    if oect_signal_current_headroom_hard <= oect_signal_current_headroom_warning:
        raise ValueError(
            "dashboard.oect_signal_current_headroom_hard_max must exceed "
            "dashboard.oect_signal_current_headroom_warning_fraction."
        )
    if oect_noise_current_hard <= oect_noise_current_warning:
        raise ValueError("dashboard.oect_noise_current_hard_max_A must exceed dashboard.oect_noise_current_warning_A.")
    if release_duration_fraction_warning > 1.0:
        raise ValueError("dashboard.release_duration_fraction_warning_threshold must not exceed 1.0.")
    if gamma_release_tail_quantile >= 1.0:
        raise ValueError("dashboard.gamma_release_tail_quantile must be less than 1.0.")
    return DashboardSafetyLimits(
        nm_warning_threshold=nm_warning,
        nm_hard_safety_max=nm_hard,
        distance_warning_min_um=distance_warning_min,
        distance_hard_safety_min_um=distance_hard_min,
        distance_warning_threshold_um=distance_warning,
        distance_hard_safety_max_um=distance_hard,
        max_distance_grid_points=max_distance_grid_points,
        dynamic_symbol_period_warning_s=dynamic_symbol_period_warning_s,
        samples_per_symbol_warning_threshold=samples_per_symbol_warning_threshold,
        dynamic_total_samples_warning_threshold=dynamic_total_samples_warning_threshold,
        max_samples_per_symbol=max_samples_per_symbol,
        max_total_sequence_samples=max_total_sequence_samples,
        binding_step_probability_warning_threshold=binding_step_probability_warning_threshold,
        unbinding_step_probability_warning_threshold=unbinding_step_probability_warning_threshold,
        binding_step_probability_hard_max=binding_step_probability_hard_max,
        unbinding_step_probability_hard_max=unbinding_step_probability_hard_max,
        oect_signal_current_warning_A=oect_signal_current_warning,
        oect_signal_current_hard_max_A=oect_signal_current_hard,
        oect_signal_current_headroom_warning_fraction=oect_signal_current_headroom_warning,
        oect_signal_current_headroom_hard_max=oect_signal_current_headroom_hard,
        oect_noise_current_warning_A=oect_noise_current_warning,
        oect_noise_current_hard_max_A=oect_noise_current_hard,
        release_duration_fraction_warning_threshold=release_duration_fraction_warning,
        gamma_release_tail_quantile=gamma_release_tail_quantile,
    )


def _row(
    source: str,
    value: float | int | str,
    issue: str,
    action: str,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    row = {
        "Source": str(source),
        "Value": str(value),
        "Issue": str(issue),
        "Action": str(action),
    }
    if metadata:
        for key, item in metadata.items():
            row[str(key)] = _stringify_row_value(item)
    return row


def _stringify_row_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.6g}"
        return str(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return ", ".join(_stringify_row_value(item) for item in value)
    return str(value)


def _iter_flag_values(tokens: Sequence[str], value_flags: set[str] | frozenset[str]) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    token_list = [str(token) for token in tokens]
    index = 0
    while index < len(token_list):
        token = token_list[index]
        if token.startswith("--") and "=" in token:
            flag, value = token.split("=", 1)
            if flag in value_flags:
                values.append((flag, value))
        elif token in value_flags and index + 1 < len(token_list):
            values.append((token, token_list[index + 1]))
            index += 1
        index += 1
    return values


def _coerce_finite_positive(value: Any, *, source: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} must be numeric.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{source} must be finite and positive.")
    return number


def _config_pipeline(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    pipeline = config.get("pipeline")
    return pipeline if isinstance(pipeline, Mapping) else {}


def _config_root(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return config if isinstance(config, Mapping) else {}


def _selected_stage_ids(spec: LaunchSpec) -> set[int]:
    try:
        return {int(stage_id) for stage_id in spec.normalized_stage_ids()}
    except ValueError:
        return {int(stage_id) for stage_id in spec.stage_ids}


def _selected_modes(spec: LaunchSpec) -> set[str]:
    try:
        modes = spec.normalized_modes()
    except ValueError:
        modes = spec.modes
    return {selection.canonical_mode_name(str(mode)) for mode in modes}


def _mode_key_applies(mode_key: Any, selected_modes: set[str]) -> bool:
    text = str(mode_key).strip()
    return text.upper() == "ALL" or selection.canonical_mode_name(text) in selected_modes


def _normalize_nm_sequence(values: Any, *, source: str) -> list[int]:
    if isinstance(values, str):
        return selection.parse_nm_grid_spec(values)
    if isinstance(values, Sequence) and not isinstance(values, (bytes, bytearray, str)):
        return selection.normalize_nm_values(values)
    return selection.normalize_nm_values([values])


def _iter_config_nm_values(values: Any, *, source: str, selected_modes: set[str]) -> list[tuple[str, float]]:
    collected: list[tuple[str, float]] = []
    if isinstance(values, Mapping):
        for key, seq in values.items():
            if not _mode_key_applies(key, selected_modes):
                continue
            for value in _normalize_nm_sequence(seq, source=f"{source}.{key}"):
                collected.append((f"{source}.{key}", float(value)))
    else:
        for value in _normalize_nm_sequence(values, source=source):
            collected.append((source, float(value)))
    return collected


def _coerce_distance_sequence(values: Any, *, source: str) -> list[float]:
    if isinstance(values, str):
        return [
            _coerce_finite_positive(value, source=source)
            for value in selection.parse_float_list(values, label=source)
        ]
    if isinstance(values, Sequence) and not isinstance(values, (bytes, bytearray, str)):
        iterable = values
    elif values is None:
        iterable = []
    else:
        iterable = [values]

    distances: list[float] = []
    seen: set[float] = set()
    for item in iterable:
        distance = _coerce_finite_positive(item, source=source)
        key = round(distance, 6)
        if key not in seen:
            seen.add(key)
            distances.append(distance)
    return distances


def _iter_config_distance_values(values: Any, *, source: str, selected_modes: set[str]) -> list[tuple[str, float]]:
    collected: list[tuple[str, float]] = []
    if isinstance(values, Mapping):
        for key, seq in values.items():
            if not _mode_key_applies(key, selected_modes):
                continue
            for distance in _coerce_distance_sequence(seq, source=f"{source}.{key}"):
                collected.append((f"{source}.{key}", float(distance)))
    else:
        for distance in _coerce_distance_sequence(values, source=source):
            collected.append((source, float(distance)))
    return collected


def _collect_nm_values(spec: LaunchSpec, config: Mapping[str, Any] | None) -> list[tuple[str, float]]:
    values: list[tuple[str, float]] = []
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    stage_ids = _selected_stage_ids(spec)
    selected_modes = _selected_modes(spec)
    if pipeline.get("Nm_per_symbol") is not None:
        values.append(("config pipeline.Nm_per_symbol", _coerce_finite_positive(pipeline["Nm_per_symbol"], source="pipeline.Nm_per_symbol")))
    if pipeline.get("lod_nm_max") is not None and stage_ids & LOD_NM_STAGE_IDS:
        values.append(("config pipeline.lod_nm_max", _coerce_finite_positive(pipeline["lod_nm_max"], source="pipeline.lod_nm_max")))
    if root.get("Nm_range") is not None and stage_ids & NM_SWEEP_STAGE_IDS:
        values.extend(_iter_config_nm_values(root["Nm_range"], source="config Nm_range", selected_modes=selected_modes))

    if str(spec.nm_grid or "").strip():
        for value in selection.parse_nm_grid_spec(str(spec.nm_grid)):
            values.append(("Run setup Nm grid", float(value)))

    token_groups: list[tuple[str, Sequence[str]]] = [
        ("Runner advanced CLI", spec.runner_extra_args),
        ("Core child advanced CLI", spec.run_final_extra_args),
    ]
    token_groups.extend((f"Stage {int(stage_id)} child CLI", tokens) for stage_id, tokens in spec.stage_extra_args)
    for source, tokens in token_groups:
        for flag, value in _iter_flag_values(tokens, NM_VALUE_FLAGS):
            values.append((f"{source} {flag}", _coerce_finite_positive(value, source=flag)))
        for flag, value in _iter_flag_values(tokens, NM_GRID_FLAGS):
            for nm_value in selection.parse_nm_grid_spec(value):
                values.append((f"{source} {flag}", float(nm_value)))
    return values


def _collect_distance_values(spec: LaunchSpec, config: Mapping[str, Any] | None) -> list[tuple[str, float]]:
    values: list[tuple[str, float]] = []
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    stage_ids = _selected_stage_ids(spec)
    selected_modes = _selected_modes(spec)
    if pipeline.get("distance_um") is not None:
        values.append(
            (
                "config pipeline.distance_um",
                _coerce_finite_positive(pipeline["distance_um"], source="pipeline.distance_um"),
            )
        )
    channel_distances = pipeline.get("channel_distances")
    if isinstance(channel_distances, Mapping):
        for channel, distance in channel_distances.items():
            values.append(
                (
                    f"config pipeline.channel_distances.{channel}",
                    _coerce_finite_positive(distance, source=f"pipeline.channel_distances.{channel}"),
                )
            )

    if stage_ids & DISTANCE_SWEEP_STAGE_IDS:
        if root.get("lod_distances_um") is not None:
            values.extend(
                _iter_config_distance_values(
                    root["lod_distances_um"],
                    source="config lod_distances_um",
                    selected_modes=selected_modes,
                )
            )
        if root.get("distances_um") is not None:
            values.extend(
                _iter_config_distance_values(
                    root["distances_um"],
                    source="config distances_um",
                    selected_modes=selected_modes,
                )
            )
        if pipeline.get("distances_um") is not None:
            values.extend(
                _iter_config_distance_values(
                    pipeline["distances_um"],
                    source="config pipeline.distances_um",
                    selected_modes=selected_modes,
                )
            )

    if spec.distance_specs:
        parsed: Mapping[str, Sequence[float | int]]
        try:
            parsed = selection.parse_distance_overrides_float(spec.distance_specs)
        except ValueError:
            parsed = selection.parse_distance_overrides(spec.distance_specs)
        for mode, distances in parsed.items():
            for distance in distances:
                values.append((f"Run setup distance grid {mode}", float(distance)))

    token_groups: list[tuple[str, Sequence[str]]] = [
        ("Runner advanced CLI", spec.runner_extra_args),
        ("Core child advanced CLI", spec.run_final_extra_args),
    ]
    token_groups.extend((f"Stage {int(stage_id)} child CLI", tokens) for stage_id, tokens in spec.stage_extra_args)
    for source, tokens in token_groups:
        for flag, value in _iter_flag_values(tokens, DISTANCE_VALUE_FLAGS):
            values.append((f"{source} {flag}", _coerce_finite_positive(value, source=flag)))
        for flag, value in _iter_flag_values(tokens, DISTANCE_GRID_FLAGS):
            parsed: Mapping[str, Sequence[float | int]]
            try:
                parsed = selection.parse_distance_overrides_float([value])
            except ValueError:
                parsed = selection.parse_distance_overrides([value])
            for mode, distances in parsed.items():
                for distance in distances:
                    values.append((f"{source} {flag} {mode}", float(distance)))
    return values


def _distance_grid_point_count(distance_values: Sequence[tuple[str, float]]) -> int:
    count = 0
    for source, _ in distance_values:
        source_text = str(source)
        if any(marker in source_text for marker in DISTANCE_GRID_SOURCE_MARKERS):
            count += 1
    return count


def _selected_mode_labels(spec: LaunchSpec) -> tuple[str, ...]:
    try:
        modes = spec.normalized_modes()
    except ValueError:
        modes = spec.modes
    normalized = [selection.canonical_mode_name(str(mode)) for mode in modes]
    return tuple(dict.fromkeys(mode for mode in normalized if mode))


def _modes_for_key(mode_key: Any, selected_modes: Sequence[str]) -> tuple[str, ...]:
    text = str(mode_key).strip()
    if text.upper() == "ALL":
        return tuple(selected_modes)
    canonical = selection.canonical_mode_name(text)
    return (canonical,) if canonical in set(selected_modes) else ()


def _add_distance_job(
    jobs: list[tuple[str, str, float]],
    *,
    mode: str,
    source: str,
    distance_um: float,
    seen: set[tuple[str, float]],
) -> None:
    key = (selection.canonical_mode_name(str(mode)), round(float(distance_um), 6))
    if key in seen:
        return
    seen.add(key)
    jobs.append((key[0], source, float(distance_um)))


def _config_distance_jobs(
    values: Any,
    *,
    source: str,
    selected_modes: Sequence[str],
    seen: set[tuple[str, float]],
) -> list[tuple[str, str, float]]:
    jobs: list[tuple[str, str, float]] = []
    if isinstance(values, Mapping):
        for key, seq in values.items():
            modes = _modes_for_key(key, selected_modes)
            if not modes:
                continue
            for distance in _coerce_distance_sequence(seq, source=f"{source}.{key}"):
                for mode in modes:
                    _add_distance_job(
                        jobs,
                        mode=mode,
                        source=f"{source}.{key}",
                        distance_um=distance,
                        seen=seen,
                    )
    else:
        for distance in _coerce_distance_sequence(values, source=source):
            for mode in selected_modes:
                _add_distance_job(jobs, mode=mode, source=source, distance_um=distance, seen=seen)
    return jobs


def _distance_override_jobs(
    distance_specs: Sequence[str],
    *,
    source: str,
    selected_modes: Sequence[str],
    seen: set[tuple[str, float]],
) -> list[tuple[str, str, float]]:
    jobs: list[tuple[str, str, float]] = []
    if not distance_specs:
        return jobs
    parsed: Mapping[str, Sequence[float | int]]
    try:
        parsed = selection.parse_distance_overrides_float(distance_specs)
    except ValueError:
        parsed = selection.parse_distance_overrides(distance_specs)
    for mode_key, distances in parsed.items():
        for mode in _modes_for_key(mode_key, selected_modes):
            for distance in distances:
                _add_distance_job(
                    jobs,
                    mode=mode,
                    source=f"{source} {mode_key}",
                    distance_um=float(distance),
                    seen=seen,
                )
    return jobs


def _cli_distance_grid_jobs(
    spec: LaunchSpec,
    *,
    selected_modes: Sequence[str],
    seen: set[tuple[str, float]],
) -> list[tuple[str, str, float]]:
    jobs: list[tuple[str, str, float]] = []
    token_groups: list[tuple[str, Sequence[str]]] = [
        ("Runner advanced CLI", spec.runner_extra_args),
        ("Core child advanced CLI", spec.run_final_extra_args),
    ]
    token_groups.extend((f"Stage {int(stage_id)} child CLI", tokens) for stage_id, tokens in spec.stage_extra_args)
    for source, tokens in token_groups:
        for flag, value in _iter_flag_values(tokens, DISTANCE_GRID_FLAGS):
            jobs.extend(
                _distance_override_jobs(
                    [value],
                    source=f"{source} {flag}",
                    selected_modes=selected_modes,
                    seen=seen,
                )
            )
    return jobs


def _anchor_distance_jobs(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
    *,
    selected_modes: Sequence[str],
    seen: set[tuple[str, float]],
) -> list[tuple[str, str, float]]:
    pipeline = _config_pipeline(config)
    candidates: list[tuple[str, float]] = []
    if pipeline.get("distance_um") is not None:
        candidates.append(
            (
                "config pipeline.distance_um",
                _coerce_finite_positive(pipeline["distance_um"], source="pipeline.distance_um"),
            )
        )
    channel_distances = pipeline.get("channel_distances")
    if isinstance(channel_distances, Mapping):
        for channel, distance in channel_distances.items():
            candidates.append(
                (
                    f"config pipeline.channel_distances.{channel}",
                    _coerce_finite_positive(distance, source=f"pipeline.channel_distances.{channel}"),
                )
            )
    for source, tokens in (
        ("Runner advanced CLI", spec.runner_extra_args),
        ("Core child advanced CLI", spec.run_final_extra_args),
    ):
        for flag, value in _iter_flag_values(tokens, DISTANCE_VALUE_FLAGS):
            candidates.append((f"{source} {flag}", _coerce_finite_positive(value, source=flag)))
    for stage_id, tokens in spec.stage_extra_args:
        for flag, value in _iter_flag_values(tokens, DISTANCE_VALUE_FLAGS):
            candidates.append((f"Stage {int(stage_id)} child CLI {flag}", _coerce_finite_positive(value, source=flag)))

    if not candidates:
        return []
    source, distance = max(candidates, key=lambda item: item[1])
    jobs: list[tuple[str, str, float]] = []
    for mode in selected_modes:
        _add_distance_job(jobs, mode=mode, source=source, distance_um=distance, seen=seen)
    return jobs


def _collect_dynamic_distance_jobs(spec: LaunchSpec, config: Mapping[str, Any] | None) -> list[tuple[str, str, float]]:
    selected_modes = _selected_mode_labels(spec)
    if not selected_modes:
        return []
    stage_ids = _selected_stage_ids(spec)
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    seen: set[tuple[str, float]] = set()
    jobs: list[tuple[str, str, float]] = []

    jobs.extend(
        _distance_override_jobs(
            spec.distance_specs,
            source="Run setup distance grid",
            selected_modes=selected_modes,
            seen=seen,
        )
    )
    jobs.extend(_cli_distance_grid_jobs(spec, selected_modes=selected_modes, seen=seen))

    if not jobs and stage_ids & DISTANCE_SWEEP_STAGE_IDS:
        if root.get("lod_distances_um") is not None:
            jobs.extend(
                _config_distance_jobs(
                    root["lod_distances_um"],
                    source="config lod_distances_um",
                    selected_modes=selected_modes,
                    seen=seen,
                )
            )
        if root.get("distances_um") is not None:
            jobs.extend(
                _config_distance_jobs(
                    root["distances_um"],
                    source="config distances_um",
                    selected_modes=selected_modes,
                    seen=seen,
                )
            )
        if pipeline.get("distances_um") is not None:
            jobs.extend(
                _config_distance_jobs(
                    pipeline["distances_um"],
                    source="config pipeline.distances_um",
                    selected_modes=selected_modes,
                    seen=seen,
                )
            )

    if jobs:
        return jobs
    return _anchor_distance_jobs(spec, config, selected_modes=selected_modes, seen=seen)


def _optional_positive_config_float(mapping: Mapping[str, Any], key: str, name: str) -> float | None:
    if key not in mapping or mapping.get(key) is None:
        return None
    return _coerce_finite_positive(mapping[key], source=name)


def _optional_nonnegative_config_float(mapping: Mapping[str, Any], key: str, name: str) -> float | None:
    if key not in mapping or mapping.get(key) is None:
        return None
    try:
        number = float(mapping[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return number


def _truthy_config_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _binding_mode(config: Mapping[str, Any] | None) -> str:
    root = _config_root(config)
    binding_cfg = root.get("binding")
    binding = binding_cfg if isinstance(binding_cfg, Mapping) else {}
    return str(binding.get("mode", "reversible")).strip().lower()


def _allow_absorbing_binding(config: Mapping[str, Any] | None) -> bool:
    root = _config_root(config)
    binding_cfg = root.get("binding")
    binding = binding_cfg if isinstance(binding_cfg, Mapping) else {}
    return _truthy_config_flag(binding.get("allow_absorbing_binding", False))


def _dynamic_symbol_period_seconds(
    distance_um: float,
    config: Mapping[str, Any] | None,
    *,
    guard_factor_override: float | None = None,
    stage_ids: set[int] | None = None,
) -> float | None:
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    sim_cfg = root.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}

    dt_s = _optional_positive_config_float(sim, "dt_s", "sim.dt_s")
    if dt_s is None:
        return None

    policy, _policy_source = _dynamic_symbol_period_policy(config, stage_ids=stage_ids)
    binding_aware = _policy_is_binding_aware(policy)
    time_base = worst_active_channel_tail_s(root, fallback_distance_um=float(distance_um), include_binding=binding_aware)
    if not math.isfinite(time_base) or time_base <= 0.0:
        return None

    guard_factor_raw = guard_factor_override if guard_factor_override is not None else pipeline.get("guard_factor", 0.1)
    try:
        guard_factor = float(guard_factor_raw)
    except (TypeError, ValueError) as exc:
        name = "LaunchSpec.guard_factor" if guard_factor_override is not None else "pipeline.guard_factor"
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(guard_factor) or guard_factor <= -1.0:
        name = "LaunchSpec.guard_factor" if guard_factor_override is not None else "pipeline.guard_factor"
        raise ValueError(f"{name} must be finite and greater than -1.0.")
    raw_period = (1.0 + guard_factor) * time_base
    if binding_aware and raw_period < time_base:
        raw_period = time_base
    min_symbol_period = _coerce_finite_positive(
        pipeline.get("min_symbol_period_s", 5.0),
        source="pipeline.min_symbol_period_s",
    )
    samples = min_symbol_period / dt_s
    rounded = int(round(samples))
    tolerance = max(1e-9, 1e-12 * max(abs(samples), 1.0))
    if abs(samples - rounded) > tolerance:
        raise ValueError(
            "pipeline.min_symbol_period_s must be an integer multiple of sim.dt_s "
            f"for dynamic symbol-period runs; got {samples:.12g} samples."
        )
    return max(min_symbol_period, math.ceil(raw_period / dt_s) * dt_s)


def _dynamic_symbol_period_policy(
    config: Mapping[str, Any] | None,
    *,
    stage_ids: set[int] | None = None,
) -> tuple[str, str]:
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    analysis_cfg = root.get("analysis")
    analysis = analysis_cfg if isinstance(analysis_cfg, Mapping) else {}
    if stage_ids and 4 in stage_ids and analysis.get("stage4_symbol_period_policy") is not None:
        return str(analysis.get("stage4_symbol_period_policy")).strip().lower(), "analysis.stage4_symbol_period_policy"
    return str(pipeline.get("symbol_period_policy", "diffusion")).strip().lower(), "pipeline.symbol_period_policy"


def _dynamic_min_symbol_period_grid_error(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
) -> dict[str, str] | None:
    if not _collect_dynamic_distance_jobs(spec, config):
        return None
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    sim_cfg = root.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}
    dt_s = _optional_positive_config_float(sim, "dt_s", "sim.dt_s")
    if dt_s is None:
        return None
    min_symbol_period = _coerce_finite_positive(
        pipeline.get("min_symbol_period_s", 5.0),
        source="pipeline.min_symbol_period_s",
    )
    samples = min_symbol_period / dt_s
    rounded = int(round(samples))
    tolerance = max(1e-9, 1e-12 * max(abs(samples), 1.0))
    if abs(samples - rounded) <= tolerance:
        return None
    lower = max(1, math.floor(samples))
    upper = max(1, math.ceil(samples))
    suggestions = sorted({lower * dt_s, upper * dt_s})
    return _row(
        "pipeline.min_symbol_period_s",
        f"{min_symbol_period:.6g} s",
        (
            "Dynamic symbol-period minimum is not aligned to sim.dt_s, so the "
            "published max(T_min, ceil(raw/dt)*dt) formula can produce a non-grid Ts."
        ),
        "Choose a grid-aligned minimum symbol period before launching.",
        metadata={
            "sim.dt_s": f"{dt_s:.6g} s",
            "Samples": f"{samples:.12g}",
            "Nearest grid values": ", ".join(f"{value:.6g} s" for value in suggestions),
        },
    )


def _stage4_guard_values(config: Mapping[str, Any] | None) -> list[float]:
    root = _config_root(config)
    analysis_cfg = root.get("analysis")
    analysis = analysis_cfg if isinstance(analysis_cfg, Mapping) else {}
    raw_values = analysis.get("stage4_guard_values_tradeoff", analysis.get("stage4_guard_values"))
    values = selection.coerce_float_sequence(raw_values)
    if not values:
        values = [-0.75, -0.5, -0.33, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    if not bool(analysis.get("stage4_allow_negative_guard", False)):
        values = [value for value in values if float(value) >= 0.0]
    resolved: list[float] = []
    for value in values:
        guard = max(float(value), -0.95)
        if not any(math.isclose(guard, existing, rel_tol=0.0, abs_tol=1e-12) for existing in resolved):
            resolved.append(guard)
    return resolved or [0.0, 0.25, 0.5, 1.0]


def _stage4_guard_ts_cap(config: Mapping[str, Any] | None) -> float | None:
    root = _config_root(config)
    analysis_cfg = root.get("analysis")
    analysis = analysis_cfg if isinstance(analysis_cfg, Mapping) else {}
    raw_cap = analysis.get("stage4_guard_max_ts", analysis.get("ts_cap_s"))
    try:
        cap = float(raw_cap)
    except (TypeError, ValueError):
        return None
    if math.isfinite(cap) and cap > 0.0:
        return cap
    return None


def _last_positive_int_flag(spec: LaunchSpec, flags: frozenset[str]) -> int | None:
    value: int | None = None
    token_groups: list[Sequence[str]] = [spec.runner_extra_args, spec.run_final_extra_args]
    token_groups.extend(tokens for _, tokens in spec.stage_extra_args)
    for tokens in token_groups:
        for _, raw in _iter_flag_values(tokens, flags):
            value = _positive_int(raw, name="advanced CLI integer override")
    return value


def _preset_counts(spec: LaunchSpec) -> tuple[int | None, int | None]:
    preset = str(spec.preset or "").strip().lower()
    if preset == "verify":
        return 4, 200
    if preset in {"ieee", "production"}:
        return 50, 2000
    return None, None


def _effective_seed_count(spec: LaunchSpec, config: Mapping[str, Any] | None) -> int:
    override = _last_positive_int_flag(spec, frozenset({"--num-seeds"}))
    if override is not None:
        return override
    preset_seeds, _ = _preset_counts(spec)
    if preset_seeds is not None:
        return preset_seeds
    return _positive_int(spec.num_seeds, name="LaunchSpec.num_seeds")


def _base_sequence_length(spec: LaunchSpec, config: Mapping[str, Any] | None) -> int:
    override = _last_positive_int_flag(spec, frozenset({"--sequence-length"}))
    if override is not None:
        return override
    _, preset_sequence = _preset_counts(spec)
    if preset_sequence is not None:
        return preset_sequence
    if spec.sequence_length is not None:
        return _positive_int(spec.sequence_length, name="LaunchSpec.sequence_length")
    pipeline = _config_pipeline(config)
    return _positive_int(pipeline.get("sequence_length", 1), name="pipeline.sequence_length")


def _runtime_positive_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def _effective_sequence_length(spec: LaunchSpec, config: Mapping[str, Any] | None) -> int:
    stage_ids = _selected_stage_ids(spec)
    base_sequence = _base_sequence_length(spec, config)
    candidates = [base_sequence]
    lod_override = spec.lod_seq_len
    if lod_override is None:
        lod_override = _last_positive_int_flag(spec, frozenset({"--lod-seq-len"}))
    lod_validate_override = spec.lod_validate_seq_len
    if lod_validate_override is None:
        lod_validate_override = _last_positive_int_flag(spec, frozenset({"--lod-validate-seq-len"}))
    if stage_ids & DISTANCE_SWEEP_STAGE_IDS:
        if lod_override is not None:
            candidates.append(_positive_int(lod_override, name="LaunchSpec.lod_seq_len"))
        if lod_validate_override is not None:
            candidates.append(_positive_int(lod_validate_override, name="LaunchSpec.lod_validate_seq_len"))
    if 4 in stage_ids:
        root = _config_root(config)
        analysis_cfg = root.get("analysis")
        analysis = analysis_cfg if isinstance(analysis_cfg, Mapping) else {}
        tradeoff_sequence = _runtime_positive_int_or_none(analysis.get("stage4_tradeoff_sequence_length"))
        if tradeoff_sequence is not None:
            candidates.append(tradeoff_sequence)
        frontier_sequence = (
            _runtime_positive_int_or_none(analysis["stage4_frontier_sequence_length"])
            if "stage4_frontier_sequence_length" in analysis
            else 500
        )
        if frontier_sequence is not None:
            candidates.append(frontier_sequence)
        grid_sequence = _runtime_positive_int_or_none(analysis.get("stage4_grid_sequence_length", 200))
        candidates.append(grid_sequence if grid_sequence is not None else 200)
    return max(candidates)


def _ablation_branch_count(spec: LaunchSpec) -> int:
    return 2 if str(spec.ablation).strip().lower() == "both" else 1


def _fixed_symbol_period_workload_warnings(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    pipeline = _config_pipeline(config)
    if pipeline.get("symbol_period_s") is None:
        return [], [], {}
    root = _config_root(config)
    sim_cfg = root.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}
    dt_s = _optional_positive_config_float(sim, "dt_s", "sim.dt_s")
    if dt_s is None:
        return [], [], {}

    symbol_period_s = _coerce_finite_positive(pipeline["symbol_period_s"], source="pipeline.symbol_period_s")
    samples_per_symbol = symbol_period_s / dt_s
    sequence_length = _effective_sequence_length(spec, config)
    seed_count = _effective_seed_count(spec, config)
    branch_count = _ablation_branch_count(spec)
    selected_modes = _selected_mode_labels(spec)
    mode_count = max(len(selected_modes), 1)
    max_sequence_samples = samples_per_symbol * sequence_length
    total_samples = samples_per_symbol * sequence_length * seed_count * branch_count * mode_count
    metadata = {
        "Modes": selected_modes,
        "Mode count": mode_count,
        "Seeds": seed_count,
        "Sequence length": sequence_length,
        "CTRL branches": branch_count,
        "dt_s": f"{dt_s:.6g} s",
        "symbol_period_s": f"{symbol_period_s:.6g} s",
        "Ts basis": "pipeline.symbol_period_s",
        "Estimate basis": "fixed Ts=pipeline.symbol_period_s",
    }

    warnings: list[dict[str, str]] = []
    override_warnings: list[dict[str, str]] = []
    run_once_overrides: dict[str, int] = {}
    if samples_per_symbol > limits.max_samples_per_symbol:
        override_value = int(math.ceil(samples_per_symbol))
        run_once_overrides["pipeline.max_samples_per_symbol"] = override_value
        override_warnings.append(
            _row(
                "Backend samples per symbol budget",
                f"{samples_per_symbol:.6g}",
                (
                    "Fixed pipeline.symbol_period_s samples-per-symbol estimate exceeds backend "
                    f"max_samples_per_symbol={limits.max_samples_per_symbol}."
                ),
                "Blocked unless you create a run-only override after reviewing the workload.",
                metadata={
                    **metadata,
                    "Run-only override": f"pipeline.max_samples_per_symbol={override_value}",
                },
            )
        )
    elif samples_per_symbol > limits.samples_per_symbol_warning_threshold:
        warnings.append(
            _row(
                "Fixed samples per symbol",
                f"{samples_per_symbol:.6g}",
                (
                    "Fixed pipeline.symbol_period_s samples-per-symbol estimate exceeds warning threshold "
                    f"{limits.samples_per_symbol_warning_threshold:.6g}."
                ),
                "Reduce pipeline.symbol_period_s, increase sim.dt_s, or confirm the fixed sampled symbol is intentional.",
                metadata=metadata,
            )
        )
    if max_sequence_samples > limits.max_total_sequence_samples:
        override_value = int(math.ceil(max_sequence_samples))
        run_once_overrides["pipeline.max_total_sequence_samples"] = override_value
        override_warnings.append(
            _row(
                "Backend sequence sample budget",
                f"{max_sequence_samples:.6g}",
                (
                    "Fixed samples-per-symbol times sequence_length exceeds backend "
                    f"max_total_sequence_samples={limits.max_total_sequence_samples}."
                ),
                "Blocked unless you create a run-only override after reviewing the workload.",
                metadata={
                    **metadata,
                    "Max samples / symbol": f"{samples_per_symbol:.6g}",
                    "Run-only override": f"pipeline.max_total_sequence_samples={override_value}",
                },
            )
        )
    if total_samples > limits.dynamic_total_samples_warning_threshold:
        warnings.append(
            _row(
                "Estimated fixed-Ts workload",
                f"{total_samples:.6g} samples",
                (
                    "Estimated fixed pipeline.symbol_period_s sampled workload exceeds warning threshold "
                    f"{limits.dynamic_total_samples_warning_threshold:.6g} samples."
                ),
                "Review modes, sequence length, seeds, and CTRL ablation branches before launching.",
                metadata={
                    **metadata,
                    "Symbol samples across modes": f"{samples_per_symbol * mode_count:.6g}",
                    "Max samples / symbol": f"{samples_per_symbol:.6g}",
                },
            )
        )
    return warnings, override_warnings, run_once_overrides


def _dynamic_workload_warnings(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    root = _config_root(config)
    sim_cfg = root.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}
    dt_s = _optional_positive_config_float(sim, "dt_s", "sim.dt_s")
    if dt_s is None:
        return [], [], {}

    fixed_warnings, fixed_override_warnings, fixed_run_once_overrides = _fixed_symbol_period_workload_warnings(
        spec,
        config,
        limits=limits,
    )
    jobs = _collect_dynamic_distance_jobs(spec, config)
    if not jobs:
        return fixed_warnings, fixed_override_warnings, fixed_run_once_overrides

    stage_ids = _selected_stage_ids(spec)
    policy, policy_source = _dynamic_symbol_period_policy(config, stage_ids=stage_ids)
    stage4_selected = 4 in stage_ids
    guard_values = _stage4_guard_values(config) if stage4_selected else [spec.guard_factor]
    stage4_ts_cap = _stage4_guard_ts_cap(config) if stage4_selected else None
    skipped_stage4_guards: list[tuple[str, str, float, float, float]] = []
    estimates: list[tuple[str, str, float, float | None, float, float]] = []
    for mode, source, distance_um in jobs:
        for guard_factor in guard_values:
            symbol_period_s = _dynamic_symbol_period_seconds(
                distance_um,
                config,
                guard_factor_override=guard_factor,
                stage_ids=stage_ids,
            )
            if symbol_period_s is None:
                continue
            if stage4_ts_cap is not None and symbol_period_s > stage4_ts_cap:
                skipped_stage4_guards.append((mode, source, distance_um, float(guard_factor), symbol_period_s))
                continue
            samples_per_symbol = symbol_period_s / dt_s
            estimates.append((mode, source, distance_um, guard_factor, symbol_period_s, samples_per_symbol))
    if not estimates:
        if skipped_stage4_guards:
            max_skipped = max(skipped_stage4_guards, key=lambda item: item[4])
            return [
                *fixed_warnings,
                _row(
                    "Stage 4 guard Ts cap",
                    f"{len(skipped_stage4_guards)} skipped",
                    "All Stage-4 guard candidates exceed analysis.stage4_guard_max_ts and are expected to be skipped.",
                    "Increase analysis.stage4_guard_max_ts or reduce the guard/distance grid if Stage 4 should run.",
                    metadata={
                        "Modes": _selected_mode_labels(spec),
                        "Stages": ",".join(str(stage_id) for stage_id in sorted(stage_ids)),
                        "Timing policy": policy,
                        "Timing policy source": policy_source,
                        "Stage-4 guard candidates": str(len(guard_values)),
                        "Stage-4 Ts cap": f"{stage4_ts_cap:.6g} s" if stage4_ts_cap is not None else "",
                        "Max skipped mode": max_skipped[0],
                        "Max skipped distance": f"{max_skipped[2]:.6g} um",
                        "Max skipped guard": f"{max_skipped[3]:.6g}",
                        "Max skipped Ts": f"{max_skipped[4]:.6g} s",
                    },
                )
            ], fixed_override_warnings, fixed_run_once_overrides
        return fixed_warnings, fixed_override_warnings, fixed_run_once_overrides

    sequence_length = _effective_sequence_length(spec, config)
    seed_count = _effective_seed_count(spec, config)
    branch_count = _ablation_branch_count(spec)
    symbol_sample_sum = sum(item[5] for item in estimates)
    total_samples = symbol_sample_sum * sequence_length * seed_count * branch_count
    max_sequence_samples = max(item[5] * sequence_length for item in estimates)
    max_estimate = max(estimates, key=lambda item: item[4])
    max_samples_estimate = max(estimates, key=lambda item: item[5])
    selected_modes = _selected_mode_labels(spec)
    metadata = {
        "Modes": selected_modes,
        "Distance points": len(estimates),
        "Seeds": seed_count,
        "Sequence length": sequence_length,
        "CTRL branches": branch_count,
        "dt_s": f"{dt_s:.6g} s",
        "Stages": ",".join(str(stage_id) for stage_id in sorted(stage_ids)),
        "Timing policy": policy,
        "Timing policy source": policy_source,
        "Estimate basis": "dynamic Ts=(1+guard)*max(diffusion t95, optional binding tau)",
    }
    if stage4_selected:
        metadata["Stage-4 guard candidates"] = str(len(guard_values))
        metadata["Stage-4 guard range"] = f"{min(guard_values):.6g}..{max(guard_values):.6g}"
        metadata["Stage-4 skipped guards"] = str(len(skipped_stage4_guards))
        if stage4_ts_cap is not None:
            metadata["Stage-4 Ts cap"] = f"{stage4_ts_cap:.6g} s"

    warnings: list[dict[str, str]] = list(fixed_warnings)
    override_warnings: list[dict[str, str]] = list(fixed_override_warnings)
    run_once_overrides: dict[str, int] = dict(fixed_run_once_overrides)
    if skipped_stage4_guards:
        max_skipped = max(skipped_stage4_guards, key=lambda item: item[4])
        warnings.append(
            _row(
                "Stage 4 guard Ts cap",
                f"{len(skipped_stage4_guards)} skipped",
                "Some Stage-4 guard candidates exceed analysis.stage4_guard_max_ts and are expected to be skipped.",
                "Review the guard grid/cap if these long-Ts guard points are scientifically required.",
                metadata={
                    **metadata,
                    "Max skipped mode": max_skipped[0],
                    "Max skipped distance": f"{max_skipped[2]:.6g} um",
                    "Max skipped guard": f"{max_skipped[3]:.6g}",
                    "Max skipped Ts": f"{max_skipped[4]:.6g} s",
                },
            )
        )
    if max_estimate[4] > limits.dynamic_symbol_period_warning_s:
        warnings.append(
            _row(
                "Estimated dynamic symbol period",
                f"{max_estimate[4]:.6g} s",
                (
                    "Dynamic symbol-period estimate exceeds warning threshold "
                    f"{limits.dynamic_symbol_period_warning_s:.6g} s."
                ),
                "Review the distance grid and guard/binding timing policy; allowed after expert confirmation.",
                metadata={
                    **metadata,
                    "Mode": max_estimate[0],
                    "Distance": f"{max_estimate[2]:.6g} um",
                    "Distance source": max_estimate[1],
                    "Guard factor": "config/default" if max_estimate[3] is None else f"{float(max_estimate[3]):.6g}",
                    "Samples / symbol": f"{max_estimate[5]:.6g}",
                },
            )
        )
    if max_samples_estimate[5] > limits.max_samples_per_symbol:
        override_value = int(math.ceil(max_samples_estimate[5]))
        run_once_overrides["pipeline.max_samples_per_symbol"] = max(
            int(run_once_overrides.get("pipeline.max_samples_per_symbol", 0)),
            override_value,
        )
        override_warnings.append(
            _row(
                "Backend samples per symbol budget",
                f"{max_samples_estimate[5]:.6g}",
                (
                    "Dynamic samples-per-symbol estimate exceeds backend "
                    f"max_samples_per_symbol={limits.max_samples_per_symbol}."
                ),
                "Blocked unless you create a run-only override after reviewing the workload.",
                metadata={
                    **metadata,
                    "Mode": max_samples_estimate[0],
                    "Distance": f"{max_samples_estimate[2]:.6g} um",
                    "Distance source": max_samples_estimate[1],
                    "Guard factor": "config/default" if max_samples_estimate[3] is None else f"{float(max_samples_estimate[3]):.6g}",
                    "Dynamic Ts": f"{max_samples_estimate[4]:.6g} s",
                    "Run-only override": f"pipeline.max_samples_per_symbol={override_value}",
                },
            )
        )
    elif max_samples_estimate[5] > limits.samples_per_symbol_warning_threshold:
        warnings.append(
            _row(
                "Estimated samples per symbol",
                f"{max_samples_estimate[5]:.6g}",
                (
                    "Dynamic samples-per-symbol estimate exceeds warning threshold "
                    f"{limits.samples_per_symbol_warning_threshold:.6g}."
                ),
                "Reduce distance, guard factor, or sim.dt_s workload, or confirm the long sampled symbol is intentional.",
                metadata={
                    **metadata,
                    "Mode": max_samples_estimate[0],
                    "Distance": f"{max_samples_estimate[2]:.6g} um",
                    "Distance source": max_samples_estimate[1],
                    "Guard factor": "config/default" if max_samples_estimate[3] is None else f"{float(max_samples_estimate[3]):.6g}",
                    "Dynamic Ts": f"{max_samples_estimate[4]:.6g} s",
                },
            )
        )
    if max_sequence_samples > limits.max_total_sequence_samples:
        override_value = int(math.ceil(max_sequence_samples))
        run_once_overrides["pipeline.max_total_sequence_samples"] = max(
            int(run_once_overrides.get("pipeline.max_total_sequence_samples", 0)),
            override_value,
        )
        override_warnings.append(
            _row(
                "Backend sequence sample budget",
                f"{max_sequence_samples:.6g}",
                (
                    "Dynamic samples-per-symbol times sequence_length exceeds backend "
                    f"max_total_sequence_samples={limits.max_total_sequence_samples}."
                ),
                "Blocked unless you create a run-only override after reviewing the workload.",
                metadata={
                    **metadata,
                    "Max samples / symbol": f"{max_samples_estimate[5]:.6g}",
                    "Run-only override": f"pipeline.max_total_sequence_samples={override_value}",
                },
            )
        )
    if total_samples > limits.dynamic_total_samples_warning_threshold:
        warnings.append(
            _row(
                "Estimated dynamic workload",
                f"{total_samples:.6g} samples",
                (
                    "Estimated dynamic sampled workload exceeds warning threshold "
                    f"{limits.dynamic_total_samples_warning_threshold:.6g} samples."
                ),
                "Review modes, distance points, sequence length, seeds, and CTRL ablation branches before launching.",
                metadata={
                    **metadata,
                    "Symbol samples across distance/mode points": f"{symbol_sample_sum:.6g}",
                    "Max dynamic Ts": f"{max_estimate[4]:.6g} s",
                    "Max samples / symbol": f"{max_samples_estimate[5]:.6g}",
                },
            )
        )
    return warnings, override_warnings, run_once_overrides


def _instant_peak_time_s(distance_m: float, d_eff: float, clearance_rate: float) -> float:
    diffusion_term = (distance_m**2) / (4.0 * d_eff)
    if clearance_rate > 0.0:
        discriminant = 2.25 + 4.0 * clearance_rate * diffusion_term
        return (-1.5 + math.sqrt(discriminant)) / (2.0 * clearance_rate)
    return diffusion_term / 1.5


def _instantaneous_peak_concentration_m(
    *,
    nm: float,
    distance_um: float,
    nt_cfg: Mapping[str, Any],
    config: Mapping[str, Any],
) -> float:
    d_value = _coerce_finite_positive(nt_cfg.get("D_m2_s"), source="neurotransmitter.D_m2_s")
    lambda_value = _coerce_finite_positive(nt_cfg.get("lambda"), source="neurotransmitter.lambda")
    try:
        alpha, clearance_rate = resolve_transport_physics(
            config,
            default_alpha=0.2,
            default_clearance_rate=0.0,
        )
    except ValueError:
        alpha = _coerce_finite_positive(config.get("alpha", 0.2), source="alpha")
        clearance_rate = _optional_nonnegative_config_float(config, "clearance_rate", "clearance_rate")
        if clearance_rate is None:
            clearance_rate = 0.0
    d_eff = d_value / (lambda_value**2)
    distance_m = float(distance_um) * UM_TO_M
    t_peak = _instant_peak_time_s(distance_m, d_eff, clearance_rate)
    if not math.isfinite(t_peak) or t_peak <= 0.0:
        return 0.0
    exponent = -((distance_m**2) / (4.0 * d_eff * t_peak)) - clearance_rate * t_peak
    if exponent < -745.0:
        return 0.0
    prefactor_denominator = alpha * ((4.0 * math.pi * d_eff * t_peak) ** 1.5)
    if prefactor_denominator <= 0.0:
        return float("inf")
    # A reflecting plane through the gate doubles the concentration at the gate
    # (image source). An unresolvable boundary keeps the upper bound.
    transport_cfg = config.get("transport")
    try:
        boundary = resolve_transport_boundary(
            {"transport": dict(transport_cfg) if isinstance(transport_cfg, Mapping) else transport_cfg}
        )
    except ValueError:
        boundary = "reflecting_plane"
    image_multiplicity = 2.0 if boundary == "reflecting_plane" else 1.0
    return image_multiplicity * float(nm) * math.exp(exponent) / prefactor_denominator / (AVOGADRO * 1000.0)


def _binding_rate_value(nt_cfg: Mapping[str, Any], binding_cfg: Mapping[str, Any], key: str) -> float | None:
    if nt_cfg.get(key) is not None:
        return float(nt_cfg[key])
    if binding_cfg.get(key) is not None:
        return float(binding_cfg[key])
    return None


def _legacy_global_binding_rate_warnings(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    root = _config_root(config)
    binding_cfg = root.get("binding")
    if not isinstance(binding_cfg, Mapping):
        return []

    legacy_keys = tuple(key for key in ("k_on_M_s", "k_off_s") if binding_cfg.get(key) is not None)
    if not legacy_keys:
        return []

    nts_cfg = root.get("neurotransmitters")
    nts = nts_cfg if isinstance(nts_cfg, Mapping) else {}
    active_channel_values: dict[str, str] = {}
    differs = False
    for key in legacy_keys:
        global_value = binding_cfg.get(key)
        try:
            global_float = float(global_value)
        except (TypeError, ValueError):
            global_float = None
        for channel in ("DA", "SERO", "5HT"):
            nt_cfg = nts.get(channel)
            if not isinstance(nt_cfg, Mapping) or nt_cfg.get(key) is None:
                continue
            channel_value = nt_cfg.get(key)
            active_channel_values[f"neurotransmitters.{channel}.{key}"] = _stringify_row_value(channel_value)
            try:
                channel_float = float(channel_value)
            except (TypeError, ValueError):
                continue
            if (
                global_float is not None
                and math.isfinite(global_float)
                and math.isfinite(channel_float)
                and not math.isclose(global_float, channel_float, rel_tol=1e-12, abs_tol=1e-18)
            ):
                differs = True

    issue = (
        "Legacy/global binding rates differ from DA/SERO per-channel rates and are not the canonical "
        "dashboard receiver kinetics."
        if differs
        else "Legacy/global binding rates are present, but per-neurotransmitter rates are the canonical receiver kinetics."
    )
    return [
        _row(
            "Legacy global binding rates",
            ", ".join(f"binding.{key}={_stringify_row_value(binding_cfg.get(key))}" for key in legacy_keys),
            issue,
            (
                "Edit neurotransmitters.DA/SERO.k_on_M_s and k_off_s for channel kinetics; "
                "remove binding.k_on_M_s/k_off_s from custom configs to avoid ambiguity."
            ),
            metadata=active_channel_values,
        )
    ]


def _unsupported_non_specific_binding_warnings(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    pipeline = _config_pipeline(config)
    warnings: list[dict[str, str]] = []
    if "non_specific_binding_factor" in pipeline:
        raw_value = pipeline.get("non_specific_binding_factor")
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            value = float("nan")
        if not (math.isfinite(value) and value == 0.0):
            warnings.append(
                _row(
                    "pipeline.non_specific_binding_factor",
                    _stringify_row_value(raw_value),
                    (
                        "This legacy cross-reactivity field is not consumed by the runtime binding model; "
                        "DA and SERO receptor occupancies are still computed from their own concentration traces."
                    ),
                    (
                        "Remove this field for perfect-selectivity simulations, or implement an explicit receptor "
                        "specificity/cross-binding model before using non-specific binding as a design variable."
                    ),
                    metadata={
                        "Runtime binding behavior": "per-channel independent DA/SERO binding",
                        "Related supported leakage control": "pipeline.csk_leakage_frac affects CSK combiner leakage only",
                    },
                )
            )
    aptamer_specificity = pipeline.get("aptamer_specificity")
    if aptamer_specificity is not None and not _aptamer_specificity_is_perfect_selectivity(aptamer_specificity):
        warnings.append(
            _row(
                "pipeline.aptamer_specificity",
                "non-perfect specificity matrix",
                (
                    "This receptor cross-reactivity matrix is not consumed by the runtime binding model; "
                    "DA and SERO receptor occupancies are still computed from their own concentration traces."
                ),
                (
                    "Remove this matrix for perfect-selectivity simulations, or implement an explicit receptor "
                    "specificity/cross-binding model before using aptamer specificity as a design variable."
                ),
                metadata={
                    "Runtime binding behavior": "per-channel independent DA/SERO binding",
                    "Supported specificity assumption": "perfect DA/SERO selectivity with signal-free CTRL",
                },
            )
        )
    return warnings


def _canonical_specificity_channel(value: Any) -> str:
    channel = str(value).strip().upper().replace("-", "").replace("_", "")
    if channel in {"5HT", "SEROTONIN"}:
        return "SERO"
    if channel in {"CONTROL", "REFERENCE"}:
        return "CTRL"
    return channel


def _aptamer_specificity_is_perfect_selectivity(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    for receptor_name, row in value.items():
        receptor = _canonical_specificity_channel(receptor_name)
        if not isinstance(row, Mapping):
            return False
        for molecule_name, raw_coeff in row.items():
            molecule = _canonical_specificity_channel(molecule_name)
            try:
                coeff = float(raw_coeff)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(coeff):
                return False
            expected = 1.0 if receptor in {"DA", "SERO"} and molecule == receptor else 0.0
            if not math.isclose(coeff, expected, rel_tol=1e-12, abs_tol=1e-12):
                return False
    return True


def _active_transmitter_channels_for_launch(spec: LaunchSpec, config: Mapping[str, Any] | None) -> tuple[str, ...]:
    root = _config_root(config)
    pipeline_cfg = root.get("pipeline")
    pipeline = pipeline_cfg if isinstance(pipeline_cfg, Mapping) else {}
    selected_modes = _selected_mode_labels(spec)
    channels: dict[str, None] = {}
    for mode in selected_modes:
        mode_root = dict(root)
        mode_pipeline = dict(pipeline)
        mode_pipeline["modulation"] = mode
        mode_root["pipeline"] = mode_pipeline
        for channel in active_transmitter_channels(mode_root):
            channels[str(channel)] = None
    if not channels:
        for channel in active_transmitter_channels(root):
            channels[str(channel)] = None
    return tuple(channels)


def _absorbing_binding_channels(spec: LaunchSpec, config: Mapping[str, Any] | None) -> list[tuple[str, float]]:
    if _binding_mode(config) != "irreversible_capture":
        return []
    root = _config_root(config)
    nts_cfg = root.get("neurotransmitters")
    nts = nts_cfg if isinstance(nts_cfg, Mapping) else {}
    binding_cfg = root.get("binding")
    binding = binding_cfg if isinstance(binding_cfg, Mapping) else {}
    channels: list[tuple[str, float]] = []
    for nt_name in _active_transmitter_channels_for_launch(spec, root):
        nt_payload = nts.get(nt_name)
        if not isinstance(nt_payload, Mapping):
            continue
        try:
            k_off = _binding_rate_value(nt_payload, binding, "k_off_s")
        except (TypeError, ValueError):
            continue
        if k_off is not None and math.isfinite(float(k_off)) and float(k_off) <= 0.0:
            channels.append((str(nt_name), float(k_off)))
    return channels


def _policy_is_binding_aware(policy: str) -> bool:
    return policy in {
        "binding",
        "binding_aware",
        "diffusion_binding",
        "diffusion+binding",
        "max",
        "max_diffusion_binding",
    }


def _absorbing_binding_rows(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    channels = _absorbing_binding_channels(spec, config)
    if not channels:
        return [], [], [], {}

    stage_ids = _selected_stage_ids(spec)
    policy, policy_source = _dynamic_symbol_period_policy(config, stage_ids=stage_ids)
    channel_label = ", ".join(channel for channel, _k_off in channels)
    metadata = {
        "Binding mode": _binding_mode(config),
        "Channels": channel_label,
        "Timing policy": policy,
        "Timing policy source": policy_source,
    }
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    override_warnings: list[dict[str, str]] = []
    run_once_config_overrides: dict[str, Any] = {}

    if _collect_dynamic_distance_jobs(spec, config) and _policy_is_binding_aware(policy):
        errors.append(
            _row(
                "Irreversible binding dynamic Ts",
                policy,
                "Binding-aware dynamic symbol-period timing has an infinite binding tail for k_off_s=0.",
                (
                    "Use a fixed symbol period or a diffusion-only timing policy for this advanced run, "
                    "or switch to reversible binding with k_off_s>0."
                ),
                metadata=metadata,
            )
        )
        return errors, warnings, override_warnings, run_once_config_overrides

    if not _allow_absorbing_binding(config):
        override_warnings.append(
            _row(
                "binding.allow_absorbing_binding",
                "false",
                "Irreversible capture with k_off_s=0 creates absorbing receptor memory.",
                (
                    "Confirm the launch-review prompt to set binding.allow_absorbing_binding=true in the "
                    "generated run config only; otherwise use reversible binding with k_off_s>0."
                ),
                metadata=metadata,
            )
        )
        run_once_config_overrides["binding.allow_absorbing_binding"] = True
        return errors, warnings, override_warnings, run_once_config_overrides

    warnings.append(
        _row(
            "Irreversible binding memory",
            channel_label,
            "Absorbing binding is enabled; bound receptors do not clear during the simulated frame.",
            (
                "Interpret SER, LoD, and data-rate outputs as finite-frame or one-shot capture results, "
                "not steady-state reversible communication timing."
            ),
            metadata=metadata,
        )
    )

    return errors, warnings, override_warnings, run_once_config_overrides


def _binding_regime_rows(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    root = _config_root(config)
    sim_cfg = root.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}
    nts_cfg = root.get("neurotransmitters")
    nts = nts_cfg if isinstance(nts_cfg, Mapping) else {}
    binding_cfg = root.get("binding")
    binding = binding_cfg if isinstance(binding_cfg, Mapping) else {}
    dt_s = _optional_positive_config_float(sim, "dt_s", "sim.dt_s")
    if dt_s is None or not nts:
        return [], []

    nm_values = _collect_nm_values(spec, config)
    distance_values = _collect_distance_values(spec, config)
    if not nm_values or not distance_values:
        return [], []

    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    for nt_name, nt_payload in nts.items():
        nt_key = str(nt_name).strip().upper()
        if nt_key in {"CTRL", "CONTROL"} or not isinstance(nt_payload, Mapping):
            continue
        k_on = _binding_rate_value(nt_payload, binding, "k_on_M_s")
        k_off = _binding_rate_value(nt_payload, binding, "k_off_s")
        if k_on is None and k_off is None:
            continue

        if k_on is not None and math.isfinite(float(k_on)) and float(k_on) > 0.0:
            strongest: tuple[float, float, str, float, str, float] | None = None
            for nm_source, nm_value in nm_values:
                for distance_source, distance_um in distance_values:
                    c_peak = _instantaneous_peak_concentration_m(
                        nm=nm_value,
                        distance_um=distance_um,
                        nt_cfg=nt_payload,
                        config=root,
                    )
                    p_bind = float(k_on) * c_peak * dt_s
                    if strongest is None or p_bind > strongest[0]:
                        strongest = (p_bind, c_peak, nm_source, nm_value, distance_source, distance_um)
            if strongest is not None and (
                not math.isfinite(strongest[0])
                or strongest[0] > limits.binding_step_probability_hard_max
            ):
                errors.append(
                    _row(
                        f"Binding regime {nt_name} k_on*C_peak*dt",
                        f"{strongest[0]:.6g}",
                        (
                            "Estimated per-step binding probability proxy exceeds hard scientific "
                            f"limit {limits.binding_step_probability_hard_max:.6g}."
                        ),
                        (
                            "Reduce sim.dt_s, Nm, or near-field concentration before launching, or implement "
                            "binding sub-stepping for this regime."
                        ),
                        metadata={
                            "Transmitter": nt_name,
                            "k_on_M_s": f"{float(k_on):.6g}",
                            "C_peak estimate": f"{strongest[1]:.6g} M",
                            "Nm": f"{strongest[3]:.6g}",
                            "Nm source": strongest[2],
                            "Distance": f"{strongest[5]:.6g} um",
                            "Distance source": strongest[4],
                            "dt_s": f"{dt_s:.6g} s",
                            "Peak model": "instantaneous point-source upper-bound",
                        },
                    )
                )
            elif strongest is not None and strongest[0] > limits.binding_step_probability_warning_threshold:
                warnings.append(
                    _row(
                        f"Binding regime {nt_name} k_on*C_peak*dt",
                        f"{strongest[0]:.6g}",
                        (
                            "Estimated per-step binding probability proxy exceeds warning threshold "
                            f"{limits.binding_step_probability_warning_threshold:.6g}."
                        ),
                        (
                            "Confirm this high-occupancy binding regime is intended, or reduce sim.dt_s, Nm, "
                            "or near-field concentration before high-confidence use."
                        ),
                        metadata={
                            "Transmitter": nt_name,
                            "k_on_M_s": f"{float(k_on):.6g}",
                            "C_peak estimate": f"{strongest[1]:.6g} M",
                            "Nm": f"{strongest[3]:.6g}",
                            "Nm source": strongest[2],
                            "Distance": f"{strongest[5]:.6g} um",
                            "Distance source": strongest[4],
                            "dt_s": f"{dt_s:.6g} s",
                            "Peak model": "instantaneous point-source upper-bound",
                        },
                    )
                )

        if k_off is not None and math.isfinite(float(k_off)) and float(k_off) >= 0.0:
            p_unbind = float(k_off) * dt_s
            if p_unbind > limits.unbinding_step_probability_hard_max:
                errors.append(
                    _row(
                        f"Binding regime {nt_name} k_off*dt",
                        f"{p_unbind:.6g}",
                        (
                            "Estimated per-step unbinding probability proxy exceeds hard scientific "
                            f"limit {limits.unbinding_step_probability_hard_max:.6g}."
                        ),
                        "Reduce sim.dt_s or implement binding sub-stepping for this fast unbinding regime.",
                        metadata={
                            "Transmitter": nt_name,
                            "k_off_s": f"{float(k_off):.6g}",
                            "dt_s": f"{dt_s:.6g} s",
                            "Estimate basis": "k_off_s * sim.dt_s",
                        },
                    )
                )
            elif p_unbind > limits.unbinding_step_probability_warning_threshold:
                warnings.append(
                    _row(
                        f"Binding regime {nt_name} k_off*dt",
                        f"{p_unbind:.6g}",
                        (
                            "Estimated per-step unbinding probability proxy exceeds warning threshold "
                            f"{limits.unbinding_step_probability_warning_threshold:.6g}."
                        ),
                        "Reduce sim.dt_s or confirm the fast unbinding regime is intentional for this launch.",
                        metadata={
                            "Transmitter": nt_name,
                            "k_off_s": f"{float(k_off):.6g}",
                            "dt_s": f"{dt_s:.6g} s",
                            "Estimate basis": "k_off_s * sim.dt_s",
                        },
                    )
                )
    return errors, warnings


def _site_count_from_value(value: Any, *, source: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} must be a non-negative integer site count.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{source} must be a non-negative integer site count.")
    if number < 0.0 or not float(number).is_integer():
        raise ValueError(f"{source} must be a non-negative integer site count.")
    return int(number)


def _resolved_binding_sites(root: Mapping[str, Any], nt_name: str) -> tuple[int | None, str]:
    binding_cfg = root.get("binding")
    binding = binding_cfg if isinstance(binding_cfg, Mapping) else {}
    nt_key = str(nt_name).strip().upper()
    channel_keys = {
        "DA": ("N_sites_da", "N_sites_DA"),
        "SERO": ("N_sites_sero", "N_sites_SERO", "N_sites_5ht", "N_sites_5HT"),
        "5HT": ("N_sites_sero", "N_sites_SERO", "N_sites_5ht", "N_sites_5HT"),
        "CTRL": ("N_sites_ctrl", "N_sites_CTRL"),
        "CONTROL": ("N_sites_ctrl", "N_sites_CTRL"),
    }
    for key in channel_keys.get(nt_key, ()):
        if key in binding and binding.get(key) is not None:
            return _site_count_from_value(binding[key], source=f"binding.{key}"), f"binding.{key}"
    if nt_key not in {"CTRL", "CONTROL"} and binding.get("N_sites") is not None:
        return _site_count_from_value(binding["N_sites"], source="binding.N_sites"), "binding.N_sites"
    if root.get("N_apt") is not None:
        return _site_count_from_value(root["N_apt"], source="N_apt"), "N_apt"
    return None, ""


def _format_current_from_log(log_current: float) -> str:
    if not math.isfinite(log_current):
        return "non-finite"
    log10_current = log_current / math.log(10.0)
    if log_current < math.log(sys.float_info.max):
        return f"{math.exp(log_current):.6g} A"
    return f"~1e{log10_current:.1f} A"


def _format_dimensionless_from_log(log_value: float) -> str:
    if math.isinf(log_value):
        return "inf"
    if not math.isfinite(log_value):
        return "non-finite"
    log10_value = log_value / math.log(10.0)
    if log_value < math.log(sys.float_info.max):
        return f"{math.exp(log_value):.6g}"
    return f"~1e{log10_value:.1f}"


def _format_psd_from_log(log_value: float) -> str:
    if not math.isfinite(log_value):
        return "non-finite"
    log10_value = log_value / math.log(10.0)
    if log_value < LOG_FLOAT_MAX:
        return f"{math.exp(log_value):.6g} A^2/Hz"
    return f"~1e{log10_value:.1f} A^2/Hz"


def _positive_integer_config(value: Any, *, source: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{source} must be a positive integer.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} must be a positive integer.") from exc
    if not math.isfinite(number) or number <= 0.0 or not number.is_integer():
        raise ValueError(f"{source} must be a positive integer.")
    return int(number)


def _maximum_noise_symbol_period_s(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
) -> float:
    estimates: list[float] = []
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    if pipeline.get("symbol_period_s") is not None:
        try:
            estimates.append(
                _coerce_finite_positive(
                    pipeline["symbol_period_s"],
                    source="pipeline.symbol_period_s",
                )
            )
        except ValueError:
            pass

    stage_ids = _selected_stage_ids(spec)
    jobs = (
        _collect_dynamic_distance_jobs(spec, config)
        if stage_ids & DISTANCE_SWEEP_STAGE_IDS
        else []
    )
    if jobs:
        guard_values = _stage4_guard_values(config) if 4 in stage_ids else [spec.guard_factor]
        for _, _, distance_um in jobs:
            for guard_factor in guard_values:
                symbol_period_s = _dynamic_symbol_period_seconds(
                    distance_um,
                    config,
                    guard_factor_override=guard_factor,
                    stage_ids=stage_ids,
                )
                if symbol_period_s is not None and math.isfinite(symbol_period_s) and symbol_period_s > 0.0:
                    estimates.append(symbol_period_s)

    finite_estimates = [value for value in estimates if math.isfinite(value) and value > 0.0]
    if finite_estimates:
        return max(finite_estimates)
    for mapping, key, source in (
        (pipeline, "min_symbol_period_s", "pipeline.min_symbol_period_s"),
        (root.get("sim") if isinstance(root.get("sim"), Mapping) else {}, "time_window_s", "sim.time_window_s"),
    ):
        if mapping.get(key) is not None:
            return _coerce_finite_positive(mapping[key], source=source)
    return 1.0


def _noise_detection_bandwidth_hz(root: Mapping[str, Any], noise: Mapping[str, Any]) -> tuple[float, str]:
    if noise.get("detection_bandwidth_Hz") is not None:
        return (
            _coerce_finite_positive(
                noise["detection_bandwidth_Hz"],
                source="noise.detection_bandwidth_Hz",
            ),
            "noise.detection_bandwidth_Hz",
        )
    if root.get("detection_bandwidth_Hz") is not None:
        return (
            _coerce_finite_positive(
                root["detection_bandwidth_Hz"],
                source="detection_bandwidth_Hz",
            ),
            "detection_bandwidth_Hz",
        )
    return 50.0, "default"


def _noise_component_correlations(noise: Mapping[str, Any]) -> dict[str, np.ndarray]:
    nested_payload = noise.get("correlation_matrices", {})
    if not isinstance(nested_payload, Mapping):
        raise ValueError("noise.correlation_matrices must be a mapping when provided.")
    unknown = set(nested_payload) - set(NOISE_COMPONENTS)
    if unknown:
        names = ", ".join(sorted(str(item) for item in unknown))
        raise ValueError(f"noise.correlation_matrices contains unknown component(s): {names}.")

    rho_values: dict[str, float] = {}
    for key in ("rho_corr", "rho_correlated"):
        if noise.get(key) is None:
            continue
        try:
            rho_values[key] = float(noise[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"noise.{key} must be finite.") from exc
        if not math.isfinite(rho_values[key]):
            raise ValueError(f"noise.{key} must be finite.")
    if (
        "rho_corr" in rho_values
        and "rho_correlated" in rho_values
        and not math.isclose(
            rho_values["rho_corr"],
            rho_values["rho_correlated"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("noise.rho_corr and noise.rho_correlated must match because they are aliases.")
    rho = rho_values.get("rho_corr", rho_values.get("rho_correlated", 0.9))
    legacy = np.full((3, 3), rho, dtype=float)
    np.fill_diagonal(legacy, 1.0)
    legacy = validate_correlation_matrix(legacy, name="noise legacy equicorrelation")

    common = noise.get("correlation_matrix")
    identity = np.eye(3, dtype=float)
    resolved: dict[str, np.ndarray] = {}
    for component in NOISE_COMPONENTS:
        candidate = nested_payload.get(
            component,
            noise.get(f"{component}_correlation_matrix"),
        )
        if candidate is None and component != "thermal":
            candidate = common
        if candidate is None:
            candidate = identity if component == "thermal" else legacy
        resolved[component] = validate_correlation_matrix(
            candidate,
            name=f"noise.correlation_matrices.{component}",
        )
    return resolved


def _electrical_noise_launch_model(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
) -> _ElectricalNoiseLaunchModel:
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    noise_payload = root.get("noise")
    noise = noise_payload if isinstance(noise_payload, Mapping) else {}
    bandwidth_hz, _ = _noise_detection_bandwidth_hz(root, noise)

    sample_rate_raw: Any = None
    sample_rate_source = "noise.sample_rate_Hz"
    for key in ("sample_rate_Hz", "electrical_sample_rate_Hz", "sample_rate_hz"):
        if noise.get(key) is not None:
            sample_rate_raw = noise[key]
            sample_rate_source = f"noise.{key}"
            break
    sample_rate_hz = (
        max(DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ, 2.0 * bandwidth_hz)
        if sample_rate_raw is None
        else _coerce_finite_positive(sample_rate_raw, source=sample_rate_source)
    )
    if sample_rate_hz + 1e-12 < 2.0 * bandwidth_hz:
        raise ValueError(
            "noise.sample_rate_Hz must be at least twice noise.detection_bandwidth_Hz."
        )

    cutoff_raw = noise.get(
        "low_frequency_cutoff_Hz",
        noise.get("low_frequency_cutoff_hz", DEFAULT_LOW_FREQUENCY_CUTOFF_HZ),
    )
    low_frequency_cutoff_hz = _coerce_finite_positive(
        cutoff_raw,
        source="noise.low_frequency_cutoff_Hz",
    )
    if low_frequency_cutoff_hz > bandwidth_hz:
        raise ValueError(
            "noise.low_frequency_cutoff_Hz must not exceed noise.detection_bandwidth_Hz."
        )

    symbol_period_s = _maximum_noise_symbol_period_s(spec, config)
    exact_samples_per_symbol = symbol_period_s * sample_rate_hz
    samples_per_symbol = int(round(exact_samples_per_symbol))
    tolerance = max(1e-9, 1e-12 * max(abs(exact_samples_per_symbol), 1.0))
    if abs(exact_samples_per_symbol - samples_per_symbol) > tolerance:
        raise ValueError(
            "The selected symbol period must contain an integer number of electrical samples "
            "at noise.sample_rate_Hz."
        )
    sequence_length = _positive_integer_config(
        pipeline.get("sequence_length", 1),
        source="pipeline.sequence_length",
    )
    total_samples = samples_per_symbol * sequence_length
    maximum_samples = _positive_integer_config(
        noise.get(
            "max_electrical_sequence_samples",
            DEFAULT_MAX_ELECTRICAL_SEQUENCE_SAMPLES,
        ),
        source="noise.max_electrical_sequence_samples",
    )
    if total_samples > maximum_samples:
        raise ValueError(
            "Full-sequence electrical-noise record exceeds "
            f"noise.max_electrical_sequence_samples={maximum_samples}: "
            f"{total_samples} samples requested."
        )

    gain_raw = pipeline.get("ctrl_reference_gain", 1.0)
    try:
        ctrl_reference_gain = float(gain_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("pipeline.ctrl_reference_gain must be finite and non-negative.") from exc
    if not math.isfinite(ctrl_reference_gain) or ctrl_reference_gain < 0.0:
        raise ValueError("pipeline.ctrl_reference_gain must be finite and non-negative.")

    return _ElectricalNoiseLaunchModel(
        sample_rate_hz=sample_rate_hz,
        bandwidth_hz=bandwidth_hz,
        low_frequency_cutoff_hz=low_frequency_cutoff_hz,
        symbol_period_s=symbol_period_s,
        sequence_length=sequence_length,
        samples_per_symbol=samples_per_symbol,
        total_samples=total_samples,
        maximum_samples=maximum_samples,
        correlations=_noise_component_correlations(noise),
        ctrl_reference_gain=ctrl_reference_gain,
    )


def _ctrl_projection_variance_factor(
    correlation: np.ndarray,
    *,
    gain: float,
) -> float:
    da_factor = 1.0 + gain**2 - 2.0 * gain * float(correlation[0, 2])
    sero_factor = 1.0 + gain**2 - 2.0 * gain * float(correlation[1, 2])
    return max(1.0, da_factor, sero_factor, 0.0)


def _append_oect_noise_scale_row(
    errors: list[dict[str, str]],
    warnings: list[dict[str, str]],
    *,
    component: str,
    log_psd: float | None,
    log_scale_input: float,
    log_scale: float,
    limits: DashboardSafetyLimits,
    metadata: Mapping[str, Any],
    overflow_log_psd: float | None = None,
    overflow_log_scale_input: float | None = None,
) -> None:
    overflow_issues: list[str] = []
    overflow_psd = log_psd if overflow_log_psd is None else overflow_log_psd
    overflow_scale_input = log_scale_input if overflow_log_scale_input is None else overflow_log_scale_input
    if overflow_psd is not None and (not math.isfinite(overflow_psd) or overflow_psd > LOG_FLOAT_MAX):
        overflow_issues.append("PSD envelope is non-finite or overflows double precision")
    if not math.isfinite(overflow_scale_input) or overflow_scale_input > LOG_FLOAT_MAX:
        overflow_issues.append("full-sequence FFT scale input is non-finite or overflows double precision")
    if not math.isfinite(log_scale) or log_scale > math.log(limits.oect_noise_current_hard_max_A):
        overflow_issues.append(
            "estimated noise-current scale exceeds hard max "
            f"{limits.oect_noise_current_hard_max_A:.6g} A"
        )
    if overflow_issues:
        errors.append(
            _row(
                f"OECT noise {component}",
                _format_current_from_log(log_scale),
                "Derived OECT " + " and ".join(overflow_issues) + ".",
                (
                    "Reduce I_dc_A, noise coefficients, detection bandwidth, electrical sample rate, sequence "
                    "length, or CTRL gain. Increase R_ch_Ohm/N_c where applicable before launching."
                ),
                metadata={
                    **metadata,
                    "Noise component": component,
                    "PSD estimate": "" if log_psd is None else _format_psd_from_log(log_psd),
                    "Scale estimate": _format_current_from_log(log_scale),
                },
            )
        )
        return

    if log_scale > math.log(limits.oect_noise_current_warning_A):
        warnings.append(
            _row(
                f"OECT noise {component}",
                _format_current_from_log(log_scale),
                (
                    "Estimated OECT noise-current scale exceeds warning threshold "
                    f"{limits.oect_noise_current_warning_A:.6g} A."
                ),
                "Confirm this intentionally models a high-noise OECT operating regime.",
                metadata={
                    **metadata,
                    "Noise component": component,
                    "PSD estimate": "" if log_psd is None else _format_psd_from_log(log_psd),
                    "Scale estimate": _format_current_from_log(log_scale),
                },
            )
        )


def _receiver_site_warnings(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    root = _config_root(config)
    nts_cfg = root.get("neurotransmitters")
    nts = nts_cfg if isinstance(nts_cfg, Mapping) else {}
    warnings: list[dict[str, str]] = []
    for nt_name in nts:
        nt_key = str(nt_name).strip().upper()
        if nt_key not in ACTIVE_RECEIVER_CHANNELS:
            continue
        try:
            site_count, site_source = _resolved_binding_sites(root, str(nt_name))
        except ValueError:
            continue
        if site_count == 0:
            warnings.append(
                _row(
                    f"Receiver sites {nt_name}",
                    "0 sites",
                    f"{nt_name} receptor sites resolve to zero, so this active receiver channel is disabled.",
                    (
                        "Confirm this is an intentional receptor ablation, or set a positive channel-specific "
                        "site count before launching."
                    ),
                    metadata={
                        "Transmitter": str(nt_name),
                        "Site count source": site_source,
                        "Receiver effect": "channel disabled",
                    },
                )
            )
    return warnings


def _detection_bandwidth_warnings(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    root = _config_root(config)
    noise_cfg = root.get("noise")
    noise = noise_cfg if isinstance(noise_cfg, Mapping) else {}
    try:
        requested_hz, source = _noise_detection_bandwidth_hz(root, noise)
        sample_rate_raw: Any = None
        sample_rate_source = "default"
        for key in ("sample_rate_Hz", "electrical_sample_rate_Hz", "sample_rate_hz"):
            if noise.get(key) is not None:
                sample_rate_raw = noise[key]
                sample_rate_source = f"noise.{key}"
                break
        sampling_rate_hz = (
            max(DEFAULT_ELECTRICAL_SAMPLE_RATE_HZ, 2.0 * requested_hz)
            if sample_rate_raw is None
            else _coerce_finite_positive(sample_rate_raw, source=sample_rate_source)
        )
    except ValueError:
        return []

    nyquist_hz = 0.5 * sampling_rate_hz
    tolerance = max(1e-12, 1e-12 * max(abs(requested_hz), abs(nyquist_hz), 1.0))
    if requested_hz <= nyquist_hz + tolerance:
        return []

    return [
        _row(
            source,
            f"{requested_hz:.6g} Hz",
            (
                "Requested OECT detection bandwidth exceeds the Nyquist frequency of the independent "
                "electrical sampling grid."
            ),
            "Lower detection_bandwidth_Hz or increase noise.sample_rate_Hz before launching.",
            metadata={
                "Electrical sample-rate source": sample_rate_source,
                "Electrical sampling rate fs": f"{sampling_rate_hz:.6g} Hz",
                "Nyquist/effective simulated bandwidth": f"{nyquist_hz:.6g} Hz",
                "Backend behavior": "launch rejected until B <= fs/2",
            },
        )
    ]


def _release_shape(config: Mapping[str, Any] | None) -> str:
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    raw_shape = pipeline.get("burst_shape", root.get("burst_shape", "rect"))
    shape = str(raw_shape or "rect").strip().lower()
    if shape in {"rect", "rectangular"}:
        return "rect"
    if shape in {"instant", "instantaneous", "dirac"}:
        return "instant"
    return shape


def _release_parameter(
    config: Mapping[str, Any] | None,
    key: str,
    *,
    source: str | None = None,
) -> tuple[float, str] | None:
    root = _config_root(config)
    pipeline = _config_pipeline(config)
    if key in pipeline and pipeline.get(key) is not None:
        return _coerce_finite_positive(pipeline[key], source=f"pipeline.{key}"), f"pipeline.{key}"
    if key in root and root.get(key) is not None:
        return _coerce_finite_positive(root[key], source=source or key), key
    return None


def _gamma_release_tail_seconds(
    config: Mapping[str, Any] | None,
    *,
    quantile: float,
) -> tuple[float, Mapping[str, str]] | None:
    k_value = _release_parameter(config, "gamma_shape_k")
    theta_value = _release_parameter(config, "gamma_scale_theta")
    if k_value is None or theta_value is None:
        return None
    shape_k, shape_source = k_value
    scale_theta, scale_source = theta_value
    tail_s = float(gamma_dist.ppf(float(quantile), a=shape_k, scale=scale_theta))
    if not math.isfinite(tail_s) or tail_s <= 0.0:
        raise ValueError("gamma release effective tail duration must be finite and positive.")
    return tail_s, {
        "gamma_shape_k": f"{shape_k:.6g}",
        "gamma_shape_k source": shape_source,
        "gamma_scale_theta_s": f"{scale_theta:.6g} s",
        "gamma_scale_theta source": scale_source,
        "Gamma tail quantile": f"{quantile:.6g}",
        "Effective duration basis": "gamma quantile",
    }


def _release_duration_seconds(
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[float, Mapping[str, str]] | None:
    shape = _release_shape(config)
    if shape == "rect":
        raw_release = _release_parameter(config, "T_release_ms", source="T_release_ms")
        if raw_release is None:
            return None
        release_ms = raw_release[0]
        return release_ms / 1000.0, {}
    if shape == "gamma":
        return _gamma_release_tail_seconds(
            config,
            quantile=limits.gamma_release_tail_quantile,
        )
    if shape == "instant":
        return None
    return None


def _launch_includes_isi_off_branch(spec: LaunchSpec) -> bool:
    if not bool(spec.enable_isi):
        return True
    try:
        if spec.uses_pipeline_runner() and str(spec.isi_ablation or "").strip().lower() == "both":
            return True
    except ValueError:
        return True
    return False


def _dynamic_release_symbol_period_candidates(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
) -> list[_SymbolPeriodCandidate]:
    stage_ids = _selected_stage_ids(spec)
    if not stage_ids & DISTANCE_SWEEP_STAGE_IDS:
        return []

    jobs = _collect_dynamic_distance_jobs(spec, config)
    if not jobs:
        return []

    policy, policy_source = _dynamic_symbol_period_policy(config, stage_ids=stage_ids)
    stage4_selected = 4 in stage_ids
    guard_values = _stage4_guard_values(config) if stage4_selected else [spec.guard_factor]
    stage4_ts_cap = _stage4_guard_ts_cap(config) if stage4_selected else None
    candidates: list[_SymbolPeriodCandidate] = []
    for mode, source, distance_um in jobs:
        for guard_factor in guard_values:
            symbol_period_s = _dynamic_symbol_period_seconds(
                distance_um,
                config,
                guard_factor_override=guard_factor,
                stage_ids=stage_ids,
            )
            if symbol_period_s is None:
                continue
            if stage4_ts_cap is not None and symbol_period_s > stage4_ts_cap:
                continue
            metadata = {
                "Ts basis": "effective dynamic candidate",
                "Mode": mode,
                "Distance": f"{distance_um:.6g} um",
                "Distance source": source,
                "Guard factor": "config/default" if guard_factor is None else f"{float(guard_factor):.6g}",
                "Timing policy": policy,
                "Timing policy source": policy_source,
            }
            if stage4_ts_cap is not None:
                metadata["Stage-4 Ts cap"] = f"{stage4_ts_cap:.6g} s"
            candidates.append(_SymbolPeriodCandidate(symbol_period_s=symbol_period_s, metadata=metadata))
    return candidates


def _release_symbol_period_candidates(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
) -> list[_SymbolPeriodCandidate]:
    pipeline = _config_pipeline(config)
    candidates: list[_SymbolPeriodCandidate] = []
    if pipeline.get("symbol_period_s") is not None:
        symbol_period_s = _coerce_finite_positive(pipeline["symbol_period_s"], source="pipeline.symbol_period_s")
        candidates.append(
            _SymbolPeriodCandidate(
                symbol_period_s=symbol_period_s,
                metadata={
                    "Ts basis": "pipeline.symbol_period_s",
                },
            )
        )
    try:
        candidates.extend(_dynamic_release_symbol_period_candidates(spec, config))
    except ValueError:
        pass
    return candidates


def _release_duration_warnings(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    release_duration = _release_duration_seconds(config, limits=limits)
    if release_duration is None:
        return [], []
    release_s, release_metadata = release_duration
    candidates = _release_symbol_period_candidates(spec, config)
    if not candidates:
        return [], []
    candidate = min(candidates, key=lambda item: item.symbol_period_s)
    symbol_period_s = candidate.symbol_period_s
    ratio = release_s / symbol_period_s
    burst_shape = _release_shape(config)
    release_label = "Gamma effective release tail" if burst_shape == "gamma" else "Rectangular source release duration"
    short_label = "Gamma effective tail" if burst_shape == "gamma" else "Rectangular release duration"
    metadata = {
        "symbol_period_s": f"{symbol_period_s:.6g} s",
        "Burst shape": burst_shape,
        "Reference baseline": "short rectangular burst with T_release << Ts",
        "Compared Ts candidates": str(len(candidates)),
        **candidate.metadata,
    }
    if burst_shape == "rect":
        metadata["T_release_s"] = f"{release_s:.6g} s"
        metadata["T_release/Ts"] = f"{ratio:.6g}"
    elif burst_shape == "gamma":
        metadata.update(
            {
                "effective_release_duration_s": f"{release_s:.6g} s",
                "effective_release_duration/Ts": f"{ratio:.6g}",
                **release_metadata,
            }
        )
    if ratio >= 1.0:
        issue = (
            f"{release_label} reaches or exceeds one symbol period, so emission from one "
            "symbol overlaps the next symbol interval."
        )
        action = (
            "Run only the ISI-aware branch, or proceed deliberately as an ISI-off source-overlap ablation."
            if _launch_includes_isi_off_branch(spec)
            else "Confirm the source-overlap regime is intentional and keep ISI modeling enabled."
        )
        row = _row(
            "Release duration vs symbol period",
            f"{release_s:.6g} s",
            issue,
            action,
            metadata={
                **metadata,
                "ISI-off branch present": "yes" if _launch_includes_isi_off_branch(spec) else "no",
            },
        )
        if _launch_includes_isi_off_branch(spec):
            row["Choice ID"] = RELEASE_OVERLAP_CHOICE_ID
            row["Choice required"] = "yes"
            return [], [row]
        return [row], []
    if ratio >= limits.release_duration_fraction_warning_threshold:
        return [
            _row(
                "Release duration vs symbol period",
                f"{release_s:.6g} s",
                (
                    f"{short_label} is no longer small compared with the symbol period "
                    f"(warning threshold {limits.release_duration_fraction_warning_threshold:.6g} of Ts)."
                ),
                "Confirm this non-impulsive release regime is intentional, or shorten the release/increase Ts.",
                metadata=metadata,
            )
        ], []
    return [], []


def _transport_physics_errors(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    root = _config_root(config)
    try:
        resolve_transport_physics(root, default_alpha=0.2, default_clearance_rate=0.0)
    except ValueError as exc:
        return [
            _row(
                "Transport physics config",
                "invalid",
                str(exc),
                (
                    "Keep alpha and clearance_rate as top-level canonical values. Remove conflicting sim.alpha "
                    "or sim.clearance_rate entries before launch."
                ),
            )
        ]
    return []


def _finite_float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _warning_band_text(lower: float, upper: float, unit: str) -> str:
    return f"{lower:.6g}-{upper:.6g} {unit}".strip()


def _append_warning_band_row(
    warnings: list[dict[str, str]],
    *,
    source: str,
    value: float,
    unit: str,
    lower: float,
    upper: float,
    quantity: str,
    action: str,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    if lower <= value <= upper:
        return
    band = _warning_band_text(lower, upper, unit)
    warnings.append(
        _row(
            source,
            f"{value:.6g} {unit}".strip(),
            (
                f"{quantity} is outside the launch plausibility warning band ({band}); "
                "this can indicate a unit or order-of-magnitude mistake."
            ),
            action,
            metadata={"Warning band": band, **dict(metadata or {})},
        )
    )


def _physical_plausibility_warnings(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    root = _config_root(config)
    warnings: list[dict[str, str]] = []

    nts_cfg = root.get("neurotransmitters")
    nts = nts_cfg if isinstance(nts_cfg, Mapping) else {}
    binding_cfg = root.get("binding")
    binding = binding_cfg if isinstance(binding_cfg, Mapping) else {}
    for nt_name, nt_payload in nts.items():
        if not isinstance(nt_payload, Mapping):
            continue
        nt_key = str(nt_name).strip().upper()
        is_control = nt_key in {"CTRL", "CONTROL"}
        source_prefix = f"neurotransmitters.{nt_name}"

        diffusion = _finite_float_or_none(nt_payload.get("D_m2_s"))
        if diffusion is not None:
            _append_warning_band_row(
                warnings,
                source=f"{source_prefix}.D_m2_s",
                value=diffusion,
                unit="m^2/s",
                lower=DEFAULT_DIFFUSION_WARNING_MIN_M2_S,
                upper=DEFAULT_DIFFUSION_WARNING_MAX_M2_S,
                quantity="Diffusion coefficient",
                action=(
                    "Use SI units for D_m2_s. Small neurotransmitters in aqueous/tissue MC models are usually "
                    "near 1e-10 to 1e-9 m^2/s before tortuosity scaling."
                ),
                metadata={"Transmitter": str(nt_name)},
            )

        tortuosity = _finite_float_or_none(nt_payload.get("lambda"))
        if tortuosity is not None:
            _append_warning_band_row(
                warnings,
                source=f"{source_prefix}.lambda",
                value=tortuosity,
                unit="",
                lower=DEFAULT_TORTUOSITY_WARNING_MIN,
                upper=DEFAULT_TORTUOSITY_WARNING_MAX,
                quantity="Tortuosity/obstacle lambda",
                action=(
                    "Use dimensionless tortuosity lambda >= 1. If this was an obstacle fraction or porosity, "
                    "convert it before launch because D_eff is computed as D/lambda^2."
                ),
                metadata={"Transmitter": str(nt_name), "D_eff policy": "D_m2_s/lambda^2"},
            )

        if is_control:
            continue
        try:
            k_on = _finite_float_or_none(_binding_rate_value(nt_payload, binding, "k_on_M_s"))
        except (TypeError, ValueError):
            k_on = None
        if k_on is not None and k_on > 0.0:
            _append_warning_band_row(
                warnings,
                source=f"{source_prefix}.k_on_M_s",
                value=k_on,
                unit="M^-1 s^-1",
                lower=DEFAULT_K_ON_WARNING_MIN_M_S,
                upper=DEFAULT_K_ON_WARNING_MAX_M_S,
                quantity="Association rate",
                action=(
                    "Confirm k_on_M_s is in M^-1 s^-1 and not nM^-1 s^-1, uM^-1 s^-1, or a fitted per-step rate."
                ),
                metadata={"Transmitter": str(nt_name)},
            )
        try:
            k_off = _finite_float_or_none(_binding_rate_value(nt_payload, binding, "k_off_s"))
        except (TypeError, ValueError):
            k_off = None
        if k_off is not None and k_off > 0.0:
            _append_warning_band_row(
                warnings,
                source=f"{source_prefix}.k_off_s",
                value=k_off,
                unit="s^-1",
                lower=DEFAULT_K_OFF_WARNING_MIN_S,
                upper=DEFAULT_K_OFF_WARNING_MAX_S,
                quantity="Dissociation rate",
                action="Confirm k_off_s is a continuous-time first-order rate in s^-1, not a per-step probability.",
                metadata={"Transmitter": str(nt_name)},
            )

    sim_cfg = root.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}
    temperature = _finite_float_or_none(sim.get("temperature_K"))
    if temperature is not None:
        if 0.0 < temperature < DEFAULT_TEMPERATURE_CELSIUS_LIKE_MAX:
            warnings.append(
                _row(
                    "sim.temperature_K",
                    f"{temperature:.6g} K",
                    "temperature_K is below the plausible Kelvin band and looks like a Celsius input.",
                    "Convert Celsius to Kelvin, for example 37 C -> 310.15 K, or confirm the cryogenic regime.",
                    metadata={
                        "Warning band": _warning_band_text(
                            DEFAULT_TEMPERATURE_WARNING_MIN_K,
                            DEFAULT_TEMPERATURE_WARNING_MAX_K,
                            "K",
                        ),
                        "Conversion hint": f"{temperature + 273.15:.6g} K",
                    },
                )
            )
        else:
            _append_warning_band_row(
                warnings,
                source="sim.temperature_K",
                value=temperature,
                unit="K",
                lower=DEFAULT_TEMPERATURE_WARNING_MIN_K,
                upper=DEFAULT_TEMPERATURE_WARNING_MAX_K,
                quantity="Simulation temperature",
                action="Confirm temperature_K is Kelvin and appropriate for the intended MC/OECT noise model.",
            )

    oect_cfg = root.get("oect")
    oect = oect_cfg if isinstance(oect_cfg, Mapping) else {}
    gm = _finite_float_or_none(oect.get("gm_S"))
    if gm is not None:
        _append_warning_band_row(
            warnings,
            source="oect.gm_S",
            value=gm,
            unit="S",
            lower=DEFAULT_OECT_GM_WARNING_MIN_S,
            upper=DEFAULT_OECT_GM_WARNING_MAX_S,
            quantity="OECT transconductance",
            action="Confirm gm_S is expressed in siemens. A value entered in mS should be multiplied by 1e-3.",
        )
    capacitance = _finite_float_or_none(oect.get("C_tot_F"))
    if capacitance is not None:
        _append_warning_band_row(
            warnings,
            source="oect.C_tot_F",
            value=capacitance,
            unit="F",
            lower=DEFAULT_OECT_CAPACITANCE_WARNING_MIN_F,
            upper=DEFAULT_OECT_CAPACITANCE_WARNING_MAX_F,
            quantity="OECT total capacitance",
            action="Confirm C_tot_F is expressed in farads, not nF, uF, or pF.",
        )
    resistance = _finite_float_or_none(oect.get("R_ch_Ohm"))
    if resistance is not None:
        _append_warning_band_row(
            warnings,
            source="oect.R_ch_Ohm",
            value=resistance,
            unit="Ohm",
            lower=DEFAULT_OECT_RESISTANCE_WARNING_MIN_OHM,
            upper=DEFAULT_OECT_RESISTANCE_WARNING_MAX_OHM,
            quantity="OECT channel resistance",
            action="Confirm R_ch_Ohm is expressed in ohms, not kOhm or MOhm.",
        )

    return warnings


def _q_eff_validation_errors(config: Mapping[str, Any] | None) -> list[dict[str, str]]:
    root = _config_root(config)
    nts_cfg = root.get("neurotransmitters")
    if not isinstance(nts_cfg, Mapping):
        return []
    errors: list[dict[str, str]] = []
    for nt_name, nt_payload in nts_cfg.items():
        nt_key = str(nt_name).strip().upper()
        if nt_key not in ACTIVE_RECEIVER_CHANNELS or not isinstance(nt_payload, Mapping):
            continue
        if "q_eff_e" not in nt_payload or nt_payload.get("q_eff_e") is None:
            continue
        try:
            q_eff_raw = float(nt_payload.get("q_eff_e"))
        except (TypeError, ValueError):
            errors.append(
                _row(
                    f"OECT q_eff_e {nt_name}",
                    str(nt_payload.get("q_eff_e")),
                    "q_eff_e must be finite for an active OECT receiver channel.",
                    "Use a finite nonzero q_eff_e consistent with the channel sign convention.",
                )
            )
            continue
        if not math.isfinite(q_eff_raw):
            errors.append(
                _row(
                    f"OECT q_eff_e {nt_name}",
                    str(nt_payload.get("q_eff_e")),
                    "q_eff_e must be finite for an active OECT receiver channel.",
                    "Use a finite nonzero q_eff_e consistent with the channel sign convention.",
                )
            )
            continue
        expected_sign = EXPECTED_Q_EFF_SIGN_BY_CHANNEL.get(nt_key)
        wrong_sign = (
            expected_sign is not None
            and q_eff_raw != 0.0
            and math.copysign(1.0, q_eff_raw) != expected_sign
        )
        if q_eff_raw == 0.0 or wrong_sign:
            sign_label = "negative" if expected_sign is not None and expected_sign < 0 else "positive"
            errors.append(
                _row(
                    f"OECT q_eff_e {nt_name}",
                    f"{q_eff_raw:.6g}",
                    (
                        "q_eff_e is zero or inconsistent with the default active-channel OECT sign convention."
                    ),
                    (
                        f"Set active {nt_name} q_eff_e to a nonzero {sign_label} value, or explicitly model "
                        "a separate non-standard transduction convention outside the dashboard launch path."
                    ),
                    metadata={"Expected sign": sign_label, "Transmitter": str(nt_name)},
                )
            )
    return errors


def _oect_noise_scale_rows(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    root = _config_root(config)
    oect_cfg = root.get("oect")
    noise_cfg = root.get("noise")
    sim_cfg = root.get("sim")
    if not isinstance(oect_cfg, Mapping) or not isinstance(noise_cfg, Mapping) or not isinstance(sim_cfg, Mapping):
        return [], []

    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    try:
        gm = _coerce_finite_positive(oect_cfg.get("gm_S"), source="oect.gm_S")
        r_ch = _coerce_finite_positive(oect_cfg.get("R_ch_Ohm"), source="oect.R_ch_Ohm")
        temperature = _coerce_finite_positive(sim_cfg.get("temperature_K", 310.0), source="sim.temperature_K")
        alpha_h = _optional_nonnegative_config_float(noise_cfg, "alpha_H", "noise.alpha_H") or 0.0
        k_d = _optional_nonnegative_config_float(noise_cfg, "K_d_Hz", "noise.K_d_Hz") or 0.0
        n_c = _optional_positive_config_float(noise_cfg, "N_c", "noise.N_c") if alpha_h > 0.0 else None
        electrical = _electrical_noise_launch_model(spec, config)
        _, bandwidth_source = _noise_detection_bandwidth_hz(root, noise_cfg)
        resolved_dc = resolve_oect_dc_current(oect_cfg, gm_S=gm)
    except ValueError as exc:
        errors.append(
            _row(
                "OECT noise config",
                "invalid",
                str(exc),
                (
                    "Use finite OECT parameters, a PSD-valid component covariance structure, an electrical "
                    "sample rate that resolves the bandwidth, and a full-sequence sample budget before launching."
                ),
            )
        )
        return errors, warnings

    i_dc = float(resolved_dc.resolved_A)
    fs = electrical.sample_rate_hz
    bandwidth = electrical.bandwidth_hz
    cutoff_hz = electrical.low_frequency_cutoff_hz
    log_fs = math.log(fs)
    log_n = math.log(electrical.total_samples)
    metadata = {
        "I_DC_A": f"{i_dc:.6g}",
        "I_DC source": resolved_dc.source,
        "I_DC mode": resolved_dc.mode,
        "R_ch_Ohm": f"{r_ch:.6g}",
        "temperature_K": f"{temperature:.6g}",
        "electrical fs_Hz": f"{fs:.6g}",
        "detection bandwidth": f"{bandwidth:.6g} Hz",
        "bandwidth source": bandwidth_source,
        "fixed low-frequency cutoff": f"{cutoff_hz:.6g} Hz",
        "sequence duration": f"{electrical.sequence_duration_s:.6g} s",
        "samples per symbol": f"{electrical.samples_per_symbol}",
        "sequence length": f"{electrical.sequence_length}",
        "full electrical samples": f"{electrical.total_samples}",
        "electrical sample budget": f"{electrical.maximum_samples}",
        "CTRL reference gain": f"{electrical.ctrl_reference_gain:.6g}",
    }

    log_thermal_psd = math.log(4.0 * BOLTZMANN) + math.log(temperature) - math.log(r_ch)
    thermal_factor = _ctrl_projection_variance_factor(
        electrical.correlations["thermal"],
        gain=electrical.ctrl_reference_gain,
    )
    log_thermal_variance = log_thermal_psd + math.log(bandwidth) + math.log(thermal_factor)
    log_thermal_fft_input = log_thermal_psd + log_fs + log_n - math.log(2.0)
    _append_oect_noise_scale_row(
        errors,
        warnings,
        component="thermal",
        log_psd=log_thermal_psd,
        log_scale_input=log_thermal_fft_input,
        log_scale=0.5 * log_thermal_variance,
        limits=limits,
        metadata={
            **metadata,
            "maximum raw/referenced variance factor": f"{thermal_factor:.6g}",
            "Estimate basis": "sqrt(4*kB*T/R_ch * B * covariance factor)",
        },
    )

    if i_dc > 0.0 and alpha_h > 0.0:
        assert n_c is not None
        log_flicker_coefficient = (
            math.log(alpha_h) - math.log(n_c) + 2.0 * math.log(i_dc)
        )
        log_flicker_psd = log_flicker_coefficient - math.log(cutoff_hz)
        log_flicker_fft_input = log_flicker_psd + log_fs + log_n - math.log(2.0)
        flicker_factor = _ctrl_projection_variance_factor(
            electrical.correlations["flicker"],
            gain=electrical.ctrl_reference_gain,
        )
        flicker_integral = 1.0 + math.log(bandwidth / cutoff_hz)
        log_flicker_variance = (
            log_flicker_coefficient
            + math.log(flicker_integral)
            + math.log(flicker_factor)
        )
        _append_oect_noise_scale_row(
            errors,
            warnings,
            component="flicker",
            log_psd=log_flicker_psd,
            log_scale_input=log_flicker_fft_input,
            log_scale=0.5 * log_flicker_variance,
            limits=limits,
            metadata={
                **metadata,
                "alpha_H": f"{alpha_h:.6g}",
                "N_c": f"{n_c:.6g}",
                "maximum raw/referenced variance factor": f"{flicker_factor:.6g}",
                "Estimate basis": "integrated fixed-corner 1/f PSD with covariance factor",
            },
        )

    if i_dc > 0.0 and k_d > 0.0:
        log_drift_coefficient = math.log(k_d) + 2.0 * math.log(i_dc)
        log_drift_psd = log_drift_coefficient - 2.0 * math.log(cutoff_hz)
        log_drift_fft_input = log_drift_psd + log_fs + log_n - math.log(2.0)
        drift_factor = _ctrl_projection_variance_factor(
            electrical.correlations["drift"],
            gain=electrical.ctrl_reference_gain,
        )
        drift_integral = 2.0 / cutoff_hz - 1.0 / bandwidth
        log_drift_variance = (
            log_drift_coefficient
            + math.log(drift_integral)
            + math.log(drift_factor)
        )
        _append_oect_noise_scale_row(
            errors,
            warnings,
            component="drift",
            log_psd=log_drift_psd,
            log_scale_input=log_drift_fft_input,
            log_scale=0.5 * log_drift_variance,
            limits=limits,
            metadata={
                **metadata,
                "K_d_Hz": f"{k_d:.6g}",
                "maximum raw/referenced variance factor": f"{drift_factor:.6g}",
                "Estimate basis": "integrated fixed-corner 1/f^2 PSD with covariance factor",
            },
        )

    return errors, warnings


def _oect_signal_current_rows(
    config: Mapping[str, Any] | None,
    *,
    limits: DashboardSafetyLimits,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    root = _config_root(config)
    oect_cfg = root.get("oect")
    nts_cfg = root.get("neurotransmitters")
    if not isinstance(oect_cfg, Mapping) or not isinstance(nts_cfg, Mapping):
        return [], []

    try:
        gm = _coerce_finite_positive(oect_cfg.get("gm_S"), source="oect.gm_S")
        c_tot = _coerce_finite_positive(oect_cfg.get("C_tot_F"), source="oect.C_tot_F")
    except ValueError:
        return [], []
    try:
        resolved_dc = resolve_oect_dc_current(oect_cfg, gm_S=gm)
        i_dc = float(resolved_dc.resolved_A)
        dc_metadata = {
            "I_DC_A": f"{i_dc:.6g}",
            "I_DC source": resolved_dc.source,
            "I_DC mode": resolved_dc.mode,
        }
    except ValueError:
        i_dc = float("nan")
        dc_metadata = {
            "I_DC_A": "unresolved",
            "I_DC source": "unresolved",
            "I_DC mode": "unresolved",
        }

    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    warning_log = math.log(limits.oect_signal_current_warning_A)
    hard_log = math.log(limits.oect_signal_current_hard_max_A)
    headroom_warning_log = math.log(limits.oect_signal_current_headroom_warning_fraction)
    headroom_hard_log = math.log(limits.oect_signal_current_headroom_hard_max)

    for nt_name, nt_payload in nts_cfg.items():
        nt_key = str(nt_name).strip().upper()
        if nt_key not in ACTIVE_RECEIVER_CHANNELS or not isinstance(nt_payload, Mapping):
            continue
        q_eff_raw = nt_payload.get("q_eff_e")
        if q_eff_raw is None:
            continue
        try:
            raw_q_eff = float(q_eff_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(raw_q_eff) or raw_q_eff == 0.0:
            continue
        try:
            resolved_params = get_nt_params(dict(root), str(nt_name))
            q_eff = float(resolved_params.get("q_eff_e", raw_q_eff))
            q_eff_policy = q_eff_tortuosity_policy(dict(root))
        except Exception:
            q_eff = raw_q_eff
            q_eff_policy = "unresolved_fallback_raw"
        if not math.isfinite(q_eff) or q_eff == 0.0:
            continue
        try:
            site_count, site_source = _resolved_binding_sites(root, str(nt_name))
        except ValueError:
            continue
        if site_count is None or site_count <= 0:
            continue

        log_current = (
            math.log(gm)
            + math.log(abs(q_eff))
            + math.log(ELEMENTARY_CHARGE_C)
            + math.log(float(site_count))
            - math.log(c_tot)
        )
        if math.isfinite(i_dc) and i_dc > 0.0:
            log_headroom = log_current - math.log(i_dc)
        elif math.isfinite(log_current):
            log_headroom = float("inf")
        else:
            log_headroom = float("nan")
        metadata = {
            "Transmitter": str(nt_name),
            "gm_S": f"{gm:.6g}",
            "q_eff_e": f"{q_eff:.6g}",
            "q_eff_e_raw": f"{raw_q_eff:.6g}",
            "q_eff policy": str(q_eff_policy),
            "C_tot_F": f"{c_tot:.6g}",
            **dc_metadata,
            "delta_I/I_DC": _format_dimensionless_from_log(log_headroom),
            "N_sites": str(site_count),
            "N_sites source": site_source,
            "Estimate basis": "abs(gm_S*q_eff_e_resolved*e*N_sites/C_tot_F)",
        }
        hard_issues: list[str] = []
        if not math.isfinite(log_current) or log_current > hard_log:
            hard_issues.append(
                "signal-current estimate exceeds hard safety max "
                f"{limits.oect_signal_current_hard_max_A:.6g} A or is overflow-prone"
            )
        if not math.isfinite(log_headroom) or log_headroom > headroom_hard_log:
            hard_issues.append(
                "delta_I/I_DC exceeds hard headroom "
                f"{limits.oect_signal_current_headroom_hard_max:.6g}"
            )
        if hard_issues:
            errors.append(
                _row(
                    f"OECT signal current {nt_name}",
                    _format_current_from_log(log_current),
                    (
                        "Derived OECT " + " and ".join(hard_issues) + "."
                    ),
                    (
                        "Reduce gm_S, abs(q_eff_e), or N_sites; increase C_tot_F; or raise the resolved "
                        "OECT DC operating current before launching."
                    ),
                    metadata=metadata,
                )
            )
        else:
            warning_issues: list[str] = []
            if log_current > warning_log:
                warning_issues.append(
                    "signal-current estimate exceeds warning threshold "
                    f"{limits.oect_signal_current_warning_A:.6g} A"
                )
            if log_headroom > headroom_warning_log:
                warning_issues.append(
                    "delta_I/I_DC exceeds warning headroom "
                    f"{limits.oect_signal_current_headroom_warning_fraction:.6g}"
                )
            if warning_issues:
                warnings.append(
                    _row(
                        f"OECT signal current {nt_name}",
                        _format_current_from_log(log_current),
                        "Derived OECT " + " and ".join(warning_issues) + ".",
                        (
                            "Confirm this intentionally models a high-signal OECT regime, or reduce "
                            "transduction gain/increase DC headroom."
                        ),
                        metadata=metadata,
                    )
                )
    return errors, warnings


def evaluate_launch_safety(
    spec: LaunchSpec,
    config: Mapping[str, Any] | None = None,
    *,
    limits: DashboardSafetyLimits | None = None,
) -> LaunchSafetyReport:
    """Return errors and confirmation warnings without changing persistent state."""

    active_limits = limits or safety_limits_from_config(config)
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    choice_warnings: list[dict[str, str]] = []
    override_warnings: list[dict[str, str]] = []
    run_once_overrides: dict[str, int] = {}
    run_once_config_overrides: dict[str, Any] = {}

    errors.extend(_transport_physics_errors(config))
    errors.extend(_q_eff_validation_errors(config))
    warnings.extend(_physical_plausibility_warnings(config))
    oect_noise_errors, oect_noise_warnings = _oect_noise_scale_rows(spec, config, limits=active_limits)
    errors.extend(oect_noise_errors)
    warnings.extend(oect_noise_warnings)

    nm_values = _collect_nm_values(spec, config)
    for source, value in nm_values:
        if value > active_limits.nm_hard_safety_max:
            errors.append(
                _row(
                    source,
                    f"{value:.6g}",
                    f"Nm exceeds hard numerical safety max {active_limits.nm_hard_safety_max:.6g}.",
                    "Reduce Nm or raise the hard safety max in a trusted local config.",
                )
            )
        elif value > active_limits.nm_warning_threshold:
            warnings.append(
                _row(
                    source,
                    f"{value:.6g}",
                    f"Nm exceeds warning threshold {active_limits.nm_warning_threshold:.6g}.",
                    "Allowed after expert confirmation.",
                )
            )

    distance_values = _collect_distance_values(spec, config)
    for source, value in distance_values:
        if value < active_limits.distance_hard_safety_min_um:
            errors.append(
                _row(
                    source,
                    f"{value:.6g} um",
                    (
                        "Distance is below hard near-field safety min "
                        f"{active_limits.distance_hard_safety_min_um:.6g} um."
                    ),
                    (
                        "Increase the transmitter-receiver separation or use a finite-geometry/near-field "
                        "transport model instead of the point-source dashboard model."
                    ),
                )
            )
        elif value > active_limits.distance_hard_safety_max_um:
            errors.append(
                _row(
                    source,
                    f"{value:.6g} um",
                    f"Distance exceeds hard numerical safety max {active_limits.distance_hard_safety_max_um:.6g} um.",
                    "Reduce distance or raise the hard safety max in a trusted local config.",
                )
            )
        elif value < active_limits.distance_warning_min_um:
            warnings.append(
                _row(
                    source,
                    f"{value:.6g} um",
                    (
                        "Distance is below near-field warning threshold "
                        f"{active_limits.distance_warning_min_um:.6g} um."
                    ),
                    (
                        "Allowed after expert confirmation; point-source diffusion may be outside its "
                        "validated MC-OECT receiver design regime."
                    ),
                )
            )
        elif value > active_limits.distance_warning_threshold_um:
            warnings.append(
                _row(
                    source,
                    f"{value:.6g} um",
                    f"Distance exceeds warning threshold {active_limits.distance_warning_threshold_um:.6g} um.",
                    "Allowed after expert confirmation.",
                )
            )

    explicit_grid_points = _distance_grid_point_count(distance_values)
    if explicit_grid_points > active_limits.max_distance_grid_points:
        warnings.append(
            _row(
                "Run setup distance grid",
                explicit_grid_points,
                f"Distance grid has more than {active_limits.max_distance_grid_points} explicit points.",
                "Allowed after expert confirmation because workload scales across modes, stages, seeds, and ablations.",
            )
        )

    min_ts_grid_error = _dynamic_min_symbol_period_grid_error(spec, config)
    if min_ts_grid_error is not None:
        errors.append(min_ts_grid_error)
    else:
        dynamic_warnings, dynamic_override_warnings, dynamic_overrides = _dynamic_workload_warnings(
            spec,
            config,
            limits=active_limits,
        )
        warnings.extend(dynamic_warnings)
        override_warnings.extend(dynamic_override_warnings)
        run_once_overrides.update(dynamic_overrides)
    absorbing_errors, absorbing_warnings, absorbing_override_warnings, absorbing_config_overrides = _absorbing_binding_rows(spec, config)
    errors.extend(absorbing_errors)
    warnings.extend(absorbing_warnings)
    override_warnings.extend(absorbing_override_warnings)
    run_once_config_overrides.update(absorbing_config_overrides)
    warnings.extend(_legacy_global_binding_rate_warnings(config))
    warnings.extend(_unsupported_non_specific_binding_warnings(config))
    binding_errors, binding_warnings = _binding_regime_rows(spec, config, limits=active_limits)
    errors.extend(binding_errors)
    warnings.extend(binding_warnings)
    release_warnings, release_choice_warnings = _release_duration_warnings(spec, config, limits=active_limits)
    warnings.extend(release_warnings)
    choice_warnings.extend(release_choice_warnings)
    oect_errors, oect_warnings = _oect_signal_current_rows(config, limits=active_limits)
    errors.extend(oect_errors)
    warnings.extend(oect_warnings)
    if not any(row.get("Source") == "OECT noise config" for row in oect_noise_errors):
        warnings.extend(_detection_bandwidth_warnings(config))
    warnings.extend(_receiver_site_warnings(config))

    return LaunchSafetyReport(
        errors=tuple(errors),
        warnings=tuple(warnings),
        choice_warnings=tuple(choice_warnings),
        override_warnings=tuple(override_warnings),
        run_once_overrides=run_once_overrides,
        run_once_config_overrides=run_once_config_overrides,
    )
