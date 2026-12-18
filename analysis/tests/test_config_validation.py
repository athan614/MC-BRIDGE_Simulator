"""Tests for strict configuration normalization and cross-field validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis.common import config_validation
from analysis.common.config_validation import ConfigValidationError, validate_dashboard_launch_config, validate_physical_config
from src import pipeline


def _default_config() -> dict:
    payload = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def test_validate_physical_config_accepts_default_config() -> None:
    validate_physical_config(_default_config(), source="config/default.yaml")


def test_validate_dashboard_launch_config_accepts_default_config() -> None:
    validate_dashboard_launch_config(_default_config(), source="config/default.yaml")


def test_default_config_preserves_baseline_operational_values() -> None:
    cfg = _default_config()

    assert cfg["detection_bandwidth_Hz"] == 50
    assert cfg["noise"]["detection_bandwidth_Hz"] == 50
    assert float(cfg["N_apt"]) == pytest.approx(2e8)
    assert "k_on_M_s" not in cfg["binding"]
    assert "k_off_s" not in cfg["binding"]
    assert float(cfg["binding"]["N_sites"]) == pytest.approx(float(cfg["N_apt"]))
    assert cfg["pipeline"]["enable_isi"] is True
    assert cfg["analysis"]["guard_samples_cap"] == 0
    assert cfg["transduction"]["q_eff_tortuosity_policy"] == "legacy_divide_lambda"


def test_validate_physical_config_rejects_conflicting_sim_transport_physics() -> None:
    cfg = deepcopy(_default_config())
    cfg["sim"]["alpha"] = 0.3

    with pytest.raises(ConfigValidationError, match=r"sim\.alpha conflicts"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_zero_active_q_eff() -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["DA"]["q_eff_e"] = 0.0

    with pytest.raises(ConfigValidationError, match=r"q_eff_e.*nonzero"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_wrong_active_q_eff_sign() -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["SERO"]["q_eff_e"] = -0.35

    with pytest.raises(ConfigValidationError, match=r"positive"):
        validate_physical_config(cfg)


def test_dashboard_launch_config_rejects_noninteger_symbol_grid() -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["symbol_period_s"] = 1.052
    cfg["sim"]["dt_s"] = 0.005

    with pytest.raises(ConfigValidationError, match="integer-compatible"):
        validate_dashboard_launch_config(cfg, source="dashboard override")


def test_dashboard_launch_config_rejects_oect_tau_knob() -> None:
    cfg = deepcopy(_default_config())
    cfg["oect"]["tau_OECT_s"] = 2.5e-5

    with pytest.raises(ConfigValidationError, match="helper-only"):
        validate_dashboard_launch_config(cfg, source="dashboard override")


def test_dashboard_safety_threshold_relationships_validate() -> None:
    cfg = deepcopy(_default_config())
    cfg["dashboard"]["nm_hard_safety_max"] = cfg["dashboard"]["nm_warning_threshold"]

    with pytest.raises(ConfigValidationError, match="nm_hard_safety_max"):
        validate_physical_config(cfg)


def test_dashboard_near_field_threshold_relationships_validate() -> None:
    cfg = deepcopy(_default_config())
    cfg["dashboard"]["distance_warning_min_um"] = 1e-3
    cfg["dashboard"]["distance_hard_safety_min_um"] = 1e-3

    with pytest.raises(ConfigValidationError, match="distance_warning_min_um"):
        validate_physical_config(cfg)


def test_dashboard_oect_signal_current_threshold_relationships_validate() -> None:
    cfg = deepcopy(_default_config())
    cfg["dashboard"]["oect_signal_current_warning_A"] = 1.0
    cfg["dashboard"]["oect_signal_current_hard_max_A"] = 1.0

    with pytest.raises(ConfigValidationError, match="oect_signal_current_hard_max_A"):
        validate_physical_config(cfg)


def test_dashboard_release_duration_fraction_threshold_must_not_exceed_one() -> None:
    cfg = deepcopy(_default_config())
    cfg["dashboard"]["release_duration_fraction_warning_threshold"] = 1.1

    with pytest.raises(ConfigValidationError, match="release_duration_fraction_warning_threshold"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("payload", [{}, {"sim": {"dt_s": 0.01}}])
def test_validate_dashboard_launch_config_rejects_sparse_configs(payload: dict) -> None:
    with pytest.raises(ConfigValidationError, match="missing required"):
        validate_dashboard_launch_config(payload, source="dashboard override")


def test_validate_dashboard_launch_config_rejects_quoted_numeric_values() -> None:
    cfg = deepcopy(_default_config())
    cfg["sim"]["dt_s"] = "0.01"

    with pytest.raises(ConfigValidationError, match=r"sim\.dt_s.*quoted numeric"):
        validate_dashboard_launch_config(cfg, source="dashboard override")


def test_numeric_string_config_values_validate_and_noise_sigma_uses_typed_values() -> None:
    cfg = deepcopy(_default_config())
    cfg["sim"]["temperature_K"] = "310"
    cfg["sim"]["dt_s"] = "0.01"
    cfg["noise"]["alpha_H"] = "1e-3"
    cfg["noise"]["N_c"] = "4e12"
    cfg["noise"]["K_d_Hz"] = "1e-8"
    cfg["noise"]["rho_corr"] = "0.2"
    cfg["noise"]["rho_correlated"] = "0.2"
    cfg["noise"]["rho_signal_ctrl"] = "0.2"
    cfg["noise"]["rho_between_channels_after_ctrl"] = "0.1"
    cfg["oect"]["R_ch_Ohm"] = "100"
    cfg["oect"]["gm_S"] = "0.005"
    cfg["oect"]["C_tot_F"] = "5e-8"

    validate_physical_config(cfg)
    sigma_da, sigma_sero = pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0)

    assert np.isfinite(sigma_da)
    assert np.isfinite(sigma_sero)
    assert sigma_da > 0.0
    assert sigma_sero > 0.0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("Nm_per_symbol", 10.5),
        ("Nm_per_symbol", "10.5"),
        ("lod_nm_min", 10.5),
        ("lod_nm_max", "10.5"),
    ],
)
def test_validate_physical_config_rejects_fractional_molecule_counts(key: str, value: object) -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"][key] = value
    if key == "lod_nm_max":
        cfg["pipeline"]["lod_nm_min"] = 1

    with pytest.raises(ConfigValidationError, match=key):
        validate_physical_config(cfg)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("isi_memory", 2.5),
        ("isi_memory", 0),
        ("isi_memory_symbols", "2.5"),
        ("isi_memory_symbols", 0),
        ("isi_memory_cap_symbols", -1),
        ("isi_memory_cap_symbols", 0),
        ("max_isi_work_samples_per_symbol", "nan"),
    ],
)
def test_validate_physical_config_rejects_invalid_isi_integer_counts(key: str, value: object) -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"][key] = value

    with pytest.raises(ConfigValidationError, match=key):
        validate_physical_config(cfg)


@pytest.mark.parametrize("value", [60, 60.0, "60", "6e1"])
def test_validate_physical_config_accepts_integer_like_molecule_counts(value: object) -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["Nm_per_symbol"] = value

    validate_physical_config(cfg)


@pytest.mark.parametrize(
    "path",
    [
        ("detection_bandwidth_Hz",),
        ("noise", "detection_bandwidth_Hz"),
    ],
)
def test_validate_physical_config_accepts_analog_detection_bandwidth_above_nyquist(path: tuple[str, ...]) -> None:
    cfg = deepcopy(_default_config())
    cursor = cfg
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = 100.0

    validate_physical_config(cfg)


@pytest.mark.parametrize(
    "path",
    [
        ("detection_bandwidth_Hz",),
        ("noise", "detection_bandwidth_Hz"),
    ],
)
def test_validate_physical_config_accepts_detection_bandwidth_at_nyquist(path: tuple[str, ...]) -> None:
    cfg = deepcopy(_default_config())
    cursor = cfg
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = 50.0

    validate_physical_config(cfg)


@pytest.mark.parametrize(
    "path",
    [
        ("detection_bandwidth_Hz",),
        ("noise", "detection_bandwidth_Hz"),
    ],
)
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_validate_physical_config_rejects_nonpositive_or_nonfinite_detection_bandwidth(
    path: tuple[str, ...],
    value: float,
) -> None:
    cfg = deepcopy(_default_config())
    cursor = cfg
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value

    with pytest.raises(ConfigValidationError):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_unknown_q_eff_tortuosity_policy() -> None:
    cfg = deepcopy(_default_config())
    cfg["transduction"]["q_eff_tortuosity_policy"] = "unknown"

    with pytest.raises(ConfigValidationError, match="q_eff_tortuosity_policy"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("policy", ["legacy_divide_lambda", "lumped", "direct", "divide-by-lambda"])
def test_validate_physical_config_accepts_q_eff_tortuosity_policy_aliases(policy: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["transduction"]["q_eff_tortuosity_policy"] = policy

    validate_physical_config(cfg)


def test_validate_physical_config_accepts_complete_channel_distance_map() -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["channel_distances"] = {"DA": 75.0, "SERO": 95.0, "CTRL": 120.0}

    validate_physical_config(cfg)


@pytest.mark.parametrize("fraction", [0.0, 0.099, -0.1])
def test_validate_physical_config_rejects_too_small_decision_window_fraction(fraction: float) -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_fraction"] = fraction

    with pytest.raises(ConfigValidationError, match="decision_window_fraction"):
        validate_physical_config(cfg)


def test_validate_physical_config_accepts_tenth_decision_window_fraction() -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_fraction"] = 0.1

    validate_physical_config(cfg)


def test_validate_physical_config_rejects_fixed_decision_window_longer_than_symbol_period() -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["symbol_period_s"] = 60.0
    cfg["detection"]["decision_window_policy"] = "fixed"
    cfg["detection"]["decision_window_s"] = 1000.0

    with pytest.raises(ConfigValidationError, match="decision_window_s"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_fixed_decision_window_off_simulation_grid() -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["symbol_period_s"] = 1.0
    cfg["sim"]["dt_s"] = 0.2
    cfg["detection"]["decision_window_policy"] = "fixed"
    cfg["detection"]["decision_window_s"] = 0.75

    with pytest.raises(ConfigValidationError, match="decision_window_s / sim.dt_s"):
        validate_physical_config(cfg)


def test_validate_physical_config_allows_fraction_policy_with_legacy_long_decision_window_s() -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["symbol_period_s"] = 60.0
    cfg["detection"]["decision_window_policy"] = "fraction_of_ts"
    cfg["detection"]["decision_window_fraction"] = 0.6
    cfg["detection"]["decision_window_s"] = 1000.0

    validate_physical_config(cfg)


@pytest.mark.parametrize(
    "channel_distances",
    [
        {"DA": 75.0, "SERO": 95.0},
        {"DA": 75.0, "SERO": 95.0, "CTRL": 120.0, "GLU": 80.0},
    ],
)
def test_validate_physical_config_rejects_ambiguous_channel_distance_maps(
    channel_distances: dict[str, float],
) -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["channel_distances"] = channel_distances

    with pytest.raises(ConfigValidationError, match="pipeline.channel_distances"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("bad_value", ["1e-3 Hz", "nan", "inf", "not-a-number"])
def test_invalid_numeric_strings_are_rejected_during_config_validation(bad_value: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["alpha_H"] = bad_value

    with pytest.raises(ConfigValidationError):
        validate_physical_config(cfg)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("sim", "dt_s"), 0),
        (("pipeline", "distance_um"), 0),
        (("oect", "C_tot_F"), 0),
        (("neurotransmitters", "DA", "D_m2_s"), float("nan")),
    ],
)
def test_validate_physical_config_rejects_nonpositive_or_nonfinite_parameters(path: tuple[str, ...], value: object) -> None:
    cfg = deepcopy(_default_config())
    cursor = cfg
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value

    with pytest.raises(ConfigValidationError):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_subunit_tortuosity() -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["DA"]["lambda"] = 0.8

    with pytest.raises(ConfigValidationError, match="lambda"):
        validate_physical_config(cfg)


def test_validate_physical_config_accepts_unit_tortuosity() -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["DA"]["lambda"] = 1.0

    validate_physical_config(cfg)


@pytest.mark.parametrize("rho", [1.0, -0.5, float("nan")])
def test_validate_physical_config_rejects_invalid_equicorrelation_rho(rho: float) -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["rho_correlated"] = rho

    with pytest.raises(ConfigValidationError):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_divergent_rho_aliases() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["rho_corr"] = 0.2
    cfg["noise"]["rho_correlated"] = 0.3

    with pytest.raises(ConfigValidationError, match="rho_corr.*rho_correlated"):
        validate_physical_config(cfg)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("observer_model", "disc", "observer_model"),
        ("gate_side_um", -1.0, "gate_side_um"),
        ("observer_quadrature_order", 1, "quadrature_order"),
        ("observer_quadrature_order", 3.5, "quadrature_order"),
        ("observer_quadrature_order", 33, "quadrature_order"),
    ],
)
def test_validate_physical_config_rejects_invalid_observer_settings(
    field: str,
    value: object,
    message: str,
) -> None:
    cfg = deepcopy(_default_config())
    cfg["transport"][field] = value

    with pytest.raises(ConfigValidationError, match=message):
        validate_physical_config(cfg)


def test_validate_physical_config_accepts_valid_square_observer() -> None:
    cfg = deepcopy(_default_config())
    cfg["transport"] = {
        "observer_model": "square_area_average",
        "gate_side_um": 200.0,
        "observer_quadrature_order": 32,
    }

    validate_physical_config(cfg)


def test_validate_physical_config_rejects_electrical_bandwidth_above_nyquist() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["sample_rate_Hz"] = 80.0
    cfg["noise"]["detection_bandwidth_Hz"] = 50.0

    with pytest.raises(ConfigValidationError, match="at least twice"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_low_frequency_cutoff_above_bandwidth() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["low_frequency_cutoff_Hz"] = 60.0

    with pytest.raises(ConfigValidationError, match="low_frequency_cutoff_Hz"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_noninteger_electrical_symbol_grid() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["sample_rate_Hz"] = 128.0
    cfg["pipeline"]["symbol_period_s"] = 60.01

    with pytest.raises(ConfigValidationError, match="integer number of electrical samples"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_full_sequence_electrical_budget() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["sample_rate_Hz"] = 128.0
    cfg["noise"]["max_electrical_sequence_samples"] = 7_679_999

    with pytest.raises(ConfigValidationError, match="electrical sample budget exceeded"):
        validate_physical_config(cfg)


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 0.1], [0.1, 1.0]],
        [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
        [[1.0, 0.2, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ],
)
def test_validate_physical_config_rejects_invalid_component_correlation_matrix(
    matrix: list[list[float]],
) -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["correlation_matrices"] = {"flicker": matrix}

    with pytest.raises(ConfigValidationError, match="noise.correlation_matrices.flicker"):
        validate_physical_config(cfg)


def test_validate_physical_config_accepts_distinct_psd_component_correlations() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["correlation_matrices"] = {
        "thermal": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "flicker": [[1.0, 0.2, 0.8], [0.2, 1.0, 0.6], [0.8, 0.6, 1.0]],
        "drift": [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]],
    }

    validate_physical_config(cfg)


@pytest.mark.parametrize("gain", [-0.1, float("nan"), float("inf")])
def test_validate_physical_config_rejects_invalid_ctrl_reference_gain(gain: float) -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["ctrl_reference_gain"] = gain

    with pytest.raises(ConfigValidationError, match="ctrl_reference_gain"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_zero_koff_for_reversible_binding() -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0

    with pytest.raises(ConfigValidationError, match="k_off_s"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("damkohler", [-1.0, -1.1, -0.1, float("nan"), float("inf")])
def test_validate_physical_config_rejects_invalid_damkohler(damkohler: float) -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["DA"]["damkohler"] = damkohler

    with pytest.raises(ConfigValidationError, match="damkohler"):
        validate_physical_config(cfg)


def test_validate_physical_config_accepts_valid_damkohler() -> None:
    cfg = deepcopy(_default_config())
    cfg["neurotransmitters"]["DA"]["damkohler"] = 0.0
    cfg["neurotransmitters"]["SERO"]["damkohler"] = 2.5

    validate_physical_config(cfg)


def test_validate_physical_config_rejects_absorbing_binding_without_advanced_opt_in() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["mode"] = "irreversible_capture"
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0

    with pytest.raises(ConfigValidationError, match="allow_absorbing_binding"):
        validate_physical_config(cfg)


def test_validate_physical_config_allows_zero_koff_for_advanced_irreversible_capture() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["mode"] = "irreversible_capture"
    cfg["binding"]["allow_absorbing_binding"] = True
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0

    validate_physical_config(cfg)


def test_validate_physical_config_requires_absorbing_opt_in_for_binding_level_zero_koff() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["mode"] = "irreversible_capture"
    cfg["binding"]["k_off_s"] = 0.0
    cfg["neurotransmitters"]["DA"].pop("k_off_s")
    cfg["neurotransmitters"]["SERO"].pop("k_off_s")

    with pytest.raises(ConfigValidationError, match="allow_absorbing_binding"):
        validate_physical_config(cfg)

    cfg["binding"]["allow_absorbing_binding"] = True
    validate_physical_config(cfg)


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("N_sites_da", -1),
        ("N_sites_sero", 1.5),
        ("N_sites_ctrl", -1),
    ),
)
def test_validate_physical_config_rejects_invalid_channel_specific_binding_site_counts(
    key: str,
    value: object,
) -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"][key] = value

    with pytest.raises(ConfigValidationError, match=key):
        validate_physical_config(cfg)


def test_validate_physical_config_accepts_zero_ctrl_specific_binding_site_count() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["N_sites_ctrl"] = 0

    validate_physical_config(cfg)


def test_validate_physical_config_accepts_zero_active_channel_binding_site_counts() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["N_sites_da"] = 0
    cfg["binding"]["N_sites_sero"] = 0
    cfg["binding"]["N_sites_5HT"] = 0
    cfg["binding"]["N_sites_ctrl"] = 0

    validate_physical_config(cfg)


def test_validate_physical_config_rejects_binding_site_counts_above_int64() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["N_sites"] = 2**63

    with pytest.raises(ConfigValidationError, match="int64 site count"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_binding_site_counts_above_exact_float_range() -> None:
    cfg = deepcopy(_default_config())
    cfg["binding"]["N_sites"] = 2**53

    with pytest.raises(ConfigValidationError, match="exact int64 site count"):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_unknown_burst_shape() -> None:
    cfg = deepcopy(_default_config())
    cfg["burst_shape"] = "gammma"

    with pytest.raises(ConfigValidationError, match="burst_shape"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("key", ["gamma_shape_k", "gamma_scale_theta"])
def test_validate_physical_config_rejects_nonpositive_gamma_burst_parameter(key: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["burst_shape"] = "gamma"
    cfg[key] = 0.0

    with pytest.raises(ConfigValidationError, match=key):
        validate_physical_config(cfg)


def test_validate_physical_config_rejects_superunit_csk_leakage_fraction() -> None:
    cfg = deepcopy(_default_config())
    cfg["pipeline"]["csk_leakage_frac"] = 1.01

    with pytest.raises(ConfigValidationError, match="csk_leakage_frac"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("tau", [0.0, -1e-3, float("nan"), float("inf")])
def test_validate_physical_config_rejects_invalid_oect_tau(tau: float) -> None:
    cfg = deepcopy(_default_config())
    cfg["oect"]["tau_OECT_s"] = tau

    with pytest.raises(ConfigValidationError, match="tau_OECT_s"):
        validate_physical_config(cfg)


def test_noise_sigma_rejects_nonfinite_rho_correlated_before_metadata_leaks() -> None:
    cfg = deepcopy(_default_config())
    cfg["noise"]["rho_correlated"] = "nan"
    components: dict[str, float] = {}

    with pytest.raises(ValueError, match="rho_correlated"):
        pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components == {}


def test_preprocess_config_full_rejects_invalid_raw_lod_distances() -> None:
    cfg = deepcopy(_default_config())
    cfg["lod_distances_um"]["Hybrid"] = [0]

    with pytest.raises(ConfigValidationError):
        core.preprocess_config_full(cfg)


def test_preprocess_config_full_rejects_sparse_dashboard_launch_config() -> None:
    with pytest.raises(ConfigValidationError, match="missing required"):
        core.preprocess_config_full({"sim": {"dt_s": 0.01}})


def test_excessive_symbol_sample_budget_is_rejected_by_preflight_or_pipeline(monkeypatch) -> None:
    cfg = deepcopy(_default_config())
    cfg["sim"]["dt_s"] = 1e-12
    cfg["pipeline"]["symbol_period_s"] = 1e9
    cfg["pipeline"]["sequence_length"] = 1
    cfg["pipeline"]["modulation"] = "MoSK"

    try:
        validate_physical_config(cfg)
    except ConfigValidationError:
        return

    def _fake_noise_sigma(_cfg, _window_s, components_out=None):
        if components_out is not None:
            components_out["sigma_diff_charge"] = 1.0
        return 1.0, 1.0

    def _fake_single_symbol_currents(*_args, **_kwargs):
        signal = np.array([0.0, 1.0, 0.0], dtype=float)
        return signal, signal, np.zeros_like(signal), 1.0, {}

    monkeypatch.setattr(pipeline, "calculate_proper_noise_sigma", _fake_noise_sigma)
    monkeypatch.setattr(pipeline, "_single_symbol_currents", _fake_single_symbol_currents)

    with pytest.raises(
        (ConfigValidationError, ValueError, RuntimeError, MemoryError),
        match="sample|budget|Ts|dt|sequence",
    ):
        pipeline.run_sequence(cfg)


def _offset_config(start_s: object = 24.0, window_s: float = 36.0, anchor: object = "offset") -> dict:
    cfg = deepcopy(_default_config())
    cfg["detection"].update(
        {
            "decision_window_policy": "fixed",
            "decision_window_s": window_s,
            "decision_window_anchor": anchor,
            "decision_window_start_s": start_s,
        }
    )
    return cfg


@pytest.mark.parametrize("anchor", ["offset", " Offset ", "OFFSET"])
def test_validate_physical_config_accepts_offset_window_inside_the_symbol(anchor: str) -> None:
    validate_physical_config(_offset_config(anchor=anchor))
    validate_physical_config(_offset_config(start_s=0.0, window_s=60.0, anchor=anchor))


@pytest.mark.parametrize("anchor", ["start", "tail", "end", " Tail ", "END"])
def test_validate_physical_config_accepts_engine_anchors(anchor: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_anchor"] = anchor
    validate_physical_config(cfg)


@pytest.mark.parametrize("anchor", ["middle", "", "offset_s"])
def test_validate_physical_config_rejects_unknown_anchor(anchor: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_anchor"] = anchor

    with pytest.raises(ConfigValidationError, match="decision_window_anchor must be one of"):
        validate_physical_config(cfg)


# The tokens of the branches of src.pipeline._resolve_decision_window.
DECISION_WINDOW_POLICIES = (
    "fixed",
    "fixed_window",
    "seconds",
    "frac",
    "fraction",
    "fraction_of_ts",
    "full",
    "full_ts",
    "tail",
    "tail_fraction",
    "ts",
)
FIXED_DECISION_WINDOW_POLICIES = ("fixed", "fixed_window", "seconds")


@pytest.mark.parametrize(
    "policy",
    list(DECISION_WINDOW_POLICIES)
    + [" fraction_of_ts", "Fraction_of_Ts ", "FULL_TS", " Fixed ", "fraction_of_Ts", " Fixed_Window", "SECONDS "],
)
def test_validate_physical_config_accepts_engine_window_policies(policy: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_policy"] = policy

    validate_physical_config(cfg)


def test_validate_physical_config_accepts_missing_window_policy() -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"].pop("decision_window_policy")
    validate_physical_config(cfg)


def test_validate_physical_config_rejects_null_window_policy_like_the_engine() -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_policy"] = None

    with pytest.raises(ConfigValidationError) as validator_error:
        validate_physical_config(cfg)
    with pytest.raises(ValueError) as engine_error:
        pipeline._resolve_decision_window(deepcopy(cfg), 6.0, 0.01)

    assert str(validator_error.value) == str(engine_error.value)
    assert "Omit the key to use fraction_of_ts" in str(validator_error.value)


@pytest.mark.parametrize("policy", ["fractional", "", "auto", "none", "fixed window", "fraction of ts", "full-ts"])
def test_validate_physical_config_rejects_unknown_window_policy(policy: str) -> None:
    cfg = deepcopy(_default_config())
    cfg["detection"]["decision_window_policy"] = policy

    with pytest.raises(ConfigValidationError, match="decision_window_policy must be one of"):
        validate_physical_config(cfg)


@pytest.mark.parametrize("policy", DECISION_WINDOW_POLICIES)
def test_validator_window_policies_are_engine_branches(policy: str) -> None:
    cfg = {
        "detection": {
            "decision_window_policy": policy,
            "decision_window_s": 0.3,
            "decision_window_fraction": 0.5,
            "decision_window_anchor": "tail",
        },
        "pipeline": {},
    }

    window_s = pipeline._resolve_decision_window(cfg, 1.0, 0.01)

    if policy in FIXED_DECISION_WINDOW_POLICIES:
        assert window_s == pytest.approx(0.3)
    elif policy in ("full_ts", "full", "ts"):
        assert window_s == pytest.approx(1.0)
    else:
        assert window_s == pytest.approx(0.5)


def test_validator_window_token_sets_equal_the_engine_sets() -> None:
    assert config_validation.DECISION_WINDOW_POLICIES == set(pipeline._DECISION_WINDOW_POLICIES)
    assert config_validation.NON_FIXED_DECISION_WINDOW_POLICIES == (
        set(pipeline._DECISION_WINDOW_FULL_POLICIES) | set(pipeline._DECISION_WINDOW_FRACTION_POLICIES)
    )
    assert config_validation.DECISION_WINDOW_ANCHORS == set(pipeline._DECISION_WINDOW_ANCHORS)
    assert set(DECISION_WINDOW_POLICIES) == set(pipeline._DECISION_WINDOW_POLICIES)


def _accepts(check) -> bool:
    try:
        check()
    except ValueError:
        return False
    return True


_POLICY_SPELLINGS = list(DECISION_WINDOW_POLICIES) + [
    " Fixed_Window ",
    "SECONDS",
    "Full",
    None,
    "",
    "none",
    "fixed window",
    "fixed-window",
    "second",
    "fractional",
    "auto",
    "full-ts",
    0,
]


@pytest.mark.parametrize("policy", _POLICY_SPELLINGS)
def test_validator_and_engine_accept_the_same_window_policies(policy: object) -> None:
    validator_cfg = deepcopy(_default_config())
    validator_cfg["detection"]["decision_window_policy"] = policy
    engine_cfg = {
        "detection": {"decision_window_policy": policy, "decision_window_s": 0.3, "decision_window_fraction": 0.5},
        "pipeline": {},
    }

    assert _accepts(lambda: validate_physical_config(validator_cfg)) == _accepts(
        lambda: pipeline._resolve_decision_window(engine_cfg, 1.0, 0.01)
    )


_ANCHOR_SPELLINGS = ["start", "tail", "end", "offset", " Tail ", "END", " Offset", None, "", "middle", "offset_s", 0]


@pytest.mark.parametrize("anchor", _ANCHOR_SPELLINGS)
def test_validator_and_engine_accept_the_same_window_anchors(anchor: object) -> None:
    offset = anchor is not None and str(anchor).strip().lower() == "offset"
    validator_cfg = _offset_config(start_s=0.0, window_s=36.0, anchor=anchor)
    engine_cfg = {
        "detection": {
            "decision_window_policy": "fixed",
            "decision_window_s": 0.3,
            "decision_window_anchor": anchor,
            "decision_window_start_s": 0.0,
        },
        "pipeline": {},
        "noise": {"sample_rate_Hz": 200.0},
    }
    if not offset:
        validator_cfg["detection"].pop("decision_window_start_s")
        engine_cfg["detection"].pop("decision_window_start_s")

    validator_accepts = _accepts(lambda: validate_physical_config(validator_cfg))
    engine_accepts = _accepts(lambda: pipeline._resolve_decision_window(engine_cfg, 1.0, 0.01))

    assert validator_accepts == engine_accepts
    assert validator_accepts == (anchor is None or str(anchor).strip().lower() in ("start", "tail", "end", "offset"))


@pytest.mark.parametrize(
    ("start_s", "window_s", "sample_rate_hz", "match"),
    [
        (30.0, 36.0, 200.0, "must not exceed pipeline.symbol_period_s"),
        (24.005, 36.0, 200.0, "integer multiple of sim.dt_s"),
        (20.01, 36.0, 128.0, "integer number of electrical samples"),
        (24.0, 0.1, 200.0, "uses detection.decision_window_s exactly"),
    ],
)
def test_validate_physical_config_rejects_offset_window_the_engine_refuses(
    start_s: float, window_s: float, sample_rate_hz: float, match: str
) -> None:
    cfg = _offset_config(start_s=start_s, window_s=window_s)
    cfg["noise"]["sample_rate_Hz"] = sample_rate_hz

    with pytest.raises(ConfigValidationError, match=match):
        validate_physical_config(cfg)
    with pytest.raises(ValueError, match=match):
        pipeline._resolve_decision_window(deepcopy(cfg), 60.0, 0.01)


def test_launch_validation_refuses_offset_window_for_stage_runs() -> None:
    cfg = _offset_config()
    validate_physical_config(cfg)

    with pytest.raises(ConfigValidationError, match="fixed symbol period only"):
        validate_dashboard_launch_config(cfg, source="dashboard override")
    with pytest.raises(ConfigValidationError, match="fixed symbol period only"):
        core.preprocess_config_full(cfg)


def test_validate_physical_config_rejects_conflicting_site_counts() -> None:
    cfg = deepcopy(_default_config())
    cfg["N_apt"] = 6_000_000

    with pytest.raises(ConfigValidationError) as excinfo:
        validate_physical_config(cfg)

    message = str(excinfo.value)
    assert "N_apt (6000000)" in message
    assert "binding.N_sites (200000000)" in message
    assert "uses binding.N_sites" in message


@pytest.mark.parametrize(
    "edit",
    [
        lambda cfg: cfg.__setitem__("N_apt", 2e8),
        lambda cfg: cfg["binding"].__setitem__("N_sites", 200_000_000),
        lambda cfg: cfg["binding"].pop("N_sites"),
        lambda cfg: cfg["binding"].__setitem__("N_sites_da", 6_000_000),
    ],
)
def test_validate_physical_config_accepts_consistent_site_counts(edit) -> None:
    cfg = deepcopy(_default_config())
    edit(cfg)
    validate_physical_config(cfg)
