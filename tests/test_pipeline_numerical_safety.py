"""Regression tests for pipeline validation and numerical safety invariants."""

from __future__ import annotations

import numpy as np
import pytest

from src import pipeline
from src.mc_channel import transport


def _minimal_mosk_cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "MoSK",
            "sequence_length": 4,
            "symbol_period_s": 1.0,
            "random_seed": 0,
            "use_control_channel": False,
        },
        "sim": {
            "dt_s": 1.0,
        },
        "detection": {
            "decision_window_policy": "full_ts",
            "min_decision_samples": 1,
        },
        "noise": {},
        "neurotransmitters": {
            "DA": {"q_eff_e": 1.0, "lambda": 1.0},
            "SERO": {"q_eff_e": 1.0, "lambda": 1.0},
        },
        "disable_progress": True,
    }


def _minimal_noise_sigma_cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "CSK",
            "use_control_channel": True,
        },
        "sim": {
            "dt_s": 0.01,
            "temperature_K": 310.0,
        },
        "oect": {
            "R_ch_Ohm": 100.0,
            "gm_S": 0.005,
            "C_tot_F": 5e-8,
            "V_g_bias_V": -0.2,
            "I_dc_A": 1e-6,
        },
        "noise": {
            "alpha_H": 1e-3,
            "N_c": 4e12,
            "K_d_Hz": 1e-8,
            "rho_corr": 0.2,
            "rho_correlated": 0.2,
            "rho_signal_ctrl": 0.95,
            "rho_between_channels_after_ctrl": 0.75,
            "detection_bandwidth_Hz": 50.0,
        },
    }


def test_measured_rho_mode_prefers_applied_values_over_raw_measured_rho() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["_correlation_mode"] = "measured"
    cfg["pipeline"]["_correlation_mode"] = "measured"
    cfg["pipeline"]["_use_measured_rho"] = True
    cfg["pipeline"]["rho_signal_ctrl_measured"] = 0.35
    cfg["pipeline"]["rho_between_channels_after_ctrl_measured"] = 0.25
    cfg["pipeline"]["rho_signal_ctrl_used"] = 0.55
    cfg["pipeline"]["rho_between_channels_after_ctrl_used"] = 0.45
    components: dict[str, float] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["rho_signal_ctrl"] == pytest.approx(0.55)
    assert components["rho_post_ctrl"] == pytest.approx(0.45)


def test_measured_rho_mode_prefers_configured_fallback_noise_over_raw_measured_rho() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["_correlation_mode"] = "measured"
    cfg["pipeline"]["_correlation_mode"] = "measured"
    cfg["pipeline"]["_use_measured_rho"] = True
    cfg["pipeline"]["rho_signal_ctrl_measured"] = 0.35
    cfg["pipeline"]["rho_between_channels_after_ctrl_measured"] = 0.25
    components: dict[str, float] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["rho_signal_ctrl"] == pytest.approx(0.95)
    assert components["rho_post_ctrl"] == pytest.approx(0.75)


def test_calibration_rho_alias_uses_measured_mode_precedence() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["_correlation_mode"] = "calibration-rho"
    cfg["pipeline"]["_correlation_mode"] = "calibration-rho"
    cfg["pipeline"]["_use_measured_rho"] = True
    cfg["pipeline"]["rho_signal_ctrl_measured"] = 0.35
    cfg["pipeline"]["rho_between_channels_after_ctrl_measured"] = 0.25
    cfg["noise"].pop("rho_signal_ctrl", None)
    cfg["noise"].pop("rho_between_channels_after_ctrl", None)
    cfg["noise"].pop("effective_correlation", None)
    components: dict[str, float] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["rho_signal_ctrl"] == pytest.approx(0.35)
    assert components["rho_post_ctrl"] == pytest.approx(0.25)


def test_legacy_rho_mode_keeps_static_noise_rho_signal_ctrl_precedence() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["_correlation_mode"] = "legacy"
    cfg["pipeline"]["_correlation_mode"] = "legacy"
    cfg["pipeline"]["_use_measured_rho"] = False
    cfg["pipeline"]["rho_signal_ctrl"] = 0.35
    cfg["pipeline"]["rho_cc_measured"] = 0.25
    components: dict[str, float] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["rho_signal_ctrl"] == pytest.approx(0.95)
    assert components["rho_post_ctrl"] == pytest.approx(0.75)


def test_legacy_post_ctrl_fallback_does_not_reuse_pre_ctrl_alias() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["_correlation_mode"] = "legacy"
    cfg["pipeline"]["_correlation_mode"] = "legacy"
    cfg["pipeline"]["_use_measured_rho"] = False
    cfg["noise"].pop("rho_signal_ctrl", None)
    cfg["noise"].pop("rho_between_channels_after_ctrl", None)
    cfg["noise"].pop("effective_correlation", None)
    cfg["noise"]["rho_corr"] = 0.9
    cfg["noise"]["rho_correlated"] = 0.9
    components: dict[str, float] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["rho_pre_ctrl"] == pytest.approx(0.9)
    assert components["rho_post_ctrl"] == pytest.approx(0.5)


def test_noise_rho_alias_divergence_is_rejected_before_components_leak() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["noise"]["rho_corr"] = 0.2
    cfg["noise"]["rho_correlated"] = 0.3
    components: dict[str, float] = {}

    with pytest.raises(ValueError, match="rho_corr.*rho_correlated"):
        pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components == {}


def test_noise_sigma_prefers_nested_detection_bandwidth_over_legacy_top_level() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["detection_bandwidth_Hz"] = 1_000.0
    cfg["noise"]["detection_bandwidth_Hz"] = 10.0
    components: dict[str, float] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["detection_bandwidth_Hz_used"] == pytest.approx(10.0)


def test_noise_sigma_allows_analog_detection_bandwidth_above_nyquist() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["noise"]["detection_bandwidth_Hz"] = 100.0
    components: dict[str, float] = {}

    sigma_da, sigma_sero = pipeline.calculate_proper_noise_sigma(
        cfg,
        detection_window_s=1.0,
        components_out=components,
    )

    assert sigma_da > 0.0
    assert sigma_sero > 0.0
    assert components["detection_bandwidth_Hz_used"] == pytest.approx(100.0)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_noise_sigma_rejects_nonpositive_or_nonfinite_detection_bandwidth(value: float) -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["noise"]["detection_bandwidth_Hz"] = value

    with pytest.raises(ValueError, match="detection_bandwidth"):
        pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0)


def test_explicit_zero_oect_current_requires_declared_mode() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["oect"]["I_dc_A"] = 0.0

    with pytest.raises(ValueError, match="current_mode"):
        pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0)


def test_zero_current_ablation_keeps_current_dependent_noise_zero() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["oect"]["I_dc_A"] = 0.0
    cfg["oect"]["current_mode"] = "zero_current_ablation"
    components: dict[str, object] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["I_dc_used_A"] == pytest.approx(0.0)
    assert components["I_dc_current_mode"] == "zero_current_ablation"
    assert components["flicker_sigma"] == pytest.approx(0.0)
    assert components["drift_sigma"] == pytest.approx(0.0)
    assert float(components["thermal_sigma"]) > 0.0


def test_zero_current_floor_override_uses_configured_floor() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["oect"]["I_dc_A"] = 0.0
    cfg["oect"]["current_mode"] = "numerical_floor_override"
    cfg["oect"]["I_dc_floor_A"] = 2e-6
    components: dict[str, object] = {}

    pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0, components_out=components)

    assert components["I_dc_used_A"] == pytest.approx(2e-6)
    assert components["I_dc_floor_applied"] == pytest.approx(1.0)


def test_ctrl_reference_gain_is_used_in_analytical_covariance_projection() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["pipeline"]["ctrl_reference_gain"] = 0.8
    components: dict[str, object] = {}

    pipeline.calculate_proper_noise_sigma(
        cfg,
        detection_window_s=1.0,
        components_out=components,
    )

    covariance = np.asarray(components["charge_covariance_single_C2"], dtype=float)
    referenced = np.asarray(
        components["charge_covariance_referenced_C2"], dtype=float
    )
    projection = np.asarray([[1.0, 0.0, -0.8], [0.0, 1.0, -0.8]])
    assert referenced == pytest.approx(projection @ covariance @ projection.T)
    assert components["ctrl_reference_gain"] == pytest.approx(0.8)


@pytest.mark.parametrize("gain", [-0.1, float("nan"), float("inf")])
def test_ctrl_reference_gain_rejects_invalid_values(gain: float) -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["pipeline"]["ctrl_reference_gain"] = gain

    with pytest.raises(ValueError, match="ctrl_reference_gain"):
        pipeline.calculate_proper_noise_sigma(cfg, detection_window_s=1.0)


def test_mosk_noise_scale_uses_the_actual_sign_aware_detector_weights() -> None:
    cfg = _minimal_noise_sigma_cfg()
    cfg["pipeline"].update({"modulation": "MoSK", "use_control_channel": False})
    cfg["neurotransmitters"] = {
        "DA": {"q_eff_e": -1.0},
        "SERO": {"q_eff_e": 1.0},
    }
    components: dict[str, object] = {}

    pipeline.calculate_proper_noise_sigma(
        cfg,
        detection_window_s=1.0,
        components_out=components,
    )

    covariance = np.asarray(components["charge_covariance_single_C2"], dtype=float)
    weights = np.asarray([-1.0, -1.0, 0.0])
    expected = float(np.sqrt(weights @ covariance @ weights))
    assert components["detector_noise_weights"] == pytest.approx(weights)
    assert components["sigma_mosk_stat_charge"] == pytest.approx(expected)
    assert components["sigma_diff_charge"] == pytest.approx(expected)


def test_channel_distances_prefer_nested_pipeline_map_with_scalar_fallback() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 40.0,
            "channel_distances": {
                "DA": 10.0,
                "SERO": 20.0,
            },
        },
    }

    distance_da_m, distance_sero_m, distance_ctrl_m = pipeline._resolve_channel_distances_m(cfg)

    assert distance_da_m == pytest.approx(10e-6)
    assert distance_sero_m == pytest.approx(20e-6)
    assert distance_ctrl_m == pytest.approx(40e-6)


def test_channel_distances_keep_short_top_level_compatibility_fallback() -> None:
    cfg = {
        "channel_distances": {
            "DA": 11.0,
            "SERO": 22.0,
            "CTRL": 33.0,
        },
        "pipeline": {
            "distance_um": 40.0,
        },
    }

    distance_da_m, distance_sero_m, distance_ctrl_m = pipeline._resolve_channel_distances_m(cfg)

    assert distance_da_m == pytest.approx(11e-6)
    assert distance_sero_m == pytest.approx(22e-6)
    assert distance_ctrl_m == pytest.approx(33e-6)


def test_runtime_accepts_hyphenated_zero_based_csk_scheme(monkeypatch) -> None:
    def _zero_concentration(_Nm, _r, t_vec, _cfg, _nt):
        return np.zeros_like(t_vec, dtype=float)

    def _zero_binding(conc, *_args, **_kwargs):
        zeros = np.zeros_like(conc, dtype=np.int32)
        return zeros, zeros.astype(float), zeros.astype(float)

    def _zero_oect(bound_sites, *_args, **_kwargs):
        zeros = np.zeros(bound_sites.shape[1], dtype=float)
        return {"DA": zeros, "SERO": zeros, "CTRL": zeros}

    monkeypatch.setattr(pipeline, "finite_burst_concentration", _zero_concentration)
    monkeypatch.setattr(pipeline, "bernoulli_binding", _zero_binding)
    monkeypatch.setattr(pipeline, "oect_trio", _zero_oect)

    cfg = {
        "pipeline": {
            "modulation": "CSK",
            "csk_levels": 2,
            "csk_level_scheme": "zero-based",
            "csk_target_channel": "DA",
            "Nm_per_symbol": 100.0,
            "symbol_period_s": 0.01,
            "distance_um": 10.0,
            "enable_molecular_noise": False,
            "enable_isi": False,
            "channel_profile": "single",
        },
        "sim": {"dt_s": 0.01},
        "noise": {},
    }

    da, sero, ctrl, nm_actual, components = pipeline._single_symbol_currents(
        1,
        [],
        cfg,
        np.random.default_rng(1),
    )

    assert nm_actual == pytest.approx(200.0)
    assert components is None
    assert da.shape == sero.shape == ctrl.shape == (1,)


def test_run_sequence_exports_measured_and_used_correlation_metadata(monkeypatch) -> None:
    def _fake_noise_sigma(_cfg, _window_s, components_out=None):
        if components_out is not None:
            components_out.update(
                {
                    "sigma_diff_charge": 1.0,
                    "rho_signal_ctrl": 0.7,
                    "rho_post_ctrl": 0.8,
                }
            )
        return 1.0, 1.0

    def _zero_currents(*_args, **_kwargs):
        samples = np.zeros(3, dtype=float)
        return samples, samples, samples, 1.0, {}

    monkeypatch.setattr(pipeline, "calculate_proper_noise_sigma", _fake_noise_sigma)
    monkeypatch.setattr(pipeline, "_single_symbol_currents", _zero_currents)

    cfg = _minimal_mosk_cfg()
    cfg["pipeline"].update(
        {
            "sequence_length": 1,
            "symbol_period_s": 0.3,
            "rho_signal_ctrl_measured": 0.11,
            "rho_cc_measured": 0.22,
            "rho_signal_ctrl_used": 0.7,
            "rho_between_channels_after_ctrl_used": 0.8,
            "rho_signal_ctrl_source": "configured_fallback",
            "rho_between_channels_after_ctrl_source": "configured_fallback",
            "rho_signal_ctrl_fallback_reason": "measured_below_floor",
            "rho_between_channels_after_ctrl_fallback_reason": "measured_nonfinite",
            "rho_signal_ctrl_fallback_applied": True,
            "rho_between_channels_after_ctrl_fallback_applied": True,
        }
    )
    cfg["sim"]["dt_s"] = 0.1
    cfg["detection"] = {"decision_window_policy": "full_ts", "min_decision_samples": 2}

    result = pipeline.run_sequence(cfg)

    assert result["rho_signal_ctrl_measured"] == pytest.approx(0.11)
    assert result["rho_cc_measured"] == pytest.approx(0.22)
    assert result["rho_between_channels_after_ctrl_measured"] == pytest.approx(0.22)
    assert result["rho_signal_ctrl_used"] == pytest.approx(0.7)
    assert result["rho_between_channels_after_ctrl_used"] == pytest.approx(0.8)
    assert result["rho_signal_ctrl_fallback_reason"] == "measured_below_floor"
    assert result["rho_between_channels_after_ctrl_fallback_reason"] == "measured_nonfinite"
    assert result["rho_signal_ctrl_fallback_applied"] is True
    assert result["rho_between_channels_after_ctrl_fallback_applied"] is True


def test_run_sequence_frozen_noise_keeps_post_ctrl_used_metadata_consistent(monkeypatch) -> None:
    def _fake_noise_sigma(_cfg, _window_s, components_out=None):
        if components_out is not None:
            components_out.update(
                {
                    "sigma_diff_charge": 1.0,
                    "rho_signal_ctrl": 0.9,
                    "rho_post_ctrl": 0.5,
                }
            )
        return 1.0, 1.0

    def _zero_currents(*_args, **_kwargs):
        samples = np.zeros(3, dtype=float)
        return samples, samples, samples, 1.0, {}

    monkeypatch.setattr(pipeline, "calculate_proper_noise_sigma", _fake_noise_sigma)
    monkeypatch.setattr(pipeline, "_single_symbol_currents", _zero_currents)

    cfg = _minimal_mosk_cfg()
    cfg["pipeline"].update(
        {
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 4,
            "_tx_symbols_override": [0, 1, 2, 3],
            "symbol_period_s": 0.3,
            "rho_between_channels_after_ctrl_used": 0.5,
            "_frozen_noise": {
                "detection_window_s": 0.3,
                "sigma_da": 1.0,
                "sigma_sero": 1.0,
                "sigma_diff": 1.0,
                "sigma_diff_mosk": 1.0,
                "rho_for_diff": 0.42,
                "rho_cc": 0.42,
                "noise_components": {
                    "sigma_diff_charge": 1.0,
                    "rho_signal_ctrl": 0.9,
                    "rho_post_ctrl": 0.5,
                },
            },
        }
    )
    cfg["sim"]["dt_s"] = 0.1
    cfg["detection"] = {"decision_window_policy": "full_ts", "min_decision_samples": 2}

    result = pipeline.run_sequence(cfg)

    assert result["rho_cc_used"] == pytest.approx(0.42)
    assert result["rho_between_channels_after_ctrl_used"] == pytest.approx(0.42)
    assert result["rho_post_ctrl"] == pytest.approx(0.42)
    expected_classes = {"DA_0", "DA_1", "SERO_0", "SERO_1"}
    assert set(result["hybrid_identity_stats_raw_by_class"]) == expected_classes
    assert set(result["hybrid_amplitude_stats_raw_by_class"]) == expected_classes
    assert all(
        len(result["hybrid_identity_stats_raw_by_class"][key]) == 1
        for key in expected_classes
    )
    assert all(
        len(result["hybrid_amplitude_stats_raw_by_class"][key]) == 1
        for key in expected_classes
    )
    assert (
        result["hybrid_amplitude_stats_conditioning"]
        == "true_identity_axis_unconditional"
    )


def test_run_sequence_injects_one_continuous_noise_charge_with_ctrl_gain(monkeypatch) -> None:
    generator_calls = []
    symbol_calls = []

    def _fake_noise_sigma(_cfg, _window_s, components_out=None):
        if components_out is not None:
            components_out.update(
                {
                    "sigma_diff_charge": 1.0,
                    "sigma_mosk_stat_charge": 1.0,
                    "rho_pre_ctrl": 0.2,
                    "rho_pre_ctrl_total_covariance": 0.2,
                    "rho_signal_ctrl": 0.2,
                    "rho_post_ctrl": 0.5,
                    "rho_post_ctrl_total_covariance": 0.5,
                }
            )
        return 1.0, 1.0

    def _fake_sequence_noise(*_args, **kwargs):
        generator_calls.append(kwargs)
        total = np.tile(np.asarray([[2.0, 3.0, 5.0]]), (kwargs["n_symbols"], 1))
        components = {
            "thermal": total.copy(),
            "flicker": np.zeros_like(total),
            "drift": np.zeros_like(total),
        }
        return type(
            "NoiseCharges",
            (),
            {"total_charges_C": total, "component_charges_C": components},
        )()

    def _zero_currents(*args, **kwargs):
        symbol_calls.append((args, kwargs))
        samples = np.zeros(2, dtype=float)
        return samples, samples, samples, 1.0, None

    monkeypatch.setattr(pipeline, "calculate_proper_noise_sigma", _fake_noise_sigma)
    monkeypatch.setattr(
        pipeline, "generate_sequence_noise_charges", _fake_sequence_noise
    )
    monkeypatch.setattr(pipeline, "_single_symbol_currents", _zero_currents)

    cfg = {
        "pipeline": {
            "modulation": "CSK",
            "sequence_length": 2,
            "symbol_period_s": 1.0,
            "random_seed": 7,
            "_tx_symbols_override": [1, 0],
            "use_control_channel": True,
            "ctrl_reference_gain": 0.5,
            "csk_levels": 2,
            "csk_target_channel": "DA",
            "csk_dual_channel": False,
            "csk_thresholds_da": [],
            "Nm_per_symbol": 1,
        },
        "sim": {"dt_s": 0.5, "temperature_K": 310.0},
        "detection": {
            "decision_window_policy": "full_ts",
            "decision_window_anchor": "tail",
            "min_decision_samples": 2,
        },
        "oect": {
            "R_ch_Ohm": 500.0,
            "gm_S": 0.005,
            "C_tot_F": 5e-8,
            "V_g_bias_V": -0.2,
            "I_dc_A": 1e-4,
        },
        "noise": {
            "sample_rate_Hz": 100.0,
            "low_frequency_cutoff_Hz": 1e-3,
            "detection_bandwidth_Hz": 50.0,
            "alpha_H": 1e-3,
            "N_c": 4.5e11,
            "K_d_Hz": 1e-16,
            "rho_corr": 0.2,
            "rho_correlated": 0.2,
        },
        "neurotransmitters": {
            "DA": {"q_eff_e": 1.0, "lambda": 1.0},
            "SERO": {"q_eff_e": 1.0, "lambda": 1.0},
        },
        "disable_progress": True,
    }

    result = pipeline.run_sequence(cfg)

    assert len(generator_calls) == 1
    assert result["symbols_tx"] == [1, 0]
    assert result["tx_symbols_overridden"] is True
    assert result["tx_symbols_source"] == "pipeline._tx_symbols_override"
    assert all(call[1]["include_electrical_noise"] is False for call in symbol_calls)
    assert all(call[0][3] is not call[1]["binding_rng"] for call in symbol_calls)
    assert [point["q_da"] for point in result["constellation_points"]] == pytest.approx([-0.5, -0.5])
    assert [point["q_sero"] for point in result["constellation_points"]] == pytest.approx([0.5, 0.5])
    assert result["ctrl_reference_gain"] == pytest.approx(0.5)
    assert result["electrical_noise_window_anchor"] == "tail"


@pytest.mark.parametrize(
    "override, match",
    [
        ([0], "length"),
        ([0, 2], "outside"),
        ([0, 0.5], "integer"),
        ([[0, 1]], "one-dimensional"),
    ],
)
def test_tx_symbols_override_rejects_invalid_sequences(override, match: str) -> None:
    pipeline_cfg = {"_tx_symbols_override": override}

    with pytest.raises(ValueError, match=match):
        pipeline._resolve_tx_symbols_override(
            pipeline_cfg,
            sequence_length=2,
            alphabet_size=2,
        )


def test_transport_prefers_nested_pipeline_burst_shape() -> None:
    cfg = {"burst_shape": "rect", "pipeline": {"burst_shape": "gamma"}}

    assert transport._resolve_burst_shape(cfg) == "gamma"


def test_gamma_integration_failure_is_not_replaced_by_a_fallback(monkeypatch) -> None:
    def _raise_quad(*_args, **_kwargs):
        raise RuntimeError("quadrature failed")

    transport._clear_gamma_release_cache()
    monkeypatch.setattr(transport, "_gamma_release_integrals", _raise_quad)
    cfg = {
        "alpha": 0.2,
        "clearance_rate": 0.0,
        "T_release_ms": 1.0,
        "gamma_shape_k": 2.0,
        "gamma_scale_theta": 0.001,
        "pipeline": {"burst_shape": "gamma"},
        "neurotransmitters": {
            "DA": {
                "D_m2_s": 6e-10,
                "lambda": 1.6,
            }
        },
    }

    with pytest.raises(RuntimeError, match="quadrature failed"):
        transport.finite_burst_concentration(
            100.0,
            1e-6,
            np.array([0.0, 1e-4, 2e-4], dtype=float),
            cfg,
            "DA",
        )


def test_csk_leakage_fraction_is_bounded_at_runtime() -> None:
    valid = pipeline._csk_dual_channel_Q(
        q_da=1.0,
        q_sero=0.2,
        sigma_da=1.0,
        sigma_sero=1.0,
        rho_cc=0.1,
        combiner="leakage",
        leakage_frac=1.0,
        target="DA",
    )
    assert np.isfinite(valid)

    with pytest.raises(ValueError, match="csk_leakage_frac"):
        pipeline._csk_dual_channel_Q(
            q_da=1.0,
            q_sero=0.2,
            sigma_da=1.0,
            sigma_sero=1.0,
            rho_cc=0.1,
            combiner="leakage",
            leakage_frac=1.01,
            target="DA",
        )


def test_csk_zscore_uses_the_declared_correlation_without_cutoff_or_shrinkage() -> None:
    cfg = {"pipeline": {"_noise_sample_size": 1}}
    statistic = pipeline._csk_dual_channel_Q(
        q_da=2.0,
        q_sero=4.0,
        sigma_da=2.0,
        sigma_sero=4.0,
        rho_cc=0.05,
        combiner="zscore",
        target="DA",
        cfg=cfg,
    )

    assert statistic == pytest.approx(1.0 - 0.05)


def test_run_sequence_does_not_mark_single_sample_detection_window_correct(monkeypatch) -> None:
    def _fake_noise_sigma(_cfg, _window_s, components_out=None):
        if components_out is not None:
            components_out["sigma_diff_charge"] = 1.0
        return 1.0, 1.0

    def _single_sample_currents(*_args, **_kwargs):
        sample = np.array([0.0], dtype=float)
        return sample, sample, sample, 1.0, {}

    monkeypatch.setattr(pipeline, "calculate_proper_noise_sigma", _fake_noise_sigma)
    monkeypatch.setattr(pipeline, "_single_symbol_currents", _single_sample_currents)

    try:
        result = pipeline.run_sequence(_minimal_mosk_cfg())
    except (ValueError, RuntimeError):
        return

    assert not (
        result.get("errors") == 0
        and result.get("SER") == pytest.approx(0.0)
        and result.get("symbols_rx") == result.get("symbols_tx")
    )


def test_resolve_decision_window_rejects_min_samples_larger_than_symbol() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 1.0},
        "sim": {"dt_s": 0.25},
        "detection": {"decision_window_policy": "full_ts", "min_decision_samples": 5},
    }

    with pytest.raises(ValueError, match="min_decision_samples"):
        pipeline._resolve_decision_window(cfg, Ts=1.0, dt=0.25)

    assert cfg["detection"].get("decision_window_s") is None


def test_fixed_decision_window_rejects_off_grid_request() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 1.0},
        "sim": {"dt_s": 0.1},
        "detection": {
            "decision_window_policy": "fixed",
            "decision_window_s": 0.75,
            "min_decision_samples": 1,
        },
    }

    with pytest.raises(ValueError, match="decision_window_s"):
        pipeline._resolve_decision_window(cfg, Ts=1.0, dt=0.2)


def test_fixed_decision_window_rejects_longer_than_symbol_period() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 1.0},
        "sim": {"dt_s": 0.2},
        "detection": {
            "decision_window_policy": "fixed",
            "decision_window_s": 1.2,
            "min_decision_samples": 1,
        },
    }

    with pytest.raises(ValueError, match="symbol_period_s"):
        pipeline._resolve_decision_window(cfg, Ts=1.0, dt=0.2)


def test_fixed_decision_window_accepts_exact_grid_request() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 1.0},
        "sim": {"dt_s": 0.2},
        "detection": {
            "decision_window_policy": "fixed",
            "decision_window_s": 0.8,
            "min_decision_samples": 1,
        },
    }

    window = pipeline._resolve_decision_window(cfg, Ts=1.0, dt=0.2)

    assert window == pytest.approx(0.8)
    assert cfg["detection"]["decision_window_samples"] == 4


def test_fraction_decision_window_ignores_legacy_long_fixed_window() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 1.0},
        "sim": {"dt_s": 0.1},
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.8,
            "decision_window_s": 1000.0,
            "min_decision_samples": 1,
        },
    }

    window = pipeline._resolve_decision_window(cfg, Ts=1.0, dt=0.1)

    assert window == pytest.approx(0.8)
    assert cfg["detection"]["decision_window_s"] == pytest.approx(0.8)


def test_sampling_budget_rejects_noninteger_symbol_grid() -> None:
    cfg = {
        "pipeline": {
            "symbol_period_s": 1.05,
            "sequence_length": 1,
        },
        "sim": {"dt_s": 0.3},
    }

    with pytest.raises(ValueError, match="integer multiple"):
        pipeline._validate_sampling_budget(cfg)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_samples_per_symbol", 10.5),
        ("max_total_sequence_samples", "10.5"),
        ("sequence_length", 1.5),
    ],
)
def test_sampling_budget_rejects_fractional_integer_budgets(key: str, value: object) -> None:
    cfg = {
        "pipeline": {
            "symbol_period_s": 1.0,
            "sequence_length": 1,
        },
        "sim": {"dt_s": 0.5},
    }
    cfg["pipeline"][key] = value

    with pytest.raises(ValueError, match=key):
        pipeline._validate_sampling_budget(cfg)


@pytest.mark.parametrize("value", [2.5, "2.5", 0, -1, float("inf")])
def test_sampling_budget_rejects_invalid_explicit_isi_memory(value: object) -> None:
    cfg = {
        "pipeline": {
            "symbol_period_s": 1.0,
            "sequence_length": 1,
            "distance_um": 45.0,
            "enable_isi": True,
            "isi_memory_symbols": value,
            "max_isi_work_samples_per_symbol": 100,
        },
        "sim": {"dt_s": 0.5},
        "detection": {"decision_window_policy": "full_ts"},
    }

    with pytest.raises(ValueError, match="isi_memory_symbols"):
        pipeline._validate_sampling_budget(cfg)


def test_single_symbol_currents_rejects_fractional_nm_budget(monkeypatch) -> None:
    def _zero_concentration(_Nm, _r, t_vec, _cfg, _nt):
        return np.zeros_like(t_vec, dtype=float)

    def _zero_binding(conc, *_args, **_kwargs):
        zeros = np.zeros_like(conc, dtype=np.int32)
        return zeros, zeros.astype(float), zeros.astype(float)

    def _zero_oect(bound_sites, *_args, **_kwargs):
        zeros = np.zeros(bound_sites.shape[1], dtype=float)
        return {"DA": zeros, "SERO": zeros, "CTRL": zeros}

    monkeypatch.setattr(pipeline, "finite_burst_concentration", _zero_concentration)
    monkeypatch.setattr(pipeline, "bernoulli_binding", _zero_binding)
    monkeypatch.setattr(pipeline, "oect_trio", _zero_oect)

    cfg = {
        "pipeline": {
            "modulation": "MoSK",
            "sequence_length": 1,
            "symbol_period_s": 1.0,
            "distance_um": 10.0,
            "Nm_per_symbol": 10.5,
            "enable_molecular_noise": False,
            "enable_isi": False,
        },
        "sim": {"dt_s": 1.0},
        "noise": {},
    }

    with pytest.raises(ValueError, match="Nm_per_symbol"):
        pipeline._single_symbol_currents(0, [], cfg, np.random.default_rng(1))


def test_nm_budget_allows_zero_only_for_noise_only() -> None:
    cfg = {"pipeline": {"Nm_per_symbol": 0}}

    with pytest.raises(ValueError, match="positive integer"):
        pipeline._resolve_nm_per_symbol(cfg)

    cfg_noise = {"pipeline": {"Nm_per_symbol": 0, "_noise_only_run": True}}

    assert pipeline._resolve_nm_per_symbol(cfg_noise) == 0


def test_noise_only_nm_budget_still_rejects_fractional_values() -> None:
    cfg = {"pipeline": {"Nm_per_symbol": 1e-6, "_noise_only_run": True}}

    with pytest.raises(ValueError, match="must be an integer"):
        pipeline._resolve_nm_per_symbol(cfg)


def test_single_symbol_currents_accepts_zero_nm_for_noise_only(monkeypatch) -> None:
    def _zero_binding(conc, *_args, **_kwargs):
        zeros = np.zeros_like(conc, dtype=np.int32)
        return zeros, zeros.astype(float), zeros.astype(float)

    def _zero_oect(bound_sites, *_args, **_kwargs):
        zeros = np.zeros(bound_sites.shape[1], dtype=float)
        return {"DA": zeros, "SERO": zeros, "CTRL": zeros}

    monkeypatch.setattr(pipeline, "bernoulli_binding", _zero_binding)
    monkeypatch.setattr(pipeline, "oect_trio", _zero_oect)

    cfg = {
        "pipeline": {
            "modulation": "CSK",
            "sequence_length": 1,
            "symbol_period_s": 1.0,
            "distance_um": 10.0,
            "Nm_per_symbol": 0,
            "_noise_only_run": True,
            "enable_molecular_noise": False,
            "enable_isi": False,
            "channel_profile": "tri",
        },
        "sim": {"dt_s": 1.0},
        "noise": {},
    }

    ig, ia, ic, nm_actual, _ = pipeline._single_symbol_currents(0, [], cfg, np.random.default_rng(1))

    assert nm_actual == 0.0
    np.testing.assert_array_equal(ig, np.zeros(1))
    np.testing.assert_array_equal(ia, np.zeros(1))
    np.testing.assert_array_equal(ic, np.zeros(1))


def test_single_symbol_currents_declares_reset_and_carried_binding_states(monkeypatch) -> None:
    initial_states: list[tuple[str, float | None]] = []

    def _zero_concentration(_Nm, _r, t_vec, _cfg, _nt):
        return np.zeros_like(t_vec, dtype=float)

    def _capture_binding(conc, nt, *_args, initial_bound=None, **_kwargs):
        initial_states.append((nt, initial_bound))
        fill = 0 if initial_bound is None else int(initial_bound)
        bound = np.full_like(conc, fill, dtype=np.int64)
        return bound, bound.astype(float), np.zeros_like(conc, dtype=float)

    def _zero_oect(bound_sites, *_args, **_kwargs):
        zeros = np.zeros(bound_sites.shape[1], dtype=float)
        return {"DA": zeros, "SERO": zeros, "CTRL": zeros}

    monkeypatch.setattr(pipeline, "finite_burst_concentration", _zero_concentration)
    monkeypatch.setattr(pipeline, "bernoulli_binding", _capture_binding)
    monkeypatch.setattr(pipeline, "oect_trio", _zero_oect)

    cfg = {
        "pipeline": {
            "modulation": "MoSK",
            "sequence_length": 1,
            "symbol_period_s": 1.0,
            "distance_um": 10.0,
            "Nm_per_symbol": 10,
            "enable_molecular_noise": False,
            "enable_isi": False,
            "channel_profile": "tri",
        },
        "sim": {"dt_s": 1.0},
        "binding": {"N_sites_da": 100, "N_sites_sero": 100},
        "noise": {},
    }

    pipeline._single_symbol_currents(0, [], cfg, np.random.default_rng(1))
    assert initial_states == [("DA", 0.0), ("SERO", 0.0), ("CTRL", 0.0)]

    initial_states.clear()
    carried = {"DA": 7.0, "SERO": 5.0, "CTRL": 0.0}
    pipeline._single_symbol_currents(
        0,
        [],
        cfg,
        np.random.default_rng(1),
        binding_state=carried,
    )
    assert initial_states == [("DA", 7.0), ("SERO", 5.0), ("CTRL", 0.0)]


def test_sampling_budget_resolves_auto_isi_memory_before_budget(monkeypatch) -> None:
    def _fake_tail_threshold_memory(*_args, **_kwargs) -> int:
        return 6

    monkeypatch.setattr(pipeline, "tail_threshold_isi_memory_symbols", _fake_tail_threshold_memory)
    cfg = {
        "pipeline": {
            "symbol_period_s": 10.0,
            "sequence_length": 1,
            "distance_um": 45.0,
            "enable_isi": True,
            "isi_memory": 1,
            "max_isi_work_samples_per_symbol": 49,
        },
        "sim": {"dt_s": 1.0},
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
        "analysis": {"isi_tail_eps": 1e-3},
    }

    with pytest.raises(ValueError, match="ISI sampling budget exceeded"):
        pipeline._validate_sampling_budget(cfg)

    assert cfg["pipeline"]["isi_memory_tail_start_k"] == 6
    assert cfg["pipeline"]["isi_memory_symbols"] == 5


def test_auto_isi_memory_recomputes_when_resolved_inputs_change(monkeypatch) -> None:
    calls: list[tuple[float, float, float]] = []

    def _fake_tail_threshold_memory(_cfg, distance_um, Ts, W, **_kwargs) -> int:
        calls.append((float(distance_um), float(Ts), float(W)))
        return 6 if len(calls) == 1 else 8

    monkeypatch.setattr(pipeline, "tail_threshold_isi_memory_symbols", _fake_tail_threshold_memory)
    cfg = {
        "pipeline": {
            "symbol_period_s": 10.0,
            "sequence_length": 1,
            "distance_um": 45.0,
            "enable_isi": True,
            "max_isi_work_samples_per_symbol": 1_000,
        },
        "sim": {"dt_s": 1.0},
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
    }

    pipeline._validate_sampling_budget(cfg)
    assert cfg["pipeline"]["isi_memory_symbols"] == 5
    assert len(calls) == 1

    pipeline._validate_sampling_budget(cfg)
    assert len(calls) == 1

    cfg["pipeline"]["symbol_period_s"] = 12.0
    pipeline._validate_sampling_budget(cfg)

    assert len(calls) == 2
    assert cfg["pipeline"]["isi_memory_symbols"] == 7
    assert cfg["pipeline"]["isi_memory_tail_start_k"] == 8


def test_explicit_isi_memory_after_auto_resolution_is_preserved(monkeypatch) -> None:
    calls: list[int] = []

    def _fake_tail_threshold_memory(*_args, **_kwargs) -> int:
        calls.append(1)
        return 6

    monkeypatch.setattr(pipeline, "tail_threshold_isi_memory_symbols", _fake_tail_threshold_memory)
    cfg = {
        "pipeline": {
            "symbol_period_s": 10.0,
            "sequence_length": 1,
            "distance_um": 45.0,
            "enable_isi": True,
            "max_isi_work_samples_per_symbol": 1_000,
        },
        "sim": {"dt_s": 1.0},
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
    }

    pipeline._validate_sampling_budget(cfg)
    assert cfg["pipeline"]["isi_memory_symbols"] == 5

    cfg["pipeline"]["isi_memory_symbols"] = 2
    cfg["pipeline"]["symbol_period_s"] = 12.0
    pipeline._validate_sampling_budget(cfg)

    assert cfg["pipeline"]["isi_memory_symbols"] == 2
    assert "_isi_memory_auto_signature" not in cfg["pipeline"]
    assert "_isi_memory_auto_value" not in cfg["pipeline"]
    assert len(calls) == 1


def test_auto_isi_memory_signature_tracks_legacy_channel_distances(monkeypatch) -> None:
    calls: list[int] = []

    def _fake_tail_threshold_memory(*_args, **_kwargs) -> int:
        calls.append(1)
        return 6 if len(calls) == 1 else 8

    monkeypatch.setattr(pipeline, "tail_threshold_isi_memory_symbols", _fake_tail_threshold_memory)
    cfg = {
        "channel_distances": {"DA": 45.0, "SERO": 45.0, "CTRL": 45.0},
        "pipeline": {
            "modulation": "Hybrid",
            "channel_profile": "tri",
            "symbol_period_s": 10.0,
            "sequence_length": 1,
            "distance_um": 45.0,
            "enable_isi": True,
            "max_isi_work_samples_per_symbol": 1_000,
        },
        "sim": {"dt_s": 1.0},
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
    }

    pipeline._validate_sampling_budget(cfg)
    assert cfg["pipeline"]["isi_memory_symbols"] == 5

    cfg["channel_distances"]["SERO"] = 60.0
    pipeline._validate_sampling_budget(cfg)

    assert len(calls) == 2
    assert cfg["pipeline"]["isi_memory_symbols"] == 7


def test_resolve_decision_window_returns_grid_aligned_window() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 1.0},
        "sim": {"dt_s": 0.2},
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.65,
            "min_decision_samples": 2,
        },
    }

    window = pipeline._resolve_decision_window(cfg, Ts=1.0, dt=0.2)

    assert window == pytest.approx(0.6)
    assert cfg["detection"]["decision_window_s"] == pytest.approx(window)
    assert round(window / 0.2) == pytest.approx(window / 0.2)
    assert 0.0 < window <= 1.0
