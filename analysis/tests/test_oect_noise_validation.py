"""Tests for the shipped OECT electrical-noise validation renderer."""

from __future__ import annotations

import numpy as np
import pytest

from analysis.rebuilds.rebuild_oect_figs import (
    _build_noise_figure_model,
    _charge_noise_summary,
    _generate_record,
    _theoretical_current_psds,
)
from src.constants import BOLTZMANN
from src.mc_receiver.oect import (
    _cholesky_matrix,
    _resolve_detection_bandwidth_hz,
    _resolve_equicorrelated_rho,
    default_params,
    oect_current,
    oect_current_batch,
    oect_impulse_response,
    oect_trio,
)
from src.mc_receiver.noise import (
    analytical_charge_covariances,
    one_sided_component_psd,
)


def test_cholesky_matrix_accepts_valid_equicorrelation() -> None:
    matrix = _cholesky_matrix(0.9)

    assert matrix.shape == (3, 3)
    assert np.all(np.isfinite(matrix))


@pytest.mark.parametrize("rho", [1.0, -0.5, float("nan"), float("inf")])
def test_cholesky_matrix_rejects_non_psd_equicorrelation(rho: float) -> None:
    with pytest.raises(ValueError):
        _cholesky_matrix(rho)


def test_oect_rho_corr_alias_is_used_when_rho_correlated_is_absent() -> None:
    assert _resolve_equicorrelated_rho({"rho_corr": 0.25}) == pytest.approx(0.25)


def test_oect_rho_alias_divergence_is_rejected() -> None:
    with pytest.raises(ValueError, match="rho_corr.*rho_correlated"):
        _resolve_equicorrelated_rho({"rho_corr": 0.25, "rho_correlated": 0.35})


def test_oect_detection_bandwidth_prefers_nested_noise_override() -> None:
    cfg = {
        "detection_bandwidth_Hz": 1_000.0,
        "noise": {"detection_bandwidth_Hz": 25.0},
    }

    assert _resolve_detection_bandwidth_hz(cfg) == pytest.approx(25.0)


def test_oect_detection_bandwidth_allows_analog_bandwidth_above_nyquist() -> None:
    cfg = {
        "sim": {"dt_s": 0.01},
        "noise": {"detection_bandwidth_Hz": 100.0},
    }

    assert _resolve_detection_bandwidth_hz(cfg) == pytest.approx(100.0)


def test_oect_detection_bandwidth_accepts_nyquist_when_dt_is_known() -> None:
    cfg = {
        "sim": {"dt_s": 0.01},
        "noise": {"detection_bandwidth_Hz": 50.0},
    }

    assert _resolve_detection_bandwidth_hz(cfg) == pytest.approx(50.0)


def _direct_oect_cfg(*, deterministic: bool, bandwidth_hz: float) -> dict:
    return {
        "sim": {
            "dt_s": 0.01,
            "temperature_K": 310.0,
            "deterministic_mode": deterministic,
        },
        "noise": {
            "alpha_H": 1e-3,
            "N_c": 4e12,
            "K_d_Hz": 1e-8,
            "rho_correlated": 0.2,
            "detection_bandwidth_Hz": bandwidth_hz,
        },
        "oect": {
            "gm_S": 0.005,
            "C_tot_F": 5e-8,
            "R_ch_Ohm": 100.0,
            "V_g_bias_V": -0.2,
            "I_dc_A": 1e-6,
        },
        "neurotransmitters": {
            "DA": {"q_eff_e": -0.35},
            "SERO": {"q_eff_e": 0.35},
            "CTRL": {"q_eff_e": 0.0},
        },
    }


def _flat_oect_cfg(*, deterministic: bool, bandwidth_hz: float) -> dict:
    cfg = _direct_oect_cfg(deterministic=deterministic, bandwidth_hz=bandwidth_hz)
    oect_cfg = cfg.pop("oect")
    cfg.update(oect_cfg)
    return cfg


def test_oect_direct_deterministic_paths_allow_analog_bandwidth_above_nyquist() -> None:
    cfg = _direct_oect_cfg(deterministic=True, bandwidth_hz=100.0)

    trio = oect_trio(
        np.zeros((3, 8)),
        ("DA", "SERO", "CTRL"),
        cfg,
        np.random.default_rng(123),
    )
    current = oect_current(np.zeros(8), "DA", cfg)
    batch = oect_current_batch(np.zeros((2, 8)), "DA", cfg)

    assert set(trio) == {"DA", "SERO", "CTRL"}
    assert current["total"].shape == (8,)
    assert batch["total"].shape == (2, 8)


def test_oect_current_flat_config_zero_current_requires_mode() -> None:
    cfg = _flat_oect_cfg(deterministic=False, bandwidth_hz=10.0)
    cfg["I_dc_A"] = 0.0

    with pytest.raises(ValueError, match="current_mode"):
        oect_current(np.zeros(8), "DA", cfg, seed=123)
    with pytest.raises(ValueError, match="current_mode"):
        oect_current_batch(np.zeros((2, 8)), "DA", cfg, seed=123)


def test_oect_current_flat_config_zero_ablation_keeps_current_noise_zero() -> None:
    cfg = _flat_oect_cfg(deterministic=False, bandwidth_hz=10.0)
    cfg["I_dc_A"] = 0.0
    cfg["current_mode"] = "zero_current_ablation"

    current = oect_current(np.zeros(16), "DA", cfg, seed=123)
    batch = oect_current_batch(np.zeros((2, 16)), "DA", cfg, seed=123)

    assert np.allclose(current["flicker"], 0.0)
    assert np.allclose(current["drift"], 0.0)
    assert np.allclose(batch["flicker"], 0.0)
    assert np.allclose(batch["drift"], 0.0)


def test_oect_impulse_response_uses_safe_rc_tau_default_when_missing() -> None:
    cfg = {
        "oect": {
            "R_ch_Ohm": 100.0,
            "C_tot_F": 5e-8,
        }
    }

    response = oect_impulse_response(1e-6, 4, cfg)

    assert response.shape == (4,)
    assert np.all(np.isfinite(response))
    assert response[0] == pytest.approx(1.0 / (100.0 * 5e-8))
    assert np.all(response > 0.0)


@pytest.mark.parametrize("tau", [0.0, -1e-3, float("nan"), float("inf")])
def test_oect_impulse_response_rejects_invalid_tau(tau: float) -> None:
    with pytest.raises(ValueError, match="tau_OECT_s"):
        oect_impulse_response(1e-6, 4, {"oect": {"tau_OECT_s": tau}})


def test_oect_default_params_include_positive_tau() -> None:
    params = default_params()

    assert params["tau_OECT_s"] > 0.0


def _oect_noise_cfg() -> dict:
    return {
        "sim": {"dt_s": 0.5, "temperature_K": 300.0},
        "oect": {
            "gm_S": 0.005,
            "C_tot_F": 5e-8,
            "R_ch_Ohm": 100.0,
            "V_g_bias_V": -0.2,
            "I_dc_A": 1e-4,
        },
        "noise": {
            "sample_rate_Hz": 256.0,
            "low_frequency_cutoff_Hz": 0.02,
            "detection_bandwidth_Hz": 50.0,
            "alpha_H": 1e-3,
            "N_c": 4e12,
            "K_d_Hz": 1e-16,
            "correlation_matrices": {
                "thermal": np.eye(3).tolist(),
                "flicker": [
                    [1.0, 0.2, 0.5],
                    [0.2, 1.0, 0.1],
                    [0.5, 0.1, 1.0],
                ],
                "drift": [
                    [1.0, 0.1, 0.3],
                    [0.1, 1.0, 0.2],
                    [0.3, 0.2, 1.0],
                ],
            },
        },
        "pipeline": {"symbol_period_s": 2.0, "ctrl_reference_gain": 0.8},
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.25,
        },
    }


def test_oect_noise_uses_independent_electrical_grid_and_fixed_cutoff() -> None:
    cfg = _oect_noise_cfg()
    model = _build_noise_figure_model(cfg)

    assert cfg["sim"]["dt_s"] == pytest.approx(0.5)
    assert model.sample_rate_hz == pytest.approx(256.0)
    assert model.spec.low_frequency_cutoff_hz == pytest.approx(0.02)
    assert model.spec.bandwidth_hz == pytest.approx(50.0)
    assert model.decision_window_s == pytest.approx(0.5)
    assert model.spec.thermal_psd_A2_per_Hz[0] == pytest.approx(
        4.0 * BOLTZMANN * 300.0 / 100.0
    )
    for component, expected in cfg["noise"]["correlation_matrices"].items():
        np.testing.assert_allclose(model.correlations[component], expected)


def test_oect_noise_resolves_legacy_scalar_to_explicit_component_matrices() -> None:
    cfg = _oect_noise_cfg()
    del cfg["noise"]["correlation_matrices"]
    cfg["noise"]["rho_corr"] = 0.4
    cfg["noise"]["rho_correlated"] = 0.4

    model = _build_noise_figure_model(cfg)
    expected_colored = np.full((3, 3), 0.4)
    np.fill_diagonal(expected_colored, 1.0)

    assert set(model.correlations) == {"thermal", "flicker", "drift"}
    np.testing.assert_array_equal(model.correlations["thermal"], np.eye(3))
    np.testing.assert_allclose(model.correlations["flicker"], expected_colored)
    np.testing.assert_allclose(model.correlations["drift"], expected_colored)


def test_oect_noise_theoretical_reference_psd_uses_each_component_matrix() -> None:
    model = _build_noise_figure_model(_oect_noise_cfg())
    frequencies = np.asarray([0.01, 0.02, 1.0, 60.0])
    actual = _theoretical_current_psds(frequencies, model)
    components = one_sided_component_psd(frequencies, model.spec)

    expected_raw = np.zeros_like(frequencies)
    expected_referenced = np.zeros_like(frequencies)
    gain = model.ctrl_reference_gain
    for component, psd in components.items():
        expected_raw += psd[0]
        expected_referenced += (
            psd[0]
            + gain**2 * psd[2]
            - 2.0
            * gain
            * model.correlations[component][0, 2]
            * np.sqrt(psd[0] * psd[2])
        )

    np.testing.assert_allclose(actual["raw"], expected_raw)
    np.testing.assert_allclose(actual["referenced"], expected_referenced)
    assert actual["raw"][-1] == 0.0
    assert actual["referenced"][-1] == 0.0


def test_oect_noise_charge_summary_uses_exact_covariance_projection() -> None:
    model = _build_noise_figure_model(_oect_noise_cfg())
    summary = _charge_noise_summary(model)
    covariance = analytical_charge_covariances(
        model.spec,
        decision_window_s=model.decision_window_s,
        correlations=model.correlations,
    )["total"]
    projection = np.asarray([1.0, 0.0, -model.ctrl_reference_gain])

    assert summary["raw_variance_C2"] == pytest.approx(covariance[0, 0])
    assert summary["referenced_variance_C2"] == pytest.approx(
        projection @ covariance @ projection
    )
    assert summary["std_ratio"] == pytest.approx(
        np.sqrt(summary["referenced_variance_C2"] / summary["raw_variance_C2"])
    )


def test_oect_noise_generates_one_continuous_record_at_electrical_rate() -> None:
    cfg = _oect_noise_cfg()
    cfg["noise"]["figure_record_duration_s"] = 2.0
    model = _build_noise_figure_model(cfg)

    first = _generate_record(cfg, model, seed=812)
    second = _generate_record(cfg, model, seed=812)

    assert first.total_A.shape == (3, 512)
    assert first.duration_s == pytest.approx(2.0)
    assert first.sample_rate_hz == pytest.approx(256.0)
    np.testing.assert_array_equal(first.total_A, second.total_A)
    np.testing.assert_allclose(
        first.total_A,
        sum(first.components_A.values()),
        rtol=0.0,
        atol=0.0,
    )
