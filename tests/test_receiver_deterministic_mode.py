"""Tests for deterministic receiver behavior and physical edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from src.constants import calculate_damkohler_number, get_nt_params
from src.mc_receiver.binding import bernoulli_binding, calculate_effective_on_rate, calculate_equilibrium_metrics
from src.mc_receiver.oect import calculate_noise_metrics, calculate_noise_metrics_batch, oect_trio


def _receiver_cfg(*, deterministic: bool, nested: bool = True) -> dict:
    cfg = {
        "N_apt": 1000,
        "sim": {
            "dt_s": 0.01,
            "temperature_K": 310.0,
        },
        "oect": {
            "gm_S": 0.005,
            "C_tot_F": 5e-8,
            "R_ch_Ohm": 100.0,
            "V_g_bias_V": -0.2,
            "I_dc_A": 1e-6,
        },
        "noise": {
            "alpha_H": 1e-3,
            "N_c": 4e12,
            "K_d_Hz": 1e-8,
            "rho_correlated": 0.2,
        },
        "neurotransmitters": {
            "DA": {
                "D_m2_s": 6e-10,
                "lambda": 1.6,
                "k_on_M_s": 1e5,
                "k_off_s": 0.5,
                "q_eff_e": -1.0,
            },
            "SERO": {
                "D_m2_s": 5e-10,
                "lambda": 1.6,
                "k_on_M_s": 5e4,
                "k_off_s": 1.0,
                "q_eff_e": 1.0,
            },
            "CTRL": {
                "D_m2_s": 5e-10,
                "lambda": 1.6,
                "k_on_M_s": 0.0,
                "k_off_s": 0.0,
                "q_eff_e": 0.0,
            },
        },
    }
    if nested:
        cfg["sim"]["deterministic_mode"] = deterministic
    else:
        cfg["deterministic_mode"] = deterministic
    return cfg


def test_nested_sim_deterministic_mode_controls_binding() -> None:
    cfg = _receiver_cfg(deterministic=True)
    concentration = np.linspace(0.0, 2e-9, 16)

    first = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(1))[0]
    second = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(2))[0]

    np.testing.assert_array_equal(first, second)


def test_deterministic_binding_preserves_fractional_mean_occupancy() -> None:
    cfg = _receiver_cfg(deterministic=True)
    concentration = np.full(16, 2e-9)

    bound, current, ac = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(1))

    assert bound.dtype.kind == "f"
    assert np.any((bound > 0.0) & (bound < 1.0))
    assert np.any(current != 0.0)
    np.testing.assert_allclose(ac, 0.0)


def test_nested_sim_deterministic_mode_accepts_numeric_string_dt() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["sim"]["dt_s"] = "0.01"
    concentration = np.linspace(0.0, 2e-9, 16)

    first = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(1))[0]
    second = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(2))[0]

    np.testing.assert_array_equal(first, second)


def test_root_deterministic_mode_fallback_still_controls_binding() -> None:
    cfg = _receiver_cfg(deterministic=True, nested=False)
    concentration = np.linspace(0.0, 2e-9, 16)

    first = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(1))[0]
    second = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(2))[0]

    np.testing.assert_array_equal(first, second)


def test_binding_generic_site_count_overrides_legacy_n_apt() -> None:
    cfg = _receiver_cfg(deterministic=False)
    cfg["binding"] = {"N_sites": 7}
    concentration = np.zeros(4)

    bound = bernoulli_binding(
        concentration,
        "DA",
        cfg,
        np.random.default_rng(1),
        initial_bound=999,
    )[0]

    assert int(bound[0]) == 7
    assert int(bound.max()) <= 7


def test_large_binding_site_count_uses_int64_without_overflow() -> None:
    cfg = _receiver_cfg(deterministic=False)
    cfg["binding"] = {"N_sites": 2**31 + 5}
    concentration = np.zeros(2)

    bound = bernoulli_binding(
        concentration,
        "DA",
        cfg,
        np.random.default_rng(1),
        initial_bound=2**31 + 4,
    )[0]

    assert bound.dtype == np.dtype(np.int64)
    assert int(bound[0]) == 2**31 + 4


def test_reversible_binding_rejects_zero_koff_without_irreversible_mode() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0
    concentration = np.linspace(0.0, 2e-9, 16)

    with pytest.raises(ValueError, match="irreversible_capture"):
        bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(1))


def test_explicit_irreversible_binding_starts_from_zero_and_is_monotone() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["binding"] = {"mode": "irreversible_capture", "N_sites": 100}
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0
    concentration = np.full(16, 2e-9)

    bound = bernoulli_binding(concentration, "DA", cfg, np.random.default_rng(1))[0]

    assert int(bound[0]) == 0
    assert np.all(np.diff(bound) >= 0)


def test_irreversible_zero_concentration_damkohler_returns_infinite_relaxation() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0

    damkohler = calculate_damkohler_number(cfg, "DA", 0.0)

    assert damkohler == float("inf")


@pytest.mark.parametrize("damkohler", [-1.0, -1.1, -0.1, float("nan"), float("inf")])
def test_effective_on_rate_rejects_negative_or_nonfinite_damkohler(damkohler: float) -> None:
    with pytest.raises(ValueError, match="damkohler"):
        calculate_effective_on_rate(1e5, damkohler)


def test_effective_on_rate_accepts_valid_nonnegative_damkohler() -> None:
    assert calculate_effective_on_rate(1e5, 0.0) == pytest.approx(1e5)
    assert calculate_effective_on_rate(1e5, 1.0) == pytest.approx(5e4)


@pytest.mark.parametrize("k_on", [-1.0, float("nan"), float("inf")])
def test_effective_on_rate_rejects_negative_or_nonfinite_k_on(k_on: float) -> None:
    with pytest.raises(ValueError, match="k_on"):
        calculate_effective_on_rate(k_on, 0.0)


def test_effective_on_rate_allows_zero_k_on_for_inactive_channels() -> None:
    assert calculate_effective_on_rate(0.0, 0.0) == pytest.approx(0.0)


def test_nested_sim_deterministic_mode_controls_oect_trio_components() -> None:
    cfg = _receiver_cfg(deterministic=True)
    bound_sites = np.full((3, 32), 10.0)

    currents, components = oect_trio(
        bound_sites,
        ("DA", "SERO", "CTRL"),
        cfg,
        np.random.default_rng(123),
        return_components=True,
    )

    for key in ("thermal", "flicker", "drift"):
        np.testing.assert_allclose(components[key], 0.0)
    np.testing.assert_allclose(currents["CTRL"], 0.0)


def test_oect_trio_deterministic_mode_skips_extreme_noise_psd_math() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["noise"].update(
        {
            "alpha_H": 1e308,
            "N_c": 1e-308,
            "K_d_Hz": 1e308,
        }
    )
    cfg["oect"]["I_dc_A"] = 1e200
    bound_sites = np.full((3, 16), 10.0)

    currents, components = oect_trio(
        bound_sites,
        ("DA", "SERO", "CTRL"),
        cfg,
        np.random.default_rng(123),
        return_components=True,
    )

    for key in ("thermal", "flicker", "drift"):
        np.testing.assert_allclose(components[key], 0.0)
    assert np.all(np.isfinite(currents["DA"]))


def test_zero_signal_zero_noise_metrics_report_undefined_snr() -> None:
    cfg = _receiver_cfg(deterministic=True)
    zeros = np.zeros(8, dtype=float)
    metrics = calculate_noise_metrics(
        {
            "signal": zeros,
            "thermal": zeros,
            "flicker": zeros,
            "drift": zeros,
            "total": zeros,
        },
        cfg,
    )

    assert np.isnan(metrics["snr_db"])


def test_zero_signal_zero_noise_batch_metrics_report_undefined_snr() -> None:
    cfg = _receiver_cfg(deterministic=True)
    zeros = np.zeros((2, 8), dtype=float)
    metrics = calculate_noise_metrics_batch(
        {
            "signal": zeros,
            "thermal": zeros,
            "flicker": zeros,
            "drift": zeros,
            "total": zeros,
        },
        cfg,
    )

    assert np.all(np.isnan(metrics["snr_db"]))


def test_negative_da_q_eff_equilibrium_std_current_is_nonnegative() -> None:
    cfg = _receiver_cfg(deterministic=True)

    metrics = calculate_equilibrium_metrics(1e-9, "DA", cfg)

    assert metrics["std_current"] >= 0.0
    assert np.isfinite(metrics["std_current"])


def test_q_eff_default_policy_divides_by_tortuosity_in_oect_trio() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["neurotransmitters"]["DA"]["q_eff_e"] = -0.35
    cfg["neurotransmitters"]["DA"]["lambda"] = 1.6
    bound_sites = np.array([[10.0], [0.0], [0.0]])

    _, components = oect_trio(
        bound_sites,
        ("DA", "SERO", "CTRL"),
        cfg,
        np.random.default_rng(123),
        return_components=True,
    )

    expected = (
        cfg["oect"]["gm_S"]
        * (-0.35 / 1.6)
        * 1.602176634e-19
        * 10.0
        / cfg["oect"]["C_tot_F"]
    )
    assert components["signal"][0, 0] == pytest.approx(expected)


def test_q_eff_lumped_policy_uses_configured_value_directly_in_oect_trio() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["transduction"] = {"q_eff_tortuosity_policy": "lumped"}
    cfg["neurotransmitters"]["DA"]["q_eff_e"] = -0.35
    cfg["neurotransmitters"]["DA"]["lambda"] = 1.6
    bound_sites = np.array([[10.0], [0.0], [0.0]])

    _, components = oect_trio(
        bound_sites,
        ("DA", "SERO", "CTRL"),
        cfg,
        np.random.default_rng(123),
        return_components=True,
    )

    expected = (
        cfg["oect"]["gm_S"]
        * -0.35
        * 1.602176634e-19
        * 10.0
        / cfg["oect"]["C_tot_F"]
    )
    assert components["signal"][0, 0] == pytest.approx(expected)


def test_get_nt_params_exposes_q_eff_policy_switch() -> None:
    cfg = _receiver_cfg(deterministic=True)
    cfg["neurotransmitters"]["DA"]["q_eff_e"] = -0.35
    cfg["neurotransmitters"]["DA"]["lambda"] = 1.6

    assert get_nt_params(cfg, "DA")["q_eff_e"] == pytest.approx(-0.35 / 1.6)

    cfg["transduction"] = {"q_eff_tortuosity_policy": "lumped"}
    assert get_nt_params(cfg, "DA")["q_eff_e"] == pytest.approx(-0.35)
