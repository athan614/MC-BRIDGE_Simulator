"""Tests for the electrical-noise components of the direct OECT current helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.constants import BOLTZMANN
from src.mc_receiver.oect import oect_current, oect_current_batch, oect_static_gain


def _cfg(*, bandwidth_hz: float, alpha_h: float = 0.0, k_d: float = 0.0) -> dict:
    return {
        "sim": {"dt_s": 0.01, "temperature_K": 310.0},
        "oect": {"gm_S": 0.005, "C_tot_F": 5e-8, "R_ch_Ohm": 500.0, "I_dc_A": 1.0e-4},
        "noise": {"alpha_H": alpha_h, "N_c": 4.5e11, "K_d_Hz": k_d, "detection_bandwidth_Hz": bandwidth_hz},
        "neurotransmitters": {"DA": {"q_eff_e": -0.35, "lambda": 1.6}},
    }


def _thermal_psd(cfg: dict) -> float:
    return 4.0 * BOLTZMANN * cfg["sim"]["temperature_K"] / cfg["oect"]["R_ch_Ohm"]


@pytest.mark.parametrize("bandwidth_hz", [50.0, 10.0, 400.0])
def test_oect_current_thermal_variance_is_psd_times_bandwidth(bandwidth_hz: float) -> None:
    cfg = _cfg(bandwidth_hz=bandwidth_hz)
    fs = 1.0 / cfg["sim"]["dt_s"]
    expected = _thermal_psd(cfg) * min(bandwidth_hz, fs / 2.0)

    # At 10 Hz, 200 000 samples hold about 40 000 independent values, so the
    # variance has a 0.7 % standard error and the 5 % tolerance does not depend
    # on the particular random stream of a numpy version.
    single = oect_current(np.zeros(200_000), "DA", cfg, seed=11)["thermal"]
    batch = oect_current_batch(np.zeros((4, 200_000)), "DA", cfg, seed=12)["thermal"]

    np.testing.assert_allclose(np.var(single), expected, rtol=0.05, atol=0.0)
    np.testing.assert_allclose(np.var(batch, axis=1), expected, rtol=0.05, atol=0.0)


def test_oect_current_thermal_noise_has_no_power_above_the_bandwidth() -> None:
    cfg = _cfg(bandwidth_hz=10.0)
    n = 4_000
    freqs = np.fft.rfftfreq(n, cfg["sim"]["dt_s"])

    single = oect_current(np.zeros(n), "DA", cfg, seed=3)["thermal"]
    batch = oect_current_batch(np.zeros((2, n)), "DA", cfg, seed=4)["thermal"]

    for series in (single, *batch):
        power = np.abs(np.fft.rfft(series)) ** 2
        assert np.max(power[freqs > 10.0]) <= 1e-20 * np.max(power)
        assert np.mean(series) == pytest.approx(0.0, abs=1e-12 * np.std(series))


def test_oect_current_signal_is_unchanged_by_noise_components() -> None:
    cfg = _cfg(bandwidth_hz=50.0, alpha_h=1e-3, k_d=1e-16)
    bound = np.linspace(0.0, 1.0e6, 500)

    current = oect_current(bound, "DA", cfg, seed=5)
    batch = oect_current_batch(np.vstack([bound, bound]), "DA", cfg, seed=5)

    expected = oect_static_gain(bound, "DA", cfg)
    np.testing.assert_allclose(current["signal"], expected, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(batch["signal"][0], expected, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        current["total"],
        current["signal"] + current["thermal"] + current["flicker"] + current["drift"],
        rtol=1e-12,
        atol=0.0,
    )
