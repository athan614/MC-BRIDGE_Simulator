"""Tests for decision-window policy and anchor normalisation and window sample counts."""

from __future__ import annotations

import copy
import re

import numpy as np
import pytest

from src import pipeline
from src.mc_detection.algorithms import (
    _window_sample_count,
    detect_csk_binary,
    detect_csk_mary,
    detect_mosk,
    integrate_current,
)


def _sequence_cfg(modulation: str = "CSK") -> dict:
    return {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": "rect",
        "N_apt": 200_000_000,
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "D_m2_s": 4.9e-10, "lambda": 1.6, "q_eff_e": -0.35},
            "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "D_m2_s": 5.3e-10, "lambda": 1.6, "q_eff_e": 0.35},
            "CTRL": {"k_on_M_s": 0.0, "k_off_s": 0.0, "D_m2_s": 4.9e-10, "lambda": 1.6, "q_eff_e": 0.0},
        },
        "binding": {"mode": "reversible", "N_sites": 200_000_000},
        "oect": {"gm_S": 0.005, "C_tot_F": 5e-8, "R_ch_Ohm": 500.0, "I_dc_A": 1.0e-4, "V_g_bias_V": -0.2},
        "noise": {
            "sample_rate_Hz": 200.0,
            "low_frequency_cutoff_Hz": 1.0e-3,
            "rho_corr": 0.9,
            "rho_correlated": 0.9,
            "rho_signal_ctrl": 0.9,
            "alpha_H": 1.0e-3,
            "K_d_Hz": 1e-16,
            "N_c": 4.5e11,
            "detection_bandwidth_Hz": 50.0,
            "rho_between_channels_after_ctrl": 0.5,
        },
        "sim": {"dt_s": 0.05, "temperature_K": 310.0, "deterministic_mode": False},
        "detection": {
            "decision_window_policy": "fixed",
            "decision_window_s": 0.6,
            "decision_window_anchor": "offset",
            "decision_window_start_s": 0.4,
            "min_decision_samples": 4,
        },
        "pipeline": {
            "symbol_period_s": 2.0,
            "distance_um": 45.0,
            "Nm_per_symbol": 400_000,
            "sequence_length": 3,
            "random_seed": 2025,
            "modulation": modulation,
            "enable_isi": True,
            "isi_memory_symbols": 1,
            "csk_target_channel": "DA",
            "csk_levels": 4,
            "csk_level_scheme": "uniform",
            "csk_dual_channel": True,
            "csk_combiner": "zscore",
            "detector_mode": "zscore",
            "enable_molecular_noise": True,
            "binding_stateful": True,
            "use_control_channel": True,
            "csk_thresholds_da": [-1.0, -2.0, -3.0],
            "csk_thresholds_increasing": False,
            "_suppress_threshold_warnings": True,
        },
        "disable_progress": True,
    }


def _window_cfg(anchor, *, policy: str = "fixed", start_s: float | None = 0.4) -> dict:
    detection = {
        "decision_window_policy": policy,
        "decision_window_s": 0.6,
        "decision_window_fraction": 0.5,
        "decision_window_anchor": anchor,
        "min_decision_samples": 1,
    }
    if start_s is not None:
        detection["decision_window_start_s"] = start_s
    return {"pipeline": {"symbol_period_s": 2.0}, "sim": {"dt_s": 0.05}, "detection": detection}


@pytest.mark.parametrize("anchor", ["offset ", " Offset", " OFFSET "])
def test_offset_anchor_with_surrounding_space_is_normalised_and_written_back(anchor: str) -> None:
    cfg = _window_cfg(anchor)

    window = pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)

    assert window == pytest.approx(0.6)
    assert cfg["detection"]["decision_window_anchor"] == "offset"
    assert cfg["detection"]["decision_window_start_samples"] == 8
    assert cfg["detection"]["decision_window_start_s"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("anchor", "policy", "expected"),
    [
        ("start", "fixed", "start"),
        ("Tail", "fixed", "tail"),
        ("end", "fixed", "end"),
        (" tail ", "full_ts", "tail"),
        (None, "fixed", "start"),
        ("start", "fraction_of_ts", "tail"),
    ],
)
def test_supported_anchors_resolve_to_normalised_tokens(anchor, policy: str, expected: str) -> None:
    cfg = _window_cfg(anchor, policy=policy, start_s=None)

    pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)

    assert cfg["detection"]["decision_window_anchor"] == expected


@pytest.mark.parametrize("policy", ["fixed", "full_ts", "fraction_of_ts"])
@pytest.mark.parametrize("anchor", ["middle", "", "offset_start", 1])
def test_unknown_anchor_is_refused_with_the_allowed_values(anchor, policy: str) -> None:
    cfg = _window_cfg(anchor, policy=policy, start_s=None)

    with pytest.raises(ValueError, match="start, tail, end, offset"):
        pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)


_FIXED_POLICIES = ("fixed", "fixed_window", "seconds")
_FRACTION_POLICIES = ("fraction_of_ts", "fraction", "frac", "tail", "tail_fraction")
_FULL_POLICIES = ("full_ts", "full", "ts")


@pytest.mark.parametrize(
    ("policy", "expected_window"),
    [(policy, 0.6) for policy in _FIXED_POLICIES]
    + [(policy, 1.0) for policy in _FRACTION_POLICIES]
    + [(policy, 2.0) for policy in _FULL_POLICIES],
)
def test_every_supported_policy_keeps_its_window(policy: str, expected_window: float) -> None:
    cfg = _window_cfg("start", policy=policy, start_s=None)

    window = pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)

    assert window == pytest.approx(expected_window)
    assert cfg["detection"]["decision_window_policy"] == policy


@pytest.mark.parametrize(
    ("policy", "expected_token", "expected_window"),
    [
        ("fraction_of_ts ", "fraction_of_ts", 1.0),
        (" Fraction_of_Ts", "fraction_of_ts", 1.0),
        ("\tfrac\n", "frac", 1.0),
        ("full_Ts", "full_ts", 2.0),
        (" FULL_TS ", "full_ts", 2.0),
        (" Fixed ", "fixed", 0.6),
    ],
)
def test_policy_with_surrounding_space_or_capitals_is_normalised_and_written_back(
    policy: str, expected_token: str, expected_window: float
) -> None:
    cfg = _window_cfg("start", policy=policy, start_s=None)

    window = pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)

    assert window == pytest.approx(expected_window)
    assert cfg["detection"]["decision_window_policy"] == expected_token


def test_missing_policy_resolves_as_fraction_of_ts_and_is_not_added() -> None:
    cfg = _window_cfg("start", start_s=None)
    del cfg["detection"]["decision_window_policy"]

    window = pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)

    assert window == pytest.approx(1.0)
    assert cfg["detection"]["decision_window_anchor"] == "tail"
    assert "decision_window_policy" not in cfg["detection"]


@pytest.mark.parametrize("policy", ["fraction-of-ts", "fixd", "", "window", None, True, 3])
def test_unknown_policy_is_refused_with_the_allowed_values(policy) -> None:
    cfg = _window_cfg("start", policy=policy, start_s=None)
    allowed = "fixed, fixed_window, seconds, fraction_of_ts, fraction, frac, tail, tail_fraction, full_ts, full, ts"

    with pytest.raises(ValueError, match=re.escape(f"decision_window_policy must be one of: {allowed}")):
        pipeline._resolve_decision_window(cfg, Ts=2.0, dt=0.05)
    assert cfg["detection"]["decision_window_policy"] == policy


def test_run_sequence_reads_fraction_window_for_policy_with_surrounding_space() -> None:
    reference_cfg = _sequence_cfg()
    reference_cfg["detection"] = {
        "decision_window_policy": "fraction_of_ts",
        "decision_window_fraction": 0.5,
        "decision_window_anchor": "tail",
    }
    spaced_cfg = copy.deepcopy(reference_cfg)
    spaced_cfg["detection"]["decision_window_policy"] = " Fraction_of_Ts "
    unknown_cfg = copy.deepcopy(reference_cfg)
    unknown_cfg["detection"]["decision_window_policy"] = "fraction_of_symbol"

    reference = pipeline.run_sequence(reference_cfg)
    spaced = pipeline.run_sequence(spaced_cfg)

    assert spaced["detection_window_s"] == reference["detection_window_s"] == pytest.approx(1.0)
    assert spaced["constellation_points"] == reference["constellation_points"]
    assert spaced["symbols_rx"] == reference["symbols_rx"]
    with pytest.raises(ValueError, match="decision_window_policy must be one of"):
        pipeline.run_sequence(unknown_cfg)


def test_run_sequence_reads_offset_window_for_anchor_with_surrounding_space() -> None:
    reference_cfg = _sequence_cfg()
    spaced_cfg = copy.deepcopy(reference_cfg)
    spaced_cfg["detection"]["decision_window_anchor"] = " Offset "

    reference = pipeline.run_sequence(reference_cfg)
    spaced = pipeline.run_sequence(spaced_cfg)

    assert spaced["detection_window_anchor"] == "offset"
    assert spaced["electrical_noise_window_anchor"] == "offset"
    assert spaced["detection_window_start_s"] == pytest.approx(0.4)
    assert spaced["constellation_points"] == reference["constellation_points"]
    assert spaced["symbols_rx"] == reference["symbols_rx"]


def test_window_sample_count_counts_grid_windows_exactly_and_truncates_others() -> None:
    for dt in (0.01, 0.05, 0.1):
        for n in range(1, 2001):
            assert _window_sample_count(n * dt, dt) == n
    assert int((29 * 0.01) / 0.01) == 28  # the quotient that int() alone truncates
    assert _window_sample_count(1.234, 0.01) == 123
    assert _window_sample_count(0.37, 0.1) == 3
    assert _window_sample_count(0.05, 0.1) == 0


@pytest.mark.parametrize("anchor", ["tail", "start"])
def test_run_sequence_signal_window_has_the_resolved_sample_count(monkeypatch, anchor: str) -> None:
    charge_windows = []
    rectangular_charge = pipeline._rectangular_charge

    def _spy(samples, start, end, dt_s):
        charge_windows.append((start, end))
        return rectangular_charge(samples, start, end, dt_s)

    monkeypatch.setattr(pipeline, "_rectangular_charge", _spy)
    cfg = _sequence_cfg()
    cfg["sim"]["dt_s"] = 0.01
    cfg["detection"] = {
        "decision_window_policy": "fixed",
        "decision_window_s": 0.29,
        "decision_window_anchor": anchor,
        "min_decision_samples": 4,
    }

    result = pipeline.run_sequence(cfg)

    assert result["detection_window_samples"] == 29
    assert charge_windows
    assert all(end - start == 29 for start, end in charge_windows)
    if anchor == "tail":
        assert all(end == 200 for _start, end in charge_windows)
    else:
        assert all(start == 0 for start, _end in charge_windows)


@pytest.mark.parametrize(
    ("anchor", "start_s", "expected"),
    [("offset", 0.2, 1.4), ("tail", 0.0, 1.4), ("start", 0.0, 1.4), (" Offset ", 0.2, 1.4)],
)
def test_integrate_current_uses_every_sample_of_a_grid_window(anchor: str, start_s: float, expected: float) -> None:
    charge = integrate_current(np.ones(40), 0.1, 1.4, anchor, start_s)

    assert charge == pytest.approx(expected, rel=1e-10)


def _legacy_detector_cfg(anchor: str) -> dict:
    return {
        "sim": {"dt_s": 0.1},
        "detection": {"decision_window_s": 1.4, "decision_window_anchor": anchor, "decision_window_start_s": 0.2},
        "pipeline": {"modulation": "MoSK"},
        "neurotransmitters": {
            "DA": {"q_eff_e": 1.0, "lambda": 1.0},
            "SERO": {"q_eff_e": 1.0, "lambda": 1.0},
        },
    }


def test_detect_mosk_integrates_the_last_sample_of_a_grid_window() -> None:
    i_da = np.zeros(40)
    i_sero = np.zeros(40)
    i_sero[13] = 1.0  # last sample of the 14-sample window [0, 1.4 s)

    symbol = detect_mosk(
        i_da, i_sero, np.zeros(40), _legacy_detector_cfg("start"), use_differential=False, detector_mode="raw"
    )

    assert symbol == 1


def test_detect_csk_binary_reads_offset_window_for_anchor_with_surrounding_space() -> None:
    i_ch = np.zeros(40)
    i_ch[2:16] = 1.0  # exactly the offset window [0.2 s, 1.6 s)

    decision = detect_csk_binary(i_ch, np.zeros(40), 0.9, _legacy_detector_cfg(" offset "))

    assert decision == 0


# The direct helpers refuse an offset window start that the engine refuses:
# a start off the dt grid and a missing start.


@pytest.mark.parametrize("start_s", [0.26, 0.05, 1.0e-3, 0.2000001])
def test_integrate_current_refuses_an_offset_start_off_the_sample_grid(start_s: float) -> None:
    with pytest.raises(ValueError, match="integer multiple of dt"):
        integrate_current(np.ones(40), 0.1, 1.4, anchor="offset", start_s=start_s)


@pytest.mark.parametrize("start_s", [None, -0.1, float("nan"), float("inf"), "later"])
def test_integrate_current_refuses_a_missing_or_invalid_offset_start(start_s) -> None:
    with pytest.raises(ValueError, match="start"):
        integrate_current(np.ones(40), 0.1, 1.4, anchor="offset", start_s=start_s)


def test_integrate_current_refuses_an_offset_anchor_without_a_start_argument() -> None:
    with pytest.raises(ValueError, match="needs a start"):
        integrate_current(np.ones(40), 0.1, 1.4, anchor="offset")


@pytest.mark.parametrize(("start_s", "first"), [(0.0, 0), (0, 0), (0.2, 2), (0.30000000000000004, 3), (2.6, 26)])
def test_integrate_current_reads_an_offset_start_on_the_grid(start_s: float, first: int) -> None:
    trace = np.arange(40, dtype=float)

    charge = integrate_current(trace, 0.1, 1.4, anchor="offset", start_s=start_s)

    assert charge == 0.1 * float(np.sum(trace[first:first + 14]))


@pytest.mark.parametrize("anchor", ["start", "tail", "end"])
def test_integrate_current_ignores_the_start_for_other_anchors(anchor: str) -> None:
    trace = np.arange(40, dtype=float)

    assert integrate_current(trace, 0.1, 1.4, anchor=anchor) == integrate_current(
        trace, 0.1, 1.4, anchor=anchor, start_s=0.26
    )


def _run_legacy_detector(name: str, cfg: dict):
    i_ch = np.zeros(40)
    if name == "mosk":
        return detect_mosk(i_ch, i_ch, i_ch, cfg, use_differential=False, detector_mode="raw")
    if name == "csk_binary":
        return detect_csk_binary(i_ch, i_ch, 0.5, cfg)
    return detect_csk_mary(i_ch, i_ch, [0.5, 0.25, 0.1], cfg)


@pytest.mark.parametrize("detector", ["mosk", "csk_binary", "csk_mary"])
@pytest.mark.parametrize("start_s", [0.26, 0.05, 1.0e-3])
def test_legacy_detectors_refuse_an_offset_start_off_the_sample_grid(detector: str, start_s: float) -> None:
    cfg = _legacy_detector_cfg("offset")
    cfg["detection"]["decision_window_start_s"] = start_s

    with pytest.raises(ValueError, match="integer multiple of dt"):
        _run_legacy_detector(detector, cfg)


@pytest.mark.parametrize("detector", ["mosk", "csk_binary", "csk_mary"])
@pytest.mark.parametrize("missing", ["absent", None])
def test_legacy_detectors_refuse_an_offset_window_without_a_start(detector: str, missing) -> None:
    cfg = _legacy_detector_cfg("offset")
    if missing == "absent":
        del cfg["detection"]["decision_window_start_s"]
    else:
        cfg["detection"]["decision_window_start_s"] = missing

    with pytest.raises(ValueError, match="decision_window_start_s is required"):
        _run_legacy_detector(detector, cfg)


@pytest.mark.parametrize("detector", ["mosk", "csk_binary", "csk_mary"])
@pytest.mark.parametrize("start_s", [0.0, 0.2, 2.6])
def test_legacy_detectors_accept_an_offset_start_on_the_grid(detector: str, start_s: float) -> None:
    cfg = _legacy_detector_cfg("offset")
    cfg["detection"]["decision_window_start_s"] = start_s

    assert _run_legacy_detector(detector, cfg) in (0, 1, 2, 3)


@pytest.mark.parametrize("detector", ["mosk", "csk_binary", "csk_mary"])
@pytest.mark.parametrize("anchor", ["start", "tail"])
def test_legacy_detectors_do_not_need_a_start_for_other_anchors(detector: str, anchor: str) -> None:
    cfg = _legacy_detector_cfg(anchor)
    del cfg["detection"]["decision_window_start_s"]

    assert _run_legacy_detector(detector, cfg) in (0, 1, 2, 3)
