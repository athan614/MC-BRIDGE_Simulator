"""Tests for active-channel timing and binding-tail policies."""

from __future__ import annotations

import pytest

from src.mc_channel.timing import active_channel_timings, active_transmitter_channels, worst_active_channel_tail_s


def _timing_cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "Hybrid",
            "channel_profile": "tri",
            "distance_um": 10.0,
            "channel_distances": {
                "DA": 10.0,
                "SERO": 100.0,
                "CTRL": 10.0,
            },
        },
        "neurotransmitters": {
            "DA": {"D_m2_s": 1e-9, "lambda": 1.0, "k_off_s": 1.0},
            "SERO": {"D_m2_s": 1e-12, "lambda": 1.0, "k_off_s": 0.01},
            "CTRL": {"D_m2_s": 1e-9, "lambda": 1.0, "k_off_s": 0.0},
        },
    }


def test_active_transmitter_channels_follow_modulation_and_profile() -> None:
    cfg = _timing_cfg()

    assert active_transmitter_channels(cfg) == ("DA", "SERO")

    cfg["pipeline"]["modulation"] = "CSK"
    cfg["pipeline"]["csk_target_channel"] = "SERO"
    assert active_transmitter_channels(cfg) == ("SERO",)

    cfg["pipeline"]["channel_profile"] = "single"
    assert active_transmitter_channels(cfg) == ("DA",)


def test_worst_active_tail_uses_farther_slower_active_channel() -> None:
    cfg = _timing_cfg()

    tail = worst_active_channel_tail_s(cfg, include_binding=False)

    expected_sero_tail = 3.0 * ((100e-6) ** 2) / 1e-12
    assert tail == pytest.approx(expected_sero_tail)


def test_worst_active_tail_respects_csk_target_channel() -> None:
    cfg = _timing_cfg()
    cfg["pipeline"]["modulation"] = "CSK"
    cfg["pipeline"]["csk_target_channel"] = "DA"

    tail = worst_active_channel_tail_s(cfg, include_binding=False)

    expected_da_tail = 3.0 * ((10e-6) ** 2) / 1e-9
    assert tail == pytest.approx(expected_da_tail)


def test_irreversible_zero_koff_has_infinite_binding_tail() -> None:
    cfg = _timing_cfg()
    cfg["binding"] = {"mode": "irreversible_capture", "allow_absorbing_binding": True}
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0
    cfg["pipeline"]["modulation"] = "CSK"
    cfg["pipeline"]["csk_target_channel"] = "DA"

    timing = active_channel_timings(cfg, include_binding=True)[0]

    assert timing.channel == "DA"
    assert timing.binding_tail_s == float("inf")
    assert worst_active_channel_tail_s(cfg, include_binding=True) == float("inf")
