"""Tests for ISI timing policies and active-channel tail calculations."""

from __future__ import annotations

import numpy as np
import pytest

from analysis import core_analysis_backend as core
from src.mc_channel import isi_analytic


def test_compute_isi_memory_uses_worst_active_transmitter(monkeypatch) -> None:
    calls: list[str] = []

    def fake_window_coefficients(_distance_m, _ts, _win_s, _cfg, *, k_max=200, nt_name="DA", stop_early=True):
        calls.append(nt_name)
        assert stop_early is False
        if nt_name == "SERO":
            return np.asarray([1.0, 1.0, 1.0, 1.0, 0.0])
        return np.asarray([1.0, 0.0, 0.0])

    monkeypatch.setattr(isi_analytic, "window_coefficients", fake_window_coefficients)
    cfg = {
        "pipeline": {
            "modulation": "Hybrid",
            "channel_profile": "tri",
            "distance_um": 45.0,
        },
        "neurotransmitters": {
            "DA": {"D_m2_s": 4.9e-10, "lambda": 1.6},
            "SERO": {"D_m2_s": 5.3e-10, "lambda": 1.6},
        },
    }

    memory = core.compute_isi_memory_symbols(cfg, distance_um=45.0, Ts=1.0, W=1.0, eps=0.1, max_symbols=10)

    assert calls == ["DA", "SERO"]
    assert memory == 3


@pytest.mark.parametrize("value", [2.5, "2.5", 0, -1])
def test_tail_threshold_isi_memory_rejects_fractional_fallback_memory(value: object) -> None:
    cfg = {"pipeline": {"isi_memory_symbols": value}}

    with pytest.raises(ValueError, match="isi_memory_symbols"):
        isi_analytic.tail_threshold_isi_memory_symbols(cfg, distance_um=45.0, Ts=1.0, W=1.0)


@pytest.mark.parametrize("value", [10.5, "10.5", 0, -1])
def test_compute_isi_memory_rejects_invalid_cap(value: object) -> None:
    cfg = {"pipeline": {"modulation": "MoSK", "channel_profile": "single"}}

    with pytest.raises(ValueError, match="max_symbols"):
        core.compute_isi_memory_symbols(cfg, distance_um=45.0, Ts=1.0, W=1.0, max_symbols=value)
