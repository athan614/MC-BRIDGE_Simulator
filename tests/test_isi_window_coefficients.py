"""Consistency checks for analytical ISI window coefficients."""

from __future__ import annotations

import copy

import numpy as np

from src.mc_channel.isi_analytic import window_coefficients
from src.mc_channel.transport import finite_burst_concentration


def _config() -> dict:
    return {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": "rect",
        "neurotransmitters": {
            "DA": {"D_m2_s": 4.9e-10, "lambda": 1.6},
        },
        "transport": {
            "observer_model": "square_area_average",
            "gate_side_um": 200.0,
            "observer_quadrature_order": 16,
        },
        "sim": {"dt_s": 0.05},
        "pipeline": {"burst_shape": "rect", "T_release_ms": 10.0},
    }


def test_window_coefficient_matches_production_transport_contract() -> None:
    cfg = _config()
    distance_m = 45e-6
    ts_s = 2.0
    window_s = 1.2
    dt_s = cfg["sim"]["dt_s"]
    local_time = np.arange(0.0, window_s, dt_s)
    release_age = ts_s - window_s + local_time
    expected = (
        np.trapezoid(
            finite_burst_concentration(1.0, distance_m, release_age, cfg, "DA"),
            dx=dt_s,
        )
        / window_s
    )

    actual = window_coefficients(
        distance_m,
        ts_s,
        window_s,
        cfg,
        k_max=0,
        nt_name="DA",
        stop_early=False,
    )[0]

    assert actual == expected


def test_window_coefficient_respects_observer_and_release_configuration() -> None:
    area_rect = _config()
    point_rect = copy.deepcopy(area_rect)
    point_rect["transport"]["observer_model"] = "point"
    area_instant = copy.deepcopy(area_rect)
    area_instant["pipeline"]["burst_shape"] = "instant"

    args = (45e-6, 2.0, 1.2)
    area_rect_h0 = window_coefficients(*args, area_rect, k_max=0, stop_early=False)[0]
    point_rect_h0 = window_coefficients(*args, point_rect, k_max=0, stop_early=False)[0]
    area_instant_h0 = window_coefficients(*args, area_instant, k_max=0, stop_early=False)[0]

    assert not np.isclose(area_rect_h0, point_rect_h0, rtol=1e-5, atol=0.0)
    assert not np.isclose(area_rect_h0, area_instant_h0, rtol=1e-5, atol=0.0)
