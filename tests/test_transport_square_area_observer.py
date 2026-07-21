"""Contract and numerical tests for the finite square-area passive observer."""

import copy

import numpy as np
import pytest

from src.mc_channel.transport import (
    finite_burst_concentration,
    finite_burst_concentration_batch,
    finite_burst_concentration_batch_time,
)


def _base_cfg() -> dict:
    return {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": "rect",
        "gamma_shape_k": 2.0,
        "gamma_scale_theta": 5.0e-3,
        "neurotransmitters": {
            "DA": {
                "D_m2_s": 4.9e-10,
                "lambda": 1.6,
            }
        },
    }


def _square_cfg(*, side_um: float = 200.0, order: int = 24) -> dict:
    cfg = _base_cfg()
    cfg["transport"] = {
        "observer_model": "square_area_average",
        "gate_side_um": side_um,
        "observer_quadrature_order": order,
    }
    return cfg


def test_point_observer_is_the_default_and_zero_area_limit_is_exact() -> None:
    t_vec = np.array([-0.1, 0.0, 0.2, 0.5, 1.0, 5.0], dtype=float)
    default = finite_burst_concentration(6137.0, 45.0e-6, t_vec, _base_cfg(), "DA")

    point_cfg = _base_cfg()
    point_cfg["transport"] = {"observer_model": "point"}
    explicit_point = finite_burst_concentration(6137.0, 45.0e-6, t_vec, point_cfg, "DA")
    zero_area = finite_burst_concentration(
        6137.0, 45.0e-6, t_vec, _square_cfg(side_um=0.0), "DA"
    )

    np.testing.assert_array_equal(explicit_point, default)
    np.testing.assert_array_equal(zero_area, default)


def test_square_area_observer_converges_to_point_as_side_tends_to_zero() -> None:
    t_vec = np.array([0.2, 0.5, 1.0, 2.0, 5.0, 20.0], dtype=float)
    point = finite_burst_concentration(6137.0, 45.0e-6, t_vec, _base_cfg(), "DA")

    relative_errors = []
    for side_um in (10.0, 1.0, 0.1):
        area = finite_burst_concentration(
            6137.0, 45.0e-6, t_vec, _square_cfg(side_um=side_um), "DA"
        )
        relative_errors.append(float(np.max(np.abs(area - point) / point)))

    assert relative_errors[0] > relative_errors[1] > relative_errors[2]
    assert relative_errors[-1] < 2.0e-5


def test_default_square_quadrature_is_stable_in_reference_geometry() -> None:
    t_vec = np.array([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0], dtype=float)
    default_order = finite_burst_concentration(
        1.0e4, 45.0e-6, t_vec, _square_cfg(order=24), "DA"
    )
    higher_order = finite_burst_concentration(
        1.0e4, 45.0e-6, t_vec, _square_cfg(order=32), "DA"
    )

    np.testing.assert_allclose(default_order, higher_order, rtol=8.0e-4, atol=1.0e-30)


def test_square_area_observer_preserves_shape_units_and_linearity() -> None:
    t_vec = np.array([-0.1, 0.0, 0.2, 0.5, 1.0, 5.0], dtype=float)
    original_time_grid = t_vec.copy()
    cfg = _square_cfg()
    area = finite_burst_concentration(6137.0, 45.0e-6, t_vec, cfg, "DA")
    doubled = finite_burst_concentration(2.0 * 6137.0, 45.0e-6, t_vec, cfg, "DA")
    point = finite_burst_concentration(6137.0, 45.0e-6, t_vec, _base_cfg(), "DA")

    assert area.shape == t_vec.shape
    assert area.dtype == np.dtype(float)
    np.testing.assert_array_equal(t_vec, original_time_grid)
    assert np.all(area[:2] == 0.0)
    assert np.all(np.isfinite(area))
    assert np.all(area >= 0.0)
    np.testing.assert_allclose(doubled, 2.0 * area, rtol=2.0e-13, atol=0.0)
    assert np.all(area <= point * (1.0 + 1.0e-13))


def test_square_area_batch_paths_match_scalar_contract() -> None:
    cfg = _square_cfg()
    Nm_values = np.array([1.0e3, 5.0e3], dtype=float)
    r_values = np.array([45.0e-6, 100.0e-6], dtype=float)
    t_vec = np.array([0.2, 0.5, 1.0, 5.0], dtype=float)

    batch = finite_burst_concentration_batch(Nm_values, r_values, t_vec, cfg, "DA")
    scalar = np.vstack(
        [
            finite_burst_concentration(float(Nm), float(r), t_vec, copy.deepcopy(cfg), "DA")
            for Nm, r in zip(Nm_values, r_values)
        ]
    )

    offsets = np.array([0.0, 0.5], dtype=float)
    batch_time = finite_burst_concentration_batch_time(
        Nm_values, 45.0e-6, t_vec, offsets, cfg, "DA"
    )
    scalar_time = np.vstack(
        [
            finite_burst_concentration(
                float(Nm), 45.0e-6, t_vec + float(offset), copy.deepcopy(cfg), "DA"
            )
            for Nm, offset in zip(Nm_values, offsets)
        ]
    )

    np.testing.assert_allclose(batch, scalar, rtol=2.0e-13, atol=1.0e-30)
    np.testing.assert_allclose(batch_time, scalar_time, rtol=2.0e-13, atol=1.0e-30)


@pytest.mark.parametrize("burst_shape", ["instant", "gamma"])
def test_square_area_observer_supports_nonrectangular_release_profiles(
    burst_shape: str,
) -> None:
    point_cfg = _base_cfg()
    point_cfg["burst_shape"] = burst_shape
    area_cfg = _square_cfg(side_um=50.0, order=8)
    area_cfg["burst_shape"] = burst_shape
    t_vec = np.array([0.2, 1.0], dtype=float)

    point = finite_burst_concentration(1.0e4, 45.0e-6, t_vec, point_cfg, "DA")
    area = finite_burst_concentration(1.0e4, 45.0e-6, t_vec, area_cfg, "DA")

    assert np.all(np.isfinite(area))
    assert np.all(area > 0.0)
    assert np.all(area <= point * (1.0 + 1.0e-10))


@pytest.mark.parametrize(
    ("transport_cfg", "message"),
    [
        ({"observer_model": "disc"}, "observer_model"),
        (
            {"observer_model": "square_area_average", "gate_side_um": -1.0},
            "gate_side_um",
        ),
        (
            {"observer_model": "square_area_average", "gate_side_um": np.nan},
            "gate_side_um",
        ),
        (
            {
                "observer_model": "square_area_average",
                "gate_side_um": 200.0,
                "observer_quadrature_order": 1,
            },
            "observer_quadrature_order",
        ),
        (
            {
                "observer_model": "square_area_average",
                "gate_side_um": 200.0,
                "observer_quadrature_order": 3.5,
            },
            "observer_quadrature_order",
        ),
    ],
)
def test_invalid_square_observer_configuration_is_rejected(
    transport_cfg: dict, message: str
) -> None:
    cfg = _base_cfg()
    cfg["transport"] = transport_cfg

    with pytest.raises(ValueError, match=message):
        finite_burst_concentration(1.0e4, 45.0e-6, np.array([1.0]), cfg, "DA")
