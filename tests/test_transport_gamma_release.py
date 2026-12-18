"""Numerical tests for the gamma release profile at short and long release ages."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import gammainc, gammaincc, gammaincinv, gammainccinv

from src.mc_channel import transport
from src.mc_channel.transport import (
    finite_burst_concentration,
    finite_burst_concentration_batch,
    finite_burst_concentration_batch_time,
)

AGES_S = np.array([1.0, 10.0, 60.0, 120.0, 300.0, 600.0, 1000.0])
TO_NUMBER_DENSITY = transport.AVOGADRO * 1000.0


@pytest.fixture(autouse=True)
def _fresh_gamma_cache():
    # Responses are reused across calls; each test starts without them.
    transport._clear_gamma_release_cache()
    yield
    transport._clear_gamma_release_cache()


def _cfg(burst_shape: str, *, transport_cfg: dict | None = None) -> dict:
    cfg = {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": burst_shape,
        "gamma_shape_k": 2.0,
        "gamma_scale_theta": 5.0e-3,
        "neurotransmitters": {
            "DA": {"D_m2_s": 4.9e-10, "lambda": 1.6},
            "SERO": {"D_m2_s": 5.3e-10, "lambda": 1.6},
        },
    }
    if transport_cfg is not None:
        cfg["transport"] = transport_cfg
    return cfg


def _assert_close_to_short_rect_release(gamma: np.ndarray, rect: np.ndarray) -> None:
    # Both releases last about 10 ms, so they differ only while the age is
    # comparable to the diffusion time to the observer.
    ratio = gamma / rect
    assert np.all(np.isfinite(ratio))
    assert abs(ratio[0] - 1.0) < 2.0e-2
    np.testing.assert_allclose(ratio[1:], 1.0, rtol=2.0e-3, atol=0.0)
    np.testing.assert_allclose(ratio[AGES_S >= 120.0], 1.0, rtol=2.0e-4, atol=0.0)


@pytest.mark.parametrize(
    "transport_cfg",
    [
        None,
        {"boundary": "reflecting_plane"},
        {"observer_model": "square_area_average", "gate_side_um": 200.0, "observer_quadrature_order": 8},
        {
            "observer_model": "square_area_average",
            "gate_side_um": 200.0,
            "observer_quadrature_order": 8,
            "boundary": "reflecting_plane",
        },
    ],
)
@pytest.mark.parametrize("nt_type", ["DA", "SERO"])
def test_gamma_release_matches_short_rect_release_up_to_long_ages(transport_cfg, nt_type: str) -> None:
    gamma = finite_burst_concentration(1000.0, 45.0e-6, AGES_S, _cfg("gamma", transport_cfg=transport_cfg), nt_type)
    rect = finite_burst_concentration(1000.0, 45.0e-6, AGES_S, _cfg("rect", transport_cfg=transport_cfg), nt_type)

    _assert_close_to_short_rect_release(gamma, rect)


@pytest.mark.parametrize(("shape_k", "scale_theta"), [(0.5, 2.0e-2), (1.0, 1.0e-2), (5.0, 2.0e-3)])
def test_gamma_release_with_other_shapes_of_the_same_mean_matches_rect_release(
    shape_k: float, scale_theta: float
) -> None:
    gamma_cfg = _cfg("gamma")
    gamma_cfg["gamma_shape_k"] = shape_k
    gamma_cfg["gamma_scale_theta"] = scale_theta

    gamma = finite_burst_concentration(1000.0, 45.0e-6, AGES_S, gamma_cfg, "DA")
    rect = finite_burst_concentration(1000.0, 45.0e-6, AGES_S, _cfg("rect"), "DA")

    _assert_close_to_short_rect_release(gamma, rect)


def test_gamma_release_batch_paths_match_rect_release_up_to_long_ages() -> None:
    t_base = np.array([0.0, 1.0, 10.0])
    offsets = np.array([0.0, 290.0, 990.0])
    nm = np.array([1000.0, 500.0, 2000.0])

    for transport_cfg in (None, {"boundary": "reflecting_plane"}):
        gamma_cfg = _cfg("gamma", transport_cfg=transport_cfg)
        rect_cfg = _cfg("rect", transport_cfg=transport_cfg)
        gamma_batch = finite_burst_concentration_batch(nm, 45.0e-6, AGES_S, gamma_cfg, "DA")
        rect_batch = finite_burst_concentration_batch(nm, 45.0e-6, AGES_S, rect_cfg, "DA")
        gamma_time = finite_burst_concentration_batch_time(nm, 45.0e-6, t_base, offsets, gamma_cfg, "DA")
        rect_time = finite_burst_concentration_batch_time(nm, 45.0e-6, t_base, offsets, rect_cfg, "DA")

        for row in range(len(nm)):
            _assert_close_to_short_rect_release(gamma_batch[row], rect_batch[row])
        ages = t_base[np.newaxis, :] + offsets[:, np.newaxis]
        long_age = ages >= 10.0
        np.testing.assert_allclose(gamma_time[long_age] / rect_time[long_age], 1.0, rtol=2.0e-3, atol=0.0)


def test_gamma_release_short_age_values_are_stable() -> None:
    ages = np.array([0.5, 1.0, 5.0, 20.0, 100.0, 200.0])
    expected = np.array(
        [
            9.2492276186013e-13,
            4.891284241341921e-12,
            3.5355368030404864e-12,
            5.649026547448033e-13,
            2.5222982720457474e-14,
            3.3240578429132655e-15,
        ]
    )

    conc = finite_burst_concentration(1000.0, 45.0e-6, ages, _cfg("gamma"), "DA")

    np.testing.assert_allclose(conc, expected, rtol=1.0e-9, atol=0.0)


def _observer(cfg: dict, r: float) -> tuple[np.ndarray, np.ndarray]:
    distances, weights = transport._observer_radial_distances(r, cfg)
    return np.asarray(distances, dtype=float).ravel(), np.asarray(weights, dtype=float).ravel()


def _reference_density(t: float, k: float, theta: float, nt_type: str, cfg: dict, r: float) -> float:
    """Independent reference per released molecule (m^-3), in the variable u = F(tau).

    F is the gamma distribution function. In u the integrand G(t - F^-1(u)) is
    bounded for every shape, so the onset singularity tau^(k-1) disappears. The
    lower half of u uses gammaincinv and the upper half q = 1 - u uses
    gammainccinv down to the same release tail mass as the engine. Both halves
    are split geometrically towards their ends and where the age passes fixed
    multiples of the Green's-function peak age; each piece uses a 64-point
    Gauss-Legendre rule.
    """
    nt = cfg["neurotransmitters"][nt_type]
    D_eff = nt["D_m2_s"] / nt["lambda"] ** 2
    alpha, k_clear = cfg["alpha"], cfg["clearance_rate"]
    radii, weights = _observer(cfg, r)
    nodes, node_weights = np.polynomial.legendre.leggauss(64)

    def green(age: np.ndarray) -> np.ndarray:
        out = np.zeros_like(age)
        positive = age > 0.0
        a = age[positive]
        field = sum(w * np.exp(-(rq * rq) / (4.0 * D_eff * a)) for rq, w in zip(radii, weights))
        out[positive] = field * np.exp(-k_clear * a) / (alpha * (4.0 * np.pi * D_eff * a) ** 1.5)
        return out

    taus = [
        t - rq * rq / (6.0 * D_eff) * c
        for rq in (radii.min(), radii.max())
        for c in (0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.4, 2, 3, 5, 7, 10, 20, 50, 100, 300, 1e3, 1e4)
    ]
    total = 0.0
    for inverse, cdf, low in ((gammaincinv, gammainc, 0.0), (gammainccinv, gammaincc, transport._GAMMA_RELEASE_TAIL_MASS)):
        points = [0.5 * 4.0 ** -j for j in range(1, 41)]
        points += [cdf(k, tau / theta) for tau in taus if tau > 0.0] + [cdf(k, t / theta)]
        points = np.unique([p for p in points if low < p < 0.5] + [low, 0.5])
        for a, b in zip(points[:-1], points[1:]):
            u = 0.5 * (a + b) + 0.5 * (b - a) * nodes
            tau = theta * inverse(k, u)
            total += 0.5 * (b - a) * float(np.sum(node_weights * green(t - tau)))
    return total


def _gamma_cfg(k: float, theta: float, transport_cfg: dict | None = None) -> dict:
    cfg = _cfg("gamma", transport_cfg=transport_cfg)
    cfg["gamma_shape_k"], cfg["gamma_scale_theta"] = k, theta
    return cfg


GRID_S = np.round(np.arange(1, 501) * 0.01, 10)
LONG_S = np.array([7.5, 20.0, 60.0, 300.0, 1200.0, 3600.0])


@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("shape_k", [0.1, 0.2, 0.3])
def test_gamma_release_with_small_shapes_is_computed_at_every_grid_age(shape_k: float, theta: float) -> None:
    # The density behaves as tau^(k-1) at the release onset; the integral exists
    # and must be computed at every age on the simulation grid.
    ages = np.concatenate([GRID_S, LONG_S])
    for nt_type in ("DA", "SERO"):
        for r_um in (25.0, 45.0, 100.0, 150.0, 200.0):
            conc = finite_burst_concentration(5000.0, r_um * 1e-6, ages, _gamma_cfg(shape_k, theta), nt_type)
            assert np.all(np.isfinite(conc)) and np.all(conc >= 0.0)
            assert conc[-1] > 0.0


@pytest.mark.parametrize(
    ("shape_k", "theta", "r_um", "nt_type", "transport_cfg"),
    [
        (0.3, 5.0, 200.0, "DA", None),
        (0.3, 5.0, 150.0, "SERO", None),
        (0.1, 1.0e-3, 25.0, "DA", None),
        (0.2, 0.5, 45.0, "DA", {"boundary": "reflecting_plane"}),
        (0.5, 0.02, 45.0, "SERO", None),
        (1.0, 0.1, 100.0, "DA", None),
        (2.0, 5.0e-3, 45.0, "DA", {"observer_model": "square_area_average", "gate_side_um": 200.0, "observer_quadrature_order": 6}),
        (5.0, 1.0, 25.0, "SERO", None),
    ],
)
def test_gamma_release_matches_an_independent_reference(
    shape_k: float, theta: float, r_um: float, nt_type: str, transport_cfg: dict | None
) -> None:
    cfg = _gamma_cfg(shape_k, theta, transport_cfg)
    r = r_um * 1e-6
    dense = finite_burst_concentration(1.0, r, np.concatenate([GRID_S, np.arange(5.0, 600.0, 0.5)]), cfg, nt_type)
    peak = float(np.max(dense)) * TO_NUMBER_DENSITY
    ages = np.array([0.01, 0.04, 0.2, 0.41, 0.74, 0.8, 1.0, 2.0, 5.0, 10.0, 30.0, 120.0, 600.0, 3600.0])

    ours = finite_burst_concentration(1.0, r, ages, cfg, nt_type) * TO_NUMBER_DENSITY
    reference = np.array([_reference_density(t, shape_k, theta, nt_type, cfg, r) for t in ages])

    significant = reference >= 1e-6 * peak
    assert np.count_nonzero(significant) >= 5
    np.testing.assert_allclose(ours[significant], reference[significant], rtol=1e-8, atol=0.0)
    np.testing.assert_allclose(ours, reference, rtol=0.0, atol=1e-12 * peak)


@pytest.mark.parametrize("distance_um", [200.0, 150.0])
def test_small_shape_gamma_release_runs_end_to_end(distance_um: float) -> None:
    from pathlib import Path

    from analysis.common.config_runtime import load_processed_config
    from src.config_utils import preprocess_config
    from src.pipeline import run_sequence

    cfg = load_processed_config(preprocess_config, Path(__file__).resolve().parents[1] / "config" / "default.yaml")
    for section in (cfg, cfg["pipeline"]):
        section.update({"burst_shape": "gamma", "gamma_shape_k": 0.3, "gamma_scale_theta": 5.0})
    cfg["pipeline"].update(
        {
            "modulation": "MoSK",
            "symbol_period_s": 2.0,
            "sequence_length": 2,
            "enable_isi": False,
            "distance_um": distance_um,
            "random_seed": 3,
            "_suppress_threshold_warnings": True,
        }
    )
    cfg["pipeline"].pop("channel_distances", None)
    cfg["disable_progress"] = True

    result = run_sequence(cfg)

    assert result["sequence_length"] == 2
    assert np.isfinite(result["SER"])


def test_gamma_release_does_not_depend_on_the_molecule_count() -> None:
    ages = np.concatenate([GRID_S, LONG_S])
    cfg = _gamma_cfg(0.3, 0.1)
    unit = finite_burst_concentration(1.0, 45e-6, ages, cfg, "DA")

    for nm in (1e3, 1e4, 1e5, 1e6, 1e7):
        transport._clear_gamma_release_cache()
        np.testing.assert_allclose(finite_burst_concentration(nm, 45e-6, ages, cfg, "DA") / nm, unit, rtol=1e-15, atol=0.0)


def test_gamma_release_value_does_not_depend_on_the_other_ages_in_the_call() -> None:
    ages = np.array([3600.0, 0.01, 0.74, 5.0, 0.2, 120.0])
    cfg = _gamma_cfg(0.3, 5.0)

    together = finite_burst_concentration(1000.0, 200e-6, ages, cfg, "DA")
    alone = np.array([finite_burst_concentration(1000.0, 200e-6, ages[i:i + 1], cfg, "DA")[0] for i in range(ages.size)])

    # Each age is integrated on its own panels. The comparison allows the last bits, because
    # vectorised exp and log can round an element differently depending on its place in an array.
    np.testing.assert_allclose(together, alone, rtol=1e-13, atol=0.0)


def test_reused_gamma_release_responses_are_not_changed_by_callers() -> None:
    ages = np.arange(0.0, 5.0, 0.01)
    cfg = _gamma_cfg(2.0, 5e-3)

    first = finite_burst_concentration(1000.0, 45e-6, ages, cfg, "DA")
    expected = first.copy()
    first[:] = -1.0
    second = finite_burst_concentration(1000.0, 45e-6, ages, cfg, "DA")

    np.testing.assert_array_equal(second, expected)
    assert len(transport._GAMMA_CACHE) == 1


def test_gamma_release_refuses_an_integral_that_its_panels_do_not_resolve(monkeypatch) -> None:
    # One panel over the whole support cannot resolve the onset singularity and
    # the Green's-function peak together; the error estimate shows it.
    def _single_panel(ages, _release_breaks, _age_breaks, upper):
        return np.stack([np.zeros(ages.size), upper], axis=1)

    monkeypatch.setattr(transport, "_gamma_release_panel_edges", _single_panel)

    with pytest.raises(RuntimeError, match="did not converge at release age 10 s"):
        finite_burst_concentration(1000.0, 25.0e-6, np.array([0.0, 10.0]), _gamma_cfg(0.3, 5.0), "DA")


def test_gamma_release_refuses_a_point_observer_at_the_release_site() -> None:
    # At zero distance the Green's function is not integrable at age zero.
    with pytest.raises(RuntimeError, match="did not converge"):
        finite_burst_concentration(1000.0, 0.0, np.array([1.0]), _gamma_cfg(2.0, 5e-3), "DA")
