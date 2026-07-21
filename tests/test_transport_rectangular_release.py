"""Tests for finite rectangular release and transport-model compatibility."""

import copy

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfc

from src.constants import AVOGADRO, MS_TO_S
from src.mc_channel.transport import (
    finite_burst_concentration,
    finite_burst_concentration_batch,
    finite_burst_concentration_batch_time,
    greens_function_3d,
)


def _base_cfg(k_clear: float) -> dict:
    return {
        "alpha": 0.2,
        "clearance_rate": float(k_clear),
        "T_release_ms": 10.0,
        "burst_shape": "rect",
        "neurotransmitters": {
            "DA": {
                "D_m2_s": 4.9e-10,
                "lambda": 1.6,
            }
        },
    }


def _quad_rect_molar(cfg: dict, *, Nm: float, r: float, t: float) -> float:
    nt = cfg["neurotransmitters"]["DA"]
    D = float(nt["D_m2_s"])
    lam = float(nt["lambda"])
    alpha = float(cfg["alpha"])
    k_clear = float(cfg["clearance_rate"])
    T_rel = float(cfg["T_release_ms"]) * MS_TO_S
    lower = max(float(t) - T_rel, 0.0)
    upper = float(t)
    value, _ = quad(
        lambda u: (float(Nm) / T_rel) * greens_function_3d(r, u, D, lam, alpha, k_clear),
        lower,
        upper,
        epsabs=1e-30,
        epsrel=1e-10,
        limit=300,
    )
    return value / (AVOGADRO * 1000.0)


@pytest.mark.parametrize("k_clear", [0.0, 0.01, 1.0, 25.0])
def test_rectangular_release_matches_green_function_quadrature(k_clear: float) -> None:
    cfg = _base_cfg(k_clear)
    Nm = 1.0e4
    r = 5.0e-6
    t_vec = np.array([0.005, 0.01, 0.02, 0.2, 1.0], dtype=float)

    actual = finite_burst_concentration(Nm, r, t_vec, cfg, "DA")
    expected = np.array([_quad_rect_molar(cfg, Nm=Nm, r=r, t=float(t)) for t in t_vec])

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-18)


def test_rectangular_no_clearance_uses_reference_four_pi_normalization() -> None:
    cfg = _base_cfg(0.0)
    Nm = 1.0e4
    r = 5.0e-6
    t = np.array([0.02, 0.2, 1.0], dtype=float)
    nt = cfg["neurotransmitters"]["DA"]
    D_eff = float(nt["D_m2_s"]) / float(nt["lambda"]) ** 2
    alpha = float(cfg["alpha"])
    T_rel = float(cfg["T_release_ms"]) * MS_TO_S

    def E(u: np.ndarray) -> np.ndarray:
        out = np.zeros_like(u)
        mask = u > 0.0
        out[mask] = erfc(r / (2.0 * np.sqrt(D_eff * u[mask])))
        return out

    u1 = t
    u0 = np.maximum(t - T_rel, 0.0)
    expected_number = Nm / (4.0 * np.pi * alpha * D_eff * r * T_rel) * (E(u1) - E(u0))
    expected = expected_number / (AVOGADRO * 1000.0)

    actual = finite_burst_concentration(Nm, r, t, cfg, "DA")

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-20)


def test_rectangular_batch_paths_match_scalar_path() -> None:
    cfg = _base_cfg(1.0)
    Nm_values = np.array([1.0e3, 5.0e3], dtype=float)
    r_values = np.array([5.0e-6, 10.0e-6], dtype=float)
    t_vec = np.array([0.01, 0.02, 0.2, 1.0], dtype=float)

    batch = finite_burst_concentration_batch(Nm_values, r_values, t_vec, cfg, "DA")
    scalar = np.vstack(
        [
            finite_burst_concentration(float(Nm), float(r), t_vec, copy.deepcopy(cfg), "DA")
            for Nm, r in zip(Nm_values, r_values)
        ]
    )

    np.testing.assert_allclose(batch, scalar, rtol=1e-12, atol=1e-20)


def test_rectangular_batch_time_matches_scalar_shifted_age_path() -> None:
    cfg = _base_cfg(1.0)
    Nm_values = np.array([1.0e3, 5.0e3], dtype=float)
    offsets = np.array([0.0, 0.5], dtype=float)
    t_base = np.array([0.01, 0.02, 0.2, 1.0], dtype=float)
    r = 5.0e-6

    batch = finite_burst_concentration_batch_time(Nm_values, r, t_base, offsets, cfg, "DA")
    scalar = np.vstack(
        [
            finite_burst_concentration(float(Nm), r, t_base + float(offset), copy.deepcopy(cfg), "DA")
            for Nm, offset in zip(Nm_values, offsets)
        ]
    )

    np.testing.assert_allclose(batch, scalar, rtol=1e-12, atol=1e-20)


def test_transport_rejects_conflicting_sim_physics_aliases() -> None:
    cfg = _base_cfg(0.01)
    cfg["sim"] = {"alpha": 0.3}

    with pytest.raises(ValueError, match=r"sim\.alpha conflicts"):
        finite_burst_concentration(1.0e3, 5.0e-6, np.array([0.02]), cfg, "DA")


def test_transport_accepts_legacy_sim_physics_when_top_level_absent() -> None:
    reference = _base_cfg(0.01)
    legacy = copy.deepcopy(reference)
    legacy["sim"] = {
        "alpha": legacy.pop("alpha"),
        "clearance_rate": legacy.pop("clearance_rate"),
    }
    t_vec = np.array([0.01, 0.02, 0.2], dtype=float)

    actual = finite_burst_concentration(1.0e3, 5.0e-6, t_vec, legacy, "DA")
    expected = finite_burst_concentration(1.0e3, 5.0e-6, t_vec, reference, "DA")

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-20)
