"""Tests for the reflecting plane, the offset readout window and the warm-up symbols.

The three options are ``transport.boundary: reflecting_plane``,
``detection.decision_window_anchor: offset`` with
``detection.decision_window_start_s``, and ``pipeline.warmup_symbols``. Each
must leave every existing path untouched at its default, so the file starts
with default-equivalence tests. The fixed-seed reference values in
``_BASELINE_REFERENCE`` were recorded on release 1.0.1, before the options
were added.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest

from analysis.common.config_validation import ConfigValidationError, validate_physical_config
from analysis.core_analysis_backend import run_calibration_symbols
from src import pipeline
from src.constants import AVOGADRO
from src.mc_channel import isi_analytic, transport
from src.mc_channel.isi_analytic import window_coefficients
from src.mc_detection.algorithms import integrate_current
from src.mc_receiver.noise import (
    NOISE_COMPONENTS,
    OneSidedPSDSpec,
    analytical_charge_covariances,
    extract_offset_window_charges,
    extract_tail_window_charges,
    generate_continuous_noise,
    generate_sequence_noise_charges,
)

SYMBOL_PERIOD_S = 2.0
DT_S = 0.05
WINDOW_S = 1.0
SEQUENCE_LENGTH = 24
MODULATIONS = ("MoSK", "CSK", "Hybrid")


def _cfg(modulation: str, **pipeline_overrides: Any) -> dict:
    cfg = {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": "rect",
        "gamma_shape_k": 2.0,
        "gamma_scale_theta": 5.0e-3,
        "N_apt": 200_000_000,
        "neurotransmitters": {
            "DA": {
                "k_on_M_s": 1e5,
                "k_off_s": 0.015,
                "D_m2_s": 4.9e-10,
                "lambda": 1.6,
                "q_eff_e": -0.35,
            },
            "SERO": {
                "k_on_M_s": 1e5,
                "k_off_s": 0.003,
                "D_m2_s": 5.3e-10,
                "lambda": 1.6,
                "q_eff_e": 0.35,
            },
            "CTRL": {
                "k_on_M_s": 0.0,
                "k_off_s": 0.0,
                "D_m2_s": 4.9e-10,
                "lambda": 1.6,
                "q_eff_e": 0.0,
            },
        },
        "binding": {"mode": "reversible", "N_sites": 200_000_000},
        "oect": {
            "gm_S": 0.005,
            "C_tot_F": 5e-8,
            "R_ch_Ohm": 500.0,
            "I_dc_A": 1.0e-4,
            "V_g_bias_V": -0.2,
        },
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
        "sim": {"dt_s": DT_S, "temperature_K": 310.0, "deterministic_mode": False},
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.6,
            "decision_window_anchor": "tail",
        },
        "pipeline": {
            "symbol_period_s": SYMBOL_PERIOD_S,
            "distance_um": 45.0,
            "Nm_per_symbol": 400_000,
            "sequence_length": SEQUENCE_LENGTH,
            "random_seed": 2025,
            "modulation": modulation,
            "enable_isi": True,
            "isi_memory_symbols": 3,
            "csk_target_channel": "DA",
            "csk_levels": 4,
            "csk_level_scheme": "uniform",
            "csk_tail_fraction": 1.0,
            "csk_dual_channel": True,
            "csk_combiner": "zscore",
            "csk_leakage_frac": 0.0,
            "detector_mode": "zscore",
            "enable_molecular_noise": True,
            "binding_stateful": True,
            "use_control_channel": True,
            "mosk_threshold": 0.0,
            "mosk_comparator": ">",
            "csk_thresholds_da": [-1.0, -2.0, -3.0],
            "csk_thresholds_increasing": False,
            "hybrid_threshold_da": -1.5,
            "hybrid_threshold_da_increasing": False,
            "hybrid_threshold_sero": 1.5,
            "hybrid_threshold_sero_increasing": True,
            "_suppress_threshold_warnings": True,
        },
        "disable_progress": True,
    }
    cfg["pipeline"].update(pipeline_overrides)
    return cfg


def _window_cfg(
    modulation: str,
    anchor: str,
    start_s: float | None = None,
    **pipeline_overrides: Any,
) -> dict:
    cfg = _cfg(modulation, **pipeline_overrides)
    cfg["detection"] = {
        "decision_window_policy": "fixed",
        "decision_window_s": WINDOW_S,
        "decision_window_anchor": anchor,
    }
    if start_s is not None:
        cfg["detection"]["decision_window_start_s"] = start_s
    return cfg


def _run(cfg: dict) -> dict:
    return pipeline.run_sequence(copy.deepcopy(cfg))


def _assert_identical(left: Any, right: Any, path: str = "result") -> None:
    """Assert exact equality; floats must match bit for bit (NaN equals NaN)."""

    if isinstance(left, dict):
        assert isinstance(right, dict), path
        assert list(left.keys()) == list(right.keys()), path
        for key in left:
            _assert_identical(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert isinstance(right, (list, tuple)), path
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_identical(a, b, f"{path}[{index}]")
    elif isinstance(left, float):
        assert isinstance(right, float), path
        assert (left == right) or (math.isnan(left) and math.isnan(right)), path
    else:
        assert left == right, path


def _without(result: dict, *keys: str) -> dict:
    return {key: value for key, value in result.items() if key not in keys}


def _charges(result: dict) -> tuple[np.ndarray, np.ndarray]:
    points = result["constellation_points"]
    return (
        np.array([point["q_da"] for point in points], dtype=float),
        np.array([point["q_sero"] for point in points], dtype=float),
    )


def _running_summary(values: Any) -> dict:
    stat = pipeline.RunningStat()
    for value in values:
        stat.update(float(value))
    return stat.as_summary()


# ---------------------------------------------------------------------------
# Defaults: fixed-seed regression against the engine without the options
# ---------------------------------------------------------------------------

_BASELINE_REFERENCE: dict[str, dict[str, Any]] = {
    "MoSK": {
        "symbols_tx": [1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1],
        "symbols_rx": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        "errors": 14,
        "q_da": [
            1.0942415206002567e-10, 1.0896106364332639e-10, 9.437058013626162e-11, 1.3466543893509858e-10,
            1.287037471765698e-10, -6.328201576177006e-12, -3.8851670876204423e-10, -7.540121620114299e-10,
            -1.4086003292744306e-09, -2.143200585398192e-09, -2.981448858584659e-09, -3.851260244338256e-09,
            -4.669584295032319e-09, -5.4576442753699965e-09, -6.108842571761377e-09, -6.379731944222052e-09,
            -6.406797707773131e-09, -6.396091748102363e-09, -6.567426432756379e-09, -6.630685958293291e-09,
            -6.736297859706101e-09, -7.077826943955687e-09, -7.58779292546615e-09, -8.150551164771993e-09,
        ],
        "q_sero": [
            3.1491835501020616e-10, 8.148432191886338e-10, 1.5467729614711818e-09, 2.458022486683343e-09,
            3.3804706449975076e-09, 4.140001399038999e-09, 4.670745147723354e-09, 5.196289808350631e-09,
            5.413569458415476e-09, 5.547673316447148e-09, 5.567482371335143e-09, 5.523496867646563e-09,
            5.502432899136757e-09, 5.4827893504154e-09, 5.606441876392522e-09, 6.079392157799047e-09,
            6.768930915484427e-09, 7.471999747149565e-09, 8.006670393807411e-09, 8.626077882626503e-09,
            9.191815171101075e-09, 9.52285278485912e-09, 9.67717719865136e-09, 9.80011327830488e-09,
        ],
    },
    "CSK": {
        "symbols_tx": [3, 3, 2, 2, 2, 0, 3, 0, 1, 1, 1, 1, 1, 1, 3, 3, 2, 0, 3, 3, 1, 1, 0, 2],
        "symbols_rx": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        "errors": 17,
        "q_da": [
            -1.463767036037917e-10, -9.44359037549111e-10, -2.0586478346149943e-09, -3.240347449472754e-09,
            -4.380881674329396e-09, -5.298898410418464e-09, -6.043811043185058e-09, -6.837431817090238e-09,
            -7.403794478892468e-09, -7.961788582716201e-09, -8.452146007037282e-09, -8.948882729864367e-09,
            -9.441980287563113e-09, -9.9175712470799e-09, -1.0505545559136026e-08, -1.1337059694883309e-08,
            -1.229964025732262e-08, -1.3120927397334016e-08, -1.3722275820038416e-08, -1.4462796366878427e-08,
            -1.5238325514981905e-08, -1.583899042204826e-08, -1.6234352015440985e-08, -1.6469169329949463e-08,
        ],
        "q_sero": [
            1.270297864540737e-10, 1.1496621243575525e-10, 1.2316338369951848e-10, 1.2550980994299495e-10,
            1.2457114109569631e-10, 1.2247582464475735e-10, 1.3005010002829073e-10, 1.426293306315536e-10,
            1.2328568844470353e-10, 1.308576711891502e-10, 1.3408955260828143e-10, 1.25958632152289e-10,
            1.2310703819473063e-10, 1.2302645833791892e-10, 1.1148966463583534e-10, 1.1996357997679514e-10,
            1.1874079784566666e-10, 1.1785142138553663e-10, 1.1731379315629629e-10, 1.0861576578969581e-10,
            9.255689931414381e-11, 1.1391880439020146e-10, 1.1048891892665962e-10, 1.051909126897715e-10,
        ],
    },
    "Hybrid": {
        "symbols_tx": [3, 3, 2, 2, 2, 0, 3, 0, 1, 1, 1, 1, 1, 1, 3, 3, 2, 0, 3, 3, 1, 1, 0, 2],
        "symbols_rx": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3],
        "errors": 18,
        "q_da": [
            6.729966101244051e-11, 5.955024648751337e-11, 5.602232147867552e-11, 7.446796166040485e-11,
            6.281422523095298e-11, -2.6653962813782683e-11, -2.6837854041098734e-10, -5.041988405500064e-10,
            -1.0287845713826195e-09, -1.8490003659825355e-09, -2.9018408005207084e-09, -4.061727970118171e-09,
            -5.20597497064635e-09, -6.306691643504683e-09, -7.22303108037272e-09, -7.605577396748197e-09,
            -7.656857263371185e-09, -7.577832010704453e-09, -7.607176213170108e-09, -7.544805343412609e-09,
            -7.624903439991902e-09, -8.07344435429901e-09, -8.737473245134524e-09, -9.293258184595643e-09,
        ],
        "q_sero": [
            3.198547484371625e-10, 9.820999052546815e-10, 1.8761780884719038e-09, 2.7220206948366674e-09,
            3.451878047525886e-09, 3.978626866262746e-09, 4.438228617708829e-09, 5.0299472370203094e-09,
            5.317619640895294e-09, 5.5007346072241485e-09, 5.519665716799648e-09, 5.480028218142135e-09,
            5.44631755064928e-09, 5.415414872489805e-09, 5.565458443482957e-09, 6.211666976968952e-09,
            7.054334134900924e-09, 7.76932784503809e-09, 8.3254663631221e-09, 9.088512412193641e-09,
            9.828985555832638e-09, 1.030950309591794e-08, 1.0498641623903968e-08, 1.057555725885198e-08,
        ],
    },
}


@pytest.mark.parametrize("modulation", MODULATIONS)
def test_default_options_reproduce_the_engine_without_options(modulation: str) -> None:
    reference = _BASELINE_REFERENCE[modulation]
    result = _run(_cfg(modulation))
    q_da, q_sero = _charges(result)

    # Integer outputs depend on every random draw, so they pin RNG consumption.
    assert result["symbols_tx"] == reference["symbols_tx"]
    assert result["symbols_rx"] == reference["symbols_rx"]
    assert result["errors"] == reference["errors"]
    # The charges were recorded on one platform; another maths library or FFT
    # can differ in the last digits. The absolute part covers charges that are
    # much smaller than the others in the same array.
    for computed, recorded in ((q_da, reference["q_da"]), (q_sero, reference["q_sero"])):
        recorded = np.asarray(recorded, dtype=float)
        np.testing.assert_allclose(
            computed, recorded, rtol=1e-9, atol=1e-9 * float(np.max(np.abs(recorded)))
        )
    assert result["warmup_symbols"] == 0
    assert result["scored_symbols"] == SEQUENCE_LENGTH
    assert result["transport_boundary"] == "free_space"
    assert result["electrical_noise_window_anchor"] == "tail"


@pytest.mark.parametrize("modulation", MODULATIONS)
def test_explicit_default_keys_are_bitwise_identical_to_absent_keys(modulation: str) -> None:
    implicit = _run(_cfg(modulation))
    explicit_cfg = _cfg(modulation, warmup_symbols=0)
    explicit_cfg["transport"] = {"boundary": "free_space"}
    explicit = _run(explicit_cfg)

    _assert_identical(explicit, implicit)


# ---------------------------------------------------------------------------
# 1. Reflecting plane
# ---------------------------------------------------------------------------

GATE_SIDE_UM = 200.0
OBSERVER_ORDER = 12


def _transport_cfg(*, observer: str, boundary: str | None, burst_shape: str = "rect") -> dict:
    cfg = {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": burst_shape,
        "gamma_shape_k": 2.0,
        "gamma_scale_theta": 5.0e-3,
        "neurotransmitters": {"DA": {"D_m2_s": 4.9e-10, "lambda": 1.6}},
        "transport": {"observer_model": observer},
    }
    if observer == "square_area_average":
        cfg["transport"].update(
            {"gate_side_um": GATE_SIDE_UM, "observer_quadrature_order": OBSERVER_ORDER}
        )
    if boundary is not None:
        cfg["transport"]["boundary"] = boundary
    return cfg


@pytest.mark.parametrize("observer", ["point", "square_area_average"])
@pytest.mark.parametrize("burst_shape", ["rect", "instant", "gamma"])
def test_reflecting_plane_doubles_gate_concentration_exactly(observer: str, burst_shape: str) -> None:
    t_vec = np.array([-0.5, 0.0, 0.05, 0.2, 1.0, 5.0, 20.0, 60.0], dtype=float)
    free = _transport_cfg(observer=observer, boundary=None, burst_shape=burst_shape)
    explicit_free = _transport_cfg(observer=observer, boundary="free_space", burst_shape=burst_shape)
    reflecting = _transport_cfg(
        observer=observer, boundary="reflecting_plane", burst_shape=burst_shape
    )
    nm, r = 6137.0, 45.0e-6

    # The image doubles every quadrature weight, so the factor is exactly two.
    scalar_free = transport.finite_burst_concentration(nm, r, t_vec, free, "DA")
    scalar_reflecting = transport.finite_burst_concentration(nm, r, t_vec, reflecting, "DA")
    np.testing.assert_array_equal(
        transport.finite_burst_concentration(nm, r, t_vec, explicit_free, "DA"), scalar_free
    )
    assert np.all(scalar_free[t_vec > 0.0] > 0.0)
    np.testing.assert_array_equal(scalar_reflecting, 2.0 * scalar_free)

    nm_array = np.array([nm, 0.5 * nm, 3.0 * nm])
    batch_free = transport.finite_burst_concentration_batch(
        nm_array, np.array([r, 0.8 * r, 1.4 * r]), t_vec, free, "DA"
    )
    batch_reflecting = transport.finite_burst_concentration_batch(
        nm_array, np.array([r, 0.8 * r, 1.4 * r]), t_vec, reflecting, "DA"
    )
    np.testing.assert_array_equal(batch_reflecting, 2.0 * batch_free)

    offsets = np.array([2.0, 4.0, 6.0])
    history_free = transport.finite_burst_concentration_batch_time(
        nm_array, r, t_vec, offsets, free, "DA"
    )
    history_reflecting = transport.finite_burst_concentration_batch_time(
        nm_array, r, t_vec, offsets, reflecting, "DA"
    )
    assert np.all(history_free > 0.0)
    np.testing.assert_array_equal(history_reflecting, 2.0 * history_free)


def _observer_nodes(observer: str) -> tuple[np.ndarray, np.ndarray]:
    """Observer nodes in the gate plane z = 0 and their area weights (sum one)."""

    if observer == "point":
        return np.zeros((1, 3)), np.array([1.0])
    side = GATE_SIDE_UM * 1e-6
    abscissae, weights_1d = np.polynomial.legendre.leggauss(OBSERVER_ORDER)
    grid_x, grid_y = np.meshgrid(0.5 * side * abscissae, 0.5 * side * abscissae, indexing="ij")
    nodes = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)])
    weights = (0.25 * weights_1d[:, None] * weights_1d[None, :]).ravel()
    return nodes, weights


def _point_source_density(
    nodes: np.ndarray, source: np.ndarray, age_s: np.ndarray, *, d_free: float, lam: float
) -> np.ndarray:
    """Restricted-space number density per molecule, written out without the engine.

    Returns shape ``(n_nodes, n_ages)`` for an instantaneous release at
    ``source`` (volume fraction 0.2, tortuosity ``lam``, clearance 0.01 / s).
    """

    alpha, k_clear = 0.2, 0.01
    d_eff = d_free / lam**2
    distance_sq = np.sum((nodes - source) ** 2, axis=1)[:, None]
    age = np.asarray(age_s, dtype=float)[None, :]
    return np.exp(-distance_sq / (4.0 * d_eff * age) - k_clear * age) / (
        alpha * (4.0 * np.pi * d_eff * age) ** 1.5
    )


def _rectangular_release_density(
    nodes: np.ndarray, source: np.ndarray, t_vec: np.ndarray, *, nm: float, release_s: float
) -> np.ndarray:
    """Average the point-source density over the release interval (Gauss-Legendre in age)."""

    abscissae, weights = np.polynomial.legendre.leggauss(48)
    out = np.zeros((len(nodes), len(t_vec)))
    for index, t in enumerate(t_vec):
        lower, upper = max(t - release_s, 0.0), t
        ages = 0.5 * (upper - lower) * abscissae + 0.5 * (upper + lower)
        density = _point_source_density(nodes, source, ages, d_free=4.9e-10, lam=1.6)
        out[:, index] = (nm / release_s) * 0.5 * (upper - lower) * (density @ weights)
    return out


@pytest.mark.parametrize("observer", ["point", "square_area_average"])
@pytest.mark.parametrize("burst_shape", ["rect", "instant"])
def test_reflecting_plane_equals_an_independent_real_plus_image_source_sum(
    observer: str, burst_shape: str
) -> None:
    """The source sits at height r above the gate plane, its image at -r below it."""

    r, nm = 45.0e-6, 6137.0
    t_vec = np.array([0.03, 0.3, 1.0, 4.0, 15.0, 60.0], dtype=float)
    nodes, node_weights = _observer_nodes(observer)
    source = np.array([0.0, 0.0, r])
    image = np.array([0.0, 0.0, -r])

    def density(origin: np.ndarray) -> np.ndarray:
        if burst_shape == "instant":
            return nm * _point_source_density(nodes, origin, t_vec, d_free=4.9e-10, lam=1.6)
        return _rectangular_release_density(nodes, origin, t_vec, nm=nm, release_s=10.0e-3)

    real_only = node_weights @ density(source)
    real_and_image = node_weights @ (density(source) + density(image))

    to_number_density = AVOGADRO * 1000.0
    free = transport.finite_burst_concentration(
        nm, r, t_vec, _transport_cfg(observer=observer, boundary=None, burst_shape=burst_shape), "DA"
    )
    reflecting = transport.finite_burst_concentration(
        nm,
        r,
        t_vec,
        _transport_cfg(observer=observer, boundary="reflecting_plane", burst_shape=burst_shape),
        "DA",
    )
    np.testing.assert_allclose(free * to_number_density, real_only, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(reflecting * to_number_density, real_and_image, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("observer", ["point", "square_area_average"])
def test_image_construction_matches_an_explicit_two_source_sum(observer: str) -> None:
    """Sum the real source and its mirror image node by node in 3-D coordinates."""

    r = 45.0e-6
    d_free, lam, alpha, k_clear = 4.9e-10, 1.6, 0.2, 0.01
    t_vec = np.array([0.05, 0.3, 1.0, 4.0, 15.0, 60.0], dtype=float)
    cfg = _transport_cfg(observer=observer, boundary="reflecting_plane", burst_shape="instant")

    nodes, node_weights = _observer_nodes(observer)
    source = np.array([0.0, 0.0, r])
    image = np.array([0.0, 0.0, -r])

    def field(points: np.ndarray, origin: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(points - origin, axis=1)
        return np.array(
            [
                transport.greens_function_3d_vectorized(float(d), t_vec, d_free, lam, alpha, k_clear)
                for d in distances
            ]
        )

    explicit = node_weights @ (field(nodes, source) + field(nodes, image))

    # The shared helper carries the image through doubled quadrature weights.
    distances, weights = transport._observer_radial_distances(r, cfg)
    assert math.isclose(float(np.sum(weights)), 2.0, rel_tol=1e-14)
    helper = sum(
        weight * transport.greens_function_3d_vectorized(float(d), t_vec, d_free, lam, alpha, k_clear)
        for d, weight in zip(distances, weights)
    )
    np.testing.assert_allclose(helper, explicit, rtol=1e-12, atol=0.0)

    # The concentration of a unit instantaneous release gives the same field.
    concentration = transport.finite_burst_concentration(1.0, r, t_vec, cfg, "DA") * (AVOGADRO * 1000)
    np.testing.assert_allclose(concentration, explicit, rtol=1e-12, atol=0.0)

    # The pair satisfies the no-flux condition at the plane; one source does not.
    step = 1.0e-7
    above = nodes + np.array([0.0, 0.0, step])
    below = nodes - np.array([0.0, 0.0, step])
    pair_gradient = (
        field(above, source) + field(above, image) - field(below, source) - field(below, image)
    )
    single_gradient = field(above, source) - field(below, source)
    scale = np.max(np.abs(single_gradient))
    assert scale > 0.0
    assert np.max(np.abs(pair_gradient)) <= 1e-9 * scale


@pytest.mark.parametrize("observer", ["point", "square_area_average"])
def test_reflecting_plane_doubles_isi_history_and_window_coefficients_exactly(observer: str) -> None:
    free = _cfg("Hybrid")
    reflecting = _cfg("Hybrid")
    free["transport"] = {"observer_model": observer}
    reflecting["transport"] = {"observer_model": observer, "boundary": "reflecting_plane"}
    if observer == "square_area_average":
        for cfg in (free, reflecting):
            cfg["transport"].update({"gate_side_um": GATE_SIDE_UM, "observer_quadrature_order": 8})
    t_vec = np.arange(0, 40, dtype=float) * DT_S
    history = [(0, 3.0e5), (3, 4.1e5), (1, 2.2e5), (2, 3.7e5)]

    isi_free = pipeline._calculate_isi_vectorized(history, t_vec, free, 45e-6, 45e-6, 45e-6)
    isi_reflecting = pipeline._calculate_isi_vectorized(
        history, t_vec, reflecting, 45e-6, 45e-6, 45e-6
    )
    for channel_free, channel_reflecting in zip(isi_free[:2], isi_reflecting[:2]):
        assert np.all(channel_free > 0.0)
        np.testing.assert_array_equal(channel_reflecting, 2.0 * channel_free)

    h_free = window_coefficients(45e-6, 2.0, 1.2, free, k_max=6, stop_early=False)
    h_reflecting = window_coefficients(45e-6, 2.0, 1.2, reflecting, k_max=6, stop_early=False)
    assert np.all(h_free > 0.0)
    np.testing.assert_array_equal(h_reflecting, 2.0 * h_free)


@pytest.mark.parametrize("modulation", ["MoSK", "CSK"])
def test_reflecting_plane_doubles_low_occupancy_decision_charges(modulation: str) -> None:
    def deterministic_cfg(boundary: str) -> dict:
        cfg = _cfg(modulation, Nm_per_symbol=2000, enable_molecular_noise=False)
        cfg["sim"]["deterministic_mode"] = True
        cfg["transport"] = {"boundary": boundary}
        return cfg

    free = _run(deterministic_cfg("free_space"))
    reflecting = _run(deterministic_cfg("reflecting_plane"))
    assert reflecting["transport_boundary"] == "reflecting_plane"
    assert free["symbols_tx"] == reflecting["symbols_tx"]

    # Binding is nonlinear in concentration, so the charge is only nearly doubled.
    for q_free, q_reflecting in zip(_charges(free), _charges(reflecting)):
        if modulation == "MoSK" or np.any(q_free != 0.0):
            assert np.max(np.abs(q_free)) > 0.0
        np.testing.assert_allclose(q_reflecting, 2.0 * q_free, rtol=2e-3, atol=0.0)


def test_transport_boundary_rejects_unknown_values() -> None:
    cfg = _transport_cfg(observer="point", boundary="absorbing_plane")
    with pytest.raises(ValueError, match="transport.boundary must be one of"):
        transport.finite_burst_concentration(1.0, 45e-6, np.array([1.0]), cfg, "DA")

    run_cfg = _cfg("MoSK")
    run_cfg["transport"] = {"boundary": "mirror"}
    with pytest.raises(ValueError, match="transport.boundary must be one of"):
        pipeline.run_sequence(run_cfg)


# ---------------------------------------------------------------------------
# 2. Readout window with a start offset
# ---------------------------------------------------------------------------

_WINDOW_METADATA_KEYS = (
    "electrical_noise_window_anchor",
    "detection_window_anchor",
    "detection_window_start_s",
)


def _calibration_payload(cfg: dict, modulation: str) -> dict:
    """Class statistics collected by the analysis layer from one engine run."""

    symbols = [0, 1] * 8 if modulation == "MoSK" else [0, 1, 2, 3] * 4
    payload = run_calibration_symbols(
        copy.deepcopy(cfg), 0, modulation, tx_symbols=symbols, return_by_symbol=True
    )
    assert payload is not None
    return payload


@pytest.mark.parametrize("modulation", MODULATIONS)
def test_offset_window_at_symbol_tail_is_bitwise_equal_to_fixed_tail(modulation: str) -> None:
    tail_cfg = _window_cfg(modulation, "tail")
    offset_cfg = _window_cfg(modulation, "offset", SYMBOL_PERIOD_S - WINDOW_S)

    tail = _run(tail_cfg)
    offset = _run(offset_cfg)

    assert offset["electrical_noise_window_anchor"] == "offset"
    assert offset["detection_window_anchor"] == "offset"
    assert offset["detection_window_start_s"] == SYMBOL_PERIOD_S - WINDOW_S
    assert tail["electrical_noise_window_anchor"] == "tail"
    # Charges, decisions, class statistics, sigma normalisers and error counts.
    _assert_identical(
        _without(offset, *_WINDOW_METADATA_KEYS), _without(tail, *_WINDOW_METADATA_KEYS)
    )
    _assert_identical(
        _calibration_payload(offset_cfg, modulation), _calibration_payload(tail_cfg, modulation)
    )


@pytest.mark.parametrize("modulation", MODULATIONS)
def test_offset_window_at_zero_is_bitwise_equal_to_fixed_start_without_noise(
    modulation: str,
) -> None:
    def deterministic(cfg: dict) -> dict:
        cfg["sim"]["deterministic_mode"] = True
        return cfg

    start = _run(deterministic(_window_cfg(modulation, "start")))
    offset = _run(deterministic(_window_cfg(modulation, "offset", 0.0)))

    assert np.max(np.abs(_charges(start)[0])) > 0.0
    _assert_identical(
        _without(offset, *_WINDOW_METADATA_KEYS), _without(start, *_WINDOW_METADATA_KEYS)
    )


def test_offset_window_at_zero_moves_only_the_noise_interval_relative_to_fixed_start() -> None:
    """``fixed/start`` keeps the tail noise charge; ``offset`` integrates both in one interval.

    The molecular signal is identical, so the charge difference between the two
    configurations is the difference between the noise charges of the head and
    tail intervals of the same continuous record.
    """

    start_cfg = _window_cfg("MoSK", "start", use_control_channel=False)
    offset_cfg = _window_cfg("MoSK", "offset", 0.0, use_control_channel=False)
    start = _run(start_cfg)
    offset = _run(offset_cfg)
    assert start["symbols_tx"] == offset["symbols_tx"]

    resolved = copy.deepcopy(offset_cfg)
    pipeline._resolve_decision_window(resolved, SYMBOL_PERIOD_S, DT_S)
    spec, _ = pipeline._build_electrical_psd_spec(resolved)
    correlations = pipeline._resolve_component_correlation_matrices(resolved)

    def noise(window_start_s: float | None) -> np.ndarray:
        rng_electrical = pipeline._spawn_sequence_rngs(resolved["pipeline"]["random_seed"])[3]
        return generate_sequence_noise_charges(
            spec,
            n_symbols=SEQUENCE_LENGTH,
            symbol_duration_s=SYMBOL_PERIOD_S,
            decision_window_s=WINDOW_S,
            sample_rate_hz=200.0,
            correlations=correlations,
            rng=rng_electrical,
            window_start_s=window_start_s,
        ).total_charges_C

    head, tail = noise(0.0), noise(None)
    assert np.max(np.abs(head - tail)) > 0.0
    for channel, (q_offset, q_start) in enumerate(zip(_charges(offset), _charges(start))):
        scale = np.max(np.abs(q_start))
        np.testing.assert_allclose(
            q_offset - q_start,
            head[:, channel] - tail[:, channel],
            rtol=0.0,
            atol=1e-9 * scale,
        )


def _replayed_window_charges(
    resolved_cfg: dict,
    symbols_tx: list[int],
    *,
    start_s: float,
    window_s: float,
    subtract_ctrl: bool,
) -> tuple[list[float], list[float], int]:
    """Integrate the noise-free currents over ``[start, start + W)`` directly."""

    replay = copy.deepcopy(resolved_cfg)
    dt = float(replay["sim"]["dt_s"])
    period = float(replay["pipeline"]["symbol_period_s"])
    release_rng = np.random.default_rng(0)
    binding_state = {"DA": 0, "SERO": 0, "CTRL": 0}
    history: list[tuple[int, float]] = []
    time_s = np.arange(int(round(period / dt)), dtype=float) * dt
    in_window = (time_s > start_s - 0.5 * dt) & (time_s < start_s + window_s - 0.5 * dt)

    charge_da, charge_sero = [], []
    for symbol in symbols_tx:
        i_da, i_sero, i_ctrl, nm_realised, _ = pipeline._single_symbol_currents(
            int(symbol),
            history,
            replay,
            release_rng,
            binding_state=binding_state,
            binding_rng=release_rng,
            include_electrical_noise=False,
        )
        history.append((int(symbol), nm_realised))
        sig_da = i_da - i_ctrl if subtract_ctrl else i_da
        sig_sero = i_sero - i_ctrl if subtract_ctrl else i_sero
        charge_da.append(float(np.sum(sig_da[in_window]) * dt))
        charge_sero.append(float(np.sum(sig_sero[in_window]) * dt))
    return charge_da, charge_sero, int(np.count_nonzero(in_window))


@pytest.mark.parametrize("modulation", ["MoSK", "CSK"])
def test_offset_window_charge_equals_direct_integral_of_the_noise_free_current(
    modulation: str,
) -> None:
    start_s = 0.6
    cfg = _window_cfg(modulation, "offset", start_s, enable_molecular_noise=False)
    cfg["sim"]["deterministic_mode"] = True
    work = copy.deepcopy(cfg)
    result = pipeline.run_sequence(work)
    q_da, q_sero = _charges(result)

    expected_da, expected_sero, n_window = _replayed_window_charges(
        work,
        result["symbols_tx"],
        start_s=start_s,
        window_s=WINDOW_S,
        subtract_ctrl=modulation != "MoSK",
    )
    assert n_window == int(round(WINDOW_S / DT_S))
    assert np.max(np.abs(expected_da)) > 0.0
    np.testing.assert_allclose(q_da, expected_da, rtol=1e-10, atol=1e-12 * float(np.max(np.abs(expected_da))))
    np.testing.assert_allclose(
        q_sero, expected_sero, rtol=1e-10, atol=1e-12 * float(np.max(np.abs(expected_sero)))
    )

    # The same window placed at the symbol tail gives a different charge.
    tail = _run({**cfg, "detection": {**cfg["detection"], "decision_window_start_s": 1.0}})
    assert np.max(np.abs(_charges(tail)[0] - q_da)) > 1e-3 * np.max(np.abs(q_da))


@pytest.mark.parametrize("modulation", MODULATIONS)
@pytest.mark.parametrize("start_s", [0.0, 0.6, SYMBOL_PERIOD_S - WINDOW_S])
def test_offset_window_charge_equals_current_and_electrical_noise_summed_over_the_window(
    modulation: str, start_s: float
) -> None:
    """Rebuild every constellation charge from the molecular-grid current and the noise record.

    Molecular and electrical noise are both on. The replay draws from the same
    per-sequence random streams as the engine, sums the current over
    ``[start, start + W)`` on the molecular grid and adds the electrical-noise
    charge summed over the same interval of one continuous noise record.
    """

    length = 6
    cfg = _window_cfg(modulation, "offset", start_s, sequence_length=length)
    work = copy.deepcopy(cfg)
    result = pipeline.run_sequence(work)
    q_da, q_sero = _charges(result)
    assert result["detection_window_start_s"] == pytest.approx(start_s, rel=0.0, abs=1e-12)

    _, rng_release, rng_binding, rng_electrical = pipeline._spawn_sequence_rngs(
        work["pipeline"]["random_seed"]
    )
    sample_rate = float(work["noise"]["sample_rate_Hz"])
    spec, _ = pipeline._build_electrical_psd_spec(work)
    record = generate_continuous_noise(
        spec,
        duration_s=length * SYMBOL_PERIOD_S,
        sample_rate_hz=sample_rate,
        correlations=pipeline._resolve_component_correlation_matrices(work),
        rng=rng_electrical,
    ).total_A
    per_symbol = int(round(SYMBOL_PERIOD_S * sample_rate))
    window = int(round(WINDOW_S * sample_rate))

    def noise_charges(first_sample: int) -> np.ndarray:
        return np.array(
            [
                np.sum(record[:, k * per_symbol + first_sample : k * per_symbol + first_sample + window], axis=1)
                / sample_rate
                for k in range(length)
            ]
        )

    noise = noise_charges(int(round(start_s * sample_rate)))
    gain = float(result["ctrl_reference_gain"])
    subtract = modulation != "MoSK"
    first, last = int(round(start_s / DT_S)), int(round((start_s + WINDOW_S) / DT_S))
    binding_state = {"DA": 0, "SERO": 0, "CTRL": 0}
    history: list[tuple[int, float]] = []
    expected_da, expected_sero, signal_da = [], [], []
    for k, symbol in enumerate(result["symbols_tx"]):
        i_da, i_sero, i_ctrl, nm_realised, _ = pipeline._single_symbol_currents(
            int(symbol),
            history,
            work,
            rng_release,
            binding_state=binding_state,
            binding_rng=rng_binding,
            include_electrical_noise=False,
        )
        history.append((int(symbol), nm_realised))
        if subtract:
            sig_da, sig_sero = i_da - gain * i_ctrl, i_sero - gain * i_ctrl
            n_da, n_sero = noise[k, 0] - gain * noise[k, 2], noise[k, 1] - gain * noise[k, 2]
        else:
            sig_da, sig_sero = i_da, i_sero
            n_da, n_sero = noise[k, 0], noise[k, 1]
        signal_da.append(np.sum(sig_da[first:last]) * DT_S)
        expected_da.append(signal_da[-1] + n_da)
        expected_sero.append(np.sum(sig_sero[first:last]) * DT_S + n_sero)

    scale = max(np.max(np.abs(q_da)), np.max(np.abs(q_sero)))
    assert np.max(np.abs(signal_da)) > 0.0
    assert np.max(np.abs(noise[:, :2])) > 1e-6 * scale
    np.testing.assert_allclose(q_da, expected_da, rtol=0.0, atol=1e-12 * scale)
    np.testing.assert_allclose(q_sero, expected_sero, rtol=0.0, atol=1e-12 * scale)
    if start_s != SYMBOL_PERIOD_S - WINDOW_S:
        # The noise of the tail interval would not reproduce the charges.
        tail_noise = noise_charges(per_symbol - window)
        assert np.max(np.abs(tail_noise[:, :2] - noise[:, :2])) > 1e-6 * scale


def test_offset_window_integrates_every_grid_sample_of_the_window() -> None:
    """A 0.58 s window at dt = 0.01 s has 58 samples, although 0.58 / 0.01 < 58."""

    dt, period, window_s, start_s = 0.01, 1.0, 0.58, 0.3
    assert int(window_s / dt) == 57
    cfg = _cfg("MoSK", enable_molecular_noise=False, symbol_period_s=period, sequence_length=6)
    cfg["sim"].update({"dt_s": dt, "deterministic_mode": True})
    cfg["detection"] = {
        "decision_window_policy": "fixed",
        "decision_window_s": window_s,
        "decision_window_anchor": "offset",
        "decision_window_start_s": start_s,
    }
    work = copy.deepcopy(cfg)
    result = pipeline.run_sequence(work)
    q_da, q_sero = _charges(result)

    expected_da, expected_sero, n_window = _replayed_window_charges(
        work, result["symbols_tx"], start_s=start_s, window_s=window_s, subtract_ctrl=False
    )
    assert n_window == 58
    assert result["detection_window_samples"] == 58
    assert np.max(np.abs(expected_da)) > 0.0
    np.testing.assert_allclose(q_da, expected_da, rtol=1e-10, atol=1e-12 * float(np.max(np.abs(expected_da))))
    np.testing.assert_allclose(
        q_sero, expected_sero, rtol=1e-10, atol=1e-12 * float(np.max(np.abs(expected_sero)))
    )


def _noise_spec() -> OneSidedPSDSpec:
    return OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=(2.0e-24, 8.0e-24, 4.5e-24),
        flicker_coefficient_A2=(3.0e-25, 1.0e-25, 2.0e-25),
        drift_coefficient_A2_Hz=(4.0e-27, 2.0e-27, 1.0e-27),
        bandwidth_hz=80.0,
        low_frequency_cutoff_hz=0.5,
    )


def test_offset_noise_charges_select_the_requested_interval_of_each_symbol() -> None:
    spec = _noise_spec()
    kwargs = dict(n_symbols=6, symbol_duration_s=0.5, decision_window_s=0.2, sample_rate_hz=200.0)

    tail = generate_sequence_noise_charges(spec, rng=31, **kwargs)
    default = generate_sequence_noise_charges(spec, rng=31, window_start_s=None, **kwargs)
    at_tail = generate_sequence_noise_charges(spec, rng=31, window_start_s=0.3, **kwargs)
    middle = generate_sequence_noise_charges(spec, rng=31, window_start_s=0.1, **kwargs)

    np.testing.assert_array_equal(default.total_charges_C, tail.total_charges_C)
    np.testing.assert_array_equal(at_tail.total_charges_C, tail.total_charges_C)
    for name in NOISE_COMPONENTS:
        np.testing.assert_array_equal(
            at_tail.component_charges_C[name], tail.component_charges_C[name]
        )

    # Same draws, different interval: compare with the retained record.
    record = generate_continuous_noise(spec, duration_s=3.0, sample_rate_hz=200.0, rng=31)
    per_symbol = record.total_A.reshape(3, 6, 100)
    expected = np.sum(per_symbol[:, :, 20:60], axis=2).T / 200.0
    np.testing.assert_allclose(
        middle.total_charges_C, expected, rtol=1e-10, atol=1e-12 * float(np.max(np.abs(expected)))
    )
    np.testing.assert_array_equal(
        extract_offset_window_charges(
            record.total_A,
            sample_rate_hz=200.0,
            symbol_duration_s=0.5,
            decision_window_s=0.2,
            window_start_s=0.3,
        ),
        extract_tail_window_charges(
            record.total_A, sample_rate_hz=200.0, symbol_duration_s=0.5, decision_window_s=0.2
        ),
    )

    with pytest.raises(ValueError, match="window_start_s \\+ decision_window_s"):
        generate_sequence_noise_charges(spec, rng=31, window_start_s=0.35, **kwargs)
    with pytest.raises(ValueError, match="window_start_s must contain an integer"):
        generate_sequence_noise_charges(spec, rng=31, window_start_s=0.1025, **kwargs)
    with pytest.raises(ValueError, match="window_start_s must be finite and nonnegative"):
        generate_sequence_noise_charges(spec, rng=31, window_start_s=-0.1, **kwargs)


def test_offset_noise_charge_covariance_matches_the_psd_prediction() -> None:
    spec = OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=(2.0e-24, 8.0e-24, 4.5e-24),
        flicker_coefficient_A2=0.0,
        drift_coefficient_A2_Hz=0.0,
        bandwidth_hz=80.0,
        low_frequency_cutoff_hz=0.01,
    )
    correlation = np.array([[1.0, 0.6, 0.2], [0.6, 1.0, 0.3], [0.2, 0.3, 1.0]])
    window_s = 0.05
    charges = generate_sequence_noise_charges(
        spec,
        n_symbols=8192,
        symbol_duration_s=0.1,
        decision_window_s=window_s,
        sample_rate_hz=200.0,
        correlations={"thermal": correlation},
        rng=9173,
        window_start_s=0.02,
    ).total_charges_C

    measured = np.cov(charges, rowvar=False, ddof=1)
    predicted = analytical_charge_covariances(
        spec, decision_window_s=window_s, correlations={"thermal": correlation}
    )["total"]

    # 8192 nearly independent symbols: the variance estimate has a 1.6 % standard error.
    np.testing.assert_allclose(np.diag(measured), np.diag(predicted), rtol=0.08, atol=0.0)
    scale = np.sqrt(np.diag(predicted)[:, None] * np.diag(predicted)[None, :])
    np.testing.assert_allclose(measured / scale, predicted / scale, rtol=0.0, atol=0.05)


def test_offset_window_keeps_sigma_and_isi_helpers_consistent() -> None:
    tail_cfg = _window_cfg("CSK", "tail")
    offset_cfg = _window_cfg("CSK", "offset", SYMBOL_PERIOD_S - WINDOW_S)
    for cfg in (tail_cfg, offset_cfg):
        cfg["pipeline"].pop("isi_memory_symbols")

    assert pipeline._resolve_isi_memory_symbols(offset_cfg) == pipeline._resolve_isi_memory_symbols(
        tail_cfg
    )
    assert offset_cfg["detection"]["decision_window_start_samples"] == 20
    assert offset_cfg["detection"]["decision_window_start_s"] == 1.0

    h_tail = window_coefficients(45e-6, 2.0, 1.0, tail_cfg, k_max=5, stop_early=False)
    h_same = window_coefficients(
        45e-6, 2.0, 1.0, tail_cfg, k_max=5, stop_early=False, window_start_s=1.0
    )
    h_early = window_coefficients(
        45e-6, 2.0, 1.0, tail_cfg, k_max=5, stop_early=False, window_start_s=0.0
    )
    np.testing.assert_array_equal(h_same, h_tail)
    assert h_early[0] < h_tail[0]

    # Moving the window changes the cached automatic-depth signature.
    early_cfg = _window_cfg("CSK", "offset", 0.0)
    early_cfg["pipeline"].pop("isi_memory_symbols")
    pipeline._resolve_isi_memory_symbols(early_cfg)
    assert (
        early_cfg["pipeline"]["_isi_memory_auto_signature"]
        != offset_cfg["pipeline"]["_isi_memory_auto_signature"]
    )

    trace = np.arange(40, dtype=float)
    assert integrate_current(trace, DT_S, 1.0, anchor="offset", start_s=0.5) == pytest.approx(
        DT_S * float(np.sum(trace[10:30]))
    )
    assert integrate_current(trace, DT_S, 1.0, anchor="offset", start_s=1.0) == integrate_current(
        trace, DT_S, 1.0, anchor="tail"
    )


def test_only_the_offset_anchor_changes_calls_into_noise_and_isi_helpers(monkeypatch) -> None:
    """Existing anchors must call the shared helpers with their original arguments."""

    noise_kwargs: list[set[str]] = []
    coefficient_kwargs: list[set[str]] = []
    original_noise = pipeline.generate_sequence_noise_charges
    original_coefficients = isi_analytic.window_coefficients

    def recording_noise(spec, **kwargs):
        noise_kwargs.append(set(kwargs))
        return original_noise(spec, **kwargs)

    def recording_coefficients(*args, **kwargs):
        coefficient_kwargs.append(set(kwargs))
        return original_coefficients(*args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_sequence_noise_charges", recording_noise)
    monkeypatch.setattr(isi_analytic, "window_coefficients", recording_coefficients)

    for anchor, start_s in (("tail", None), ("start", None), ("offset", 0.5)):
        cfg = _window_cfg("MoSK", anchor, start_s, sequence_length=4)
        cfg["pipeline"].pop("isi_memory_symbols")
        pipeline.run_sequence(cfg)

    assert [("window_start_s" in kwargs) for kwargs in noise_kwargs] == [False, False, True]
    assert coefficient_kwargs
    flags = ["window_start_s" in kwargs for kwargs in coefficient_kwargs]
    per_run = len(flags) // 3
    assert flags == [False] * (2 * per_run) + [True] * per_run


def _detection_error(detection_updates: dict, noise_updates: dict | None = None) -> str:
    cfg = _window_cfg("MoSK", "offset", 0.5)
    cfg["detection"].update(detection_updates)
    for key in [key for key, value in cfg["detection"].items() if value is None]:
        cfg["detection"].pop(key)
    cfg["noise"].update(noise_updates or {})
    with pytest.raises(ValueError) as excinfo:
        pipeline.run_sequence(cfg)
    return str(excinfo.value)


def test_offset_window_validation_errors() -> None:
    assert "decision_window_start_s is required" in _detection_error(
        {"decision_window_start_s": None}
    )
    assert "finite non-negative" in _detection_error({"decision_window_start_s": -0.5})
    assert "finite non-negative" in _detection_error({"decision_window_start_s": "soon"})
    # Start or window off the molecular grid sim.dt_s.
    assert "integer multiple of sim.dt_s" in _detection_error({"decision_window_start_s": 0.52})
    message = _detection_error({"decision_window_s": 0.97})
    assert "detection.decision_window_s / sim.dt_s" in message
    assert "integer multiple of sim.dt_s" in message
    # The window must end within the symbol.
    assert "must not exceed pipeline.symbol_period_s" in _detection_error(
        {"decision_window_start_s": 1.05}
    )
    assert "must not exceed pipeline.symbol_period_s" in _detection_error(
        {"decision_window_start_s": 0.0, "decision_window_s": 2.5}
    )
    # Start or window off the electrical grid noise.sample_rate_Hz.
    assert "integer number of electrical samples" in _detection_error(
        {"decision_window_start_s": 0.05}, {"sample_rate_Hz": 250.0}
    )
    assert "integer number of electrical samples" in _detection_error(
        {"decision_window_start_s": 0.0, "decision_window_s": 0.85}, {"sample_rate_Hz": 250.0}
    )
    assert "requires detection.decision_window_policy: fixed" in _detection_error(
        {"decision_window_policy": "fraction_of_ts"}
    )
    assert "uses detection.decision_window_s exactly" in _detection_error(
        {"decision_window_s": 0.5}
    )
    assert "only used with detection.decision_window_anchor: offset" in _detection_error(
        {"decision_window_anchor": "tail"}
    )


# ---------------------------------------------------------------------------
# 3. Warm-up symbols
# ---------------------------------------------------------------------------

WARMUP = 7


@pytest.mark.parametrize("modulation", MODULATIONS)
def test_warmup_keeps_the_simulation_and_rescopes_error_counting(modulation: str) -> None:
    full_cfg = _cfg(modulation)
    warm_cfg = _cfg(modulation, warmup_symbols=WARMUP)
    full_work, warm_work = copy.deepcopy(full_cfg), copy.deepcopy(warm_cfg)
    full = pipeline.run_sequence(full_work)
    warm = pipeline.run_sequence(warm_work)

    # The warm-up symbols are simulated as usual and stay in the per-symbol arrays.
    assert warm["warmup_symbols"] == WARMUP
    assert warm["sequence_length"] == SEQUENCE_LENGTH
    assert warm["scored_symbols"] == SEQUENCE_LENGTH - WARMUP
    for key in ("symbols_tx", "symbols_rx", "constellation_points"):
        assert len(warm[key]) == SEQUENCE_LENGTH
        _assert_identical(warm[key], full[key], key)
    for key in ("mosk_stats_raw", "mosk_stats_zscore", "mosk_stats_whitened"):
        _assert_identical(warm[key], full[key], key)

    tx = np.asarray(warm["symbols_tx"])
    rx = np.asarray(warm["symbols_rx"])
    scored = np.arange(SEQUENCE_LENGTH) >= WARMUP
    expected_errors = int(np.count_nonzero(tx[scored] != rx[scored]))
    assert int(np.count_nonzero(tx != rx)) == full["errors"]
    assert warm["errors"] == expected_errors
    assert warm["SER"] == expected_errors / (SEQUENCE_LENGTH - WARMUP)
    assert warm["ser"] == warm["SER"]

    # The ISI diagnostic is summarised over the scored symbols only.
    ratios = full_work["_metrics"]["isi_ratio_values"]
    assert len(ratios) == SEQUENCE_LENGTH
    assert warm["isi_ratio_mean"] == float(np.mean(ratios[WARMUP:]))
    assert warm["isi_ratio_median"] == float(np.median(ratios[WARMUP:]))

    if modulation == "MoSK":
        z = np.asarray(full["mosk_stats_zscore"])
        assert warm["stats_da"] == [float(v) for v in z[scored & (tx == 0)]]
        assert warm["stats_sero"] == [float(v) for v in z[scored & (tx == 1)]]
        assert len(warm["stats_charge_da"]) == int(np.count_nonzero(scored & (tx == 0)))
        assert len(warm["stats_charge_sero"]) == int(np.count_nonzero(scored & (tx == 1)))

    if modulation == "CSK":
        for level in range(4):
            indices = np.flatnonzero(tx == level)
            kept = [v for v, i in zip(full["stats_csk_levels"][level], indices) if i >= WARMUP]
            assert warm["stats_csk_levels"][level] == kept
            if kept:
                assert warm["csk_level_stats"][level] == _running_summary(kept)
            else:
                assert level not in warm["csk_level_stats"]

    if modulation == "Hybrid":
        mol_tx, amp_tx = tx >> 1, tx & 1
        mol_rx, amp_rx = rx >> 1, rx & 1
        mosk_errors = int(np.count_nonzero(scored & (mol_tx != mol_rx)))
        mosk_correct = int(np.count_nonzero(scored & (mol_tx == mol_rx)))
        csk_errors = int(np.count_nonzero(scored & (mol_tx == mol_rx) & (amp_tx != amp_rx)))
        assert warm["subsymbol_errors"] == {"mosk": mosk_errors, "csk": csk_errors}
        assert warm["n_mosk_correct"] == mosk_correct
        n_scored = SEQUENCE_LENGTH - WARMUP
        assert warm["mosk_ser"] == mosk_errors / n_scored
        assert warm["csk_ser"] == csk_errors / n_scored
        assert warm["mosk_exposure_frac"] == mosk_correct / n_scored
        for mol_bit, mol in enumerate(("DA", "SERO")):
            for amp in (0, 1):
                key = f"{mol}_{amp}"
                indices = np.flatnonzero((mol_tx == mol_bit) & (amp_tx == amp))
                for name in (
                    "hybrid_identity_stats_raw_by_class",
                    "hybrid_amplitude_stats_raw_by_class",
                ):
                    kept = [v for v, i in zip(full[name][key], indices) if i >= WARMUP]
                    assert warm[name][key] == kept
                kept_identity = warm["hybrid_identity_stats_raw_by_class"][key]
                if kept_identity:
                    assert warm["hybrid_mosk_stats"][key] == _running_summary(kept_identity)
                correct = int(
                    np.count_nonzero(
                        scored & (mol_tx == mol_bit) & (amp_tx == amp) & (mol_rx == mol_bit)
                    )
                )
                assert int(warm["hybrid_amp_stats"].get(key, {"count": 0})["count"]) == correct


@pytest.mark.parametrize("modulation", MODULATIONS)
def test_zero_warmup_is_bitwise_identical_to_the_default(modulation: str) -> None:
    _assert_identical(_run(_cfg(modulation, warmup_symbols=0)), _run(_cfg(modulation)))


def test_noise_only_statistics_exclude_the_warmup_symbols() -> None:
    result = _run(_cfg("MoSK", warmup_symbols=WARMUP, _noise_only_run=True, Nm_per_symbol=0))
    assert result["noise_sigma_sample_size"] == SEQUENCE_LENGTH - WARMUP
    assert result["warmup_symbols"] == WARMUP


@pytest.mark.parametrize(
    "value",
    [SEQUENCE_LENGTH, SEQUENCE_LENGTH + 5, -1, 2.5, "many", True, False],
)
def test_warmup_symbols_validation_errors(value: Any) -> None:
    cfg = _cfg("MoSK", warmup_symbols=value)
    with pytest.raises(ValueError, match="pipeline.warmup_symbols"):
        pipeline.run_sequence(cfg)


# ---------------------------------------------------------------------------
# Launch-time validation of the option keys
# ---------------------------------------------------------------------------


def test_launch_validation_accepts_the_option_keys() -> None:
    cfg = _window_cfg("CSK", "offset", 0.5, warmup_symbols=WARMUP)
    cfg["transport"] = {"boundary": "reflecting_plane"}
    validate_physical_config(cfg)
    validate_physical_config(_cfg("CSK"))


@pytest.mark.parametrize(
    ("section", "updates", "message"),
    [
        ("transport", {"boundary": "absorbing"}, "transport.boundary"),
        ("pipeline", {"warmup_symbols": -2}, "pipeline.warmup_symbols"),
        ("pipeline", {"warmup_symbols": 1.5}, "pipeline.warmup_symbols"),
        ("pipeline", {"warmup_symbols": SEQUENCE_LENGTH}, "pipeline.warmup_symbols"),
        ("detection", {"decision_window_start_s": -0.1}, "decision_window_start_s"),
        ("detection", {"decision_window_start_s": None}, "decision_window_start_s is required"),
        ("detection", {"decision_window_policy": "fraction_of_ts"}, "requires"),
        ("detection", {"decision_window_anchor": "tail"}, "only used with"),
    ],
)
def test_launch_validation_rejects_invalid_option_keys(
    section: str, updates: dict, message: str
) -> None:
    cfg = _window_cfg("CSK", "offset", 0.5)
    cfg.setdefault(section, {}).update(updates)
    with pytest.raises(ConfigValidationError, match=message):
        validate_physical_config(cfg)
