"""Regression tests for stochastic aptamer state transitions."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.mc_receiver.binding import (
    _two_state_transition_probabilities,
    bernoulli_binding,
    mean_binding,
)


def _binding_cfg(
    *,
    n_sites: int = 5000,
    dt_s: float = 0.35,
    k_on_M_s: float = 1.4,
    k_off_s: float = 0.6,
    irreversible: bool = False,
) -> dict:
    return {
        "N_apt": n_sites,
        "sim": {"dt_s": dt_s, "deterministic_mode": False},
        "binding": {
            "mode": "irreversible_capture" if irreversible else "reversible",
            "N_sites": n_sites,
        },
        "oect": {"gm_S": 0.005, "C_tot_F": 5e-8},
        "neurotransmitters": {
            "DA": {
                "k_on_M_s": k_on_M_s,
                "k_off_s": k_off_s,
                "q_eff_e": -1.0,
                "damkohler": 0.0,
            },
            "CTRL": {
                "k_on_M_s": 0.0,
                "k_off_s": 0.0,
                "q_eff_e": 0.0,
                "damkohler": 0.0,
            },
        },
    }


def test_transition_probabilities_cover_zero_and_irreversible_limits() -> None:
    p_on, p_off = _two_state_transition_probabilities(0.0, 0.0, 3.0)
    assert float(p_on) == 0.0
    assert float(p_off) == 0.0

    p_on, p_off = _two_state_transition_probabilities(2.0, 0.0, 0.4)
    assert float(p_on) == pytest.approx(-np.expm1(-0.8))
    assert float(p_off) == 0.0

    p_on, p_off = _two_state_transition_probabilities(0.0, 0.7, 0.4)
    assert float(p_on) == 0.0
    assert float(p_off) == pytest.approx(-np.expm1(-0.28))


def test_transition_probabilities_are_bounded_continuous_and_monotone() -> None:
    rates = np.array([0.0, 0.099999999, 0.1, 0.100000001, 0.4, 2.0])
    p_on, p_off = _two_state_transition_probabilities(rates, 0.3, 1.0)

    assert np.all((0.0 <= p_on) & (p_on <= 1.0))
    assert np.all((0.0 <= p_off) & (p_off <= 1.0))
    assert np.all(np.diff(p_on) > 0.0)
    assert np.all(np.diff(p_off) < 0.0)
    assert abs(float(p_on[3] - p_on[1])) < 2e-9


def test_exact_transition_preserves_langmuir_detailed_balance() -> None:
    association_rate = 1.7
    dissociation_rate = 0.45
    theta = association_rate / (association_rate + dissociation_rate)

    for dt_s in (1e-6, 0.1, 1.0, 20.0):
        p_on, p_off = _two_state_transition_probabilities(
            association_rate,
            dissociation_rate,
            dt_s,
        )
        flux_on = (1.0 - theta) * float(p_on)
        flux_off = theta * float(p_off)
        assert flux_on == pytest.approx(flux_off, rel=2e-15, abs=1e-18)
        theta_after = theta * (1.0 - float(p_off)) + (1.0 - theta) * float(p_on)
        assert theta_after == pytest.approx(theta, rel=2e-15, abs=1e-18)


def test_exact_transition_recovers_first_order_small_step_limit() -> None:
    association_rate = 2.3
    dissociation_rate = 0.8
    dt_s = 1e-9
    p_on, p_off = _two_state_transition_probabilities(
        association_rate,
        dissociation_rate,
        dt_s,
    )

    assert float(p_on) == pytest.approx(association_rate * dt_s, rel=2e-9)
    assert float(p_off) == pytest.approx(dissociation_rate * dt_s, rel=2e-9)


def test_one_step_stochastic_mean_and_variance_match_binomial_theory() -> None:
    n_sites = 5000
    initial_bound = 1800
    cfg = _binding_cfg(n_sites=n_sites)
    p_on, p_off = _two_state_transition_probabilities(1.4, 0.6, 0.35)
    p_on = float(p_on)
    p_off = float(p_off)

    expected_mean = initial_bound + (n_sites - initial_bound) * p_on - initial_bound * p_off
    expected_variance = (
        (n_sites - initial_bound) * p_on * (1.0 - p_on)
        + initial_bound * p_off * (1.0 - p_off)
    )

    rng = np.random.default_rng(7419)
    draws = np.empty(2500, dtype=float)
    concentration = np.ones(2, dtype=float)
    for index in range(draws.size):
        draws[index] = bernoulli_binding(
            concentration,
            "DA",
            cfg,
            rng,
            initial_bound=initial_bound,
        )[0][-1]

    standard_error = np.sqrt(expected_variance / draws.size)
    assert float(draws.mean()) == pytest.approx(expected_mean, abs=4.0 * standard_error)
    assert float(draws.var(ddof=1)) == pytest.approx(expected_variance, rel=0.12)


def test_binding_is_seed_reproducible() -> None:
    cfg = _binding_cfg(n_sites=400, dt_s=0.2)
    concentration = np.linspace(0.0, 1.0, 12)

    first = bernoulli_binding(
        concentration,
        "DA",
        cfg,
        np.random.default_rng(88),
        initial_bound=90,
    )
    second = bernoulli_binding(
        concentration,
        "DA",
        cfg,
        np.random.default_rng(88),
        initial_bound=90,
    )

    for first_array, second_array in zip(first, second):
        np.testing.assert_array_equal(first_array, second_array)


def test_state_carry_matches_an_unsplit_concentration_trace() -> None:
    cfg = _binding_cfg(n_sites=300, dt_s=0.2)
    concentration = np.array([0.1, 0.3, 0.2, 0.5, 0.4])

    full_rng = np.random.default_rng(90210)
    full_bound = bernoulli_binding(
        concentration,
        "DA",
        cfg,
        full_rng,
        initial_bound=75,
    )[0]

    split_rng = np.random.default_rng(90210)
    first_bound = bernoulli_binding(
        concentration[:3],
        "DA",
        cfg,
        split_rng,
        initial_bound=75,
    )[0]
    second_bound = bernoulli_binding(
        concentration[2:],
        "DA",
        cfg,
        split_rng,
        initial_bound=float(first_bound[-1]),
    )[0]

    assert int(second_bound[0]) == int(first_bound[-1])
    np.testing.assert_array_equal(
        np.concatenate((first_bound, second_bound[1:])),
        full_bound,
    )


def test_stochastic_irreversible_capture_is_monotone() -> None:
    cfg = _binding_cfg(
        n_sites=500,
        dt_s=0.4,
        k_on_M_s=1.3,
        k_off_s=0.0,
        irreversible=True,
    )
    bound = bernoulli_binding(
        np.ones(25, dtype=float),
        "DA",
        cfg,
        np.random.default_rng(51),
    )[0]

    assert int(bound[0]) == 0
    assert np.all(np.diff(bound) >= 0)
    assert int(bound[-1]) > 0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("k_on_M_s", float("nan"), "k_on_M_s must be finite"),
        ("k_on_M_s", float("inf"), "k_on_M_s must be finite"),
        ("k_on_M_s", 0.0, "k_on_M_s must be positive"),
        ("k_on_M_s", -1.0, "k_on_M_s must be positive"),
        ("k_off_s", float("nan"), "k_off_s must be finite"),
        ("k_off_s", float("inf"), "k_off_s must be finite"),
        ("k_off_s", 0.0, "k_off_s must be positive"),
        ("k_off_s", -1.0, "k_off_s must be positive"),
    ),
)
def test_active_reversible_binding_rejects_invalid_rates(
    field: str,
    value: float,
    message: str,
) -> None:
    cfg = _binding_cfg()
    cfg["neurotransmitters"]["DA"][field] = value

    with pytest.raises(ValueError, match=message):
        bernoulli_binding(
            np.zeros(2, dtype=float),
            "DA",
            cfg,
            np.random.default_rng(1),
        )


@pytest.mark.parametrize("k_off_s", (-1.0, 0.1))
def test_irreversible_capture_requires_zero_dissociation(k_off_s: float) -> None:
    cfg = _binding_cfg(k_off_s=k_off_s, irreversible=True)

    with pytest.raises(ValueError, match="irreversible_capture requires k_off_s equal to zero"):
        bernoulli_binding(
            np.ones(2, dtype=float),
            "DA",
            cfg,
            np.random.default_rng(1),
        )


def test_stochastic_control_has_no_binding_or_random_stream_side_effect() -> None:
    cfg = _binding_cfg(n_sites=500)
    rng = np.random.default_rng(1234)
    state_before = copy.deepcopy(rng.bit_generator.state)

    bound, current, ac = bernoulli_binding(
        np.ones(20, dtype=float),
        "CTRL",
        cfg,
        rng,
    )

    np.testing.assert_array_equal(bound, 0)
    np.testing.assert_array_equal(current, 0.0)
    np.testing.assert_array_equal(ac, 0.0)
    assert rng.bit_generator.state == state_before


def test_roundoff_scale_negative_concentration_is_clipped_to_zero() -> None:
    cfg = _binding_cfg(n_sites=300, dt_s=0.2)
    initial_bound = 100
    roundoff_undershoot = -32.0 * np.finfo(float).eps
    negative = bernoulli_binding(
        np.full(12, roundoff_undershoot, dtype=float),
        "DA",
        cfg,
        np.random.default_rng(77),
        initial_bound=initial_bound,
    )[0]
    zero = bernoulli_binding(
        np.zeros(12, dtype=float),
        "DA",
        cfg,
        np.random.default_rng(77),
        initial_bound=initial_bound,
    )[0]

    np.testing.assert_array_equal(negative, zero)
    assert np.all(np.diff(negative) <= 0)


@pytest.mark.parametrize(
    ("concentration", "message"),
    (
        (-1e-12, "must be non-negative"),
        (float("nan"), "finite numeric values"),
        (float("inf"), "finite numeric values"),
        (float("-inf"), "finite numeric values"),
    ),
)
def test_invalid_concentration_is_rejected_by_stochastic_and_mean_paths(
    concentration: float,
    message: str,
) -> None:
    cfg = _binding_cfg(n_sites=300, dt_s=0.2)
    trace = np.array([0.0, concentration], dtype=float)

    with pytest.raises(ValueError, match=message):
        bernoulli_binding(trace, "DA", cfg, np.random.default_rng(77))
    with pytest.raises(ValueError, match=message):
        mean_binding(trace, "DA", cfg)


@pytest.mark.parametrize("initial_bound", (float("nan"), float("inf"), float("-inf")))
def test_nonfinite_initial_state_is_rejected_by_stochastic_and_mean_paths(
    initial_bound: float,
) -> None:
    cfg = _binding_cfg(n_sites=400, dt_s=0.2)
    concentration = np.full(8, 0.5, dtype=float)

    with pytest.raises(ValueError, match="initial_bound must be a finite"):
        bernoulli_binding(
            concentration,
            "DA",
            cfg,
            np.random.default_rng(2468),
            initial_bound=initial_bound,
        )
    with pytest.raises(ValueError, match="initial_bound must be a finite"):
        mean_binding(
            concentration,
            "DA",
            cfg,
            initial_bound=initial_bound,
        )


def test_unknown_binding_mode_is_rejected() -> None:
    cfg = _binding_cfg()
    cfg["binding"]["mode"] = "reversble"

    with pytest.raises(ValueError, match="binding.mode"):
        bernoulli_binding(
            np.zeros(2, dtype=float),
            "DA",
            cfg,
            np.random.default_rng(4),
        )


@pytest.mark.parametrize(
    ("trace", "message"),
    (
        (np.array([], dtype=float), "must not be empty"),
        (np.zeros((2, 2), dtype=float), "must be one-dimensional"),
    ),
)
def test_invalid_concentration_trace_shape_is_rejected_by_both_paths(
    trace: np.ndarray,
    message: str,
) -> None:
    cfg = _binding_cfg()

    with pytest.raises(ValueError, match=message):
        bernoulli_binding(trace, "DA", cfg, np.random.default_rng(4))
    with pytest.raises(ValueError, match=message):
        mean_binding(trace, "DA", cfg)


def test_large_site_count_retains_int64_state_after_transition() -> None:
    n_sites = 2**31 + 1_000_000
    cfg = _binding_cfg(n_sites=n_sites, dt_s=1e-4)
    bound = bernoulli_binding(
        np.zeros(2, dtype=float),
        "DA",
        cfg,
        np.random.default_rng(9),
        initial_bound=n_sites - 1,
    )[0]

    assert bound.dtype == np.dtype(np.int64)
    assert int(bound[0]) == n_sites - 1
    assert int(bound[1]) > np.iinfo(np.int32).max
