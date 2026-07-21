"""Targeted tests for the continuous multichannel OECT-noise engine."""

import numpy as np
import pytest
from scipy.integrate import quad

from src.mc_receiver.noise import (
    OneSidedPSDSpec,
    analytical_charge_covariance,
    analytical_charge_covariances,
    extract_tail_window_charges,
    generate_continuous_noise,
    generate_sequence_noise_charges,
    one_sided_component_psd,
    validate_correlation_matrix,
)


def _thermal_spec(*, bandwidth_hz: float = 80.0) -> OneSidedPSDSpec:
    return OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=(2.0e-24, 8.0e-24, 4.5e-24),
        flicker_coefficient_A2=0.0,
        drift_coefficient_A2_Hz=0.0,
        bandwidth_hz=bandwidth_hz,
        low_frequency_cutoff_hz=0.01,
    )


def test_fixed_low_frequency_cutoff_and_one_sided_units() -> None:
    spec = OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=2.0,
        flicker_coefficient_A2=3.0,
        drift_coefficient_A2_Hz=5.0,
        bandwidth_hz=10.0,
        low_frequency_cutoff_hz=0.1,
    )
    psd = one_sided_component_psd(np.array([0.0, 0.05, 0.1, 1.0, 11.0]), spec)

    np.testing.assert_allclose(psd["thermal"][0], [2.0, 2.0, 2.0, 2.0, 0.0])
    np.testing.assert_allclose(psd["flicker"][0], [30.0, 30.0, 30.0, 3.0, 0.0])
    np.testing.assert_allclose(psd["drift"][0], [500.0, 500.0, 500.0, 5.0, 0.0])


def test_correlation_validation_accepts_singular_psd_matrix() -> None:
    matrix = np.ones((3, 3), dtype=float)
    actual = validate_correlation_matrix(matrix)
    np.testing.assert_array_equal(actual, matrix)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.eye(2), "shape"),
        (np.array([[1.0, 0.2, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]]), "symmetric"),
        (np.diag([1.0, 0.9, 1.0]), "unit diagonal"),
        (
            np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]),
            "positive semidefinite",
        ),
    ],
)
def test_correlation_validation_rejects_invalid_matrices(
    matrix: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_correlation_matrix(matrix)


def test_generation_is_reproducible_and_uses_explicit_electrical_rate() -> None:
    spec = _thermal_spec(bandwidth_hz=50.0)
    first = generate_continuous_noise(
        spec, duration_s=2.0, sample_rate_hz=200.0, rng=812
    )
    second = generate_continuous_noise(
        spec, duration_s=2.0, sample_rate_hz=200.0, rng=812
    )
    third = generate_continuous_noise(
        spec, duration_s=2.0, sample_rate_hz=200.0, rng=813
    )

    assert first.total_A.shape == (3, 400)
    assert first.sample_rate_hz == 200.0
    assert first.duration_s == 2.0
    np.testing.assert_array_equal(first.total_A, second.total_A)
    assert not np.array_equal(first.total_A, third.total_A)
    np.testing.assert_allclose(
        first.total_A,
        first.components_A["thermal"]
        + first.components_A["flicker"]
        + first.components_A["drift"],
        rtol=0.0,
        atol=0.0,
    )


def test_generation_rejects_electrical_rate_below_nyquist() -> None:
    with pytest.raises(ValueError, match="at least twice"):
        generate_continuous_noise(
            _thermal_spec(bandwidth_hz=50.0),
            duration_s=1.0,
            sample_rate_hz=80.0,
            rng=1,
        )


def test_tail_window_charge_extraction_uses_each_symbol_tail() -> None:
    sample_rate_hz = 4.0
    current = np.vstack(
        [
            np.arange(8, dtype=float),
            2.0 * np.arange(8, dtype=float),
            -np.arange(8, dtype=float),
        ]
    )
    charges = extract_tail_window_charges(
        current,
        sample_rate_hz=sample_rate_hz,
        symbol_duration_s=1.0,
        decision_window_s=0.5,
    )

    expected = np.array(
        [
            [(2.0 + 3.0) / 4.0, (4.0 + 6.0) / 4.0, (-2.0 - 3.0) / 4.0],
            [(6.0 + 7.0) / 4.0, (12.0 + 14.0) / 4.0, (-6.0 - 7.0) / 4.0],
        ]
    )
    np.testing.assert_allclose(charges, expected)


def test_analytical_thermal_charge_covariance_matches_direct_psd_integral() -> None:
    spec = _thermal_spec(bandwidth_hz=20.0)
    correlation = np.array(
        [
            [1.0, 0.6, 0.2],
            [0.6, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ]
    )
    window_s = 0.25
    result = analytical_charge_covariances(
        spec,
        decision_window_s=window_s,
        correlations={"thermal": correlation},
    )

    window_integral, _ = quad(
        lambda frequency: (window_s * np.sinc(frequency * window_s)) ** 2,
        0.0,
        spec.bandwidth_hz,
        epsabs=1e-14,
        epsrel=1e-12,
    )
    amplitudes = np.sqrt(np.asarray(spec.thermal_psd_A2_per_Hz))
    expected = window_integral * amplitudes[:, None] * correlation * amplitudes[None, :]

    np.testing.assert_allclose(result["thermal"], expected, rtol=1e-9, atol=1e-40)
    np.testing.assert_array_equal(result["flicker"], np.zeros((3, 3)))
    np.testing.assert_array_equal(result["drift"], np.zeros((3, 3)))
    np.testing.assert_allclose(
        analytical_charge_covariance(
            spec,
            decision_window_s=window_s,
            correlations={"thermal": correlation},
        ),
        expected,
        rtol=1e-9,
        atol=1e-40,
    )


def test_generated_tail_charge_statistics_match_psd_prediction() -> None:
    spec = _thermal_spec(bandwidth_hz=80.0)
    correlation = np.array(
        [
            [1.0, 0.6, 0.2],
            [0.6, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ]
    )
    sample_rate_hz = 200.0
    symbol_duration_s = 0.05
    n_symbols = 8192
    record = generate_continuous_noise(
        spec,
        duration_s=n_symbols * symbol_duration_s,
        sample_rate_hz=sample_rate_hz,
        correlations={"thermal": correlation},
        rng=9173,
    )
    charges = extract_tail_window_charges(
        record.total_A,
        sample_rate_hz=sample_rate_hz,
        symbol_duration_s=symbol_duration_s,
        decision_window_s=symbol_duration_s,
    )
    measured = np.cov(charges, rowvar=False, ddof=1)
    predicted = analytical_charge_covariance(
        spec,
        decision_window_s=symbol_duration_s,
        correlations={"thermal": correlation},
    )

    np.testing.assert_allclose(
        np.diag(measured), np.diag(predicted), rtol=0.08, atol=0.0
    )
    measured_correlation = measured / np.sqrt(
        np.diag(measured)[:, None] * np.diag(measured)[None, :]
    )
    np.testing.assert_allclose(measured_correlation, correlation, rtol=0.0, atol=0.04)


def test_memory_reduced_sequence_charges_match_retained_record() -> None:
    spec = OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=2.0e-24,
        flicker_coefficient_A2=3.0e-25,
        drift_coefficient_A2_Hz=4.0e-27,
        bandwidth_hz=20.0,
        low_frequency_cutoff_hz=0.1,
    )
    correlation = np.array(
        [
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ]
    )
    correlations = {
        "thermal": np.eye(3),
        "flicker": correlation,
        "drift": correlation,
    }
    retained = generate_continuous_noise(
        spec,
        duration_s=4.0,
        sample_rate_hz=100.0,
        correlations=correlations,
        rng=912,
    )
    reduced = generate_sequence_noise_charges(
        spec,
        n_symbols=4,
        symbol_duration_s=1.0,
        decision_window_s=0.4,
        sample_rate_hz=100.0,
        correlations=correlations,
        rng=912,
    )

    expected_components = {
        name: extract_tail_window_charges(
            trace,
            sample_rate_hz=100.0,
            symbol_duration_s=1.0,
            decision_window_s=0.4,
        )
        for name, trace in retained.components_A.items()
    }
    for name, expected in expected_components.items():
        np.testing.assert_allclose(
            reduced.component_charges_C[name], expected, rtol=0.0, atol=1e-34
        )
    np.testing.assert_allclose(
        reduced.total_charges_C,
        np.add.reduce(list(expected_components.values())),
        rtol=0.0,
        atol=1e-34,
    )


def test_sequence_charge_generator_rejects_noninteger_electrical_grid() -> None:
    with pytest.raises(ValueError, match="integer number"):
        generate_sequence_noise_charges(
            _thermal_spec(bandwidth_hz=10.0),
            n_symbols=2,
            symbol_duration_s=0.333,
            decision_window_s=0.1,
            sample_rate_hz=100.0,
            rng=1,
        )
