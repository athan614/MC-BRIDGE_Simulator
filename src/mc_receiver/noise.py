"""Continuous multichannel electrical-noise utilities for OECT receivers.

This module uses a one-sided current-noise power spectral density (PSD),
``S_I^(1)(f)`` in ``A^2/Hz`` for ``f >= 0``.  With a rectangular decision
window of duration ``W``, the charge covariance is

``integral_0^B S_I^(1)(f) |H_W(f)|^2 df``,

where ``H_W(f) = W sinc(f W)`` and NumPy's normalized ``sinc`` convention is
used.  The electrical sample rate is an explicit argument and is independent
of the molecular-transport time step used elsewhere in the simulator.

Flicker and drift spectra use a fixed low-frequency corner rather than the
record-dependent first FFT bin:

``S_flicker(f) = C_1 / max(f, f_low)``
``S_drift(f)   = C_2 / max(f, f_low)^2``.

The generator creates one record for the supplied sequence duration.  It does
not restart colored-noise processes at symbol boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.special import sici

NOISE_COMPONENTS = ("thermal", "flicker", "drift")
ELECTRICAL_NOISE_MODEL_VERSION = "continuous_sequence_v1_one_sided_psd"


def _finite_positive(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return number


def _three_nonnegative(
    values: float | Sequence[float], name: str
) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = np.repeat(array, 3)
    if array.shape != (3,):
        raise ValueError(f"{name} must be a scalar or a length-three sequence.")
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{name} must contain finite, nonnegative values.")
    return tuple(float(value) for value in array)


@dataclass(frozen=True, slots=True)
class OneSidedPSDSpec:
    """Three-channel coefficients for the one-sided electrical-noise PSD.

    Parameters may be scalars, for identical channels, or length-three
    sequences ordered as DA, 5-HT, and CTRL.

    ``thermal_psd_A2_per_Hz`` is the flat one-sided thermal PSD.
    ``flicker_coefficient_A2`` defines ``C_1 / max(f, f_low)``.
    ``drift_coefficient_A2_Hz`` defines ``C_2 / max(f, f_low)^2``.
    """

    thermal_psd_A2_per_Hz: float | Sequence[float]
    flicker_coefficient_A2: float | Sequence[float]
    drift_coefficient_A2_Hz: float | Sequence[float]
    bandwidth_hz: float
    low_frequency_cutoff_hz: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "thermal_psd_A2_per_Hz",
            _three_nonnegative(self.thermal_psd_A2_per_Hz, "thermal_psd_A2_per_Hz"),
        )
        object.__setattr__(
            self,
            "flicker_coefficient_A2",
            _three_nonnegative(self.flicker_coefficient_A2, "flicker_coefficient_A2"),
        )
        object.__setattr__(
            self,
            "drift_coefficient_A2_Hz",
            _three_nonnegative(self.drift_coefficient_A2_Hz, "drift_coefficient_A2_Hz"),
        )
        bandwidth = _finite_positive(self.bandwidth_hz, "bandwidth_hz")
        cutoff = _finite_positive(
            self.low_frequency_cutoff_hz, "low_frequency_cutoff_hz"
        )
        if cutoff > bandwidth:
            raise ValueError("low_frequency_cutoff_hz must not exceed bandwidth_hz.")
        object.__setattr__(self, "bandwidth_hz", bandwidth)
        object.__setattr__(self, "low_frequency_cutoff_hz", cutoff)


@dataclass(frozen=True, slots=True)
class ContinuousNoiseRecord:
    """A continuous three-channel electrical-noise realization.

    Arrays have shape ``(3, n_samples)`` and channel order DA, 5-HT, CTRL.
    The record duration equals ``n_samples / sample_rate_hz``.
    """

    sample_rate_hz: float
    time_s: NDArray[np.float64]
    components_A: Mapping[str, NDArray[np.float64]]
    total_A: NDArray[np.float64]

    @property
    def duration_s(self) -> float:
        return float(self.total_A.shape[1] / self.sample_rate_hz)


@dataclass(frozen=True, slots=True)
class SequenceNoiseCharges:
    """Per-symbol charges from one continuous electrical-noise realization.

    Charge arrays have shape ``(n_symbols, 3)`` in DA, 5-HT, CTRL order. The
    generator reduces each component trace to charge immediately, which avoids
    retaining several complete multichannel records during ordinary sweeps.
    """

    sample_rate_hz: float
    symbol_duration_s: float
    decision_window_s: float
    component_charges_C: Mapping[str, NDArray[np.float64]]
    total_charges_C: NDArray[np.float64]

    @property
    def n_symbols(self) -> int:
        return int(self.total_charges_C.shape[0])


def validate_correlation_matrix(
    matrix: ArrayLike,
    *,
    name: str = "correlation_matrix",
    tolerance: float = 1e-10,
) -> NDArray[np.float64]:
    """Validate and return a symmetric positive-semidefinite 3-by-3 matrix."""

    correlation = np.asarray(matrix, dtype=float)
    if correlation.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3).")
    if not np.all(np.isfinite(correlation)):
        raise ValueError(f"{name} must contain only finite values.")
    if not np.allclose(correlation, correlation.T, rtol=0.0, atol=tolerance):
        raise ValueError(f"{name} must be symmetric.")
    if not np.allclose(np.diag(correlation), 1.0, rtol=0.0, atol=tolerance):
        raise ValueError(f"{name} must have a unit diagonal.")
    if np.any(np.abs(correlation) > 1.0 + tolerance):
        raise ValueError(f"{name} entries must lie in [-1, 1].")

    symmetric = 0.5 * (correlation + correlation.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    if float(eigenvalues[0]) < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite.")

    # Exact symmetry and diagonal values avoid roundoff drift in downstream
    # covariance reporting while retaining valid singular matrices.
    symmetric[np.diag_indices(3)] = 1.0
    return symmetric


def _resolved_correlations(
    correlations: Mapping[str, ArrayLike] | None,
) -> dict[str, NDArray[np.float64]]:
    if correlations is None:
        correlations = {}
    unknown = set(correlations) - set(NOISE_COMPONENTS)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown noise-correlation components: {names}.")
    identity = np.eye(3, dtype=float)
    return {
        component: validate_correlation_matrix(
            correlations.get(component, identity),
            name=f"{component}_correlation",
        )
        for component in NOISE_COMPONENTS
    }


def one_sided_component_psd(
    frequencies_hz: ArrayLike,
    spec: OneSidedPSDSpec,
) -> dict[str, NDArray[np.float64]]:
    """Evaluate each one-sided component PSD on nonnegative frequencies.

    Each returned array has shape ``(3, *frequencies_hz.shape)``.  Values above
    ``spec.bandwidth_hz`` are zero.
    """

    frequencies = np.asarray(frequencies_hz, dtype=float)
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0.0):
        raise ValueError("frequencies_hz must contain finite, nonnegative values.")
    return {
        component: _one_sided_component_psd(frequencies, spec, component)
        for component in NOISE_COMPONENTS
    }


def _one_sided_component_psd(
    frequencies_hz: NDArray[np.float64],
    spec: OneSidedPSDSpec,
    component: str,
) -> NDArray[np.float64]:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    flattened = frequencies.reshape(-1)
    denominator = np.maximum(flattened, spec.low_frequency_cutoff_hz)
    passband = flattened <= spec.bandwidth_hz
    if component == "thermal":
        values = np.asarray(spec.thermal_psd_A2_per_Hz, dtype=float)[:, None]
    elif component == "flicker":
        values = (
            np.asarray(spec.flicker_coefficient_A2, dtype=float)[:, None]
            / denominator[None, :]
        )
    elif component == "drift":
        values = (
            np.asarray(spec.drift_coefficient_A2_Hz, dtype=float)[:, None]
            / denominator[None, :] ** 2
        )
    else:
        raise ValueError(f"Unknown noise component {component!r}.")
    output_shape = (3,) + frequencies.shape
    return np.where(passband[None, :], values, 0.0).reshape(output_shape)


def _positive_semidefinite_sqrt(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    clipped = np.maximum(eigenvalues, 0.0)
    return (eigenvectors * np.sqrt(clipped)[None, :]) @ eigenvectors.T


def _draw_component(
    psd_A2_per_Hz: NDArray[np.float64],
    correlation: NDArray[np.float64],
    *,
    n_samples: int,
    sample_rate_hz: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw a real multichannel record with the requested one-sided PSD."""

    n_frequencies = psd_A2_per_Hz.shape[1]
    coefficients = np.zeros((3, n_frequencies), dtype=np.complex128)
    root = _positive_semidefinite_sqrt(correlation)
    square_root_psd = np.sqrt(np.maximum(psd_A2_per_Hz, 0.0))

    # DC is a real coefficient.  The factor of one half gives the DC endpoint
    # its trapezoidal half-bin weight in the one-sided PSD integral.
    dc_standard = root @ rng.normal(size=3)
    coefficients[:, 0] = (
        np.sqrt(n_samples * sample_rate_hz / 2.0) * square_root_psd[:, 0] * dc_standard
    )

    has_nyquist = n_samples % 2 == 0
    interior_stop = n_frequencies - 1 if has_nyquist else n_frequencies
    n_interior = max(interior_stop - 1, 0)
    if n_interior:
        scale = np.sqrt(n_samples * sample_rate_hz / 4.0)
        chunk_size = 262_144
        for start in range(1, interior_stop, chunk_size):
            stop = min(start + chunk_size, interior_stop)
            chunk_length = stop - start
            independent = rng.normal(size=(3, chunk_length)) + 1j * rng.normal(
                size=(3, chunk_length)
            )
            correlated = root @ independent
            coefficients[:, start:stop] = (
                scale * square_root_psd[:, start:stop] * correlated
            )

    if has_nyquist:
        nyquist_standard = root @ rng.normal(size=3)
        coefficients[:, -1] = (
            np.sqrt(n_samples * sample_rate_hz / 2.0)
            * square_root_psd[:, -1]
            * nyquist_standard
        )

    return np.asarray(np.fft.irfft(coefficients, n=n_samples, axis=1), dtype=float)


def generate_continuous_noise(
    spec: OneSidedPSDSpec,
    *,
    duration_s: float,
    sample_rate_hz: float,
    correlations: Mapping[str, ArrayLike] | None = None,
    rng: np.random.Generator | int | None = None,
) -> ContinuousNoiseRecord:
    """Generate one continuous DA, 5-HT, and CTRL noise record.

    ``sample_rate_hz`` must resolve the configured analog bandwidth.  Passing
    an integer seed gives a bitwise-reproducible record for a fixed NumPy
    version.  Passing a ``Generator`` advances that generator in place.
    """

    duration = _finite_positive(duration_s, "duration_s")
    sample_rate = _finite_positive(sample_rate_hz, "sample_rate_hz")
    if spec.bandwidth_hz > sample_rate / 2.0:
        raise ValueError("sample_rate_hz must be at least twice bandwidth_hz.")

    exact_samples = duration * sample_rate
    n_samples = int(round(exact_samples))
    if n_samples < 2:
        raise ValueError(
            "duration_s and sample_rate_hz must define at least two samples."
        )
    if not np.isclose(
        exact_samples, n_samples, rtol=0.0, atol=1e-9 * max(1.0, exact_samples)
    ):
        raise ValueError(
            "duration_s must contain an integer number of electrical samples."
        )

    if isinstance(rng, np.random.Generator):
        generator = rng
    else:
        generator = np.random.default_rng(rng)

    component_correlations = _resolved_correlations(correlations)
    frequencies = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    component_psds = one_sided_component_psd(frequencies, spec)
    components = {
        component: _draw_component(
            component_psds[component],
            component_correlations[component],
            n_samples=n_samples,
            sample_rate_hz=sample_rate,
            rng=generator,
        )
        for component in NOISE_COMPONENTS
    }
    total = np.add.reduce([components[component] for component in NOISE_COMPONENTS])
    time_s = np.arange(n_samples, dtype=float) / sample_rate
    return ContinuousNoiseRecord(
        sample_rate_hz=sample_rate,
        time_s=time_s,
        components_A=components,
        total_A=np.asarray(total, dtype=float),
    )


def generate_sequence_noise_charges(
    spec: OneSidedPSDSpec,
    *,
    n_symbols: int,
    symbol_duration_s: float,
    decision_window_s: float,
    sample_rate_hz: float,
    correlations: Mapping[str, ArrayLike] | None = None,
    rng: np.random.Generator | int | None = None,
    window_start_s: float | None = None,
) -> SequenceNoiseCharges:
    """Generate and integrate continuous electrical noise for a sequence.

    The colored processes span the full sequence. Each component is generated
    separately and reduced to per-symbol tail-window charge before the next
    component is allocated. This preserves cross-symbol low-frequency memory
    while keeping peak memory substantially below that of a retained
    ``ContinuousNoiseRecord``.

    ``window_start_s`` moves the charge window to ``[start, start + W]`` after
    the start of each symbol. ``None`` keeps the tail window. The random draws
    do not depend on the window placement.
    """

    if isinstance(n_symbols, bool):
        raise ValueError("n_symbols must be a positive integer.")
    resolved_symbols = int(n_symbols)
    if resolved_symbols <= 0 or resolved_symbols != n_symbols:
        raise ValueError("n_symbols must be a positive integer.")

    symbol_duration = _finite_positive(symbol_duration_s, "symbol_duration_s")
    decision_window = _finite_positive(decision_window_s, "decision_window_s")
    if decision_window > symbol_duration:
        raise ValueError("decision_window_s must not exceed symbol_duration_s.")
    sample_rate = _finite_positive(sample_rate_hz, "sample_rate_hz")
    if spec.bandwidth_hz > sample_rate / 2.0:
        raise ValueError("sample_rate_hz must be at least twice bandwidth_hz.")

    exact_samples_per_symbol = symbol_duration * sample_rate
    samples_per_symbol = int(round(exact_samples_per_symbol))
    if not np.isclose(
        exact_samples_per_symbol,
        samples_per_symbol,
        rtol=0.0,
        atol=1e-9 * max(1.0, exact_samples_per_symbol),
    ):
        raise ValueError(
            "symbol_duration_s must contain an integer number of electrical samples."
        )
    n_samples = resolved_symbols * samples_per_symbol
    if n_samples < 2:
        raise ValueError("The electrical sequence must contain at least two samples.")

    if isinstance(rng, np.random.Generator):
        generator = rng
    else:
        generator = np.random.default_rng(rng)

    component_correlations = _resolved_correlations(correlations)
    frequencies = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    component_charges: dict[str, NDArray[np.float64]] = {}
    total_charges = np.zeros((resolved_symbols, 3), dtype=float)

    for component in NOISE_COMPONENTS:
        component_psd = _one_sided_component_psd(frequencies, spec, component)
        trace = _draw_component(
            component_psd,
            component_correlations[component],
            n_samples=n_samples,
            sample_rate_hz=sample_rate,
            rng=generator,
        )
        del component_psd
        if window_start_s is None:
            charges = extract_tail_window_charges(
                trace,
                sample_rate_hz=sample_rate,
                symbol_duration_s=symbol_duration,
                decision_window_s=decision_window,
                n_symbols=resolved_symbols,
            )
        else:
            charges = extract_offset_window_charges(
                trace,
                sample_rate_hz=sample_rate,
                symbol_duration_s=symbol_duration,
                decision_window_s=decision_window,
                window_start_s=window_start_s,
                n_symbols=resolved_symbols,
            )
        component_charges[component] = charges
        total_charges += charges
        del trace

    return SequenceNoiseCharges(
        sample_rate_hz=sample_rate,
        symbol_duration_s=symbol_duration,
        decision_window_s=decision_window,
        component_charges_C=component_charges,
        total_charges_C=total_charges,
    )


def extract_tail_window_charges(
    current_A: ArrayLike,
    *,
    sample_rate_hz: float,
    symbol_duration_s: float,
    decision_window_s: float,
    n_symbols: int | None = None,
) -> NDArray[np.float64]:
    """Integrate each symbol's tail window using rectangular sample weights.

    ``current_A`` must have shape ``(3, n_samples)``.  The returned charge
    array has shape ``(n_symbols, 3)`` in coulombs.
    """

    current = np.asarray(current_A, dtype=float)
    if current.ndim != 2 or current.shape[0] != 3:
        raise ValueError("current_A must have shape (3, n_samples).")
    if not np.all(np.isfinite(current)):
        raise ValueError("current_A must contain only finite values.")

    sample_rate = _finite_positive(sample_rate_hz, "sample_rate_hz")
    symbol_duration = _finite_positive(symbol_duration_s, "symbol_duration_s")
    decision_window = _finite_positive(decision_window_s, "decision_window_s")
    if decision_window > symbol_duration:
        raise ValueError("decision_window_s must not exceed symbol_duration_s.")

    samples_per_symbol_float = symbol_duration * sample_rate
    samples_per_window_float = decision_window * sample_rate
    samples_per_symbol = int(round(samples_per_symbol_float))
    samples_per_window = int(round(samples_per_window_float))
    if not np.isclose(
        samples_per_symbol_float, samples_per_symbol, rtol=0.0, atol=1e-9
    ):
        raise ValueError("symbol_duration_s must contain an integer number of samples.")
    if not np.isclose(
        samples_per_window_float, samples_per_window, rtol=0.0, atol=1e-9
    ):
        raise ValueError("decision_window_s must contain an integer number of samples.")
    if samples_per_window < 1:
        raise ValueError("decision_window_s must contain at least one sample.")

    if n_symbols is None:
        if current.shape[1] % samples_per_symbol:
            raise ValueError("current_A does not contain a whole number of symbols.")
        resolved_symbols = current.shape[1] // samples_per_symbol
    else:
        resolved_symbols = int(n_symbols)
        if resolved_symbols <= 0 or resolved_symbols != n_symbols:
            raise ValueError("n_symbols must be a positive integer.")
        expected_samples = resolved_symbols * samples_per_symbol
        if current.shape[1] != expected_samples:
            raise ValueError(
                "current_A length does not match n_symbols and symbol_duration_s."
            )

    symbol_view = current.reshape(3, resolved_symbols, samples_per_symbol)
    tail = symbol_view[:, :, -samples_per_window:]
    return np.asarray(np.sum(tail, axis=2).T / sample_rate, dtype=float)


def extract_offset_window_charges(
    current_A: ArrayLike,
    *,
    sample_rate_hz: float,
    symbol_duration_s: float,
    decision_window_s: float,
    window_start_s: float,
    n_symbols: int | None = None,
) -> NDArray[np.float64]:
    """Integrate ``[start, start + W]`` of each symbol with rectangular weights.

    ``window_start_s`` is measured from the start of each symbol. Both the
    start and the window must fall on the electrical sample grid, and the
    window must end within the symbol. ``window_start_s = Ts - W`` selects the
    same samples as :func:`extract_tail_window_charges`. Shapes and units
    match that function.
    """

    current = np.asarray(current_A, dtype=float)
    if current.ndim != 2 or current.shape[0] != 3:
        raise ValueError("current_A must have shape (3, n_samples).")
    if not np.all(np.isfinite(current)):
        raise ValueError("current_A must contain only finite values.")

    sample_rate = _finite_positive(sample_rate_hz, "sample_rate_hz")
    symbol_duration = _finite_positive(symbol_duration_s, "symbol_duration_s")
    decision_window = _finite_positive(decision_window_s, "decision_window_s")
    window_start = float(window_start_s)
    if not np.isfinite(window_start) or window_start < 0.0:
        raise ValueError("window_start_s must be finite and nonnegative.")

    samples_per_symbol_float = symbol_duration * sample_rate
    samples_per_window_float = decision_window * sample_rate
    start_sample_float = window_start * sample_rate
    samples_per_symbol = int(round(samples_per_symbol_float))
    samples_per_window = int(round(samples_per_window_float))
    start_sample = int(round(start_sample_float))
    if not np.isclose(
        samples_per_symbol_float, samples_per_symbol, rtol=0.0, atol=1e-9
    ):
        raise ValueError("symbol_duration_s must contain an integer number of samples.")
    if not np.isclose(
        samples_per_window_float, samples_per_window, rtol=0.0, atol=1e-9
    ):
        raise ValueError("decision_window_s must contain an integer number of samples.")
    if not np.isclose(start_sample_float, start_sample, rtol=0.0, atol=1e-9):
        raise ValueError("window_start_s must contain an integer number of samples.")
    if samples_per_window < 1:
        raise ValueError("decision_window_s must contain at least one sample.")
    if start_sample + samples_per_window > samples_per_symbol:
        raise ValueError(
            "window_start_s + decision_window_s must not exceed symbol_duration_s."
        )

    if n_symbols is None:
        if current.shape[1] % samples_per_symbol:
            raise ValueError("current_A does not contain a whole number of symbols.")
        resolved_symbols = current.shape[1] // samples_per_symbol
    else:
        resolved_symbols = int(n_symbols)
        if resolved_symbols <= 0 or resolved_symbols != n_symbols:
            raise ValueError("n_symbols must be a positive integer.")
        expected_samples = resolved_symbols * samples_per_symbol
        if current.shape[1] != expected_samples:
            raise ValueError(
                "current_A length does not match n_symbols and symbol_duration_s."
            )

    symbol_view = current.reshape(3, resolved_symbols, samples_per_symbol)
    window = symbol_view[:, :, start_sample:start_sample + samples_per_window]
    return np.asarray(np.sum(window, axis=2).T / sample_rate, dtype=float)


def analytical_charge_covariances(
    spec: OneSidedPSDSpec,
    *,
    decision_window_s: float,
    correlations: Mapping[str, ArrayLike] | None = None,
    relative_tolerance: float = 1e-8,
) -> dict[str, NDArray[np.float64]]:
    """Integrate component and total charge-covariance matrices from the PSD.

    The result contains ``thermal``, ``flicker``, ``drift``, and ``total``.
    Cross-channel spectra are ``rho_ij sqrt(S_i S_j)`` for each component.
    """

    window = _finite_positive(decision_window_s, "decision_window_s")
    tolerance = _finite_positive(relative_tolerance, "relative_tolerance")
    component_correlations = _resolved_correlations(correlations)
    scalar_integrals = _windowed_psd_shape_integrals(
        spec.bandwidth_hz,
        spec.low_frequency_cutoff_hz,
        window,
        tolerance,
    )
    coefficients = {
        "thermal": np.asarray(spec.thermal_psd_A2_per_Hz, dtype=float),
        "flicker": np.asarray(spec.flicker_coefficient_A2, dtype=float),
        "drift": np.asarray(spec.drift_coefficient_A2_Hz, dtype=float),
    }

    output: dict[str, NDArray[np.float64]] = {}
    for component in NOISE_COMPONENTS:
        amplitudes = np.sqrt(np.maximum(coefficients[component], 0.0))
        covariance = (
            scalar_integrals[component]
            * amplitudes[:, None]
            * component_correlations[component]
            * amplitudes[None, :]
        )
        output[component] = 0.5 * (covariance + covariance.T)
    output["total"] = np.add.reduce(
        [output[component] for component in NOISE_COMPONENTS]
    )
    return output


@lru_cache(maxsize=256)
def _windowed_psd_shape_integrals(
    bandwidth_hz: float,
    low_frequency_cutoff_hz: float,
    decision_window_s: float,
    relative_tolerance: float,
) -> dict[str, float]:
    """Return scalar window integrals for flat, 1/f, and 1/f^2 PSDs.

    A dimensionless frequency ``u=fW`` isolates the shared rectangular-window
    response. The flat integral is evaluated analytically. The colored terms
    are integrated through at most 512 sinc lobes, after which their rapidly
    decaying tails use the oscillation-average integral. This is numerically
    equivalent to direct frequency integration at the requested tolerance and
    is cached across receiver runs with the same electrical configuration.
    """

    bandwidth = _finite_positive(bandwidth_hz, "bandwidth_hz")
    cutoff = _finite_positive(
        low_frequency_cutoff_hz, "low_frequency_cutoff_hz"
    )
    window = _finite_positive(decision_window_s, "decision_window_s")
    tolerance = _finite_positive(relative_tolerance, "relative_tolerance")
    if cutoff > bandwidth:
        raise ValueError("low_frequency_cutoff_hz must not exceed bandwidth_hz.")

    upper_u = bandwidth * window
    cutoff_u = cutoff * window
    def sinc_square_integral(limit_u: float) -> float:
        if limit_u <= 0.0:
            return 0.0
        sine_integral = float(sici(2.0 * math.pi * limit_u)[0])
        return sine_integral / math.pi - (
            math.sin(math.pi * limit_u) ** 2
        ) / (math.pi**2 * limit_u)

    thermal_dimensionless = sinc_square_integral(upper_u)
    thermal = window * thermal_dimensionless

    plateau_upper_u = min(cutoff_u, upper_u)
    plateau_integral = sinc_square_integral(plateau_upper_u)
    colored_dimensionless = np.array(
        [
            plateau_integral / cutoff_u,
            plateau_integral / cutoff_u**2,
        ],
        dtype=float,
    )

    numerical_upper_u = min(upper_u, max(cutoff_u, 512.0))
    if upper_u > cutoff_u and numerical_upper_u > cutoff_u:
        zero_points = [
            float(index)
            for index in range(1, int(math.floor(numerical_upper_u)) + 1)
            if cutoff_u < index < numerical_upper_u
        ]
        high_values, _ = quad_vec(
            lambda u: np.array([u**-1, u**-2], dtype=float) * np.sinc(u) ** 2,
            cutoff_u,
            numerical_upper_u,
            epsabs=1e-200,
            epsrel=tolerance,
            points=zero_points or None,
            limit=max(1000, 2 * len(zero_points) + 100),
        )
        colored_dimensionless += np.asarray(high_values, dtype=float)

    if upper_u > cutoff_u and numerical_upper_u < upper_u:
        # For large u, sinc^2(u) has oscillation average 1/(2*pi^2*u^2).
        colored_dimensionless += np.array(
            [
                (numerical_upper_u**-2 - upper_u**-2) / (4.0 * math.pi**2),
                (numerical_upper_u**-3 - upper_u**-3) / (6.0 * math.pi**2),
            ],
            dtype=float,
        )

    return {
        "thermal": float(thermal),
        "flicker": float(window**2 * colored_dimensionless[0]),
        "drift": float(window**3 * colored_dimensionless[1]),
    }


def analytical_charge_covariance(
    spec: OneSidedPSDSpec,
    *,
    decision_window_s: float,
    correlations: Mapping[str, ArrayLike] | None = None,
    relative_tolerance: float = 1e-8,
) -> NDArray[np.float64]:
    """Return the total three-channel charge covariance in ``C^2``."""

    return analytical_charge_covariances(
        spec,
        decision_window_s=decision_window_s,
        correlations=correlations,
        relative_tolerance=relative_tolerance,
    )["total"]


__all__ = [
    "ContinuousNoiseRecord",
    "ELECTRICAL_NOISE_MODEL_VERSION",
    "NOISE_COMPONENTS",
    "OneSidedPSDSpec",
    "SequenceNoiseCharges",
    "analytical_charge_covariance",
    "analytical_charge_covariances",
    "extract_offset_window_charges",
    "extract_tail_window_charges",
    "generate_continuous_noise",
    "generate_sequence_noise_charges",
    "one_sided_component_psd",
    "validate_correlation_matrix",
]
