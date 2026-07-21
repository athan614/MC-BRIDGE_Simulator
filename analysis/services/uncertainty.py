"""Public uncertainty estimators for sequence-level receiver analyses.

The helpers in this module deliberately keep independent simulation seeds as
separate strata.  Moving blocks are sampled only within a seed record, and a
paired comparison uses the same sampled indices for both receiver conditions.
This prevents artificial blocks across independent records and preserves the
symbol-level pairing needed for a CTRL-on versus CTRL-off effect estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class PercentileInterval:
    """A central percentile interval and its bootstrap median."""

    lower: float
    median: float
    upper: float
    confidence_level: float


@dataclass(frozen=True)
class WilsonInterval:
    """A Wilson score interval for a binomial proportion."""

    estimate: float
    lower: float
    upper: float
    half_width: float
    confidence_level: float


@dataclass(frozen=True)
class BootstrapMetrics:
    """SER and empirical-MI estimates from a stratified block bootstrap."""

    ser: float
    mutual_information_bits: float
    ser_samples: FloatArray
    mutual_information_samples: FloatArray
    ser_interval: PercentileInterval
    mutual_information_interval: PercentileInterval
    block_length: int
    replicates: int
    random_seed: int
    seed_sequences: int
    total_symbols: int


@dataclass(frozen=True)
class PairedBootstrapMetrics:
    """Paired CTRL-on and CTRL-off bootstrap estimates.

    Delta quantities are defined as CTRL-on minus CTRL-off.  A negative SER
    delta therefore indicates that control referencing reduced the error rate.
    """

    ctrl_on_ser: float
    ctrl_off_ser: float
    delta_ser: float
    ctrl_on_mutual_information_bits: float
    ctrl_off_mutual_information_bits: float
    delta_mutual_information_bits: float
    ctrl_on_ser_samples: FloatArray
    ctrl_off_ser_samples: FloatArray
    delta_ser_samples: FloatArray
    ctrl_on_mutual_information_samples: FloatArray
    ctrl_off_mutual_information_samples: FloatArray
    delta_mutual_information_samples: FloatArray
    ctrl_on_ser_interval: PercentileInterval
    ctrl_off_ser_interval: PercentileInterval
    delta_ser_interval: PercentileInterval
    ctrl_on_mutual_information_interval: PercentileInterval
    ctrl_off_mutual_information_interval: PercentileInterval
    delta_mutual_information_interval: PercentileInterval
    block_length: int
    replicates: int
    random_seed: int
    seed_sequences: int
    total_symbols: int


def empirical_mutual_information_bits(
    symbols_tx: ArrayLike,
    symbols_rx: ArrayLike,
    *,
    alphabet_size: int | None = None,
) -> float:
    """Return plug-in empirical mutual information in bits per symbol.

    This is a decoded-symbol information-retention diagnostic.  It is not a
    capacity estimator and no finite-sample bias correction is applied.
    """

    tx, rx, alphabet = _validated_symbol_pair(
        symbols_tx,
        symbols_rx,
        alphabet_size=alphabet_size,
        label="symbol sequence",
    )
    flat_counts = np.bincount(tx * alphabet + rx, minlength=alphabet * alphabet)
    joint = flat_counts.reshape(alphabet, alphabet).astype(float)
    joint /= float(tx.size)
    marginal_tx = np.sum(joint, axis=1, keepdims=True)
    marginal_rx = np.sum(joint, axis=0, keepdims=True)
    independent = marginal_tx @ marginal_rx
    occupied = joint > 0.0
    mi = float(np.sum(joint[occupied] * np.log2(joint[occupied] / independent[occupied])))
    return float(np.clip(mi, 0.0, math.log2(alphabet)))


def wilson_interval(
    errors: int,
    total: int,
    *,
    confidence_level: float = 0.95,
) -> WilsonInterval:
    """Return a Wilson score interval for a finite-sample error rate.

    The interval is retained as a secondary binomial diagnostic.  Block
    bootstrap intervals should be used when symbol errors are serially
    dependent.
    """

    error_count = _validated_nonnegative_integer(errors, name="errors")
    sample_count = _validated_positive_integer(total, name="total")
    if error_count > sample_count:
        raise ValueError("errors must not exceed total")
    level = _validated_confidence_level(confidence_level)
    z_value = NormalDist().inv_cdf(0.5 + level / 2.0)
    n_float = float(sample_count)
    estimate = float(error_count) / n_float
    z_squared = z_value**2
    denominator = 1.0 + z_squared / n_float
    center = (estimate + z_squared / (2.0 * n_float)) / denominator
    half = z_value * math.sqrt(
        estimate * (1.0 - estimate) / n_float
        + z_squared / (4.0 * n_float * n_float)
    ) / denominator
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return WilsonInterval(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        half_width=float((upper - lower) / 2.0),
        confidence_level=level,
    )


def autocorrelation(values: ArrayLike, *, max_lag: int) -> FloatArray:
    """Return the biased sample ACF from lag zero through ``max_lag``."""

    series = _validated_numeric_vector(values, name="values")
    lag_limit = _validated_max_lag(max_lag, minimum_length=int(series.size))
    centered = series - float(np.mean(series))
    denominator = float(np.dot(centered, centered))
    output = np.zeros(lag_limit + 1, dtype=float)
    output[0] = 1.0
    if denominator <= 0.0:
        return output
    for lag in range(1, lag_limit + 1):
        output[lag] = float(np.dot(centered[:-lag], centered[lag:]) / denominator)
    return output


def stratified_autocorrelation(
    values_by_seed: Sequence[ArrayLike],
    *,
    max_lag: int,
) -> FloatArray:
    """Return an ACF using only within-seed products.

    Each independent seed record is centered separately.  No lagged product
    crosses the boundary between two independently initialized simulations.
    """

    strata = _validated_numeric_strata(values_by_seed, name="values_by_seed")
    minimum_length = min(int(values.size) for values in strata)
    lag_limit = _validated_max_lag(max_lag, minimum_length=minimum_length)
    centered = tuple(values - float(np.mean(values)) for values in strata)
    denominator = float(sum(np.dot(values, values) for values in centered))
    output = np.zeros(lag_limit + 1, dtype=float)
    output[0] = 1.0
    if denominator <= 0.0:
        return output
    for lag in range(1, lag_limit + 1):
        numerator = sum(float(np.dot(values[:-lag], values[lag:])) for values in centered)
        output[lag] = float(numerator / denominator)
    return output


def positive_sequence_integrated_autocorrelation_time(acf: ArrayLike) -> float:
    """Estimate integrated autocorrelation time with an initial positive sequence.

    Adjacent positive-lag autocorrelations are summed in pairs.  Accumulation
    stops before the first pair with a nonpositive sum, following the initial
    positive-sequence truncation.  The result is lower-bounded by one symbol.
    The input ACF must include the unit lag-zero value.
    """

    correlations = _validated_numeric_vector(acf, name="acf")
    if not math.isclose(float(correlations[0]), 1.0, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("acf must include a unit lag-zero value")
    positive_lags = correlations[1:]
    included_sum = 0.0
    index = 0
    while index + 1 < positive_lags.size:
        pair_sum = float(positive_lags[index] + positive_lags[index + 1])
        if pair_sum <= 0.0:
            break
        included_sum += pair_sum
        index += 2
    if index < positive_lags.size and float(positive_lags[index]) > 0.0:
        included_sum += float(positive_lags[index])
    return float(max(1.0, 1.0 + 2.0 * included_sum))


def percentile_interval(
    samples: ArrayLike,
    *,
    confidence_level: float = 0.95,
) -> PercentileInterval:
    """Return a central percentile interval and the sample median."""

    values = _validated_numeric_vector(samples, name="samples")
    level = _validated_confidence_level(confidence_level)
    tail = (1.0 - level) / 2.0
    lower, median, upper = np.quantile(values, [tail, 0.5, 1.0 - tail])
    return PercentileInterval(
        lower=float(lower),
        median=float(median),
        upper=float(upper),
        confidence_level=level,
    )


def stratified_moving_block_bootstrap(
    symbols_tx_by_seed: Sequence[ArrayLike],
    symbols_rx_by_seed: Sequence[ArrayLike],
    *,
    block_length: int,
    replicates: int,
    alphabet_size: int | None = None,
    random_seed: int,
    confidence_level: float = 0.95,
) -> BootstrapMetrics:
    """Bootstrap SER and empirical MI within independent seed strata."""

    tx_strata, rx_strata, alphabet = _validated_symbol_strata(
        symbols_tx_by_seed,
        symbols_rx_by_seed,
        alphabet_size=alphabet_size,
        label="seed sequence",
    )
    block = _validated_block_length(block_length, tx_strata)
    repetitions = _validated_bootstrap_replicates(replicates)
    seed = _validated_random_seed(random_seed)
    level = _validated_confidence_level(confidence_level)
    rng = np.random.default_rng(seed)

    ser_samples = np.empty(repetitions, dtype=float)
    mi_samples = np.empty(repetitions, dtype=float)
    for replicate in range(repetitions):
        sampled_tx: list[IntArray] = []
        sampled_rx: list[IntArray] = []
        for tx, rx in zip(tx_strata, rx_strata, strict=True):
            indices = _moving_block_indices(int(tx.size), block_length=block, rng=rng)
            sampled_tx.append(tx[indices])
            sampled_rx.append(rx[indices])
        tx_all = np.concatenate(sampled_tx)
        rx_all = np.concatenate(sampled_rx)
        ser_samples[replicate] = float(np.mean(tx_all != rx_all))
        mi_samples[replicate] = empirical_mutual_information_bits(
            tx_all,
            rx_all,
            alphabet_size=alphabet,
        )

    observed_tx = np.concatenate(tx_strata)
    observed_rx = np.concatenate(rx_strata)
    return BootstrapMetrics(
        ser=float(np.mean(observed_tx != observed_rx)),
        mutual_information_bits=empirical_mutual_information_bits(
            observed_tx,
            observed_rx,
            alphabet_size=alphabet,
        ),
        ser_samples=ser_samples,
        mutual_information_samples=mi_samples,
        ser_interval=percentile_interval(ser_samples, confidence_level=level),
        mutual_information_interval=percentile_interval(mi_samples, confidence_level=level),
        block_length=block,
        replicates=repetitions,
        random_seed=seed,
        seed_sequences=len(tx_strata),
        total_symbols=int(observed_tx.size),
    )


def paired_ctrl_moving_block_bootstrap(
    ctrl_on_tx_by_seed: Sequence[ArrayLike],
    ctrl_on_rx_by_seed: Sequence[ArrayLike],
    ctrl_off_tx_by_seed: Sequence[ArrayLike],
    ctrl_off_rx_by_seed: Sequence[ArrayLike],
    *,
    block_length: int,
    replicates: int,
    alphabet_size: int | None = None,
    random_seed: int,
    confidence_level: float = 0.95,
) -> PairedBootstrapMetrics:
    """Bootstrap a paired CTRL-on minus CTRL-off receiver comparison.

    The transmitted sequences must be identical for every matched seed.  One
    set of moving-block indices is applied to the transmitted sequence and to
    both received sequences, retaining the common-random-number pairing.
    """

    on_tx, on_rx, on_alphabet = _validated_symbol_strata(
        ctrl_on_tx_by_seed,
        ctrl_on_rx_by_seed,
        alphabet_size=alphabet_size,
        label="CTRL-on seed sequence",
    )
    off_tx, off_rx, off_alphabet = _validated_symbol_strata(
        ctrl_off_tx_by_seed,
        ctrl_off_rx_by_seed,
        alphabet_size=alphabet_size,
        label="CTRL-off seed sequence",
    )
    if len(on_tx) != len(off_tx):
        raise ValueError("CTRL-on and CTRL-off inputs must contain the same number of seed sequences")
    if on_alphabet != off_alphabet:
        raise ValueError("CTRL-on and CTRL-off inputs resolve to different alphabet sizes")
    for seed_index, (tx_on, tx_off, rx_on, rx_off) in enumerate(
        zip(on_tx, off_tx, on_rx, off_rx, strict=True)
    ):
        if tx_on.shape != tx_off.shape or rx_on.shape != rx_off.shape:
            raise ValueError(
                f"CTRL-on and CTRL-off sequence lengths differ for seed index {seed_index}"
            )
        if not np.array_equal(tx_on, tx_off):
            raise ValueError(
                f"CTRL-on and CTRL-off transmitted symbols differ for seed index {seed_index}"
            )

    block = _validated_block_length(block_length, on_tx)
    repetitions = _validated_bootstrap_replicates(replicates)
    seed = _validated_random_seed(random_seed)
    level = _validated_confidence_level(confidence_level)
    rng = np.random.default_rng(seed)

    on_ser_samples = np.empty(repetitions, dtype=float)
    off_ser_samples = np.empty(repetitions, dtype=float)
    on_mi_samples = np.empty(repetitions, dtype=float)
    off_mi_samples = np.empty(repetitions, dtype=float)
    for replicate in range(repetitions):
        sampled_tx: list[IntArray] = []
        sampled_on_rx: list[IntArray] = []
        sampled_off_rx: list[IntArray] = []
        for tx, rx_on, rx_off in zip(on_tx, on_rx, off_rx, strict=True):
            indices = _moving_block_indices(int(tx.size), block_length=block, rng=rng)
            sampled_tx.append(tx[indices])
            sampled_on_rx.append(rx_on[indices])
            sampled_off_rx.append(rx_off[indices])
        tx_all = np.concatenate(sampled_tx)
        on_rx_all = np.concatenate(sampled_on_rx)
        off_rx_all = np.concatenate(sampled_off_rx)
        on_ser_samples[replicate] = float(np.mean(tx_all != on_rx_all))
        off_ser_samples[replicate] = float(np.mean(tx_all != off_rx_all))
        on_mi_samples[replicate] = empirical_mutual_information_bits(
            tx_all,
            on_rx_all,
            alphabet_size=on_alphabet,
        )
        off_mi_samples[replicate] = empirical_mutual_information_bits(
            tx_all,
            off_rx_all,
            alphabet_size=on_alphabet,
        )

    delta_ser_samples = on_ser_samples - off_ser_samples
    delta_mi_samples = on_mi_samples - off_mi_samples
    observed_tx = np.concatenate(on_tx)
    observed_on_rx = np.concatenate(on_rx)
    observed_off_rx = np.concatenate(off_rx)
    on_ser = float(np.mean(observed_tx != observed_on_rx))
    off_ser = float(np.mean(observed_tx != observed_off_rx))
    on_mi = empirical_mutual_information_bits(
        observed_tx,
        observed_on_rx,
        alphabet_size=on_alphabet,
    )
    off_mi = empirical_mutual_information_bits(
        observed_tx,
        observed_off_rx,
        alphabet_size=on_alphabet,
    )
    return PairedBootstrapMetrics(
        ctrl_on_ser=on_ser,
        ctrl_off_ser=off_ser,
        delta_ser=on_ser - off_ser,
        ctrl_on_mutual_information_bits=on_mi,
        ctrl_off_mutual_information_bits=off_mi,
        delta_mutual_information_bits=on_mi - off_mi,
        ctrl_on_ser_samples=on_ser_samples,
        ctrl_off_ser_samples=off_ser_samples,
        delta_ser_samples=delta_ser_samples,
        ctrl_on_mutual_information_samples=on_mi_samples,
        ctrl_off_mutual_information_samples=off_mi_samples,
        delta_mutual_information_samples=delta_mi_samples,
        ctrl_on_ser_interval=percentile_interval(on_ser_samples, confidence_level=level),
        ctrl_off_ser_interval=percentile_interval(off_ser_samples, confidence_level=level),
        delta_ser_interval=percentile_interval(delta_ser_samples, confidence_level=level),
        ctrl_on_mutual_information_interval=percentile_interval(
            on_mi_samples,
            confidence_level=level,
        ),
        ctrl_off_mutual_information_interval=percentile_interval(
            off_mi_samples,
            confidence_level=level,
        ),
        delta_mutual_information_interval=percentile_interval(
            delta_mi_samples,
            confidence_level=level,
        ),
        block_length=block,
        replicates=repetitions,
        random_seed=seed,
        seed_sequences=len(on_tx),
        total_symbols=int(observed_tx.size),
    )


def _validated_symbol_strata(
    symbols_tx_by_seed: Sequence[ArrayLike],
    symbols_rx_by_seed: Sequence[ArrayLike],
    *,
    alphabet_size: int | None,
    label: str,
) -> tuple[tuple[IntArray, ...], tuple[IntArray, ...], int]:
    try:
        tx_count = len(symbols_tx_by_seed)
        rx_count = len(symbols_rx_by_seed)
    except TypeError as exc:
        raise TypeError(f"{label} inputs must be sequences of one-dimensional arrays") from exc
    if tx_count == 0:
        raise ValueError(f"{label} inputs must contain at least one seed sequence")
    if tx_count != rx_count:
        raise ValueError(f"{label} transmitted and received seed counts must match")

    alphabet = _resolve_alphabet_size(
        [*symbols_tx_by_seed, *symbols_rx_by_seed],
        alphabet_size=alphabet_size,
    )
    tx_output: list[IntArray] = []
    rx_output: list[IntArray] = []
    for seed_index, (tx_values, rx_values) in enumerate(
        zip(symbols_tx_by_seed, symbols_rx_by_seed, strict=True)
    ):
        tx, rx, _ = _validated_symbol_pair(
            tx_values,
            rx_values,
            alphabet_size=alphabet,
            label=f"{label} at seed index {seed_index}",
        )
        tx_output.append(tx)
        rx_output.append(rx)
    return tuple(tx_output), tuple(rx_output), alphabet


def _validated_symbol_pair(
    symbols_tx: ArrayLike,
    symbols_rx: ArrayLike,
    *,
    alphabet_size: int | None,
    label: str,
) -> tuple[IntArray, IntArray, int]:
    tx = _validated_symbol_vector(symbols_tx, name=f"{label} transmitted symbols")
    rx = _validated_symbol_vector(symbols_rx, name=f"{label} received symbols")
    if tx.shape != rx.shape:
        raise ValueError(f"{label} transmitted and received lengths must match")
    alphabet = _resolve_alphabet_size((tx, rx), alphabet_size=alphabet_size)
    if np.any(tx >= alphabet) or np.any(rx >= alphabet):
        raise ValueError(f"{label} contains a symbol outside alphabet_size={alphabet}")
    return tx, rx, alphabet


def _resolve_alphabet_size(
    symbol_collections: Sequence[ArrayLike],
    *,
    alphabet_size: int | None,
) -> int:
    if alphabet_size is not None:
        return _validated_alphabet_size(alphabet_size)
    maximum = 0
    for values in symbol_collections:
        symbols = _validated_symbol_vector(values, name="symbols")
        maximum = max(maximum, int(np.max(symbols)))
    return max(2, maximum + 1)


def _validated_symbol_vector(values: ArrayLike, *, name: str) -> IntArray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not (np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)):
        raise TypeError(f"{name} must contain numeric integer symbols")
    numeric = array.astype(float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} must contain only finite symbols")
    if not np.all(numeric == np.floor(numeric)):
        raise ValueError(f"{name} must contain integer-valued symbols")
    if np.any(numeric < 0.0):
        raise ValueError(f"{name} must contain nonnegative symbols")
    return numeric.astype(np.int64)


def _validated_numeric_vector(values: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validated_numeric_strata(
    values_by_seed: Sequence[ArrayLike],
    *,
    name: str,
) -> tuple[FloatArray, ...]:
    try:
        count = len(values_by_seed)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence of one-dimensional arrays") from exc
    if count == 0:
        raise ValueError(f"{name} must contain at least one seed sequence")
    return tuple(
        _validated_numeric_vector(values, name=f"{name}[{index}]")
        for index, values in enumerate(values_by_seed)
    )


def _validated_alphabet_size(value: int) -> int:
    alphabet = _validated_positive_integer(value, name="alphabet_size")
    if alphabet < 2:
        raise ValueError("alphabet_size must be at least two")
    return alphabet


def _validated_block_length(value: int, strata: Sequence[IntArray]) -> int:
    block = _validated_positive_integer(value, name="block_length")
    minimum_length = min(int(values.size) for values in strata)
    if block > minimum_length:
        raise ValueError(
            f"block_length={block} exceeds the shortest seed sequence length {minimum_length}"
        )
    return block


def _validated_bootstrap_replicates(value: int) -> int:
    replicates = _validated_positive_integer(value, name="replicates")
    if replicates < 2:
        raise ValueError("replicates must be at least two for a percentile interval")
    return replicates


def _validated_random_seed(value: int) -> int:
    seed = _validated_nonnegative_integer(value, name="random_seed")
    return seed


def _validated_max_lag(value: int, *, minimum_length: int) -> int:
    lag = _validated_nonnegative_integer(value, name="max_lag")
    if lag >= minimum_length:
        raise ValueError("max_lag must be smaller than every analyzed sequence length")
    return lag


def _validated_confidence_level(value: float) -> float:
    level = float(value)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must be finite and strictly between zero and one")
    return level


def _validated_positive_integer(value: int, *, name: str) -> int:
    integer = _validated_nonnegative_integer(value, name=name)
    if integer <= 0:
        raise ValueError(f"{name} must be positive")
    return integer


def _validated_nonnegative_integer(value: int, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    integer = int(value)
    if integer < 0:
        raise ValueError(f"{name} must be nonnegative")
    return integer


def _moving_block_indices(
    sequence_length: int,
    *,
    block_length: int,
    rng: np.random.Generator,
) -> IntArray:
    block_count = int(math.ceil(sequence_length / block_length))
    starts = rng.integers(0, sequence_length - block_length + 1, size=block_count)
    offsets = np.arange(block_length, dtype=np.int64)
    return (starts[:, None] + offsets[None, :]).reshape(-1)[:sequence_length]


__all__ = [
    "BootstrapMetrics",
    "PairedBootstrapMetrics",
    "PercentileInterval",
    "WilsonInterval",
    "autocorrelation",
    "empirical_mutual_information_bits",
    "paired_ctrl_moving_block_bootstrap",
    "percentile_interval",
    "positive_sequence_integrated_autocorrelation_time",
    "stratified_autocorrelation",
    "stratified_moving_block_bootstrap",
    "wilson_interval",
]
