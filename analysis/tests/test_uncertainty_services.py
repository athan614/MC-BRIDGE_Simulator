"""Public-contract tests for sequence-aware uncertainty services."""

from __future__ import annotations

import numpy as np
import pytest

from analysis.services.uncertainty import (
    autocorrelation,
    empirical_mutual_information_bits,
    paired_ctrl_moving_block_bootstrap,
    positive_sequence_integrated_autocorrelation_time,
    stratified_moving_block_bootstrap,
    wilson_interval,
)


def test_information_and_wilson_reference_values() -> None:
    binary = np.tile([0, 1], 20)
    assert empirical_mutual_information_bits(binary, binary, alphabet_size=2) == pytest.approx(
        1.0
    )

    interval = wilson_interval(0, 100)
    assert interval.estimate == 0.0
    assert interval.upper == pytest.approx(0.0369935, rel=2e-5)


def test_autocorrelation_and_positive_sequence_iat_are_explicit() -> None:
    constant = autocorrelation(np.ones(8), max_lag=3)
    np.testing.assert_array_equal(constant, np.array([1.0, 0.0, 0.0, 0.0]))
    assert positive_sequence_integrated_autocorrelation_time(
        np.array([1.0, 0.4, 0.2, -0.5, 0.2])
    ) == pytest.approx(2.2)


def test_stratified_bootstrap_preserves_independent_seed_records() -> None:
    tx_by_seed = [np.tile([0, 1], 8), np.tile([1, 0], 8)]
    rx_by_seed = [tx_by_seed[0].copy(), 1 - tx_by_seed[1]]
    kwargs = {
        "block_length": 3,
        "replicates": 80,
        "alphabet_size": 2,
        "random_seed": 8412,
    }

    first = stratified_moving_block_bootstrap(tx_by_seed, rx_by_seed, **kwargs)
    second = stratified_moving_block_bootstrap(tx_by_seed, rx_by_seed, **kwargs)

    assert first.seed_sequences == 2
    assert first.total_symbols == 32
    np.testing.assert_array_equal(first.ser_samples, np.full(80, 0.5))
    np.testing.assert_array_equal(first.ser_samples, second.ser_samples)


def test_paired_bootstrap_preserves_ctrl_effect_orientation() -> None:
    tx_by_seed = [np.tile([0, 1], 12), np.tile([1, 0], 12)]
    rx_on_by_seed = [values.copy() for values in tx_by_seed]
    rx_off_by_seed = [values.copy() for values in tx_by_seed]
    for rx_on, rx_off in zip(rx_on_by_seed, rx_off_by_seed, strict=True):
        rx_on[[2, 10]] = 1 - rx_on[[2, 10]]
        rx_off[[2, 3, 10, 11]] = 1 - rx_off[[2, 3, 10, 11]]

    result = paired_ctrl_moving_block_bootstrap(
        tx_by_seed,
        rx_on_by_seed,
        tx_by_seed,
        rx_off_by_seed,
        block_length=4,
        replicates=96,
        alphabet_size=2,
        random_seed=1910,
    )

    assert result.delta_ser < 0.0
    np.testing.assert_array_equal(
        result.delta_ser_samples,
        result.ctrl_on_ser_samples - result.ctrl_off_ser_samples,
    )
    assert result.delta_ser_interval.upper <= 0.0
