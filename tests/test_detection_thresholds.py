"""Tests for robust maximum-likelihood decision thresholds."""

from __future__ import annotations

import math

import pytest

from src.mc_detection.algorithms import calculate_ml_threshold


def test_ml_threshold_falls_back_to_midpoint_for_near_equal_variance_low_separation() -> None:
    threshold = calculate_ml_threshold(
        mu_0=0.499,
        mu_1=0.096,
        sigma_0=16.169,
        sigma_1=16.036,
    )

    assert threshold == pytest.approx(0.2975)
    assert 0.096 <= threshold <= 0.499


def test_ml_threshold_uses_interior_unequal_variance_crossing() -> None:
    threshold = calculate_ml_threshold(mu_0=0.0, mu_1=5.0, sigma_0=1.0, sigma_1=2.0)

    assert threshold == pytest.approx(1.9332643872)
    assert 0.0 <= threshold <= 5.0


def test_ml_threshold_returns_midpoint_when_no_adjacent_boundary_exists() -> None:
    threshold = calculate_ml_threshold(
        mu_0=-0.076,
        mu_1=-0.759,
        sigma_0=4.762,
        sigma_1=4.686,
    )

    assert threshold == pytest.approx(-0.4175)
    assert -0.759 <= threshold <= -0.076


@pytest.mark.parametrize(
    ("sigma_0", "sigma_1"),
    [
        (1.0, 1.0),
        (0.0, 1.0),
        (math.nan, 1.0),
        (1.0, math.inf),
    ],
)
def test_ml_threshold_degenerate_inputs_return_midpoint(sigma_0: float, sigma_1: float) -> None:
    assert calculate_ml_threshold(1.0, 3.0, sigma_0, sigma_1) == pytest.approx(2.0)
