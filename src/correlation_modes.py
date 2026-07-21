"""Shared correlation-policy names and aliases."""

from __future__ import annotations

import argparse
from typing import Any

CANONICAL_CORRELATION_MODES: tuple[str, ...] = ("legacy", "measured")

CORRELATION_MODE_ALIASES: dict[str, str] = {
    "legacy": "legacy",
    "fixed-rho": "legacy",
    "fixed_rho": "legacy",
    "measured": "measured",
    "calibration-rho": "measured",
    "calibration_rho": "measured",
    "empirical-rho": "measured",
    "empirical_rho": "measured",
}

CORRELATION_MODE_CHOICES: tuple[str, ...] = (
    "fixed-rho",
    "calibration-rho",
    "legacy",
    "measured",
    "empirical-rho",
)


def normalize_correlation_mode(value: Any, *, default: str = "legacy") -> str:
    """Return the canonical correlation-policy token for a CLI/config value."""
    token = str(default if value is None else value).strip().lower()
    token = token.replace(" ", "-")
    canonical = CORRELATION_MODE_ALIASES.get(token)
    if canonical is None:
        valid = ", ".join(CORRELATION_MODE_CHOICES)
        raise ValueError(f"Unknown correlation mode {value!r}; expected one of: {valid}.")
    return canonical


def correlation_mode_arg(value: str) -> str:
    """argparse type for correlation-policy aliases."""
    try:
        return normalize_correlation_mode(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
