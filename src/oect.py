"""Compatibility re-exports for the OECT receiver model.

New integrations should import from :mod:`src.mc_receiver.oect`. This module
keeps the earlier ``src.oect`` path working without maintaining a second
implementation.
"""

from .mc_receiver.oect import (
    oect_trio,
    oect_current,
    oect_static_gain,
    oect_impulse_response,
    differential_channels,
    generate_correlated_noise,
    calculate_noise_metrics,
    rms_in_band,
)

__all__ = [
    "oect_trio",
    "oect_current",
    "oect_static_gain",
    "oect_impulse_response",
    "differential_channels",
    "generate_correlated_noise",
    "calculate_noise_metrics",
    "rms_in_band",
]
