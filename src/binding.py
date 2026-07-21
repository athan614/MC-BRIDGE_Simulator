"""Compatibility re-exports for aptamer binding models.

The maintained implementations live in :mod:`src.mc_receiver.binding`; this
module preserves the earlier ``src.binding`` import path.
"""

from .mc_receiver.binding import (
    calculate_effective_on_rate,
    bernoulli_binding,
    mean_binding,
    binding_noise_psd,
    calculate_equilibrium_metrics,
)

__all__ = [
    "calculate_effective_on_rate",
    "bernoulli_binding",
    "mean_binding",
    "binding_noise_psd",
    "calculate_equilibrium_metrics",
]
