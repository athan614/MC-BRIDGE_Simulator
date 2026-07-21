"""Established import surface for the MC-BRIDGE numerical engine.

Component development should target :mod:`src.mc_channel`,
:mod:`src.mc_receiver`, or :mod:`src.mc_detection`. These re-exports preserve
the original top-level API for existing scripts and notebooks.
"""

from .binding import (
    bernoulli_binding,
    mean_binding,
    binding_noise_psd,
    calculate_equilibrium_metrics,
    calculate_effective_on_rate
)

from .oect import (
    oect_current,
    oect_static_gain,
    oect_impulse_response,
    differential_channels,
    generate_correlated_noise,
    calculate_noise_metrics,
    rms_in_band
)

from .detection import (
    detect_mosk,
    detect_csk_binary,
    detect_csk_mary,
    calculate_ml_threshold,
    ber_mosk_analytic,
    sep_csk_binary,
    sep_csk_mary,
    calculate_snr,
    calculate_data_rate,
    snr_sweep,
    monte_carlo_detection
)

from .pipeline import run_sequence

from .config_utils import convert_numeric_strings, preprocess_config
