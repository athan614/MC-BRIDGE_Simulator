"""Fixed-seed integer pin of the sequence engine with every optional key at its default.

The configurations below leave ``transport.boundary``,
``detection.decision_window_anchor: offset`` with ``decision_window_start_s``,
and ``pipeline.warmup_symbols`` unset. The pinned values are integers only
(transmitted and decided symbols, error counts, window sample counts), so the
pin does not depend on the last bit of floating-point libraries, but it still
fails when the random-number consumption or a decision of the default engine
changes. The decision statistics of these runs lie well away from their
thresholds: shifting any threshold by 1e-3 changes no decision. Release 1.0.1
produces the same values.
"""

from __future__ import annotations

import pytest

from src.pipeline import run_sequence


def _cfg(modulation: str, **pipeline_overrides) -> dict:
    cfg = {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "T_release_ms": 10.0,
        "burst_shape": "rect",
        "N_apt": 200_000_000,
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "D_m2_s": 4.9e-10, "lambda": 1.6, "q_eff_e": -0.35},
            "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "D_m2_s": 5.3e-10, "lambda": 1.6, "q_eff_e": 0.35},
            "CTRL": {"k_on_M_s": 0.0, "k_off_s": 0.0, "D_m2_s": 4.9e-10, "lambda": 1.6, "q_eff_e": 0.0},
        },
        "binding": {"mode": "reversible", "N_sites": 200_000_000},
        "oect": {"gm_S": 0.005, "C_tot_F": 5e-8, "R_ch_Ohm": 500.0, "I_dc_A": 1.0e-4, "V_g_bias_V": -0.2},
        "noise": {
            "sample_rate_Hz": 200.0,
            "low_frequency_cutoff_Hz": 1.0e-3,
            "rho_corr": 0.9,
            "rho_correlated": 0.9,
            "rho_signal_ctrl": 0.9,
            "alpha_H": 1.0e-3,
            "K_d_Hz": 1e-16,
            "N_c": 4.5e11,
            "detection_bandwidth_Hz": 50.0,
            "rho_between_channels_after_ctrl": 0.5,
        },
        "sim": {"dt_s": 0.05, "temperature_K": 310.0, "deterministic_mode": False},
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.6,
            "decision_window_anchor": "tail",
        },
        "pipeline": {
            "symbol_period_s": 2.0,
            "distance_um": 45.0,
            "Nm_per_symbol": 400_000,
            "sequence_length": 10,
            "modulation": modulation,
            "enable_isi": True,
            "isi_memory_symbols": 2,
            "csk_target_channel": "DA",
            "csk_levels": 4,
            "csk_level_scheme": "uniform",
            "csk_tail_fraction": 1.0,
            "csk_dual_channel": True,
            "csk_combiner": "zscore",
            "csk_leakage_frac": 0.0,
            "detector_mode": "zscore",
            "enable_molecular_noise": True,
            "binding_stateful": True,
            "use_control_channel": True,
            "mosk_threshold": 0.0,
            "mosk_comparator": ">",
            "csk_thresholds_da": [-1.0, -2.0, -3.0],
            "csk_thresholds_increasing": False,
            "hybrid_threshold_da": -1.5,
            "hybrid_threshold_da_increasing": False,
            "hybrid_threshold_sero": 1.5,
            "hybrid_threshold_sero_increasing": True,
            "_suppress_threshold_warnings": True,
        },
        "disable_progress": True,
    }
    cfg["pipeline"].update(pipeline_overrides)
    return cfg


def _mosk_cfg() -> dict:
    # Whole-symbol window, no inter-symbol interference.
    cfg = _cfg("MoSK", random_seed=7, enable_isi=False, mosk_threshold=-2.3)
    cfg["detection"] = {"decision_window_policy": "full_ts"}
    return cfg


def _csk_cfg() -> dict:
    # Tail fraction of the symbol, two symbols of interference memory.
    return _cfg("CSK", random_seed=8, csk_thresholds_da=[-60.0, -140.0, -220.0])


def _hybrid_cfg() -> dict:
    # Fixed window at the symbol start.
    cfg = _cfg("Hybrid", random_seed=9)
    cfg["detection"] = {
        "decision_window_policy": "fixed",
        "decision_window_s": 1.0,
        "decision_window_anchor": "start",
    }
    return cfg


_PINNED = {
    "MoSK": (
        _mosk_cfg,
        {
            "symbols_tx": [0, 1, 0, 0, 1, 1, 1, 1, 1, 1],
            "symbols_rx": [0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
            "errors": 3,
            "detection_window_samples": 40,
        },
    ),
    "CSK": (
        _csk_cfg,
        {
            "symbols_tx": [3, 2, 3, 1, 2, 1, 2, 2, 0, 0],
            "symbols_rx": [0, 0, 1, 1, 2, 2, 2, 3, 3, 3],
            "errors": 7,
            "detection_window_samples": 23,
        },
    ),
    "Hybrid": (
        _hybrid_cfg,
        {
            "symbols_tx": [1, 1, 0, 1, 0, 3, 1, 1, 2, 1],
            "symbols_rx": [2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "errors": 5,
            "subsymbol_errors": {"mosk": 3, "csk": 2},
            "n_mosk_correct": 7,
            "detection_window_samples": 20,
        },
    ),
}


@pytest.mark.parametrize("modulation", sorted(_PINNED))
def test_default_engine_reproduces_pinned_integer_results(modulation: str) -> None:
    build, expected = _PINNED[modulation]

    result = run_sequence(build())

    assert {key: result[key] for key in expected} == expected
