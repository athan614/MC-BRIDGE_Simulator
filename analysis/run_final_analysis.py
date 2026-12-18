"""Compatibility facade for the modular core analysis backend.

Historical scripts import numerical helpers from this module. Explicit
re-exports preserve that API while new code should import stage executors or
``core_analysis_backend`` directly. No scientific logic belongs in this facade.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from typing import Sequence

from analysis.common.config_validation import ConfigValidationError
from analysis.common.ui_progress import ProgressManager
from analysis.core_analysis_backend import (
    CPU_CONFIG as CPU_CONFIG,
    DEFAULT_MODE_DISTANCES as DEFAULT_MODE_DISTANCES,
    DEFAULT_NM_RANGES as DEFAULT_NM_RANGES,
    _SHARED_NM_ANCHOR_CACHE,
    _SHARED_NM_ANCHOR_LOCK,
    _apply_thresholds_into_cfg,
    _build_freeze_snapshot,
    _dedupe_distance_dataframe,
    _merge_branch_csv,
    _select_distance_nm_anchor,
    _thresholds_filename,
    calibrate_thresholds_cached as calibrate_thresholds_cached,
    calculate_dynamic_symbol_period as calculate_dynamic_symbol_period,
    calculate_snr_from_stats as calculate_snr_from_stats,
    canonical_value_key as canonical_value_key,
    find_lod_for_ser as find_lod_for_ser,
    load_completed_values,
    parse_arguments as parse_arguments,
    preprocess_config_full as preprocess_config_full,
    process_distance_for_lod as process_distance_for_lod,
    read_seed_cache as read_seed_cache,
    run_calibration_symbols as run_calibration_symbols,
    run_one_mode as run_one_mode,
    run_single_instance as run_single_instance,
    run_zero_signal_noise_analysis as run_zero_signal_noise_analysis,
    worker_init as worker_init,
    write_seed_cache as write_seed_cache,
)
from analysis.stages.manager import run_core_analysis

__all__ = [
    "CPU_CONFIG",
    "DEFAULT_MODE_DISTANCES",
    "DEFAULT_NM_RANGES",
    "ProgressManager",
    "_SHARED_NM_ANCHOR_CACHE",
    "_SHARED_NM_ANCHOR_LOCK",
    "_apply_thresholds_into_cfg",
    "_build_freeze_snapshot",
    "_dedupe_distance_dataframe",
    "_merge_branch_csv",
    "_select_distance_nm_anchor",
    "_thresholds_filename",
    "calibrate_thresholds_cached",
    "calculate_dynamic_symbol_period",
    "calculate_snr_from_stats",
    "canonical_value_key",
    "find_lod_for_ser",
    "load_completed_values",
    "main",
    "parse_arguments",
    "preprocess_config_full",
    "process_distance_for_lod",
    "read_seed_cache",
    "run_calibration_symbols",
    "run_one_mode",
    "run_single_instance",
    "run_zero_signal_noise_analysis",
    "worker_init",
    "write_seed_cache",
]


def main(argv: Sequence[str] | None = None) -> int:
    """Forward legacy CLI invocations to the registered core-stage manager."""
    try:
        return run_core_analysis(argv=argv)
    except ConfigValidationError as exc:
        # A refused configuration is the user's to correct, not a crash: one line and exit code 2,
        # as in analysis.run_core_stages. The pipeline runner starts this script for its core stages.
        print(f"[error] Invalid configuration: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
