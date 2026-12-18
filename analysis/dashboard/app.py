"""Compose the MC-BRIDGE Streamlit control panel.

This module owns page layout and session-state orchestration. Filesystem access,
command construction, safety evaluation, and process control remain in dedicated
dashboard modules; new pages should consume those APIs rather than duplicating
their invariants inside callbacks.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from contextlib import contextmanager, redirect_stderr
from copy import deepcopy
from dataclasses import replace
import hashlib
from html import escape
import ipaddress
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import time
from typing import Any, Mapping, Sequence, cast
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import altair as alt
import matplotlib

# Figures are drawn off-screen in Streamlit's script thread; an interactive GUI
# backend would bind them to that thread and can abort the process when they are
# garbage-collected from another one.
if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yaml

from analysis.dashboard.argparse_ui import (
    ParserCategoryGroup,
    render_parser_section,
    validate_parser_tokens as validate_advanced_parser_tokens,
)
from analysis.dashboard.cpu_detection import recommended_stage9_ts_parallel
from analysis.dashboard.diagnostics import list_dashboard_sessions, summarize_dashboard_run
from analysis.dashboard.launch_safety import (
    RELEASE_OVERLAP_CHOICE_ID,
    LaunchSafetyReport,
    evaluate_launch_safety,
)
from analysis.dashboard.parser_registry import (
    PARSER_REGISTRY,
    STAGE_TO_LAUNCH_PASSTHROUGH_PARSER_KEY,
    load_parser,
)
from analysis.dashboard.result_utils import (
    SERIES_LABEL_COLUMN,
    axis_label,
    build_axis_option_sets,
    build_matplotlib_row_control,
    candidate_color_columns,
    combine_dataset_frames,
    find_ctrl_pair_record,
    resolve_axis_profile,
    sort_dataset_records,
    with_series_label,
)
from analysis.dashboard.state_paths import dashboard_state_child
from analysis.dashboard.stage_details import RELEASE_RECIPES, STAGE_DETAILS, stage_detail
from analysis.dashboard.progress_view import (
    ProgressState,
    active_tasks,
    clear_progress_state_cache,
    current_stage,
    flowchart_html,
    load_progress_state,
    recent_results,
    run_progress_summary,
    stage_statuses,
    stage_task_breakdown,
)
from analysis.dashboard.process import (
    ALL_MODES,
    CPUProfile,
    LaunchSpec,
    _active_run_manifest_guard,
    active_run_is_running,
    artifact_table_rows,
    build_resume_comparison_context,
    build_command,
    clear_dashboard_active_run,
    detect_resume_candidate_paths,
    detect_cpu_profile,
    format_command,
    format_duration,
    launch_background_process,
    load_dashboard_run_state,
    performance_mode_options,
    persist_dashboard_ui_state,
    recommended_workers,
    route_reason,
    stop_active_run,
    tail_log,
)
from analysis.dashboard.theme import architecture_html, dashboard_css, hero_html, metric_grid_html, stage_rail_html
from analysis.stages.catalog import STAGE_BY_ID, is_core_stage, sort_stage_entries, sort_stage_ids, stage_display_code
from analysis.stages.shared import PROTECTED_STAGE_RAW_FLAGS, parse_stage_extra_args, split_cli_tokens, stage_raw_cli_enabled
from analysis.dashboard.workspace import (
    CONFIG_PATH,
    DATA_DIR,
    DEFAULT_WORKSPACE_SEARCH_LIMIT,
    DEFAULT_WORKSPACE_SEARCH_SCAN_LIMIT,
    FIGURES_DIR,
    LOGS_DIR,
    RESULTS_ROOTS,
    RESULTS_DIR,
    PRESERVED_WORKSPACE_CATEGORIES,
    WORKSPACE_CATEGORY_LABELS,
    active_results_locks,
    clear_all_results_contents,
    clear_quarantine,
    clear_results_category,
    force_clear_results_locks,
    clear_stale_results_locks,
    collect_workspace_snapshot,
    delete_workspace_paths,
    discover_cache_modes,
    discover_datasets,
    discover_figures,
    discover_lod_distances,
    discover_logs,
    discover_nm_values,
    discover_seed_sweeps,
    discover_workspace_children,
    discover_workspace_items,
    artifact_health_summary,
    filter_workspace_records,
    format_bytes,
    load_dataset,
    load_dataset_plot_data,
    load_default_config,
    load_dataset_preview,
    load_default_config_text,
    load_json_preview,
    list_physics_modules,
    list_service_modules,
    preview_all_results_contents,
    preview_clear_distance,
    preview_clear_nm,
    preview_dashboard_state_reset,
    preview_lod_state,
    preview_results_category,
    preview_quarantine_clear,
    preview_safety_error,
    preview_seed_cache,
    stale_results_locks,
    summarize_active_results_locks,
    plan_stage_reset_scope,
    preview_workspace_targets,
    preview_stage_reset,
    preview_threshold_cache,
    quarantine_workspace_paths,
    related_artifact_paths,
    repo_relative,
    run_clear_distance,
    run_clear_lod_state,
    run_clear_nm,
    run_clear_seed_cache,
    run_clear_threshold_cache,
    reset_dashboard_state,
    run_stage_reset,
    summarize_artifact_collection,
    workspace_breadcrumbs,
    workspace_record_for_path,
)
from analysis.common.config_runtime import resolve_config_path
from analysis.common.config_validation import ConfigValidationError, validate_dashboard_launch_config
from src.mc_receiver.config_utils import (
    OECT_CURRENT_FLOOR_A,
    OECT_FLOOR_CURRENT_MODE,
    OECT_ZERO_CURRENT_MODE,
    normalize_oect_current_mode,
    resolve_oect_dc_current,
)
from src.constants import (
    Q_EFF_TORTUOSITY_POLICY_DEFAULT,
    Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    Q_EFF_TORTUOSITY_POLICY_LUMPED,
    get_nt_params,
    normalize_q_eff_tortuosity_policy,
    q_eff_tortuosity_policy,
    resolve_transport_physics,
)

st.set_page_config(
    page_title="MC-BRIDGE Control Panel",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(dashboard_css(), unsafe_allow_html=True)

DEFAULT_STAGE_IDS = [1]
LIVE_MONITOR_INTERVAL = "2s"
SIDEBAR_MONITOR_INTERVAL = "5s"
SLOW_TELEMETRY_INTERVAL = "5s"
COCKPIT_STAGE_VIEW_AUTO = "auto"
COCKPIT_STAGE_VIEW_MANUAL = "manual"
COCKPIT_STAGE_VIEW_RUN_KEY = "_cockpit_stage_view_run_key"
COCKPIT_STAGE_VIEW_MODE_KEY = "_cockpit_stage_view_mode"
COCKPIT_STAGE_VIEW_STAGE_KEY = "_cockpit_stage_view_stage_id"
LIVE_LOG_LINES = 220
LIVE_LOG_TAIL_BYTES = 2 * 1024 * 1024
MAINTENANCE_CONFIRM_DELAY_SECONDS = 3.0
EXTERNAL_CONFIG_PATHS_ENV = "MCVD_ALLOW_EXTERNAL_CONFIG_PATHS"
CATALOG_TTL_SECONDS = 30
SNAPSHOT_TTL_SECONDS = 60
STATIC_METADATA_TTL_SECONDS = 3600
RECENT_RESULTS_TTL_SECONDS = 5
WORKSPACE_SEARCH_RESULT_LIMIT = DEFAULT_WORKSPACE_SEARCH_LIMIT
WORKSPACE_SEARCH_SCAN_LIMIT = DEFAULT_WORKSPACE_SEARCH_SCAN_LIMIT
MAIN_SECTION_OPTIONS = ("Overview", "Run setup", "Results", "System map")
RESULTS_SECTION_OPTIONS = ("Workspace Manager", "CSV Lab", "Figures", "Logs", "Debug")
RELEASE_OVERLAP_ISI_ONLY_LABEL = "Run ISI-aware only for this launch"
RELEASE_OVERLAP_ABLATION_LABEL = "Proceed as explicit ISI-off/source-overlap ablation"
CONFIG_OVERRIDE_DIR = PROJECT_ROOT / "results" / "dashboard" / "configs"
USER_PRESETS_PATH = PROJECT_ROOT / "results" / "dashboard" / "state" / "user_presets.json"
DOWNLOAD_INLINE_LIMIT_BYTES = 25 * 1024 * 1024
PLOT_SOURCE_HASH_LIMIT_BYTES = 5 * 1024 * 1024
TEXT_PREVIEW_LIMIT_BYTES = 256 * 1024
TEXT_PREVIEW_CHARS = 12_000
DATASET_PLOT_ROW_CAP = 100_000
DATASET_INTERACTIVE_ROW_CAP = 5_000
PERSISTED_TEXT_LIMIT_CHARS = 20_000
PERSISTED_CONFIG_TEXT_LIMIT_CHARS = 50_000
DASHBOARD_DEFAULT_PROGRESS = "rich"
DASHBOARD_PROGRESS_OPTIONS = (DASHBOARD_DEFAULT_PROGRESS, "tqdm", "none")
Q_EFF_POLICY_USE_CONFIG_LABEL = "Use YAML/default policy"
Q_EFF_POLICY_LEGACY_LABEL = "Compatibility: divide q_eff_e by tortuosity"
Q_EFF_POLICY_LUMPED_LABEL = "Lumped: use q_eff_e directly"
Q_EFF_POLICY_UI_OPTIONS = (
    Q_EFF_POLICY_USE_CONFIG_LABEL,
    Q_EFF_POLICY_LEGACY_LABEL,
    Q_EFF_POLICY_LUMPED_LABEL,
)
Q_EFF_POLICY_LABEL_TO_VALUE = {
    Q_EFF_POLICY_LEGACY_LABEL: Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    Q_EFF_POLICY_LUMPED_LABEL: Q_EFF_TORTUOSITY_POLICY_LUMPED,
}
Q_EFF_POLICY_DETAILS = {
    Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA: (
        "Use when q_eff_e is calibrated as a raw per-binding coupling and extracellular tortuosity should "
        "reduce the effective OECT transduction."
    ),
    Q_EFF_TORTUOSITY_POLICY_LUMPED: (
        "Use when q_eff_e is already an effective receiver-level coupling fitted for the medium and device."
    ),
}
BUILT_IN_PRESET_OPTIONS = ("verify", "ieee", "production")
BUILT_IN_PRESET_DETAILS = {
    "verify": {
        "label": "Verify",
        "purpose": "Fast sanity-check run for UI, wiring, and cache validation.",
        "rows": (
            ("Seeds per point", "4", "Preset-owned Monte Carlo depth"),
            ("Sequence length", "200 symbols", "Fast SER/LoD smoke coverage"),
            ("Target CI", "0.02", "Loose adaptive stopping target"),
            ("Min CI seeds", "4", "Lower bound before adaptive stop"),
            ("Parallel modes", "3 when modes are not explicit", "Quick all-mode coverage"),
            ("CTRL default", "on", "Single CTRL branch unless overridden"),
        ),
    },
    "ieee": {
        "label": "IEEE",
        "purpose": "High-confidence run depth for statistically tighter sweeps.",
        "rows": (
            ("Seeds per point", "50", "Preset-owned Monte Carlo depth"),
            ("Sequence length", "2000 symbols", "Longer SER/statistical frame"),
            ("Target CI", "0.004", "Tighter adaptive stopping target"),
            ("LoD search", "<=100:6, <=150:8, >150:10 seeds; 250 symbols", "Distance-aware LoD screen"),
            ("Validation seeds", "12 max", "Final LoD validation cap"),
            ("Studies", "sensitivity, information retention", "Default pipeline study bundle"),
        ),
    },
    "production": {
        "label": "Production",
        "purpose": "Long batch run profile for broad sweeps and retained calibration diagnostics.",
        "rows": (
            ("Seeds per point", "50", "Inherited IEEE base depth"),
            ("Sequence length", "2000 symbols", "Inherited IEEE base frame"),
            ("LoD search", "600 symbols", "Longer production search frame"),
            ("LoD validation", "1000 symbols", "Explicit validation frame"),
            ("LoD concurrency", "16 distances", "Parallel distance validation"),
            ("Ts safety", "allow exceed; warn only", "Batch-friendly Stage 9 handling"),
        ),
    },
}
PERSISTED_UI_KEYS = {
    "selected_dashboard_page",
    "selected_results_page",
    "selected_stages",
    "selected_modes",
    "performance_mode_ui",
    "launch_ablation",
    "launch_ablation_parallel",
    "launch_share_ablation_workers",
    "launch_ablation_total_worker_budget",
    "launch_preset_enabled",
    "launch_isi_ablation",
    "launch_isi_parallel",
    "launch_progress",
    "launch_preset",
    "launch_num_seeds",
    "launch_randomize_seed_base",
    "launch_seed_base",
    "launch_sequence_length",
    "launch_parallel_modes",
    "launch_ts_parallel_auto",
    "launch_ts_parallel",
    "launch_shared_pool",
    "launch_point_workers",
    "launch_worker_oversubscription",
    "launch_target_ci",
    "launch_guard_factor",
    "launch_resume",
    "launch_recalibrate",
    "launch_freeze_calibration",
    "launch_force_noise_resample",
    "launch_enable_isi",
    "launch_advanced_control_overrides",
    "launch_q_eff_tortuosity_policy",
    "launch_adv_enable_isi",
    "launch_adv_force_noise_resample",
    "launch_adv_ablation_parallel",
    "launch_adv_parallel_modes",
    "launch_nm_grid",
    "launch_anchor_distance_um",
    "launch_lod_seq_len",
    "launch_distance_specs",
    "launch_lod_validate_seq_len",
    "launch_config_mode",
    "launch_config_text",
    "launch_config_path",
    "launch_custom_workers",
    "launch_runner_raw",
    "launch_run_final_raw",
}
NAVIGATION_UI_KEYS = {"selected_dashboard_page", "selected_results_page"}
NAVIGATION_STATE_KEYS = {
    "selected_dashboard_page": "_nav_selected_dashboard_page",
    "selected_results_page": "_nav_selected_results_page",
}
RUNTIME_UI_STATE_CACHE_KEY = "_dashboard_ui_state_cache"
PERSISTED_UI_PREFIXES = ("advanced_master_", "advanced_core_", "advanced_stage_")
RESET_DERIVED_UI_KEYS = {
    "_stage_toggle_sync_signature",
    "_maintenance_confirm_delay",
    "_clean_scope_confirm_delay",
    "_launch_destructive_confirm_delay",
    "_launch_safety_confirm_delay",
    "_launch_oect_current_confirm_delay",
    "_launch_stop_confirm_delay",
    "maintenance_confirm_phrase",
    "launch_stop_confirm_phrase",
    "launch_oect_current_mode_choice",
}
RESET_DERIVED_UI_PREFIXES = ("stage_toggle_",)
RESET_RUNTIME_SESSION_KEYS = {
    "active_run",
    "_active_run_restored",
    "_active_run_status",
    "_dashboard_resume_restored",
    "_dashboard_state_restored",
    RUNTIME_UI_STATE_CACHE_KEY,
    "_last_dashboard_page",
    "_live_telemetry_notice",
    "_nav_selected_dashboard_page",
    "_nav_selected_results_page",
    "_pending_ui_preset_state",
    "_pending_ui_state_updates",
    "_resume_toast_shown",
}
MASTER_ADVANCED_EXCLUDES = {
    "progress",
    "config",
    "resume",
    "logdir",
    "no_log",
    "fsync_logs",
    "transcript_dir",
    "no_transcript",
    "preset",
    "num_seeds",
    "seed_base",
    "sequence_length",
    "recalibrate",
    "freeze_calibration",
    "force_noise_resample",
    "baseline_isi",
    "enable_isi",
    "isi_ablation",
    "isi_parallel",
    "ts_parallel",
    "shared_pool",
    "point_workers",
    "modes",
    "parallel_modes",
    "run_stages",
    "ablation",
    "ablation_parallel",
    "share_ablation_workers",
    "ablation_total_worker_budget",
    "max_workers",
    "beast_mode",
    "extreme_mode",
    "target_ci",
    "guard_factor",
    "nm_grid",
    "distances",
    "lod_seq_len",
    "lod_validate_seq_len",
    "studies",
    "run_final_extra_args",
    "reset",
    "maintenance_dry_run",
    "maintenance_log",
    "list_maintenance",
    "list_stages",
    "maintenance_only",
    "yes",
    "clear_threshold_cache",
    "clear_lod_state",
    "clear_seed_cache",
    "clear_distance",
    "clear_nm",
    "reset_stage",
    "clear_run_state",
    "nuke_results",
}
MASTER_ADVANCED_EXCLUDES.update({f"stage{stage_id}_extra_args" for stage_id in range(5, 13)})
CORE_ADVANCED_EXCLUDES = {
    "mode",
    "modes",
    "config",
    "num_seeds",
    "seed_base",
    "sequence_length",
    "run_stages",
    "progress",
    "resume",
    "logdir",
    "no_log",
    "fsync_logs",
    "transcript_dir",
    "no_transcript",
    "recalibrate",
    "max_workers",
    "beast_mode",
    "extreme_mode",
    "freeze_calibration",
    "guard_factor",
    "nm_grid",
    "distances",
    "lod_seq_len",
    "lod_validate_seq_len",
    "target_ci",
    "use_ctrl",
    "ablation",
    "ablation_parallel",
    "force_noise_resample",
    "enable_isi",
    "disable_isi",
    "parallel_modes",
    "merge_ablation_csvs",
    "merge_data_dir",
    "merge_stages",
}
STAGE_ADVANCED_EXCLUDES = {
    "config",
    "progress",
    "logdir",
    "no_log",
    "fsync_logs",
    "transcript_dir",
    "no_transcript",
}
STAGE_PROTECTED_RAW_DEST_ALIASES: dict[int, set[str]] = {
    9: {"use_ctrl"},
}
RESTORED_ACTIVE_RUN_REQUIRED_KEYS = (
    "pid",
    "started_at",
    "runner",
    "label",
    "log_path",
    "command_display",
)


def _dest_from_cli_flag(flag: str) -> str:
    return str(flag).lstrip("-").replace("-", "_")


def _protected_stage_raw_exclude_dests(stage_id: int) -> set[str]:
    return {
        *(_dest_from_cli_flag(flag) for flag in PROTECTED_STAGE_RAW_FLAGS.get(int(stage_id), ())),
        *STAGE_PROTECTED_RAW_DEST_ALIASES.get(int(stage_id), set()),
    } - STAGE_ADVANCED_EXCLUDES


STAGE_SPECIFIC_ADVANCED_EXCLUDES: dict[int, set[str]] = {
    8: _protected_stage_raw_exclude_dests(8) | {"ts_parallel"},
    9: _protected_stage_raw_exclude_dests(9),
    10: _protected_stage_raw_exclude_dests(10),
}
DESTRUCTIVE_LAUNCH_FLAGS = {
    "--reset",
    "--clear-threshold-cache",
    "--clear-lod-state",
    "--clear-seed-cache",
    "--clear-distance",
    "--clear-nm",
    "--reset-stage",
    "--clear-run-state",
    "--nuke-results",
}
STAGE_DESTRUCTIVE_LAUNCH_FLAGS: dict[int, set[str]] = {
    10: {"--force"},
}
MAINTENANCE_CONTEXT_FLAGS = {
    "--maintenance-only",
    "--maintenance-dry-run",
    "--maintenance-log",
    "--list-maintenance",
    "--list-stages",
    "--yes",
}
DASHBOARD_OWNED_RAW_FLAGS = {
    "--config",
    "--preset",
    "-preset",
    "--run-stages",
    "--modes",
    "--mode",
    "--num-seeds",
    "--seed-base",
    "--sequence-length",
    "--progress",
    "--resume",
    "--recalibrate",
    "--freeze-calibration",
    "--force-noise-resample",
    "--baseline-isi",
    "--enable-isi",
    "--disable-isi",
    "--isi-ablation",
    "--isi-parallel",
    "--ts-parallel",
    "--shared-pool",
    "--point-workers",
    "--parallel-modes",
    "--ablation",
    "--ablation-parallel",
    "--share-ablation-workers",
    "--ablation-total-worker-budget",
    "--max-workers",
    "--beast-mode",
    "--extreme-mode",
    "--target-ci",
    "--guard-factor",
    "--nm-grid",
    "--distances",
    "--lod-seq-len",
    "--lod-validate-seq-len",
    "--studies",
    "--run-final-extra-args",
    "--logdir",
    "--no-log",
    "--fsync-logs",
    "--transcript-dir",
    "--no-transcript",
    "--merge-ablation-csvs",
    "--merge-data-dir",
    "--merge-stages",
}
RUNNER_RAW_BLOCKED_FLAGS = DASHBOARD_OWNED_RAW_FLAGS | DESTRUCTIVE_LAUNCH_FLAGS | MAINTENANCE_CONTEXT_FLAGS
RAW_ABBREVIATION_PROTECTED_FLAGS = RUNNER_RAW_BLOCKED_FLAGS
CORE_CHILD_RAW_BLOCKED_FLAGS = RUNNER_RAW_BLOCKED_FLAGS | {
    "--with-ctrl",
    "--no-ctrl",
    "--use-ctrl",
    "--no-ctrl",
}
MASTER_ADVANCED_GROUPS = (
    ParserCategoryGroup(
        title="Timing & ISI policy",
        dests=(
            "decision_window_policy",
            "decision_window_frac",
            "allow_ts_exceed",
            "ts_cap_s",
            "isi_memory_cap",
            "guard_max_ts",
            "guard_samples_cap",
            "ts_warn_only",
        ),
        description="Policy-level timing and ISI controls that shape how symbol windows and Ts limits are enforced.",
    ),
    ParserCategoryGroup(
        title="LoD search & retries",
        dests=(
            "analytic_lod_bracket",
            "lod_debug",
            "lod_distance_concurrency",
            "lod_distance_warmup_count",
            "lod_distance_timeout_s",
            "lod_max_nm",
            "lod_num_seeds",
            "lod_screen_delta",
            "lod_skip_retry",
            "max_lod_validation_seeds",
            "max_symbol_duration_s",
            "max_ts_for_lod",
            "min_ci_seeds",
            "min_decision_points",
            "watchdog_secs",
            "nonlod_watchdog_secs",
            "seed_timeout_retries",
            "seed_timeout_restarts",
        ),
        description="Search-budget, timeout, and retry knobs for long LoD workloads.",
    ),
    ParserCategoryGroup(
        title="SER & calibration",
        dests=(
            "cal_eps_rel",
            "cal_min_samples",
            "cal_min_seeds",
            "cal_patience",
            "ser_refine",
            "ser_refine_points",
            "ser_target",
            "store_calibration_stats",
        ),
        description="Threshold calibration and SER-refinement settings that affect data quality and runtime.",
    ),
    ParserCategoryGroup(
        title="Mode & study extras",
        dests=(
            "channel_suite",
            "csk_baselines",
            "nt_pairs",
            "nm_grid_mosk",
            "nm_grid_csk",
            "nm_grid_hybrid",
            "correlation_mode",
            "realistic_onsi",
            "validate_theory",
            "distance_sweep_nm_per_ctrl",
            "device_fom_nm_per_ctrl",
        ),
        description=(
            "Mode-specific studies and correlation policy controls. "
            "Fixed-rho uses YAML/config rho values; calibration-rho is an explicit robustness mode that records raw rho measurements while using calibration-applied/fallback rho at runtime. "
            "Stage 9 Ts sweeps inherit this choice, so short-Ts SER/throughput curves use the same noise-correlation policy."
        ),
    ),
    ParserCategoryGroup(
        title="Adaptive CTRL",
        dests=("ctrl_auto", "ctrl_rho_min_abs", "ctrl_snr_min_gain_db"),
        description="Controls for adaptive CTRL channel enable/disable decisions.",
    ),
    ParserCategoryGroup(
        title="System behavior",
        dests=("inhibit_sleep", "keep_display_on"),
        description="Workstation-behavior settings for long unattended runs.",
    ),
)
CORE_ADVANCED_GROUPS = (
    ParserCategoryGroup(
        title="Detector & channel",
        dests=("channel_profile", "detector_mode", "debug_calibration", "variant", "verbose"),
        description="Core runtime choices for the detector stack and physical channel layout.",
    ),
    ParserCategoryGroup(
        title="ISI & distance sweeps",
        dests=("disable_isi", "isi_sweep", "distance_sweep", "distance_sweep_nm"),
        description="Controls that change which ISI and distance branches the core child runs execute.",
    ),
    ParserCategoryGroup(
        title="Noise & analytic modes",
        dests=("noise_only_seeds", "noise_only_seq_len", "skip_noise_sweep", "analytic_noise_all", "lod_analytic_noise"),
        description="Noise-only sampling and analytic approximations for the core runner.",
    ),
    ParserCategoryGroup(
        title="CSK controls",
        dests=("csk_level_scheme", "csk_target", "csk_dual"),
        description="CSK-specific detection and target-selection controls.",
    ),
    ParserCategoryGroup(
        title="Merge & export",
        dests=("merge_ablation_csvs", "merge_data_dir", "merge_stages"),
        description="CSV merge and maintenance helpers for stitched outputs.",
    ),
)


@contextmanager
def _panel_section(title: str, caption: str | None = None):
    with st.container(border=True):
        st.markdown('<div class="mcvd-panel-start" aria-hidden="true"></div>', unsafe_allow_html=True)
        st.markdown(f"### {title}")
        if caption:
            st.caption(caption)
        yield


def _collect_persistable_ui_state() -> dict[str, Any]:
    payload: dict[str, Any] = {}
    compacted_large_config = False
    config_text_value = st.session_state.get("launch_config_text")
    _clear_total_worker_budget_when_sharing_ablation_workers()
    cached_state = st.session_state.get(RUNTIME_UI_STATE_CACHE_KEY)
    if isinstance(cached_state, dict):
        for key, value in cached_state.items():
            if key in NAVIGATION_UI_KEYS:
                continue
            if key in PERSISTED_UI_KEYS:
                _store_persistable_ui_value(payload, str(key), value)
            elif str(key).startswith(PERSISTED_UI_PREFIXES) and _is_safe_persisted_value(value):
                _store_persistable_ui_value(payload, str(key), value)
    if isinstance(config_text_value, str) and len(config_text_value) > PERSISTED_CONFIG_TEXT_LIMIT_CHARS:
        try:
            config_path, _ = _validate_and_write_config_override(config_text_value)
        except Exception:
            pass
        else:
            payload["launch_config_mode"] = "Custom path"
            payload["launch_config_path"] = config_path
            compacted_large_config = True
    for key, value in st.session_state.items():
        if key in NAVIGATION_UI_KEYS:
            continue
        if compacted_large_config and key in {"launch_config_text", "launch_config_mode", "launch_config_path"}:
            continue
        if key in PERSISTED_UI_KEYS:
            _store_persistable_ui_value(payload, key, value)
        elif key.startswith(PERSISTED_UI_PREFIXES) and _is_safe_persisted_value(value):
            _store_persistable_ui_value(payload, key, value)
    payload["selected_dashboard_page"] = _navigation_value(
        "selected_dashboard_page",
        MAIN_SECTION_OPTIONS,
        MAIN_SECTION_OPTIONS[0],
    )
    payload["selected_results_page"] = _navigation_value(
        "selected_results_page",
        RESULTS_SECTION_OPTIONS,
        RESULTS_SECTION_OPTIONS[0],
    )
    if payload.get("launch_share_ablation_workers") is True:
        payload["launch_ablation_total_worker_budget"] = False
    _remember_runtime_ui_state(payload)
    return payload


def _clear_total_worker_budget_when_sharing_ablation_workers() -> None:
    if bool(st.session_state.get("launch_share_ablation_workers", False)):
        st.session_state["launch_ablation_total_worker_budget"] = False


def _clear_isi_parallel_when_unavailable() -> None:
    st.session_state["launch_isi_parallel"] = False


def _store_persistable_ui_value(payload: dict[str, Any], key: str, value: Any) -> None:
    if key == "launch_progress":
        value = _sanitize_choice_state(value, DASHBOARD_PROGRESS_OPTIONS, DASHBOARD_DEFAULT_PROGRESS)
    if isinstance(value, str):
        if key == "launch_config_text" and len(value) > PERSISTED_CONFIG_TEXT_LIMIT_CHARS:
            try:
                config_path, _ = _validate_and_write_config_override(value)
            except Exception:
                return
            payload["launch_config_mode"] = "Custom path"
            payload["launch_config_path"] = config_path
            return
        if len(value) > PERSISTED_TEXT_LIMIT_CHARS:
            return
    payload[key] = value


def _remember_runtime_ui_state(ui_state: dict[str, Any]) -> None:
    cached = st.session_state.get(RUNTIME_UI_STATE_CACHE_KEY)
    runtime_cache = dict(cached) if isinstance(cached, dict) else {}
    for key, value in ui_state.items():
        key_text = str(key)
        if key_text in NAVIGATION_UI_KEYS:
            continue
        if key_text in PERSISTED_UI_KEYS or key_text.startswith(PERSISTED_UI_PREFIXES):
            runtime_cache[key_text] = value
    st.session_state[RUNTIME_UI_STATE_CACHE_KEY] = runtime_cache


def _restore_runtime_ui_state_defaults(*, overwrite: bool = False) -> None:
    cached = st.session_state.get(RUNTIME_UI_STATE_CACHE_KEY)
    if not isinstance(cached, dict):
        return
    sanitized = _sanitize_persisted_ui_state(cached)
    for key, value in sanitized.items():
        if key in NAVIGATION_UI_KEYS:
            continue
        if key in PERSISTED_UI_KEYS or key.startswith(PERSISTED_UI_PREFIXES):
            if overwrite:
                st.session_state[key] = value
            else:
                st.session_state.setdefault(key, value)


def _navigation_value(public_key: str, options: Sequence[str], default: str) -> str:
    private_key = NAVIGATION_STATE_KEYS[public_key]
    return _sanitize_choice_state(
        st.session_state.get(public_key, st.session_state.get(private_key, default)),
        options,
        default,
    )


def _sync_navigation_state(public_key: str, options: Sequence[str], default: str) -> str:
    value = _navigation_value(public_key, options, default)
    private_key = NAVIGATION_STATE_KEYS[public_key]
    st.session_state[private_key] = value
    st.session_state[public_key] = value
    return value


def _remember_navigation_state(
    public_key: str,
    value: Any,
    options: Sequence[str],
    default: str,
    *,
    widget_rendered: bool = False,
) -> str:
    """Store a navigation choice in the private key and, if still allowed, the widget key.

    Streamlit forbids assigning a widget-bound key after its widget was created in
    the same script run, so callers that run after the selector pass
    ``widget_rendered=True`` and only the private key is updated; the next run's
    ``_sync_navigation_state`` copies it to the widget key before the widget exists.
    """
    sanitized = _sanitize_choice_state(value, options, default)
    st.session_state[NAVIGATION_STATE_KEYS[public_key]] = sanitized
    if not widget_rendered:
        st.session_state[public_key] = sanitized
    return sanitized


def _clamp_launch_parallel_modes(parallel_mode_max: int) -> None:
    if "launch_parallel_modes" not in st.session_state:
        return
    _clamp_session_int_state(
        st.session_state,
        "launch_parallel_modes",
        1,
        minimum=1,
        maximum=int(parallel_mode_max),
    )


def _clamp_session_int_state(
    session_state: Any,
    key: str,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = session_state.get(key, default) if hasattr(session_state, "get") else default
    clamped = _clamp_int_state(value, default, minimum=minimum, maximum=maximum)
    session_state[key] = clamped
    return clamped


def _resettable_dashboard_state_key(key: str) -> bool:
    return (
        key in PERSISTED_UI_KEYS
        or key in RESET_DERIVED_UI_KEYS
        or key.startswith(PERSISTED_UI_PREFIXES)
        or key.startswith(RESET_DERIVED_UI_PREFIXES)
        or key.startswith("launch_")
    )


def _clear_live_dashboard_state_after_reset() -> None:
    for key in list(st.session_state):
        key_text = str(key)
        if _resettable_dashboard_state_key(key_text) or key_text in RESET_RUNTIME_SESSION_KEYS:
            st.session_state.pop(key, None)

    st.session_state["active_run"] = None
    st.session_state["_active_run_restored"] = False
    st.session_state["_dashboard_resume_restored"] = False
    st.session_state["_active_run_status"] = {"pid": None, "running": False}


def _active_run_for_persistence() -> dict[str, Any] | None:
    active_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
    if _active_run_is_live(active_run):
        return active_run
    return None


def _active_run_is_live(active_run: dict[str, Any] | None) -> bool:
    if not isinstance(active_run, dict):
        return False
    return active_run_is_running(active_run)


def _active_run_has_restore_schema(active_run: Mapping[str, Any]) -> bool:
    for key in RESTORED_ACTIVE_RUN_REQUIRED_KEYS:
        value = active_run.get(key)
        if value is None:
            return False
        if key in {"runner", "label", "log_path", "command_display"} and not str(value).strip():
            return False
    try:
        pid = int(active_run.get("pid"))
        started_at = float(active_run.get("started_at"))
    except (TypeError, ValueError):
        return False
    return pid > 0 and math.isfinite(started_at)


def _restorable_active_run(active_run: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(active_run, dict):
        return None
    if not _active_run_has_restore_schema(active_run):
        return None
    return active_run if _active_run_is_live(active_run) else None


def _active_run_text(active_run: Mapping[str, Any], key: str, fallback: str) -> str:
    value = active_run.get(key)
    text = str(value).strip() if value is not None else ""
    return text or fallback


def _active_run_log_name(active_run: Mapping[str, Any]) -> str:
    value = active_run.get("log_path")
    text = str(value).strip() if value is not None else ""
    return Path(text).name if text else "log unavailable"


def _global_active_run() -> dict[str, Any] | None:
    payload = load_dashboard_run_state()
    return _restorable_active_run(cast(dict[str, Any] | None, payload.get("active_run")))


def _current_active_run() -> dict[str, Any] | None:
    active_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
    if _active_run_is_live(active_run):
        return active_run
    persisted_active_run = _global_active_run()
    if persisted_active_run is not None:
        st.session_state["active_run"] = persisted_active_run
        st.session_state["_active_run_restored"] = True
        st.session_state["_dashboard_resume_restored"] = True
        return persisted_active_run
    return None


def _clear_dashboard_caches() -> None:
    clear_progress_state_cache()
    sidebar_snapshot_cache.clear()
    workbench_snapshot_cache.clear()
    system_map_snapshot_cache.clear()
    snapshot_cache.clear()
    dataset_catalog.clear()
    figure_catalog.clear()
    log_catalog.clear()
    workspace_catalog.clear()
    dataset_cache.clear()
    dataset_preview_cache.clear()
    json_preview_cache.clear()
    diagnostics_session_catalog.clear()
    workspace_children_catalog.clear()
    diagnostics_cache.clear()
    artifact_health_cache.clear()
    _cached_recent_results.clear()


def _default_dashboard_ui_state() -> dict[str, Any]:
    return {
        "selected_dashboard_page": MAIN_SECTION_OPTIONS[0],
        "selected_results_page": RESULTS_SECTION_OPTIONS[0],
        "selected_stages": list(DEFAULT_STAGE_IDS),
        "selected_modes": list(ALL_MODES),
        "performance_mode_ui": "normal",
        "launch_ablation": "both",
        "launch_ablation_parallel": False,
        "launch_share_ablation_workers": False,
        "launch_ablation_total_worker_budget": False,
        "launch_preset_enabled": False,
        "launch_isi_ablation": "on",
        "launch_isi_parallel": False,
        "launch_progress": DASHBOARD_DEFAULT_PROGRESS,
        "launch_preset": "verify",
        "launch_num_seeds": 6,
        "launch_randomize_seed_base": False,
        "launch_seed_base": None,
        "launch_sequence_length": 400,
        "launch_parallel_modes": 1,
        "launch_ts_parallel_auto": True,
        "launch_ts_parallel": 1,
        "launch_shared_pool": False,
        "launch_point_workers": 0,
        "launch_worker_oversubscription": False,
        "launch_target_ci": "",
        "launch_guard_factor": "",
        "launch_resume": True,
        "launch_recalibrate": False,
        "launch_freeze_calibration": False,
        "launch_force_noise_resample": False,
        "launch_enable_isi": False,
        "launch_advanced_control_overrides": False,
        "launch_q_eff_tortuosity_policy": Q_EFF_POLICY_USE_CONFIG_LABEL,
        "launch_adv_enable_isi": "Control panel",
        "launch_adv_force_noise_resample": "Control panel",
        "launch_adv_ablation_parallel": "Control panel",
        "launch_adv_parallel_modes": 0,
        "launch_nm_grid": "",
        "launch_anchor_distance_um": "",
        "launch_lod_seq_len": "",
        "launch_distance_specs": "",
        "launch_lod_validate_seq_len": "",
        "launch_config_mode": "Default",
        "launch_config_text": load_default_config_text(),
        "launch_config_path": str(CONFIG_PATH),
        "launch_custom_workers": None,
        "launch_runner_raw": "",
        "launch_run_final_raw": "",
    }


def _default_launch_form_state() -> dict[str, Any]:
    defaults = _default_dashboard_ui_state()
    defaults.pop("selected_dashboard_page", None)
    defaults.pop("selected_results_page", None)
    return defaults


def _coerce_bool_state(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return bool(default)


def _clamp_int_state(value: Any, default: int, *, minimum: int, maximum: int | None = None) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    if number < minimum:
        number = minimum
    if maximum is not None and number > maximum:
        number = maximum
    return number


def _sanitize_choice_state(value: Any, options: Sequence[str], default: str) -> str:
    candidate = str(value)
    return candidate if candidate in options else default


def _coerce_dashboard_launch_progress_state() -> str:
    current = str(st.session_state.get("launch_progress", DASHBOARD_DEFAULT_PROGRESS))
    if current not in DASHBOARD_PROGRESS_OPTIONS:
        current = DASHBOARD_DEFAULT_PROGRESS
        st.session_state["launch_progress"] = current
    return current


def _sanitize_modes_state(value: Any, default: Sequence[str]) -> list[str]:
    sequence = value if isinstance(value, (list, tuple, set)) else [value]
    modes = [str(mode) for mode in sequence if str(mode) in ALL_MODES]
    return list(dict.fromkeys(modes)) or list(default)


def _sanitize_stages_state(value: Any, default: Sequence[int]) -> list[int]:
    sequence = value if isinstance(value, (list, tuple, set)) else [value]
    stages: list[int] = []
    for item in sequence:
        try:
            stage_id = int(item)
        except (TypeError, ValueError):
            continue
        if stage_id in STAGE_BY_ID and stage_id not in stages:
            stages.append(stage_id)
    return list(sort_stage_ids(stages or list(default)))


def _is_safe_persisted_value(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_safe_persisted_value(item) for item in value)
    return False


def _sanitize_persisted_ui_state(ui_state: dict[str, Any]) -> dict[str, Any]:
    defaults = _default_dashboard_ui_state()
    sanitized: dict[str, Any] = {}
    bool_keys = {
        "launch_ablation_parallel",
        "launch_share_ablation_workers",
        "launch_ablation_total_worker_budget",
        "launch_preset_enabled",
        "launch_isi_parallel",
        "launch_shared_pool",
        "launch_resume",
        "launch_recalibrate",
        "launch_freeze_calibration",
        "launch_force_noise_resample",
        "launch_enable_isi",
        "launch_advanced_control_overrides",
        "launch_worker_oversubscription",
        "launch_randomize_seed_base",
        "launch_ts_parallel_auto",
    }
    text_keys = {
        "launch_target_ci",
        "launch_guard_factor",
        "launch_nm_grid",
        "launch_anchor_distance_um",
        "launch_lod_seq_len",
        "launch_distance_specs",
        "launch_lod_validate_seq_len",
        "launch_config_text",
        "launch_config_path",
        "launch_runner_raw",
        "launch_run_final_raw",
    }
    choice_options = {
        "selected_dashboard_page": MAIN_SECTION_OPTIONS,
        "selected_results_page": RESULTS_SECTION_OPTIONS,
        "performance_mode_ui": ("normal", "beast", "extreme", "custom"),
        "launch_ablation": ("both", "on", "off"),
        "launch_isi_ablation": ("on", "both"),
        "launch_progress": DASHBOARD_PROGRESS_OPTIONS,
        "launch_preset": BUILT_IN_PRESET_OPTIONS,
        "launch_config_mode": ("Default", "Edited YAML", "Custom path"),
        "launch_q_eff_tortuosity_policy": Q_EFF_POLICY_UI_OPTIONS,
        "launch_adv_enable_isi": ("Control panel", "Force enabled", "Force disabled"),
        "launch_adv_force_noise_resample": ("Control panel", "Force enabled", "Force disabled"),
        "launch_adv_ablation_parallel": ("Control panel", "Force enabled", "Force disabled"),
    }

    for key, value in ui_state.items():
        if key.startswith(PERSISTED_UI_PREFIXES):
            if _is_safe_persisted_value(value):
                sanitized[key] = value
            continue
        if key not in PERSISTED_UI_KEYS or key not in defaults:
            continue
        default = defaults[key]
        if key == "selected_modes":
            sanitized[key] = _sanitize_modes_state(value, cast(Sequence[str], default))
        elif key == "selected_stages":
            sanitized[key] = _sanitize_stages_state(value, cast(Sequence[int], default))
        elif key in choice_options:
            sanitized[key] = _sanitize_choice_state(value, choice_options[key], str(default))
        elif key in bool_keys:
            sanitized[key] = _coerce_bool_state(value, bool(default))
        elif key == "launch_num_seeds":
            sanitized[key] = _clamp_int_state(value, int(default), minimum=1, maximum=30)
        elif key == "launch_seed_base":
            sanitized[key] = None if value in (None, "") else _clamp_int_state(value, 2026, minimum=0, maximum=2**32 - 1)
        elif key == "launch_sequence_length":
            sanitized[key] = _clamp_int_state(value, int(default), minimum=100, maximum=2000)
        elif key == "launch_parallel_modes":
            sanitized[key] = _clamp_int_state(value, int(default), minimum=1, maximum=len(ALL_MODES))
        elif key == "launch_adv_parallel_modes":
            sanitized[key] = _clamp_int_state(value, int(default), minimum=0, maximum=len(ALL_MODES))
        elif key == "launch_ts_parallel":
            sanitized[key] = _clamp_int_state(value, int(default), minimum=1)
        elif key == "launch_point_workers":
            sanitized[key] = _clamp_int_state(value, int(default), minimum=0)
        elif key == "launch_custom_workers":
            sanitized[key] = None if value in (None, "") else _clamp_int_state(value, 1, minimum=1)
        elif key in text_keys:
            sanitized[key] = str(value)
    if sanitized.get("launch_share_ablation_workers") is True:
        sanitized["launch_ablation_total_worker_budget"] = False
    sanitized_stage_ids = [
        int(stage_id)
        for stage_id in sanitized.get("selected_stages", defaults["selected_stages"])
    ]
    sanitized_ablation = str(sanitized.get("launch_ablation", defaults["launch_ablation"]))
    sanitized_uses_pipeline_runner = (
        any(not is_core_stage(stage_id) for stage_id in sanitized_stage_ids)
        or sanitized_ablation == "both"
    )
    if (
        not sanitized_uses_pipeline_runner
        or sanitized.get("launch_enable_isi") is not True
        or sanitized.get("launch_isi_ablation", defaults["launch_isi_ablation"]) != "both"
    ):
        sanitized["launch_isi_parallel"] = False
    return sanitized


def _reset_dashboard_form_state() -> None:
    current_navigation = {
        "selected_dashboard_page": _navigation_value(
            "selected_dashboard_page",
            MAIN_SECTION_OPTIONS,
            MAIN_SECTION_OPTIONS[0],
        ),
        "selected_results_page": _navigation_value(
            "selected_results_page",
            RESULTS_SECTION_OPTIONS,
            RESULTS_SECTION_OPTIONS[0],
        ),
    }
    keys_to_clear = [
        key
        for key in list(st.session_state)
        if _resettable_dashboard_state_key(str(key))
    ]
    for key in keys_to_clear:
        st.session_state.pop(key, None)

    for key, value in _default_dashboard_ui_state().items():
        st.session_state[key] = value
    for key, value in current_navigation.items():
        if key == "selected_dashboard_page":
            _remember_navigation_state(key, value, MAIN_SECTION_OPTIONS, MAIN_SECTION_OPTIONS[0])
        else:
            _remember_navigation_state(key, value, RESULTS_SECTION_OPTIONS, RESULTS_SECTION_OPTIONS[0])

    persist_dashboard_ui_state(
        _collect_persistable_ui_state(),
        active_run=_active_run_for_persistence(),
    )


def _restore_persisted_dashboard_state() -> None:
    if st.session_state.get("_dashboard_state_restored"):
        return

    restored = False
    payload = load_dashboard_run_state()
    ui_state = payload.get("ui_state")
    if isinstance(ui_state, dict):
        sanitized_ui_state = _sanitize_persisted_ui_state(ui_state)
        for key, value in sanitized_ui_state.items():
            st.session_state.setdefault(key, value)
        _remember_runtime_ui_state(sanitized_ui_state)
        restored = restored or bool(sanitized_ui_state)

    active_run = _restorable_active_run(cast(dict[str, Any] | None, payload.get("active_run")))
    if active_run is not None and st.session_state.get("active_run") is None:
        st.session_state["active_run"] = active_run
        st.session_state["_active_run_restored"] = True
        restored = True

    if restored:
        st.session_state["_dashboard_resume_restored"] = True

    st.session_state["_dashboard_state_restored"] = True


def _maybe_show_resume_toast() -> None:
    if st.session_state.get("_dashboard_resume_restored") and not st.session_state.get("_resume_toast_shown"):
        st.toast("Resumed previous dashboard state.", duration="short")
        st.session_state["_resume_toast_shown"] = True


# Cached functions below are read-only projections. Mutations clear them explicitly
# so a Streamlit rerun cannot present a stale workspace or process snapshot.
@st.cache_data(show_spinner=False, ttl=STATIC_METADATA_TTL_SECONDS)
def stage_entries_cache() -> list[Any]:
    return list(sort_stage_entries(STAGE_BY_ID.values()))


@st.cache_data(show_spinner=False, ttl=STATIC_METADATA_TTL_SECONDS)
def service_modules_cache() -> list[dict[str, str]]:
    return list_service_modules()


@st.cache_data(show_spinner=False, ttl=STATIC_METADATA_TTL_SECONDS)
def physics_modules_cache() -> list[dict[str, str]]:
    return list_physics_modules()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def sidebar_snapshot_cache() -> dict[str, Any]:
    raster_figures, vector_figures = figure_catalog()
    return {
        "project_root": PROJECT_ROOT,
        "counts": {
            "stages": len(stage_entries_cache()),
            "service_modules": len(service_modules_cache()),
            "datasets": len(dataset_catalog()),
            "figures": len(raster_figures) + len(vector_figures),
        },
    }


@st.cache_data(show_spinner=False, ttl=SNAPSHOT_TTL_SECONDS)
def workbench_snapshot_cache() -> dict[str, Any]:
    return {
        "stages": stage_entries_cache(),
        "config": load_default_config(),
    }


@st.cache_data(show_spinner=False, ttl=SNAPSHOT_TTL_SECONDS)
def system_map_snapshot_cache() -> dict[str, Any]:
    stage_entries = stage_entries_cache()
    services = service_modules_cache()
    physics = physics_modules_cache()
    return {
        "stages": stage_entries,
        "services": services,
        "physics": physics,
        "counts": {
            "stages": len(stage_entries),
            "service_modules": len(services),
            "physics_modules": len(physics),
        },
    }


@st.cache_data(show_spinner=False, ttl=SNAPSHOT_TTL_SECONDS)
def snapshot_cache() -> dict[str, Any]:
    return collect_workspace_snapshot()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def dataset_catalog() -> list[dict[str, Any]]:
    return discover_datasets()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def figure_catalog() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return discover_figures()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def log_catalog() -> list[dict[str, Any]]:
    return discover_logs()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def workspace_catalog() -> list[dict[str, Any]]:
    return discover_workspace_items()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def workspace_children_catalog(
    path_str: str,
    *,
    recursive: bool,
    include_dir_stats: bool,
    query: str = "",
    limit: int | None = None,
    scan_limit: int | None = None,
) -> list[dict[str, Any]]:
    return discover_workspace_children(
        Path(path_str),
        recursive=recursive,
        include_dir_stats=include_dir_stats,
        query=query,
        limit=limit,
        scan_limit=scan_limit,
    )


@st.cache_data(show_spinner=False, ttl=5)
def dataset_cache(path_str: str):
    return load_dataset(Path(path_str))


@st.cache_data(show_spinner=False, ttl=5)
def dataset_preview_cache(path_str: str, file_signature: str) -> dict[str, Any]:
    del file_signature
    return load_dataset_preview(Path(path_str))


@st.cache_data(show_spinner=False, ttl=5)
def dataset_plot_cache(path_str: str, file_signature: str) -> dict[str, Any]:
    del file_signature
    return load_dataset_plot_data(Path(path_str), max_rows=DATASET_PLOT_ROW_CAP)


@st.cache_data(show_spinner=False, ttl=5)
def json_preview_cache(path_str: str, kind: str = "cache") -> dict[str, Any]:
    return load_json_preview(Path(path_str), kind=kind)


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def diagnostics_session_catalog() -> list[dict[str, Any]]:
    return list_dashboard_sessions()


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def diagnostics_cache(session_id: str | None = None) -> dict[str, Any]:
    return summarize_dashboard_run(session_id=session_id)


@st.cache_data(show_spinner=False, ttl=CATALOG_TTL_SECONDS)
def artifact_health_cache(path_str: str, category: str, modified: float, size_bytes: int, is_dir: bool) -> dict[str, Any]:
    _ = (modified, size_bytes)
    return artifact_health_summary(Path(path_str), category=category, is_dir=is_dir)


def _init_state() -> None:
    st.session_state.setdefault("active_run", None)
    st.session_state.setdefault("_dashboard_state_restored", False)
    st.session_state.setdefault("_dashboard_resume_restored", False)
    st.session_state.setdefault("_active_run_restored", False)
    st.session_state.setdefault("_live_telemetry_notice", None)
    st.session_state.setdefault("_resume_toast_shown", False)
    _restore_persisted_dashboard_state()
    _restore_runtime_ui_state_defaults()
    st.session_state.setdefault("auto_refresh", True)
    st.session_state.setdefault("_active_run_status", {"pid": None, "running": False})
    st.session_state.setdefault("_pending_ui_state_updates", None)
    for key, value in _default_dashboard_ui_state().items():
        st.session_state.setdefault(key, value)
    _coerce_dashboard_launch_progress_state()
    _sync_navigation_state("selected_dashboard_page", MAIN_SECTION_OPTIONS, MAIN_SECTION_OPTIONS[0])
    _sync_navigation_state("selected_results_page", RESULTS_SECTION_OPTIONS, RESULTS_SECTION_OPTIONS[0])
    st.session_state.setdefault("workspace_notice", None)
    st.session_state.setdefault("maintenance_confirm", None)
    st.session_state.setdefault("launch_resume_confirm", None)
    st.session_state.setdefault("launch_destructive_confirm", None)
    st.session_state.setdefault("launch_safety_confirm", None)
    st.session_state.setdefault("launch_oect_current_confirm", None)
    st.session_state.setdefault("launch_clean_scope_confirm", None)
    st.session_state.setdefault("launch_stop_confirm", None)
    st.session_state.setdefault("workspace_batch_selection", [])
    st.session_state.setdefault("workspace_current_folder", "results")
    st.session_state.setdefault("workspace_selected_path", None)
    st.session_state.setdefault("workspace_explorer_scope_signature", None)


def _sync_theme_mode() -> None:
    st.html(
        """
        <script>
        (function() {
          const parentWindow = window.parent;
          const parentDoc = parentWindow.document;
          const root = parentDoc.documentElement;
          const body = parentDoc.body;
          if (!root || !body) {
            return;
          }

          const state = parentWindow.__mcvdThemeSyncState || {};

          const detectBackground = () => {
            const targets = [
              parentDoc.querySelector('[data-testid="stAppViewContainer"]'),
              parentDoc.querySelector('.stApp'),
              body,
            ].filter(Boolean);

            for (const target of targets) {
              const bg = parentWindow.getComputedStyle(target).backgroundColor || "";
              const match = bg.match(/\\d*\\.?\\d+/g);
              if (match && match.length >= 3) {
                const values = match.map(Number);
                const alpha = values.length >= 4 ? values[3] : 1;
                if (alpha <= 0) {
                  continue;
                }
                return values.slice(0, 3);
              }
            }
            return null;
          };

          const applyTheme = () => {
            const rgb = detectBackground();
            if (!rgb) {
              return;
            }
            const [r, g, b] = rgb;
            const luminance = (0.2126 * r) + (0.7152 * g) + (0.0722 * b);
            root.setAttribute("data-mcvd-theme", luminance >= 180 ? "light" : "dark");
          };

          state.applyTheme = applyTheme;

          if (!state.observer) {
            const observer = new parentWindow.MutationObserver(() => {
              parentWindow.requestAnimationFrame(state.applyTheme);
            });
            observer.observe(root, { attributes: true, attributeFilter: ["class", "style"] });
            observer.observe(body, { attributes: true, childList: true, subtree: true, attributeFilter: ["class", "style"] });
            if (parentDoc.head) {
              observer.observe(parentDoc.head, { childList: true, subtree: true, characterData: true });
            }
            state.observer = observer;
          }

          if (!state.intervalId) {
            state.intervalId = parentWindow.setInterval(() => {
              state.applyTheme();
            }, 500);
          }

          if (!state.mediaListener) {
            const media = parentWindow.matchMedia("(prefers-color-scheme: dark)");
            const mediaListener = () => {
              parentWindow.requestAnimationFrame(state.applyTheme);
            };
            if (typeof media.addEventListener === "function") {
              media.addEventListener("change", mediaListener);
            } else if (typeof media.addListener === "function") {
              media.addListener(mediaListener);
            }
            state.mediaListener = mediaListener;
          }

          parentWindow.__mcvdThemeSyncState = state;
          applyTheme();
          parentWindow.requestAnimationFrame(applyTheme);
          setTimeout(applyTheme, 150);
          setTimeout(applyTheme, 700);
        })();
        </script>
        """,
        width="content",
        unsafe_allow_javascript=True,
    )


def _live_duration_timer_id(key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"mcvd-duration-timer-{digest}"


def _positive_finite_timestamp(value: object) -> float | None:
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    return timestamp if math.isfinite(timestamp) and timestamp > 0 else None


def _live_duration_ticker_html(timers: Sequence[tuple[str, float]]) -> str:
    specs = []
    for timer_id, started_at in timers:
        timestamp = _positive_finite_timestamp(started_at)
        if timer_id and timestamp is not None:
            specs.append({"id": str(timer_id), "startedAt": timestamp})
    if not specs:
        return ""

    payload = json.dumps(specs, ensure_ascii=True)
    return f"""
        <script>
        (function() {{
          const specs = {payload};
          let parentWindow = window;
          let parentDocument = document;
          try {{
            if (window.parent && window.parent.document) {{
              parentWindow = window.parent;
              parentDocument = window.parent.document;
            }}
          }} catch (error) {{
            parentWindow = window;
            parentDocument = document;
          }}
          const timers = parentWindow.__mcvdDurationTimers || {{}};
          const render = (totalSeconds) => {{
            const seconds = Math.max(0, Math.floor(totalSeconds));
            const minutes = Math.floor(seconds / 60);
            const secs = seconds % 60;
            const hours = Math.floor(minutes / 60);
            const mins = minutes % 60;
            if (hours > 0) {{
              return `${{hours}}h ${{mins}}m ${{secs}}s`;
            }}
            if (minutes > 0) {{
              return `${{minutes}}m ${{secs}}s`;
            }}
            return `${{secs}}s`;
          }};
          const findNode = (timerId) => {{
            return parentDocument.getElementById(timerId) || document.getElementById(timerId);
          }};
          for (const spec of specs) {{
            const timerId = spec.id;
            const startedAt = Number(spec.startedAt);
            const tick = () => {{
              const node = findNode(timerId);
              if (!node) {{
                return;
              }}
              node.textContent = render((Date.now() / 1000) - startedAt);
            }};
            if (timers[timerId]) {{
              parentWindow.clearInterval(timers[timerId]);
            }}
            tick();
            timers[timerId] = parentWindow.setInterval(tick, 1000);
          }}
          parentWindow.__mcvdDurationTimers = timers;
        }})();
        </script>
        """


def _render_live_duration_tickers(timers: Sequence[tuple[str, float]]) -> None:
    html = _live_duration_ticker_html(timers)
    if not html:
        return
    st.html(html, width="content", unsafe_allow_javascript=True)


def _metric_grid_html_with_value_ids(metrics: Sequence[tuple[str, str, str, str | None]]) -> str:
    cards = []
    for label, value, caption, value_id in metrics:
        id_attr = f' id="{escape(value_id, quote=True)}"' if value_id else ""
        cards.append(
            (
                '<div class="mcvd-metric">'
                f"<label>{escape(label)}</label>"
                f"<strong{id_attr}>{escape(value)}</strong>"
                f"<span>{escape(caption)}</span>"
                "</div>"
            )
        )
    return f'<div class="mcvd-metric-grid">{"".join(cards)}</div>'


def _render_live_elapsed_timer(started_at: float | None, *, key: str, label: str = "Live stopwatch") -> None:
    started_timestamp = _positive_finite_timestamp(started_at)
    if started_timestamp is None:
        return
    timer_id = _live_duration_timer_id(f"elapsed-{key}")
    initial_value = format_duration(max(0.0, time.time() - started_timestamp))
    st.html(
        f"""
        <div style="margin-top:0.35rem;font-size:0.88rem;color:var(--text-color,#6b7280);">
          <span style="font-weight:600;">{escape(label)}:</span>
          <span id="{timer_id}">{escape(initial_value)}</span>
        </div>
        {_live_duration_ticker_html(((timer_id, started_timestamp),))}
        """,
        width="content",
        unsafe_allow_javascript=True,
    )


def _apply_recipe(recipe: dict[str, object]) -> None:
    for key in list(st.session_state):
        if key.startswith(PERSISTED_UI_PREFIXES):
            st.session_state.pop(key, None)
    for key, value in _default_launch_form_state().items():
        st.session_state[key] = value

    recipe_stage_ids = recipe.get("stage_ids", DEFAULT_STAGE_IDS)
    recipe_modes = recipe.get("modes", ALL_MODES)
    st.session_state["selected_stages"] = (
        [int(stage_id) for stage_id in recipe_stage_ids]
        if isinstance(recipe_stage_ids, (list, tuple))
        else list(DEFAULT_STAGE_IDS)
    )
    st.session_state["selected_modes"] = (
        [str(mode) for mode in recipe_modes]
        if isinstance(recipe_modes, (list, tuple))
        else list(ALL_MODES)
    )
    st.session_state["launch_ablation"] = str(recipe.get("ablation", "both"))
    recipe_preset = recipe.get("preset")
    st.session_state["launch_preset_enabled"] = bool(recipe_preset)
    st.session_state["launch_preset"] = str(recipe_preset or "verify")
    st.session_state["recipe_ablation"] = str(recipe.get("ablation", "both"))
    st.session_state["recipe_preset"] = str(recipe_preset or "")


def _active_run_refresh_interval(active_run: dict[str, Any] | None, *, cadence: str = LIVE_MONITOR_INTERVAL) -> str | None:
    if not active_run or not st.session_state.get("auto_refresh"):
        return None
    if not _active_run_is_live(active_run):
        return None
    return cadence


def _scrollable_log_html(text: str) -> str:
    payload = text if text.strip() else "Log file exists but no output has been captured yet."
    return f'<div class="mcvd-log-view"><pre>{escape(payload)}</pre></div>'


def _file_signature(path: str | Path | None) -> tuple[str | None, int, int]:
    if path is None:
        return None, 0, 0
    candidate = Path(path)
    try:
        stat = candidate.stat()
    except OSError:
        return str(candidate), 0, 0
    return str(candidate), int(stat.st_mtime_ns), int(stat.st_size)


def _results_path_from_value(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    results_root = RESULTS_DIR.resolve(strict=False)
    raw_candidate = Path(str(value)).expanduser()
    if raw_candidate.is_absolute():
        candidates = [raw_candidate.resolve(strict=False)]
    else:
        project_root = PROJECT_ROOT.resolve(strict=False)
        candidates = [
            (project_root / raw_candidate).resolve(strict=False),
            (results_root / raw_candidate).resolve(strict=False),
        ]
    for candidate in candidates:
        try:
            candidate.relative_to(results_root)
        except ValueError:
            continue
        return candidate
    return None


def _active_run_results_path(active_run: dict[str, Any] | None, key: str) -> Path | None:
    if not isinstance(active_run, dict):
        return None
    return _results_path_from_value(active_run.get(key))


def _live_progress_state(path_str: str, modified_ns: int, size_bytes: int) -> ProgressState:
    _ = (modified_ns, size_bytes)
    return load_progress_state(path_str)


def _progress_state_for_run(active_run: dict[str, Any] | None) -> ProgressState:
    path_str, modified_ns, size_bytes = _file_signature(_active_run_results_path(active_run, "progress_path"))
    if not path_str or not modified_ns:
        return ProgressState()
    return _live_progress_state(path_str, modified_ns, size_bytes)


def _live_log_tail_text(path_str: str, modified_ns: int, size_bytes: int, max_lines: int, max_bytes: int) -> str:
    _ = (modified_ns, size_bytes)
    return tail_log(path_str, max_lines=max_lines, max_bytes=max_bytes)


def _live_log_tail(
    active_run: dict[str, Any] | None,
    *,
    max_lines: int = LIVE_LOG_LINES,
    max_bytes: int = LIVE_LOG_TAIL_BYTES,
) -> str:
    path_str, modified_ns, size_bytes = _file_signature(_active_run_results_path(active_run, "log_path"))
    if not path_str:
        return ""
    if not modified_ns:
        return "Log file exists but no output has been captured yet."
    return _live_log_tail_text(path_str, modified_ns, size_bytes, max_lines, max_bytes)


def _log_tail_needs_attention(log_tail: str) -> bool:
    normalized = str(log_tail or "").lower()
    return any(
        marker in normalized
        for marker in (
            "traceback",
            "[error]",
            "error:",
            "exception",
            "failed before the runner started",
        )
    )


@st.cache_data(show_spinner=False, ttl=RECENT_RESULTS_TTL_SECONDS)
def _cached_recent_results(started_at: float | None) -> dict[str, list[dict[str, Any]]]:
    return recent_results(started_at)


def _track_active_run_transition(active_run: dict[str, Any] | None, running: bool) -> None:
    previous = cast(dict[str, Any], st.session_state.get("_active_run_status", {"pid": None, "running": False}))
    current = {"pid": active_run.get("pid") if active_run else None, "running": bool(running)}
    st.session_state["_active_run_status"] = current
    if previous.get("pid") == current["pid"] and previous.get("running") and not current["running"]:
        _clear_dashboard_caches()
        st.rerun()


def _reset_live_telemetry_state(*, notice: str | None = None) -> None:
    previous_active_run = st.session_state.get("active_run")
    st.session_state["active_run"] = None
    st.session_state["_active_run_restored"] = False
    st.session_state["_dashboard_resume_restored"] = False
    st.session_state["_active_run_status"] = {"pid": None, "running": False}
    _clear_dashboard_caches()
    clear_dashboard_active_run(
        ui_state=_collect_persistable_ui_state(),
        active_run=previous_active_run if isinstance(previous_active_run, dict) else None,
    )
    if notice:
        st.session_state["_live_telemetry_notice"] = notice
    st.rerun()


def _mark_live_telemetry_stopped(active_run: dict[str, Any], *, notice: str | None = None) -> None:
    stopped_run = dict(active_run)
    stopped_run["stopped_at"] = time.time()
    stopped_run["stop_status"] = "stopped"
    st.session_state["active_run"] = stopped_run
    st.session_state["_active_run_restored"] = False
    st.session_state["_dashboard_resume_restored"] = False
    st.session_state["_active_run_status"] = {"pid": stopped_run.get("pid"), "running": False}
    _clear_dashboard_caches()
    clear_dashboard_active_run(
        ui_state=_collect_persistable_ui_state(),
        active_run=stopped_run,
    )
    if notice:
        st.session_state["_live_telemetry_notice"] = notice
    st.rerun()


def _request_stop_run_confirmation(active_run: dict[str, Any]) -> None:
    st.session_state["launch_stop_confirm"] = {
        "active_run": dict(active_run),
        "requested_at": time.time(),
    }
    st.session_state.pop("_launch_stop_confirm_delay", None)
    st.session_state.pop("launch_stop_confirm_phrase", None)


def _clear_stop_run_confirmation_state() -> None:
    st.session_state["launch_stop_confirm"] = None
    st.session_state.pop("_launch_stop_confirm_delay", None)
    st.session_state.pop("launch_stop_confirm_phrase", None)


def _stop_run_confirmation_remaining(
    payload: dict[str, Any],
    session_state: Any,
    *,
    now: float | None = None,
) -> float:
    delay_payload = {
        "active_run": payload.get("active_run"),
        "requested_at": payload.get("requested_at"),
    }
    fingerprint = _maintenance_payload_fingerprint(delay_payload)
    current = time.monotonic() if now is None else float(now)
    delay_state = session_state.get("_launch_stop_confirm_delay") if hasattr(session_state, "get") else None
    ready_at: float | None = None
    if isinstance(delay_state, dict) and delay_state.get("fingerprint") == fingerprint:
        try:
            ready_at = float(delay_state.get("ready_at"))
        except (TypeError, ValueError):
            ready_at = None
    if ready_at is None:
        ready_at = current + MAINTENANCE_CONFIRM_DELAY_SECONDS
        session_state["_launch_stop_confirm_delay"] = {
            "fingerprint": fingerprint,
            "ready_at": ready_at,
        }
    return max(0.0, ready_at - current)


def _parse_optional_int(raw_value: str, label: str, *, min_value: int | None = None) -> int | None:
    raw = raw_value.strip()
    if not raw:
        return None
    value = int(raw)
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be at least {min_value}.")
    return value


def _parse_optional_float(
    raw_value: str,
    label: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
) -> float | None:
    raw = raw_value.strip()
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite.")
    if min_value is not None:
        if min_exclusive and value <= min_value:
            raise ValueError(f"{label} must be greater than {min_value:g}.")
        if not min_exclusive and value < min_value:
            raise ValueError(f"{label} must be at least {min_value:g}.")
    return value


def _new_launch_seed_base() -> int:
    return secrets.randbelow(2**32)


def _coerce_launch_seed_base(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        seed_base = int(value)
    except (TypeError, ValueError):
        return None
    if seed_base < 0:
        return None
    return min(seed_base, 2**32 - 1)


def _ensure_launch_seed_base() -> int:
    seed_base = _coerce_launch_seed_base(st.session_state.get("launch_seed_base"))
    if seed_base is None:
        seed_base = _new_launch_seed_base()
    st.session_state["launch_seed_base"] = seed_base
    return seed_base


def _refresh_launch_seed_base_for_next_run() -> None:
    if bool(st.session_state.get("launch_randomize_seed_base", False)):
        st.session_state["launch_seed_base"] = _new_launch_seed_base()


def _format_cpu_summary(profile: CPUProfile) -> None:
    metrics = [
        ("Physical cores", str(profile.physical_cores), "Detected hardware cores"),
        ("Logical threads", str(profile.logical_threads), "System-wide concurrent threads"),
        ("Available threads", str(profile.available_threads), "Threads visible to this dashboard process"),
        ("Detection", profile.confidence_badge, profile.detection_detail),
    ]
    if profile.p_core_threads is not None:
        metrics.append(("P-core threads", str(profile.p_core_threads), f"High-performance threads detected via {profile.topology_source}"))
    st.markdown(metric_grid_html(metrics), unsafe_allow_html=True)

    note_bits = [profile.model_name]
    note_bits.append(f"Model source: {profile.model_source}")
    if profile.policy_display_name:
        policy_label = "Validated policy" if profile.policy_tier == "validated" else "Family policy"
        note_bits.append(f"{policy_label}: {profile.policy_display_name}")
    elif profile.efficiency_classes:
        note_bits.append("Efficiency classes: " + ", ".join(str(value) for value in profile.efficiency_classes))
    if profile.affinity_limited:
        note_bits.append("Process affinity is limiting the available thread pool.")
    st.caption(" • ".join(note_bits))


def _safe_worker_budget(profile: CPUProfile, performance_mode: str, custom_workers: int | None) -> int:
    if performance_mode == "custom" and custom_workers is not None and int(custom_workers) > 0:
        return max(1, int(custom_workers))
    mode = performance_mode if performance_mode in {"normal", "beast", "extreme"} else "normal"
    return max(1, int(recommended_workers(profile, mode)))


def _worker_oversubscription_hard_cap(profile: CPUProfile, safe_budget: int) -> int:
    return max(int(safe_budget), 2 * max(1, int(profile.available_threads)))


def _stage8_worker_limit(
    profile: CPUProfile,
    performance_mode: str,
    custom_workers: int | None,
    *,
    allow_oversubscription: bool,
) -> int:
    safe_budget = _safe_worker_budget(profile, performance_mode, custom_workers)
    if allow_oversubscription:
        return _worker_oversubscription_hard_cap(profile, safe_budget)
    return safe_budget


def _effective_stage8_point_workers(
    point_workers: int | None,
    safe_budget: int,
    *,
    stage8_selected: bool,
    uses_pipeline_runner: bool,
) -> int | None:
    if not stage8_selected or not uses_pipeline_runner:
        return None
    if point_workers is not None and int(point_workers) > 0:
        return int(point_workers)
    return max(1, int(safe_budget))


def _raw_flag_token(token: str) -> str:
    if not token.startswith("-"):
        return ""
    return token.split("=", 1)[0]


def _validate_raw_tokens(tokens: Sequence[str], *, blocked_flags: set[str], scope_label: str) -> None:
    protected_flags = set(blocked_flags) | RAW_ABBREVIATION_PROTECTED_FLAGS
    blocked = [
        token
        for token in tokens
        if any(token == flag or token.startswith(f"{flag}=") for flag in blocked_flags)
    ]
    abbreviated = []
    for token in tokens:
        flag = _raw_flag_token(str(token))
        if not flag.startswith("--") or flag in protected_flags:
            continue
        if any(protected.startswith(flag) for protected in protected_flags):
            abbreviated.append(token)
    if blocked:
        blocked_display = ", ".join(dict.fromkeys(blocked))
        raise ValueError(f"{scope_label} cannot override dashboard-owned flags: {blocked_display}")
    if abbreviated:
        abbreviated_display = ", ".join(dict.fromkeys(str(token) for token in abbreviated))
        raise ValueError(
            f"{scope_label} cannot use abbreviated dashboard-owned flags: {abbreviated_display}. "
            "Use the structured controls or the dashboard maintenance tools instead."
        )


def _tokens_from_raw(
    raw_value: str,
    *,
    blocked_flags: Sequence[str] = (),
    scope_label: str = "Raw CLI",
) -> tuple[str, ...]:
    raw = raw_value.strip()
    if not raw:
        return ()
    tokens = tuple(split_cli_tokens(raw))
    if blocked_flags:
        _validate_raw_tokens(tokens, blocked_flags=set(blocked_flags), scope_label=scope_label)
    return tokens


def _validate_parser_tokens(
    parser: Any,
    tokens: Sequence[str],
    *,
    scope_label: str,
    numeric_bounds_overrides: dict[str, tuple[float | None, bool, float | None, bool]] | None = None,
) -> None:
    if parser is None or not tokens:
        return
    stderr = StringIO()
    with redirect_stderr(stderr):
        try:
            parser.parse_args(list(tokens))
            validate_advanced_parser_tokens(
                parser,
                tokens,
                scope_label=scope_label,
                numeric_bounds_overrides=numeric_bounds_overrides,
            )
        except SystemExit as exc:
            detail = stderr.getvalue().strip().splitlines()
            message = detail[-1] if detail else f"parser exited with status {exc.code}"
            raise ValueError(f"{scope_label} contains invalid arguments: {message}") from None


def _stage_raw_cli_help(stage_id: int) -> str:
    if int(stage_id) == 8:
        return (
            "Optional child-only CLI for Stage 8. Use this only for unsurfaced sensitivity-study knobs. "
            "Suite-owned flags such as resume/force, progress, logging, point-workers, and freeze-calibration are blocked."
        )
    if int(stage_id) == 9:
        return (
            "Optional child-only CLI for Stage 9. Use this only for unsurfaced Ts-sweep science knobs. "
            "Suite-owned flags such as mode, CTRL, distance, ISI branch selection, progress, logging, and output naming are blocked."
        )
    return "Optional raw flags appended after the structured controls in this section."


def _stage_filter_options(stage_ids: Sequence[int]) -> list[int | None]:
    return [None, *sort_stage_ids(stage_ids)]


def _format_stage_filter_option(stage_id: int | None) -> str:
    if stage_id is None:
        return "All"
    detail = stage_detail(stage_id)
    title = detail.title if detail is not None else "Unclassified"
    return f"{stage_display_code(stage_id)} {title}"


def _format_stage_label(stage_id: int) -> str:
    entry = STAGE_BY_ID[int(stage_id)]
    return f"{stage_display_code(stage_id)} {entry.title}"


def _render_stage_selector(stage_entries: Sequence[Any], modes: Sequence[str]) -> list[int]:
    ordered_entries = tuple(sort_stage_entries(stage_entries))
    hybrid_selected = "Hybrid" in {str(mode) for mode in modes}
    selected_state = st.session_state.get("selected_stages")
    if selected_state is None:
        selected_seed = {int(stage_id) for stage_id in DEFAULT_STAGE_IDS}
    else:
        selected_seed = {int(stage_id) for stage_id in cast(Sequence[int], selected_state)}
    if not hybrid_selected:
        selected_seed.discard(12)

    sync_signature = (tuple(sorted(selected_seed)), bool(hybrid_selected))
    previous_signature = st.session_state.get("_stage_toggle_sync_signature")
    toggle_keys_present = {
        int(entry.stage_id): f"stage_toggle_{int(entry.stage_id)}" in st.session_state
        for entry in ordered_entries
    }
    signature_changed = previous_signature != sync_signature
    preserve_existing_toggles = not signature_changed or (
        previous_signature is None and any(toggle_keys_present.values())
    )
    for entry in ordered_entries:
        stage_id = int(entry.stage_id)
        toggle_key = f"stage_toggle_{stage_id}"
        disabled = stage_id == 12 and not hybrid_selected
        if disabled:
            st.session_state[toggle_key] = False
        elif preserve_existing_toggles and toggle_key in st.session_state:
            continue
        else:
            st.session_state[toggle_key] = stage_id in selected_seed

    stage_cols = st.columns(3, gap="medium")
    for index, entry in enumerate(ordered_entries):
        stage_id = int(entry.stage_id)
        toggle_key = f"stage_toggle_{stage_id}"
        disabled = stage_id == 12 and not hybrid_selected
        help_text = entry.description
        if disabled:
            help_text = "02B Hybrid HDS Grid requires Hybrid mode. Select Hybrid above to enable this stage."
            st.session_state[toggle_key] = False
        with stage_cols[index % len(stage_cols)]:
            st.checkbox(
                _format_stage_label(stage_id),
                key=toggle_key,
                disabled=disabled,
                help=help_text,
            )
            st.caption(entry.description)

    selected_stage_ids = [
        int(entry.stage_id)
        for entry in ordered_entries
        if bool(st.session_state.get(f"stage_toggle_{int(entry.stage_id)}", False))
    ]
    selected_stage_ids = list(sort_stage_ids(selected_stage_ids))
    st.session_state["selected_stages"] = selected_stage_ids
    st.session_state["_stage_toggle_sync_signature"] = (tuple(sorted(selected_stage_ids)), bool(hybrid_selected))
    return selected_stage_ids


def _column_index(columns: Sequence[str], preferred: str | None) -> int:
    if preferred is None:
        return 0
    try:
        return list(columns).index(preferred)
    except ValueError:
        return 0


def _write_config_override(config_text: str) -> str:
    CONFIG_OVERRIDE_DIR.mkdir(parents=True, exist_ok=True)
    path = _config_override_path(config_text)
    try:
        if path.exists() and path.read_text(encoding="utf-8") == config_text:
            return str(path)
    except OSError:
        pass
    temp_path = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temp_path.write_text(config_text, encoding="utf-8")
    temp_path.replace(path)
    return str(path)


def _config_override_path(config_text: str) -> Path:
    digest = hashlib.sha1(config_text.encode("utf-8")).hexdigest()[:12]
    return CONFIG_OVERRIDE_DIR / f"dashboard_config_{digest}.yaml"


def _validation_payload_with_absorbing_binding_opt_in(payload: dict[str, Any]) -> dict[str, Any]:
    updated = deepcopy(payload)
    binding = updated.setdefault("binding", {})
    if not isinstance(binding, dict):
        return updated
    binding["allow_absorbing_binding"] = True
    return updated


def _validate_config_payload(
    payload: Any,
    *,
    source: str,
    allow_absorbing_binding_review: bool = False,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Top-level YAML must be a mapping.")
    try:
        validate_dashboard_launch_config(payload, source=source)
    except ConfigValidationError as exc:
        if allow_absorbing_binding_review and "allow_absorbing_binding" in str(exc):
            try:
                validate_dashboard_launch_config(
                    _validation_payload_with_absorbing_binding_opt_in(payload),
                    source=source,
                )
            except ConfigValidationError:
                raise ValueError(str(exc)) from exc
            return payload
        raise ValueError(str(exc)) from exc
    return payload


def _validate_and_write_config_override(
    config_text: str,
    *,
    source: str = "edited dashboard YAML",
    allow_absorbing_binding_review: bool = False,
) -> tuple[str, dict[str, Any]]:
    payload = _validate_config_payload(
        yaml.safe_load(config_text),
        source=source,
        allow_absorbing_binding_review=allow_absorbing_binding_review,
    )
    return _write_config_override(config_text), payload


def _truthy_env(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _streamlit_server_address_option() -> str | None:
    try:
        address = str(st.get_option("server.address") or "").strip()
    except Exception:
        return None
    return address or None


def _address_is_loopback(address: str | None) -> bool:
    if not address:
        return False
    normalized = address.strip("[]").lower()
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _server_address_is_loopback() -> bool:
    return _address_is_loopback(_streamlit_server_address_option())


def _streamlit_testing_context() -> bool:
    try:
        return "$$STREAMLIT_INTERNAL_KEY_TESTING" in st.session_state
    except Exception:
        return False


def _remote_dashboard_enabled() -> bool:
    return _truthy_env(os.environ.get("MCVD_DASHBOARD_REMOTE"))


def _trusted_proxy_auth_enabled() -> bool:
    return _truthy_env(os.environ.get("MCVD_TRUSTED_PROXY_AUTH"))


def _dashboard_bind_guard_message() -> str | None:
    address = _streamlit_server_address_option()
    if address is None and _streamlit_testing_context():
        return None
    if address is not None and _address_is_loopback(address):
        return None
    if _remote_dashboard_enabled() and _trusted_proxy_auth_enabled():
        return None
    address_label = address if address is not None else "unset/all interfaces"
    return (
        "Refused to bind the MC-BRIDGE control panel to a non-loopback address "
        f"({address_label!r}) without an explicit trusted-proxy authentication assertion. Use localhost "
        "or 127.0.0.1 "
        "for local access, or set MCVD_DASHBOARD_REMOTE=1 and MCVD_TRUSTED_PROXY_AUTH=1 only when a "
        "reverse proxy or lab gateway enforces real authentication before Streamlit."
    )


def _enforce_dashboard_bind_guard() -> bool:
    message = _dashboard_bind_guard_message()
    if message is None:
        return True
    st.error(message)
    st.stop()
    return False


def _path_within_config_root(path: Path) -> bool:
    resolved = path.resolve(strict=False)
    for root in (PROJECT_ROOT / "config", CONFIG_OVERRIDE_DIR):
        try:
            resolved.relative_to(root.resolve(strict=False))
            return True
        except ValueError:
            continue
    return False


def _validate_custom_config_path_trust(path: Path) -> None:
    resolved = path.resolve(strict=True)
    if _path_within_config_root(resolved):
        return
    if _truthy_env(os.environ.get(EXTERNAL_CONFIG_PATHS_ENV)):
        return
    if _server_address_is_loopback():
        return
    raise ValueError(
        "External config paths are disabled when the dashboard is bound to a non-loopback address. "
        f"Move the file under `config/` or set `{EXTERNAL_CONFIG_PATHS_ENV}=1` for a trusted local deployment."
    )


def _materialize_launch_config(spec: LaunchSpec, ui_state: dict[str, Any]) -> LaunchSpec:
    if _spec_uses_materialized_config_override(spec, ui_state):
        ui_state["launch_config_path"] = spec.config_path
        return spec
    if str(ui_state.get("launch_config_mode", "")).strip() != "Edited YAML":
        return spec
    config_text = str(ui_state.get("launch_config_text", ""))
    try:
        config_path, _ = _validate_and_write_config_override(config_text)
    except Exception as exc:
        raise ValueError(f"Invalid YAML configuration: {exc}") from exc
    ui_state["launch_config_path"] = config_path
    return replace(spec, config_path=config_path)


def _load_custom_config_payload(
    config_path: str,
    *,
    allow_absorbing_binding_review: bool = False,
) -> tuple[Path, dict[str, Any]]:
    resolved_path = resolve_config_path(config_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
    _validate_custom_config_path_trust(resolved_path)
    payload = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    return resolved_path, _validate_config_payload(
        payload,
        source=str(resolved_path),
        allow_absorbing_binding_review=allow_absorbing_binding_review,
    )


def _normalize_preview_entries(values: Sequence[Any] | None) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(value).strip().replace("\\", "/") for value in values if str(value).strip())


def _preview_paths_unchanged(payload: dict[str, Any], current_paths: Sequence[Any]) -> bool:
    reviewed = set(_normalize_preview_entries(cast(Sequence[Any] | None, payload.get("preview_paths"))))
    current: set[str] = set()
    for path in current_paths:
        if isinstance(path, Path):
            current.add(repo_relative(path).replace("\\", "/"))
        elif str(path).strip():
            current.add(str(path).strip().replace("\\", "/"))
    return reviewed == current


def _preview_drift_error() -> tuple[str, str]:
    return (
        "error",
        "The target set changed after the preview was shown. Re-open the maintenance dialog and confirm the updated target list.",
    )


def _payload_paths(payload: dict[str, Any]) -> list[Path]:
    return [Path(path_str) for path_str in payload.get("paths", []) if str(path_str).strip()]


def _path_within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _preserved_workspace_roots() -> list[Path]:
    return [
        RESULTS_ROOTS[category]
        for category in PRESERVED_WORKSPACE_CATEGORIES
        if category in RESULTS_ROOTS
    ]


def _paths_in_preserved_workspace_roots(paths: Sequence[Path]) -> list[str]:
    roots = _preserved_workspace_roots()
    return [
        repo_relative(path)
        for path in paths
        if any(_path_within(root, path) for root in roots)
    ]


def _expanded_payload_paths(payload: dict[str, Any]) -> list[Path]:
    paths = _payload_paths(payload)
    if not bool(payload.get("include_related", False)):
        return paths
    expanded: list[Path] = []
    for path in paths:
        expanded.extend(related_artifact_paths(path))
    return expanded


def _paths_from_repo_relative_entries(values: Sequence[Any] | None) -> list[Path]:
    paths: list[Path] = []
    for value in values or []:
        raw = str(value).strip()
        if not raw:
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        paths.append(candidate)
    return paths


def _path_compare_key(path: Path) -> str:
    candidate = path if path.is_absolute() else PROJECT_ROOT / path
    return str(candidate.resolve(strict=False))


def _user_presets_path() -> Path:
    return dashboard_state_child("user_presets.json", USER_PRESETS_PATH)


def _load_user_presets() -> list[dict[str, Any]]:
    presets_path = _user_presets_path()
    with _active_run_manifest_guard():
        if not presets_path.exists():
            return []
        try:
            payload = json.loads(presets_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
    presets = payload.get("presets", []) if isinstance(payload, dict) else []
    if not isinstance(presets, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in presets:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "")).strip()
        name = str(item.get("name", "")).strip()
        ui_state = item.get("ui_state")
        if not key or not name or not isinstance(ui_state, dict):
            continue
        fallback_created_at = time.time()
        created_at = _coerce_user_preset_timestamp(item.get("created_at"), fallback_created_at)
        updated_at = _coerce_user_preset_timestamp(item.get("updated_at"), created_at)
        normalized.append(
            {
                "key": key,
                "name": name,
                "description": str(item.get("description", "")).strip(),
                "created_at": created_at,
                "updated_at": updated_at,
                "ui_state": ui_state,
            }
        )
    normalized.sort(key=lambda item: (str(item["name"]).lower(), str(item["key"]).lower()))
    return normalized


def _coerce_user_preset_timestamp(value: Any, fallback: float) -> float:
    fallback_timestamp = float(fallback)
    try:
        timestamp = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback_timestamp
    if not math.isfinite(timestamp) or timestamp < 0.0:
        return fallback_timestamp
    try:
        time.localtime(timestamp)
    except (OverflowError, OSError, ValueError):
        return fallback_timestamp
    return timestamp


def _write_user_presets(presets: Sequence[dict[str, Any]]) -> None:
    presets_path = _user_presets_path()
    with _active_run_manifest_guard():
        presets_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "saved_at": time.time(),
            "presets": list(presets),
        }
        temp_path = presets_path.with_name(f".{presets_path.name}.{time.time_ns()}.tmp")
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp_path.replace(presets_path)


def _capture_ui_preset_state() -> dict[str, Any]:
    return dict(_collect_persistable_ui_state())


def _apply_ui_preset_state(ui_state: dict[str, Any]) -> None:
    sanitized = _sanitize_persisted_ui_state(ui_state)
    current_navigation = {
        "selected_dashboard_page": _navigation_value(
            "selected_dashboard_page",
            MAIN_SECTION_OPTIONS,
            MAIN_SECTION_OPTIONS[0],
        ),
        "selected_results_page": _navigation_value(
            "selected_results_page",
            RESULTS_SECTION_OPTIONS,
            RESULTS_SECTION_OPTIONS[0],
        ),
    }
    for key in list(st.session_state):
        if (
            (str(key).startswith(PERSISTED_UI_PREFIXES) and key not in sanitized)
            or str(key).startswith(RESET_DERIVED_UI_PREFIXES)
            or key == "_stage_toggle_sync_signature"
        ):
            st.session_state.pop(key, None)
    for key, value in _default_launch_form_state().items():
        st.session_state[key] = value
    for key, value in sanitized.items():
        if key in NAVIGATION_UI_KEYS:
            continue
        if key in PERSISTED_UI_KEYS or key.startswith(PERSISTED_UI_PREFIXES):
            st.session_state[key] = value
    for key, value in current_navigation.items():
        if key == "selected_dashboard_page":
            _remember_navigation_state(key, value, MAIN_SECTION_OPTIONS, MAIN_SECTION_OPTIONS[0])
        else:
            _remember_navigation_state(key, value, RESULTS_SECTION_OPTIONS, RESULTS_SECTION_OPTIONS[0])


def _queue_ui_preset_state(ui_state: dict[str, Any]) -> None:
    st.session_state["_pending_ui_preset_state"] = dict(ui_state)


def _consume_pending_ui_preset_state() -> None:
    pending = st.session_state.pop("_pending_ui_preset_state", None)
    if isinstance(pending, dict):
        _apply_ui_preset_state(pending)


def _queue_ui_state_updates(updates: dict[str, Any]) -> None:
    pending = cast(dict[str, Any], st.session_state.get("_pending_ui_state_updates") or {})
    pending.update(updates)
    st.session_state["_pending_ui_state_updates"] = pending


def _consume_pending_ui_state_updates() -> None:
    pending = st.session_state.pop("_pending_ui_state_updates", None)
    if isinstance(pending, dict):
        for key, value in pending.items():
            st.session_state[key] = value


def _queue_workspace_notice(level: str, message: str) -> None:
    st.session_state["workspace_notice"] = {"level": level, "message": message}


def _render_workspace_notice() -> None:
    notice = st.session_state.get("workspace_notice")
    if not notice:
        return
    level = str(notice.get("level", "info"))
    message = str(notice.get("message", ""))
    getattr(st, level, st.info)(message)
    st.session_state["workspace_notice"] = None


def _start_dashboard_run(
    spec: LaunchSpec,
    *,
    ui_state_override: dict[str, Any] | None = None,
    config_already_materialized: bool = False,
) -> None:
    ui_state = dict(ui_state_override) if ui_state_override is not None else _collect_persistable_ui_state()
    if not config_already_materialized:
        spec = _materialize_launch_config(spec, ui_state)
    st.session_state["active_run"] = launch_background_process(
        spec,
        ui_state=ui_state,
    )
    _refresh_launch_seed_base_for_next_run()
    st.session_state["_active_run_restored"] = False
    st.session_state["_dashboard_resume_restored"] = False
    _clear_dashboard_caches()
    st.rerun()


def _destructive_launch_rows(spec: LaunchSpec) -> list[dict[str, str]]:
    token_groups: list[tuple[str, Sequence[str], int | None]] = [
        ("Runner", spec.runner_extra_args, None),
        ("Core child", spec.run_final_extra_args, None),
    ]
    token_groups.extend((f"Stage {int(stage_id)} child", tokens, int(stage_id)) for stage_id, tokens in spec.stage_extra_args)

    rows: list[dict[str, str]] = []
    for source, tokens, stage_id in token_groups:
        for token in tokens:
            token_text = str(token)
            flag = _raw_flag_token(token_text)
            if flag in DESTRUCTIVE_LAUNCH_FLAGS:
                rows.append(
                    {
                        "Source": source,
                        "Flag": token_text,
                        "Impact": "Can delete, reset, or rewrite results/cache artifacts",
                    }
                )
            elif stage_id is not None and flag in STAGE_DESTRUCTIVE_LAUNCH_FLAGS.get(stage_id, set()):
                rows.append(
                    {
                        "Source": source,
                        "Flag": token_text,
                        "Impact": "Can recompute and overwrite stage-owned outputs",
                    }
                )
            elif flag in MAINTENANCE_CONTEXT_FLAGS:
                rows.append(
                    {
                        "Source": source,
                        "Flag": token_text,
                        "Impact": "Changes maintenance execution or skips CLI prompts",
                    }
                )
    return rows


def _launch_has_destructive_command(rows: Sequence[dict[str, str]]) -> bool:
    for row in rows:
        flag = _raw_flag_token(str(row.get("Flag") or ""))
        if flag in DESTRUCTIVE_LAUNCH_FLAGS:
            return True
        if flag in MAINTENANCE_CONTEXT_FLAGS:
            return True
        source = str(row.get("Source") or "")
        if source == "Stage 10 child" and flag in STAGE_DESTRUCTIVE_LAUNCH_FLAGS[10]:
            return True
    return False


def _queue_destructive_confirmation(
    spec: LaunchSpec,
    rows: Sequence[dict[str, str]],
    *,
    ui_state_override: dict[str, Any] | None = None,
    resume_reviewed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> None:
    st.session_state["launch_destructive_confirm"] = {
        "spec": spec,
        "rows": list(rows),
        "ui_state": dict(ui_state_override) if ui_state_override is not None else None,
        "resume_reviewed": bool(resume_reviewed),
        "safety_reviewed": bool(safety_reviewed),
        "config_already_materialized": bool(config_already_materialized),
    }


def _clear_destructive_confirmation_state() -> None:
    st.session_state["launch_destructive_confirm"] = None
    st.session_state.pop("_launch_destructive_confirm_delay", None)
    st.session_state.pop("launch_destructive_confirm_phrase", None)


def _destructive_confirmation_remaining(
    payload: dict[str, Any],
    session_state: Any,
    *,
    now: float | None = None,
) -> float:
    delay_payload = {
        "spec": payload.get("spec"),
        "rows": payload.get("rows"),
    }
    fingerprint = _maintenance_payload_fingerprint(delay_payload)
    current = time.monotonic() if now is None else float(now)
    delay_state = session_state.get("_launch_destructive_confirm_delay") if hasattr(session_state, "get") else None
    ready_at: float | None = None
    if isinstance(delay_state, dict) and delay_state.get("fingerprint") == fingerprint:
        try:
            ready_at = float(delay_state.get("ready_at"))
        except (TypeError, ValueError):
            ready_at = None
    if ready_at is None:
        ready_at = current + MAINTENANCE_CONFIRM_DELAY_SECONDS
        session_state["_launch_destructive_confirm_delay"] = {
            "fingerprint": fingerprint,
            "ready_at": ready_at,
        }
    return max(0.0, ready_at - current)


def _launch_safety_confirmation_remaining(
    payload: dict[str, Any],
    session_state: Any,
    *,
    now: float | None = None,
) -> float:
    delay_payload = {
        "spec": payload.get("spec"),
        "rows": payload.get("rows"),
        "run_once_overrides": payload.get("run_once_overrides"),
        "run_once_config_overrides": payload.get("run_once_config_overrides"),
    }
    fingerprint = _maintenance_payload_fingerprint(delay_payload)
    current = time.monotonic() if now is None else float(now)
    delay_state = session_state.get("_launch_safety_confirm_delay") if hasattr(session_state, "get") else None
    ready_at: float | None = None
    if isinstance(delay_state, dict) and delay_state.get("fingerprint") == fingerprint:
        try:
            ready_at = float(delay_state.get("ready_at"))
        except (TypeError, ValueError):
            ready_at = None
    if ready_at is None:
        ready_at = current + MAINTENANCE_CONFIRM_DELAY_SECONDS
        session_state["_launch_safety_confirm_delay"] = {
            "fingerprint": fingerprint,
            "ready_at": ready_at,
        }
    return max(0.0, ready_at - current)


def _set_nested_config_value(payload: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [part for part in str(dotted_key).split(".") if part]
    if not parts:
        return
    cursor: dict[str, Any] = payload
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            child = {}
            cursor[part] = child
        cursor = child
    cursor[parts[-1]] = value


def _q_eff_policy_override_from_label(label: Any) -> str | None:
    return Q_EFF_POLICY_LABEL_TO_VALUE.get(str(label))


def _q_eff_policy_label(policy: str) -> str:
    normalized = normalize_q_eff_tortuosity_policy(policy)
    if normalized == Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA:
        return Q_EFF_POLICY_LEGACY_LABEL
    if normalized == Q_EFF_TORTUOSITY_POLICY_LUMPED:
        return Q_EFF_POLICY_LUMPED_LABEL
    return str(policy)


def _resolved_q_eff_policy(config_payload: Mapping[str, Any]) -> str:
    try:
        return q_eff_tortuosity_policy(dict(config_payload))
    except ValueError:
        return Q_EFF_TORTUOSITY_POLICY_DEFAULT


def _format_preview_scalar(value: Any, *, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return str(value)
    return f"{number:.6g}{suffix}"


def _preview_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _preview_site_count(config_payload: Mapping[str, Any], channel: str) -> tuple[Any, str]:
    binding = _preview_mapping(config_payload.get("binding"))
    channel_key = str(channel).strip().upper()
    channel_keys = {
        "DA": ("N_sites_da", "N_sites_DA"),
        "SERO": ("N_sites_sero", "N_sites_SERO", "N_sites_5ht", "N_sites_5HT"),
        "5HT": ("N_sites_sero", "N_sites_SERO", "N_sites_5ht", "N_sites_5HT"),
        "CTRL": ("N_sites_ctrl", "N_sites_CTRL"),
        "CONTROL": ("N_sites_ctrl", "N_sites_CTRL"),
    }
    for key in channel_keys.get(channel_key, ()):
        if key in binding and binding.get(key) is not None:
            return binding[key], f"binding.{key}"
    if channel_key not in {"CTRL", "CONTROL"} and binding.get("N_sites") is not None:
        return binding["N_sites"], "binding.N_sites"
    if channel_key in {"CTRL", "CONTROL"}:
        return 0, "CTRL reference"
    if config_payload.get("N_apt") is not None:
        return config_payload.get("N_apt"), "N_apt"
    return None, ""


def _preview_channel_distance_um(config_payload: Mapping[str, Any], channel: str) -> tuple[Any, str]:
    pipeline = _preview_mapping(config_payload.get("pipeline"))
    channel_key = str(channel).strip().upper()
    distances = _preview_mapping(pipeline.get("channel_distances"))
    if channel_key in distances:
        return distances[channel_key], f"pipeline.channel_distances.{channel_key}"
    legacy_distances = _preview_mapping(config_payload.get("channel_distances"))
    if channel_key in legacy_distances:
        return legacy_distances[channel_key], f"channel_distances.{channel_key}"
    return pipeline.get("distance_um"), "pipeline.distance_um"


def _channel_resolution_preview(config_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    nts = _preview_mapping(config_payload.get("neurotransmitters"))
    rows: list[dict[str, Any]] = []
    for channel in ("DA", "SERO", "CTRL"):
        nt_cfg = _preview_mapping(nts.get(channel))
        if not nt_cfg and channel != "CTRL":
            continue
        distance_um, distance_source = _preview_channel_distance_um(config_payload, channel)
        site_count, site_source = _preview_site_count(config_payload, channel)
        q_eff_raw = nt_cfg.get("q_eff_e")
        try:
            resolved_params = get_nt_params(dict(config_payload), channel)
            q_eff_resolved = resolved_params.get("q_eff_e")
        except Exception:
            q_eff_resolved = None
        rows.append(
            {
                "Channel": channel,
                "distance_um": distance_um,
                "distance_source": distance_source,
                "N_sites": site_count,
                "N_sites_source": site_source,
                "q_eff_e_raw": q_eff_raw,
                "q_eff_e_resolved": q_eff_resolved,
                "q_eff_policy": _resolved_q_eff_policy(config_payload),
            }
        )
    return rows


def _channel_resolution_preview_frame(config_payload: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Channel": row["Channel"],
                "distance_um": _format_preview_scalar(row["distance_um"]),
                "distance source": row["distance_source"],
                "N_sites": _format_preview_scalar(row["N_sites"]),
                "N_sites source": row["N_sites_source"],
                "q_eff raw": _format_preview_scalar(row["q_eff_e_raw"]),
                "q_eff resolved": _format_preview_scalar(row["q_eff_e_resolved"]),
            }
            for row in _channel_resolution_preview(config_payload)
        ]
    )


def _apply_q_eff_policy_to_payload(payload: Mapping[str, Any], policy: str) -> dict[str, Any]:
    normalized = normalize_q_eff_tortuosity_policy(policy)
    updated = deepcopy(dict(payload))
    transduction = updated.setdefault("transduction", {})
    if not isinstance(transduction, dict):
        raise ValueError("transduction configuration must be a mapping.")
    transduction["q_eff_tortuosity_policy"] = normalized
    return _validate_config_payload(
        updated,
        source="dashboard q_eff_e policy override",
        allow_absorbing_binding_review=True,
    )


def _anchor_distance_override_from_ui_state(ui_state: Mapping[str, Any]) -> float | None:
    return _parse_optional_float(
        str(ui_state.get("launch_anchor_distance_um", "")),
        "Anchor distance",
        min_value=0.0,
        min_exclusive=True,
    )


def _apply_anchor_distance_to_payload(payload: Mapping[str, Any], distance_um: float) -> dict[str, Any]:
    distance = float(distance_um)
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("Anchor distance must be finite and greater than 0.")
    updated = deepcopy(dict(payload))
    pipeline = updated.setdefault("pipeline", {})
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline configuration must be a mapping.")
    pipeline["distance_um"] = distance

    analysis_cfg = updated.setdefault("analysis", {})
    if not isinstance(analysis_cfg, dict):
        raise ValueError("analysis configuration must be a mapping.")
    analysis_cfg["anchor_distance_um"] = distance
    analysis_cfg["device_anchor_distance_um"] = distance
    analysis_cfg["isi_anchor_distance_um"] = distance
    analysis_cfg["stage09_anchor_distance_um"] = distance
    analysis_cfg["dashboard_anchor_distance_override_um"] = distance
    return _validate_config_payload(
        updated,
        source="dashboard anchor distance override",
        allow_absorbing_binding_review=True,
    )


def _materialize_anchor_distance_override(
    config_path: str | None,
    config_payload: dict[str, Any],
    distance_um: float | None,
) -> tuple[str | None, dict[str, Any]]:
    if distance_um is None:
        return config_path, config_payload
    updated = _apply_anchor_distance_to_payload(config_payload, distance_um)
    config_text = yaml.safe_dump(updated, sort_keys=False)
    return _write_config_override(config_text), updated


def _spec_uses_materialized_config_override(
    spec: LaunchSpec,
    ui_state: Mapping[str, Any],
) -> bool:
    if not spec.config_path:
        return False
    if _q_eff_policy_override_from_label(ui_state.get("launch_q_eff_tortuosity_policy")) is not None:
        return True
    return _anchor_distance_override_from_ui_state(ui_state) is not None


def _materialize_q_eff_policy_override(
    config_path: str | None,
    config_payload: dict[str, Any],
    selected_label: Any,
) -> tuple[str | None, dict[str, Any]]:
    policy = _q_eff_policy_override_from_label(selected_label)
    if policy is None:
        return config_path, config_payload
    updated = _apply_q_eff_policy_to_payload(config_payload, policy)
    config_text = yaml.safe_dump(updated, sort_keys=False)
    return _write_config_override(config_text), updated


def _base_launch_ui_state(ui_state_override: dict[str, Any] | None) -> dict[str, Any]:
    return dict(ui_state_override) if ui_state_override is not None else _collect_persistable_ui_state()


def _iter_launch_flag_values(tokens: Sequence[str], value_flags: set[str] | frozenset[str]) -> list[str]:
    values: list[str] = []
    token_list = [str(token) for token in tokens]
    index = 0
    while index < len(token_list):
        token = token_list[index]
        if token.startswith("--") and "=" in token:
            flag, value = token.split("=", 1)
            if flag in value_flags:
                values.append(value)
        elif token in value_flags and index + 1 < len(token_list):
            values.append(token_list[index + 1])
            index += 1
        index += 1
    return values


def _positive_launch_int(value: Any, *, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return number


def _last_positive_launch_int_flag(spec: LaunchSpec, flags: frozenset[str]) -> int | None:
    value: int | None = None
    token_groups: list[Sequence[str]] = [spec.runner_extra_args, spec.run_final_extra_args]
    token_groups.extend(tokens for _, tokens in spec.stage_extra_args)
    for tokens in token_groups:
        for raw in _iter_launch_flag_values(tokens, flags):
            value = _positive_launch_int(raw, name="advanced CLI integer override")
    return value


def _launch_preset_sequence_length(spec: LaunchSpec) -> int | None:
    preset = str(spec.preset or "").strip().lower()
    if preset == "verify":
        return 200
    if preset in {"ieee", "production"}:
        return 2000
    return None


def _effective_launch_config_sequence_length(spec: LaunchSpec, payload: Mapping[str, Any]) -> int | None:
    override = _last_positive_launch_int_flag(spec, frozenset({"--sequence-length"}))
    if override is not None:
        return override
    preset_sequence = _launch_preset_sequence_length(spec)
    if preset_sequence is not None:
        return preset_sequence
    if spec.sequence_length is not None:
        return _positive_launch_int(spec.sequence_length, name="LaunchSpec.sequence_length")
    pipeline = payload.get("pipeline")
    if isinstance(pipeline, Mapping) and "sequence_length" in pipeline:
        return _positive_launch_int(pipeline["sequence_length"], name="pipeline.sequence_length")
    return None


def _apply_launch_runtime_overrides_to_payload(spec: LaunchSpec, payload: dict[str, Any]) -> dict[str, Any]:
    sequence_length = _effective_launch_config_sequence_length(spec, payload)
    if sequence_length is not None:
        pipeline = payload.setdefault("pipeline", {})
        if not isinstance(pipeline, dict):
            raise ValueError("pipeline configuration must be a mapping.")
        pipeline["sequence_length"] = sequence_length
    return payload


def _apply_run_once_launch_overrides(
    spec: LaunchSpec,
    ui_state_override: dict[str, Any] | None,
    *,
    budget_overrides: Mapping[str, int] | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    base_config_already_materialized: bool = False,
) -> tuple[LaunchSpec, dict[str, Any] | None]:
    budget_overrides = dict(budget_overrides or {})
    config_overrides = dict(config_overrides or {})
    payload = deepcopy(
        _launch_review_config_payload(
            spec,
            ui_state_override,
            prefer_spec_config=base_config_already_materialized,
        )
    )
    _apply_launch_runtime_overrides_to_payload(spec, payload)
    for dotted_key, value in budget_overrides.items():
        _set_nested_config_value(payload, dotted_key, int(value))
    for dotted_key, value in config_overrides.items():
        _set_nested_config_value(payload, dotted_key, value)
    analysis = payload.setdefault("analysis", {})
    if isinstance(analysis, dict):
        if budget_overrides:
            analysis["dashboard_run_once_budget_override"] = dict(budget_overrides)
        if config_overrides:
            analysis["dashboard_run_once_config_override"] = dict(config_overrides)
    config_text = yaml.safe_dump(
        _validate_config_payload(payload, source="dashboard run-only launch override"),
        sort_keys=False,
    )
    config_path = _write_config_override(config_text)
    ui_state = _base_launch_ui_state(ui_state_override)
    return replace(spec, config_path=config_path), ui_state


def _apply_run_once_budget_overrides(
    spec: LaunchSpec,
    ui_state_override: dict[str, Any] | None,
    overrides: Mapping[str, int],
    *,
    base_config_already_materialized: bool = False,
) -> tuple[LaunchSpec, dict[str, Any] | None]:
    return _apply_run_once_launch_overrides(
        spec,
        ui_state_override,
        budget_overrides=overrides,
        base_config_already_materialized=base_config_already_materialized,
    )


def _apply_run_once_config_overrides(
    spec: LaunchSpec,
    ui_state_override: dict[str, Any] | None,
    overrides: Mapping[str, Any],
    *,
    base_config_already_materialized: bool = False,
) -> tuple[LaunchSpec, dict[str, Any] | None]:
    return _apply_run_once_launch_overrides(
        spec,
        ui_state_override,
        config_overrides=overrides,
        base_config_already_materialized=base_config_already_materialized,
    )


def _queue_safety_confirmation(
    spec: LaunchSpec,
    report: LaunchSafetyReport,
    *,
    ui_state_override: dict[str, Any] | None = None,
    resume_reviewed: bool = False,
    destructive_confirmed: bool = False,
    config_already_materialized: bool = False,
) -> None:
    st.session_state["launch_safety_confirm"] = {
        "spec": spec,
        "rows": [*list(report.override_warnings), *list(report.warnings)],
        "choice_rows": list(report.choice_warnings),
        "run_once_overrides": dict(report.run_once_overrides or {}),
        "run_once_config_overrides": dict(report.run_once_config_overrides or {}),
        "ui_state": dict(ui_state_override) if ui_state_override is not None else None,
        "resume_reviewed": bool(resume_reviewed),
        "destructive_confirmed": bool(destructive_confirmed),
        "config_already_materialized": bool(config_already_materialized),
    }


def _clear_safety_confirmation_state() -> None:
    st.session_state["launch_safety_confirm"] = None
    st.session_state.pop("_launch_safety_confirm_delay", None)


def _safety_choice_key(choice_id: str, index: int) -> str:
    safe_id = "".join(ch if ch.isalnum() else "_" for ch in choice_id)
    return f"launch_safety_choice_{safe_id}_{index}"


def _safety_choice_options(choice_id: str) -> tuple[str, ...]:
    if choice_id == RELEASE_OVERLAP_CHOICE_ID:
        return (RELEASE_OVERLAP_ISI_ONLY_LABEL, RELEASE_OVERLAP_ABLATION_LABEL)
    return ()


def _safety_choice_prompt(choice_id: str) -> str:
    if choice_id == RELEASE_OVERLAP_CHOICE_ID:
        return "Release duration crosses a symbol interval while an ISI-off branch is present."
    return "Choose how this warning should be handled."


def _apply_safety_warning_choices(
    spec: LaunchSpec,
    ui_state_override: dict[str, Any] | None,
    selections: Mapping[str, str],
) -> tuple[LaunchSpec, dict[str, Any] | None]:
    launch_spec = spec
    launch_ui_state = dict(ui_state_override) if ui_state_override is not None else None
    release_choice = selections.get(RELEASE_OVERLAP_CHOICE_ID)
    if release_choice == RELEASE_OVERLAP_ISI_ONLY_LABEL:
        launch_spec = replace(
            launch_spec,
            enable_isi=True,
            isi_ablation="on" if launch_spec.uses_pipeline_runner() else launch_spec.isi_ablation,
            isi_parallel=False,
        )
        launch_ui_state = launch_ui_state if launch_ui_state is not None else _collect_persistable_ui_state()
        launch_ui_state["launch_enable_isi"] = True
        launch_ui_state["launch_isi_ablation"] = "on"
        launch_ui_state["launch_isi_parallel"] = False
    elif release_choice == RELEASE_OVERLAP_ABLATION_LABEL or release_choice is None:
        pass
    else:
        raise ValueError(f"Unknown safety-warning choice: {release_choice}")
    return launch_spec, launch_ui_state


def _oect_zero_current_review(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    oect_payload = payload.get("oect")
    if not isinstance(oect_payload, Mapping):
        return None
    try:
        resolved = resolve_oect_dc_current(oect_payload)
    except ValueError as exc:
        if "resolves to zero" not in str(exc):
            return None
        review_payload = dict(oect_payload)
        review_payload["current_mode"] = OECT_ZERO_CURRENT_MODE
        try:
            resolved = resolve_oect_dc_current(review_payload)
        except ValueError:
            return None
    else:
        if resolved.mode in {OECT_ZERO_CURRENT_MODE, OECT_FLOOR_CURRENT_MODE}:
            return None
        if resolved.resolved_A != 0.0:
            return None
    if resolved.mode in {OECT_ZERO_CURRENT_MODE, OECT_FLOOR_CURRENT_MODE} and resolved.source not in {"explicit_zero", "derived_zero"}:
        return None
    return {
        "I_dc_A": 0.0 if resolved.user_A is None else resolved.user_A,
        "I_dc_floor_A": resolved.floor_A,
        "I_dc_source": resolved.source,
        "V_g_bias_V": resolved.V_g_bias_V,
    }


def _queue_oect_current_confirmation(
    spec: LaunchSpec,
    review: Mapping[str, Any],
    *,
    ui_state_override: dict[str, Any] | None = None,
    resume_reviewed: bool = False,
    destructive_confirmed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> None:
    st.session_state["launch_oect_current_confirm"] = {
        "spec": spec,
        "review": dict(review),
        "ui_state": dict(ui_state_override) if ui_state_override is not None else None,
        "resume_reviewed": bool(resume_reviewed),
        "destructive_confirmed": bool(destructive_confirmed),
        "safety_reviewed": bool(safety_reviewed),
        "config_already_materialized": bool(config_already_materialized),
    }


def _clear_oect_current_confirmation_state() -> None:
    st.session_state["launch_oect_current_confirm"] = None
    st.session_state.pop("_launch_oect_current_confirm_delay", None)
    st.session_state.pop("launch_oect_current_mode_choice", None)


def _oect_current_confirmation_remaining(
    payload: dict[str, Any],
    session_state: Any,
    *,
    now: float | None = None,
) -> float:
    delay_payload = {
        "spec": payload.get("spec"),
        "review": payload.get("review"),
    }
    fingerprint = _maintenance_payload_fingerprint(delay_payload)
    current = time.monotonic() if now is None else float(now)
    delay_state = session_state.get("_launch_oect_current_confirm_delay") if hasattr(session_state, "get") else None
    ready_at: float | None = None
    if isinstance(delay_state, dict) and delay_state.get("fingerprint") == fingerprint:
        try:
            ready_at = float(delay_state.get("ready_at"))
        except (TypeError, ValueError):
            ready_at = None
    if ready_at is None:
        ready_at = current + MAINTENANCE_CONFIRM_DELAY_SECONDS
        session_state["_launch_oect_current_confirm_delay"] = {
            "fingerprint": fingerprint,
            "ready_at": ready_at,
        }
    return max(0.0, ready_at - current)


def _apply_run_once_oect_current_mode(
    spec: LaunchSpec,
    ui_state_override: dict[str, Any] | None,
    current_mode: str,
    *,
    base_config_already_materialized: bool = False,
) -> tuple[LaunchSpec, dict[str, Any] | None]:
    mode = normalize_oect_current_mode(current_mode)
    if mode not in {OECT_ZERO_CURRENT_MODE, OECT_FLOOR_CURRENT_MODE}:
        raise ValueError("Unknown OECT current interpretation.")

    payload = deepcopy(
        _launch_review_config_payload(
            spec,
            ui_state_override,
            prefer_spec_config=base_config_already_materialized,
        )
    )
    _apply_launch_runtime_overrides_to_payload(spec, payload)
    oect = payload.setdefault("oect", {})
    if not isinstance(oect, dict):
        raise ValueError("oect configuration must be a mapping.")
    requested_current = float(oect.get("I_dc_A", 0.0))
    floor_A = float(oect.get("I_dc_floor_A", OECT_CURRENT_FLOOR_A))
    resolved_current = 0.0 if mode == OECT_ZERO_CURRENT_MODE else floor_A
    oect["current_mode"] = mode
    oect["I_dc_A_user"] = requested_current
    oect["I_dc_A_resolved"] = resolved_current
    oect["I_dc_floor_A"] = floor_A
    analysis = payload.setdefault("analysis", {})
    if isinstance(analysis, dict):
        analysis["dashboard_oect_current_override"] = {
            "I_dc_A_user": requested_current,
            "I_dc_A_resolved": resolved_current,
            "current_mode": mode,
            "I_dc_floor_A": floor_A,
        }
    config_text = yaml.safe_dump(
        _validate_config_payload(payload, source="dashboard run-only OECT current override"),
        sort_keys=False,
    )
    config_path = _write_config_override(config_text)
    ui_state = _base_launch_ui_state(ui_state_override)
    return replace(spec, config_path=config_path), ui_state


def _launch_review_config_payload(
    spec: LaunchSpec,
    ui_state_override: dict[str, Any] | None = None,
    *,
    prefer_spec_config: bool = False,
) -> dict[str, Any]:
    ui_state = dict(ui_state_override) if ui_state_override is not None else _collect_persistable_ui_state()
    if prefer_spec_config and spec.config_path:
        _, payload = _load_custom_config_payload(spec.config_path, allow_absorbing_binding_review=True)
        return payload
    if _spec_uses_materialized_config_override(spec, ui_state):
        _, payload = _load_custom_config_payload(spec.config_path, allow_absorbing_binding_review=True)
        return payload
    if str(ui_state.get("launch_config_mode", "")).strip() == "Edited YAML":
        config_text = str(ui_state.get("launch_config_text", ""))
        payload = yaml.safe_load(config_text)
        return _validate_config_payload(
            payload,
            source="edited dashboard YAML",
            allow_absorbing_binding_review=True,
        )
    if spec.config_path:
        _, payload = _load_custom_config_payload(spec.config_path, allow_absorbing_binding_review=True)
        return payload
    return load_default_config()


def _render_launch_safety_errors(report: LaunchSafetyReport) -> None:
    st.error(
        "This launch has input values above the dashboard hard numerical safety limits, so it was not started.",
        icon="⚠️",
    )
    _render_dialog_table(
        "Blocked launch inputs",
        list(report.errors),
        caption="Raise these hard limits only in a trusted local config after reviewing the numerical consequences.",
    )


def _launch_or_request_review(
    spec: LaunchSpec,
    *,
    ui_state_override: dict[str, Any] | None = None,
    resume_reviewed: bool = False,
    destructive_confirmed: bool = False,
    oect_current_reviewed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> str:
    if not destructive_confirmed:
        destructive_rows = _destructive_launch_rows(spec)
        if _launch_has_destructive_command(destructive_rows):
            _queue_destructive_confirmation(
                spec,
                destructive_rows,
                ui_state_override=ui_state_override,
                resume_reviewed=resume_reviewed,
                safety_reviewed=safety_reviewed,
                config_already_materialized=config_already_materialized,
            )
            return "queued"

    if not oect_current_reviewed:
        try:
            config_payload = _launch_review_config_payload(
                spec,
                ui_state_override,
                prefer_spec_config=config_already_materialized,
            )
        except Exception as exc:
            st.error(f"Could not validate launch OECT current settings: {exc}")
            return "blocked"
        current_review = _oect_zero_current_review(config_payload)
        if current_review is not None:
            _queue_oect_current_confirmation(
                spec,
                current_review,
                ui_state_override=ui_state_override,
                resume_reviewed=resume_reviewed,
                destructive_confirmed=destructive_confirmed,
                safety_reviewed=safety_reviewed,
                config_already_materialized=config_already_materialized,
            )
            return "queued"

    if not safety_reviewed:
        try:
            safety_report = evaluate_launch_safety(
                spec,
                _launch_review_config_payload(
                    spec,
                    ui_state_override,
                    prefer_spec_config=config_already_materialized,
                ),
            )
        except Exception as exc:
            st.error(f"Could not validate launch safety settings: {exc}")
            return "blocked"
        if safety_report.has_errors:
            _render_launch_safety_errors(safety_report)
            return "blocked"
        if safety_report.needs_confirmation:
            _queue_safety_confirmation(
                spec,
                safety_report,
                ui_state_override=ui_state_override,
                resume_reviewed=resume_reviewed,
                destructive_confirmed=destructive_confirmed,
                config_already_materialized=config_already_materialized,
            )
            return "queued"

    if not resume_reviewed and not spec.clean_paths:
        candidate_paths = detect_resume_candidate_paths(spec)
        if candidate_paths:
            _queue_resume_confirmation(
                spec,
                candidate_paths,
                ui_state_override=ui_state_override,
                destructive_confirmed=destructive_confirmed,
                safety_reviewed=safety_reviewed,
                config_already_materialized=config_already_materialized,
            )
            return "queued"

    try:
        _start_dashboard_run(
            spec,
            ui_state_override=ui_state_override,
            config_already_materialized=config_already_materialized,
        )
    except Exception as exc:
        if not _active_run_is_live(cast(dict[str, Any] | None, st.session_state.get("active_run"))):
            st.session_state["active_run"] = None
        message = f"Launch failed before the runner started. No dashboard active-run state was created. {exc}"
        _queue_workspace_notice("error", message)
        st.error(message)
        return "blocked"
    return "started"


def _start_clean_dashboard_run(
    spec: LaunchSpec,
    *,
    clean_targets: Sequence[Path] | None = None,
    ui_state_override: dict[str, Any] | None = None,
    destructive_confirmed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> bool:
    block_reason = _workspace_maintenance_block_reason()
    if block_reason is not None:
        _queue_workspace_notice("error", f"Clean launch is disabled. {block_reason}")
        return False
    stage_tokens = [str(stage_id) for stage_id in spec.normalized_stage_ids()]
    clean_targets = list(clean_targets) if clean_targets is not None else preview_stage_reset(stage_tokens)
    clean_spec = replace(
        spec,
        resume=False,
        clean_paths=tuple(str(path) for path in clean_targets),
        clean_include_related=False,
    )
    _queue_workspace_notice(
        "info",
        f"Queued clean launch for stages {', '.join(stage_tokens)}. The runner will remove {len(clean_targets)} reviewed artefact(s) after it starts.",
    )
    ui_state = dict(ui_state_override) if ui_state_override is not None else _capture_ui_preset_state()
    ui_state["launch_resume"] = False
    try:
        outcome = _launch_or_request_review(
            clean_spec,
            ui_state_override=ui_state,
            resume_reviewed=True,
            destructive_confirmed=destructive_confirmed,
            safety_reviewed=safety_reviewed,
            config_already_materialized=config_already_materialized,
        )
    except Exception as exc:
        _queue_workspace_notice("error", f"Clean launch failed before the runner started. Existing results were left in place. {exc}")
        return False
    if outcome == "blocked":
        _queue_workspace_notice("error", "Clean launch failed before the runner started. Existing results were left in place.")
        return False
    return True


def _start_scoped_clean_dashboard_run(
    spec: LaunchSpec,
    *,
    clean_targets: Sequence[Path] | None = None,
    preserved_count: int | None = None,
    ui_state_override: dict[str, Any] | None = None,
    destructive_confirmed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> bool:
    block_reason = _workspace_maintenance_block_reason()
    if block_reason is not None:
        _queue_workspace_notice("error", f"Scoped clean launch is disabled. {block_reason}")
        return False
    stage_tokens = [str(stage_id) for stage_id in spec.normalized_stage_ids()]
    if clean_targets is None or preserved_count is None:
        plan = plan_stage_reset_scope(stage_tokens, modes=spec.normalized_modes(), ablation=spec.ablation)
        clean_targets = cast(list[Path], plan.get("selective_targets", []))
        preserved_count = len(cast(list[Path], plan.get("preserved_other_scope", []))) + len(
            cast(list[Path], plan.get("preserved_shared_outputs", []))
        )
    else:
        clean_targets = list(clean_targets)
    clean_spec = replace(
        spec,
        resume=False,
        clean_paths=tuple(str(path) for path in clean_targets),
        clean_include_related=True,
    )
    _queue_workspace_notice(
        "info",
        f"Queued scoped clean launch. The runner will remove {len(clean_targets)} reviewed artefact(s) and preserve {preserved_count} other/shared stage artefact(s) after it starts.",
    )
    ui_state = dict(ui_state_override) if ui_state_override is not None else _capture_ui_preset_state()
    ui_state["launch_resume"] = False
    try:
        outcome = _launch_or_request_review(
            clean_spec,
            ui_state_override=ui_state,
            resume_reviewed=True,
            destructive_confirmed=destructive_confirmed,
            safety_reviewed=safety_reviewed,
            config_already_materialized=config_already_materialized,
        )
    except Exception as exc:
        _queue_workspace_notice("error", f"Scoped clean launch failed before the runner started. Existing results were left in place. {exc}")
        return False
    if outcome == "blocked":
        _queue_workspace_notice("error", "Scoped clean launch failed before the runner started. Existing results were left in place.")
        return False
    return True


def _queue_resume_confirmation(
    spec: LaunchSpec,
    candidate_paths: Sequence[Path],
    *,
    ui_state_override: dict[str, Any] | None = None,
    destructive_confirmed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> None:
    st.session_state["launch_resume_confirm"] = {
        "spec": spec,
        "preview_paths": [repo_relative(path) for path in candidate_paths],
        "context": build_resume_comparison_context(spec, candidate_paths),
        "ui_state": dict(ui_state_override) if ui_state_override is not None else None,
        "destructive_confirmed": bool(destructive_confirmed),
        "safety_reviewed": bool(safety_reviewed),
        "config_already_materialized": bool(config_already_materialized),
    }


def _clear_stale_launch_resume_confirmation(current_spec: LaunchSpec | None) -> None:
    payload = st.session_state.get("launch_resume_confirm")
    if not isinstance(payload, dict):
        return
    pending_spec = payload.get("spec")
    if not isinstance(pending_spec, LaunchSpec) or current_spec is None or pending_spec != current_spec:
        st.session_state["launch_resume_confirm"] = None


def _queue_clean_scope_confirmation(
    spec: LaunchSpec,
    *,
    ui_state_override: dict[str, Any] | None = None,
    destructive_confirmed: bool = False,
    safety_reviewed: bool = False,
    config_already_materialized: bool = False,
) -> None:
    stage_tokens = [str(stage_id) for stage_id in spec.normalized_stage_ids()]
    plan = plan_stage_reset_scope(stage_tokens, modes=spec.normalized_modes(), ablation=spec.ablation)
    st.session_state["launch_clean_scope_confirm"] = {
        "spec": spec,
        "ui_state": dict(ui_state_override) if ui_state_override is not None else None,
        "destructive_confirmed": bool(destructive_confirmed),
        "safety_reviewed": bool(safety_reviewed),
        "config_already_materialized": bool(config_already_materialized),
        "plan": {
            "all_targets": [repo_relative(path) for path in cast(list[Path], plan.get("all_targets", []))],
            "selective_targets": [repo_relative(path) for path in cast(list[Path], plan.get("selective_targets", []))],
            "preserved_other_scope": [repo_relative(path) for path in cast(list[Path], plan.get("preserved_other_scope", []))],
            "preserved_shared_outputs": [
                repo_relative(path) for path in cast(list[Path], plan.get("preserved_shared_outputs", []))
            ],
        },
        "summary_tables": {
            "selective_targets": artifact_table_rows(
                summarize_artifact_collection(cast(list[Path], plan.get("selective_targets", [])))
            ),
            "preserved_other_scope": artifact_table_rows(
                summarize_artifact_collection(cast(list[Path], plan.get("preserved_other_scope", [])))
            ),
            "preserved_shared_outputs": artifact_table_rows(
                summarize_artifact_collection(cast(list[Path], plan.get("preserved_shared_outputs", [])))
            ),
            "all_targets": artifact_table_rows(
                summarize_artifact_collection(cast(list[Path], plan.get("all_targets", [])))
            ),
        },
    }


def _clear_clean_scope_confirmation_state() -> None:
    st.session_state["launch_clean_scope_confirm"] = None
    st.session_state.pop("_clean_scope_confirm_delay", None)


def _clean_confirmation_remaining(
    payload: dict[str, Any],
    session_state: Any,
    *,
    now: float | None = None,
) -> float:
    delay_payload = {
        "spec": payload.get("spec"),
        "plan": payload.get("plan"),
    }
    fingerprint = _maintenance_payload_fingerprint(delay_payload)
    current = time.monotonic() if now is None else float(now)
    delay_state = session_state.get("_clean_scope_confirm_delay") if hasattr(session_state, "get") else None
    ready_at: float | None = None
    if isinstance(delay_state, dict) and delay_state.get("fingerprint") == fingerprint:
        try:
            ready_at = float(delay_state.get("ready_at"))
        except (TypeError, ValueError):
            ready_at = None
    if ready_at is None:
        ready_at = current + MAINTENANCE_CONFIRM_DELAY_SECONDS
        session_state["_clean_scope_confirm_delay"] = {
            "fingerprint": fingerprint,
            "ready_at": ready_at,
        }
    return max(0.0, ready_at - current)


def _clean_scope_plan_has_changed(
    spec: LaunchSpec,
    reviewed_plan: dict[str, Any],
    *,
    target_key: str,
) -> bool:
    current_plan = plan_stage_reset_scope(
        [str(stage_id) for stage_id in spec.normalized_stage_ids()],
        modes=spec.normalized_modes(),
        ablation=spec.ablation,
    )
    reviewed = set(_normalize_preview_entries(cast(Sequence[Any] | None, reviewed_plan.get(target_key))))
    current = {
        repo_relative(path).replace("\\", "/")
        for path in cast(list[Path], current_plan.get(target_key, []))
    }
    return reviewed != current


def _render_dialog_table(title: str, rows: Sequence[dict[str, Any]], *, caption: str | None = None) -> None:
    if not rows:
        return
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)
    st.dataframe(list(rows), width="stretch", hide_index=True)


@st.dialog("Confirm Destructive Launch", width="large")
def _launch_destructive_confirmation_dialog() -> None:
    payload = st.session_state.get("launch_destructive_confirm")
    if not isinstance(payload, dict):
        st.info("No destructive launch confirmation is pending.")
        return

    spec = payload.get("spec")
    if not isinstance(spec, LaunchSpec):
        st.session_state["launch_destructive_confirm"] = None
        st.info("The pending launch request is no longer available.")
        return

    rows = cast(list[dict[str, str]], payload.get("rows") or [])
    st.error(
        "This launch includes maintenance flags that can delete, reset, or rewrite simulator results/cache artifacts.",
        icon="⚠️",
    )
    st.caption(
        "These flags remain available for expert maintenance, but the dashboard requires an explicit confirmation before starting the background process."
    )
    _render_dialog_table(
        "Detected destructive or maintenance flags",
        rows,
        caption="Review the exact flags and source layer before continuing.",
    )
    try:
        st.code(format_command(build_command(spec)), language="bash")
    except Exception:
        pass

    confirmation_key = "launch_destructive_confirm_phrase"
    st.text_input(
        "Type RUN MAINTENANCE to continue",
        key=confirmation_key,
    )
    initial_remaining = _destructive_confirmation_remaining(payload, st.session_state)
    run_every = "1s" if initial_remaining > 0 else None

    @st.fragment(run_every=run_every)
    def _destructive_confirmation_action() -> None:
        remaining = _destructive_confirmation_remaining(payload, st.session_state)
        wait_seconds = int(math.ceil(remaining))
        if remaining > 0:
            st.caption("The confirm button is intentionally delayed so force or maintenance launch cannot fire from a misclick.")
        label = f"Confirm in {wait_seconds}s" if remaining > 0 else "Confirm and continue"
        phrase_ready = str(st.session_state.get(confirmation_key, "")).strip() == "RUN MAINTENANCE"
        cancel_col, continue_col = st.columns(2)
        with cancel_col:
            if st.button("Cancel launch", width="stretch"):
                _clear_destructive_confirmation_state()
                st.rerun()
        with continue_col:
            if st.button(
                label,
                width="stretch",
                type="primary",
                disabled=(not phrase_ready) or remaining > 0,
            ):
                ui_state = cast(dict[str, Any] | None, payload.get("ui_state"))
                _clear_destructive_confirmation_state()
                outcome = _launch_or_request_review(
                    spec,
                    ui_state_override=ui_state,
                    resume_reviewed=bool(payload.get("resume_reviewed")),
                    destructive_confirmed=True,
                    safety_reviewed=bool(payload.get("safety_reviewed")),
                    config_already_materialized=bool(payload.get("config_already_materialized")),
                )
                if outcome != "blocked":
                    st.rerun()

    _destructive_confirmation_action()


@st.dialog("Choose OECT Zero-Current Mode", width="large")
def _launch_oect_current_confirmation_dialog() -> None:
    payload = st.session_state.get("launch_oect_current_confirm")
    if not isinstance(payload, dict):
        st.info("No OECT current confirmation is pending.")
        return

    spec = payload.get("spec")
    if not isinstance(spec, LaunchSpec):
        _clear_oect_current_confirmation_state()
        st.info("The pending launch request is no longer available.")
        return

    review = cast(dict[str, Any], payload.get("review") or {})
    floor_A = float(review.get("I_dc_floor_A", OECT_CURRENT_FLOOR_A))
    st.warning(
        "`oect.I_dc_A = 0` changes how current-dependent OECT flicker and drift noise are interpreted.",
        icon="⚠️",
    )
    st.caption(
        "Choose the interpretation for this launch only. The generated run config records the requested and resolved current."
    )
    st.radio(
        "Interpretation",
        options=(
            "Run zero-current ablation",
            f"Use numerical floor: {floor_A:.6g} A",
        ),
        key="launch_oect_current_mode_choice",
        help=(
            "Zero-current ablation keeps current-dependent flicker/drift at zero. "
            "Numerical floor replaces 0 A with a small finite current for this run."
        ),
    )
    try:
        st.code(format_command(build_command(spec)), language="bash")
    except Exception:
        pass

    initial_remaining = _oect_current_confirmation_remaining(payload, st.session_state)
    run_every = "1s" if initial_remaining > 0 else None

    @st.fragment(run_every=run_every)
    def _oect_current_confirmation_actions() -> None:
        remaining = _oect_current_confirmation_remaining(payload, st.session_state)
        wait_seconds = int(math.ceil(remaining))
        if remaining > 0:
            st.caption("The confirm button is intentionally delayed so this experimental interpretation cannot start from a misclick.")
        selected = str(st.session_state.get("launch_oect_current_mode_choice", "Run zero-current ablation"))
        mode = OECT_FLOOR_CURRENT_MODE if selected.startswith("Use numerical floor") else OECT_ZERO_CURRENT_MODE
        label = f"Confirm in {wait_seconds}s" if remaining > 0 else "Confirm and continue"
        cancel_col, continue_col = st.columns(2)
        with cancel_col:
            if st.button("Cancel launch", width="stretch"):
                _clear_oect_current_confirmation_state()
                st.rerun()
        with continue_col:
            if st.button(label, width="stretch", type="primary", disabled=remaining > 0):
                ui_state = cast(dict[str, Any] | None, payload.get("ui_state"))
                base_config_already_materialized = bool(payload.get("config_already_materialized"))
                try:
                    launch_spec, launch_ui_state = _apply_run_once_oect_current_mode(
                        spec,
                        ui_state,
                        mode,
                        base_config_already_materialized=base_config_already_materialized,
                    )
                except Exception as exc:
                    st.error(f"Could not create run-only OECT current override: {exc}")
                    return
                _clear_oect_current_confirmation_state()
                outcome = _launch_or_request_review(
                    launch_spec,
                    ui_state_override=launch_ui_state,
                    resume_reviewed=bool(payload.get("resume_reviewed")),
                    destructive_confirmed=bool(payload.get("destructive_confirmed")),
                    oect_current_reviewed=True,
                    safety_reviewed=bool(payload.get("safety_reviewed")),
                    config_already_materialized=True,
                )
                if outcome != "blocked":
                    st.rerun()

    _oect_current_confirmation_actions()


@st.dialog("High-Risk Scientific Inputs", width="large")
def _launch_safety_confirmation_dialog() -> None:
    payload = st.session_state.get("launch_safety_confirm")
    if not isinstance(payload, dict):
        st.info("No launch safety confirmation is pending.")
        return

    spec = payload.get("spec")
    if not isinstance(spec, LaunchSpec):
        _clear_safety_confirmation_state()
        st.info("The pending launch request is no longer available.")
        return

    rows = cast(list[dict[str, str]], payload.get("rows") or [])
    choice_rows = cast(list[dict[str, str]], payload.get("choice_rows") or [])
    run_once_overrides = cast(dict[str, int], payload.get("run_once_overrides") or {})
    run_once_config_overrides = cast(dict[str, Any], payload.get("run_once_config_overrides") or {})
    has_run_once_overrides = bool(run_once_overrides or run_once_config_overrides)
    base_config_already_materialized = bool(payload.get("config_already_materialized"))
    if has_run_once_overrides:
        st.error(
            "This launch requires a run-only override before it can start.",
            icon="⚠️",
        )
        st.caption(
            "The override is written only to the generated config for this launch. It does not change your YAML or persisted dashboard state."
        )
        if "binding.allow_absorbing_binding" in run_once_config_overrides:
            st.warning(
                "Irreversible capture with `k_off_s = 0` has absorbing receptor memory. Bound receptors do not relax during the simulated frame, so treat SER, LoD, and data-rate outputs as finite-frame or one-shot capture results.",
                icon="⚠️",
            )
    else:
        st.warning(
            "This launch is allowed, but the preflight checks found runtime or scientific-regime warnings that need expert review.",
            icon="⚠️",
        )
        st.caption(
            "Review the exact values before launching. These prompts do not delete or overwrite data, so confirmation is available immediately."
        )
    if choice_rows:
        _render_dialog_table(
            "Warnings requiring a decision",
            choice_rows,
            caption="Choose one handling option for each item before the launch can continue.",
        )
        st.markdown("**Required decisions**")
        for index, row in enumerate(choice_rows):
            choice_id = str(row.get("Choice ID") or "")
            options = _safety_choice_options(choice_id)
            if not options:
                st.error(f"Unknown safety-choice warning: {choice_id or 'missing Choice ID'}")
                continue
            st.radio(
                _safety_choice_prompt(choice_id),
                options=options,
                index=None,
                key=_safety_choice_key(choice_id, index),
                help=str(row.get("Action") or "Choose how this warning should be handled."),
            )
    _render_dialog_table(
        "Run-only overrides and warnings" if has_run_once_overrides else "Warnings requiring expert confirmation",
        rows,
        caption="Continue only if these settings are intentional for the study design.",
    )
    if run_once_overrides:
        st.markdown("**Sample-budget override YAML**")
        st.code(yaml.safe_dump(run_once_overrides, sort_keys=True), language="yaml")
    if run_once_config_overrides:
        st.markdown("**Run-only config override YAML**")
        st.code(yaml.safe_dump(run_once_config_overrides, sort_keys=True), language="yaml")
    try:
        st.code(format_command(build_command(spec)), language="bash")
    except Exception:
        pass

    initial_remaining = _launch_safety_confirmation_remaining(payload, st.session_state) if has_run_once_overrides else 0.0
    run_every = "1s" if initial_remaining > 0 else None

    @st.fragment(run_every=run_every)
    def _launch_safety_confirmation_actions() -> None:
        remaining = _launch_safety_confirmation_remaining(payload, st.session_state) if has_run_once_overrides else 0.0
        wait_seconds = int(math.ceil(remaining))
        choice_selections: dict[str, str] = {}
        unresolved_choice = False
        for index, row in enumerate(choice_rows):
            choice_id = str(row.get("Choice ID") or "")
            options = _safety_choice_options(choice_id)
            selection = st.session_state.get(_safety_choice_key(choice_id, index))
            if not options or selection not in options:
                unresolved_choice = True
            else:
                choice_selections[choice_id] = str(selection)
        continue_label = (
            f"Run once in {wait_seconds}s"
            if has_run_once_overrides and remaining > 0
            else (
                "Run once with override"
                if has_run_once_overrides
                else ("Apply choices and continue" if choice_rows else "Continue anyway")
            )
        )
        if has_run_once_overrides and remaining > 0:
            st.caption("The override button is intentionally delayed so this advanced launch cannot start from a misclick.")
        if unresolved_choice:
            st.caption("Resolve every required decision before continuing.")
        cancel_col, continue_col = st.columns(2)
        with cancel_col:
            if st.button("Cancel launch", width="stretch"):
                _clear_safety_confirmation_state()
                st.rerun()
        with continue_col:
            if st.button(
                continue_label,
                width="stretch",
                type="primary",
                disabled=(has_run_once_overrides and remaining > 0) or unresolved_choice,
            ):
                ui_state = cast(dict[str, Any] | None, payload.get("ui_state"))
                launch_spec = spec
                launch_ui_state = ui_state
                config_already_materialized = base_config_already_materialized
                if has_run_once_overrides:
                    try:
                        launch_spec, launch_ui_state = _apply_run_once_launch_overrides(
                            spec,
                            ui_state,
                            budget_overrides=run_once_overrides,
                            config_overrides=run_once_config_overrides,
                            base_config_already_materialized=base_config_already_materialized,
                        )
                    except Exception as exc:
                        st.error(f"Could not create run-only launch override: {exc}")
                        return
                    config_already_materialized = True
                if choice_rows:
                    try:
                        launch_spec, launch_ui_state = _apply_safety_warning_choices(
                            launch_spec,
                            launch_ui_state,
                            choice_selections,
                        )
                    except Exception as exc:
                        st.error(f"Could not apply safety-warning choices: {exc}")
                        return
                _clear_safety_confirmation_state()
                outcome = _launch_or_request_review(
                    launch_spec,
                    ui_state_override=launch_ui_state,
                    resume_reviewed=bool(payload.get("resume_reviewed")),
                    destructive_confirmed=bool(payload.get("destructive_confirmed")),
                    safety_reviewed=True,
                    config_already_materialized=config_already_materialized,
                )
                if outcome != "blocked":
                    st.rerun()

    _launch_safety_confirmation_actions()


def _launch_resume_confirmation_prefers_resume_title(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    spec = payload.get("spec")
    return isinstance(spec, LaunchSpec) and bool(spec.resume)


def _render_launch_resume_confirmation_dialog() -> None:
    payload = st.session_state.get("launch_resume_confirm")
    if not isinstance(payload, dict):
        st.info("No launch confirmation is pending.")
        return

    spec = payload.get("spec")
    if not isinstance(spec, LaunchSpec):
        st.session_state["launch_resume_confirm"] = None
        st.info("The pending launch request is no longer available.")
        return

    preview_paths = cast(list[str], payload.get("preview_paths") or [])
    context = cast(dict[str, Any], payload.get("context") or {})
    resume_review_mode = bool(spec.resume)
    if resume_review_mode:
        st.warning(
            "Resume is enabled and existing run data was detected for this launch configuration.",
            icon="⚠️",
        )
        st.caption(
            "Review the current launch, the existing run state, and the detected artefacts below. "
            "Confirm that these are the outputs you want to reuse, or cancel the launch."
        )
    else:
        st.warning(
            "Existing run data was detected for this launch configuration. Review it before deciding whether to resume, run without resuming, or clean old outputs first.",
            icon="⚠️",
        )
        st.caption(
            "Review the current launch, the existing run state, and the detected artefacts below. "
            "Choose whether to resume, run without resume while keeping existing files, clean old outputs before running, or cancel."
        )

    current_context = cast(dict[str, Any], context.get("current") or {})
    existing_state = cast(dict[str, Any] | None, context.get("existing_state"))
    comparison_rows = cast(list[dict[str, str]], context.get("comparison_rows") or [])
    comparison_note = cast(str | None, context.get("comparison_note"))
    artifact_rows = cast(list[dict[str, str]], context.get("artifact_rows") or [])
    exact_artifact_contexts = cast(list[dict[str, Any]], context.get("exact_artifact_contexts") or [])
    has_exact_existing = bool(existing_state and existing_state.get("quality") == "exact")
    has_legacy_existing = bool(existing_state and existing_state.get("quality") == "legacy_state")

    if current_context:
        _render_dialog_table(
            str(current_context.get("title") or "Current launch"),
            cast(list[dict[str, Any]], current_context.get("rows") or []),
            caption=str(current_context.get("note") or ""),
        )
    if existing_state:
        _render_dialog_table(
            str(existing_state.get("title") or "Existing pipeline state"),
            cast(list[dict[str, Any]], existing_state.get("rows") or []),
            caption=str(existing_state.get("note") or ""),
        )
    if comparison_rows:
        _render_dialog_table(
            "Current vs existing comparison",
            comparison_rows,
            caption=comparison_note or "Field-by-field comparison between the current launch and the stored pipeline snapshot.",
        )
    elif comparison_note:
        st.caption(comparison_note)

    for exact_context in exact_artifact_contexts:
        _render_dialog_table(
            str(exact_context.get("title") or "Exact snapshot for detected artefacts"),
            cast(list[dict[str, Any]], exact_context.get("rows") or []),
            caption=(
                f"{str(exact_context.get('note') or '')} "
                f"Matched artefacts: {', '.join(cast(list[str], exact_context.get('matched_paths') or []))}"
            ).strip(),
        )

    if artifact_rows:
        if has_exact_existing:
            artifact_caption = (
                "Exact previous-run config appears above from run_master_state.json. "
                "The rows below are artefact-level evidence for the selected scope and may include older outputs with sidecar-only provenance."
            )
        elif exact_artifact_contexts:
            artifact_caption = (
                "No exact pipeline-state snapshot was available for the whole run, but some detected artefacts matched exact prior snapshots through sidecar fingerprints. "
                "Any remaining rows below are artefact-level evidence only."
            )
        elif has_legacy_existing:
            artifact_caption = (
                "A legacy run state was detected, but it does not contain full previous-run config details. "
                "The rows below are artefact-level evidence only, using sidecar metadata or path inference where available."
            )
        else:
            artifact_caption = (
                "No exact previous-run snapshot was found for the detected artefacts. "
                "The rows below are artefact-level evidence only, using sidecar metadata or path/scope inference where available."
            )
        _render_dialog_table(
            "Detected artefacts in selected scope",
            artifact_rows,
            caption=artifact_caption,
        )
    elif preview_paths:
        preview_text = "\n".join(preview_paths[:18])
        if len(preview_paths) > 18:
            preview_text += f"\n... and {len(preview_paths) - 18} more"
        st.code(preview_text, language="text")
    clean_plan = plan_stage_reset_scope(spec.normalized_stage_ids(), modes=spec.normalized_modes(), ablation=spec.ablation)
    clean_targets = cast(list[Path], clean_plan.get("all_targets", []))
    if clean_targets:
        clean_rows = artifact_table_rows(summarize_artifact_collection(clean_targets))
        _render_dialog_table(
            "Entire-stage clean targets",
            clean_rows,
            caption="Cleaning selected outputs clears stage-owned outputs for the selected stages only.",
        )

    if resume_review_mode:
        resume_col, cancel_col = st.columns(2)
        no_resume_col = clean_col = None
    else:
        resume_col, no_resume_col, clean_col, cancel_col = st.columns(4)
    stored_ui_state = cast(dict[str, Any] | None, payload.get("ui_state"))
    destructive_confirmed = bool(payload.get("destructive_confirmed"))
    safety_reviewed = bool(payload.get("safety_reviewed"))
    config_already_materialized = bool(payload.get("config_already_materialized"))
    with resume_col:
        if st.button("Resume", width="stretch", type="primary"):
            st.session_state["launch_resume_confirm"] = None
            _queue_ui_state_updates({"launch_resume": True})
            ui_state = dict(stored_ui_state) if stored_ui_state is not None else _capture_ui_preset_state()
            ui_state["launch_resume"] = True
            _queue_workspace_notice("info", "Resume previous run enabled and launch started.")
            _launch_or_request_review(
                replace(spec, resume=True),
                ui_state_override=ui_state,
                resume_reviewed=True,
                destructive_confirmed=destructive_confirmed,
                safety_reviewed=safety_reviewed,
                config_already_materialized=config_already_materialized,
            )
    if no_resume_col is not None and clean_col is not None:
        with no_resume_col:
            if st.button("Run without resume", width="stretch"):
                st.session_state["launch_resume_confirm"] = None
                _queue_ui_state_updates({"launch_resume": False})
                ui_state = dict(stored_ui_state) if stored_ui_state is not None else _capture_ui_preset_state()
                ui_state["launch_resume"] = False
                _launch_or_request_review(
                    replace(spec, resume=False),
                    ui_state_override=ui_state,
                    resume_reviewed=True,
                    destructive_confirmed=destructive_confirmed,
                    safety_reviewed=safety_reviewed,
                    config_already_materialized=config_already_materialized,
                )
        with clean_col:
            if st.button("Clean and run", width="stretch"):
                st.session_state["launch_resume_confirm"] = None
                _queue_clean_scope_confirmation(
                    spec,
                    ui_state_override=stored_ui_state,
                    destructive_confirmed=destructive_confirmed,
                    safety_reviewed=safety_reviewed,
                    config_already_materialized=config_already_materialized,
                )
                st.rerun()
    with cancel_col:
        if st.button("Cancel", width="stretch"):
            st.session_state["launch_resume_confirm"] = None
            st.rerun()


@st.dialog("Existing Run Data Detected", width="large")
def _launch_resume_confirmation_dialog() -> None:
    _render_launch_resume_confirmation_dialog()


@st.dialog("Resume Data Review", width="large")
def _launch_resume_review_dialog() -> None:
    _render_launch_resume_confirmation_dialog()


@st.dialog("Choose Clean Scope", width="large")
def _launch_clean_scope_confirmation_dialog() -> None:
    payload = st.session_state.get("launch_clean_scope_confirm")
    if not isinstance(payload, dict):
        st.info("No clean confirmation is pending.")
        return

    spec = payload.get("spec")
    plan = payload.get("plan")
    if not isinstance(spec, LaunchSpec) or not isinstance(plan, dict):
        st.session_state["launch_clean_scope_confirm"] = None
        st.info("The pending clean request is no longer available.")
        return

    all_targets = cast(list[str], plan.get("all_targets") or [])
    selective_targets = cast(list[str], plan.get("selective_targets") or [])
    preserved_other_scope = cast(list[str], plan.get("preserved_other_scope") or [])
    preserved_shared_outputs = cast(list[str], plan.get("preserved_shared_outputs") or [])
    summary_tables = cast(dict[str, list[dict[str, Any]]], payload.get("summary_tables") or {})
    selective_clean_targets = _paths_from_repo_relative_entries(selective_targets)
    all_clean_targets = _paths_from_repo_relative_entries(all_targets)
    reviewed_preserved_count = len(preserved_other_scope) + len(preserved_shared_outputs)
    stored_ui_state = cast(dict[str, Any] | None, payload.get("ui_state"))
    destructive_confirmed = bool(payload.get("destructive_confirmed"))
    safety_reviewed = bool(payload.get("safety_reviewed"))
    config_already_materialized = bool(payload.get("config_already_materialized"))

    if preserved_other_scope or preserved_shared_outputs:
        st.warning(
            "Other mode or CTRL data exists inside the selected stages. Choose between a selective clean or a whole-stage clean.",
            icon="⚠️",
        )
        st.caption(
            "Selective clean clears only the branch-scoped artefacts shown below. Whole-stage clean clears the full stage-owned output set."
        )
    else:
        st.warning(
            "A clean launch removes the reviewed outputs before starting the new run.",
            icon="⚠️",
        )
        st.caption("Review the targets below, wait for the confirmation delay, then choose the clean scope to launch.")

    _render_dialog_table(
        "Selective clean targets",
        cast(list[dict[str, Any]], summary_tables.get("selective_targets") or []),
        caption="These artefacts are scoped to the selected modes/ablations and will be cleared by a selective clean run.",
    )
    _render_dialog_table(
        "Preserved other-scope artefacts",
        cast(list[dict[str, Any]], summary_tables.get("preserved_other_scope") or []),
        caption="These belong to other modes or CTRL branches in the same stage and will be preserved by selective clean.",
    )
    _render_dialog_table(
        "Preserved shared outputs",
        cast(list[dict[str, Any]], summary_tables.get("preserved_shared_outputs") or []),
        caption="These appear shared or mixed across branches, so selective clean leaves them untouched.",
    )
    _render_dialog_table(
        "Entire-stage clean targets",
        cast(list[dict[str, Any]], summary_tables.get("all_targets") or []),
        caption="Choosing an entire-stage clean clears all stage-owned outputs listed here.",
    )

    if not any(summary_tables.get(key) for key in ("selective_targets", "preserved_other_scope", "preserved_shared_outputs", "all_targets")):
        if selective_targets:
            selective_preview = "\n".join(selective_targets[:18])
            if len(selective_targets) > 18:
                selective_preview += f"\n... and {len(selective_targets) - 18} more"
            st.code(selective_preview, language="text")
        if preserved_other_scope or preserved_shared_outputs:
            preserve_preview = "\n".join((preserved_other_scope + preserved_shared_outputs)[:18])
            if len(preserved_other_scope) + len(preserved_shared_outputs) > 18:
                preserve_preview += f"\n... and {len(preserved_other_scope) + len(preserved_shared_outputs) - 18} more"
            st.code(preserve_preview, language="text")
        if all_targets:
            full_preview = "\n".join(all_targets[:18])
            if len(all_targets) > 18:
                full_preview += f"\n... and {len(all_targets) - 18} more"
            st.code(full_preview, language="text")

    initial_remaining = _clean_confirmation_remaining(payload, st.session_state)
    run_every = "1s" if initial_remaining > 0 else None

    @st.fragment(run_every=run_every)
    def _clean_scope_confirmation_actions() -> None:
        remaining = _clean_confirmation_remaining(payload, st.session_state)
        wait_seconds = int(math.ceil(remaining))
        if remaining > 0:
            st.caption("The confirm buttons are intentionally delayed so cleanup deletion cannot fire from a misclick.")
        selective_label = f"Selective clean in {wait_seconds}s" if remaining > 0 else "Selective clean"
        stage_label_text = f"Whole-stage clean in {wait_seconds}s" if remaining > 0 else "Whole-stage clean"

        selective_col, stage_col, cancel_col = st.columns(3)
        with selective_col:
            if st.button(selective_label, width="stretch", type="primary", disabled=remaining > 0):
                if _clean_scope_plan_has_changed(spec, plan, target_key="selective_targets"):
                    st.error(_preview_drift_error()[1])
                    return
                _clear_clean_scope_confirmation_state()
                if not _start_scoped_clean_dashboard_run(
                    spec,
                    clean_targets=selective_clean_targets,
                    preserved_count=reviewed_preserved_count,
                    ui_state_override=stored_ui_state,
                    destructive_confirmed=destructive_confirmed,
                    safety_reviewed=safety_reviewed,
                    config_already_materialized=config_already_materialized,
                ):
                    st.rerun()
        with stage_col:
            if st.button(stage_label_text, width="stretch", disabled=remaining > 0):
                if _clean_scope_plan_has_changed(spec, plan, target_key="all_targets"):
                    st.error(_preview_drift_error()[1])
                    return
                _clear_clean_scope_confirmation_state()
                if not _start_clean_dashboard_run(
                    spec,
                    clean_targets=all_clean_targets,
                    ui_state_override=stored_ui_state,
                    destructive_confirmed=destructive_confirmed,
                    safety_reviewed=safety_reviewed,
                    config_already_materialized=config_already_materialized,
                ):
                    st.rerun()
        with cancel_col:
            if st.button("Cancel", width="stretch"):
                _clear_clean_scope_confirmation_state()
                st.rerun()

    _clean_scope_confirmation_actions()


@st.dialog("Confirm Stop Run", width="large")
def _stop_run_confirmation_dialog() -> None:
    payload = st.session_state.get("launch_stop_confirm")
    if not isinstance(payload, dict):
        st.info("No stop request is pending.")
        return

    active_run = payload.get("active_run")
    if not isinstance(active_run, dict):
        _clear_stop_run_confirmation_state()
        st.info("The pending stop request is no longer available.")
        return

    running = _active_run_is_live(active_run)
    runner = str(active_run.get("runner") or "dashboard")
    pid = str(active_run.get("pid") or "unknown")
    launch_id = str(active_run.get("launch_id") or active_run.get("session_id") or "unknown")
    st.warning("Stopping a run interrupts the active dashboard-launched process tree.")
    st.caption(f"Target: {runner} launcher, PID {pid}, launch `{launch_id}`.")
    command_display = str(active_run.get("command_display") or "").strip()
    if command_display:
        st.code(command_display, language="bash")
    if not running:
        st.info("This run is no longer live. The stop action is disabled.")
    else:
        st.caption(
            "This confirmation dialog is the safety step. After pressing stop, shutdown may take a few seconds while "
            "the process tree exits."
        )

    running_now = _active_run_is_live(active_run)
    cancel_col, stop_col = st.columns(2)
    with cancel_col:
        if st.button("Cancel", width="stretch"):
            _clear_stop_run_confirmation_state()
            st.rerun()
    with stop_col:
        if st.button(
            "Stop active run now",
            width="stretch",
            type="primary",
            disabled=not running_now,
        ):
            st.info("Stop requested. Waiting for the dashboard process tree to exit...")
            stop_status = stop_active_run(active_run)
            if stop_status == "stopped":
                _clear_stop_run_confirmation_state()
                _mark_live_telemetry_stopped(active_run, notice="Stop signal sent to the active process tree.")
            elif stop_status == "failed":
                st.error("Failed to stop the active dashboard-launched process.")
            else:
                _clear_stop_run_confirmation_state()
                _mark_live_telemetry_stopped(active_run, notice="No active dashboard-launched process was found.")


def _render_artifact_health(health: dict[str, Any], *, allow_caption: bool = True) -> None:
    status = str(health.get("status", "healthy"))
    summary = str(health.get("summary", ""))
    details = cast(list[str], health.get("details") or [])
    if status == "corrupt":
        st.error(summary or "This artefact appears to be corrupted.")
    elif status == "warning":
        st.warning(summary or "This artefact loaded with warnings.")
    elif allow_caption and summary:
        st.caption(summary)
    if details:
        st.caption("\n".join(f"- {detail}" for detail in details[:6]))


def _health_badge_label(health: dict[str, Any]) -> str:
    status = str(health.get("status", "healthy")).lower()
    if status == "healthy":
        return "[OK] Healthy"
    if status == "warning":
        return "[WARN] Warning"
    if status == "corrupt":
        return "[CORRUPT] Corrupt"
    if status == "missing":
        return "[MISSING] Missing"
    return "[INFO] Unknown"


def _workspace_relative_path_from_state(raw_value: Any, *, expect_dir: bool) -> str:
    raw = str(raw_value or "results").strip() or "results"
    candidate = PROJECT_ROOT / raw if not Path(raw).is_absolute() else Path(raw)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return "results"
    try:
        if resolved != RESULTS_DIR.resolve(strict=False):
            resolved.relative_to(RESULTS_DIR.resolve(strict=False))
    except ValueError:
        return "results"
    if expect_dir:
        if not resolved.exists() or not resolved.is_dir():
            return "results"
    elif not resolved.exists():
        return "results"
    return repo_relative(resolved)


def _workspace_current_folder() -> Path:
    relative = _workspace_relative_path_from_state(st.session_state.get("workspace_current_folder"), expect_dir=True)
    st.session_state["workspace_current_folder"] = relative
    return PROJECT_ROOT / relative


def _workspace_selected_path() -> str | None:
    raw = st.session_state.get("workspace_selected_path")
    if raw in (None, ""):
        return None
    relative = _workspace_relative_path_from_state(raw, expect_dir=False)
    if relative == "results":
        st.session_state["workspace_selected_path"] = None
        return None
    st.session_state["workspace_selected_path"] = relative
    return relative


def _set_workspace_current_folder(path: Path | str) -> None:
    candidate = Path(path)
    relative = _workspace_relative_path_from_state(repo_relative(candidate), expect_dir=True)
    st.session_state["workspace_current_folder"] = relative
    st.session_state["workspace_selected_path"] = None


def _set_workspace_selected_path(path: Path | str | None) -> None:
    if path is None:
        st.session_state["workspace_selected_path"] = None
        return
    candidate = Path(path)
    relative = _workspace_relative_path_from_state(repo_relative(candidate), expect_dir=False)
    st.session_state["workspace_selected_path"] = None if relative == "results" else relative


def _workspace_batch_selection() -> list[str]:
    current = st.session_state.get("workspace_batch_selection")
    if isinstance(current, list):
        return [str(item) for item in current if str(item).strip()]
    return []


def _set_workspace_batch_selection(paths: Sequence[str]) -> None:
    st.session_state["workspace_batch_selection"] = list(dict.fromkeys(str(path) for path in paths if str(path).strip()))

def _workspace_batch_contains(relative_path: str) -> bool:
    return relative_path in set(_workspace_batch_selection())


def _workspace_toggle_batch_selection(relative_path: str, checked: bool) -> None:
    current = _workspace_batch_selection()
    if checked and relative_path not in current:
        _set_workspace_batch_selection([*current, relative_path])
    elif not checked and relative_path in current:
        _set_workspace_batch_selection([path for path in current if path != relative_path])


def _workspace_entry_icon(record: dict[str, Any]) -> str:
    if bool(record.get("is_dir", False)):
        return "[DIR]"
    suffix = Path(str(record.get("name") or "")).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf"}:
        return "[FIG]"
    if suffix in {".csv", ".tex", ".md"}:
        return "[TAB]" if str(record.get("category")) == "tables" else "[CSV]"
    if suffix in {".json", ".jsonl", ".yaml", ".yml"}:
        return "[JSON]"
    if suffix in {".log", ".txt"}:
        return "[LOG]"
    return "[FILE]"


def _workspace_checkbox_key(relative_path: str) -> str:
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:12]
    return f"workspace_row_select_{digest}"


def _workspace_sync_checkbox_selection(relative_path: str) -> None:
    checkbox_key = _workspace_checkbox_key(relative_path)
    _workspace_toggle_batch_selection(relative_path, bool(st.session_state.get(checkbox_key, False)))


def _workspace_maintenance_block_reason(*, include_lock_files: bool = True) -> str | None:
    active_run = st.session_state.get("active_run")
    if _active_run_is_live(cast(dict[str, Any] | None, active_run)):
        return "A dashboard-launched run is still active."
    global_active_run = _global_active_run()
    if _active_run_is_live(global_active_run):
        return "A dashboard-launched run is still active in another session."
    if include_lock_files:
        lock_paths = active_results_locks(limit=5)
    else:
        lock_paths = []
    if lock_paths:
        return (
            "Active workspace lock files were detected. Another process may still be writing results: "
            + ", ".join(repo_relative(path) for path in lock_paths)
        )
    return None


def _request_maintenance_confirmation(
    *,
    action: str,
    title: str,
    summary: str,
    preview_paths: Sequence[str],
    **params: Any,
) -> None:
    payload = {
        "action": action,
        "title": title,
        "summary": summary,
        "preview_paths": list(_normalize_preview_entries(preview_paths)),
        **params,
    }
    fingerprint = _maintenance_payload_fingerprint(payload)
    payload["confirm_fingerprint"] = fingerprint
    st.session_state["maintenance_confirm"] = payload


def _maintenance_payload_fingerprint(payload: dict[str, Any]) -> str:
    stable_payload = {
        key: value
        for key, value in payload.items()
        if key not in {"confirm_fingerprint", "confirm_ready_at", "confirm_phrase", "confirm_prompt"}
    }
    encoded = json.dumps(stable_payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _maintenance_confirmation_remaining(
    payload: dict[str, Any],
    session_state: Any,
    *,
    now: float | None = None,
) -> float:
    current = time.monotonic() if now is None else float(now)
    fingerprint = _maintenance_payload_fingerprint(payload)
    delay_state = session_state.get("_maintenance_confirm_delay") if hasattr(session_state, "get") else None
    ready_at: float | None = None
    if isinstance(delay_state, dict) and delay_state.get("fingerprint") == fingerprint:
        try:
            ready_at = float(delay_state.get("ready_at"))
        except (TypeError, ValueError):
            ready_at = None
    if ready_at is None:
        ready_at = current + MAINTENANCE_CONFIRM_DELAY_SECONDS
        session_state["_maintenance_confirm_delay"] = {
            "fingerprint": fingerprint,
            "ready_at": ready_at,
        }
    payload["confirm_fingerprint"] = fingerprint
    payload["confirm_ready_at"] = ready_at
    return max(0.0, ready_at - current)


def _clear_maintenance_confirmation_state() -> None:
    st.session_state["maintenance_confirm"] = None
    st.session_state.pop("maintenance_confirm_phrase", None)
    st.session_state.pop("_maintenance_confirm_delay", None)


def _clear_all_results_confirmation_payload(
    preview_paths: Sequence[str],
    target_paths: Sequence[Path],
) -> dict[str, Any]:
    return {
        "action": "clear_all_results",
        "title": "Clear all results outputs",
        "summary": "Delete run-output artefacts under `results/` while preserving dashboard state and quarantine folders.",
        "preview_paths": list(dict.fromkeys(preview_paths)),
        "paths": [str(path) for path in target_paths],
        "danger_note": (
            "This removes broad run-output artefacts under `results/`. "
            "Dashboard state and quarantine folders are preserved."
        ),
    }


def _explicit_maintenance_modes(value: Any) -> list[str]:
    sequence = value if isinstance(value, (list, tuple, set)) else [value]
    modes = [str(mode) for mode in sequence if str(mode) in ALL_MODES]
    return list(dict.fromkeys(modes))


def _execute_maintenance_action(payload: dict[str, Any]) -> tuple[str, str]:
    action = str(payload.get("action", "")).strip().lower()
    block_reason = _workspace_maintenance_block_reason(
        include_lock_files=action not in {"clear_stale_locks", "force_clear_locks"}
    )
    if block_reason is not None:
        return "error", f"Maintenance is locked. {block_reason}"
    if action == "delete_paths":
        requested_paths = _payload_paths(payload)
        if payload.get("preview_paths") is not None:
            current_preview = preview_workspace_targets(
                requested_paths,
                include_related=bool(payload.get("include_related", False)),
            )
            if not _preview_paths_unchanged(payload, current_preview):
                return _preview_drift_error()
        preserved_paths = _paths_in_preserved_workspace_roots(_expanded_payload_paths(payload))
        if preserved_paths:
            return (
                "error",
                "Generic delete cannot touch dashboard state or quarantine targets. "
                "Use explicit advanced maintenance actions instead.",
            )
        result = delete_workspace_paths(
            requested_paths,
            include_related=bool(payload.get("include_related", False)),
        )
        if result["errors"]:
            return "error", "; ".join(result["errors"])
        return "success", f"Removed {result['removed_count']} artefact(s)."
    if action == "quarantine_paths":
        requested_paths = _payload_paths(payload)
        if payload.get("preview_paths") is not None:
            current_preview = preview_workspace_targets(
                requested_paths,
                include_related=bool(payload.get("include_related", False)),
            )
            if not _preview_paths_unchanged(payload, current_preview):
                return _preview_drift_error()
        preserved_paths = _paths_in_preserved_workspace_roots(_expanded_payload_paths(payload))
        if preserved_paths:
            return (
                "error",
                "Generic quarantine cannot touch dashboard state or quarantine targets. "
                "Use explicit advanced maintenance actions instead.",
            )
        result = quarantine_workspace_paths(
            requested_paths,
            include_related=bool(payload.get("include_related", False)),
            reason=str(payload.get("reason", "manual_quarantine")),
        )
        if result["errors"]:
            return "error", "; ".join(result["errors"])
        return "success", f"Quarantined {result['quarantined_count']} artefact(s)."
    if action == "reset_stage":
        exact_paths = _payload_paths(payload)
        if exact_paths:
            result = delete_workspace_paths(exact_paths, include_related=False)
            if result["errors"]:
                return "error", "; ".join(str(error) for error in result["errors"])
            return "success", f"Reset {result['removed_count']} reviewed stage artefact(s)."
        current_preview = preview_stage_reset(payload.get("stage_tokens", []))
        if not _preview_paths_unchanged(payload, current_preview):
            return _preview_drift_error()
        result = run_stage_reset(payload.get("stage_tokens", []))
        return "success", f"Reset {result['removed_count']} stage artefact(s)."
    if action == "clear_results_categories":
        categories = [str(category) for category in payload.get("categories", []) if str(category).strip()]
        preserved_categories = sorted(set(categories) & set(PRESERVED_WORKSPACE_CATEGORIES))
        if preserved_categories:
            labels = ", ".join(WORKSPACE_CATEGORY_LABELS.get(category, category) for category in preserved_categories)
            return "error", f"{labels} require explicit advanced maintenance actions."
        paths = [Path(path_str) for path_str in payload.get("paths", [])]
        preserved_roots = [
            RESULTS_ROOTS[category]
            for category in PRESERVED_WORKSPACE_CATEGORIES
            if category in RESULTS_ROOTS
        ]
        preserved_paths = [
            repo_relative(path)
            for path in paths
            if any(_path_within(root, path) for root in preserved_roots)
        ]
        if preserved_paths:
            return (
                "error",
                "Normal category clearing cannot touch dashboard state or quarantine targets. "
                "Use the explicit advanced maintenance actions instead.",
            )
        if paths:
            result = delete_workspace_paths(paths, include_related=False)
            for category in categories:
                root = RESULTS_ROOTS.get(category)
                if root is not None:
                    root.mkdir(parents=True, exist_ok=True)
            if result["errors"]:
                return "error", "; ".join(str(error) for error in result["errors"])
            removed_count = int(result.get("removed_count", 0))
            return "success", f"Cleared {removed_count} artefact(s) from {len(categories)} workspace categorie(s)."
        for category in categories:
            root = RESULTS_ROOTS.get(category)
            if root is not None:
                root.mkdir(parents=True, exist_ok=True)
        return "success", f"Cleared 0 artefact(s) from {len(categories)} workspace categorie(s)."
    if action == "clear_threshold_cache":
        modes = _explicit_maintenance_modes(payload.get("modes", []))
        if not modes:
            return "error", "Select at least one threshold cache mode; empty mode selection is a no-op."
        exact_paths = _payload_paths(payload)
        if exact_paths:
            result = delete_workspace_paths(exact_paths, include_related=False)
            if result["errors"]:
                return "error", "; ".join(str(error) for error in result["errors"])
            return "success", f"Removed {result['removed_count']} reviewed threshold cache file(s)."
        current_preview = preview_threshold_cache(modes)
        if not _preview_paths_unchanged(payload, current_preview):
            return _preview_drift_error()
        result = run_clear_threshold_cache(modes)
        return "success", f"Removed {result['removed_count']} threshold cache file(s)."
    if action == "clear_seed_cache":
        exact_paths = _payload_paths(payload)
        if exact_paths:
            result = delete_workspace_paths(exact_paths, include_related=False)
            if result["errors"]:
                return "error", "; ".join(str(error) for error in result["errors"])
            return "success", f"Removed {result['removed_count']} reviewed seed-cache artefact(s)."
        sweeps = [str(sweep) for sweep in payload.get("sweeps", []) if str(sweep).strip()]
        if not sweeps or any(str(sweep).strip().lower() in {"all", "*"} for sweep in sweeps):
            return "error", "Select one or more explicit seed-cache sweeps; whole mode cache folders are not cleared from the dashboard."
        current_preview = preview_seed_cache(payload.get("sweeps", []), payload.get("modes", []))
        if not _preview_paths_unchanged(payload, current_preview):
            return _preview_drift_error()
        result = run_clear_seed_cache(payload.get("sweeps", []), payload.get("modes", []))
        if result.get("errors"):
            return "error", "; ".join(str(error) for error in result["errors"])
        return "success", f"Removed {result['removed_count']} seed-cache artefact(s)."
    if action == "clear_lod_state":
        modes = _explicit_maintenance_modes(payload.get("modes", []))
        if not modes:
            return "error", "Select at least one LoD-state mode; empty mode selection is a no-op."
        exact_paths = _payload_paths(payload)
        if exact_paths:
            result = delete_workspace_paths(exact_paths, include_related=False)
            if result["errors"]:
                return "error", "; ".join(str(error) for error in result["errors"])
            return "success", f"Removed {result['removed_count']} reviewed LoD-state artefact(s)."
        current_preview = preview_lod_state(modes=modes)
        if not _preview_paths_unchanged(payload, current_preview):
            return _preview_drift_error()
        result = run_clear_lod_state(payload.get("specs", []), modes)
        return "success", f"Removed {result['removed_count']} LoD-state artefact(s)."
    if action == "clear_stale_locks":
        exact_paths = _payload_paths(payload)
        stale_after_minutes = float(payload.get("stale_after_minutes", 30.0) or 30.0)
        if exact_paths:
            current_locks = stale_results_locks(stale_after_minutes=stale_after_minutes)
            stale_keys = {_path_compare_key(Path(str(item.get("path", "")))) for item in current_locks if str(item.get("path", "")).strip()}
            still_stale = [path for path in exact_paths if _path_compare_key(path) in stale_keys]
            result = force_clear_results_locks(still_stale) if still_stale else {"removed": [], "removed_count": 0, "errors": [], "skipped": []}
            no_longer_stale = [repo_relative(path) for path in exact_paths if _path_compare_key(path) not in stale_keys]
            if no_longer_stale:
                result["skipped"] = [*list(result.get("skipped", [])), *no_longer_stale]
        else:
            current_locks = stale_results_locks(stale_after_minutes=stale_after_minutes)
            current_preview = [
                f"{item['relative_path']} -> {item['target_relative']} ({item['age_label']})"
                for item in current_locks
            ]
            if set(_normalize_preview_entries(current_preview)) != set(_normalize_preview_entries(cast(Sequence[Any] | None, payload.get("preview_paths")))):
                return _preview_drift_error()
            result = clear_stale_results_locks(stale_after_minutes=stale_after_minutes)
        if result["errors"]:
            return "error", "; ".join(result["errors"])
        return "success", f"Removed {result['removed_count']} stale lock file(s)."
    if action == "force_clear_locks":
        result = force_clear_results_locks([Path(path_str) for path_str in payload.get("paths", [])])
        if result["errors"]:
            return "error", "; ".join(result["errors"])
        return "success", f"Force-removed {result['removed_count']} lock file(s)."
    if action == "clear_distance":
        current_preview = preview_clear_distance(payload.get("distances", []), payload.get("modes", []) or None)
        if not _preview_paths_unchanged(payload, current_preview):
            return _preview_drift_error()
        result = run_clear_distance(payload.get("distances", []), payload.get("modes", []))
        if result["errors"]:
            return "error", "; ".join(str(error) for error in result["errors"])
        suffix = f" Quarantined {len(result['quarantined'])} corrupted CSV bundle(s)." if result.get("quarantined") else ""
        return "success", f"Processed {result['removed_count']} LoD distance artefact(s)/row updates.{suffix}"
    if action == "clear_nm":
        current_preview = preview_clear_nm(payload.get("nm_values", []), payload.get("modes", []) or None)
        if not _preview_paths_unchanged(payload, current_preview):
            return _preview_drift_error()
        result = run_clear_nm(payload.get("nm_values", []), payload.get("modes", []))
        if result["errors"]:
            return "error", "; ".join(str(error) for error in result["errors"])
        suffix = f" Quarantined {len(result['quarantined'])} corrupted CSV bundle(s)." if result.get("quarantined") else ""
        return "success", f"Processed {result['removed_count']} SER/Nm artefact(s)/row updates.{suffix}"
    if action == "clear_all_results":
        exact_paths = [Path(path_str) for path_str in payload.get("paths", [])]
        result = clear_all_results_contents(targets=exact_paths)
        if result["errors"]:
            return "error", "; ".join(result["errors"])
        return "success", "Cleared run-output artefacts under `results/` while preserving dashboard state and quarantine folders."
    if action == "reset_dashboard_state":
        exact_paths = _payload_paths(payload)
        result = reset_dashboard_state(targets=exact_paths or None)
        if result["errors"]:
            return "error", "; ".join(str(error) for error in result["errors"])
        _clear_live_dashboard_state_after_reset()
        return "success", f"Reset {result['removed_count']} dashboard-state artefact(s)."
    if action == "clear_quarantine":
        exact_paths = _payload_paths(payload)
        result = clear_quarantine(targets=exact_paths or None)
        if result["errors"]:
            return "error", "; ".join(str(error) for error in result["errors"])
        return "success", f"Cleared {result['removed_count']} quarantined artefact(s)."
    return "error", f"Unknown maintenance action: {action}"


@st.dialog("Confirm Maintenance Action", width="large")
def _maintenance_confirmation_dialog() -> None:
    payload = st.session_state.get("maintenance_confirm")
    if not isinstance(payload, dict):
        st.info("No maintenance action is pending confirmation.")
        return

    preview_paths = cast(list[str], payload.get("preview_paths") or [])
    st.markdown(f"**{payload.get('title', 'Maintenance action')}**")
    st.write(str(payload.get("summary", "")))
    st.warning("This action cannot be undone.")
    danger_note = str(payload.get("danger_note", "")).strip()
    if danger_note:
        st.error(danger_note)
    st.caption(f"{len(preview_paths)} target(s) will be touched.")
    if preview_paths:
        preview_text = "\n".join(preview_paths[:24])
        if len(preview_paths) > 24:
            preview_text += f"\n... and {len(preview_paths) - 24} more"
        st.code(preview_text, language="text")
    else:
        st.caption("No existing targets were found, but the requested maintenance action will still run if confirmed.")

    initial_remaining = _maintenance_confirmation_remaining(payload, st.session_state)
    run_every = "1s" if initial_remaining > 0 else None

    @st.fragment(run_every=run_every)
    def _maintenance_confirmation_actions() -> None:
        remaining = _maintenance_confirmation_remaining(payload, st.session_state)
        wait_seconds = int(math.ceil(remaining))
        confirm_label = f"Confirm in {wait_seconds}s" if remaining > 0 else "Confirm"
        if remaining > 0:
            st.caption("The confirm button is intentionally delayed so destructive maintenance cannot fire from a misclick.")

        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("Confirm" if remaining <= 0 else confirm_label, width="stretch", type="primary", disabled=remaining > 0):
                level, message = _execute_maintenance_action(payload)
                if level == "success" and str(payload.get("action", "")).strip().lower() in {
                    "delete_paths",
                    "quarantine_paths",
                    "clear_results_categories",
                    "clear_all_results",
                    "reset_dashboard_state",
                    "clear_quarantine",
                }:
                    _set_workspace_batch_selection([])
                _clear_maintenance_confirmation_state()
                _queue_workspace_notice(level, message)
                _clear_dashboard_caches()
                st.rerun()
        with cancel_col:
            if st.button("Cancel", width="stretch"):
                _clear_maintenance_confirmation_state()
                st.rerun()

    _maintenance_confirmation_actions()


def _render_sidebar(snapshot: dict[str, Any]) -> None:
    counts = snapshot["counts"]
    active_run = st.session_state.get("active_run")
    with st.sidebar:
        with _panel_section(
            "Workspace",
            "Launch runs and inspect outputs without leaving the canonical analysis scripts.",
        ):
            st.markdown(
                f"""
                - `Project`: `{repo_relative(snapshot['project_root']) or '.'}`
                - `Config`: `{repo_relative(CONFIG_PATH)}`
                - `Data`: `{repo_relative(DATA_DIR)}`
                - `Figures`: `{repo_relative(FIGURES_DIR)}`
                - `Logs`: `{repo_relative(LOGS_DIR)}`
                """
            )
            st.markdown(
                metric_grid_html(
                    [
                        ("Stages", str(counts["stages"]), "Registered release stages"),
                        ("Services", str(counts["service_modules"]), "Reusable analysis services"),
                        ("Artefacts", str(counts["datasets"] + counts["figures"]), "Data + figure files"),
                    ]
                ),
                unsafe_allow_html=True,
            )
            st.checkbox("Auto-refresh active run", key="auto_refresh")
        _render_sidebar_run_state(cast(dict[str, Any] | None, active_run))


def _render_sidebar_run_state(active_run: dict[str, Any] | None) -> None:
    run_every = _active_run_refresh_interval(active_run, cadence=SIDEBAR_MONITOR_INTERVAL)

    @st.fragment(run_every=run_every)
    def _sidebar_run_state_fragment() -> None:
        current_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
        running = _active_run_is_live(current_run)
        if current_run:
            _track_active_run_transition(current_run, running)
        with _panel_section("Run state"):
            if st.session_state.get("_active_run_restored"):
                st.caption("Recovered from saved dashboard state.")
            if current_run and running:
                st.success(f"Running `{_active_run_text(current_run, 'runner', 'launcher')}` launcher")
                st.caption(
                    f"PID {_active_run_text(current_run, 'pid', 'unknown')} • "
                    f"telemetry refreshes every {SIDEBAR_MONITOR_INTERVAL}"
                )
                _render_live_elapsed_timer(
                    float(current_run.get("started_at", time.time())),
                    key=f"sidebar-{current_run.get('launch_id', current_run.get('pid', 'run'))}",
                )
                if current_run.get("transcript_session_id"):
                    st.caption(f"Transcript session: {current_run['transcript_session_id']}")
                command_display = _active_run_text(current_run, "command_display", "")
                if command_display:
                    st.code(command_display, language="bash")
                else:
                    st.caption("Launch command unavailable for this run state.")
            elif current_run:
                st.info("No live process detected for the last launched run.")
                st.caption(_active_run_log_name(current_run))
                if current_run.get("transcript_session_id"):
                    st.caption(f"Transcript session: {current_run['transcript_session_id']}")
            else:
                st.caption("No run launched from this dashboard session.")

    _sidebar_run_state_fragment()


def _render_global_run_monitor(active_run: dict[str, Any] | None, *, show_stop: bool = True) -> None:
    if not isinstance(active_run, dict):
        return
    running = _active_run_is_live(active_run)
    progress = _progress_state_for_run(active_run)
    stage_models = stage_statuses(progress, active_run.get("stage_ids", ()), running=running)
    summary = run_progress_summary(
        stage_models,
        running=running,
        session_stopped=getattr(progress, "stopped_at", None) is not None,
    )
    started_at = _positive_finite_timestamp(active_run.get("started_at")) or getattr(progress, "started_at", None) or time.time()
    stopped_at = getattr(progress, "stopped_at", None)
    end_at = stopped_at if (stopped_at and not running) else time.time()
    elapsed = format_duration(max(0.0, float(end_at) - float(started_at)))
    status_label = str(summary.status or "idle").replace("_", " ").replace("-", " ").title()
    progress_pct = max(0, min(100, int(round(float(summary.progress or 0.0) * 100.0))))
    focus_label = (
        f"{stage_display_code(int(summary.focus_stage_id))} {summary.focus_stage_title}"
        if summary.focus_stage_id is not None and summary.focus_stage_title
        else "None"
    )
    completion = getattr(progress, "completion_summary", None) or {}
    completion_status = str(completion.get("status") or "").strip()
    output_count = len(completion.get("outputs") or []) if isinstance(completion.get("outputs"), list) else 0
    monitor_title = "Active Run Monitor" if running else "Last Run Monitor"
    monitor_caption = "Persistent run state and stop control, independent of the selected dashboard tab."
    with _panel_section(monitor_title, monitor_caption):
        metric_rows = [
            ("Status", status_label, summary.detail),
            ("Progress", f"{progress_pct}%", f"{summary.completed_stages}/{summary.total_stages} stages complete"),
            ("Focus", focus_label, "Latest active or selected stage"),
            ("Elapsed", elapsed, _active_run_log_name(active_run)),
        ]
        if completion_status:
            metric_rows.append(("Summary", completion_status.title(), f"{output_count} output file(s) recorded"))
        st.markdown(metric_grid_html(metric_rows), unsafe_allow_html=True)
        command_display = _active_run_text(active_run, "command_display", "")
        action_col, info_col = st.columns([0.24, 0.76], gap="large")
        with action_col:
            if show_stop:
                if st.button(
                    "Stop run",
                    key=f"global-stop-run-{active_run.get('launch_id', active_run.get('pid', 'run'))}",
                    width="stretch",
                    disabled=not running,
                    help="Stop the live dashboard-launched process tree.",
                ):
                    if running:
                        _request_stop_run_confirmation(active_run)
        with info_col:
            if command_display:
                st.caption(command_display)
            elif progress.event_count:
                st.caption(f"{progress.event_count} structured progress event(s) observed.")


def _overview_beacon_signal(snapshot: dict[str, Any], active_run: dict[str, Any] | None) -> dict[str, str]:
    current_time = time.time()
    if _active_run_is_live(active_run):
        runner = Path(str(active_run.get("runner") or "launcher")).stem.replace("_", " ")
        started_at = float(active_run.get("started_at", current_time) or current_time)
        elapsed = format_duration(max(0.0, current_time - started_at))
        return {
            "state": "active",
            "label": "Run active",
            "detail": f"{runner} live for {elapsed}",
        }

    recent = cast(list[dict[str, Any]], snapshot.get("recent_artifacts") or [])
    if recent:
        latest = recent[0]
        modified = float(latest.get("modified", 0.0) or 0.0)
        if modified > 0:
            age_seconds = max(0.0, current_time - modified)
            if age_seconds <= 30 * 60:
                return {
                    "state": "recent",
                    "label": "Recent outputs",
                    "detail": f"Updated {format_duration(age_seconds)} ago",
                }

    return {
        "state": "idle",
        "label": "Idle",
        "detail": "No live run or recent outputs",
    }


def _overview_vitals(
    snapshot: dict[str, Any],
    active_run: dict[str, Any] | None,
) -> list[dict[str, str]]:
    current_time = time.time()
    running = _active_run_is_live(active_run)
    selected_stage_ids = sort_stage_ids(
        int(stage_id)
        for stage_id in cast(Sequence[int], st.session_state.get("selected_stages") or ())
    )

    current_stage_model = None
    if active_run:
        progress = _progress_state_for_run(active_run)
        stage_models = stage_statuses(progress, cast(Sequence[int], active_run.get("stage_ids", ())), running=running)
        current_stage_model = current_stage(stage_models)

    if current_stage_model is not None:
        current_stage_status = str(current_stage_model.status)
        stage_vital = {
            "label": "Stage",
            "value": stage_display_code(int(current_stage_model.stage_id)),
            "detail": current_stage_status.capitalize(),
            "tone": "info" if current_stage_status == "running" else "warn" if current_stage_status in {"queued", "pending", "incomplete"} else "ok",
        }
    elif selected_stage_ids:
        stage_vital = {
            "label": "Plan",
            "value": str(len(selected_stage_ids)),
            "detail": "stages armed",
            "tone": "idle",
        }
    else:
        stage_vital = {
            "label": "Stage",
            "value": "—",
            "detail": "No plan",
            "tone": "idle",
        }

    lock_paths = active_results_locks(limit=50)
    quarantine_count = int(cast(dict[str, Any], snapshot.get("counts") or {}).get("quarantine_items", 0) or 0)
    if running and lock_paths:
        health_vital = {
            "label": "Health",
            "value": "Live",
            "detail": f"{len(lock_paths)} writer lock(s)",
            "tone": "info",
        }
    else:
        stale_lock_count = len(stale_results_locks(stale_after_minutes=30.0))
        if stale_lock_count:
            health_vital = {
                "label": "Health",
                "value": "Error",
                "detail": f"{stale_lock_count} stale lock(s)",
                "tone": "error",
            }
        elif lock_paths:
            health_vital = {
                "label": "Health",
                "value": "Warn",
                "detail": f"{len(lock_paths)} lock(s) present",
                "tone": "warn",
            }
        elif quarantine_count:
            health_vital = {
                "label": "Health",
                "value": "Warn",
                "detail": f"{quarantine_count} quarantined",
                "tone": "warn",
            }
        else:
            health_vital = {
                "label": "Health",
                "value": "Normal",
                "detail": "Workspace healthy",
                "tone": "ok",
            }

    recent = cast(list[dict[str, Any]], snapshot.get("recent_artifacts") or [])
    if recent:
        latest = recent[0]
        modified = float(latest.get("modified", 0.0) or 0.0)
        if modified > 0:
            age_seconds = max(0.0, current_time - modified)
            if age_seconds <= 30 * 60:
                outputs_vital = {
                    "label": "Outputs",
                    "value": "Fresh",
                    "detail": f"{format_duration(age_seconds)} ago",
                    "tone": "info",
                }
            else:
                outputs_vital = {
                    "label": "Outputs",
                    "value": "Quiet",
                    "detail": f"{format_duration(age_seconds)} ago",
                    "tone": "idle",
                }
        else:
            outputs_vital = {
                "label": "Outputs",
                "value": "Quiet",
                "detail": "Timestamp unavailable",
                "tone": "idle",
            }
    else:
        outputs_vital = {
            "label": "Outputs",
            "value": "None",
            "detail": "No artefacts yet",
            "tone": "idle",
        }

    return [stage_vital, health_vital, outputs_vital]


def _render_overview(snapshot: dict[str, Any]) -> None:
    run_every = None

    @st.fragment(run_every=run_every)
    def _overview_fragment() -> None:
        live_snapshot = snapshot_cache()
        counts = live_snapshot["counts"]
        active_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
        beacon = _overview_beacon_signal(live_snapshot, active_run)
        vitals = _overview_vitals(live_snapshot, active_run)
        st.markdown(
            hero_html(
                [
                    ("registered stages", str(counts["stages"])),
                    ("service modules", str(counts["service_modules"])),
                    ("physics modules", str(counts["physics_modules"])),
                    ("results footprint", str(counts["results_size"])),
                ],
                signal=beacon,
                vitals=vitals,
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            metric_grid_html(
                [
                    ("Datasets", str(counts["datasets"]), "CSV outputs in results/data"),
                    ("Figures", str(counts["figures"]), "Raster and vector artefacts"),
                    ("Logs", str(counts["logs"]), "Execution traces and JSONL debug files"),
                    ("Tests", str(counts["tests"]), "Regression and service tests"),
                ]
            ),
            unsafe_allow_html=True,
        )

        overview_left, overview_right = st.columns([1.4, 1.0], gap="large")
        with overview_left:
            st.markdown("### Stage registry")
            st.caption("Each stage remains a separate module. The dashboard only assembles commands around those modules.")
            st.markdown(stage_rail_html(live_snapshot["stages"], set(st.session_state["selected_stages"])), unsafe_allow_html=True)
        with overview_right:
            st.markdown("### Baseline settings")
            st.markdown(
                metric_grid_html([(label, value, "from config/default.yaml") for label, value in live_snapshot["config_highlights"]]),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="mcvd-note">The generated commands still read '
                '<code>config/default.yaml</code> first and then apply CLI overrides, so the dashboard stays aligned with the scripts you would run by hand.</div>',
                unsafe_allow_html=True,
            )

        st.markdown("### Architecture")
        st.markdown(architecture_html(), unsafe_allow_html=True)

        st.markdown("### Recent outputs")
        recent = live_snapshot["recent_artifacts"]
        if not recent:
            st.info("No artefacts have been generated yet. Use the Experiment Workbench to launch a run.")
            return
        recent_df = [
            {
                "Artifact": item["relative_path"],
                "Updated": item["modified_label"],
                "Size": item["size_label"],
            }
            for item in recent
        ]
        st.dataframe(recent_df, width="stretch", hide_index=True)

    _overview_fragment()


def _render_recipe_bar(key_namespace: str) -> None:
    st.markdown("### Pre-built run recipes")
    st.caption(
        "These built-in recipes fill the form with common starting points. "
        "Faster validation settings are shorter check runs; high-confidence settings use deeper stochastic schedules. "
        "All modes means MoSK, CSK, and Hybrid."
    )
    recipe_cols = st.columns(len(RELEASE_RECIPES))
    for idx, recipe in enumerate(RELEASE_RECIPES):
        with recipe_cols[idx]:
            st.markdown(f"**{recipe['summary']}**")
            st.caption(str(recipe["details"]))
            if st.button(
                str(recipe["label"]),
                key=f"{key_namespace}_recipe_{recipe['key']}",
                width="stretch",
            ):
                _apply_recipe(recipe)
                st.rerun()


def _render_user_preset_bar(key_namespace: str, *, current_ui_state: dict[str, Any] | None = None) -> None:
    presets = _load_user_presets()
    st.markdown("### User-made presets")
    st.caption(
        "Save the current dashboard form as a reusable preset. These presets store dashboard UI state and are separate from the built-in CLI presets."
    )
    snapshot = dict(current_ui_state or _capture_ui_preset_state())

    save_col, manage_col = st.columns([1.0, 1.3], gap="large")
    with save_col:
        preset_name = st.text_input(
            "New preset name",
            key=f"{key_namespace}_user_preset_name",
            help="Name for a new user-made preset based on the current dashboard form state.",
        ).strip()
        preset_description = st.text_input(
            "Notes",
            key=f"{key_namespace}_user_preset_description",
            help="Optional short description to help distinguish similar saved presets.",
        ).strip()
        if st.button("Save current as preset", key=f"{key_namespace}_user_preset_save", width="stretch"):
            if not preset_name:
                _queue_workspace_notice("warning", "Enter a name before saving a user preset.")
            elif any(str(item["name"]).lower() == preset_name.lower() for item in presets):
                _queue_workspace_notice("warning", f"A user preset named '{preset_name}' already exists. Use the update controls to overwrite it.")
            else:
                now = time.time()
                preset_key = hashlib.sha1(f"{preset_name}:{now}".encode("utf-8")).hexdigest()[:12]
                presets.append(
                    {
                        "key": preset_key,
                        "name": preset_name,
                        "description": preset_description,
                        "created_at": now,
                        "updated_at": now,
                        "ui_state": snapshot,
                    }
                )
                _write_user_presets(presets)
                _queue_workspace_notice("success", f"Saved user preset '{preset_name}'.")
                st.rerun()

    with manage_col:
        if not presets:
            st.info("No user-made presets saved yet.")
        else:
            preset_keys = [str(item["key"]) for item in presets]
            default_key = str(st.session_state.get(f"{key_namespace}_user_preset_selected", preset_keys[0]))
            if default_key not in preset_keys:
                default_key = preset_keys[0]
            selected_key = cast(
                str,
                st.selectbox(
                    "Saved user preset",
                    options=preset_keys,
                    index=preset_keys.index(default_key),
                    key=f"{key_namespace}_user_preset_selected",
                    format_func=lambda key: next((str(item["name"]) for item in presets if str(item["key"]) == str(key)), str(key)),
                    help="Choose a saved user-made preset to apply, update, rename, or delete.",
                ),
            )
            selected = next(item for item in presets if str(item["key"]) == str(selected_key))
            if selected.get("description"):
                st.caption(str(selected["description"]))
            updated_label = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(selected["updated_at"])))
            st.caption(f"Last updated: {updated_label}")

            action_col_a, action_col_b, action_col_c = st.columns(3, gap="small")
            with action_col_a:
                if st.button("Apply preset", key=f"{key_namespace}_user_preset_apply", width="stretch"):
                    _queue_ui_preset_state(cast(dict[str, Any], selected["ui_state"]))
                    _queue_workspace_notice("success", f"Applied user preset '{selected['name']}'.")
                    st.rerun()
            with action_col_b:
                if st.button("Update from current", key=f"{key_namespace}_user_preset_update", width="stretch"):
                    st.session_state[f"{key_namespace}_user_preset_pending_action"] = {
                        "action": "update",
                        "key": selected_key,
                        "name": str(selected["name"]),
                        "ui_state": snapshot,
                    }
                    st.rerun()
            with action_col_c:
                if st.button("Delete preset", key=f"{key_namespace}_user_preset_delete", width="stretch"):
                    st.session_state[f"{key_namespace}_user_preset_pending_action"] = {
                        "action": "delete",
                        "key": selected_key,
                        "name": str(selected["name"]),
                    }
                    st.rerun()

            pending_action = cast(
                dict[str, Any] | None,
                st.session_state.get(f"{key_namespace}_user_preset_pending_action"),
            )
            if pending_action:
                pending_kind = str(pending_action.get("action") or "")
                pending_key = str(pending_action.get("key") or "")
                pending_name = str(pending_action.get("name") or pending_key)
                if pending_kind in {"update", "delete"} and pending_key:
                    verb = "update" if pending_kind == "update" else "delete"
                    st.warning(f"Confirm {verb} for user preset '{pending_name}'.")
                    confirm_col, cancel_col = st.columns(2, gap="small")
                    with confirm_col:
                        if st.button(f"Confirm {verb}", key=f"{key_namespace}_user_preset_confirm_{pending_kind}", width="stretch"):
                            current_presets = _load_user_presets()
                            matched = next((item for item in current_presets if str(item.get("key")) == pending_key), None)
                            if matched is None:
                                st.session_state[f"{key_namespace}_user_preset_pending_action"] = None
                                _queue_workspace_notice("warning", f"User preset '{pending_name}' no longer exists.")
                                st.rerun()
                            else:
                                if pending_kind == "update":
                                    matched["ui_state"] = cast(dict[str, Any], pending_action.get("ui_state") or {})
                                    matched["updated_at"] = time.time()
                                    _write_user_presets(current_presets)
                                    _queue_workspace_notice("success", f"Updated user preset '{matched['name']}' from the current form.")
                                else:
                                    remaining = [item for item in current_presets if str(item.get("key")) != pending_key]
                                    _write_user_presets(remaining)
                                    _queue_workspace_notice("success", f"Deleted user preset '{pending_name}'.")
                                st.session_state[f"{key_namespace}_user_preset_pending_action"] = None
                                st.rerun()
                    with cancel_col:
                        if st.button("Cancel", key=f"{key_namespace}_user_preset_cancel_action", width="stretch"):
                            st.session_state[f"{key_namespace}_user_preset_pending_action"] = None
                            _queue_workspace_notice("info", "Preset change cancelled.")
                            st.rerun()
                else:
                    st.session_state[f"{key_namespace}_user_preset_pending_action"] = None

            edit_name = st.text_input(
                "Edit name",
                value=str(selected["name"]),
                key=f"{key_namespace}_user_preset_edit_name_{selected_key}",
                help="Rename the selected user-made preset.",
            ).strip()
            edit_description = st.text_input(
                "Edit notes",
                value=str(selected.get("description", "")),
                key=f"{key_namespace}_user_preset_edit_description_{selected_key}",
                help="Update the description stored with the selected user-made preset.",
            ).strip()
            if st.button("Save preset details", key=f"{key_namespace}_user_preset_edit_save", width="stretch"):
                if not edit_name:
                    _queue_workspace_notice("warning", "Preset names cannot be empty.")
                elif any(
                    str(item["key"]) != str(selected_key) and str(item["name"]).lower() == edit_name.lower()
                    for item in presets
                ):
                    _queue_workspace_notice("warning", f"A different user preset is already named '{edit_name}'.")
                else:
                    selected["name"] = edit_name
                    selected["description"] = edit_description
                    selected["updated_at"] = time.time()
                    _write_user_presets(presets)
                    _queue_workspace_notice("success", f"Saved preset details for '{edit_name}'.")
                    st.rerun()


def _render_workbench_actions() -> None:
    action_col, note_col = st.columns([0.28, 0.72], gap="large")
    with action_col:
        if st.button("Reset run form", key="workbench_reset_defaults", width="stretch"):
            _reset_dashboard_form_state()
            st.rerun()
    with note_col:
        st.caption(
            "Reset the entire run setup form to dashboard defaults. "
            "This clears remembered overrides and saved form values, but it does not stop an active run."
        )


def _render_stage_dossier(stage_ids: list[int]) -> None:
    all_stage_ids = list(sort_stage_ids(STAGE_DETAILS))
    if not all_stage_ids:
        return

    default_stage_id = next((stage_id for stage_id in stage_ids if stage_id in STAGE_DETAILS), all_stage_ids[0])
    selected_stage_id = st.session_state.get("stage_guide_stage_id", default_stage_id)
    if selected_stage_id not in STAGE_DETAILS:
        selected_stage_id = default_stage_id

    with st.expander("Stage guide", expanded=False):
        st.caption("Open any stage to see what it answers, when to use it, and which outputs or controls matter most.")
        stage_option = st.selectbox(
            "Stage",
            options=all_stage_ids,
            index=all_stage_ids.index(int(selected_stage_id)),
            format_func=_format_stage_label,
            key="stage_guide_stage_id",
        )
        detail = stage_detail(int(stage_option))
        if detail is None:
            st.info("No stage notes are available for this selection.")
            return

        st.markdown(f"### {_format_stage_label(detail.stage_id)}")
        summary_col, controls_col = st.columns(2, gap="large")
        with summary_col:
            st.markdown("**What this stage answers**")
            st.write(detail.scientific_goal)
            st.markdown("**When to use it**")
            st.write(detail.operator_note)
        with controls_col:
            st.markdown("**Outputs to expect**")
            st.markdown("\n".join(f"- `{item}`" for item in detail.outputs))
            st.markdown("**Inputs you usually adjust**")
            st.markdown("\n".join(f"- {item}" for item in detail.controls))


def _render_selected_stage_notices(stage_ids: Sequence[int]) -> None:
    selected = {int(stage_id) for stage_id in stage_ids}
    if 12 in selected:
        st.info(
            "02B Hybrid HDS Grid is a Hybrid-only follow-on surface anchored to Stage 2A LoD outputs. It is useful after LoD, but not required just to obtain LoD-vs-distance data."
        )
    if 4 in selected:
        st.warning(
            "Stage 4 Guard Frontier is experimental. Large distances, long Ts, and aggressive guard grids can take extremely long to run."
        )
    if 11 in selected:
        st.warning(
            "Stage 11 Hybrid Benchmarks is experimental. Some benchmark combinations and figure rebuild paths may still be heavy or brittle while the workflow is being stabilized."
        )
    if 9 in selected:
        st.info(
            "Stage 9 Ts sweeps expose the throughput-versus-ISI trade-off: shorter Ts increases nominal rate but usually increases intersymbol overlap, while longer Ts reduces ISI at the cost of raw bits/s."
        )
    if 10 in selected:
        st.info(
            "Stage 10 reports a memoryless scalar decision-statistic soft-MI proxy for receiver design. It is not a finite-memory sequence information-rate estimator when ISI is enabled."
        )


def _builtin_preset_detail(preset: str | None) -> dict[str, Any] | None:
    key = str(preset or "").strip().lower()
    detail = BUILT_IN_PRESET_DETAILS.get(key)
    return dict(detail) if isinstance(detail, dict) else None


def _builtin_preset_label(preset: str | None) -> str:
    detail = _builtin_preset_detail(preset)
    if detail is None:
        return "None"
    return str(detail["label"])


def _builtin_preset_purpose(preset: str | None) -> str:
    detail = _builtin_preset_detail(preset)
    if detail is None:
        return "Explicit dashboard controls"
    return str(detail["purpose"])


def _builtin_preset_preview_rows(preset: str | None) -> list[dict[str, str]]:
    detail = _builtin_preset_detail(preset)
    if detail is None:
        return []
    rows = cast(Sequence[tuple[str, str, str]], detail.get("rows") or ())
    return [
        {"Parameter": str(parameter), "Preset value": str(value), "Effect": str(effect)}
        for parameter, value, effect in rows
    ]


def _builtin_preset_audit_rows(preset: str | None) -> list[tuple[str, str, str]]:
    key = str(preset or "").strip().lower()
    if key == "verify":
        return [
            ("Active preset", "Verify", "Fast functional check"),
            ("MC frame", "4 x 200", "Low-cost stochastic smoke run"),
            ("Stopping", "CI 0.02", "Loose adaptive convergence"),
            ("Branch default", "CTRL on", "Single reference branch unless overridden"),
        ]
    if key == "ieee":
        return [
            ("Active preset", "IEEE", "High-confidence depth"),
            ("MC frame", "50 x 2000", "Tighter SER statistics"),
            ("LoD screen", "250 symbols", "Distance-aware seed schedule"),
            ("Studies", "Sensitivity + information retention", "Broader pipeline bundle"),
        ]
    if key == "production":
        return [
            ("Active preset", "Production", "Long batch profile"),
            ("MC frame", "50 x 2000", "Inherited IEEE base depth"),
            ("LoD validation", "600 -> 1000", "Longer search and validation frames"),
            ("Stage 9", "warn only", "Batch-friendly Ts safety handling"),
        ]
    return []


def _render_builtin_preset_preview(preset: str | None) -> None:
    detail = _builtin_preset_detail(preset)
    st.markdown("##### Preset preview")
    if detail is None:
        st.caption("No built-in preset is active. The explicit seed and sequence controls will be passed to the launch command.")
        return

    st.caption(_builtin_preset_purpose(preset))
    rows = _builtin_preset_preview_rows(preset)
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch", height=248)
    st.caption("Preset values are applied by the pipeline runner unless an explicit advanced/raw CLI flag overrides the same field.")


def _render_config_dossier(
    config_payload: dict[str, Any],
    *,
    ctrl_mode: str | None = None,
    enable_isi: bool | None = None,
    preset: str | None = None,
) -> None:
    pipe = config_payload.get("pipeline", {})
    noise = config_payload.get("noise", {})
    oect = config_payload.get("oect", {})
    sim = config_payload.get("sim", {})
    detection = config_payload.get("detection", {})
    neurotransmitters = config_payload.get("neurotransmitters", {})
    q_eff_policy = _resolved_q_eff_policy(config_payload)
    channel_preview = _channel_resolution_preview_frame(config_payload)
    ctrl_cfg = neurotransmitters.get("CTRL", {}) if isinstance(neurotransmitters, dict) else {}
    ctrl_label = {
        "both": "Both branches",
        "on": "CTRL on",
        "off": "CTRL off",
    }.get(str(ctrl_mode or "").lower(), str(pipe.get("use_control_channel", "config")))
    preset_rows = _builtin_preset_preview_rows(preset)
    detection_rows = [
        ("Detector", str(pipe.get('detector_mode', detection.get('detector_mode', '—'))), "Decision statistic"),
        ("Decision policy", str(detection.get('decision_window_policy', '—')), "Integration window"),
        ("CSK levels", str(pipe.get('csk_levels', '—')), "Amplitude alphabet"),
        ("ISI memory", str(pipe.get('isi_memory', '—')), "Stateful history"),
        ("q_eff policy", _q_eff_policy_label(q_eff_policy).split(":", 1)[0], "OECT transduction"),
        ("CTRL launch", ctrl_label, "Current dashboard branch selection"),
        ("ISI launch", "on" if enable_isi else "off", "Baseline dashboard ISI toggle"),
    ]
    if preset:
        detection_rows.append(
            (
                "Built-in preset",
                _builtin_preset_label(preset),
                _builtin_preset_purpose(preset),
            )
        )
    try:
        alpha, clearance_rate = resolve_transport_physics(config_payload)
        alpha_label = str(alpha)
        clearance_label = f"{clearance_rate} s^-1"
    except ValueError as exc:
        alpha_label = "invalid"
        clearance_label = "invalid"
        st.error(f"Transport physics config error: {exc}")

    st.markdown("### Config preview")
    st.caption("YAML-backed physical settings with the resolved dashboard CTRL/ISI launch state shown for auditability.")
    col_a, col_b, col_c = st.columns(3, gap="large")
    with col_a:
        st.markdown("#### Physics")
        st.markdown(
            metric_grid_html(
                [
                    ("Temperature", f"{sim.get('temperature_K', '—')} K", "Simulation bath"),
                    ("dt", f"{sim.get('dt_s', '—')} s", "Time resolution"),
                    ("Distance", f"{pipe.get('distance_um', '—')} um", "Scalar anchor; channel table below shows resolved geometry"),
                    ("Ts", f"{pipe.get('symbol_period_s', '—')} s", "Baseline symbol period"),
                    ("alpha", alpha_label, "Extracellular volume fraction"),
                    ("clearance", clearance_label, "First-order removal rate"),
                ]
            ),
            unsafe_allow_html=True,
        )
        for nt_name in ("DA", "SERO"):
            nt_cfg = neurotransmitters.get(nt_name, {})
            if nt_cfg:
                st.markdown(
                    f"- **{nt_name}**: `D={nt_cfg.get('D_m2_s', '—')}`, `kon={nt_cfg.get('k_on_M_s', '—')}`, `koff={nt_cfg.get('k_off_s', '—')}`"
                )
        if ctrl_cfg:
            st.markdown(
                f"- **CTRL**: hydrogel-matched reference, `kon={ctrl_cfg.get('k_on_M_s', '—')}`, "
                f"`koff={ctrl_cfg.get('k_off_s', '—')}`, `q_eff={ctrl_cfg.get('q_eff_e', '—')}`"
            )
    with col_b:
        st.markdown("#### Device + noise")
        st.markdown(
            metric_grid_html(
                [
                    ("gm", f"{oect.get('gm_S', '—')} S", "Transconductance"),
                    ("Ctot", f"{oect.get('C_tot_F', '—')} F", "Total capacitance"),
                    ("I_dc", f"{oect.get('I_dc_A', '—')} A", "Bias current"),
                    ("rho", f"{noise.get('rho_corr', '—')}", "Channel correlation"),
                    ("rho s-CTRL", f"{noise.get('rho_signal_ctrl', '—')}", "Selective-to-CTRL pre-subtraction correlation"),
                    ("rho CC", f"{noise.get('rho_between_channels_after_ctrl', '—')}", "Residual correlation after CTRL subtraction"),
                ]
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- `alpha_H={noise.get('alpha_H', '—')}`  \n- `N_c={noise.get('N_c', '—')}`  \n- `K_d_Hz={noise.get('K_d_Hz', '—')}`"
        )
    with col_c:
        st.markdown("#### Detection + binding")
        st.markdown(
            metric_grid_html(
                detection_rows
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- `N_apt={config_payload.get('N_apt', '—')}`  \n- `guard_factor={pipe.get('guard_factor', '—')}`"
        )
    if preset_rows:
        preset_summary_col, preset_table_col = st.columns([1.0, 2.05], gap="large")
        with preset_summary_col:
            st.markdown("#### Preset effect on launch")
            st.markdown(
                metric_grid_html(_builtin_preset_audit_rows(preset)),
                unsafe_allow_html=True,
            )
            st.caption(
                "These values are owned by the built-in preset at launch time. "
                "They do not rewrite the YAML shown above."
            )
        with preset_table_col:
            st.markdown("#### Built-in preset parameters")
            st.caption("Exact preset-owned values and the launch behaviour they affect.")
            st.dataframe(preset_rows, hide_index=True, width="stretch", height=248)
    if not channel_preview.empty:
        st.markdown("#### Resolved channel parameters")
        st.caption("Backend-resolved per-channel geometry, receptor sites, and OECT coupling used to audit researcher design choices.")
        st.dataframe(channel_preview, hide_index=True, width="stretch")


def _task_context_details(task: Any) -> list[str]:
    details: list[str] = []
    key = task.key if isinstance(getattr(task, "key", None), list) else []
    parent = task.parent if isinstance(getattr(task, "parent", None), list) else []
    label_text = str(getattr(task, "label", "") or "")
    scope_label = str(key[2]).replace("_", " ") if len(key) >= 3 and str(key[0]).lower() in {"sweep", "dist"} else ""
    parent_scope = str(parent[2]).replace("_", " ") if len(parent) >= 3 and str(parent[0]).lower() == "sweep" else ""

    if len(key) >= 2 and str(key[0]).lower() in {"mode", "sweep", "dist"}:
        details.append(f"Mode: {key[1]}")
    if scope_label:
        if parent_scope and scope_label.lower() in {"lod", "ser", "isi", "devicefom"}:
            details.append(f"Scope: {parent_scope}")
        else:
            details.append(f"Scope: {scope_label}")
    if len(key) >= 4 and str(key[0]).lower() == "dist":
        details.append(f"Distance: {key[3]} um")
    if len(key) >= 2 and str(key[0]).lower() == "step":
        details.append(f"Pipeline step: {str(key[1]).replace('_', ' ')}")

    if parent_scope:
        parent_detail = f"Parent: {parent_scope}"
        if parent_detail not in details:
            details.append(parent_detail)

    lowered = label_text.lower()
    if "ctrl on" in lowered or "(ctrl)" in lowered:
        details.append("CTRL: on")
    elif "ctrl off" in lowered or "noctrl" in lowered or "(noctrl)" in lowered:
        details.append("CTRL: off")

    updated_at = float(getattr(task, "updated_at", 0.0) or 0.0)
    if updated_at > 0:
        details.append(f"Updated {format_duration(max(0.0, time.time() - updated_at))} ago")
    return list(dict.fromkeys(details))


_WORKER_SLOT_RE = re.compile(r"\b(?:worker|slot|task\s+slot)\s*0*(\d+)\b", re.IGNORECASE)


def _worker_label_details(label: str) -> list[str]:
    parts = [segment.strip() for segment in str(label or "").split("|") if segment.strip()]
    if not parts:
        return ["idle"]
    return parts


def _worker_slot_number(worker_key_id: str, worker_display: str) -> int | None:
    try:
        parsed = json.loads(str(worker_key_id))
        if (
            isinstance(parsed, list)
            and len(parsed) >= 2
            and str(parsed[0]).lower() == "worker"
        ):
            return int(parsed[-1])
    except Exception:
        pass

    match = _WORKER_SLOT_RE.search(str(worker_display or ""))
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def _worker_scope_parts(worker_display: str) -> list[str]:
    parts = [segment.strip() for segment in str(worker_display or "").split("|") if segment.strip()]
    if parts and _WORKER_SLOT_RE.search(parts[-1]):
        return parts[:-1]
    return [part for part in parts if not _WORKER_SLOT_RE.fullmatch(part)]


def _worker_pool_metadata(progress: ProgressState) -> tuple[int | None, str, int | None]:
    meta = getattr(progress, "session_meta", {}) or {}
    raw_flags = meta.get("flags", [])
    if isinstance(raw_flags, str):
        flags = [raw_flags]
    else:
        flags = [str(flag) for flag in raw_flags if str(flag).strip()]

    def _meta_int(name: str) -> int | None:
        value = meta.get(name)
        if value in (None, ""):
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _flag_int(flag_name: str) -> int | None:
        for index, token in enumerate(flags):
            if token.startswith(f"{flag_name}="):
                try:
                    parsed = int(token.split("=", 1)[1])
                except ValueError:
                    return None
                return parsed if parsed > 0 else None
            if token == flag_name and index + 1 < len(flags):
                try:
                    parsed = int(flags[index + 1])
                except ValueError:
                    return None
                return parsed if parsed > 0 else None
        return None

    max_workers = _meta_int("max_workers") or _flag_int("--max-workers")
    parallel_modes = _meta_int("parallel_modes") or _flag_int("--parallel-modes")
    shared_pool = bool(meta.get("shared_pool")) or "--shared-pool" in flags
    shared_ablation = bool(meta.get("share_ablation_workers")) or "--share-ablation-workers" in flags
    split_budget = bool(meta.get("ablation_total_worker_budget")) or "--ablation-total-worker-budget" in flags

    if shared_pool or shared_ablation:
        policy = "Shared total pool"
    elif split_budget:
        policy = "Split total budget"
    else:
        policy = "Per-process cap"
    return max_workers, policy, parallel_modes


def _worker_grid_html(progress: ProgressState) -> str:
    grouped: dict[int, list[dict[str, Any]]] = {}
    standalone: list[dict[str, Any]] = []

    for worker_key_id, (worker_display, label) in progress.workers.items():
        slot = _worker_slot_number(worker_key_id, worker_display)
        scope_parts = _worker_scope_parts(worker_display)
        details = _worker_label_details(label)
        scope_lowers = {part.lower() for part in scope_parts}
        compact_details = [detail for detail in details if detail.lower() not in scope_lowers]
        if not compact_details:
            compact_details = ["idle"]
        is_idle = all(detail.strip().lower() == "idle" for detail in compact_details)
        entry = {
            "display": str(worker_display),
            "scope": " | ".join(scope_parts) if scope_parts else str(worker_display),
            "details": compact_details,
            "idle": is_idle,
        }
        if slot is None:
            standalone.append(entry)
        else:
            grouped.setdefault(slot, []).append(entry)

    max_workers, pool_policy, parallel_modes = _worker_pool_metadata(progress)
    if max_workers is not None:
        slot_numbers = list(range(min(max_workers, 128)))
        for slot in grouped:
            if slot not in slot_numbers:
                slot_numbers.append(slot)
        slot_numbers.sort()
    else:
        slot_numbers = sorted(grouped)

    active_assignments = sum(
        1 for entries in grouped.values() for entry in entries if not bool(entry["idle"])
    ) + sum(1 for entry in standalone if not bool(entry["idle"]))
    total_assignments = sum(len(entries) for entries in grouped.values()) + len(standalone)
    summary_items = [
        ("Pool policy", pool_policy),
        ("Worker slots", str(max_workers) if max_workers is not None else str(max(0, len(slot_numbers)))),
        ("Assignments", f"{active_assignments} active / {total_assignments} reporting"),
    ]
    if parallel_modes is not None:
        summary_items.insert(1, ("Parallel modes", str(parallel_modes)))
    summary_html = "".join(
        (
            '<span class="mcvd-worker-summary-item">'
            f"<strong>{escape(value)}</strong>"
            f"<small>{escape(label)}</small>"
            "</span>"
        )
        for label, value in summary_items
    )

    cards_html: list[str] = []
    for slot in slot_numbers:
        entries = sorted(
            grouped.get(slot, []),
            key=lambda entry: (bool(entry["idle"]), str(entry["scope"]).lower(), str(entry["display"]).lower()),
        )
        active_count = sum(1 for entry in entries if not bool(entry["idle"]))
        badge = f"{active_count} active" if active_count else "idle"
        if len(entries) > 1:
            badge = f"{badge} | {len(entries)} scopes"

        assignments_html = []
        if entries:
            for entry in entries:
                details_html = "".join(
                    f'<small title="{escape(detail, quote=True)}">{escape(detail)}</small>'
                    for detail in entry["details"]
                )
                state_class = " is-idle" if entry["idle"] else " is-active"
                assignments_html.append(
                    (
                        f'<div class="mcvd-worker-assignment{state_class}">'
                        f'<b title="{escape(entry["display"], quote=True)}">{escape(entry["scope"])}</b>'
                        f"{details_html}"
                        "</div>"
                    )
                )
        else:
            assignments_html.append(
                '<div class="mcvd-worker-assignment is-idle"><b>Unassigned</b><small>idle</small></div>'
            )

        cards_html.append(
            (
                '<div class="mcvd-worker-card">'
                '<div class="mcvd-worker-card-head">'
                f"<strong>Worker slot {slot:02d}</strong>"
                f"<span>{escape(badge)}</span>"
                "</div>"
                f"{''.join(assignments_html)}"
                "</div>"
            )
        )

    for entry in sorted(standalone, key=lambda item: str(item["display"]).lower()):
        details_html = "".join(
            f'<small title="{escape(detail, quote=True)}">{escape(detail)}</small>'
            for detail in entry["details"]
        )
        cards_html.append(
            (
                '<div class="mcvd-worker-card">'
                '<div class="mcvd-worker-card-head">'
                f'<strong title="{escape(entry["display"], quote=True)}">{escape(entry["display"])}</strong>'
                '<span>unscoped</span>'
                "</div>"
                f'<div class="mcvd-worker-assignment{" is-idle" if entry["idle"] else " is-active"}">'
                f"<b>{escape(entry['scope'])}</b>"
                f"{details_html}"
                "</div>"
                "</div>"
            )
        )

    note = (
        "Worker slots are grouped by reported slot index. Entries underneath a slot show the "
        "mode and CTRL task assignments currently reporting through telemetry."
    )
    return (
        '<div class="mcvd-worker-summary">'
        f"{summary_html}"
        "</div>"
        f'<p class="mcvd-worker-note">{escape(note)}</p>'
        f'<div class="mcvd-worker-grid">{"".join(cards_html)}</div>'
    )


def _ctrl_worker_summary(spec: LaunchSpec) -> tuple[str, str, str]:
    ablation = str(spec.ablation).lower()
    if ablation != "both":
        branch = (
            "CTRL on only"
            if ablation == "on"
            else "CTRL off only"
            if ablation == "off"
            else f"{spec.ablation} only"
        )
        return (
            "CTRL scheduling",
            branch,
            "Single CTRL branch; branch-concurrency worker controls are inactive",
        )
    if not spec.ablation_parallel:
        return (
            "CTRL scheduling",
            "Sequential branches",
            "CTRL-on and CTRL-off branches run one after the other",
        )
    if spec.share_ablation_workers:
        return (
            "CTRL scheduling",
            "Concurrent shared pool",
            "One total worker budget is shared across both CTRL branches",
        )
    if spec.ablation_total_worker_budget:
        return (
            "CTRL scheduling",
            "Concurrent isolated pools",
            "Worker cap is split across both CTRL branches",
        )
    return (
        "CTRL scheduling",
        "Concurrent isolated pools",
        "Worker cap applies separately to each CTRL branch",
    )


def _render_recent_outputs(active_run: dict[str, Any], progress: ProgressState | None = None) -> None:
    progress = progress or _progress_state_for_run(active_run)
    with st.expander("New outputs from this run", expanded=False):
        st.markdown("#### New outputs from this run")
        results_by_group = _cached_recent_results(progress.started_at or active_run.get("started_at"))
        result_cols = st.columns(len(results_by_group), gap="large")
        for idx, (group_label, items) in enumerate(results_by_group.items()):
            with result_cols[idx]:
                st.markdown(f"**{group_label}**")
                if not items:
                    st.markdown('<div class="mcvd-result-empty">No fresh artefacts yet.</div>', unsafe_allow_html=True)
                    continue
                result_html = []
                for item in items[:10]:
                    fresh_class = " is-fresh" if item.get("fresh") else ""
                    result_html.append(
                        (
                            f'<div class="mcvd-result-item{fresh_class}">'
                            f"<strong>{escape(item['path'])}</strong>"
                            f"<small>{escape(item['modified'])}</small>"
                            "</div>"
                        )
                    )
                st.markdown(f'<div class="mcvd-result-list">{"".join(result_html)}</div>', unsafe_allow_html=True)


def _cockpit_launch_key(active_run: Mapping[str, Any]) -> str:
    for key in ("launch_id", "session_id", "pid"):
        value = str(active_run.get(key) or "").strip()
        if value:
            return value
    return "run"


def _cockpit_widget_key(active_run: Mapping[str, Any], suffix: str) -> str:
    digest = hashlib.sha1(_cockpit_launch_key(active_run).encode("utf-8")).hexdigest()[:12]
    return f"cockpit_{suffix}_{digest}"


def _sync_cockpit_stage_selection(active_run: Mapping[str, Any]) -> str:
    launch_key = _cockpit_launch_key(active_run)
    if st.session_state.get(COCKPIT_STAGE_VIEW_RUN_KEY) != launch_key:
        st.session_state[COCKPIT_STAGE_VIEW_RUN_KEY] = launch_key
        st.session_state[COCKPIT_STAGE_VIEW_MODE_KEY] = COCKPIT_STAGE_VIEW_AUTO
        st.session_state.pop(COCKPIT_STAGE_VIEW_STAGE_KEY, None)
    return launch_key


def _set_cockpit_manual_stage(launch_key: str, stage_id: int) -> None:
    st.session_state[COCKPIT_STAGE_VIEW_RUN_KEY] = launch_key
    st.session_state[COCKPIT_STAGE_VIEW_MODE_KEY] = COCKPIT_STAGE_VIEW_MANUAL
    st.session_state[COCKPIT_STAGE_VIEW_STAGE_KEY] = int(stage_id)


def _set_cockpit_follow_live(launch_key: str) -> None:
    st.session_state[COCKPIT_STAGE_VIEW_RUN_KEY] = launch_key
    st.session_state[COCKPIT_STAGE_VIEW_MODE_KEY] = COCKPIT_STAGE_VIEW_AUTO
    st.session_state.pop(COCKPIT_STAGE_VIEW_STAGE_KEY, None)


def _optional_stage_id(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resolve_cockpit_stage_selection(
    active_run: Mapping[str, Any],
    stage_models: Sequence[Any],
) -> tuple[Any | None, bool]:
    launch_key = _sync_cockpit_stage_selection(active_run)
    stage_by_id = {int(stage.stage_id): stage for stage in stage_models}
    auto_stage = current_stage(stage_models)
    manual_stage_id = _optional_stage_id(st.session_state.get(COCKPIT_STAGE_VIEW_STAGE_KEY))
    if (
        st.session_state.get(COCKPIT_STAGE_VIEW_MODE_KEY) == COCKPIT_STAGE_VIEW_MANUAL
        and manual_stage_id in stage_by_id
    ):
        return stage_by_id[cast(int, manual_stage_id)], True
    if st.session_state.get(COCKPIT_STAGE_VIEW_MODE_KEY) == COCKPIT_STAGE_VIEW_MANUAL:
        _set_cockpit_follow_live(_cockpit_launch_key(active_run))
    return auto_stage, False


def _cockpit_stage_card_button_key(active_run: Mapping[str, Any], stage_id: int) -> str:
    digest = hashlib.sha1(_cockpit_launch_key(active_run).encode("utf-8")).hexdigest()[:12]
    return f"cockpit-stage-card-{int(stage_id)}-{digest}"


def _cockpit_stage_card_label(stage: Any) -> str:
    stage_id = int(stage.stage_id)
    subtitle = str(getattr(stage, "subtitle", ""))
    return f"`{stage_display_code(stage_id)}`\n\n**{stage.title}**\n\n{subtitle}"


def _cockpit_stage_card_style(stage: Any, *, selected: bool, key: str) -> str:
    raw_status = str(getattr(stage, "status", "idle")).strip().lower()
    status_class = "".join(ch for ch in raw_status if ch.isalnum() or ch in {"-", "_"}) or "idle"
    status_label = status_class.replace("_", " ").replace("-", " ").upper()
    progress_pct = max(0, min(100, int(round(float(getattr(stage, "progress", 0.0)) * 100.0))))
    status_styles = {
        "running": {
            "border": "var(--mcvd-accent)",
            "shadow": "0 0 0 1px var(--mcvd-accent-soft) inset",
            "state_color": "var(--mcvd-accent)",
            "state_bg": "rgba(76, 180, 214, 0.08)",
            "progress": "linear-gradient(90deg, var(--mcvd-accent), var(--mcvd-accent-warm))",
        },
        "finalizing": {
            "border": "rgba(255, 197, 92, 0.5)",
            "shadow": "0 0 0 1px rgba(255, 197, 92, 0.18) inset",
            "state_color": "rgb(255, 197, 92)",
            "state_bg": "rgba(255, 197, 92, 0.08)",
            "progress": "linear-gradient(90deg, rgb(255, 197, 92), var(--mcvd-accent-warm))",
        },
        "completed": {
            "border": "rgba(242, 153, 111, 0.42)",
            "shadow": "0 0 0 1px rgba(242, 153, 111, 0.12) inset",
            "state_color": "var(--mcvd-accent-warm)",
            "state_bg": "rgba(242, 153, 111, 0.08)",
            "progress": "linear-gradient(90deg, var(--mcvd-accent-warm), var(--mcvd-accent))",
        },
        "incomplete": {
            "border": "rgba(255, 197, 92, 0.5)",
            "shadow": "0 0 0 1px rgba(255, 197, 92, 0.18) inset",
            "state_color": "rgb(255, 197, 92)",
            "state_bg": "rgba(255, 197, 92, 0.08)",
            "progress": "linear-gradient(90deg, rgb(255, 197, 92), var(--mcvd-accent-warm))",
        },
    }
    style = status_styles.get(
        status_class,
        {
            "border": "var(--mcvd-border)",
            "shadow": "0 0 0 0 transparent",
            "state_color": "var(--mcvd-muted)",
            "state_bg": "rgba(255, 255, 255, 0.025)",
            "progress": "linear-gradient(90deg, var(--mcvd-accent), var(--mcvd-accent-warm))",
        },
    )
    border = "rgba(76, 180, 214, 0.48)" if selected else style["border"]
    shadow = "0 0 0 1px rgba(76, 180, 214, 0.14) inset" if selected else style["shadow"]
    opacity = "0.84" if status_class in {"queued", "pending", "idle"} else "1"
    return (
        "<style>"
        f'[class*="st-key-{escape(key, quote=True)}"] {{'
        f"--mcvd-stage-progress: {progress_pct}%;"
        f"--mcvd-stage-card-border: {border};"
        f"--mcvd-stage-card-shadow: {shadow};"
        f"--mcvd-stage-card-opacity: {opacity};"
        f"--mcvd-stage-state-color: {style['state_color']};"
        f"--mcvd-stage-state-bg: {style['state_bg']};"
        f"--mcvd-stage-progress-fill: {style['progress']};"
        f'--mcvd-stage-state-label: "{escape(status_label, quote=True)}";'
        f'--mcvd-stage-progress-label: "{progress_pct}%";'
        "}"
        f'[class*="st-key-{escape(key, quote=True)}"] .stButton > button,'
        f'[class*="st-key-{escape(key, quote=True)}"] div[data-testid="stButton"] > button {{'
        f'{"transform: translateY(-1px);" if status_class == "running" or selected else ""}'
        "}"
        "</style>"
    )


def _cockpit_overall_summary_html(
    active_run: Mapping[str, Any],
    stage_models: Sequence[Any],
    *,
    running: bool,
    session_stopped: bool = False,
) -> str:
    summary = run_progress_summary(stage_models, running=running, session_stopped=session_stopped)
    status_class = "".join(ch for ch in summary.status if ch.isalnum() or ch in {"-", "_"}) or "idle"
    status_label = status_class.replace("_", " ").replace("-", " ").title()
    progress_pct = max(0, min(100, int(round(summary.progress * 100.0))))
    run_label = _active_run_text(active_run, "label", "Dashboard run")
    focus_label = (
        stage_display_code(int(summary.focus_stage_id))
        if summary.focus_stage_id is not None
        else "None"
    )
    fact_rows = (
        ("Complete", f"{summary.completed_stages}/{summary.total_stages}", "stages"),
        ("Active", str(summary.running_stages), "running"),
        ("Waiting", str(summary.waiting_stages), "queued/pending"),
        ("Focus", focus_label, "stage view"),
    )
    facts_html = "".join(
        (
            '<span class="mcvd-cockpit-summary-fact">'
            f"<small>{escape(label)}</small>"
            f"<strong>{escape(value)}</strong>"
            f"<em>{escape(caption)}</em>"
            "</span>"
        )
        for label, value, caption in fact_rows
    )
    stage_rows = []
    for stage in stage_models:
        stage_id = int(getattr(stage, "stage_id", 0) or 0)
        stage_status = str(getattr(stage, "status", "idle")).strip().lower() or "idle"
        stage_status_class = "".join(ch for ch in stage_status if ch.isalnum() or ch in {"-", "_"}) or "idle"
        stage_status_label = stage_status_class.replace("_", " ").replace("-", " ").title()
        stage_progress = max(0, min(100, int(round(float(getattr(stage, "progress", 0.0) or 0.0) * 100.0))))
        stage_title = str(getattr(stage, "title", "Stage")).strip() or "Stage"
        stage_subtitle = str(getattr(stage, "subtitle", "")).strip()
        stage_rows.append(
            (
                f'<article class="mcvd-cockpit-stage-progress-row is-{escape(stage_status_class, quote=True)}">'
                '<div class="mcvd-stage-progress-label">'
                f"<strong>{escape(stage_display_code(stage_id))} {escape(stage_title)}</strong>"
                f"<small>{escape(stage_subtitle or stage_status_label)}</small>"
                "</div>"
                '<div class="mcvd-stage-progress-track" role="meter" '
                f'aria-label="{escape(stage_display_code(stage_id), quote=True)} {escape(stage_title, quote=True)} progress" '
                f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{stage_progress}">'
                f'<span style="width:{stage_progress}%"></span>'
                "</div>"
                '<div class="mcvd-stage-progress-state">'
                f"<span>{escape(stage_status_label)}</span>"
                f"<strong>{stage_progress}%</strong>"
                "</div>"
                "</article>"
            )
        )
    stage_rows_html = "".join(stage_rows)
    return (
        f'<section class="mcvd-cockpit-summary is-{escape(status_class, quote=True)}" '
        f'aria-label="Overall run progress: {progress_pct}% {escape(status_label, quote=True)}">'
        '<div class="mcvd-cockpit-summary-main">'
        '<div class="mcvd-cockpit-summary-heading">'
        '<span class="mcvd-cockpit-status-dot" aria-hidden="true"></span>'
        '<div>'
        '<small>Overall status</small>'
        f"<strong>{escape(status_label)}</strong>"
        "</div>"
        "</div>"
        f"<p>{escape(summary.detail)}</p>"
        f"<span>{escape(run_label)}</span>"
        "</div>"
        '<div class="mcvd-cockpit-summary-progress">'
        '<div class="mcvd-cockpit-summary-progress-top">'
        "<span>Overall progress</span>"
        f"<strong>{progress_pct}%</strong>"
        "</div>"
        '<div class="mcvd-overall-meter" role="meter" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{progress_pct}">'
        f'<span style="width:{progress_pct}%"></span>'
        "</div>"
        "</div>"
        f'<div class="mcvd-cockpit-summary-facts">{facts_html}</div>'
        '<div class="mcvd-cockpit-stage-progress-list" aria-label="Selected stage progress">'
        f"{stage_rows_html}"
        "</div>"
        "</section>"
    )


def _render_cockpit_stage_selector(active_run: Mapping[str, Any], stage_models: Sequence[Any]) -> tuple[Any | None, bool]:
    launch_key = _sync_cockpit_stage_selection(active_run)
    selected_stage, manual = _resolve_cockpit_stage_selection(active_run, stage_models)
    selected_stage_id = int(selected_stage.stage_id) if selected_stage is not None else None

    if len(stage_models) > 1:
        info_col, action_col = st.columns([0.72, 0.28], gap="medium")
        with info_col:
            if manual and selected_stage is not None:
                st.caption(
                    f"Manual stage view: {stage_display_code(int(selected_stage.stage_id))} {selected_stage.title}"
                )
            else:
                st.caption("Following the most recently updated active stage.")
        with action_col:
            follow_clicked = st.button(
                "Follow live",
                key=_cockpit_widget_key(active_run, "follow_live"),
                disabled=not manual,
                width="stretch",
                help="Return the cockpit flowchart to the latest active stage.",
                on_click=_set_cockpit_follow_live,
                args=(launch_key,),
            )
            if follow_clicked:
                _set_cockpit_follow_live(launch_key)

    column_count = min(max(len(stage_models), 1), 4)
    stage_columns = st.columns(column_count, gap="medium")
    for index, stage in enumerate(stage_models):
        stage_id = int(stage.stage_id)
        is_selected = selected_stage_id == stage_id
        with stage_columns[index % column_count]:
            button_key = _cockpit_stage_card_button_key(active_run, stage_id)
            st.markdown(_cockpit_stage_card_style(stage, selected=is_selected, key=button_key), unsafe_allow_html=True)
            if st.button(
                _cockpit_stage_card_label(stage),
                key=button_key,
                width="stretch",
                type="secondary",
                help=f"Show the {stage_display_code(stage_id)} sub-stage flowchart.",
            ):
                _set_cockpit_manual_stage(launch_key, stage_id)

    return _resolve_cockpit_stage_selection(active_run, stage_models)


def _active_tasks_for_stage(
    progress: ProgressState,
    selected_stage: Any | None,
    *,
    running: bool,
    limit: int = 10,
) -> list[Any]:
    if not running:
        return []
    if selected_stage is None:
        return active_tasks(progress, limit=limit)
    selected_task_ids = {str(getattr(task, "key_id", "")) for task in getattr(selected_stage, "tasks", ())}
    if not selected_task_ids:
        return []
    tasks = [
        task
        for task in progress.tasks.values()
        if str(getattr(task, "key_id", "")) in selected_task_ids
        and getattr(task, "status", "") == "running"
        and getattr(task, "kind", None) != "worker"
        and (int(getattr(task, "completed", 0) or 0) > 0 or int(getattr(task, "total", 0) or 0) == 0)
    ]
    tasks.sort(key=lambda item: float(getattr(item, "updated_at", 0.0) or 0.0), reverse=True)
    return tasks[:limit]


_TASK_STATUS_LABELS = {
    "running": "Running",
    "incomplete": "Incomplete",
    "queued": "Queued",
    "pending": "Pending",
    "idle": "Idle",
    "completed": "Complete",
}


def _task_display_status(task: Any, *, running: bool) -> str:
    status = str(getattr(task, "status", "queued") or "queued").strip().lower()
    if not running and status == "running":
        return "incomplete"
    return status


def _task_status_class(status: str) -> str:
    normalized = "".join(ch for ch in status.lower() if ch.isalnum() or ch == "-")
    return normalized or "task"


def _task_breakdown_summary(tasks: Sequence[Any], *, running: bool) -> str:
    counts: dict[str, int] = {}
    for task in tasks:
        status = _task_display_status(task, running=running)
        counts[status] = counts.get(status, 0) + 1
    ordered = ("running", "incomplete", "queued", "pending", "idle", "completed")
    fragments = [
        f"{counts[status]} {_TASK_STATUS_LABELS.get(status, status.title()).lower()}"
        for status in ordered
        if counts.get(status)
    ]
    return "Task status: " + " | ".join(fragments) if fragments else "No task status available."


def _task_card_html(task: Any, *, status: str) -> str:
    pct = int(round(float(getattr(task, "progress", 0.0) or 0.0) * 100.0))
    pct = max(0, min(100, pct))
    completed = int(getattr(task, "completed", 0) or 0)
    total = int(getattr(task, "total", 0) or 0)
    total_text = str(total) if total else "open"
    kind_text = str(getattr(task, "kind", None) or "task")
    task_details = _task_context_details(task)
    detail_html = "".join(f"<small>{escape(detail)}</small>" for detail in task_details[:4])
    status_label = _TASK_STATUS_LABELS.get(status, status.title())
    status_class = _task_status_class(status)
    return (
        f'<div class="mcvd-task-item is-{status_class}">'
        '<div class="mcvd-task-title">'
        f"<strong>{escape(str(getattr(task, 'label', '') or 'Task'))}</strong>"
        f'<span class="mcvd-task-state">{escape(status_label)}</span>'
        "</div>"
        f"<small>{escape(kind_text)} &middot; {completed}/{escape(total_text)}</small>"
        f"{detail_html}"
        f'<div class="mcvd-stage-meter"><span style="width:{pct}%"></span></div>'
        "</div>"
    )


def _render_cockpit(active_run: dict[str, Any], *, progress: ProgressState | None = None, running: bool | None = None) -> None:
    progress = progress or _progress_state_for_run(active_run)
    running = _active_run_is_live(active_run) if running is None else bool(running)
    stage_models = stage_statuses(progress, active_run.get("stage_ids", ()), running=running)

    st.markdown('<span id="mcvd-run-monitor"></span>', unsafe_allow_html=True)
    st.markdown("### Run monitor")
    if not stage_models:
        st.info("Progress stream has started, but no task events have been emitted yet.")
        return
    st.markdown(
        _cockpit_overall_summary_html(
            active_run,
            stage_models,
            running=running,
            session_stopped=getattr(progress, "stopped_at", None) is not None,
        ),
        unsafe_allow_html=True,
    )
    selected_stage, manual_stage_view = _render_cockpit_stage_selector(active_run, stage_models)

    left, right = st.columns([1.4, 0.9], gap="large")
    with left:
        if selected_stage is not None:
            selected_prefix = "Selected stage" if manual_stage_view else "Current stage"
            st.markdown(
                f"#### {selected_prefix}: {stage_display_code(int(selected_stage.stage_id))} {selected_stage.title}"
            )
            st.markdown(flowchart_html(selected_stage), unsafe_allow_html=True)
        active = _active_tasks_for_stage(progress, selected_stage, running=running, limit=10)
        active_heading = "Active tasks"
        if selected_stage is not None:
            active_heading = f"Active tasks for {stage_display_code(int(selected_stage.stage_id))}"
        with st.expander(active_heading, expanded=0 < len(active) <= 3):
            st.markdown(f"#### {active_heading}")
            if active:
                task_html = []
                for task in active:
                    task_html.append(_task_card_html(task, status="running"))
                st.markdown(f'<div class="mcvd-task-list">{"".join(task_html)}</div>', unsafe_allow_html=True)
            else:
                st.caption("No active subtasks for this stage right now.")
        if selected_stage is not None:
            breakdown_tasks = stage_task_breakdown(selected_stage, limit=32)
            breakdown_heading = f"Task breakdown for {stage_display_code(int(selected_stage.stage_id))}"
            with st.expander(breakdown_heading, expanded=0 < len(breakdown_tasks) <= 6):
                st.markdown(f"#### {breakdown_heading}")
                if breakdown_tasks:
                    st.caption(_task_breakdown_summary(breakdown_tasks, running=running))
                    breakdown_html = [
                        _task_card_html(task, status=_task_display_status(task, running=running))
                        for task in breakdown_tasks
                    ]
                    st.markdown(
                        f'<div class="mcvd-task-list">{"".join(breakdown_html)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("No task events have been emitted for this stage yet.")

    with right:
        st.markdown("#### Run status")
        telemetry_cards = []
        telemetry_cards.append(
            (
                f'<div class="mcvd-telemetry-card{" is-live" if running else ""}">'
                f"<strong>{escape(progress.status_mode or 'Idle')}</strong>"
                f"<small>Current mode</small>"
                "</div>"
            )
        )
        telemetry_cards.append(
            (
                f'<div class="mcvd-telemetry-card{" is-live" if running else ""}">'
                f"<strong>{escape(progress.status_sweep or 'Awaiting sweep')}</strong>"
                f"<small>Current sweep</small>"
                "</div>"
            )
        )
        telemetry_cards.append(
            (
                '<div class="mcvd-telemetry-card">'
                f"<strong>{progress.event_count}</strong>"
                f"<small>Structured progress events</small>"
                "</div>"
            )
        )
        last_event_timestamp: float | None = None
        if progress.last_timestamp:
            last_event_timestamp = _positive_finite_timestamp(progress.last_timestamp)
        last_event = (
            format_duration(max(0.0, time.time() - last_event_timestamp)) if last_event_timestamp else "—"
        )
        last_event_timer_id = (
            _live_duration_timer_id(
                f"last-event-{active_run.get('launch_id', active_run.get('pid', 'run'))}"
            )
            if running and last_event_timestamp
            else None
        )
        last_event_id_attr = f' id="{escape(last_event_timer_id, quote=True)}"' if last_event_timer_id else ""
        telemetry_cards.append(
            (
                '<div class="mcvd-telemetry-card">'
                f"<strong{last_event_id_attr}>{escape(last_event)}</strong>"
                f"<small>Since last event</small>"
                "</div>"
            )
        )
        st.markdown(f'<div class="mcvd-telemetry-list">{"".join(telemetry_cards)}</div>', unsafe_allow_html=True)
        if last_event_timer_id and last_event_timestamp:
            _render_live_duration_tickers(((last_event_timer_id, last_event_timestamp),))

    worker_count = len(progress.workers or {})
    with st.expander("Workers", expanded=0 < worker_count <= 4):
        st.markdown("#### Workers")
        if progress.workers:
            st.markdown(_worker_grid_html(progress), unsafe_allow_html=True)
        else:
            st.caption("No worker labels available yet.")


def _render_live_telemetry_fast_section(active_run: dict[str, Any]) -> None:
    running = _active_run_is_live(active_run)
    _track_active_run_transition(active_run, running)
    started_at = _positive_finite_timestamp(active_run.get("started_at")) or time.time()
    elapsed = time.time() - started_at
    status_label = "Running" if running else "Inactive"
    run_label = _active_run_text(active_run, "label", "Dashboard run")
    run_pid = _active_run_text(active_run, "pid", "unknown")
    run_runner = _active_run_text(active_run, "runner", "launcher")
    log_name = _active_run_log_name(active_run)
    run_key = active_run.get("launch_id", active_run.get("pid", "run"))
    elapsed_timer_id = _live_duration_timer_id(f"telemetry-elapsed-{run_key}")
    st.markdown(
        _metric_grid_html_with_value_ids(
            [
                ("Status", status_label, run_label, None),
                ("PID", run_pid, run_runner, None),
                ("Elapsed", format_duration(elapsed), log_name, elapsed_timer_id if running else None),
                (
                    "Transcript session",
                    str(active_run.get("transcript_session_id") or "—"),
                    "Diagnostic bundle correlation key",
                    None,
                ),
            ]
        ),
        unsafe_allow_html=True,
    )
    if running:
        _render_live_duration_tickers(((elapsed_timer_id, started_at),))
    if running:
        st.caption(
            f"Fast telemetry refreshes every {LIVE_MONITOR_INTERVAL} while clock values update every second in the browser."
        )
    else:
        action_col, note_col = st.columns([0.34, 0.66], gap="large")
        with action_col:
            if st.button(
                "Reset telemetry",
                key="live_telemetry_reset",
                width="stretch",
                help="Clear the inactive dashboard telemetry snapshot. This does not delete logs or results.",
            ):
                _reset_live_telemetry_state(
                    notice=(
                        "Cleared the inactive live telemetry snapshot. "
                        "Logs and generated results were left untouched."
                    )
                )
        with note_col:
            st.caption(
                "This is the most recent dashboard-launched run. "
                "Reset it to clear the panel, or launch a new run to replace it."
            )
    progress = _progress_state_for_run(active_run)
    _render_cockpit(active_run, progress=progress, running=running)


def _render_live_telemetry_slow_section(active_run: dict[str, Any]) -> None:
    progress = _progress_state_for_run(active_run)
    st.caption(f"Slow telemetry refreshes every {SLOW_TELEMETRY_INTERVAL} for heavier log and output browsing.")
    _render_recent_outputs(active_run, progress=progress)
    log_tail = _live_log_tail(active_run)
    log_tail_needs_attention = _log_tail_needs_attention(log_tail)
    if log_tail_needs_attention:
        st.warning("The latest dashboard log contains error markers. Expand Log tail for details.", icon="⚠️")
    with st.expander("Log tail", expanded=log_tail_needs_attention):
        st.markdown("#### Log Tail")
        st.caption(f"Showing the latest {LIVE_LOG_LINES} lines from the dashboard log.")
        st.code(log_tail, language="text")


def _render_live_telemetry(active_run: dict[str, Any] | None) -> None:
    telemetry_run = cast(dict[str, Any] | None, st.session_state.get("active_run")) or active_run
    fast_run_every = _active_run_refresh_interval(telemetry_run, cadence=LIVE_MONITOR_INTERVAL)
    slow_run_every = _active_run_refresh_interval(telemetry_run, cadence=SLOW_TELEMETRY_INTERVAL)

    @st.fragment(run_every=fast_run_every)
    def _live_telemetry_fast_fragment() -> None:
        current_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
        if not current_run:
            st.info("No run has been launched from this dashboard session.")
            return
        _render_live_telemetry_fast_section(current_run)

    @st.fragment(run_every=slow_run_every)
    def _live_telemetry_slow_fragment() -> None:
        current_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
        if not current_run:
            return
        _render_live_telemetry_slow_section(current_run)

    st.markdown("### Live telemetry")
    live_notice = st.session_state.pop("_live_telemetry_notice", None)
    if isinstance(live_notice, str) and live_notice.strip():
        st.success(live_notice)
    _live_telemetry_fast_fragment()
    if telemetry_run:
        st.divider()
        _live_telemetry_slow_fragment()


def _render_advanced_controls(
    stage_ids: list[int],
    uses_pipeline_runner: bool,
    *,
    modes: Sequence[str],
    ablation: str,
    stage8_seed_worker_limit: int | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[int, tuple[str, ...]], ...], dict[str, Any]]:
    runner_tokens: list[str] = []
    run_final_tokens: list[str] = []
    stage_extra_map: dict[int, list[str]] = {}
    launch_overrides: dict[str, Any] = {}

    with _panel_section(
        "Advanced controls",
        "Structured overrides come from the argparse parsers when available. Raw passthrough fields remain available for flags that are not surfaced yet.",
    ):
        advanced_overrides_enabled = st.checkbox(
            "Allow launch-state override shortcuts",
            key="launch_advanced_control_overrides",
            help=(
                "When enabled, the shortcut controls below intentionally replace matching control-panel "
                "values before the final command is assembled."
            ),
        )
        if advanced_overrides_enabled:
            st.caption("Launch-state override shortcuts are resolved into the same launch state as the main form; duplicate raw CLI flags remain blocked.")
            override_col_a, override_col_b, override_col_c = st.columns(3)
            with override_col_a:
                isi_override = st.selectbox(
                    "ISI override",
                    options=("Control panel", "Force enabled", "Force disabled"),
                    key="launch_adv_enable_isi",
                    help="Override the main Enable ISI checkbox for the assembled launch command.",
                )
                if isi_override == "Force enabled":
                    launch_overrides["enable_isi"] = True
                elif isi_override == "Force disabled":
                    launch_overrides["enable_isi"] = False
            with override_col_b:
                noise_override = st.selectbox(
                    "Noise-cache override",
                    options=("Control panel", "Force enabled", "Force disabled"),
                    key="launch_adv_force_noise_resample",
                    help="Override whether the launch command forces zero-signal noise-cache regeneration.",
                )
                if noise_override == "Force enabled":
                    launch_overrides["force_noise_resample"] = True
                elif noise_override == "Force disabled":
                    launch_overrides["force_noise_resample"] = False
            with override_col_c:
                _clamp_session_int_state(
                    st.session_state,
                    "launch_adv_parallel_modes",
                    0,
                    minimum=0,
                    maximum=max(0, len(modes)),
                )
                parallel_override = int(
                    st.number_input(
                        "Parallel modes override",
                        min_value=0,
                        max_value=max(0, len(modes)),
                        key="launch_adv_parallel_modes",
                        step=1,
                        help="Use 0 to keep the control-panel value; use 1 or greater to override the final --parallel-modes value.",
                    )
                )
                if parallel_override > 0:
                    launch_overrides["parallel_modes"] = parallel_override
            if uses_pipeline_runner:
                ctrl_override = st.selectbox(
                    "CTRL concurrency override",
                    options=("Control panel", "Force enabled", "Force disabled"),
                    key="launch_adv_ablation_parallel",
                    disabled=ablation != "both",
                    help="Override whether CTRL-on and CTRL-off branches run concurrently. Available only when CTRL/reference mode is both.",
                )
                if ablation == "both":
                    if ctrl_override == "Force enabled":
                        launch_overrides["ablation_parallel"] = True
                    elif ctrl_override == "Force disabled":
                        launch_overrides["ablation_parallel"] = False

        master_parser = load_parser("master") if uses_pipeline_runner else None
        master_dests = {
            action.dest
            for action in getattr(master_parser, "_actions", [])
            if getattr(action, "option_strings", ())
        }
        if master_parser is not None:
            section_tokens, section_raw = render_parser_section(
                master_parser,
                title="Pipeline Runner Flags",
                key_prefix="advanced_master",
                exclude_dests=MASTER_ADVANCED_EXCLUDES,
                description=PARSER_REGISTRY["master"].description,
                category_groups=MASTER_ADVANCED_GROUPS,
                uncategorized_title="Other pipeline flags",
                uncategorized_description="Less common pipeline-runner flags that do not fit one of the named categories above.",
            )
            raw_tokens = _tokens_from_raw(
                section_raw,
                blocked_flags=RUNNER_RAW_BLOCKED_FLAGS,
                scope_label="Pipeline runner raw CLI",
            )
            _validate_parser_tokens(
                master_parser,
                (*section_tokens, *raw_tokens),
                scope_label="Pipeline runner advanced controls",
            )
            runner_tokens.extend(section_tokens)
            runner_tokens.extend(raw_tokens)

        core_parser = load_parser("core")
        if core_parser is not None:
            core_excludes = set(CORE_ADVANCED_EXCLUDES)
            if uses_pipeline_runner:
                core_excludes.update(master_dests)
            section_tokens, section_raw = render_parser_section(
                core_parser,
                title="Core child flags" if uses_pipeline_runner else "Core simulation flags",
                key_prefix="advanced_core",
                exclude_dests=core_excludes,
                description=(
                    "Flags applied to the core-stage child runs launched by the pipeline."
                    if uses_pipeline_runner
                    else PARSER_REGISTRY["core"].description
                ),
                category_groups=CORE_ADVANCED_GROUPS,
                uncategorized_title="Other core-stage flags",
                uncategorized_description="Less common child-run flags that were not assigned to a named category.",
            )
            raw_tokens = _tokens_from_raw(
                section_raw,
                blocked_flags=CORE_CHILD_RAW_BLOCKED_FLAGS,
                scope_label="Core child raw CLI" if uses_pipeline_runner else "Core simulation raw CLI",
            )
            _validate_parser_tokens(
                core_parser,
                (*section_tokens, *raw_tokens),
                scope_label="Core child advanced controls" if uses_pipeline_runner else "Core simulation advanced controls",
            )
            target = run_final_tokens if uses_pipeline_runner else runner_tokens
            target.extend(section_tokens)
            target.extend(raw_tokens)

        runner_raw = st.text_area(
            "Raw runner passthrough",
            key="launch_runner_raw",
            height=72,
            help="Flags appended directly to the top-level command shown below. Use this for master/core flags not exposed elsewhere.",
        )
        runner_raw_tokens = _tokens_from_raw(
            runner_raw,
            blocked_flags=RUNNER_RAW_BLOCKED_FLAGS,
            scope_label="Raw runner passthrough",
        )
        _validate_parser_tokens(
            master_parser if uses_pipeline_runner else core_parser,
            runner_raw_tokens,
            scope_label="Raw runner passthrough",
        )
        runner_tokens.extend(runner_raw_tokens)

        if uses_pipeline_runner:
            run_final_raw = st.text_area(
                "Raw core-stage passthrough",
                key="launch_run_final_raw",
                height=72,
                help="Flags appended to each core-stage child launched by the master pipeline.",
            )
            run_final_raw_tokens = _tokens_from_raw(
                run_final_raw,
                blocked_flags=CORE_CHILD_RAW_BLOCKED_FLAGS,
                scope_label="Raw core-stage passthrough",
            )
            _validate_parser_tokens(
                core_parser,
                run_final_raw_tokens,
                scope_label="Raw core-stage passthrough",
            )
            run_final_tokens.extend(run_final_raw_tokens)

        for stage_id in stage_ids:
            parser_key = STAGE_TO_LAUNCH_PASSTHROUGH_PARSER_KEY.get(stage_id)
            if parser_key is None:
                continue
            parser = load_parser(parser_key)
            if parser is None:
                continue
            section_tokens, section_raw = render_parser_section(
                parser,
                title=f"{_format_stage_label(stage_id)} Controls",
                key_prefix=f"advanced_stage_{stage_id}",
                exclude_dests=STAGE_ADVANCED_EXCLUDES | STAGE_SPECIFIC_ADVANCED_EXCLUDES.get(stage_id, set()),
                description=PARSER_REGISTRY[parser_key].description,
                show_raw_extra=stage_raw_cli_enabled(stage_id),
                raw_extra_label=f"{_format_stage_label(stage_id)} Expert Child CLI",
                raw_extra_help=_stage_raw_cli_help(stage_id),
            )
            stage_tokens = stage_extra_map.setdefault(stage_id, [])
            if section_raw:
                raw_tokens = tuple(parse_stage_extra_args(section_raw, stage_id))
            else:
                raw_tokens = ()
            _validate_parser_tokens(
                parser,
                (*section_tokens, *raw_tokens),
                scope_label=f"{_format_stage_label(stage_id)} advanced controls",
                numeric_bounds_overrides=(
                    {"seed_workers": (0.0, False, float(stage8_seed_worker_limit), False)}
                    if stage_id == 8 and stage8_seed_worker_limit is not None
                    else None
                ),
            )
            stage_tokens.extend(section_tokens)
            stage_tokens.extend(raw_tokens)

    stage_extra_args = tuple(
        (stage_id, tuple(tokens))
        for stage_id, tokens in sorted(stage_extra_map.items())
        if tokens
    )
    return tuple(runner_tokens), tuple(run_final_tokens), stage_extra_args, launch_overrides


def _build_launch_spec(snapshot: dict[str, Any]) -> tuple[LaunchSpec | None, str | None]:
    with _panel_section(
        "Simulation scope",
        "Choose which release stages and modulation branches to include in the assembled command.",
    ):
        modes = st.multiselect(
            "Modulation modes",
            options=list(ALL_MODES),
            key="selected_modes",
            help="Select which modulation families to include in the run. The dashboard will assemble the correct CLI `--modes` argument for you.",
        )
        st.caption("Stage 02B stays visible at all times. It is greyed out until Hybrid mode is selected.")
        selected_stage_ids = _render_stage_selector(snapshot["stages"], modes)
        _render_selected_stage_notices(selected_stage_ids)
        _render_stage_dossier(selected_stage_ids)

    cpu_profile = detect_cpu_profile()
    perf_options = performance_mode_options(cpu_profile)
    perf_option_map = {option.key: option for option in perf_options}
    perf_keys = list(perf_option_map)
    if st.session_state.get("performance_mode_ui") not in perf_keys:
        st.session_state["performance_mode_ui"] = "normal" if "normal" in perf_keys else perf_keys[0]

    parallel_mode_max = max(1, min(3, len(modes) if modes else 1))
    _clamp_launch_parallel_modes(parallel_mode_max)
    with _panel_section(
        "Execution profile",
        "Tune compute usage, runtime depth, and cache behaviour before the command is assembled.",
    ):
        st.markdown("#### Compute profile")
        cpu_col, perf_col = st.columns([1.1, 1.2], gap="large")
        with cpu_col:
            _format_cpu_summary(cpu_profile)
        with perf_col:
            performance_mode = cast(
                str,
                st.radio(
                    "Performance mode",
                    options=perf_keys,
                    format_func=lambda key: perf_option_map[key].label,
                    key="performance_mode_ui",
                    help="CPU-aware launcher profiles. Normal, High, and Maximum all resolve to explicit worker caps from the detected CPU profile.",
                ),
            )
            selected_perf = perf_option_map[performance_mode]
            st.markdown(
                (
                    '<div class="mcvd-note">'
                    f"<strong>{escape(selected_perf.description)}</strong> {escape(selected_perf.detail)}"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
            custom_workers: int | None = None
            if performance_mode == "custom":
                if st.session_state.get("launch_custom_workers") is None:
                    st.session_state["launch_custom_workers"] = recommended_workers(cpu_profile, "normal")
                _clamp_session_int_state(
                    st.session_state,
                    "launch_custom_workers",
                    recommended_workers(cpu_profile, "normal"),
                    minimum=1,
                    maximum=max(1, cpu_profile.available_threads),
                )
                custom_workers = int(
                    st.number_input(
                        "Custom worker count",
                        min_value=1,
                        max_value=max(1, cpu_profile.available_threads),
                        key="launch_custom_workers",
                        step=1,
                        help="Explicit worker cap passed to the selected runner.",
                    )
                )
            elif selected_perf.workers is not None:
                st.caption(f"Expected worker budget: {selected_perf.workers}")

        st.markdown("#### Runtime controls")
        a_col, b_col, c_col = st.columns(3)
        with a_col:
            ablation = st.radio(
                "CTRL / reference mode",
                options=("both", "on", "off"),
                horizontal=True,
                key="launch_ablation",
                help="Choose whether to run both CTRL branches, CTRL-on only, or CTRL-off only.",
            )
            if ablation == "both":
                ablation_parallel = st.checkbox(
                    "Run CTRL branches concurrently",
                    key="launch_ablation_parallel",
                    help="Adds `--ablation-parallel` so the pipeline launches CTRL-on and CTRL-off branches concurrently.",
                )
            else:
                ablation_parallel = False
                st.session_state["launch_ablation_parallel"] = False
                st.session_state["launch_share_ablation_workers"] = False
                st.session_state["launch_ablation_total_worker_budget"] = False
                st.checkbox(
                    "Run CTRL branches concurrently",
                    value=False,
                    key="launch_ablation_parallel_disabled",
                    disabled=True,
                    help="Available only when both CTRL branches are selected.",
                )
            if ablation == "both" and ablation_parallel:
                share_ablation_workers = st.checkbox(
                    "Share workers across CTRL branches",
                    key="launch_share_ablation_workers",
                    help=(
                        "Run CTRL-on and CTRL-off in one in-process worker pool instead of separate child pools. "
                        "The same workers may execute jobs from both branches over time."
                    ),
                )
                if share_ablation_workers:
                    ablation_total_worker_budget = False
                    _clear_total_worker_budget_when_sharing_ablation_workers()
                    st.checkbox(
                        "Treat max workers as total across CTRL branches",
                        value=True,
                        key="launch_ablation_total_worker_budget_shared",
                        disabled=True,
                        help=(
                            "Shared CTRL worker pools already use one total worker budget across both branches, "
                            "so no separate `--ablation-total-worker-budget` flag is needed."
                        ),
                    )
                    st.caption(
                        "Shared CTRL worker pool already uses one total worker budget across both branches, "
                        "so the dashboard will not add a separate `--ablation-total-worker-budget` flag."
                    )
                else:
                    ablation_total_worker_budget = st.checkbox(
                        "Treat max workers as total across CTRL branches",
                        key="launch_ablation_total_worker_budget",
                        help=(
                            "When CTRL-on and CTRL-off run concurrently in isolated pools, split the worker budget "
                            "across both branches instead of giving each branch the full cap."
                        ),
                    )
            else:
                share_ablation_workers = False
                st.session_state["launch_share_ablation_workers"] = False
                ablation_total_worker_budget = False
                st.session_state["launch_ablation_total_worker_budget"] = False
                st.checkbox(
                    "Share workers across CTRL branches",
                    value=bool(st.session_state.get("launch_share_ablation_workers", False)),
                    key="launch_share_ablation_workers_disabled",
                    disabled=True,
                    help="Available only when both CTRL branches are selected and launched concurrently.",
                )
                st.checkbox(
                    "Treat max workers as total across CTRL branches",
                    value=bool(st.session_state.get("launch_ablation_total_worker_budget", False)),
                    key="launch_ablation_total_worker_budget_disabled",
                    disabled=True,
                    help="Available only when both CTRL branches are selected and launched concurrently.",
                )
            _coerce_dashboard_launch_progress_state()
            progress = st.selectbox(
                "Progress display",
                options=DASHBOARD_PROGRESS_OPTIONS,
                key="launch_progress",
                help="Select how runtime progress is displayed.",
            )
            preset_supported = any(not is_core_stage(stage_id) for stage_id in selected_stage_ids) or ablation == "both"
            if preset_supported:
                preset_enabled = bool(st.session_state.get("launch_preset_enabled", False))
                preset = str(st.session_state.get("launch_preset", BUILT_IN_PRESET_OPTIONS[0]))
            else:
                preset_enabled = False
                preset = None
                st.session_state["launch_preset_enabled"] = False
        with b_col:
            num_seeds = st.slider(
                "Monte Carlo seeds per point",
                min_value=1,
                max_value=30,
                key="launch_num_seeds",
                disabled=bool(preset_enabled),
                help="More seeds reduce variance but increase runtime.",
            )
            sequence_length = st.slider(
                "Sequence length per seed",
                min_value=100,
                max_value=2000,
                key="launch_sequence_length",
                step=50,
                disabled=bool(preset_enabled),
                help="Number of simulated symbols used per seed.",
            )
            randomize_seed_base = st.checkbox(
                "Randomize seed base",
                key="launch_randomize_seed_base",
                help=(
                    "Use a generated Monte Carlo seed base for this launch so repeated runs do not reuse "
                    "the default deterministic seed sequence."
                ),
            )
            seed_base: int | None = None
            if randomize_seed_base:
                seed_base = _ensure_launch_seed_base()
                seed_note_col, seed_action_col = st.columns([0.68, 0.32], gap="small")
                with seed_note_col:
                    st.caption(f"Next launch seed base: `{seed_base}`")
                with seed_action_col:
                    if st.button(
                        "Regenerate",
                        key="launch_regenerate_seed_base",
                        width="stretch",
                        help="Generate a different seed base for the next assembled launch.",
                    ):
                        seed_base = _new_launch_seed_base()
                        st.session_state["launch_seed_base"] = seed_base
            else:
                st.caption("Using the deterministic default seed base.")
            if preset_enabled:
                st.caption("Built-in presets now control Monte Carlo seed depth and sequence length for the assembled command.")
            if parallel_mode_max > 1:
                parallel_modes = st.slider(
                    "Parallel modes",
                    min_value=1,
                    max_value=parallel_mode_max,
                    key="launch_parallel_modes",
                    help="How many modulation modes to run concurrently. Limited by how many modes are selected.",
                )
            else:
                parallel_modes = 1
                st.session_state["launch_parallel_modes"] = 1
                st.text_input(
                    "Parallel modes",
                    value="1",
                    key="launch_parallel_modes_disabled",
                    disabled=True,
                    help="Only one modulation mode is selected, so parallel mode execution is fixed at 1.",
                )
        with c_col:
            target_ci_raw = st.text_input(
                "Target CI half-width",
                key="launch_target_ci",
                help="Optional confidence-interval target for adaptive seed stopping. Leave blank to use the runner default.",
            )
            guard_factor_raw = st.text_input(
                "Guard factor override",
                key="launch_guard_factor",
                help=(
                    "Optional symbol-timing guard g. For diffusion timing, the base is the 95% proxy "
                    "3*r^2/D_eff and the simulator uses (1+g) times that base. Under binding-aware "
                    "policy, the base is the max of the diffusion proxy and binding_tau_factor/k_off. "
                    "Values must be finite and greater than -1; leave blank to keep the configured default."
                ),
            )

        policy_col, preset_panel_col = st.columns([1.05, 1.95], gap="large")
        with policy_col:
            st.markdown("##### CTRL worker policy")
            if ablation != "both":
                ctrl_policy_rows = [
                    ("Execution", f"CTRL {ablation}", "Single reference branch"),
                    ("Worker pools", "Single branch", "Branch-concurrency controls are inactive"),
                    ("Budget scope", "One branch", "Max workers applies to the selected branch"),
                ]
                ctrl_policy_note = "Choose `both` to expose branch-concurrency controls."
            elif not ablation_parallel:
                ctrl_policy_rows = [
                    ("Execution", "Sequential", "CTRL-on and CTRL-off run one after the other"),
                    ("Worker pools", "Isolated", "No simultaneous branch pools"),
                    ("Budget scope", "Per active branch", "Max workers applies to the branch currently running"),
                ]
                ctrl_policy_note = "Enable concurrent CTRL branches to choose shared or total-budget worker semantics."
            elif share_ablation_workers:
                ctrl_policy_rows = [
                    ("Execution", "Concurrent", "CTRL-on and CTRL-off run together"),
                    ("Worker pools", "Shared", "One in-process pool serves both branches"),
                    ("Budget scope", "Total", "The shared pool uses one total worker budget"),
                ]
                ctrl_policy_note = "The dashboard suppresses the redundant `--ablation-total-worker-budget` flag in this mode."
            elif ablation_total_worker_budget:
                ctrl_policy_rows = [
                    ("Execution", "Concurrent", "CTRL-on and CTRL-off run together"),
                    ("Worker pools", "Isolated", "Branches keep separate process pools"),
                    ("Budget scope", "Split total", "Max workers is split across both branches"),
                ]
                ctrl_policy_note = "Use this when branch isolation matters but total CPU pressure must stay bounded."
            else:
                ctrl_policy_rows = [
                    ("Execution", "Concurrent", "CTRL-on and CTRL-off run together"),
                    ("Worker pools", "Isolated", "Branches keep separate process pools"),
                    ("Budget scope", "Per branch", "Each branch may receive the full max-worker cap"),
                ]
                ctrl_policy_note = "This is the highest branch-level CPU pressure option."
            st.markdown(metric_grid_html(ctrl_policy_rows), unsafe_allow_html=True)
            st.caption(ctrl_policy_note)

        with preset_panel_col:
            st.markdown("##### Built-in preset")
            preset_control_col, preset_preview_col = st.columns([0.75, 1.45], gap="large")
            if preset_supported:
                with preset_control_col:
                    preset_enabled = st.checkbox(
                        "Enable built-in preset",
                        key="launch_preset_enabled",
                        help="Enable one of the built-in CLI presets. When enabled, the preset controls seed depth and other preset-owned defaults.",
                    )
                    if preset_enabled:
                        preset = st.selectbox(
                            "Built-in preset",
                            options=BUILT_IN_PRESET_OPTIONS,
                            key="launch_preset",
                            format_func=_builtin_preset_label,
                            help="Choose a built-in CLI preset: `verify` for fast checks, `ieee` for high-confidence defaults, or `production` for long runs.",
                        )
                    else:
                        preset = None
                        st.selectbox(
                            "Built-in preset",
                            options=BUILT_IN_PRESET_OPTIONS,
                            index=0,
                            key="launch_preset_disabled",
                            disabled=True,
                            format_func=_builtin_preset_label,
                            help="Enable the preset checkbox to choose a built-in preset.",
                        )
                with preset_preview_col:
                    _render_builtin_preset_preview(str(preset) if preset_enabled and preset is not None else None)
            else:
                preset_enabled = False
                preset = None
                with preset_control_col:
                    st.checkbox(
                        "Enable built-in preset",
                        value=False,
                        key="launch_preset_toggle_disabled",
                        disabled=True,
                        help="Built-in presets apply only when the pipeline runner is used (stage >4 or both ablation branches).",
                    )
                    st.selectbox(
                        "Built-in preset",
                        options=BUILT_IN_PRESET_OPTIONS,
                        index=0,
                        key="launch_preset_disabled",
                        disabled=True,
                        format_func=_builtin_preset_label,
                        help="Built-in presets apply only when the pipeline runner is used (stage >4 or both ablation branches).",
                    )
                with preset_preview_col:
                    _render_builtin_preset_preview(None)

        st.markdown("#### Cache and calibration")
        toggle_col_a, toggle_col_b, toggle_col_c = st.columns(3)
        with toggle_col_a:
            resume = st.checkbox(
                "Resume previous run",
                key="launch_resume",
                help="Skips points already present in CSV/cache outputs and continues from the last completed point.",
            )
            recalibrate = st.checkbox(
                "Recompute thresholds",
                key="launch_recalibrate",
                help="Ignores cached detector thresholds and recalculates them before launch.",
            )
        with toggle_col_b:
            freeze_calibration = st.checkbox(
                "Reuse baseline calibration",
                key="launch_freeze_calibration",
                help="Keeps the baseline calibration fixed while sweep parameters change.",
            )
            force_noise_resample = st.checkbox(
                "Recompute noise cache",
                key="launch_force_noise_resample",
                help="Regenerates zero-signal noise measurements even if cached results exist.",
            )
        with toggle_col_c:
            enable_isi = st.checkbox(
                "Enable ISI",
                key="launch_enable_isi",
                help="Applies to baseline SER/LoD runs. Stage-specific timing or guard sweeps still manage their own ISI behavior.",
            )

        uses_pipeline_runner_now = any(not is_core_stage(stage_id) for stage_id in selected_stage_ids) or ablation == "both"
        stage8_selected = 8 in selected_stage_ids
        stage9_selected = 9 in selected_stage_ids
        shared_pool_effective = uses_pipeline_runner_now and len(modes) > 1 and int(parallel_modes) > 1
        safe_stage8_worker_cap = _safe_worker_budget(cpu_profile, performance_mode, custom_workers)
        stage8_worker_limit = _stage8_worker_limit(
            cpu_profile,
            performance_mode,
            custom_workers,
            allow_oversubscription=bool(st.session_state.get("launch_worker_oversubscription", False)),
        )
        effective_point_workers: int | None = None

        st.markdown("#### Orchestration and stage-specific parallelism")
        orchestration_col_a, orchestration_col_b, orchestration_col_c = st.columns(3)
        with orchestration_col_a:
            if uses_pipeline_runner_now and enable_isi:
                isi_ablation = cast(
                    str,
                    st.selectbox(
                        "ISI branch mode",
                        options=("on", "both"),
                        key="launch_isi_ablation",
                        help="Choose whether pipeline stages run only the ISI-on branch or both ISI-on and ISI-off branches.",
                    ),
                )
                if isi_ablation == "both":
                    isi_parallel = st.checkbox(
                        "Parallelize ISI branches",
                        key="launch_isi_parallel",
                        help="Run the ISI-on and ISI-off branches concurrently when `ISI branch mode` is set to `both`.",
                    )
                else:
                    isi_parallel = False
                    _clear_isi_parallel_when_unavailable()
                    st.checkbox(
                        "Parallelize ISI branches",
                        value=False,
                        key="launch_isi_parallel_disabled",
                        disabled=True,
                        help="Available only when `ISI branch mode` is set to `both`.",
                    )
            else:
                isi_ablation = None
                isi_parallel = False
                _clear_isi_parallel_when_unavailable()
                st.selectbox(
                    "ISI branch mode",
                    options=("on", "both"),
                    index=0,
                    key="launch_isi_ablation_disabled",
                    disabled=True,
                    help="Available only for pipeline runs when `Enable ISI` is selected.",
                )
                st.checkbox(
                    "Parallelize ISI branches",
                    value=False,
                    key="launch_isi_parallel_unavailable",
                    disabled=True,
                    help="Available only for pipeline runs with `Enable ISI` turned on and `ISI branch mode` set to `both`.",
                )
        with orchestration_col_b:
            if uses_pipeline_runner_now and stage9_selected:
                recommended_ts_parallel = recommended_stage9_ts_parallel(
                    cpu_profile,
                    performance_mode,
                    custom_workers=custom_workers,
                )
                ts_parallel_auto = st.checkbox(
                    "Auto Stage 9 parallel jobs",
                    key="launch_ts_parallel_auto",
                    help=(
                        "Derive Stage 9 child-job concurrency from the selected Performance mode. "
                        "Switch this off to enter an exact --ts-parallel value."
                    ),
                )
                _clamp_session_int_state(
                    st.session_state,
                    "launch_ts_parallel",
                    recommended_ts_parallel,
                    minimum=1,
                    maximum=max(1, cpu_profile.available_threads),
                )
                if ts_parallel_auto:
                    ts_parallel = int(recommended_ts_parallel)
                    st.session_state["launch_ts_parallel"] = ts_parallel
                    st.number_input(
                        "Stage 9 parallel jobs",
                        min_value=1,
                        max_value=max(1, cpu_profile.available_threads),
                        value=ts_parallel,
                        step=1,
                        disabled=True,
                        help="Resolved automatically from the selected Performance mode.",
                    )
                    st.caption(f"Auto resolves to `{ts_parallel}` parallel Stage 9 child job(s).")
                else:
                    ts_parallel = int(
                        st.number_input(
                            "Stage 9 parallel jobs",
                            min_value=1,
                            max_value=max(1, cpu_profile.available_threads),
                            key="launch_ts_parallel",
                            step=1,
                            help="Parallelize Stage 9 Ts-sweep jobs across variants. Use `1` for sequential execution.",
                        )
                    )
            else:
                ts_parallel = 1
                st.session_state["launch_ts_parallel"] = 1
                st.number_input(
                    "Stage 9 parallel jobs",
                    min_value=1,
                    max_value=max(1, cpu_profile.available_threads),
                    value=1,
                    key="launch_ts_parallel_disabled",
                    step=1,
                    disabled=True,
                    help="Available only when Stage 9 Ts sweeps are selected.",
                )
            if uses_pipeline_runner_now and stage8_selected:
                hard_stage8_worker_cap = _worker_oversubscription_hard_cap(cpu_profile, safe_stage8_worker_cap)
                allow_stage8_oversubscription = st.checkbox(
                    "Allow Stage 8 worker oversubscription",
                    key="launch_worker_oversubscription",
                    help=(
                        "Let Stage 8 point/seed worker controls exceed the CPU-aware safe budget. "
                        "Use only for expert experiments where the workload is known to benefit from oversubscription."
                    ),
                )
                stage8_worker_limit = _stage8_worker_limit(
                    cpu_profile,
                    performance_mode,
                    custom_workers,
                    allow_oversubscription=bool(allow_stage8_oversubscription),
                )
                if allow_stage8_oversubscription:
                    st.warning(
                        (
                            f"Stage 8 worker controls may use up to {hard_stage8_worker_cap} workers. "
                            "Oversubscription can reduce throughput, increase memory pressure, and make long Monte Carlo/OECT sweeps less reproducible."
                        ),
                        icon="⚠️",
                    )
                else:
                    st.caption(f"Stage 8 worker controls are capped at the CPU-aware safe budget: {safe_stage8_worker_cap}.")
                _clamp_session_int_state(
                    st.session_state,
                    "launch_point_workers",
                    0,
                    minimum=0,
                    maximum=max(0, stage8_worker_limit),
                )
                point_workers = int(
                    st.number_input(
                        "Stage 8 point workers",
                        min_value=0,
                        max_value=max(0, stage8_worker_limit),
                        key="launch_point_workers",
                        step=1,
                        help=(
                            "Worker count for Stage 8 sensitivity points. "
                            "`0` uses the CPU-safe automatic budget shown above."
                        ),
                    )
                )
                effective_point_workers = _effective_stage8_point_workers(
                    point_workers,
                    safe_stage8_worker_cap,
                    stage8_selected=stage8_selected,
                    uses_pipeline_runner=uses_pipeline_runner_now,
                )
                if int(point_workers) == 0 and effective_point_workers is not None:
                    st.caption(f"`0` will launch Stage 8 with {effective_point_workers} point worker(s).")
            else:
                point_workers = None
                st.session_state["launch_point_workers"] = 0
                st.session_state["launch_worker_oversubscription"] = False
                st.number_input(
                    "Stage 8 point workers",
                    min_value=0,
                    max_value=max(0, cpu_profile.available_threads),
                    value=0,
                    key="launch_point_workers_disabled",
                    step=1,
                    disabled=True,
                    help="Available only when Stage 8 sensitivity sweeps are selected.",
                )
        with orchestration_col_c:
            if uses_pipeline_runner_now:
                shared_pool = st.checkbox(
                    "Use shared worker pool",
                    key="launch_shared_pool",
                    help="Run concurrent modes inside one shared process pool instead of dividing workers across separate child processes.",
                )
            else:
                shared_pool = False
                st.session_state["launch_shared_pool"] = False
                st.checkbox(
                    "Use shared worker pool",
                    value=False,
                    key="launch_shared_pool_disabled",
                    disabled=True,
                    help="Available only when the pipeline runner is active.",
                )
        if shared_pool:
            if shared_pool_effective:
                st.warning(
                    "Shared pool mode can saturate the full worker budget across concurrent modes. Expect heavier CPU and memory pressure, especially with Maximum workers or ISI-parallel runs.",
                    icon="⚠️",
                )
            else:
                st.info(
                    "Shared pool is enabled, but it only takes effect when the pipeline is running multiple modes concurrently.",
                    icon="ℹ️",
                )
        if share_ablation_workers:
            st.info(
                "CTRL-on and CTRL-off will reuse one in-process worker pool. The same workers may execute jobs from either branch over time, and the total worker budget is implicit in that shared pool.",
                icon="ℹ️",
            )
        elif ablation_total_worker_budget and ablation == "both" and ablation_parallel:
            st.info(
                "CTRL-on and CTRL-off will keep isolated pools, but `Max workers` will be split across both branches instead of duplicated.",
                icon="ℹ️",
            )

    config_preview_payload: dict[str, Any] | None = None
    with _panel_section(
        "Sweep and configuration",
        "Optional numeric overrides and YAML selection for the run you are about to launch.",
    ):
        st.markdown("#### Sweep overrides")
        advanced_col_a, advanced_col_b = st.columns(2)
        with advanced_col_a:
            nm_grid = st.text_input(
                "Nm grid override",
                key="launch_nm_grid",
                placeholder="200,500,1000,2000",
                help="Override the default molecule-count grid used by baseline SER sweeps.",
            )
            anchor_distance_raw = st.text_input(
                "Anchor distance (um)",
                key="launch_anchor_distance_um",
                placeholder="45",
                help=(
                    "Optional run-only geometry anchor. Updates pipeline.distance_um and the analysis "
                    "anchor-distance overrides in a temporary YAML file for this launch."
                ),
            )
            lod_seq_len_raw = st.text_input(
                "LoD search sequence length",
                key="launch_lod_seq_len",
                help="Optional symbol count used during the LoD search phase only.",
            )
        with advanced_col_b:
            distance_specs_raw = st.text_area(
                "Distance overrides",
                key="launch_distance_specs",
                placeholder="MoSK=25,35,45\nCSK=25,35,45\nHybrid=25,35,45",
                height=96,
                help="Optional per-mode distance grids in micrometres, one line per mode using `MODE=d1,d2,...`.",
            )
            lod_validate_seq_len_raw = st.text_input(
                "LoD validation sequence length",
                key="launch_lod_validate_seq_len",
                help="Optional symbol count used during the final LoD validation pass.",
            )

        st.markdown("#### Configuration source")
        config_mode = st.radio(
            "Configuration source",
            options=("Default", "Edited YAML", "Custom path"),
            horizontal=True,
            key="launch_config_mode",
            help="Choose whether to use the repository default config, edit an inline YAML override, or point to another config file.",
        )
        config_path: str | None = None
        if config_mode == "Edited YAML":
            config_text = st.text_area(
                "Editable configuration YAML",
                key="launch_config_text",
                height=320,
                help="Inline YAML override validated here and written to the dashboard cache before command preview/download.",
            )
            try:
                config_path, payload = _validate_and_write_config_override(
                    config_text,
                    allow_absorbing_binding_review=True,
                )
                st.caption(f"Override file written to `{repo_relative(Path(config_path))}`")
                config_preview_payload = payload
            except Exception as exc:
                return None, f"Invalid YAML configuration: {exc}"
        elif config_mode == "Custom path":
            custom_path = st.text_input(
                "Config path",
                key="launch_config_path",
                help="Absolute or repo-relative path to a YAML configuration file.",
            )
            config_path = custom_path.strip() or None
            if config_path:
                try:
                    path, payload = _load_custom_config_payload(
                        config_path,
                        allow_absorbing_binding_review=True,
                    )
                except Exception as exc:
                    return None, f"Invalid YAML configuration: {exc}"
                config_path = str(path)
                config_preview_payload = payload
        else:
            try:
                default_payload = _validate_config_payload(
                    snapshot["config"],
                    source="default configuration",
                    allow_absorbing_binding_review=True,
                )
            except Exception as exc:
                return None, f"Invalid default configuration: {exc}"
            config_preview_payload = default_payload

        policy_payload = config_preview_payload
        if policy_payload is None:
            try:
                policy_payload = _validate_config_payload(
                    load_default_config(),
                    source="default configuration",
                    allow_absorbing_binding_review=True,
                )
            except Exception as exc:
                return None, f"Invalid default configuration: {exc}"
        current_q_eff_policy = _resolved_q_eff_policy(policy_payload)
        st.markdown("#### Advanced model interpretation")
        q_eff_policy_choice = st.selectbox(
            "OECT q_eff_e interpretation",
            options=Q_EFF_POLICY_UI_OPTIONS,
            key="launch_q_eff_tortuosity_policy",
            help=(
                "Choose how per-binding OECT transduction q_eff_e is interpreted for this run. "
                "This affects signal-current magnitude, not transport diffusion."
            ),
        )
        selected_q_eff_policy = _q_eff_policy_override_from_label(q_eff_policy_choice)
        if selected_q_eff_policy is None:
            st.caption(
                f"Using YAML/default policy: {_q_eff_policy_label(current_q_eff_policy)}. "
                f"{Q_EFF_POLICY_DETAILS[current_q_eff_policy]}"
            )
        else:
            try:
                config_path, config_preview_payload = _materialize_q_eff_policy_override(
                    config_path,
                    policy_payload,
                    q_eff_policy_choice,
                )
            except Exception as exc:
                return None, f"Invalid q_eff_e policy override: {exc}"
            st.caption(Q_EFF_POLICY_DETAILS[selected_q_eff_policy])
            if config_path:
                st.caption(f"Run-only policy override file written to `{repo_relative(Path(config_path))}`")

        try:
            anchor_distance_um = _parse_optional_float(
                anchor_distance_raw,
                "Anchor distance",
                min_value=0.0,
                min_exclusive=True,
            )
        except ValueError as exc:
            return None, str(exc)
        if anchor_distance_um is not None:
            try:
                config_path, config_preview_payload = _materialize_anchor_distance_override(
                    config_path,
                    config_preview_payload if config_preview_payload is not None else policy_payload,
                    anchor_distance_um,
                )
            except Exception as exc:
                return None, f"Invalid anchor distance override: {exc}"
            if config_path:
                st.caption(f"Run-only anchor-distance override file written to `{repo_relative(Path(config_path))}`")

    try:
        stage_ids = selected_stage_ids
        uses_pipeline_runner = any(not is_core_stage(stage_id) for stage_id in stage_ids) or ablation == "both"
        runner_extra_args, run_final_extra_args, stage_extra_args, launch_overrides = _render_advanced_controls(
            stage_ids,
            uses_pipeline_runner,
            modes=tuple(str(mode) for mode in modes),
            ablation=str(ablation),
            stage8_seed_worker_limit=stage8_worker_limit if stage8_selected else None,
        )
        if "enable_isi" in launch_overrides:
            enable_isi = bool(launch_overrides["enable_isi"])
            if not enable_isi:
                isi_ablation = None
                isi_parallel = False
        if "force_noise_resample" in launch_overrides:
            force_noise_resample = bool(launch_overrides["force_noise_resample"])
        if "parallel_modes" in launch_overrides:
            parallel_modes = min(max(1, int(launch_overrides["parallel_modes"])), max(1, len(modes)))
        if "ablation_parallel" in launch_overrides and ablation == "both":
            ablation_parallel = bool(launch_overrides["ablation_parallel"])
            if not ablation_parallel:
                share_ablation_workers = False
                ablation_total_worker_budget = False
        if config_preview_payload is not None:
            _render_config_dossier(config_preview_payload,
                ctrl_mode=str(ablation),
                enable_isi=bool(enable_isi),
                preset=str(preset) if preset_enabled and preset is not None else None,
            )
        if performance_mode == "custom":
            resolved_max_workers = custom_workers
        else:
            resolved_max_workers = recommended_workers(cpu_profile, performance_mode)

        spec = LaunchSpec(
            stage_ids=tuple(stage_ids),
            modes=tuple(str(mode) for mode in modes),
            ablation=ablation,
            ablation_parallel=bool(ablation_parallel),
            share_ablation_workers=bool(share_ablation_workers),
            ablation_total_worker_budget=bool(ablation_total_worker_budget),
            progress=progress,
            preset=str(preset) if preset_enabled and preset is not None else None,
            resume=resume,
            recalibrate=recalibrate,
            freeze_calibration=freeze_calibration,
            enable_isi=enable_isi,
            isi_ablation=isi_ablation if uses_pipeline_runner and enable_isi else None,
            isi_parallel=bool(isi_parallel) if uses_pipeline_runner and isi_ablation == "both" else False,
            force_noise_resample=force_noise_resample,
            num_seeds=int(num_seeds),
            seed_base=seed_base,
            sequence_length=int(sequence_length),
            parallel_modes=int(parallel_modes),
            ts_parallel=int(ts_parallel),
            shared_pool=bool(shared_pool),
            point_workers=effective_point_workers,
            performance_mode=performance_mode,
            max_workers=resolved_max_workers,
            target_ci=_parse_optional_float(
                target_ci_raw,
                "Target CI half-width",
                min_value=0.0,
            ),
            guard_factor=_parse_optional_float(
                guard_factor_raw,
                "Guard factor override",
                min_value=-1.0,
                min_exclusive=True,
            ),
            nm_grid=nm_grid,
            distance_specs=tuple(
                line.strip() for line in distance_specs_raw.splitlines() if line.strip()
            ),
            lod_seq_len=_parse_optional_int(
                lod_seq_len_raw,
                "LoD search sequence length",
                min_value=1,
            ),
            lod_validate_seq_len=_parse_optional_int(
                lod_validate_seq_len_raw,
                "LoD validation sequence length",
                min_value=1,
            ),
            config_path=config_path,
            runner_extra_args=runner_extra_args,
            run_final_extra_args=run_final_extra_args,
            stage_extra_args=stage_extra_args,
        )
        build_command(spec)
    except ValueError as exc:
        return None, str(exc)
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Could not build launch configuration: {exc}"
    return spec, None


def _render_run_panel(spec: LaunchSpec | None, error_message: str | None) -> None:
    active_run = _current_active_run()
    telemetry_run = active_run if active_run is not None else cast(dict[str, Any] | None, st.session_state.get("active_run"))
    stop_run_enabled = _active_run_is_live(active_run)
    with _panel_section(
        "Launch plan",
        "Review the assembled command, then launch or stop the active background run from here.",
    ):
        if error_message:
            st.error(error_message)
        elif spec is None:
            st.warning("Select at least one stage and one modulation mode to assemble a runnable command.")
        else:
            command = build_command(spec)
            runner_name = "pipeline" if spec.uses_pipeline_runner() else "core"
            performance_label = {
                "extreme": "Maximum",
                "beast": "High",
                "normal": "Normal",
                "custom": "Custom",
            }.get(str(spec.performance_mode).lower(), str(spec.performance_mode).title())
            performance_detail = f"Worker cap {spec.max_workers}" if spec.max_workers is not None else "Manual override"
            ctrl_worker_metric = _ctrl_worker_summary(spec)
            st.markdown(
                metric_grid_html(
                    [
                        ("Runner", runner_name, route_reason(spec)),
                        ("Stages", ",".join(str(stage_id) for stage_id in spec.normalized_stage_ids()), "Canonical registry IDs"),
                        ("Modes", ", ".join(spec.normalized_modes()), "Simulation branches"),
                        ("Performance", performance_label, performance_detail),
                        ctrl_worker_metric,
                    ]
                ),
                unsafe_allow_html=True,
            )
            st.caption(route_reason(spec))
            st.code(format_command(command), language="bash")

            launch_col, stop_col, download_col = st.columns([1, 1, 1.4])
            with launch_col:
                if st.button("Launch run", width="stretch", type="primary"):
                    local_active_run = cast(dict[str, Any] | None, active_run)
                    if not _active_run_is_live(local_active_run):
                        persisted_active_run = _global_active_run()
                        if persisted_active_run is not None:
                            st.session_state["active_run"] = persisted_active_run
                            st.session_state["_active_run_restored"] = True
                            st.session_state["_dashboard_resume_restored"] = True
                            st.session_state["_live_telemetry_notice"] = (
                                "Attached to the existing live dashboard run instead of starting a duplicate."
                            )
                            st.rerun()
                    if _active_run_is_live(cast(dict[str, Any] | None, st.session_state.get("active_run"))):
                        st.warning("A dashboard-launched process is already active. Stop it before starting another run.")
                    else:
                        _launch_or_request_review(spec)
            with stop_col:
                if st.button(
                    "Stop run",
                    width="stretch",
                    disabled=not stop_run_enabled,
                    help="Available only while a dashboard-launched process is live. A confirmation dialog opens before any stop signal is sent.",
                ):
                    if stop_run_enabled and active_run is not None:
                        _request_stop_run_confirmation(active_run)
                    else:
                        st.info("No live dashboard-launched process is available to stop.")
                if not stop_run_enabled:
                    st.caption("Stop is available only while a dashboard-launched process is live.")
            with download_col:
                st.download_button(
                    "Download command",
                    data=(format_command(command) + "\n").encode("utf-8"),
                    file_name="mc_bridge_dashboard_command.txt",
                    width="stretch",
                )
        if telemetry_run or spec is not None:
            _render_live_telemetry(cast(dict[str, Any] | None, telemetry_run))


def _render_workbench(snapshot: dict[str, Any]) -> None:
    st.markdown("### Run setup")
    st.caption("Build a reproducible command from the stage registry and launch it in the background with log capture.")
    _render_workbench_actions()
    _render_workspace_notice()
    _render_recipe_bar("workbench")
    _consume_pending_ui_state_updates()
    spec, error_message = _build_launch_spec(snapshot)
    _clear_stale_launch_resume_confirmation(spec)
    _render_user_preset_bar("workbench", current_ui_state=_capture_ui_preset_state())
    if spec:
        with _panel_section(
            "Selected stages",
            "These are the canonical stage modules that will be included in the assembled run command.",
        ):
            st.markdown(stage_rail_html(snapshot["stages"], set(spec.normalized_stage_ids())), unsafe_allow_html=True)
    _render_run_panel(spec, error_message)
    with st.expander("Default YAML baseline", expanded=False):
        st.code(load_default_config_text(), language="yaml")


def _figure_bytes(fig) -> bytes:
    buffer = BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def _file_cache_signature(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return "missing"
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_file_manifest_metadata(
    source_path: Path | None,
    *,
    hash_limit: int | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source_path": repo_relative(source_path) if source_path is not None else None,
        "source_size_bytes": None,
        "source_mtime_ns": None,
        "source_sha256": None,
        "source_hash_status": "no_source",
        "source_hash_limit_bytes": PLOT_SOURCE_HASH_LIMIT_BYTES if hash_limit is None else int(hash_limit),
    }
    if source_path is None:
        return metadata

    limit = int(metadata["source_hash_limit_bytes"])
    try:
        stat_result = source_path.stat()
    except OSError as exc:
        metadata["source_hash_status"] = "stat_error"
        metadata["source_error"] = str(exc)
        return metadata

    size_bytes = int(stat_result.st_size)
    metadata["source_size_bytes"] = size_bytes
    metadata["source_mtime_ns"] = int(stat_result.st_mtime_ns)
    if size_bytes > limit:
        metadata["source_hash_status"] = "skipped_size_limit"
        return metadata

    try:
        metadata["source_sha256"] = _file_sha256(source_path)
    except OSError as exc:
        metadata["source_hash_status"] = "hash_error"
        metadata["source_error"] = str(exc)
    else:
        metadata["source_hash_status"] = "sha256"
    return metadata


def _json_download_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _zip_payload(files: Mapping[str, bytes]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    buffer.seek(0)
    return buffer.getvalue()


def _read_provenance_bundle_bytes(
    path: Path,
    *,
    max_bytes: int = DOWNLOAD_INLINE_LIMIT_BYTES,
) -> tuple[bytes | None, str | None]:
    safety_error = preview_safety_error(path)
    if safety_error:
        return None, safety_error
    bundle_paths = [
        candidate
        for candidate in related_artifact_paths(path)
        if candidate.exists() and candidate.suffix.lower() != ".lock" and not candidate.name.endswith(".lock")
    ]
    if path not in bundle_paths and path.exists():
        bundle_paths.insert(0, path)
    if not bundle_paths:
        return None, f"No downloadable files are available for `{repo_relative(path)}`."

    candidate_stats: list[tuple[Path, int]] = []
    total_size = 0
    for bundle_path in bundle_paths:
        item_error = preview_safety_error(bundle_path)
        if item_error:
            return None, item_error
        try:
            stat_result = bundle_path.stat()
        except OSError as exc:
            return None, f"Could not stat `{repo_relative(bundle_path)}` for provenance bundle: {exc}"
        if not bundle_path.is_file():
            return None, f"`{repo_relative(bundle_path)}` is not a downloadable file."
        size_bytes = int(stat_result.st_size)
        total_size += size_bytes
        if total_size > max_bytes:
            return (
                None,
                f"Provenance bundle for `{repo_relative(path)}` is {format_bytes(total_size)}, above the {format_bytes(max_bytes)} inline download limit.",
            )
        candidate_stats.append((bundle_path, size_bytes))

    files: dict[str, bytes] = {}
    manifest_files: list[dict[str, Any]] = []
    actual_total_size = 0
    for bundle_path, _stat_size_bytes in candidate_stats:
        try:
            data = bundle_path.read_bytes()
        except OSError as exc:
            return None, f"Could not read `{repo_relative(bundle_path)}` for provenance bundle: {exc}"
        actual_total_size += len(data)
        if actual_total_size > max_bytes:
            return (
                None,
                f"Provenance bundle for `{repo_relative(path)}` is above the {format_bytes(max_bytes)} inline download limit.",
            )
        archive_name = repo_relative(bundle_path)
        files[archive_name] = data
        manifest_files.append(
            {
                "path": archive_name,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    meta_path = path.with_suffix(path.suffix + ".meta.json")
    manifest = {
        "bundle_type": "mc_bridge_csv_provenance",
        "generated_at_unix_s": time.time(),
        "source_path": repo_relative(path),
        "metadata_sidecar_present": meta_path.exists(),
        "files": manifest_files,
    }
    files["manifest.json"] = _json_download_bytes(manifest)
    return _zip_payload(files), None


def _render_provenance_bundle_download_button(
    label: str,
    path: Path,
    *,
    file_name: str | None = None,
    key: str | None = None,
    width: str | int | None = None,
) -> None:
    payload, error = _read_provenance_bundle_bytes(path)
    if payload is None:
        st.caption(error or "This provenance bundle is unavailable for inline download.")
        return
    kwargs: dict[str, Any] = {
        "label": label,
        "data": payload,
        "file_name": file_name or f"{path.stem}_provenance.zip",
        "mime": "application/zip",
        "key": key,
    }
    if width is not None:
        kwargs["width"] = width
    st.download_button(**kwargs)


def _plot_bundle_bytes(fig, manifest: Mapping[str, Any], *, image_name: str) -> bytes:
    image_bytes = _figure_bytes(fig)
    manifest_name = image_name.rsplit(".", 1)[0] + ".manifest.json"
    return _zip_payload(
        {
            image_name: image_bytes,
            manifest_name: _json_download_bytes(manifest),
        }
    )


def _read_download_bytes(path: Path, *, max_bytes: int = DOWNLOAD_INLINE_LIMIT_BYTES) -> tuple[bytes | None, str | None]:
    safety_error = preview_safety_error(path)
    if safety_error:
        return None, safety_error
    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        return None, f"Could not read `{repo_relative(path)}` for download: {exc}"
    if size_bytes > max_bytes:
        return (
            None,
            f"`{repo_relative(path)}` is {format_bytes(size_bytes)}, above the {format_bytes(max_bytes)} inline download limit.",
        )
    try:
        return path.read_bytes(), None
    except OSError as exc:
        return None, f"Could not read `{repo_relative(path)}` for download: {exc}"


def _render_safe_download_button(
    label: str,
    path: Path,
    *,
    file_name: str | None = None,
    mime: str | None = None,
    key: str | None = None,
    width: str | int | None = None,
) -> None:
    payload, error = _read_download_bytes(path)
    if payload is None:
        st.caption(error or "This file is unavailable for inline download.")
        return
    kwargs: dict[str, Any] = {
        "label": label,
        "data": payload,
        "file_name": file_name or path.name,
        "mime": mime,
        "key": key,
    }
    if width is not None:
        kwargs["width"] = width
    st.download_button(**kwargs)


def _read_text_preview(
    path: Path,
    *,
    tail: bool = False,
    max_bytes: int = TEXT_PREVIEW_LIMIT_BYTES,
    max_chars: int = TEXT_PREVIEW_CHARS,
) -> tuple[str, str | None]:
    safety_error = preview_safety_error(path)
    if safety_error:
        return "", safety_error
    try:
        size_bytes = path.stat().st_size
        with path.open("rb") as handle:
            if tail and size_bytes > max_bytes:
                handle.seek(max(0, size_bytes - max_bytes))
            data = handle.read(max_bytes)
    except OSError as exc:
        return f"Could not read {repo_relative(path)}: {exc}", None
    text = data.decode("utf-8", errors="replace")
    if tail:
        preview = text[-max_chars:]
        truncated = size_bytes > max_bytes or len(text) > max_chars
        note = f"Showing the last {len(preview)} characters from {format_bytes(size_bytes)}." if truncated else None
    else:
        preview = text[:max_chars]
        truncated = size_bytes > max_bytes or len(text) > max_chars
        note = f"Showing the first {len(preview)} characters from {format_bytes(size_bytes)}." if truncated else None
    return preview, note


def _render_matplotlib_lab(
    df,
    *,
    x_axis: str,
    y_axis: str,
    color_axis: str | None,
    key_prefix: str,
    source_path: Path | None = None,
    row_policy: Mapping[str, Any] | None = None,
) -> None:
    numeric_columns = cast(list[str], list(df.select_dtypes(include="number").columns))
    if not numeric_columns:
        st.info("Matplotlib plotting requires at least one numeric column.")
        return

    row_control = build_matplotlib_row_control(len(df))
    if row_control.row_limit <= 0:
        st.info("The selected dataset has no rows to plot.")
        return

    group_candidates = ["None", *[col for col in df.columns if df[col].nunique(dropna=False) <= 16]]
    plot_type = cast(
        str,
        st.selectbox(
            "Matplotlib plot type",
            options=("line", "scatter", "bar", "histogram", "box"),
            index=0,
            key=f"{key_prefix}_mpl_type",
        ),
    )
    group_col = cast(
        str,
        st.selectbox(
            "Group / split column",
            options=group_candidates,
            index=group_candidates.index(color_axis) if color_axis in group_candidates else 0,
            format_func=axis_label,
            key=f"{key_prefix}_mpl_group",
        ),
    )
    if row_control.uses_slider:
        row_key = f"{key_prefix}_mpl_rows"
        _clamp_session_int_state(
            st.session_state,
            row_key,
            cast(int, row_control.value),
            minimum=cast(int, row_control.min_value),
            maximum=cast(int, row_control.max_value),
        )
        max_rows = st.slider(
            "Rows to plot",
            min_value=cast(int, row_control.min_value),
            max_value=cast(int, row_control.max_value),
            step=cast(int, row_control.step),
            key=row_key,
        )
    else:
        max_rows = row_control.row_limit
        st.caption("Matplotlib is plotting the only available row.")
    if len(df) > row_control.row_limit:
        st.caption(f"Matplotlib plotting is capped at the first {row_control.row_limit:,} rows.")
    frame = df.head(max_rows).copy()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))

    if plot_type in {"line", "scatter", "bar"}:
        if group_col != "None":
            grouped = list(frame.groupby(group_col, dropna=False))
        else:
            grouped = [("All", frame)]
        for label, group in grouped[:8]:
            ordered = group.sort_values(by=x_axis) if x_axis in group.columns else group
            if plot_type == "line":
                ax.plot(ordered[x_axis], ordered[y_axis], marker="o", linewidth=1.6, label=str(label))
            elif plot_type == "scatter":
                ax.scatter(ordered[x_axis], ordered[y_axis], s=32, alpha=0.82, label=str(label))
            else:
                ax.bar(ordered[x_axis].astype(str), ordered[y_axis], alpha=0.8, label=str(label))
        ax.set_xlabel(axis_label(x_axis))
        ax.set_ylabel(axis_label(y_axis))
    elif plot_type == "histogram":
        value_col = y_axis if y_axis in numeric_columns else numeric_columns[0]
        bins = st.slider(
            "Histogram bins",
            min_value=8,
            max_value=80,
            value=24,
            key=f"{key_prefix}_mpl_bins",
        )
        if group_col != "None":
            for label, group in list(frame.groupby(group_col, dropna=False))[:6]:
                ax.hist(group[value_col].dropna(), bins=bins, alpha=0.45, label=str(label))
        else:
            ax.hist(frame[value_col].dropna(), bins=bins, color="#176b93", alpha=0.8)
        ax.set_xlabel(axis_label(value_col))
        ax.set_ylabel("Count")
    else:
        value_col = y_axis if y_axis in numeric_columns else numeric_columns[0]
        if group_col != "None":
            groups = [group[value_col].dropna() for _, group in list(frame.groupby(group_col, dropna=False))[:8]]
            labels = [str(label) for label, _ in list(frame.groupby(group_col, dropna=False))[:8]]
            ax.boxplot(groups, labels=labels, patch_artist=True)
            ax.set_xlabel(axis_label(group_col))
        else:
            ax.boxplot(frame[value_col].dropna(), patch_artist=True)
        ax.set_ylabel(axis_label(value_col))

    ax.set_title(f"{plot_type.title()} view")
    ax.grid(alpha=0.22, linewidth=0.6)
    if plot_type in {"line", "scatter", "bar", "histogram"} and group_col != "None":
        ax.legend(loc="best", fontsize=8)
    st.pyplot(fig, width="stretch")
    image_name = f"{key_prefix}_{plot_type}.png"
    source_metadata = _source_file_manifest_metadata(source_path)
    plot_manifest = {
        "bundle_type": "mc_bridge_matplotlib_plot",
        "generated_at_unix_s": time.time(),
        **source_metadata,
        "plot_type": plot_type,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "group_column": None if group_col == "None" else group_col,
        "frame_rows_available": int(len(df)),
        "frame_rows_plotted": int(len(frame)),
        "columns": [str(column) for column in df.columns],
        "row_policy": dict(row_policy or {}),
    }
    st.download_button(
        "Download matplotlib plot bundle",
        data=_plot_bundle_bytes(fig, plot_manifest, image_name=image_name),
        file_name=f"{key_prefix}_{plot_type}_plot_bundle.zip",
        mime="application/zip",
        key=f"{key_prefix}_mpl_download",
        width="stretch",
    )
    plt.close(fig)


def _render_workspace_preview(record: dict[str, Any]) -> None:
    path = Path(record["path"])
    maintenance_block_reason = _workspace_maintenance_block_reason()
    maintenance_locked = maintenance_block_reason is not None
    metrics = [
        ("Category", str(record["category_label"]), record["relative_path"]),
        ("Stage", str(record["stage_title"]), str(record["parent"])),
        ("Updated", str(record["modified_label"]), record["description"]),
    ]
    extra_detail = f"{record['file_count']} files" if record.get("is_dir") else str(record["size_label"])
    metrics.append(("Contents" if record.get("is_dir") else "Size", extra_detail, path.suffix.lower() or "directory"))
    st.markdown(metric_grid_html(metrics), unsafe_allow_html=True)
    st.markdown(f"**Description:** {record['description']}")

    if not record.get("is_dir") and path.exists():
        _render_safe_download_button(
            "Download selected artefact",
            path,
            file_name=path.name,
            width="stretch",
        )
        if path.suffix.lower() == ".csv":
            _render_provenance_bundle_download_button(
                "Download provenance bundle",
                path,
                file_name=f"{path.stem}_provenance.zip",
                key=f"workspace_provenance_{hashlib.sha1(str(path).encode('utf-8')).hexdigest()[:12]}",
                width="stretch",
            )

    delete_key = hashlib.sha1(record["relative_path"].encode("utf-8")).hexdigest()[:12]
    include_related = bool(path.suffix.lower() == ".csv")
    if maintenance_locked:
        st.info(f"Artefact maintenance is disabled. {maintenance_block_reason}")
    button_col_a, button_col_b = st.columns(2)
    with button_col_a:
        if st.button(
            "Delete selected artefact",
            key=f"workspace_delete_{delete_key}",
            width="stretch",
            disabled=maintenance_locked,
        ):
            related_preview = (
                [repo_relative(target) for target in related_artifact_paths(path)]
                if include_related
                else [record["relative_path"]]
            )
            suffix = " including CSV sidecars" if include_related else ""
            _request_maintenance_confirmation(
                action="delete_paths",
                title="Delete selected artefact",
                summary=f"Delete `{record['relative_path']}`{suffix}.",
                preview_paths=related_preview,
                paths=[str(path)],
                include_related=include_related,
            )
    with button_col_b:
        if st.button(
            "Quarantine selected artefact",
            key=f"workspace_quarantine_{delete_key}",
            width="stretch",
            disabled=maintenance_locked,
        ):
            related_preview = (
                [repo_relative(target) for target in related_artifact_paths(path)]
                if include_related
                else [record["relative_path"]]
            )
            _request_maintenance_confirmation(
                action="quarantine_paths",
                title="Quarantine selected artefact",
                summary=f"Move `{record['relative_path']}` into `results/quarantine` for later inspection.",
                preview_paths=related_preview,
                paths=[str(path)],
                include_related=include_related,
                reason="manual_quarantine_from_workspace",
            )

    preview_tab, details_tab = st.tabs(["Preview", "Details"])
    with preview_tab:
        safety_error = preview_safety_error(path)
        if safety_error:
            st.warning(safety_error)
        elif record.get("is_dir"):
            try:
                children = sorted(path.iterdir(), key=lambda item: item.name.lower())[:80] if path.exists() else []
            except OSError as exc:
                st.info(f"Directory preview is unavailable: {exc}")
                children = []
            child_rows = []
            for child in children:
                try:
                    child_stat = child.stat()
                except OSError:
                    continue
                child_rows.append(
                    {
                        "Name": child.name,
                        "Type": "Directory" if child.is_dir() else "File",
                        "Updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(child_stat.st_mtime)),
                    }
                )
            if child_rows:
                st.dataframe(child_rows, width="stretch", hide_index=True)
            else:
                st.caption("Directory is empty.")
        elif path.suffix.lower() == ".csv":
            preview = dataset_preview_cache(str(path), _file_cache_signature(path))
            _render_artifact_health(cast(dict[str, Any], preview["health"]))
            df = cast(Any, preview["df"])
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.dataframe(df.head(200), width="stretch")
            else:
                st.info("No preview rows are available for this CSV.")
        elif path.suffix.lower() == ".json" and record["category"] in {"cache", "dashboard"}:
            try:
                json_size = path.stat().st_size
            except OSError:
                json_size = TEXT_PREVIEW_LIMIT_BYTES + 1
            if json_size <= TEXT_PREVIEW_LIMIT_BYTES:
                preview = json_preview_cache(str(path), "cache")
                _render_artifact_health(cast(dict[str, Any], preview["health"]))
                payload = preview.get("payload")
                if payload is not None:
                    st.code(yaml.safe_dump(payload, sort_keys=False), language="yaml")
                else:
                    preview_text, note = _read_text_preview(path)
                    if note:
                        st.caption(note)
                    st.code(preview_text, language="text")
            else:
                preview_text, note = _read_text_preview(path)
                st.caption(note or f"Showing a bounded preview from {format_bytes(json_size)}.")
                st.code(preview_text, language="text")
        elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            st.image(str(path), caption=record["relative_path"], width="stretch")
        elif path.suffix.lower() in {".log", ".txt", ".jsonl", ".json", ".yaml", ".yml", ".tex", ".md", ".svg"}:
            preview_text, note = _read_text_preview(path, tail=path.suffix.lower() in {".log", ".txt", ".jsonl"})
            if note:
                st.caption(note)
            st.code(preview_text, language="text")
        else:
            st.caption("No embedded preview is available for this artefact. Use the download button above.")
    with details_tab:
        st.markdown(
            "\n".join(
                [
                    f"- `Path`: `{record['relative_path']}`",
                    f"- `Category`: `{record['category_label']}`",
                    f"- `Stage`: `{record['stage_title']}`",
                    f"- `Size`: `{record['size_label']}`",
                    f"- `Updated`: `{record['modified_label']}`",
                ]
            )
        )


def _render_workspace_folder_summary(
    folder: Path,
    *,
    visible_entries: Sequence[dict[str, Any]],
    total_entries: int,
) -> None:
    st.markdown("#### Folder Inspector")
    if folder.resolve(strict=False) == RESULTS_DIR.resolve():
        metrics = [
            ("Location", "Workspace root", "results"),
            ("Visible entries", str(len(visible_entries)), f"{total_entries} shown in current scope"),
            ("Scope", "results/", "Use the left pane to open a category or nested folder."),
        ]
        st.markdown(metric_grid_html(metrics), unsafe_allow_html=True)
        st.caption("Select a file from the explorer to preview it here, or open a folder to keep drilling into the results tree.")
        return

    try:
        record = workspace_record_for_path(folder)
    except (FileNotFoundError, OSError, ValueError):
        st.info("This folder is no longer available.")
        return

    metrics = [
        ("Category", str(record["category_label"]), str(record["relative_path"])),
        ("Contents", f"{record.get('file_count', 0)} files", str(record["parent"])),
        ("Updated", str(record["modified_label"]), str(record["description"])),
    ]
    st.markdown(metric_grid_html(metrics), unsafe_allow_html=True)
    st.markdown(f"**Description:** {record['description']}")
    if visible_entries:
        child_rows = [
            {
                "Name": entry["name"],
                "Type": "Folder" if bool(entry.get("is_dir", False)) else "File",
                "Category": entry["category_label"],
                "Updated": entry["modified_label"],
            }
            for entry in visible_entries[:40]
        ]
        st.dataframe(child_rows, width="stretch", hide_index=True)
        if total_entries > len(child_rows):
            st.caption(f"Showing {len(child_rows)} of {total_entries} entries in this folder.")
    else:
        st.caption("This folder is empty in the current scope.")


def _render_workspace_batch_summary(batch_records: Sequence[dict[str, Any]], *, maintenance_locked: bool) -> None:
    st.markdown("#### Batch Selection")
    st.caption(f"{len(batch_records)} item(s) selected across the workspace.")
    batch_rows = [
        {
            "Name": record["relative_path"],
            "Type": "Folder" if bool(record.get("is_dir", False)) else "File",
            "Category": record["category_label"],
            "Size": record["size_label"],
        }
        for record in batch_records[:60]
    ]
    if batch_rows:
        st.dataframe(batch_rows, width="stretch", hide_index=True)
        if len(batch_records) > len(batch_rows):
            st.caption(f"Showing the first {len(batch_rows)} selected items.")
    raw_paths = [Path(record["path"]) for record in batch_records]
    preview_paths = preview_workspace_targets(raw_paths, include_related=True)
    directory_count = sum(1 for record in batch_records if bool(record.get("is_dir", False)))
    if directory_count:
        st.warning(f"{directory_count} selected item(s) are folders. Delete/quarantine will apply recursively.")
    action_col_a, action_col_b, action_col_c = st.columns(3)
    with action_col_a:
        if st.button("Delete selection", width="stretch", disabled=maintenance_locked):
            _request_maintenance_confirmation(
                action="delete_paths",
                title="Delete explorer selection",
                summary=f"Delete {len(batch_records)} selected workspace item(s).",
                preview_paths=preview_paths,
                paths=[str(path) for path in raw_paths],
                include_related=True,
            )
    with action_col_b:
        if st.button("Quarantine selection", width="stretch", disabled=maintenance_locked):
            _request_maintenance_confirmation(
                action="quarantine_paths",
                title="Quarantine explorer selection",
                summary=f"Move {len(batch_records)} selected workspace item(s) into `results/quarantine`.",
                preview_paths=preview_paths,
                paths=[str(path) for path in raw_paths],
                include_related=True,
                reason="manual_batch_quarantine_from_workspace",
            )
    with action_col_c:
        if st.button("Clear selection", width="stretch"):
            _set_workspace_batch_selection([])
            st.rerun()


def _render_dataset_explorer() -> None:
    datasets = dataset_catalog()
    if not datasets:
        st.info("No CSV outputs detected under `results/data` yet.")
        return

    dataset_stage_options = _stage_filter_options(
        [int(item["stage_id"]) for item in datasets if item["stage_id"] is not None]
    )
    stage_filter = cast(
        int | None,
        st.selectbox(
            "Stage filter",
            options=dataset_stage_options,
            index=0,
            format_func=_format_stage_filter_option,
        ),
    )
    text_filter = st.text_input("Dataset search", value="", placeholder="lod, hybrid, timing, information retention...")
    filtered_datasets = datasets
    if stage_filter is not None:
        filtered_datasets = [item for item in filtered_datasets if item.get("stage_id") == stage_filter]
    if text_filter.strip():
        token = text_filter.strip().lower()
        filtered_datasets = [item for item in filtered_datasets if token in item["relative_path"].lower()]
    if not filtered_datasets:
        st.info("No datasets match the current filters.")
        return

    dataset_options = cast(list[dict[str, Any]], list(sort_dataset_records(filtered_datasets)))
    selected = cast(
        dict[str, Any],
        st.selectbox(
        "Dataset",
        options=dataset_options,
        format_func=lambda item: item["relative_path"],
        ),
    )
    key_source = str(selected.get("relative_path") or selected.get("path") or selected.get("name") or "")
    key_digest = hashlib.sha1(key_source.encode("utf-8")).hexdigest()[:12]
    compare_enabled = bool(
        st.checkbox(
            "Compare datasets",
            key="dataset_compare_enabled",
            help="Overlay multiple compatible CSV outputs. Matching CTRL-on/off branch files are preselected when available.",
        )
    )
    selected_records = [selected]
    if compare_enabled:
        ctrl_pair = find_ctrl_pair_record(dataset_options, selected)
        default_compare = [selected, ctrl_pair] if ctrl_pair is not None else [selected]
        compare_records = cast(
            list[dict[str, Any]],
            st.multiselect(
                "Datasets to plot",
                options=dataset_options,
                default=default_compare,
                format_func=lambda item: item["relative_path"],
                key=f"dataset_compare_selection_{key_digest}",
                max_selections=8,
            ),
        )
        if compare_records:
            selected_records = compare_records

    selected_path = Path(selected["path"])
    preview = dataset_preview_cache(str(selected_path), _file_cache_signature(selected_path))
    plot_payload = dataset_plot_cache(str(selected_path), _file_cache_signature(selected_path))
    health = cast(dict[str, Any], plot_payload["health"])
    preview_df = cast(Any, preview["df"])
    df = cast(Any, plot_payload["df"])
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame()
    if not isinstance(preview_df, pd.DataFrame):
        preview_df = pd.DataFrame()
    _render_artifact_health(health, allow_caption=False)
    if df.empty and str(health.get("status")) == "corrupt":
        st.info("This dataset could not be previewed safely. Quarantine or regenerate it before relying on it.")
        return
    if df.empty:
        st.info("This dataset is currently empty.")
        return

    plot_df = df
    selected_payloads: list[tuple[dict[str, Any], dict[str, Any], pd.DataFrame]] = [(selected, plot_payload, df)]
    if compare_enabled:
        selected_payloads = []
        frame_pairs: list[tuple[str, pd.DataFrame]] = []
        skipped_records: list[str] = []
        for record in selected_records:
            record_path = Path(record["path"])
            record_payload = dataset_plot_cache(str(record_path), _file_cache_signature(record_path))
            record_health = cast(dict[str, Any], record_payload["health"])
            record_df = cast(Any, record_payload["df"])
            if not isinstance(record_df, pd.DataFrame) or record_df.empty:
                skipped_records.append(str(record.get("relative_path") or record_path))
                continue
            if str(record_health.get("status")) == "corrupt":
                skipped_records.append(str(record.get("relative_path") or record_path))
                continue
            selected_payloads.append((record, record_payload, record_df))
            frame_pairs.append((str(record["relative_path"]), record_df))
        plot_df = combine_dataset_frames(frame_pairs) if len(frame_pairs) > 1 else (frame_pairs[0][1] if frame_pairs else pd.DataFrame())
        if skipped_records:
            st.warning("Some selected datasets were skipped because they were empty or unsafe to preview: " + ", ".join(skipped_records))
        if plot_df.empty:
            st.info("No selected datasets have plottable rows.")
            return

    row_limit = int(plot_payload.get("row_limit") or DATASET_PLOT_ROW_CAP)
    row_limited = any(bool(payload.get("row_limited")) for _, payload, _ in selected_payloads)
    row_policy_label = (
        f"first {row_limit:,} rows loaded for plotting"
        if row_limited
        else "all rows loaded for plotting"
    )
    selected_stage_ids = tuple(int(stage_id) for stage_id in selected.get("stage_ids") or ())
    if not selected_stage_ids and selected.get("stage_id") is not None:
        selected_stage_ids = (int(selected["stage_id"]),)
    axis_profile = resolve_axis_profile(
        plot_df,
        source_name=str(selected.get("relative_path") or selected_path.name),
        stage_ids=selected_stage_ids,
    )
    st.markdown(
        metric_grid_html(
            [
                ("Plot rows", f"{len(plot_df):,}{'+' if row_limited else ''}", row_policy_label),
                (
                    "Datasets" if compare_enabled else "Preview rows",
                    str(len(selected_payloads)) if compare_enabled else f"{len(preview_df):,}",
                    "comparison overlay" if compare_enabled else selected["relative_path"],
                ),
                ("Columns", str(plot_df.shape[1]), selected["size_label"]),
                ("Updated", selected["modified_label"], selected["parent"]),
            ]
        ),
        unsafe_allow_html=True,
    )

    column_names = cast(list[str], list(plot_df.columns))
    numeric_columns = cast(list[str], list(plot_df.select_dtypes(include="number").columns))
    plot_columns = candidate_color_columns(plot_df)
    expert_axes = bool(
        st.checkbox(
            "Expert: show all columns",
            key=f"dataset_axes_expert_{key_digest}",
            help="Show every CSV column in the axis dropdowns instead of the curated common axes for this result type.",
        )
    )
    axis_options = build_axis_option_sets(
        axis_profile,
        column_names=column_names,
        numeric_columns=numeric_columns,
        color_columns=plot_columns,
        expert=expert_axes,
    )
    if axis_profile.official and not expert_axes:
        st.caption(f"Axis profile: {axis_profile.title}")
    chart_col_a, chart_col_b, chart_col_c, chart_col_d = st.columns(4)
    with chart_col_a:
        x_axis = cast(
            str,
            st.selectbox(
                "X-axis",
                options=axis_options.x,
                index=_column_index(axis_options.x, axis_profile.default_x),
                format_func=axis_label,
            ),
        )
    with chart_col_b:
        y_axis = cast(
            str,
            st.selectbox(
            "Y-axis",
            options=axis_options.y,
            index=_column_index(axis_options.y, axis_profile.default_y),
            format_func=axis_label,
            ),
        )
    with chart_col_c:
        color_axis = cast(
            str,
            st.selectbox(
                "Color",
                options=axis_options.color,
                index=_column_index(axis_options.color, axis_profile.default_color),
                format_func=axis_label,
            ),
        )
    with chart_col_d:
        mark = st.selectbox("Chart", options=("line", "point", "bar"), index=0)

    if row_limited:
        st.caption(f"Dataset plotting is capped at the first {row_limit:,} rows to keep the dashboard responsive.")
    chart_frame = plot_df.copy()
    if len(chart_frame) > DATASET_INTERACTIVE_ROW_CAP:
        chart_frame = chart_frame.head(DATASET_INTERACTIVE_ROW_CAP)
        st.caption(
            f"Interactive chart showing the first {DATASET_INTERACTIVE_ROW_CAP:,} rows from the plotting frame."
        )
    chart_frame = with_series_label(chart_frame)
    series_count = int(chart_frame[SERIES_LABEL_COLUMN].nunique(dropna=False)) if SERIES_LABEL_COLUMN in chart_frame else 1
    tooltip_columns = [
        SERIES_LABEL_COLUMN,
        *[column for column in chart_frame.columns if column != SERIES_LABEL_COLUMN][:7],
    ]
    base = alt.Chart(chart_frame).encode(
        x=alt.X(x_axis, title=axis_label(x_axis)),
        y=alt.Y(y_axis, title=axis_label(y_axis)),
        tooltip=[alt.Tooltip(column, title=axis_label(column)) for column in tooltip_columns],
    )
    if color_axis != "None":
        base = base.encode(color=alt.Color(color_axis, title=axis_label(color_axis)))
    elif series_count > 1:
        base = base.encode(color=alt.Color(SERIES_LABEL_COLUMN, title=axis_label(SERIES_LABEL_COLUMN)))
    if mark == "line" and series_count > 1:
        base = base.encode(detail=alt.Detail(SERIES_LABEL_COLUMN))
    if mark == "bar":
        chart = base.mark_bar()
    elif mark == "point":
        chart = base.mark_circle(size=70, opacity=0.78)
    else:
        chart = base.mark_line(point=True)
    chart_tab, mpl_tab, data_tab = st.tabs(["Interactive chart", "Matplotlib lab", "Data preview"])
    with chart_tab:
        st.altair_chart(chart.interactive(), width="stretch")
    with mpl_tab:
        mpl_df = with_series_label(plot_df)
        mpl_color_axis = None if color_axis == "None" else color_axis
        if mpl_color_axis is None and SERIES_LABEL_COLUMN in mpl_df and mpl_df[SERIES_LABEL_COLUMN].nunique(dropna=False) > 1:
            mpl_color_axis = SERIES_LABEL_COLUMN
        _render_matplotlib_lab(
            mpl_df,
            x_axis=x_axis,
            y_axis=y_axis,
            color_axis=mpl_color_axis,
            key_prefix=f"mpl_{key_digest}",
            source_path=selected_path,
            row_policy={
                "plot_frame_row_limit": row_limit,
                "plot_frame_row_limited": row_limited,
                "interactive_chart_row_limit": DATASET_INTERACTIVE_ROW_CAP,
                "preview_row_limit": int(preview.get("row_limit") or 250),
            },
        )
    with data_tab:
        if compare_enabled:
            st.caption("Data preview shows the combined plotting frame for the selected datasets.")
            st.dataframe(plot_df.head(250), width="stretch")
        else:
            st.caption("Data preview shows the bounded CSV preview, not the full plotting frame.")
            st.dataframe(preview_df.head(250), width="stretch")
    _render_safe_download_button(
        "Download dataset only",
        selected_path,
        file_name=selected["name"],
    )
    _render_provenance_bundle_download_button(
        "Download provenance bundle",
        selected_path,
        file_name=f"{selected_path.stem}_provenance.zip",
        key=f"dataset_provenance_{hashlib.sha1(str(selected_path).encode('utf-8')).hexdigest()[:12]}",
    )


def _render_workspace_manager() -> None:
    records = workspace_catalog()
    total_results_size = sum(int(record["size_bytes"]) for record in records)
    stage_entries = stage_entries_cache()
    maintenance_block_reason = _workspace_maintenance_block_reason()
    maintenance_locked = maintenance_block_reason is not None
    stale_lock_cleanup_block_reason = _workspace_maintenance_block_reason(include_lock_files=False)
    stale_lock_cleanup_locked = stale_lock_cleanup_block_reason is not None
    _render_workspace_notice()
    current_folder = _workspace_current_folder()

    batch_records: list[dict[str, Any]] = []
    sanitized_batch: list[str] = []
    for relative_path in _workspace_batch_selection():
        try:
            record = workspace_record_for_path(PROJECT_ROOT / relative_path)
        except (FileNotFoundError, OSError, ValueError):
            continue
        sanitized_batch.append(relative_path)
        batch_records.append(record)
    if sanitized_batch != _workspace_batch_selection():
        _set_workspace_batch_selection(sanitized_batch)

    selected_relative = _workspace_selected_path()
    if selected_relative is not None:
        selected_path = PROJECT_ROOT / selected_relative
        current_prefix = repo_relative(current_folder)
        if not selected_relative.startswith("results/") or (
            current_prefix != "results" and not selected_relative.startswith(f"{current_prefix}/")
        ):
            _set_workspace_selected_path(None)
            selected_relative = None

    category_cards = []
    for category in ("data", "figures", "logs", "cache"):
        matching = [record for record in records if record["category"] == category]
        total_size = sum(int(record["size_bytes"]) for record in matching)
        category_cards.append(
            (
                WORKSPACE_CATEGORY_LABELS[category],
                str(len(matching)),
                f"{format_bytes(total_results_size)} total workspace • {total_size / (1024 ** 2):.2f} MB in this category"
                if total_size
                else "No artefacts detected",
            )
        )
    st.markdown(metric_grid_html(category_cards), unsafe_allow_html=True)

    explorer_tab, maintenance_tab = st.tabs(["Explorer", "Utilities"])

    with explorer_tab:
        search_query = st.text_input(
            "Search current location",
            value="",
            placeholder="Search files or folders in the open workspace location",
            key="workspace_explorer_search",
        )
        recursive_results = bool(search_query.strip())
        include_dir_stats = not recursive_results
        direct_children = workspace_children_catalog(
            str(current_folder),
            recursive=False,
            include_dir_stats=include_dir_stats,
        )
        display_candidates = workspace_children_catalog(
            str(current_folder),
            recursive=recursive_results,
            include_dir_stats=include_dir_stats,
            query=search_query if recursive_results else "",
            limit=WORKSPACE_SEARCH_RESULT_LIMIT if recursive_results else None,
            scan_limit=WORKSPACE_SEARCH_SCAN_LIMIT if recursive_results else None,
        )
        category_options = list(WORKSPACE_CATEGORY_LABELS.keys())
        selected_categories = st.multiselect(
            "Category filter",
            options=category_options,
            default=category_options,
            key="workspace_explorer_categories",
            format_func=lambda item: WORKSPACE_CATEGORY_LABELS.get(item, item.title()),
        )
        stage_options = ["All", *sorted({record["stage_title"] for record in display_candidates if record["stage_title"] != "Unclassified"})]
        if st.session_state.get("workspace_explorer_stage") not in stage_options:
            st.session_state["workspace_explorer_stage"] = "All"
        stage_filter = cast(str, st.selectbox("Stage focus", options=stage_options, key="workspace_explorer_stage"))

        filtered = filter_workspace_records(
            display_candidates,
            categories=selected_categories,
            stage_title=stage_filter,
            query=search_query,
        )
        page_size_options = (25, 50, 100)
        if st.session_state.get("workspace_explorer_page_size") not in page_size_options:
            st.session_state["workspace_explorer_page_size"] = 50
        page_size = cast(
            int,
            st.selectbox(
                "Rows per page",
                options=page_size_options,
                key="workspace_explorer_page_size",
            ),
        )
        scope_signature = (
            repo_relative(current_folder),
            bool(search_query.strip()),
            search_query.strip().lower(),
            tuple(sorted(str(item) for item in selected_categories)),
            stage_filter,
            page_size,
        )
        if st.session_state.get("workspace_explorer_scope_signature") != scope_signature:
            st.session_state["workspace_explorer_scope_signature"] = scope_signature
            st.session_state["workspace_explorer_page"] = 1
        page_count = max(1, (len(filtered) + page_size - 1) // page_size)
        page_options = list(range(1, page_count + 1))
        if st.session_state.get("workspace_explorer_page") not in page_options:
            st.session_state["workspace_explorer_page"] = 1
        current_page = cast(
            int,
            st.selectbox("Page", options=page_options, key="workspace_explorer_page"),
        )
        start = (current_page - 1) * page_size
        page_entries = filtered[start : start + page_size]
        visible_paths = {str(record["relative_path"]) for record in page_entries}
        selected_relative = _workspace_selected_path()
        if selected_relative is not None and selected_relative not in visible_paths:
            _set_workspace_selected_path(None)
            selected_relative = None
        subfolders = [record for record in direct_children if bool(record.get("is_dir", False))]

        explorer_col, content_col, inspector_col = st.columns([0.22, 0.45, 0.33], gap="large")

        with explorer_col:
            st.markdown("#### Places")
            if st.button("results/", key="workspace_place_results", width="stretch"):
                _set_workspace_current_folder(RESULTS_DIR)
                st.rerun()
            for category, label in WORKSPACE_CATEGORY_LABELS.items():
                place = RESULTS_DIR / category
                if not place.exists():
                    continue
                try:
                    place_record = workspace_record_for_path(place)
                    suffix = f" ({place_record.get('file_count', 0)})"
                except (FileNotFoundError, OSError, ValueError):
                    suffix = ""
                if st.button(f"{label}{suffix}", key=f"workspace_place_{category}", width="stretch"):
                    _set_workspace_current_folder(place)
                    st.rerun()

            st.divider()
            st.markdown("#### Path")
            for crumb in workspace_breadcrumbs(current_folder):
                label = "results" if crumb.resolve(strict=False) == RESULTS_DIR.resolve() else crumb.name
                if st.button(label, key=f"workspace_crumb_{repo_relative(crumb)}", width="stretch"):
                    _set_workspace_current_folder(crumb)
                    st.rerun()
            if current_folder.resolve(strict=False) != RESULTS_DIR.resolve():
                if st.button("Up one level", key="workspace_parent_up", width="stretch"):
                    _set_workspace_current_folder(current_folder.parent)
                    st.rerun()

            st.divider()
            st.markdown("#### Folders")
            if subfolders:
                for folder_record in subfolders[:40]:
                    label = f"{_workspace_entry_icon(folder_record)} {folder_record['name']}"
                    if st.button(label, key=f"workspace_folder_{folder_record['relative_path']}", width="stretch"):
                        _set_workspace_current_folder(Path(folder_record["path"]))
                        st.rerun()
            else:
                st.caption("No subfolders here.")

        with content_col:
            location_metrics = [
                ("Location", repo_relative(current_folder), "Recursive search on" if recursive_results else "Showing direct children"),
                ("Visible", str(len(page_entries)), f"{len(filtered)} match(es) in scope"),
                ("Selected", str(len(batch_records)), "Batch selection across workspace"),
            ]
            st.markdown(metric_grid_html(location_metrics), unsafe_allow_html=True)
            if recursive_results:
                st.caption(
                    f"Search is recursive inside the open folder and returns up to {WORKSPACE_SEARCH_RESULT_LIMIT} matching paths."
                )
            visible_paths_ordered = [str(record["relative_path"]) for record in page_entries]
            visible_set = set(visible_paths_ordered)
            selection_bar_a, selection_bar_b, selection_bar_c = st.columns(3)
            with selection_bar_a:
                if st.button("Select visible", width="stretch", disabled=not visible_paths_ordered):
                    _set_workspace_batch_selection([*_workspace_batch_selection(), *visible_paths_ordered])
                    st.rerun()
            with selection_bar_b:
                if st.button(
                    "Clear visible",
                    width="stretch",
                    disabled=not any(path in visible_set for path in _workspace_batch_selection()),
                ):
                    _set_workspace_batch_selection([path for path in _workspace_batch_selection() if path not in visible_set])
                    st.rerun()
            with selection_bar_c:
                if st.button("Clear all selection", width="stretch", disabled=not batch_records):
                    _set_workspace_batch_selection([])
                    st.rerun()

            if not page_entries:
                st.info("No items match the current explorer scope.")
            else:
                st.caption("The current page of results scrolls inside the panel below so large folders do not stretch the whole app.")
                with st.container(height=560):
                    header_cols = st.columns([1.35, 3.55, 1.15, 1.55, 1.0, 1.4])
                    header_cols[0].markdown("**Select**")
                    header_cols[1].caption("Name")
                    header_cols[2].caption("Type")
                    header_cols[3].caption("Category")
                    header_cols[4].caption("Size")
                    header_cols[5].caption("Updated")

                    for record in page_entries:
                        relative_path = str(record["relative_path"])
                        checkbox_key = _workspace_checkbox_key(relative_path)
                        desired = _workspace_batch_contains(relative_path)
                        st.session_state[checkbox_key] = desired
                        row_cols = st.columns([1.35, 3.55, 1.15, 1.55, 1.0, 1.4])
                        with row_cols[0]:
                            st.checkbox(
                                "Select row",
                                key=checkbox_key,
                                label_visibility="collapsed",
                                on_change=_workspace_sync_checkbox_selection,
                                args=(relative_path,),
                            )
                        button_label = f"{_workspace_entry_icon(record)} {record['name']}"
                        button_key = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:12]
                        with row_cols[1]:
                            if st.button(
                                button_label,
                                key=f"workspace_entry_{button_key}",
                                width="stretch",
                                type="primary" if selected_relative == relative_path else "secondary",
                            ):
                                if bool(record.get("is_dir", False)):
                                    _set_workspace_current_folder(Path(record["path"]))
                                    _set_workspace_selected_path(None)
                                else:
                                    _set_workspace_selected_path(Path(record["path"]))
                                st.rerun()
                            st.caption(record["relative_path"])
                        with row_cols[2]:
                            st.caption("Folder" if bool(record.get("is_dir", False)) else (Path(record["name"]).suffix.lower() or "File"))
                        with row_cols[3]:
                            st.caption(record["category_label"])
                            if record["stage_title"] != "Unclassified":
                                st.caption(record["stage_title"])
                        with row_cols[4]:
                            st.caption(record["size_label"])
                        with row_cols[5]:
                            st.caption(record["modified_label"])

        with inspector_col:
            if maintenance_locked:
                st.info(f"Maintenance actions are disabled. {maintenance_block_reason}")
            if batch_records:
                _render_workspace_batch_summary(batch_records, maintenance_locked=maintenance_locked)
                st.divider()
            selected_record = None
            selected_relative = _workspace_selected_path()
            if selected_relative is not None:
                try:
                    selected_record = workspace_record_for_path(PROJECT_ROOT / selected_relative)
                except (FileNotFoundError, OSError, ValueError):
                    _set_workspace_selected_path(None)
                    selected_record = None
            if selected_record is not None:
                _render_workspace_preview(selected_record)
            else:
                _render_workspace_folder_summary(
                    current_folder,
                    visible_entries=page_entries,
                    total_entries=len(filtered),
                )

    with maintenance_tab:
        st.caption("Explorer utilities stay constrained to `results/` artefacts only.")
        if maintenance_locked:
            st.warning(f"Maintenance actions are disabled. {maintenance_block_reason}")
        suite_tab, advanced_tab = st.tabs(["Maintenance suite", "Advanced maintenance"])

        with suite_tab:
            st.markdown("#### Lock recovery")
            stale_lock_age_minutes = cast(
                int,
                st.selectbox(
                    "Treat lock files older than",
                    options=(5, 15, 30, 60, 180, 720, 1440),
                    index=2,
                    key="stale_lock_age_minutes",
                    format_func=lambda minutes: f"{minutes} minutes" if minutes < 60 else (
                        f"{minutes // 60} hour" if minutes == 60 else (
                            f"{minutes // 60} hours" if minutes < 1440 else f"{minutes // 1440} day"
                        )
                    ),
                ),
            )
            stale_locks = stale_results_locks(stale_after_minutes=float(stale_lock_age_minutes))
            if stale_locks:
                st.caption(
                    f"{len(stale_locks)} stale lock file(s) are older than the selected threshold and can be cleared."
                )
                stale_lock_rows = [
                    {
                        "Lock": str(item["relative_path"]),
                        "Guarded target": str(item["target_relative"]),
                        "Lock age": str(item["age_label"]),
                        "Target age": str(item["target_age_label"]),
                    }
                    for item in stale_locks[:24]
                ]
                st.dataframe(stale_lock_rows, width="stretch", hide_index=True)
            else:
                st.info("No stale lock files match the selected age threshold.")
            if stale_lock_cleanup_locked:
                st.warning(f"Stale lock cleanup is disabled. {stale_lock_cleanup_block_reason}")
            if st.button(
                "Clear stale lock files",
                width="stretch",
                disabled=stale_lock_cleanup_locked or not stale_locks,
            ):
                _request_maintenance_confirmation(
                    action="clear_stale_locks",
                    title="Clear stale lock files",
                    summary=(
                        f"Remove {len(stale_locks)} lock file(s) older than {stale_lock_age_minutes} minute(s). "
                        "Only old lock sentinels are removed; guarded artefacts stay untouched."
                    ),
                    preview_paths=[
                        f"{item['relative_path']} -> {item['target_relative']} ({item['age_label']})"
                        for item in stale_locks
                    ],
                    paths=[str(Path(item["path"])) for item in stale_locks],
                    stale_after_minutes=float(stale_lock_age_minutes),
                )

            st.markdown("#### Force clear lock files")
            st.caption(
                "Use this only when you are certain the writer is gone and a recent lock sentinel is stale. "
                "This bypasses the stale-age filter."
            )
            active_lock_rows = summarize_active_results_locks()
            active_lock_map = {str(item["relative_path"]): item for item in active_lock_rows}
            force_lock_selection = st.multiselect(
                "Lock files to force clear",
                options=list(active_lock_map.keys()),
                key="force_lock_selection",
                placeholder="Choose one or more lock files to remove explicitly",
            )
            if active_lock_rows:
                force_lock_rows = [
                    {
                        "Lock": str(item["relative_path"]),
                        "Guarded target": str(item["target_relative"]),
                        "Lock age": str(item["age_label"]),
                        "Target age": str(item["target_age_label"]),
                        "Stale by default": "Yes" if bool(item["stale"]) else "No",
                    }
                    for item in active_lock_rows[:24]
                ]
                st.dataframe(force_lock_rows, width="stretch", hide_index=True)
            else:
                st.info("No active lock files are present.")
            if stale_lock_cleanup_locked:
                st.warning(f"Force lock clearing is disabled. {stale_lock_cleanup_block_reason}")
            if st.button(
                "Force clear selected lock files",
                width="stretch",
                disabled=stale_lock_cleanup_locked or not force_lock_selection,
            ):
                selected_items = [active_lock_map[item] for item in force_lock_selection if item in active_lock_map]
                _request_maintenance_confirmation(
                    action="force_clear_locks",
                    title="Force clear selected lock files",
                    summary=(
                        f"Force-remove {len(selected_items)} selected lock file(s). "
                        "This can break an active writer if your assumption is wrong."
                    ),
                    preview_paths=[
                        f"{item['relative_path']} -> {item['target_relative']} "
                        f"(lock age: {item['age_label']}, target last modified: {item['target_age_label']} ago)"
                        for item in selected_items
                    ],
                    paths=[str(Path(item["path"])) for item in selected_items],
                    danger_note=(
                        "Force lock clearing ignores the stale-age safeguard. Only continue if you are sure the writer "
                        "that created these lock files is no longer running."
                    ),
                )

            st.divider()

            stage_rows = [(entry.stage_id, entry.title) for entry in stage_entries]
            selected_stage_ids = st.multiselect(
                "Reset stage outputs",
                options=[stage_id for stage_id, _ in stage_rows],
                format_func=_format_stage_label,
            )
            stage_preview = preview_stage_reset(selected_stage_ids)
            if selected_stage_ids:
                st.caption(f"Matched {len(stage_preview)} artefact(s) for the selected stage reset.")
                if stage_preview:
                    st.code("\n".join(repo_relative(path) for path in stage_preview[:18]), language="text")
            if st.button("Reset selected stages", width="stretch", disabled=maintenance_locked):
                if not selected_stage_ids:
                    st.warning("Select at least one stage to reset.")
                else:
                    _request_maintenance_confirmation(
                        action="reset_stage",
                        title="Reset selected stages",
                        summary=f"Reset {len(selected_stage_ids)} stage(s) and remove their matching outputs/cache artefacts.",
                        preview_paths=[repo_relative(path) for path in stage_preview],
                        paths=[str(path) for path in stage_preview],
                        stage_tokens=list(selected_stage_ids),
                    )

            st.divider()

            clearable_category_options = [
                category
                for category in WORKSPACE_CATEGORY_LABELS
                if category not in PRESERVED_WORKSPACE_CATEGORIES
            ]
            selected_categories = st.multiselect(
                "Clear workspace categories",
                options=clearable_category_options,
                format_func=lambda item: WORKSPACE_CATEGORY_LABELS.get(item, item.title()),
            )
            category_preview_paths: list[Path] = []
            for category in selected_categories:
                category_preview_paths.extend(preview_results_category(category))
            category_preview_paths = list(dict.fromkeys(category_preview_paths))
            category_preview = [repo_relative(path) for path in category_preview_paths]
            if selected_categories:
                st.caption(f"{len(category_preview)} top-level target(s) will be removed from {len(selected_categories)} categorie(s).")
                if category_preview:
                    st.code("\n".join(category_preview[:18]), language="text")
            if st.button("Clear selected categories", width="stretch", disabled=maintenance_locked):
                if not selected_categories:
                    st.warning("Select at least one workspace category.")
                else:
                    _request_maintenance_confirmation(
                        action="clear_results_categories",
                        title="Clear selected workspace categories",
                        summary=f"Clear {len(selected_categories)} workspace categorie(s) under `results/`.",
                        preview_paths=category_preview,
                        categories=selected_categories,
                        paths=[str(path) for path in category_preview_paths],
                    )

            st.divider()

            cache_mode_options = list(ALL_MODES)
            threshold_modes = _explicit_maintenance_modes(
                st.multiselect("Threshold cache modes", options=cache_mode_options, key="threshold_cache_modes")
            )
            if threshold_modes:
                threshold_preview = preview_threshold_cache(threshold_modes)
                st.caption(f"{len(threshold_preview)} threshold cache file(s) match the current mode filter.")
            else:
                threshold_preview = []
                st.info("Select at least one mode before clearing threshold cache. Empty selection will not clear threshold cache.")
            if threshold_preview:
                st.code("\n".join(repo_relative(path) for path in threshold_preview[:18]), language="text")
            if st.button(
                "Clear threshold cache",
                width="stretch",
                disabled=maintenance_locked or not threshold_modes or not threshold_preview,
            ):
                if not threshold_modes:
                    st.warning("Select at least one threshold cache mode to clear.")
                elif not threshold_preview:
                    st.warning("No threshold cache files match the selected modes.")
                else:
                    _request_maintenance_confirmation(
                        action="clear_threshold_cache",
                        title="Clear threshold cache",
                        summary="Remove cached threshold JSON files for the selected modes.",
                        preview_paths=[repo_relative(path) for path in threshold_preview],
                        paths=[str(path) for path in threshold_preview],
                        modes=threshold_modes,
                    )

            seed_mode_filter = st.multiselect("Seed cache modes", options=cache_mode_options, key="seed_cache_modes")
            available_sweeps = discover_seed_sweeps(seed_mode_filter or None)
            seed_sweeps = st.multiselect("Seed cache sweeps", options=available_sweeps, key="seed_cache_sweeps")
            if seed_sweeps:
                seed_preview = preview_seed_cache(seed_sweeps, seed_mode_filter or None)
                st.caption(f"{len(seed_preview)} seed-cache target(s) match the current filter.")
            else:
                seed_preview = []
                st.info("Select at least one seed-cache sweep before clearing seed cache.")
            if seed_preview:
                st.code("\n".join(repo_relative(path) for path in seed_preview[:18]), language="text")
            if st.button(
                "Clear seed cache",
                width="stretch",
                disabled=maintenance_locked or not seed_sweeps or not seed_preview,
            ):
                if not seed_sweeps:
                    st.warning("Select at least one seed-cache sweep to clear. Whole mode cache folders are intentionally protected.")
                elif not seed_preview:
                    st.warning("No seed-cache targets match the selected sweeps and modes.")
                else:
                    _request_maintenance_confirmation(
                        action="clear_seed_cache",
                        title="Clear seed cache",
                        summary="Remove selected cached per-seed sweep results.",
                        preview_paths=[repo_relative(path) for path in seed_preview],
                        paths=[str(path) for path in seed_preview],
                        sweeps=seed_sweeps,
                        modes=seed_mode_filter,
                    )

            lod_state_modes = _explicit_maintenance_modes(
                st.multiselect("LoD state modes", options=cache_mode_options, key="lod_state_modes")
            )
            if lod_state_modes:
                lod_state_preview = preview_lod_state(modes=lod_state_modes)
                st.caption(f"{len(lod_state_preview)} LoD-state target(s) match the current mode filter.")
            else:
                lod_state_preview = []
                st.info("Select at least one mode before clearing LoD state. Empty selection will not clear LoD state.")
            if lod_state_preview:
                st.code("\n".join(repo_relative(path) for path in lod_state_preview[:18]), language="text")
            if st.button(
                "Clear LoD state",
                width="stretch",
                disabled=maintenance_locked or not lod_state_modes or not lod_state_preview,
            ):
                if not lod_state_modes:
                    st.warning("Select at least one LoD-state mode to clear.")
                elif not lod_state_preview:
                    st.warning("No LoD-state targets match the selected modes.")
                else:
                    _request_maintenance_confirmation(
                        action="clear_lod_state",
                        title="Clear LoD state",
                        summary="Remove LoD search/validation state for the selected modes.",
                        preview_paths=[repo_relative(path) for path in lod_state_preview],
                        paths=[str(path) for path in lod_state_preview],
                        specs=["all"],
                        modes=lod_state_modes,
                    )

            st.divider()
            all_results_preview_paths = preview_all_results_contents(preserve_dashboard_state=True)
            all_results_preview = [repo_relative(path) for path in all_results_preview_paths]
            if st.button("Clear all results outputs", width="stretch", type="primary", disabled=maintenance_locked):
                _request_maintenance_confirmation(
                    **_clear_all_results_confirmation_payload(
                        all_results_preview,
                        all_results_preview_paths,
                    )
                )

        with advanced_tab:
            st.caption(
                "Use this section for explicit state resets and surgical result editing instead of broad category wipes."
            )
            dashboard_state_preview_paths = preview_dashboard_state_reset()
            quarantine_preview_paths = preview_quarantine_clear()
            state_col, quarantine_col = st.columns(2, gap="large")
            with state_col:
                st.markdown("#### Dashboard state reset")
                st.caption(
                    "Clears persisted dashboard UI state, active-run manifests, progress streams, "
                    "and dashboard diagnostic snapshots."
                )
                if dashboard_state_preview_paths:
                    st.code(
                        "\n".join(repo_relative(path) for path in dashboard_state_preview_paths[:18]),
                        language="text",
                    )
                else:
                    st.info("No dashboard state artefacts are present.")
                if st.button(
                    "Reset dashboard state",
                    width="stretch",
                    disabled=maintenance_locked or not dashboard_state_preview_paths,
                ):
                    _request_maintenance_confirmation(
                        action="reset_dashboard_state",
                        title="Reset dashboard state",
                        summary=(
                            "Clear persisted dashboard state and diagnostics. Run-output data, figures, "
                            "tables, cache artefacts, and quarantine evidence are left untouched."
                        ),
                        preview_paths=[repo_relative(path) for path in dashboard_state_preview_paths],
                        paths=[str(path) for path in dashboard_state_preview_paths],
                        danger_note=(
                            "This is intended for diagnosing dashboard state bugs. It will forget saved UI "
                            "settings and active-run history."
                        ),
                    )

            with quarantine_col:
                st.markdown("#### Quarantine reset")
                st.caption(
                    "Clears quarantined evidence bundles created during manual cleanup or corrupt-artifact handling."
                )
                if quarantine_preview_paths:
                    st.code(
                        "\n".join(repo_relative(path) for path in quarantine_preview_paths[:18]),
                        language="text",
                    )
                else:
                    st.info("No quarantined artefacts are present.")
                if st.button(
                    "Clear quarantine",
                    width="stretch",
                    disabled=maintenance_locked or not quarantine_preview_paths,
                ):
                    _request_maintenance_confirmation(
                        action="clear_quarantine",
                        title="Clear quarantine",
                        summary=(
                            "Delete quarantined evidence bundles. Dashboard state and normal result outputs "
                            "are left untouched."
                        ),
                        preview_paths=[repo_relative(path) for path in quarantine_preview_paths],
                        paths=[str(path) for path in quarantine_preview_paths],
                        danger_note=(
                            "Quarantine bundles are often the only copy of corrupted evidence retained for "
                            "post-mortem diagnosis."
                        ),
                    )

            st.divider()
            nm_col, distance_col = st.columns(2, gap="large")
            with nm_col:
                st.markdown("#### Stage 1 SER/Nm editor")
                nm_modes = st.multiselect("Modes", options=cache_mode_options, key="maintenance_nm_modes")
                available_nm_values = discover_nm_values(nm_modes or None)
                selected_nm_values = st.multiselect(
                    "Nm values to remove",
                    options=available_nm_values,
                    key="maintenance_nm_values",
                )
                nm_preview = preview_clear_nm(selected_nm_values, nm_modes or None)
                if selected_nm_values:
                    st.caption(f"{len(nm_preview)} target(s) will be updated or removed for the selected Nm values.")
                    if nm_preview:
                        st.code("\n".join(repo_relative(path) for path in nm_preview[:18]), language="text")
                if st.button("Apply Nm cleanup", width="stretch", disabled=maintenance_locked):
                    if not selected_nm_values:
                        st.warning("Select at least one Nm value to remove.")
                    else:
                        _request_maintenance_confirmation(
                            action="clear_nm",
                            title="Apply SER/Nm cleanup",
                            summary="Remove selected Nm values from cached Stage-1 sweeps and matching `ser_vs_nm` outputs.",
                            preview_paths=[repo_relative(path) for path in nm_preview],
                            nm_values=selected_nm_values,
                            modes=nm_modes,
                        )

            with distance_col:
                st.markdown("#### Stage 2 LoD distance editor")
                lod_modes = st.multiselect("Modes", options=cache_mode_options, key="maintenance_lod_modes")
                available_distances = discover_lod_distances(lod_modes or None)
                selected_distances = st.multiselect(
                    "Distances to remove (um)",
                    options=available_distances,
                    key="maintenance_lod_distances",
                )
                distance_preview = preview_clear_distance(selected_distances, lod_modes or None)
                if selected_distances:
                    st.caption(f"{len(distance_preview)} target(s) will be updated or removed for the selected distances.")
                    if distance_preview:
                        st.code("\n".join(repo_relative(path) for path in distance_preview[:18]), language="text")
                if st.button("Apply distance cleanup", width="stretch", disabled=maintenance_locked):
                    if not selected_distances:
                        st.warning("Select at least one distance to remove.")
                    else:
                        _request_maintenance_confirmation(
                            action="clear_distance",
                            title="Apply LoD distance cleanup",
                            summary="Remove selected LoD distances from cached state and matching `lod_vs_distance` outputs.",
                            preview_paths=[repo_relative(path) for path in distance_preview],
                            distances=selected_distances,
                            modes=lod_modes,
                        )


def _render_figure_explorer() -> None:
    raster_figures, vector_figures = figure_catalog()
    if not raster_figures and not vector_figures:
        st.info("No figure artefacts detected under `results/figures` yet.")
        return

    all_figures = [*raster_figures, *vector_figures]
    figure_stage_options = _stage_filter_options(
        [int(item["stage_id"]) for item in all_figures if item["stage_id"] is not None]
    )
    stage_filter = cast(
        int | None,
        st.selectbox(
            "Figure stage filter",
            options=figure_stage_options,
            index=0,
            format_func=_format_stage_filter_option,
        ),
    )
    figure_search = st.text_input("Figure search", value="", placeholder="guard, sensitivity, snr, timing, information retention...")
    if stage_filter is not None:
        raster_figures = [item for item in raster_figures if item.get("stage_id") == stage_filter]
        vector_figures = [item for item in vector_figures if item.get("stage_id") == stage_filter]
    if figure_search.strip():
        token = figure_search.strip().lower()
        raster_figures = [item for item in raster_figures if token in item["relative_path"].lower()]
        vector_figures = [item for item in vector_figures if token in item["relative_path"].lower()]

    if not raster_figures and not vector_figures:
        st.info("No figures match the current filters.")
        return

    if raster_figures:
        st.markdown("#### Raster gallery")
        preview_count = st.slider("Raster previews", min_value=1, max_value=min(12, len(raster_figures)), value=min(6, len(raster_figures)))
        columns = st.columns(2)
        for idx, figure in enumerate(raster_figures[:preview_count]):
            with columns[idx % 2]:
                st.image(str(figure["path"]), caption=f"{figure['relative_path']} • {figure['modified_label']}", width="stretch")

    if vector_figures:
        st.markdown("#### Vector artefacts")
        vector_df = [
            {
                "Figure": item["relative_path"],
                "Updated": item["modified_label"],
                "Size": item["size_label"],
            }
            for item in vector_figures[:40]
        ]
        st.dataframe(vector_df, width="stretch", hide_index=True)


def _render_log_explorer() -> None:
    logs = log_catalog()
    if not logs:
        st.info("No log files detected under `results/logs` yet.")
        return
    log_stage_options = _stage_filter_options(
        [int(item["stage_id"]) for item in logs if item["stage_id"] is not None]
    )
    stage_filter = cast(
        int | None,
        st.selectbox(
            "Log stage filter",
            options=log_stage_options,
            index=0,
            format_func=_format_stage_filter_option,
        ),
    )
    log_search = st.text_input("Log search", value="", placeholder="master, information retention, dashboard...")
    filtered_logs = logs
    if stage_filter is not None:
        filtered_logs = [item for item in filtered_logs if item.get("stage_id") == stage_filter]
    if log_search.strip():
        token = log_search.strip().lower()
        filtered_logs = [item for item in filtered_logs if token in item["relative_path"].lower()]
    if not filtered_logs:
        st.info("No logs match the current filters.")
        return
    selected = st.selectbox("Log file", options=filtered_logs, format_func=lambda item: item["relative_path"])
    st.markdown(
        metric_grid_html(
            [
                ("Updated", selected["modified_label"], selected["relative_path"]),
                ("Size", selected["size_label"], selected["parent"]),
                ("Tail", "120 lines", "Live file tail preview"),
            ]
        ),
        unsafe_allow_html=True,
    )
    st.code(tail_log(selected["path"], max_lines=120, max_bytes=LIVE_LOG_TAIL_BYTES), language="text")


def _render_debug_panel() -> None:
    sessions = diagnostics_session_catalog()
    if not sessions:
        st.info("No persisted dashboard run diagnostics were found yet.")
        return

    session_ids = [str(session["session_id"]) for session in sessions]
    latest_session_id = session_ids[0]
    current_session_id = cast(str | None, st.session_state.get("debug_session_id"))
    if current_session_id is None:
        active_run = cast(dict[str, Any] | None, st.session_state.get("active_run"))
        active_session_id = str(active_run.get("session_id") or "") if isinstance(active_run, dict) else ""
        if active_session_id in session_ids:
            current_session_id = active_session_id
    if current_session_id not in session_ids:
        current_session_id = latest_session_id
        st.session_state["debug_session_id"] = current_session_id

    selected_session_id = cast(
        str,
        st.selectbox(
            "Dashboard session",
            options=session_ids,
            index=session_ids.index(current_session_id),
            key="debug_session_id",
            format_func=lambda session_id: next(
                (
                    f"{session_id} • {session['updated_label']}"
                    for session in sessions
                    if str(session["session_id"]) == session_id
                ),
                session_id,
            ),
            help="Choose which persisted dashboard run to inspect. Use the Logs tab for raw browsing across arbitrary log files.",
        ),
    )
    summary = diagnostics_cache(selected_session_id)
    if not summary:
        st.info("Diagnostics for the selected dashboard session are not available.")
        return

    metric_cards = [
        ("Session", str(summary.get("session_id", "—")), summary.get("updated_label", "—")),
        ("Mode", str(summary.get("status_mode") or "Unknown"), "Latest persisted status mode"),
        ("Sweep", str(summary.get("status_sweep") or "Unknown"), "Latest persisted sweep label"),
        ("Events", str(summary.get("event_count", 0)), "Structured progress events"),
        ("Transcripts", str(summary.get("transcript_count", 0)), "Master + child transcript bundles"),
    ]
    st.markdown(metric_grid_html(metric_cards), unsafe_allow_html=True)
    st.caption(
        "This panel analyzes persisted dashboard sessions only. Use the Logs tab when you need to inspect any log file outside that session timeline."
    )
    transcript_dir = cast(Path | None, summary.get("transcript_dir"))
    transcript_session_id = str(summary.get("transcript_session_id") or "—")
    if bool(summary.get("transcript_enabled", True)):
        if transcript_dir is not None:
            st.caption(
                f"Transcript bundles are resolved from `{repo_relative(transcript_dir)}` using session `{transcript_session_id}`."
            )
        else:
            st.caption(f"Transcript bundles are filtered with session `{transcript_session_id}`.")
    else:
        st.caption("Diagnostic transcript bundles were disabled for this dashboard session.")

    stage_rows = cast(list[dict[str, Any]], summary.get("stage_rows") or [])
    if stage_rows:
        st.markdown("#### Stage completion snapshot")
        st.dataframe(stage_rows, width="stretch", hide_index=True)

    st.markdown("#### Last detected error")
    if summary.get("last_error"):
        st.error("The latest dashboard log contains an explicit error marker.")
        st.code(str(summary["last_error"]), language="text")
    else:
        st.success("No explicit `[error]` or traceback marker was detected in the latest dashboard log.")

    st.markdown("#### Latest run log tail")
    st.code(str(summary.get("log_tail") or "No log tail available."), language="text")

    transcript_bundles = cast(list[dict[str, Any]], summary.get("transcript_bundles") or [])
    if transcript_bundles:
        st.markdown("#### Transcript bundles")
        transcript_rows = [
            {
                "Run": str(item.get("run_id") or "—"),
                "Role": str(item.get("role") or "run"),
                "Parent": str(item.get("parent_run_id") or "—"),
                "Started": str(item.get("started_label") or "—"),
                "Lines": str(cast(dict[str, Any], item.get("stats") or {}).get("transcript_lines", "—")),
                "Events": str(cast(dict[str, Any], item.get("stats") or {}).get("event_count", "—")),
            }
            for item in transcript_bundles
        ]
        st.dataframe(transcript_rows, width="stretch", hide_index=True)
        selected_bundle = cast(
            dict[str, Any],
            st.selectbox(
                "Transcript bundle",
                options=transcript_bundles,
                format_func=lambda item: f"{item['run_id']} • {item['role']}",
                key="debug_transcript_bundle",
            ),
        )
        st.markdown("##### Transcript tail")
        transcript_path = selected_bundle.get("transcript_path")
        if isinstance(transcript_path, Path):
            st.code(tail_log(transcript_path, max_lines=120, max_bytes=LIVE_LOG_TAIL_BYTES), language="text")
        events_path = selected_bundle.get("events_path")
        if isinstance(events_path, Path):
            with st.expander("Event stream tail", expanded=False):
                st.code(tail_log(events_path, max_lines=80, max_bytes=LIVE_LOG_TAIL_BYTES), language="text")
    elif bool(summary.get("transcript_enabled", True)):
        if transcript_dir is not None:
            st.info(f"No transcript bundles matched this dashboard session under `{repo_relative(transcript_dir)}`.")
        else:
            st.info("No transcript bundles matched this dashboard session.")

    maintenance_log = LOGS_DIR / "maintenance.log"
    if maintenance_log.exists():
        with st.expander("Maintenance log tail", expanded=False):
            st.code(tail_log(maintenance_log, max_lines=80, max_bytes=LIVE_LOG_TAIL_BYTES), language="text")


def _render_results() -> None:
    st.markdown("### Results browser")
    st.caption("Inspect, plot, debug, and safely manage cached outputs under the canonical `results/` workspace.")
    _sync_navigation_state("selected_results_page", RESULTS_SECTION_OPTIONS, RESULTS_SECTION_OPTIONS[0])
    selected_results_page = cast(
        str,
        st.radio(
            "Results section",
            options=RESULTS_SECTION_OPTIONS,
            key="selected_results_page",
            horizontal=True,
            label_visibility="collapsed",
        ),
    )
    selected_results_page = _remember_navigation_state(
        "selected_results_page",
        selected_results_page,
        RESULTS_SECTION_OPTIONS,
        RESULTS_SECTION_OPTIONS[0],
        widget_rendered=True,
    )
    if selected_results_page == "Workspace Manager":
        _render_workspace_manager()
    elif selected_results_page == "CSV Lab":
        _render_dataset_explorer()
    elif selected_results_page == "Figures":
        _render_figure_explorer()
    elif selected_results_page == "Logs":
        _render_log_explorer()
    else:
        _render_debug_panel()


def _render_modularity(snapshot: dict[str, Any]) -> None:
    st.markdown("### System map")
    st.caption("Use this page when you need to answer two questions quickly: which runner should I use, and which module should I edit?")
    st.markdown(
        metric_grid_html(
            [
                ("Stages", str(snapshot["counts"]["stages"]), "Release modules"),
                ("Services", str(snapshot["counts"]["service_modules"]), "Reusable analysis helpers"),
                ("Physics", str(snapshot["counts"]["physics_modules"]), "Transport, receiver, and detection files"),
            ]
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.markdown("#### Choose the right entry point")
        st.markdown(
            "\n".join(
                [
                    "- **Dashboard** `analysis/dashboard/app.py`: use this for first-pass exploration, run setup, and output inspection.",
                    "- **Core runner** `analysis/run_core_stages.py`: use this when you are iterating on stages 1-4 or 12.",
                    "- **Pipeline runner** `analysis/run_pipeline.py`: use this for stage-specific orchestration such as the stage-9 timing suite.",
                    "- **Master runner** `analysis/run_master.py`: use this for broader analysis batches, ablation sweeps, and stage combinations.",
                ]
            )
        )
        st.markdown("#### Common edit locations")
        st.markdown(
            "\n".join(
                [
                    "- **Physics or detector logic:** `src/mc_channel`, `src/mc_receiver`, `src/mc_detection`, and `src/pipeline.py`.",
                    "- **Sweep logic and cached outputs:** `analysis/services`.",
                    "- **Stage-specific study behavior:** `analysis/stages`.",
                    "- **UI behavior only:** `analysis/dashboard`.",
                ]
            )
        )
    with right:
        st.markdown("#### How to use this page")
        st.markdown(
            "\n".join(
                [
                    "1. Start with the task you want to do: launch runs, change physics, or rebuild outputs.",
                    "2. Pick the runner or folder from the lists on this page.",
                    "3. Open the inventories below only when you need file-level ownership.",
                ]
            )
        )
        st.markdown("#### Stage split")
        st.markdown(
            "\n".join(
                [
                    "- **01 / 02A / 02B / 03 / 04:** operating-point, Hybrid HDS, device, and guard/ISI studies.",
                    "- **Stage IDs 5-7:** reserved and not part of the public runtime.",
                    "- **Stages 8-11:** sensitivity, timing, information-retention, and Hybrid summaries.",
                ]
            )
        )

    with st.expander("Show module inventory", expanded=False):
        inv_left, inv_right = st.columns(2, gap="large")
        with inv_left:
            st.markdown("##### Analysis services")
            service_df = [
                {"Module": item["module"], "Path": item["path"], "Summary": item["summary"]}
                for item in snapshot["services"]
            ]
            st.dataframe(service_df, width="stretch", hide_index=True)
        with inv_right:
            st.markdown("##### Physics modules")
            physics_df = [
                {"Module": item["module"], "Path": item["path"], "Summary": item["summary"]}
                for item in snapshot["physics"]
            ]
            st.dataframe(physics_df, width="stretch", hide_index=True)

    with st.expander("Show stage ownership", expanded=False):
        stage_df = [
            {
                "Stage": stage_display_code(entry.stage_id),
                "Title": entry.title,
                "Module": entry.module,
                "Description": entry.description,
            }
            for entry in sort_stage_entries(snapshot["stages"])
        ]
        st.dataframe(stage_df, width="stretch", hide_index=True)


def main() -> None:
    """Initialize session state, enforce bind policy, and render the selected page."""
    _enforce_dashboard_bind_guard()
    _init_state()
    _sync_theme_mode()
    _maybe_show_resume_toast()
    _consume_pending_ui_preset_state()
    _render_sidebar(sidebar_snapshot_cache())

    _sync_navigation_state("selected_dashboard_page", MAIN_SECTION_OPTIONS, MAIN_SECTION_OPTIONS[0])
    selected_dashboard_page = cast(
        str | None,
        st.segmented_control(
            "Dashboard section",
            options=MAIN_SECTION_OPTIONS,
            selection_mode="single",
            key="selected_dashboard_page",
            label_visibility="collapsed",
            width="stretch",
        ),
    )
    if selected_dashboard_page is None:
        selected_dashboard_page = _navigation_value("selected_dashboard_page", MAIN_SECTION_OPTIONS, MAIN_SECTION_OPTIONS[0])
    selected_dashboard_page = _remember_navigation_state(
        "selected_dashboard_page",
        selected_dashboard_page,
        MAIN_SECTION_OPTIONS,
        MAIN_SECTION_OPTIONS[0],
        widget_rendered=True,
    )
    previous_dashboard_page = st.session_state.get("_last_dashboard_page")
    if selected_dashboard_page != "Run setup" or previous_dashboard_page != "Run setup":
        _restore_runtime_ui_state_defaults(overwrite=True)
    global_monitor_run = cast(dict[str, Any] | None, _current_active_run()) or cast(
        dict[str, Any] | None,
        st.session_state.get("active_run"),
    )
    _render_global_run_monitor(global_monitor_run, show_stop=selected_dashboard_page != "Run setup")
    if selected_dashboard_page == "Overview":
        _render_overview(snapshot_cache())
    elif selected_dashboard_page == "Run setup":
        _render_workbench(workbench_snapshot_cache())
    elif selected_dashboard_page == "Results":
        _render_results()
    else:
        _render_modularity(system_map_snapshot_cache())

    persist_dashboard_ui_state(
        _collect_persistable_ui_state(),
        active_run=_active_run_for_persistence(),
    )
    st.session_state["_last_dashboard_page"] = selected_dashboard_page

    if st.session_state.get("launch_clean_scope_confirm"):
        _launch_clean_scope_confirmation_dialog()
    if st.session_state.get("launch_destructive_confirm"):
        _launch_destructive_confirmation_dialog()
    if st.session_state.get("launch_oect_current_confirm"):
        _launch_oect_current_confirmation_dialog()
    if st.session_state.get("launch_safety_confirm"):
        _launch_safety_confirmation_dialog()
    if st.session_state.get("launch_resume_confirm"):
        if _launch_resume_confirmation_prefers_resume_title(st.session_state.get("launch_resume_confirm")):
            _launch_resume_review_dialog()
        else:
            _launch_resume_confirmation_dialog()
    if st.session_state.get("launch_stop_confirm"):
        _stop_run_confirmation_dialog()
    if st.session_state.get("maintenance_confirm"):
        _maintenance_confirmation_dialog()


if __name__ == "__main__":
    main()
