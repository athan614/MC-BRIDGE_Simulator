"""Stage 2: limit of detection and receiver metrics versus distance.

Public distance grids are in micrometres and LoD is reported as released
molecules per symbol at the configured target SER. The executor keeps the LoD
search, fixed-Nm distance sweep, and CTRL branch artifacts aligned so downstream
plots never combine different operating points implicitly.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import multiprocessing as mp
import queue as pyqueue
import threading
import time
from concurrent.futures import Future, TimeoutError, as_completed
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Set, Union, cast

import numpy as np
import pandas as pd

from analysis.common.run_transcript import get_active_recorder
from analysis.services import lod as lod_service
from analysis.services import stage_results
from analysis.services.lod_qualification import (
    lod_qualification_audit_defaults,
    resolve_lod_qualification_settings,
)
from analysis.services.lod_search import lod_search_hash_config, rho_audit_defaults
from analysis.stages.base import core_stage
from analysis.stages.runtime import AnalysisStageContext, close_progress


def _lod_result_columns() -> List[str]:
    """Stable Stage-2A LoD CSV schema shared by normal, skipped, and failure rows."""
    columns: List[str] = [
        "distance_um",
        "lod_nm",
        "ser_at_lod",
        "lod_config_hash",
        "correlation_mode",
        "data_rate_bps",
        "data_rate_ci_low",
        "data_rate_ci_high",
        "symbol_period_s",
        "isi_enabled",
        "isi_memory_symbols",
        "decision_window_s",
        "isi_overlap_ratio",
        "use_ctrl",
        "mode",
        "noise_sigma_I_diff",
        "noise_sigma_thermal",
        "noise_sigma_flicker",
        "noise_sigma_drift",
        "noise_thermal_fraction",
        "noise_sigma_I_diff_measured",
        "noise_sigma_thermal_measured",
        "noise_sigma_flicker_measured",
        "noise_sigma_drift_measured",
        "noise_thermal_fraction_measured",
        "noise_sigma_I_diff_is_measured",
        "noise_sigma_thermal_is_measured",
        "noise_sigma_flicker_is_measured",
        "noise_sigma_drift_is_measured",
        "noise_thermal_fraction_is_measured",
        "I_dc_used_A",
        "V_g_bias_V_used",
        "gm_S",
        "C_tot_F",
    ]
    columns.extend(rho_audit_defaults().keys())
    columns.extend(lod_qualification_audit_defaults().keys())
    columns.extend(
        [
            "actual_progress",
            "skipped_reason",
            "lod_trace",
            "lod_time_search_wall_s",
            "lod_time_calibration_s",
            "lod_time_simulation_s",
            "lod_time_downstep_s",
            "lod_time_overhead_s",
            "lod_time_total_s",
            "lod_time_validation_s",
            "lod_time_sigma_s",
            "lod_time_search_iterations",
            "lod_seeds_simulated",
            "lod_found",
            "best_seen_ser",
            "lod_nm_ceiling",
            "error",
            "timeout_cancelled",
            "lod_nm_search",
        ]
    )
    return columns


def load_existing(context: AnalysisStageContext, backend: Any) -> None:
    """Load previously generated Stage-2 outputs for downstream stages."""
    print("[stage] Stage 2 (LoD/distance metrics) disabled via --run-stages; skipping.")
    context.df_lod, lod_source_path = stage_results.load_existing_lod_dataframe(
        context.data_dir,
        context.mode,
        context.suffix,
        context.use_ctrl_flag,
    )
    context.df_lod = stage_results.filter_dataframe_by_correlation_mode(context.df_lod, context.corr_mode)
    if not context.df_lod.empty and lod_source_path is not None:
        print(
            f"↩️  Loaded {len(context.df_lod)} LoD row(s) from {lod_source_path.name} "
            f"for use_ctrl={context.use_ctrl_flag}."
        )
    else:
        print(
            f"ℹ️  No existing LoD CSV found for use_ctrl={context.use_ctrl_flag}; "
            "downstream stages will use config fallbacks."
        )


def _start_drain_thread(
    bar: Any,
    progress_queue: Any,
    *,
    transcript_key: Any | None = None,
    transcript_label: str | None = None,
    transcript_total: int | None = None,
):
    stop = threading.Event()
    recorder = get_active_recorder()
    if recorder is not None and bar is None and transcript_key is not None and transcript_total is not None:
        recorder.create_task(
            transcript_key,
            int(transcript_total),
            transcript_label or str(transcript_key),
            "dist",
            ("stage", "02A", "lod"),
            stage_id=2,
        )

    def _drain() -> None:
        while not stop.is_set():
            try:
                inc = progress_queue.get(timeout=0.25)
                if inc is None:
                    break
                if bar is not None:
                    bar.update(int(inc))
                if recorder is not None and bar is None and transcript_key is not None:
                    recorder.update_task(transcript_key, int(inc), transcript_label, stage_id=2)
            except pyqueue.Empty:
                pass
            except (BrokenPipeError, EOFError, OSError):
                break

    thread = threading.Thread(target=_drain, daemon=True)
    thread.start()
    return thread, stop


def _choose_seeds_for_distance(
    distance_um: float,
    all_seeds: List[int],
    lod_num_seeds_arg: Optional[Union[int, str]],
) -> List[int]:
    """Auto-tune LoD search seed count based on distance."""
    if lod_num_seeds_arg is None:
        return all_seeds
    if isinstance(lod_num_seeds_arg, str):
        if "," in lod_num_seeds_arg:
            try:
                if lod_num_seeds_arg.count(",") == 1 and all(x.isdigit() for x in lod_num_seeds_arg.split(",")):
                    min_seeds, max_seeds = map(int, lod_num_seeds_arg.split(","))
                    ratio = min(1.0, max(0.0, (distance_um - 25) / (200 - 25)))
                    seed_count = int(min_seeds + ratio * (max_seeds - min_seeds))
                    return all_seeds[:seed_count]
                for rule in lod_num_seeds_arg.split(","):
                    if ":" not in rule:
                        continue
                    condition, count_str = rule.split(":")
                    count = int(count_str)
                    if condition.startswith("<=") and distance_um <= float(condition[2:]):
                        return all_seeds[:count]
                    if condition.startswith(">=") and distance_um >= float(condition[2:]):
                        return all_seeds[:count]
                    if condition.startswith(">") and distance_um > float(condition[1:]):
                        return all_seeds[:count]
                    if condition.startswith("<") and distance_um < float(condition[1:]):
                        return all_seeds[:count]
                return all_seeds[:8]
            except Exception:
                return all_seeds[:8]
        try:
            return all_seeds[: int(lod_num_seeds_arg)]
        except Exception:
            return all_seeds
    return all_seeds[: int(lod_num_seeds_arg)]


def _expected_lod_resume_hash(
    backend: Any,
    cfg_base: Dict[str, Any],
    *,
    distance_um: float,
    seeds: Sequence[int],
    target_ser: float,
    args: Any,
) -> Optional[str]:
    """Build the Stage-2 LoD fingerprint used by the worker before search."""
    if not hasattr(backend, "_lod_config_hash"):
        return None
    try:
        cfg_hash = deepcopy(cfg_base)
        cfg_hash.setdefault("pipeline", {})
        cfg_hash["pipeline"]["distance_um"] = float(distance_um)

        calculate_ts = getattr(backend, "calculate_dynamic_symbol_period", None)
        enforce_window = getattr(backend, "_enforce_min_window", None)
        if callable(calculate_ts) and callable(enforce_window):
            ts_dyn = float(calculate_ts(float(distance_um), cfg_hash))
            cfg_hash["pipeline"]["symbol_period_s"] = ts_dyn
            min_win = float(enforce_window(cfg_hash, ts_dyn))
            cfg_hash["pipeline"]["time_window_s"] = max(float(cfg_hash["pipeline"].get("time_window_s", 0.0)), min_win)
            cfg_hash.setdefault("detection", {})
            cfg_hash["detection"]["decision_window_s"] = min_win

        freeze_fn = getattr(backend, "_get_distance_freeze_payload", None)
        freeze_payload = freeze_fn(cfg_base, float(distance_um), keep_window=False) if callable(freeze_fn) else None
        if freeze_payload:
            cfg_hash["pipeline"]["_frozen_noise"] = deepcopy(freeze_payload)
            cfg_hash["_prefer_distance_freeze"] = True
        else:
            cfg_hash["pipeline"].pop("_frozen_noise", None)
            cfg_hash.pop("_prefer_distance_freeze", None)

        if args is not None and getattr(args, "lod_seq_len", None):
            cfg_hash["pipeline"]["sequence_length"] = int(getattr(args, "lod_seq_len"))
        if args is not None:
            cfg_hash["pipeline"]["lod_nm_max"] = int(getattr(args, "lod_max_nm", 1000000))
        qualification = resolve_lod_qualification_settings(cfg_hash, args=args)
        if qualification.enabled:
            cfg_hash["_lod_qualification_resume_settings"] = qualification.to_fingerprint()
        search_seeds = [int(seed) for seed in seeds]
        return str(backend._lod_config_hash(lod_search_hash_config(cfg_hash, search_seeds), float(target_ser), search_seeds))
    except Exception:
        return None


def _lod_row_lacks_a_later_step(row: Any) -> bool:
    """True for a LoD row in which a later step had no result (full-seed validation: no LoD
    is reported and lod_nm_search holds the search value; noise decomposition: the LoD is
    kept without the noise fields); resume computes such a distance again."""
    try:
        reason = row.get("skipped_reason", "")
    except Exception:
        return False
    return isinstance(reason, str) and "_no_result" in reason


def _lod_state_matches_resume_hash(
    backend: Any,
    *,
    mode: str,
    distance_um: float,
    use_ctrl: bool,
    corr_mode: str,
    expected_hash: Optional[str],
) -> bool:
    """Return true when the done LoD state was produced by this run fingerprint."""
    if not expected_hash or not hasattr(backend, "_lod_state_load"):
        return False
    try:
        compose = getattr(backend, "_compose_correlation_cache_tag", None)
        cache_tag = compose(f"d{int(distance_um)}um", corr_mode) if callable(compose) else None
        state = backend._lod_state_load(mode, float(distance_um), bool(use_ctrl), cache_tag)
    except Exception:
        return False
    if not isinstance(state, dict) or not bool(state.get("done")):
        return False
    return str(state.get("config_hash", "")) == str(expected_hash)


def _lod_csv_row_matches_resume_hash(row: Any, expected_hash: Optional[str], state_matches: bool) -> bool:
    """Gate CSV resume skips on the durable LoD fingerprint when available."""
    # A matching checkpoint can speed up recomputation, but it cannot certify a
    # separate CSV artifact. The CSV row itself must carry the current hash.
    if not expected_hash:
        return False
    try:
        row_hash = row.get("lod_config_hash", None)
    except Exception:
        row_hash = None
    if row_hash is None or pd.isna(row_hash):
        return False
    return str(row_hash) == str(expected_hash)


def _drop_lod_resume_retry_distances(
    df: Optional[pd.DataFrame],
    distances: Set[int],
    *,
    use_ctrl: Optional[bool] = None,
) -> pd.DataFrame:
    """Remove prior LoD rows for distances that this run must recompute."""
    if df is None or df.empty or not distances or "distance_um" not in df.columns:
        return pd.DataFrame() if df is None else df
    dist_values = pd.to_numeric(df["distance_um"], errors="coerce").round()
    retry_mask = dist_values.isin({int(distance) for distance in distances})
    if use_ctrl is not None and "use_ctrl" in df.columns:
        ctrl_values = df["use_ctrl"].map(
            lambda value: value
            if isinstance(value, bool)
            else str(value).strip().lower() in {"1", "true", "t", "yes", "y"}
        )
        retry_mask = retry_mask & (ctrl_values == bool(use_ctrl))
    keep_mask = ~retry_mask
    return df.loc[keep_mask].copy()


def _lod_resume_canonical_purge_distances(
    retry_distances: Set[int],
    scheduled_distances: Sequence[int],
) -> Set[int]:
    """Canonical rows for recomputed LoD distances must not survive merge fallback."""
    return {int(distance) for distance in retry_distances}.union(
        {int(distance) for distance in scheduled_distances}
    )


def _lod_resume_seed_progress(
    backend: Any,
    *,
    mode: str,
    distance_um: float,
    use_ctrl: bool,
    corr_mode: str,
    seeds: Sequence[int],
) -> int:
    """Count cached LoD search seed jobs represented by the current checkpoint."""
    if not hasattr(backend, "_lod_state_load") or not hasattr(backend, "read_seed_cache"):
        return 0
    try:
        compose = getattr(backend, "_compose_correlation_cache_tag", None)
        cache_tag = compose(f"d{int(distance_um)}um", corr_mode) if callable(compose) else None
        state = backend._lod_state_load(mode, float(distance_um), bool(use_ctrl), cache_tag)
    except Exception:
        return 0
    if not isinstance(state, dict):
        return 0
    config_hash = state.get("config_hash")
    tested = state.get("tested")
    if not config_hash or not isinstance(tested, dict):
        return 0

    completed = 0
    for nm_key in tested.keys():
        try:
            nm_value = int(float(nm_key))
        except (TypeError, ValueError):
            continue
        for seed in seeds:
            try:
                cached = backend.read_seed_cache(
                    mode,
                    "lod_search",
                    nm_value,
                    int(seed),
                    bool(use_ctrl),
                    cache_tag=cache_tag,
                )
            except Exception:
                continue
            if isinstance(cached, dict) and str(cached.get("__lod_seed_cache_hash", "")) == str(config_hash):
                completed += 1
    return completed


def _lod_failure_result(
    dist: int,
    *,
    mode: str,
    use_ctrl: bool,
    corr_mode: str,
    estimated_progress: int,
    cfg: Dict[str, Any],
    skipped_reason: str,
    error: Optional[str] = None,
    timeout_cancelled: Optional[bool] = None,
) -> Dict[str, Any]:
    """Return a Stage-2A failure row with the same audit fields as normal LoD rows."""
    pipeline = cfg.get("pipeline", {}) if isinstance(cfg, dict) else {}
    def _as_float(value: Any, default: float = float("nan")) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    try:
        lod_ceiling = int(pipeline.get("lod_nm_max", cfg.get("lod_max_nm", 1000000)))
    except Exception:
        lod_ceiling = 1000000
    result: Dict[str, Any] = {
        "distance_um": dist,
        "lod_nm": float("nan"),
        "ser_at_lod": float("nan"),
        "lod_config_hash": "",
        "correlation_mode": corr_mode,
        "data_rate_bps": float("nan"),
        "data_rate_ci_low": float("nan"),
        "data_rate_ci_high": float("nan"),
        "symbol_period_s": _as_float(pipeline.get("symbol_period_s", float("nan"))),
        "isi_enabled": bool(pipeline.get("enable_isi", False)),
        "isi_memory_symbols": int(pipeline.get("isi_memory_symbols", 0)) if pipeline.get("enable_isi", False) else 0,
        "decision_window_s": _as_float(cfg.get("detection", {}).get("decision_window_s", float("nan"))) if isinstance(cfg, dict) else float("nan"),
        "isi_overlap_ratio": float("nan"),
        "use_ctrl": bool(use_ctrl),
        "mode": mode,
        "noise_sigma_I_diff": float("nan"),
        "noise_sigma_thermal": float("nan"),
        "noise_sigma_flicker": float("nan"),
        "noise_sigma_drift": float("nan"),
        "noise_thermal_fraction": float("nan"),
        "noise_sigma_I_diff_measured": float("nan"),
        "noise_sigma_thermal_measured": float("nan"),
        "noise_sigma_flicker_measured": float("nan"),
        "noise_sigma_drift_measured": float("nan"),
        "noise_thermal_fraction_measured": float("nan"),
        "noise_sigma_I_diff_is_measured": False,
        "noise_sigma_thermal_is_measured": False,
        "noise_sigma_flicker_is_measured": False,
        "noise_sigma_drift_is_measured": False,
        "noise_thermal_fraction_is_measured": False,
        "I_dc_used_A": float("nan"),
        "V_g_bias_V_used": float("nan"),
        "gm_S": float("nan"),
        "C_tot_F": float("nan"),
        "actual_progress": int(estimated_progress),
        "skipped_reason": skipped_reason,
        "lod_trace": "",
        "lod_time_search_wall_s": 0.0,
        "lod_time_calibration_s": 0.0,
        "lod_time_simulation_s": 0.0,
        "lod_time_downstep_s": 0.0,
        "lod_time_overhead_s": 0.0,
        "lod_time_total_s": 0.0,
        "lod_time_validation_s": 0.0,
        "lod_time_sigma_s": 0.0,
        "lod_time_search_iterations": 0,
        "lod_seeds_simulated": 0,
        "lod_found": False,
        "best_seen_ser": float("nan"),
        "lod_nm_ceiling": int(lod_ceiling),
        "error": "",
        "timeout_cancelled": False,
        "lod_nm_search": float("nan"),
    }
    result.update(rho_audit_defaults())
    try:
        settings = resolve_lod_qualification_settings(cfg)
        result.update(lod_qualification_audit_defaults(enabled=settings.enabled))
    except (TypeError, ValueError):
        result.update(lod_qualification_audit_defaults())
    if error:
        result["error"] = error
    if timeout_cancelled is not None:
        result["timeout_cancelled"] = bool(timeout_cancelled)
    return result


def execute(context: AnalysisStageContext, backend: Any) -> None:
    """Run Stage 2 for a single modulation mode."""
    args = context.args
    cfg = context.cfg
    mode = context.mode
    data_dir = context.data_dir
    suffix = context.suffix
    pm = context.pm
    use_ctrl = bool(cfg["pipeline"].get("use_control_channel", True))

    print("\n2. Building LoD vs distance curve.")
    d_run = [int(x) for x in context.lod_distance_grid]
    lod_csv, lod_csv_branch, lod_csv_other = stage_results.stage_csv_paths("lod", data_dir, mode, suffix, use_ctrl)
    lod_results_path = lod_csv if not args.ablation_parallel else lod_csv_branch
    context.lod_results_path = lod_results_path
    if context.force_lod_analytic:
        cfg["_force_analytic_noise"] = True
    stage_results.flush_staged_rows(lod_csv_branch)
    pm.set_status(mode=mode, sweep="LoD vs distance")
    pool = backend.global_pool.get_pool(max_workers=context.max_workers)

    existing_lod_branch_raw = stage_results.ensure_ablation_branch(
        "lod",
        lod_csv,
        lod_csv_branch,
        use_ctrl,
        bool(args.resume),
        stage_results.dedupe_lod_dataframe,
    )
    existing_lod_branch = stage_results.filter_dataframe_by_correlation_mode(existing_lod_branch_raw, context.corr_mode)
    if not existing_lod_branch_raw.empty and existing_lod_branch.empty:
        print(f"↻  LoD resume cache ignored for correlation_mode={context.corr_mode}; rebuilding branch CSV.")
        stage_results.clear_csv_with_metadata(lod_csv_branch)

    target_ser = 0.01
    estimated_per_distance = args.num_seeds * 8 + args.num_seeds + 5
    done_distances: set[int] = set()
    failed_distances: set[int] = set()
    stale_csv_distances: set[int] = set()
    retry_lod_distances: set[int] = set()

    df_prev: Optional[pd.DataFrame] = None
    if args.resume:
        df_prev = existing_lod_branch.copy()
        if df_prev.empty and lod_csv_branch.exists():
            try:
                df_prev = stage_results.read_current_transport_csv(lod_csv_branch)
                df_prev = stage_results.filter_dataframe_by_correlation_mode(df_prev, context.corr_mode)
            except Exception as exc:
                print(f"⚠️  Could not read per-ablation LoD CSV ({exc}); will fall back to canonical if available.")
                df_prev = pd.DataFrame()
        if df_prev.empty and lod_csv.exists():
            try:
                df_prev = stage_results.read_current_transport_csv(lod_csv)
                if "use_ctrl" in df_prev.columns:
                    df_prev = df_prev[df_prev["use_ctrl"] == use_ctrl]
                df_prev = stage_results.filter_dataframe_by_correlation_mode(df_prev, context.corr_mode)
                df_prev = stage_results.dedupe_lod_dataframe(cast(pd.DataFrame, df_prev))
            except Exception as exc:
                print(f"⚠️  Could not read existing LoD CSV ({exc}); will recompute all distances")
                df_prev = pd.DataFrame()

        if not df_prev.empty and {"lod_nm", "distance_um"}.issubset(df_prev.columns):
            for _, row in df_prev.iterrows():
                dist = int(row["distance_um"])
                lod_nm = row.get("lod_nm", np.nan)
                seeds_for_lod = _choose_seeds_for_distance(float(dist), context.seeds, args.lod_num_seeds)
                expected_hash = _expected_lod_resume_hash(
                    backend,
                    cfg,
                    distance_um=float(dist),
                    seeds=seeds_for_lod,
                    target_ser=target_ser,
                    args=args,
                )
                state_matches = _lod_state_matches_resume_hash(
                    backend,
                    mode=mode,
                    distance_um=float(dist),
                    use_ctrl=use_ctrl,
                    corr_mode=context.corr_mode,
                    expected_hash=expected_hash,
                )
                if pd.notna(lod_nm) and float(lod_nm) > 0 and not _lod_row_lacks_a_later_step(row):
                    ser_ok = True
                    if "ser_at_lod" in df_prev.columns:
                        ser = row.get("ser_at_lod", np.nan)
                        if pd.notna(ser):
                            ser_ok = float(ser) <= 0.01
                    hash_ok = _lod_csv_row_matches_resume_hash(row, expected_hash, state_matches)
                    if ser_ok and hash_ok:
                        done_distances.add(dist)
                    else:
                        failed_distances.add(dist)
                        retry_lod_distances.add(dist)
                        if ser_ok and not hash_ok:
                            stale_csv_distances.add(dist)
                else:
                    failed_distances.add(dist)
                    retry_lod_distances.add(dist)

            if done_distances:
                print(f"↩️  Resume: {len(done_distances)} LoD distance(s) already complete: {sorted(done_distances)} um")
            if stale_csv_distances:
                print(
                    f"🔄  Resume: {len(stale_csv_distances)} LoD CSV row(s) have stale or missing fingerprints: "
                    f"{sorted(stale_csv_distances)} um"
                )
            if failed_distances:
                print(f"🔄  Resume: {len(failed_distances)} LoD distance(s) need retry: {sorted(failed_distances)} um")
            if failed_distances and args.lod_skip_retry:
                accepted_failures = set(failed_distances) - set(stale_csv_distances)
                if accepted_failures:
                    print(f"🔄  --lod-skip-retry: accepting failures for {sorted(accepted_failures)} um.")
                    done_distances.update(accepted_failures)
                    failed_distances.difference_update(accepted_failures)
                    retry_lod_distances.difference_update(accepted_failures)
                if stale_csv_distances:
                    print(
                        f"🔄  --lod-skip-retry: not accepting stale successful LoD row(s) without current fingerprints: "
                        f"{sorted(stale_csv_distances)} um"
                    )
        elif args.resume and not df_prev.empty:
            print("ℹ️  Existing LoD CSV has no 'lod_nm' column; will recompute all distances.")

    existing_lod_branch_for_merge = _drop_lod_resume_retry_distances(
        existing_lod_branch,
        retry_lod_distances,
        use_ctrl=use_ctrl,
    )
    df_prev_for_history = _drop_lod_resume_retry_distances(
        df_prev,
        retry_lod_distances,
        use_ctrl=use_ctrl,
    )

    lod_history_points: List[Dict[str, Any]] = []
    lod_service.extend_history_with_lod_rows(lod_history_points, existing_lod_branch_for_merge)
    lod_service.extend_history_with_lod_rows(lod_history_points, df_prev_for_history)
    lod_history_points.extend(lod_service.load_lod_history_cache(backend.project_root, mode, use_ctrl, suffix))

    d_run_work = [int(d) for d in d_run if int(d) not in done_distances]
    context.lod_jobs = len(d_run) * estimated_per_distance
    if context.hierarchy_supported:
        context.lod_key = context.lod_key or ("sweep", mode, "LoD")
        lod_bar = pm.task(total=context.lod_jobs, description="LoD vs distance", parent=context.mode_key, key=context.lod_key, kind="sweep")
        if hasattr(pm, "update_total") and context.overall is not None:
            pm.update_total(
                key=context.overall_key,
                total=context.ser_jobs + context.lod_jobs + context.dist_jobs + context.hds_jobs + context.device_jobs + context.isi_jobs,
                label=f"Overall ({mode})",
                kind="overall",
            )
    else:
        lod_bar = None

    manager = mp.Manager()
    progress_queues: Dict[int, Any] = {}
    drainers: Dict[int, Any] = {}
    distance_bars: Dict[int, Any] = {}
    dist_totals: Dict[int, int] = {}

    for d_um in d_run:
        dist_progress_key = ("dist", mode, "LoD", float(d_um))
        if context.hierarchy_supported:
            dist_bar = pm.task(
                total=estimated_per_distance,
                description=f"LoD @ {float(d_um):.0f}μm",
                parent=context.lod_key,
                key=dist_progress_key,
                kind="dist",
            )
        else:
            dist_bar = None
        distance_bars[int(d_um)] = dist_bar
        dist_totals[int(d_um)] = estimated_per_distance

        if int(d_um) in done_distances:
            if dist_bar:
                dist_bar.update(estimated_per_distance)
                dist_bar.close()
            continue

        if args.resume and dist_bar:
            seeds_for_lod = _choose_seeds_for_distance(float(d_um), context.seeds, args.lod_num_seeds)
            prefilled = min(
                estimated_per_distance,
                _lod_resume_seed_progress(
                    backend,
                    mode=mode,
                    distance_um=float(d_um),
                    use_ctrl=use_ctrl,
                    corr_mode=context.corr_mode,
                    seeds=seeds_for_lod,
                ),
            )
            if prefilled > 0:
                dist_bar.update(prefilled)

        queue_obj = manager.Queue(maxsize=1000)
        progress_queues[int(d_um)] = queue_obj
        drainers[int(d_um)] = _start_drain_thread(
            dist_bar,
            queue_obj,
            transcript_key=("dist", mode, "LoD", float(d_um)),
            transcript_label=f"LoD @ {float(d_um):.0f}um",
            transcript_total=estimated_per_distance,
        )

    pending: Set[Future] = set()
    fut2dist: Dict[Future, int] = {}
    fut2wid: Dict[Future, int] = {}
    fut2start: Dict[Future, float] = {}
    next_idx = 0
    last_lod_guess: Optional[int] = None
    default_batch = context.max_workers
    requested_batch_size = max(1, int(getattr(args, "lod_distance_concurrency", default_batch)))
    batch_size = min(requested_batch_size, max(1, context.max_workers))
    warmup_count = max(0, int(getattr(args, "lod_distance_warmup_count", 0)))
    lod_results: List[Dict[str, Any]] = []
    timeout_s = float(getattr(args, "lod_distance_timeout_s", 7200.0))
    d_run_work_with_queues = [distance for distance in d_run_work if distance in progress_queues]
    worker_slot_count = max(1, min(context.max_workers, batch_size, max(1, len(d_run_work_with_queues))))
    worker_scope = (mode, "ctrl_on" if use_ctrl else "ctrl_off")

    def _worker_key(worker_id: int) -> tuple[str, str, str, int]:
        return ("worker", worker_scope[0], worker_scope[1], int(worker_id))

    def _worker_display(worker_id: int) -> str:
        return f"{mode} | {'CTRL on' if use_ctrl else 'CTRL off'} | Worker {worker_id:02d}"

    def _worker_update(worker_id: int, label: str) -> None:
        if hasattr(pm, "worker_update"):
            pm.worker_update(
                worker_id,
                label,
                worker_key=_worker_key(worker_id),
                worker_display=_worker_display(worker_id),
            )

    def _active_batch_limit() -> int:
        if warmup_count > 0 and next_idx < min(warmup_count, len(d_run_work_with_queues)):
            return 1
        return batch_size

    worker_bars: Dict[int, Any] = {}
    worker_task_keys: Dict[int, tuple[str, str, str, int]] = {}
    if context.hierarchy_supported:
        for worker_id in range(worker_slot_count):
            task_key = _worker_key(worker_id)
            worker_task_keys[worker_id] = task_key
            worker_bars[worker_id] = pm.task(
                total=estimated_per_distance,
                description=f"Worker {worker_id:02d}",
                parent=context.lod_key,
                key=task_key,
                kind="worker",
            )

    def _submit_one(dist: int, wid_hint: int) -> None:
        nonlocal last_lod_guess
        worker_id = wid_hint % max(1, worker_slot_count)
        _worker_update(worker_id, f"Stage 02 LoD | {mode} | {'CTRL on' if use_ctrl else 'CTRL off'} | d={dist} um")
        queue_obj = progress_queues[dist]
        seeds_for_lod = _choose_seeds_for_distance(float(dist), context.seeds, args.lod_num_seeds)
        args.full_seeds = context.seeds

        nm_min_cfg = int(cfg["pipeline"].get("lod_nm_min", 50))
        nm_max_cfg = int(cfg.get("pipeline", {}).get("lod_nm_max", cfg.get("lod_max_nm", 1000000)))
        hist_guess, hist_bracket = lod_service.predict_lod_from_history(
            float(dist),
            lod_history_points,
            target_ser,
            nm_min_cfg,
            nm_max_cfg,
        )

        warm_guess: Optional[int] = None
        warm_bracket: Optional[tuple[int, int]] = None
        if hist_guess is not None:
            warm_guess = int(max(nm_min_cfg, min(nm_max_cfg, round(hist_guess))))
            bracket = hist_bracket or lod_service.default_bracket_from_guess(hist_guess, float(dist), nm_min_cfg, nm_max_cfg)
            warm_bracket = (int(bracket[0]), int(bracket[1]))
            print(f"    [warm] {dist}μm history fit → Nm≈{warm_guess} bracket {warm_bracket[0]}-{warm_bracket[1]}")
        elif last_lod_guess:
            warm_guess = int(last_lod_guess)
            warm_bracket = lod_service.default_bracket_from_guess(warm_guess, float(dist), nm_min_cfg, nm_max_cfg)

        if warm_bracket is not None:
            lower_bound, upper_bound = warm_bracket
            lower_bound = max(nm_min_cfg, int(lower_bound))
            upper_bound = min(nm_max_cfg, int(upper_bound))
            if lower_bound >= upper_bound:
                lower_bound, upper_bound = lod_service.default_bracket_from_guess(
                    warm_guess or nm_min_cfg,
                    float(dist),
                    nm_min_cfg,
                    nm_max_cfg,
                )
            warm_bracket = (int(lower_bound), int(upper_bound))

        enable_analytic = bool(getattr(args, "analytic_lod_bracket", False))
        if not enable_analytic and hist_bracket and context.canonical_mode in ("MoSK", "CSK"):
            enable_analytic = True

        future = pool.submit(
            backend.process_distance_for_lod,
            float(dist),
            cfg,
            seeds_for_lod,
            target_ser,
            args.debug_calibration,
            queue_obj,
            args.resume,
            args,
            warm_lod_guess=warm_guess,
            warm_bracket=warm_bracket,
            force_analytic_bracket=enable_analytic,
        )
        pending.add(future)
        fut2dist[future] = dist
        fut2wid[future] = worker_id
        fut2start[future] = time.time()

    while next_idx < len(d_run_work_with_queues) and len(pending) < _active_batch_limit():
        _submit_one(int(d_run_work_with_queues[next_idx]), next_idx)
        next_idx += 1

    while pending:
        forced_timeout = False
        try:
            done_future = next(as_completed(pending, timeout=timeout_s if (timeout_s and timeout_s > 0) else None))
        except TimeoutError:
            now = time.time()
            timed_out = [
                future
                for future in pending
                if timeout_s and timeout_s > 0 and (now - fut2start.get(future, now)) >= timeout_s
            ]
            if not timed_out:
                print(f"⚠️  LoD timeout in top-up scheduler (timeout={timeout_s}s), continuing...")
                continue
            done_future = min(timed_out, key=lambda future: fut2start.get(future, now))
            forced_timeout = True

        pending.remove(done_future)
        dist = fut2dist.pop(done_future)
        worker_id = fut2wid.pop(done_future, 0)
        fut2start.pop(done_future, None)

        res: Dict[str, Any] = {}
        try:
            if forced_timeout:
                cancelled = done_future.cancel()
                if not cancelled:
                    print(
                        f"⚠️  LoD timeout future at {dist}μm is already running; "
                        "restarting worker pool and requeueing other active distances"
                    )
                    stalled_futures = sorted(
                        list(pending),
                        key=lambda future: fut2start.get(future, time.time()),
                    )
                    requeue_distances: List[int] = []
                    seen_requeue: Set[int] = set()
                    for stalled_future in stalled_futures:
                        stalled_dist = fut2dist.pop(stalled_future, None)
                        stalled_worker = fut2wid.pop(stalled_future, 0)
                        fut2start.pop(stalled_future, None)
                        stalled_future.cancel()
                        _worker_update(stalled_worker, "idle")
                        if stalled_dist is not None and stalled_dist not in seen_requeue:
                            seen_requeue.add(stalled_dist)
                            requeue_distances.append(int(stalled_dist))
                    pending.clear()
                    try:
                        backend.global_pool.force_kill()
                    except Exception as kill_err:
                        print(f"⚠️  LoD worker-pool restart raised {kill_err!r}; continuing with a fresh pool")
                    pool = backend.global_pool.get_pool(max_workers=context.max_workers)
                    if requeue_distances:
                        d_run_work_with_queues[next_idx:next_idx] = requeue_distances
                        print(f"↻  Requeued LoD distances after timeout restart: {requeue_distances}")
                print(f"⚠️  LoD timeout at {dist}μm (mode={mode}, use_ctrl={use_ctrl}, timeout={timeout_s}s), skipping")
                res = _lod_failure_result(
                    dist,
                    mode=mode,
                    use_ctrl=use_ctrl,
                    corr_mode=context.corr_mode,
                    estimated_progress=estimated_per_distance,
                    cfg=cfg,
                    skipped_reason="timeout",
                    timeout_cancelled=cancelled,
                )
            else:
                res = done_future.result(timeout=1.0)
                res["actual_progress"] = res.get("actual_progress", estimated_per_distance)
                if res and not pd.isna(res.get("lod_nm", np.nan)):
                    last_lod_guess = int(res["lod_nm"])
                trace_entries = res.get("lod_trace", [])
                normalized_trace = lod_service.normalize_lod_trace_entries(
                    float(res.get("distance_um", dist)),
                    trace_entries if isinstance(trace_entries, list) else [],
                    target_ser,
                )
                if normalized_trace:
                    lod_history_points.extend(normalized_trace)
                    lod_service.append_lod_history_cache(
                        backend.project_root,
                        mode,
                        use_ctrl,
                        suffix,
                        normalized_trace,
                        json_safe_fn=backend._json_safe,
                    )
                res.pop("lod_trace", None)
        except TimeoutError:
            print(f"⚠️  LoD timeout at {dist}μm (mode={mode}, use_ctrl={use_ctrl}, timeout={timeout_s}s), skipping")
            res = _lod_failure_result(
                dist,
                mode=mode,
                use_ctrl=use_ctrl,
                corr_mode=context.corr_mode,
                estimated_progress=estimated_per_distance,
                cfg=cfg,
                skipped_reason="timeout",
                timeout_cancelled=False,
            )
        except Exception as exc:
            print(f"💥 Distance processing failed for {dist}μm: {exc}")
            res = _lod_failure_result(
                dist,
                mode=mode,
                use_ctrl=use_ctrl,
                corr_mode=context.corr_mode,
                estimated_progress=estimated_per_distance,
                cfg=cfg,
                skipped_reason="distance_processing_failed",
                error=str(exc),
            )
        finally:
            _worker_update(worker_id, "idle")
            actual_total = res.get("actual_progress", estimated_per_distance)
            if context.hierarchy_supported and worker_id in worker_bars:
                pm.update_total(
                    key=worker_task_keys.get(worker_id, _worker_key(worker_id)),
                    total=actual_total,
                    label=f"Worker {worker_id:02d}",
                    kind="worker",
                    parent=None,
                )
                worker_bars[worker_id].update(actual_total)
            try:
                queue_cleanup = progress_queues.get(dist)
                if queue_cleanup is not None:
                    try:
                        queue_cleanup.put_nowait(None)
                    except Exception:
                        pass
                _, stop_evt = drainers.get(dist, (None, None))
                if stop_evt is not None:
                    stop_evt.set()
            except Exception:
                pass

        if res:
            stage_results.append_row_atomic(lod_csv_branch, res, _lod_result_columns())
        lod_results.append(res)

        if res and not pd.isna(res.get("lod_nm", np.nan)):
            incomplete = f" (without: {res['skipped_reason']})" if _lod_row_lacks_a_later_step(res) else ""
            print(f"  [{len(lod_results)}/{len(d_run_work_with_queues)}] {dist}μm done: LoD={res['lod_nm']:.0f} molecules{incomplete}")
        elif res and _lod_row_lacks_a_later_step(res) and not pd.isna(res.get("lod_nm_search", np.nan)):
            print(
                f"  ⚠️  [{len(lod_results)}/{len(d_run_work_with_queues)}] {dist}μm: no validated LoD; "
                f"the search gave {res['lod_nm_search']:.0f} molecules ({res['skipped_reason']})"
            )
        else:
            print(f"  ⚠️  [{len(lod_results)}/{len(d_run_work_with_queues)}] {dist}μm failed")

        if dist in distance_bars:
            bar = distance_bars[dist]
            actual_total = res.get("actual_progress", estimated_per_distance)
            current_dist_key = ("dist", mode, "LoD", float(dist))
            if context.hierarchy_supported and bar and hasattr(pm, "update_total"):
                pm.update_total(
                    key=current_dist_key,
                    total=actual_total,
                    label=f"LoD @ {dist:.0f}μm",
                    kind="dist",
                    parent=context.lod_key,
                )
                dist_totals[dist] = actual_total
                if lod_bar and hasattr(pm, "update_total"):
                    new_lod_total = sum(dist_totals.values())
                    pm.update_total(
                        key=context.lod_key,
                        total=new_lod_total,
                        label="LoD vs distance",
                        kind="sweep",
                        parent=context.mode_key,
                    )
                    if context.overall_key:
                        original_lod_estimate = len(d_run_work_with_queues) * estimated_per_distance
                        lod_diff = new_lod_total - original_lod_estimate
                        if abs(lod_diff) > 0:
                            new_overall_total = (
                                context.ser_jobs
                                + new_lod_total
                                + context.dist_jobs
                                + context.hds_jobs
                                + context.device_jobs
                                + context.isi_jobs
                            )
                            pm.update_total(
                                key=context.overall_key,
                                total=new_overall_total,
                                label=f"Overall ({mode})",
                                kind="overall",
                            )
            if bar:
                remaining = max(0, actual_total - int(getattr(bar, "completed", 0)))
                if remaining > 0:
                    bar.update(remaining)
                bar.close()
            recorder = get_active_recorder()
            if recorder is not None and bar is None:
                recorder.create_task(
                    current_dist_key,
                    int(actual_total),
                    f"LoD @ {dist:.0f}um",
                    "dist",
                    ("stage", "02A", "lod"),
                    stage_id=2,
                )
                recorder.close_task(current_dist_key, stage_id=2)

        while next_idx < len(d_run_work_with_queues) and len(pending) < _active_batch_limit():
            _submit_one(int(d_run_work_with_queues[next_idx]), next_idx)
            next_idx += 1

    for bar in distance_bars.values():
        close_progress(bar)
    close_progress(lod_bar)
    for dist, (_, stop_evt) in drainers.items():
        try:
            if stop_evt is not None:
                stop_evt.set()
            cleanup_queue = progress_queues.get(dist)
            if cleanup_queue is not None:
                cleanup_queue.put_nowait(None)
        except Exception:
            pass
    if context.hierarchy_supported:
        for bar in worker_bars.values():
            close_progress(bar)
    try:
        manager.shutdown()
    except Exception:
        pass

    real_lod_results = [
        result
        for result in lod_results
        if isinstance(result, dict) and "distance_um" in result and not pd.isna(result.get("distance_um", np.nan))
    ]
    failed_distances = set(
        sorted(
            int(result["distance_um"])
            for result in lod_results
            if isinstance(result, dict)
            and "distance_um" in result
            and (("lod_nm" not in result) or pd.isna(result.get("lod_nm")))
        )
    )
    if failed_distances:
        print(f"⚠️  No LoD found at distances: {failed_distances} um")

    df_lod_new = pd.DataFrame(real_lod_results) if real_lod_results else pd.DataFrame()
    stage_results.flush_staged_rows(lod_csv_branch)
    lod_branch_combined = stage_results.update_branch_csv(
        "lod",
        lod_csv_branch,
        [df_lod_new],
        use_ctrl,
        stage_results.dedupe_lod_dataframe,
        existing_lod_branch_for_merge,
    )
    if not args.ablation_parallel:
        purge_lod_distances = _lod_resume_canonical_purge_distances(retry_lod_distances, d_run_work)
        if purge_lod_distances and lod_csv.exists():
            try:
                canonical_lod_existing = stage_results.read_current_transport_csv(lod_csv)
                canonical_lod_filtered = _drop_lod_resume_retry_distances(
                    canonical_lod_existing,
                    purge_lod_distances,
                    use_ctrl=use_ctrl,
                )
                if len(canonical_lod_filtered) != len(canonical_lod_existing):
                    if canonical_lod_filtered.empty:
                        stage_results.clear_csv_with_metadata(lod_csv)
                    else:
                        stage_results.atomic_write_csv(lod_csv, canonical_lod_filtered)
            except Exception as exc:
                print(f"⚠️  LoD resume: could not purge stale canonical retry rows before merge ({exc})")
        stage_results.merge_branch_csv(lod_csv, [lod_csv_branch, lod_csv_other], stage_results.dedupe_lod_dataframe)
    cfg.pop("_force_analytic_noise", None)

    try:
        df_lod_merged = (
            stage_results.read_current_transport_csv(lod_results_path)
            if lod_results_path.exists()
            else pd.DataFrame()
        )
    except Exception:
        df_lod_merged = pd.DataFrame()

    context.df_lod = lod_branch_combined if not lod_branch_combined.empty else pd.DataFrame()
    merged_points = len(df_lod_merged) if not df_lod_merged.empty else 0
    if not context.df_lod.empty:
        merged_note = ""
        if merged_points:
            merged_note = f"; {'branch' if args.ablation_parallel else 'merged'} total {merged_points}"
        target_label = "branch" if args.ablation_parallel else "canonical"
        print(
            f"\n✅ LoD vs distance saved to {lod_results_path} "
            f"({len(context.df_lod)} points{merged_note}; {target_label} {lod_results_path.name})"
        )
    else:
        print(f"\n⚠️  No valid LoD data to save for use_ctrl={use_ctrl}")

    context.advance_manual_progress(f"{mode} - LoD vs Distance completed")
    if not context.df_lod.empty:
        cols_to_show = [col for col in ["distance_um", "lod_nm", "ser_at_lod", "use_ctrl"] if col in context.df_lod.columns]
        print(f"\nLoD vs Distance (head) for {mode}:")
        print(context.df_lod[cols_to_show].head().to_string(index=False))

    if context.do_distance_metrics:
        context.df_distance_metrics = backend._run_distance_metric_sweep(
            cfg,
            context.seeds,
            mode,
            context.lod_distance_grid,
            data_dir,
            suffix,
            context.df_lod,
            args,
            pm,
            context.use_ctrl_flag,
            context.hierarchy_supported,
            context.mode_key,
            context.dist_key,
        )
        close_progress(context.dist_bar)
        context.advance_manual_progress(f"{mode} - SER/SNR vs Distance completed")
    else:
        if context.distance_policy == "never":
            print("\n2.5. SER/SNR vs distance sweep skipped (--distance-sweep=never).")
        elif not context.lod_distance_grid:
            print("\n2.5. SER/SNR vs distance sweep skipped: no distance grid available.")

STAGE = core_stage(2, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
