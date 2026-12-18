"""Execute adaptive Monte Carlo limit-of-detection searches.

Search phases share a backend contract for calibration, seed caches, progress, and
state persistence. Structured debug events form a permanent diagnostic trace of
bracket changes, resume decisions, probes, and final validation when enabled.
"""

from __future__ import annotations

import logging
import math
import time
from copy import deepcopy
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np

from analysis.common.config_validation import reject_engine_warmup_symbols
from analysis.services.calibration import (
    CALIBRATION_SEED_SCHEME,
    calibration_seeds_for_evaluation,
    reporting_calibration_failure,
)
from analysis.services.sweeps import clear_seed_failure, last_seed_failure
from analysis.services.lod_qualification import (
    AdaptiveLodCandidate,
    HeldoutLodQualification,
    HeldoutSymbolSequence,
    derive_disjoint_holdout_seeds,
    lod_qualification_audit_defaults,
    qualify_heldout_lod,
    resolve_lod_qualification_settings,
    select_adaptive_lod_candidate,
)


logger = logging.getLogger(__name__)


def _warn(message: str) -> None:
    """Log a warning and make sure it reaches the console."""
    logger.warning(message)
    if logger.hasHandlers():
        # Without handlers the logging module itself writes the warning to stderr.
        print(f"WARNING: {message}")


RHO_NUMERIC_FIELDS: Tuple[str, ...] = (
    "rho_pre_cfg",
    "rho_post_cfg",
    "rho_pre_ctrl",
    "rho_post_ctrl",
    "rho_signal_ctrl",
    "rho_signal_ctrl_used",
    "rho_signal_ctrl_measured",
    "rho_between_channels_after_ctrl_used",
    "rho_between_channels_after_ctrl_measured",
    "rho_cc_used",
    "rho_cc_measured",
    "rho_cc",
    "rho_cc_floor",
)

RHO_STRING_FIELDS: Tuple[str, ...] = (
    "rho_cc_reason",
    "rho_signal_ctrl_source",
    "rho_between_channels_after_ctrl_source",
    "rho_signal_ctrl_fallback_reason",
    "rho_between_channels_after_ctrl_fallback_reason",
)

RHO_BOOL_FIELDS: Tuple[str, ...] = (
    "rho_signal_ctrl_fallback_applied",
    "rho_between_channels_after_ctrl_fallback_applied",
)


def rho_audit_defaults() -> Dict[str, Any]:
    """Return stable rho audit columns for LoD rows that fail before simulation."""
    row: Dict[str, Any] = {key: float("nan") for key in RHO_NUMERIC_FIELDS}
    row.update({key: "" for key in RHO_STRING_FIELDS})
    row.update({key: False for key in RHO_BOOL_FIELDS})
    return row


def _result_sequence_length(result: Dict[str, Any], default_len: int) -> int:
    """Return the actual symbol count represented by a cached/run seed result."""
    try:
        seq_val = int(result.get("sequence_length", default_len))
    except Exception:
        seq_val = int(default_len)
    return max(0, seq_val)


DEFAULT_LOD_NM_MAX = 1000000


def resolve_lod_nm_max(cfg: Dict[str, Any], cli_value: Any = None) -> int:
    """Return the LoD search ceiling: the command-line value when given, else
    ``pipeline.lod_nm_max`` of the configuration (or the older top-level
    ``lod_max_nm``), else 1,000,000."""
    if cli_value is not None:
        return int(cli_value)
    pipeline_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    for value in (pipeline_cfg.get('lod_nm_max'), cfg.get('lod_max_nm')):
        if value is not None:
            return int(value)
    return DEFAULT_LOD_NM_MAX


def _every_seed_failed(
    phase: str,
    dist_um: Any,
    nm: Any,
    n_seeds: int,
    last_error: Optional[BaseException] = None,
    last_error_text: str = "",
) -> RuntimeError:
    """Build the error for an LoD point at which no seed returned a result.

    Such a point must not count as a failed SER test: that would move the search
    bracket upward and could report a larger LoD without an error.
    """
    message = (
        f"LoD {phase} at distance {dist_um} um: every seed failed at Nm={nm} "
        f"({n_seeds} seed(s) run, none returned a result)"
    )
    if last_error is not None:
        message += f"; last seed error: {type(last_error).__name__}: {last_error}"
    elif last_error_text:
        message += f"; last seed error: {last_error_text}"
    else:
        message += "; the error of each seed is printed above"
    return RuntimeError(message)


def lod_search_hash_config(cfg: Dict[str, Any], seeds: Sequence[int]) -> Dict[str, Any]:
    """Return the configuration whose hash identifies an LoD search on ``seeds``.

    When the final-validation calibration cannot use the IDs 0..9 because an
    evaluation seed uses one of them, the calibration seed scheme becomes part of
    the identity, so that resume states and seed caches fitted on overlapping IDs
    are not reused.
    """
    if calibration_seeds_for_evaluation(seeds, 10) != list(range(10)):
        return dict(cfg, _lod_calibration_seed_scheme=CALIBRATION_SEED_SCHEME)
    return cfg


def _emit_progress(progress_cb: Optional[Any], amount: int = 1) -> None:
    if progress_cb is None or amount <= 0:
        return
    try:
        put_nowait = getattr(progress_cb, "put_nowait", None)
        if callable(put_nowait):
            put_nowait(int(amount))
        else:
            progress_cb.put(int(amount))
    except Exception:
        pass


def _phase_config_hash(
    config_hash_fn: Any,
    cfg: Dict[str, Any],
    target_ser: float,
    seeds: List[int],
    phase: str,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    cfg_hash = deepcopy(cfg)
    cfg_hash["_resume_phase"] = str(phase)
    if extra:
        cfg_hash["_resume_phase_extra"] = dict(extra)
    return str(config_hash_fn(cfg_hash, target_ser, seeds))


def _cached_seed_result(
    read_seed_cache: Any,
    *,
    mode: str,
    sweep: str,
    value: Union[int, float],
    seed: int,
    use_ctrl: bool,
    cache_tag: Optional[str],
    cache_hash: str,
    min_sequence_length: int = 0,
) -> Optional[Dict[str, Any]]:
    try:
        cached = read_seed_cache(mode, sweep, value, seed, use_ctrl, cache_tag=cache_tag)
    except Exception:
        return None
    if not isinstance(cached, dict):
        return None
    if str(cached.get("__lod_seed_cache_hash", "")) != str(cache_hash):
        return None
    if _result_sequence_length(cached, 0) < int(min_sequence_length):
        return None
    return cached


def find_lod_for_ser(
    backend: Any,
    cfg_base: Dict[str, Any],
    seeds: List[int],
    target_ser: float = 0.01,
    debug_calibration: bool = False,
    progress_cb: Optional[Any] = None,
    resume: bool = False,
    cache_tag: Optional[str] = None,
    use_seed_cache: bool = True,
) -> Tuple[Union[int, float], float, int, Dict[str, Any]]:
    """Backend-driven LoD search engine extracted from the monolithic analysis backend."""
    _analytic_lod_bracket = backend._analytic_lod_bracket
    _apply_thresholds_into_cfg = backend._apply_thresholds_into_cfg
    _deterministic_screen = backend._deterministic_screen
    _enforce_min_window = backend._enforce_min_window
    _final_metrics_placeholder = None  # local name retained for parity with extracted body
    _hoeffding_bounds = backend._hoeffding_bounds
    _lod_config_hash = backend._lod_config_hash
    _lod_debug_log = backend._lod_debug_log
    _lod_state_load = backend._lod_state_load
    _lod_state_save = backend._lod_state_save
    _sanitize_thresholds_for_resume = backend._sanitize_thresholds_for_resume
    _validate_and_fix_bracket = backend._validate_and_fix_bracket
    _wilson_interval = backend._wilson_interval
    calculate_dynamic_symbol_period = backend.calculate_dynamic_symbol_period
    calibrate_thresholds = backend.calibrate_thresholds
    calibrate_thresholds_cached = backend.calibrate_thresholds_cached
    read_seed_cache = backend.read_seed_cache
    run_param_seed_combo = backend.run_param_seed_combo
    run_sequence = backend.run_sequence
    CANCEL = backend.CANCEL
    LOD_DEBUG_ENABLED = bool(getattr(backend, "LOD_DEBUG_ENABLED", False))
    nm_min = int(cfg_base['pipeline'].get('lod_nm_min', 50))
    # Prefer the pipeline ceiling while accepting the legacy top-level key in saved configs.
    nm_ceiling = int(cfg_base.get('pipeline', {}).get('lod_nm_max', 
                    cfg_base.get('lod_max_nm', 1000000)))
    nm_max = nm_ceiling
    nm_max_default = nm_ceiling
    nm_floor_default = nm_min

    lod_delta = float(cfg_base.get("_stage13_lod_delta", 1e-4))
    ci_margin = float(cfg_base.get('_lod_ci_margin', 0.2))
    ci_margin = min(max(ci_margin, 0.0), 0.9)
    wilson_delta = max(min(lod_delta, 0.2), 1e-10)
    try:
        wilson_z = float(NormalDist().inv_cdf(1.0 - wilson_delta / 2.0))
        if not math.isfinite(wilson_z) or wilson_z <= 0:
            wilson_z = 3.0
    except Exception:
        wilson_z = 3.0

    cfg_base['_lod_eval_trace'] = []
    eval_trace: List[Dict[str, Any]] = cfg_base['_lod_eval_trace']

    def _record_trace_entry(nm_value: int,
                            phase: str,
                            k_val: int,
                            n_val: int,
                            ser_val: float,
                            seeds_completed: int,
                            extra: Optional[Dict[str, Any]] = None) -> None:
        entry: Dict[str, Any] = {
            "nm": int(nm_value),
            "phase": phase,
            "k_err": int(k_val),
            "n_seen": int(n_val),
            "ser": float(ser_val),
            "seeds_completed": int(seeds_completed),
            "timestamp": time.time(),
            "distance_um": float(cfg_base['pipeline'].get('distance_um', 0.0)),
            "target_ser": float(target_ser),
        }
        if extra:
            entry.update(extra)
        entry.setdefault("status", "pass" if ser_val <= target_ser else "fail")
        eval_trace.append(entry)

    skip_reason: Optional[str] = None

    metrics: Dict[str, Any] = {
        "calibration_s": 0.0,
        "simulation_s": 0.0,
        "downstep_s": 0.0,
        "overhead_s": 0.0,
        "seeds_simulated": 0,
        "iterations": 0,
        "nm_ceiling": int(nm_ceiling),
        "skip_reason": skip_reason,
    }

    def _final_metrics() -> Dict[str, Any]:
        metrics["total_s"] = (
            float(metrics["calibration_s"])
            + float(metrics["simulation_s"])
            + float(metrics["overhead_s"])
        )
        metrics["skip_reason"] = skip_reason
        metrics.setdefault("nm_ceiling", int(nm_ceiling))
        return metrics

    warm_lower = int(cfg_base.get('_warm_bracket_min', 0))
    warm_upper = int(cfg_base.get('_warm_bracket_max', 0))
    used_optimized_bounds = False
    if warm_lower > 0:
        nm_min = max(nm_min, warm_lower)
        used_optimized_bounds = True
    if warm_upper > 0:
        nm_max = min(nm_max, warm_upper)
        used_optimized_bounds = True
    if nm_min > nm_max:
        nm_min, nm_max = max(50, nm_min), max(51, nm_min + 1)

    if LOD_DEBUG_ENABLED:
        # Emit a stable phase event so failed searches can be replayed from their initial bounds.
        _lod_debug_log({
            "phase": "lod_find_start",
            "distance_um": float(cfg_base['pipeline'].get('distance_um', float('nan'))),
            "nm_min_initial": int(nm_min),
            "nm_max_initial": int(nm_max),
            "nm_ceiling": int(nm_ceiling),
            "target_ser": float(target_ser),
            "seeds": [int(s) for s in seeds],
            "resume": bool(resume),
        })

    # Analytic bounds can narrow the Monte Carlo interval without replacing validation.
    analytic_bracket_cache = None  # Cache for analytic bracket result
    if cfg_base.get('_analytic_lod_bracket', False):
        analytic_bracket_cache = _analytic_lod_bracket(cfg_base, seeds, target_ser)
        nm_min_analytic, nm_max_analytic = analytic_bracket_cache
        if nm_min_analytic > 0 and nm_max_analytic > nm_min_analytic:
            nm_min = max(nm_min, nm_min_analytic)
            nm_max = min(nm_max, nm_max_analytic)
            used_optimized_bounds = True
            print(f"    📊 Using analytic bracket: [{nm_min} - {nm_max}]")
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_find_analytic_bracket",
                    "distance_um": float(cfg_base['pipeline'].get('distance_um', float('nan'))),
                    "nm_min": int(nm_min),
                    "nm_max": int(nm_max),
                    "analytic_bounds": [int(nm_min_analytic), int(nm_max_analytic)],
                })

    # Intersect a warm-start bracket with analytic bounds when both are available.
    warm_raw = int(cfg_base.get('_warm_lod_guess', 0))
    warm = warm_raw
    # Clamp stale warm-start values to the active search domain.
    if warm > nm_ceiling:
        print(f"    ⚠️  Warm-start guess {warm} exceeds LoD ceiling {nm_ceiling}; clamping to ceiling")
        warm = nm_ceiling
    if warm > 0:
        used_optimized_bounds = True
        nm_min = max(nm_min, int(warm * 0.5))
        
        # Longer channels receive wider warm-start brackets.
        dist_um = cfg_base['pipeline'].get('distance_um', 0)
        if dist_um >= 175:
            mult = 10.0
        elif dist_um > 150:
            mult = 8.0
        elif dist_um > 100:
            mult = 4.0
        else:
            mult = 2.0
        
        if cfg_base.get('_analytic_lod_bracket', False) and analytic_bracket_cache:
            nm_min_analytic, nm_max_analytic = analytic_bracket_cache
            if nm_min_analytic > 0 and nm_max_analytic > nm_min_analytic:
                # Analytic evidence constrains the warm-start expansion.
                upper_from_warm = int(mult * warm)
                upper_from_analytic = int(1.25 * nm_max_analytic)
                
                # Both estimates remain subordinate to the configured global ceiling.
                nm_max = min(upper_from_warm, upper_from_analytic, nm_max_default)
                nm_min = max(nm_min, nm_min_analytic)
                
                print(f"    🔄 Warm + analytic intersect: [{nm_min} - {nm_max}] (capped at {nm_ceiling})")
                if LOD_DEBUG_ENABLED:
                    _lod_debug_log({
                        "phase": "lod_find_warm_intersect",
                        "distance_um": float(cfg_base['pipeline'].get('distance_um', float('nan'))),
                        "warm_guess": int(warm),
                        "nm_min": int(nm_min),
                        "nm_max": int(nm_max),
                        "upper_from_warm": int(upper_from_warm),
                        "upper_from_analytic": int(upper_from_analytic),
                    })
        else:
            # Without analytic bounds, use the warm estimate as a bounded search hint.
            nm_max = min(nm_max_default, int(mult * warm))
            print(f"    🔥 Warm-start bracket: [{nm_min} - {nm_max}]")
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_find_warm_only",
                    "distance_um": float(cfg_base['pipeline'].get('distance_um', float('nan'))),
                    "warm_guess": int(warm),
                    "nm_min": int(nm_min),
                    "nm_max": int(nm_max),
                })
    
    lod_nm: float = float('nan')
    best_ser: float = 1.0
    best_nm: Optional[int] = None  # Best tested molecule count associated with ``best_ser``.
    dist_um = cfg_base['pipeline'].get('distance_um', 0)
    mode_name = cfg_base['pipeline']['modulation']
    use_ctrl = bool(cfg_base['pipeline'].get('use_control_channel', True))
    # Thresholds are fitted on seed IDs that share none with the evaluation seeds:
    # 0..5 (search) and 0..9 (final validation) when the evaluation seeds avoid them.
    search_cal_seeds = calibration_seeds_for_evaluation(seeds, 6)
    validation_cal_seeds = calibration_seeds_for_evaluation(seeds, 10)
    cfg_hash = _lod_config_hash(lod_search_hash_config(cfg_base, seeds), target_ser, seeds)
    metrics["config_hash"] = cfg_hash
    
    # Progress counts completed seed simulations rather than bisection iterations.
    progress_count = 0
    
    # Thresholds and tallies share the LoD resume-state lifetime.
    th_cache: Dict[int, Dict[str, Union[float, List[float], str]]] = {}
    tested_state: Dict[str, Dict[str, int]] = {}

    def _save_skip_state(reason: str) -> None:
        """Persist a lightweight skip marker to short-circuit futile resumes."""
        try:
            payload = {
                "skip_reason": reason,
                "nm_min": int(nm_min),
                "nm_max": int(nm_max),
                "nm_ceiling": int(nm_ceiling),
                "config_hash": cfg_hash,
                "timestamp": time.time(),
                "tested": {},
                "th_cache": {},
            }
            _lod_state_save(mode_name, float(dist_um), use_ctrl, payload, cache_tag)
        except Exception:
            pass
    
    state = _lod_state_load(mode_name, float(dist_um), use_ctrl, cache_tag) if resume else None
    if state:
        state_hash = state.get("config_hash") if isinstance(state, dict) else None
        if state_hash != cfg_hash:
            print("    [resume] LoD cached state ignored (config changed).", flush=True)
            state = None

    if state:
        cached_skip = state.get("skip_reason") if isinstance(state, dict) else None
        if resume and cached_skip == "nm_ceiling_exhausted":
            state_ceiling = state.get("nm_ceiling")
            state_hash = state.get("config_hash")
            if state_ceiling is not None and int(state_ceiling) == int(nm_ceiling) and state_hash == cfg_hash:
                skip_reason = cached_skip
                print(f"    ↩️  Resume: nm_ceiling_exhausted cached @ {state_ceiling} (cache_tag={cache_tag or 'none'})", flush=True)
                if LOD_DEBUG_ENABLED:
                    _lod_debug_log({
                        "phase": "lod_find_resume_skip_ceiling",
                        "distance_um": float(dist_um),
                        "nm_ceiling": int(nm_ceiling),
                        "cache_tag": cache_tag or "none",
                        "config_hash": cfg_hash,
                    })
                return float('nan'), 1.0, 0, _final_metrics()
            else:
                print("    [resume] Cached skip marker ignored (ceiling/config changed)", flush=True)
        if LOD_DEBUG_ENABLED:
            _lod_debug_log({
                "phase": "lod_find_resume_state",
                "distance_um": float(dist_um),
                "state_keys": list(state.keys()),
            })
        # A completed state is reusable only when its configuration and ceiling still match.
        nm_min_state = state.get("nm_min")
        nm_max_state = state.get("nm_max")
        state_done = bool(state.get("done"))
        state_hash = state.get("config_hash")
        if state_done and state_hash != cfg_hash:
            print("    [resume] Cached LoD done state ignored (config changed)", flush=True)
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_find_resume_done_ignored",
                    "distance_um": float(dist_um),
                    "state_hash": state_hash,
                    "config_hash": cfg_hash,
                })
            state_done = False
        if (state_done and
            nm_min_state is not None and nm_max_state is not None and
            all(isinstance(x, (int, float)) and math.isfinite(x) for x in (nm_min_state, nm_max_state)) and
            int(nm_min_state) == int(nm_max_state) and int(nm_min_state) > int(nm_ceiling)):
            print("    [resume] Cached LoD done state ignored (above current lod_nm_max).", flush=True)
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_find_resume_done_ignored_ceiling",
                    "distance_um": float(dist_um),
                    "lod_nm": int(nm_min_state),
                    "nm_ceiling": int(nm_ceiling),
                    "config_hash": cfg_hash,
                })
            state_done = False
            nm_min_state = None
            nm_max_state = None
        if (state_done and 
            nm_min_state is not None and nm_max_state is not None and
            all(isinstance(x, (int, float)) and math.isfinite(x) for x in (nm_min_state, nm_max_state)) and
            int(nm_min_state) == int(nm_max_state) and int(nm_min_state) > 0 and
            int(nm_min_state) <= int(nm_ceiling)):
            lod_nm = int(nm_min_state)
            print(f"    ✔ Resume: LoD already found in previous run → {lod_nm}")
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_find_resume_done",
                    "distance_um": float(dist_um),
                    "lod_nm": int(lod_nm),
                })
            return lod_nm, target_ser, 0, _final_metrics()

        if (nm_min_state is not None and nm_max_state is not None and
            all(isinstance(x, (int, float)) and math.isfinite(x) for x in (nm_min_state, nm_max_state))):
            nm_min = int(nm_min_state)
            nm_max = int(nm_max_state)

        # Per-Nm tallies can reconstruct bounds after an interrupted search.
        t = state.get("tested", {})
        if isinstance(t, dict):
            for key, payload in t.items():
                if not isinstance(payload, dict):
                    continue
                try:
                    tested_state[str(key)] = {
                        "k_err": int(payload.get("k_err", 0)),
                        "n_seen": int(payload.get("n_seen", 0)),
                    }
                except Exception:
                    continue
        if tested_state:
            succ: list[int] = []
            fail: list[int] = []
            for k, v in tested_state.items():
                try:
                    nm = int(k)
                    n = int(v.get("n_seen", 0))
                    kerr = int(v.get("k_err", 0))
                except Exception:
                    continue
                if n <= 0:
                    continue
                (succ if (kerr / n) <= target_ser else fail).append(nm)

            succ.sort()
            fail.sort()
            # Failing and passing observations define the lower and upper bounds.
            if succ and fail:
                nm_min = max(int(state.get("nm_min", nm_min)), max(fail) + 1)
                nm_max = min(int(state.get("nm_max", nm_max)), min(succ))
            elif fail and not succ:
                nm_min = max(int(state.get("nm_min", nm_min)), max(fail) + 1)
                nm_max = min(nm_ceiling, max(int(state.get("nm_max", nm_max)), max(fail) * 2))
            elif succ and not fail:
                nm_min = max(nm_floor_default, int(min(succ) * 0.5))
                nm_max = min(int(state.get("nm_max", nm_max)), min(succ))

        # Invalid persisted bounds are discarded rather than propagated into bisection.
        if nm_min > nm_max:
            print("    ⚠️  Stale LoD state (nm_min>nm_max). Clearing state and restarting bracket.")
            _lod_state_save(
                mode_name,
                float(dist_um),
                use_ctrl,
                {
                    "tested": {},
                    "th_cache": {},
                    "config_hash": cfg_hash,
                    "target_ser": float(target_ser),
                    "nm_ceiling": int(nm_ceiling),
                    "done": False,
                    "timestamp": time.time(),
                },
                cache_tag,
            )
            nm_min = cfg_base['pipeline'].get('lod_nm_min', 50)
            nm_max = nm_ceiling
        else:
            print(f"    ↩️  Resuming LoD search @ {dist_um}μm: range {nm_min}-{nm_max}")
        
        stored_th = state.get("th_cache")
        if isinstance(stored_th, dict):
            for key, payload in stored_th.items():
                try:
                    nm_key = int(float(key))
                except Exception:
                    continue
                if isinstance(payload, dict):
                    th_cache[nm_key] = payload
    
    # Include the ablation branch in diagnostic messages and structured phase events.
    ctrl_str = "CTRL" if use_ctrl else "NoCtrl"

    def _get_th(nm: int):
        if nm in th_cache:
            return th_cache[nm]
        cfg_tmp = deepcopy(cfg_base)
        cfg_tmp['pipeline']['Nm_per_symbol'] = nm
        cfg_tmp.setdefault('pipeline', {}).pop('_frozen_noise', None)
        cfg_tmp.pop('_prefer_distance_freeze', None)
        t0 = time.perf_counter()
        with reporting_calibration_failure("LoD search", cfg_tmp):
            th = calibrate_thresholds_cached(cfg_tmp, list(search_cal_seeds))  # faster with fewer seeds
        metrics["calibration_s"] += time.perf_counter() - t0
        th_cache[nm] = th
        return th

    def _result_sequence_length(result: Dict[str, Any], default_len: int) -> int:
        """Return the actual symbol count represented by a cached/run seed result."""
        try:
            seq_val = int(result.get("sequence_length", default_len))
        except Exception:
            seq_val = int(default_len)
        return max(0, seq_val)

    def _cache_matches_current_run(result: Dict[str, Any], min_sequence_length: int = 0) -> bool:
        """LoD seed caches are only safe when tied to this search config hash."""
        cached_hash = result.get("__lod_seed_cache_hash")
        if cached_hash is None:
            return False
        if str(cached_hash) != str(cfg_hash):
            return False
        return _result_sequence_length(result, 0) >= int(min_sequence_length)

    def _evaluate_nm_for_recovery(nm_value: int, phase: str, seq_len_eval: int) -> Tuple[float, int, int, int]:
        """Evaluate one Nm during bracket recovery using the same cached-seed rules as search."""
        cfg_eval = deepcopy(cfg_base)
        cfg_eval["_lod_seed_cache_hash"] = cfg_hash
        cfg_eval['pipeline']['Nm_per_symbol'] = int(nm_value)
        cfg_eval['pipeline']['sequence_length'] = int(seq_len_eval)
        _apply_thresholds_into_cfg(cfg_eval, _get_th(int(nm_value)))

        results_eval: List[Dict[str, Any]] = []
        k_eval = 0
        n_eval = 0
        cached_eval: List[Tuple[int, Dict[str, Any]]] = []
        if use_seed_cache:
            for sd in seeds:
                cached_result = read_seed_cache(mode_name, "lod_search", int(nm_value), sd, use_ctrl, cache_tag=cache_tag)
                if cached_result is not None and _cache_matches_current_run(cached_result, seq_len_eval):
                    cached_eval.append((sd, cached_result))

        for _sd, cached_result in cached_eval:
            results_eval.append(cached_result)
            k_eval += int(cached_result.get('errors', 0))
            n_eval += _result_sequence_length(cached_result, seq_len_eval)
            if progress_cb is not None:
                try:
                    progress_cb.put_nowait(1)
                except Exception:
                    pass

        cached_seed_ids = {sd for sd, _ in cached_eval}
        total_planned_eval = n_eval + max(0, len(seeds) - len(cached_seed_ids)) * int(seq_len_eval)

        for seed in seeds:
            if seed in cached_seed_ids:
                continue
            t_sim_start = time.perf_counter()
            res_eval = run_param_seed_combo(
                cfg_eval,
                'pipeline.Nm_per_symbol',
                int(nm_value),
                seed,
                debug_calibration=False,
                thresholds_override=_get_th(int(nm_value)),
                sweep_name="lod_search",
                cache_tag=cache_tag,
            )
            metrics["simulation_s"] += time.perf_counter() - t_sim_start
            if res_eval is None:
                continue
            results_eval.append(res_eval)
            k_eval += int(res_eval.get('errors', 0))
            n_eval += _result_sequence_length(res_eval, seq_len_eval)
            metrics["seeds_simulated"] += 1
            if progress_cb is not None:
                try:
                    progress_cb.put_nowait(1)
                except Exception:
                    pass

            decide_below, decide_above = _deterministic_screen(
                k_eval, n_eval, total_planned_eval, target_ser
            )
            if decide_below or decide_above:
                break
            if n_eval > 0:
                wilson_low, wilson_high = _wilson_interval(k_eval, n_eval, wilson_z)
                margin_low = max(0.0, target_ser * (1.0 - ci_margin))
                margin_high = target_ser * (1.0 + ci_margin)
                if wilson_high <= margin_low or wilson_low >= margin_high:
                    break
                hoeff_low, hoeff_high = _hoeffding_bounds(k_eval, n_eval, delta=lod_delta)
                if hoeff_high < target_ser or hoeff_low > target_ser:
                    break

        if not results_eval and seeds and not CANCEL.is_set():
            raise _every_seed_failed(phase, dist_um, int(nm_value), len(seeds))
        if n_eval <= 0:
            ser_eval = 1.0
        else:
            ser_eval = k_eval / n_eval

        trace_extra: Dict[str, Any] = {"sequence_length": int(seq_len_eval)}
        if n_eval > 0:
            w_low, w_high = _wilson_interval(k_eval, n_eval, wilson_z)
            h_low, h_high = _hoeffding_bounds(k_eval, n_eval, delta=lod_delta)
            trace_extra.update({
                "wilson_low": float(w_low),
                "wilson_high": float(w_high),
                "hoeffding_low": float(h_low),
                "hoeffding_high": float(h_high),
            })
        _record_trace_entry(int(nm_value), phase, k_eval, n_eval, ser_eval, len(results_eval), trace_extra)
        tested_state[str(int(nm_value))] = {"k_err": int(k_eval), "n_seen": int(n_eval)}
        _lod_state_save(mode_name, float(dist_um), use_ctrl,
                        {"nm_min": nm_min, "nm_max": nm_max,
                         "last_nm": int(nm_value),
                         "config_hash": cfg_hash,
                         "target_ser": float(target_ser),
                         "nm_ceiling": int(nm_ceiling),
                         "done": False,
                         "timestamp": time.time(),
                         "tested": {
                             key: dict(value)
                             for key, value in tested_state.items()
                         },
                         "th_cache": {
                             str(k): _sanitize_thresholds_for_resume(th_cache[k])
                             for k in th_cache
                         }}, cache_tag)
        return ser_eval, k_eval, n_eval, len(results_eval)
    
    # Bisection requires an ordered bracket with a failing and a passing boundary.
    tag = f"d{int(dist_um)}um"
    effective_cache_tag = cache_tag if cache_tag else tag
    nm_min, nm_max, skip_reason = _validate_and_fix_bracket(
        cfg_base, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=effective_cache_tag
    )

    if skip_reason in {"bracket_validation_failed", "simulation_failed"} and used_optimized_bounds:
        print(
            f"    [{dist_um}μm|{ctrl_str}] Optimized bracket failed ({skip_reason}); "
            f"retrying full Nm range before skipping",
            flush=True,
        )
        nm_min, nm_max = int(nm_floor_default), int(nm_ceiling)
        skip_reason = None
        nm_min, nm_max, skip_reason = _validate_and_fix_bracket(
            cfg_base, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=effective_cache_tag
        )

    seq_len_full = int(cfg_base['pipeline'].get('sequence_length', 1000))
    seq_len_min = int(cfg_base.get('_lod_search_seq_min', max(50, seq_len_full // 5)))
    seq_len_mid = int(cfg_base.get('_lod_search_seq_mid', max(seq_len_min, seq_len_full // 2)))

    if skip_reason:
        metrics["skip_reason"] = skip_reason
        print(f"    [{dist_um}μm|{ctrl_str}] Skipping LoD search: {skip_reason}", flush=True)
        # A ceiling-exhausted marker supersedes any partial bracket state.
        if skip_reason == "nm_ceiling_exhausted":
            _save_skip_state(skip_reason)
            print(
                "    🧹 Recorded ceiling-exhausted marker; rerun with higher ceiling or "
                "updated config to retry",
                flush=True,
            )
        if LOD_DEBUG_ENABLED:
            _lod_debug_log({
                "phase": "lod_find_skip",
                "distance_um": float(dist_um),
                "skip_reason": skip_reason,
                "nm_min": int(nm_min),
                "nm_max": int(nm_max),
                "target_ser": float(target_ser),
            })
        return float('nan'), 1.0, 0, _final_metrics()

    for iteration in range(20):
        if CANCEL.is_set():
            skip_reason = "cancelled"
            metrics["skip_reason"] = skip_reason
            break
        if nm_min > nm_max:
            break
        nm_mid = int((nm_min + nm_max) / 2)
        if nm_mid == 0 or nm_mid > nm_max:
            break

        print(f"    [{dist_um}μm|{ctrl_str}] Testing Nm={nm_mid} (iteration {iteration+1}/20, range: {nm_min}-{nm_max})")
        iter_start = time.perf_counter()
        cal_before = metrics["calibration_s"]
        sim_before = metrics["simulation_s"]
        bracket_span = max(1, nm_max - nm_min)
        seq_len_dynamic = seq_len_full
        close_to_target = best_ser <= target_ser * 1.5
        if not close_to_target:
            if iteration < 2 and bracket_span > nm_mid:
                seq_len_dynamic = seq_len_min
            elif bracket_span > max(nm_mid // 2, 25):
                seq_len_dynamic = seq_len_mid
        if close_to_target or bracket_span <= max(10, nm_mid // 3):
            seq_len_dynamic = seq_len_full
        seq_len_dynamic = max(seq_len_min, min(seq_len_full, seq_len_dynamic))

        cfg_test = deepcopy(cfg_base)
        cfg_test["_lod_seed_cache_hash"] = cfg_hash
        cfg_test['pipeline']['Nm_per_symbol'] = nm_mid
        cfg_test['pipeline']['sequence_length'] = int(seq_len_dynamic)

        # Calibration is keyed by the exact molecule count under test.
        _apply_thresholds_into_cfg(cfg_test, _get_th(nm_mid))

        results: List[Dict[str, Any]] = []
        k_err = 0
        n_seen = 0
        seq_len = int(cfg_test['pipeline']['sequence_length'])
        total_planned = len(seeds) * seq_len
        tested_nm = {}
        if state and "tested" in state and str(nm_mid) in state["tested"]:
            tested_nm = state["tested"][str(nm_mid)]
        
        cached = []
        if use_seed_cache:
            for sd in seeds:
                r = read_seed_cache(mode_name, "lod_search", nm_mid, sd, use_ctrl,
                                    cache_tag=cache_tag)
                if r is not None and _cache_matches_current_run(r, seq_len):
                    cached.append((sd, r))
         
        for sd, r in cached:
            results.append(r)
            k_err += int(r.get('errors', 0))
            n_seen += _result_sequence_length(r, seq_len)
            if progress_cb is not None:
                try: 
                    progress_cb.put_nowait(1)
                except Exception: 
                    pass
        
        # Saved aggregate tallies are bracket hints only. Without admissible
        # per-seed records, the tally has no seed identity and cannot be merged
        # with rerun seeds without double-counting work.
        if not cached and tested_nm:
            tested_nm = {}
        
        delta_conf = lod_delta
        cached_seed_ids = {sd for sd, _ in cached}
        total_planned = n_seen + max(0, len(seeds) - len(cached_seed_ids)) * seq_len if seq_len > 0 else n_seen
        
        # Evaluate uncached seeds while preserving seed identity in the shared cache.
        for i, seed in enumerate(seeds):
            if seed in cached_seed_ids:
                continue
            
            # The shared worker applies the standard per-seed cache and metadata contract.
            t_sim_start = time.perf_counter()
            res = run_param_seed_combo(cfg_test, 'pipeline.Nm_per_symbol', nm_mid, seed,
                                       debug_calibration=False,
                                       thresholds_override=_get_th(nm_mid),
                                       sweep_name="lod_search",
                                       cache_tag=cache_tag)
            metrics["simulation_s"] += time.perf_counter() - t_sim_start
            if res is not None:
                results.append(res)
                k_err += int(res.get('errors', 0))
                n_seen += _result_sequence_length(res, seq_len)
                metrics["seeds_simulated"] += 1
                if progress_cb is not None:
                    try: 
                        progress_cb.put_nowait(1)
                    except Exception: 
                        pass
                
                # Per-seed checkpoints bound recovery loss after interruption.
                tested_state[str(nm_mid)] = {"k_err": int(k_err), "n_seen": int(n_seen)}
                checkpoint = {
                    "nm_min": nm_min, "nm_max": nm_max, "iteration": iteration,
                    "last_nm": nm_mid,
                    "config_hash": cfg_hash,
                    "target_ser": float(target_ser),
                    "nm_ceiling": int(nm_ceiling),
                    "done": False,
                    "timestamp": time.time(),
                    "tested": {
                        key: dict(value)
                        for key, value in tested_state.items()
                    },
                    "th_cache": {
                        str(k): _sanitize_thresholds_for_resume(th_cache[k])
                        for k in th_cache
                    },
                }
                _lod_state_save(mode_name, float(dist_um), use_ctrl, checkpoint, cache_tag)
                
                # Stop when even the best or worst remaining outcomes cannot change classification.
                decide_below, decide_above = _deterministic_screen(
                    k_err, n_seen, total_planned, target_ser
                )
                if decide_below or decide_above:
                    break
                if n_seen > 0:
                    # Variance-aware Wilson interval
                    wilson_low, wilson_high = _wilson_interval(k_err, n_seen, wilson_z)
                    margin_low = max(0.0, target_ser * (1.0 - ci_margin))
                    margin_high = target_ser * (1.0 + ci_margin)
                    if wilson_high <= margin_low or wilson_low >= margin_high:
                        break
                    # Hoeffding bounds: if CI fully below/above target
                    hoeff_low, hoeff_high = _hoeffding_bounds(k_err, n_seen, delta=delta_conf)
                    if hoeff_high < target_ser or hoeff_low > target_ser:
                        break
            # Emit a sparse heartbeat during long seed batches.
            if (len(results) % 3) == 0:
                print(f"      [{dist_um}μm] Nm={nm_mid}: {len(results)}/{len(seeds)} seeds")

        # Live results take precedence; checkpoint tallies cover resume-only points.
        if results:
            total_symbols = sum(_result_sequence_length(r, seq_len) for r in results)
            total_errors = sum(cast(int, r['errors']) for r in results)
            ser = total_errors / total_symbols if total_symbols > 0 else 1.0
        elif n_seen > 0:
            ser = k_err / n_seen
            print(f"      [{dist_um}μm|{ctrl_str}] Nm={nm_mid}: SER≈{ser:.4f} (checkpoint)")
        else:
            if seeds and not CANCEL.is_set():
                raise _every_seed_failed("search", dist_um, nm_mid, len(seeds))
            # An unevaluated point cannot establish a passing upper bound.
            nm_min = nm_mid + 1
            continue

        trace_extra: Dict[str, Any] = {"sequence_length": int(seq_len_dynamic)}
        if n_seen > 0:
            w_low, w_high = _wilson_interval(k_err, n_seen, wilson_z)
            h_low, h_high = _hoeffding_bounds(k_err, n_seen, delta=delta_conf)
            trace_extra.update({
                "wilson_low": float(w_low),
                "wilson_high": float(w_high),
                "hoeffding_low": float(h_low),
                "hoeffding_high": float(h_high),
            })
        _record_trace_entry(nm_mid, "binary_search", k_err, n_seen, ser, len(results), trace_extra)

        if LOD_DEBUG_ENABLED:
            _lod_debug_log({
                "phase": "lod_iteration_result",
                "distance_um": float(dist_um),
                "iteration": int(iteration),
                "nm_mid": int(nm_mid),
                "nm_min": int(nm_min),
                "nm_max": int(nm_max),
                "ser": float(ser),
                "target_ser": float(target_ser),
                "k_err": int(k_err),
                "n_seen": int(n_seen),
                "results_cached": len(cached),
                "results_collected": len(results),
            })

        print(f"      [{dist_um}μm|{ctrl_str}] Nm={nm_mid}: SER={ser:.4f} {'✓ PASS' if ser <= target_ser else '✗ FAIL'}")

        # Track best attempt regardless of whether it passes
        if ser < best_ser:
            best_ser = ser
            best_nm = nm_mid

        if ser <= target_ser:
            lod_nm = nm_mid
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_iteration_pass",
                    "distance_um": float(dist_um),
                    "iteration": int(iteration),
                    "nm_mid": int(nm_mid),
                    "ser": float(ser),
                    "nm_min": int(nm_min),
                    "nm_max": int(nm_max),
                })
            
            # Probe below a passing midpoint to avoid retaining an unnecessarily loose upper bound.
            # Screen a lower count with a small seed subset before full evaluation.
            nm_probe = max(nm_min, int(0.60 * nm_mid))  # was int(nm_mid / sqrt(2))
            if nm_probe < nm_mid and nm_probe >= nm_min:
                print(f"      [{dist_um}μm|{ctrl_str}] 🚀 Down-step probe: testing Nm={nm_probe} with {min(3, len(seeds))} seeds")
                
                probe_seeds = seeds[:min(3, len(seeds))]
                probe_k_err = 0
                probe_n_seen = 0
                
                cfg_probe = deepcopy(cfg_base)
                cfg_probe["_lod_seed_cache_hash"] = cfg_hash
                cfg_probe['pipeline']['Nm_per_symbol'] = nm_probe
                _apply_thresholds_into_cfg(cfg_probe, _get_th(nm_probe))
                probe_seq_len = max(seq_len_min, int(max(50, seq_len_dynamic * 0.5)))
                cfg_probe['pipeline']['sequence_length'] = probe_seq_len
                
                for probe_seed in probe_seeds:
                    # Forced-fresh searches bypass seed caches by contract.
                    cached_probe = None
                    if use_seed_cache:
                        cached_probe = read_seed_cache(mode_name, "lod_search", nm_probe, probe_seed, use_ctrl, cache_tag=cache_tag)
                    if cached_probe and _cache_matches_current_run(cached_probe, probe_seq_len):
                        probe_k_err += int(cached_probe.get('errors', 0))
                        probe_n_seen += _result_sequence_length(cached_probe, probe_seq_len)
                    else:
                        # Probe one seed before committing the remaining validation work.
                        t_probe = time.perf_counter()
                        res_probe = run_param_seed_combo(cfg_probe, 'pipeline.Nm_per_symbol', nm_probe, probe_seed,
                                                        debug_calibration=False, thresholds_override=_get_th(nm_probe),
                                                        sweep_name="lod_search", cache_tag=cache_tag)
                        elapsed_probe = time.perf_counter() - t_probe
                        metrics["simulation_s"] += elapsed_probe
                        metrics["downstep_s"] += elapsed_probe
                        if res_probe:
                            probe_k_err += int(res_probe.get('errors', 0))
                            probe_n_seen += _result_sequence_length(res_probe, probe_seq_len)
                            metrics["seeds_simulated"] += 1
                    
                    # Re-evaluate the deterministic bound after each probe seed.
                    total_planned = len(probe_seeds) * probe_seq_len
                    decide_below, decide_above = _deterministic_screen(probe_k_err, probe_n_seen, total_planned, target_ser)
                    if decide_below or decide_above:
                        probe_ser = probe_k_err / probe_n_seen if probe_n_seen > 0 else 1.0
                        trace_flag = "success" if decide_below else "fail"
                        trace_extra_probe = {"status": trace_flag, "sequence_length": int(probe_seq_len)}
                        if probe_n_seen > 0:
                            w_low_p, w_high_p = _wilson_interval(probe_k_err, probe_n_seen, wilson_z)
                            h_low_p, h_high_p = _hoeffding_bounds(probe_k_err, probe_n_seen, delta=delta_conf)
                            trace_extra_probe.update({
                                "wilson_low": float(w_low_p),
                                "wilson_high": float(w_high_p),
                                "hoeffding_low": float(h_low_p),
                                "hoeffding_high": float(h_high_p),
                            })
                        _record_trace_entry(nm_probe, "downstep_probe", probe_k_err, probe_n_seen,
                                            probe_ser, len(probe_seeds), trace_extra_probe)

                        if decide_below:
                            # A passing lower probe becomes the new upper bound.
                            if probe_ser < best_ser:
                                best_ser = probe_ser
                                best_nm = nm_probe
                            print(f"      [{dist_um}μm|{ctrl_str}] ✓ Down-step probe SUCCESS → skip to Nm={nm_probe}")
                            lod_nm = nm_probe
                            nm_max = nm_probe - 1
                            if LOD_DEBUG_ENABLED:
                                _lod_debug_log({
                                    "phase": "lod_downstep_success",
                                    "distance_um": float(dist_um),
                                    "nm_probe": int(nm_probe),
                                    "probe_ser": float(probe_ser),
                                    "probe_k_err": int(probe_k_err),
                                    "probe_n_seen": int(probe_n_seen),
                                })
                        else:
                            # A decisive failure preserves the original passing midpoint.
                            print(f"      [{dist_um}μm|{ctrl_str}] ✗ Down-step probe FAIL → continue bisection")
                            if LOD_DEBUG_ENABLED:
                                _lod_debug_log({
                                    "phase": "lod_downstep_fail",
                                    "distance_um": float(dist_um),
                                    "nm_probe": int(nm_probe),
                                    "probe_ser": float(probe_ser),
                                    "probe_k_err": int(probe_k_err),
                                    "probe_n_seen": int(probe_n_seen),
                                })
                        progress_count += len(probe_seeds)  # Count probe work
                        break
                else:
                    # If no deterministic decision fired, classify from the full probe subset.
                    if probe_n_seen > 0:
                        probe_ser = probe_k_err / probe_n_seen
                        trace_extra_probe = {"status": "success" if probe_ser <= target_ser else "fail",
                                             "sequence_length": int(probe_seq_len)}
                        w_low_p, w_high_p = _wilson_interval(probe_k_err, probe_n_seen, wilson_z)
                        h_low_p, h_high_p = _hoeffding_bounds(probe_k_err, probe_n_seen, delta=delta_conf)
                        trace_extra_probe.update({
                            "wilson_low": float(w_low_p),
                            "wilson_high": float(w_high_p),
                            "hoeffding_low": float(h_low_p),
                            "hoeffding_high": float(h_high_p),
                        })
                        _record_trace_entry(nm_probe, "downstep_probe", probe_k_err, probe_n_seen,
                                            probe_ser, len(probe_seeds), trace_extra_probe)
                        if probe_ser <= target_ser:
                            print(f"      [{dist_um}μm|{ctrl_str}] ✓ Down-step probe SUCCESS (SER={probe_ser:.4f}) → skip to Nm={nm_probe}")
                            lod_nm = nm_probe
                            nm_max = nm_probe - 1
                            if LOD_DEBUG_ENABLED:
                                _lod_debug_log({
                                    "phase": "lod_downstep_success",
                                    "distance_um": float(dist_um),
                                    "nm_probe": int(nm_probe),
                                    "probe_ser": float(probe_ser),
                                    "probe_k_err": int(probe_k_err),
                                    "probe_n_seen": int(probe_n_seen),
                                })
                        else:
                            print(f"      [{dist_um}μm|{ctrl_str}] ✗ Down-step probe FAIL (SER={probe_ser:.4f}) → continue bisection")
                            if LOD_DEBUG_ENABLED:
                                _lod_debug_log({
                                    "phase": "lod_downstep_fail",
                                    "distance_um": float(dist_um),
                                    "nm_probe": int(nm_probe),
                                    "probe_ser": float(probe_ser),
                                    "probe_k_err": int(probe_k_err),
                                    "probe_n_seen": int(probe_n_seen),
                                })
                        progress_count += len(probe_seeds)
            
            nm_max = nm_mid - 1
        else:
            nm_min = nm_mid + 1
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_iteration_fail",
                    "distance_um": float(dist_um),
                    "iteration": int(iteration),
                    "nm_mid": int(nm_mid),
                    "ser": float(ser),
                    "nm_min": int(nm_min),
                    "nm_max": int(nm_max),
                })
            
        iter_elapsed = time.perf_counter() - iter_start
        used_cal = metrics["calibration_s"] - cal_before
        used_sim = metrics["simulation_s"] - sim_before
        metrics["overhead_s"] += max(0.0, iter_elapsed - max(0.0, used_cal) - max(0.0, used_sim))
        metrics["iterations"] += 1
        progress_count += 1
        if n_seen > 0:
            tested_state[str(nm_mid)] = {"k_err": int(k_err), "n_seen": int(n_seen)}
        
        # Persist updated bounds even when no new seed result was needed.
        _lod_state_save(mode_name, float(dist_um), use_ctrl,
                        {"nm_min": nm_min, "nm_max": nm_max, "iteration": iteration,
                         "last_nm": nm_mid,
                         "config_hash": cfg_hash,
                         "target_ser": float(target_ser),
                         "nm_ceiling": int(nm_ceiling),
                         "done": False,
                         "timestamp": time.time(),
                         "tested": {
                             key: dict(value)
                             for key, value in tested_state.items()
                         },
                         "th_cache": {
                             str(k): _sanitize_thresholds_for_resume(th_cache[k])
                             for k in th_cache
                         }}, cache_tag)
        if LOD_DEBUG_ENABLED:
            _lod_debug_log({
                "phase": "lod_iteration_bounds",
                "distance_um": float(dist_um),
                "iteration": int(iteration),
                "nm_min": int(nm_min),
                "nm_max": int(nm_max),
                "lod_nm_current": float(lod_nm),
                "best_ser": float(best_ser),
                "best_nm": int(best_nm) if best_nm is not None else None,
            })

    if CANCEL.is_set() and math.isnan(lod_nm):
        skip_reason = skip_reason or "cancelled"
        metrics["skip_reason"] = skip_reason
        return float("nan"), best_ser, progress_count, _final_metrics()

    # If an optimized local bracket was exhausted below the configured ceiling,
    # keep expanding upward. A local bracket can be a speed hint, but only the
    # global ceiling is allowed to prove that no LoD exists.
    recovery_exhausted_ceiling = False
    if math.isnan(lod_nm) and nm_min > nm_max and nm_max < nm_ceiling and not CANCEL.is_set():
        recovery_growth = float(cfg_base.get("_lod_recovery_growth", 1.6))
        if not math.isfinite(recovery_growth) or recovery_growth <= 1.0:
            recovery_growth = 1.6
        max_recovery_steps = int(cfg_base.get("_lod_max_recovery_steps", 32))
        recovery_low = max(0, int(nm_max))
        print(
            f"    [{dist_um}μm|{ctrl_str}] Local LoD bracket exhausted below ceiling; "
            f"expanding from Nm>{recovery_low} toward {nm_ceiling}",
            flush=True,
        )
        if LOD_DEBUG_ENABLED:
            _lod_debug_log({
                "phase": "lod_recovery_start",
                "distance_um": float(dist_um),
                "recovery_low": int(recovery_low),
                "nm_ceiling": int(nm_ceiling),
                "best_nm": int(best_nm) if best_nm is not None else None,
                "best_ser": float(best_ser),
            })

        for recovery_step in range(max_recovery_steps):
            if recovery_low >= nm_ceiling or CANCEL.is_set():
                break
            recovery_high = min(
                nm_ceiling,
                max(recovery_low + 1, int(math.ceil(max(1, recovery_low) * recovery_growth))),
            )
            if recovery_high <= recovery_low:
                recovery_high = min(nm_ceiling, recovery_low + 1)

            print(
                f"    [{dist_um}μm|{ctrl_str}] Recovery probe Nm={recovery_high} "
                f"(step {recovery_step + 1}/{max_recovery_steps})",
                flush=True,
            )
            ser_high, _, _, _ = _evaluate_nm_for_recovery(
                int(recovery_high),
                "recovery_expand",
                max(seq_len_mid, min(seq_len_full, seq_len_mid)),
            )
            progress_count += 1
            metrics["iterations"] += 1
            if math.isfinite(ser_high) and ser_high < best_ser:
                best_ser = ser_high
                best_nm = int(recovery_high)

            if ser_high <= target_ser:
                ser_high_full, _, _, _ = _evaluate_nm_for_recovery(
                    int(recovery_high),
                    "recovery_confirm",
                    seq_len_full,
                )
                progress_count += 1
                metrics["iterations"] += 1
                if math.isfinite(ser_high_full) and ser_high_full < best_ser:
                    best_ser = ser_high_full
                    best_nm = int(recovery_high)
                if not math.isfinite(ser_high_full):
                    if int(recovery_high) >= nm_ceiling:
                        break
                    recovery_low = int(recovery_high)
                    continue
                if ser_high_full > target_ser:
                    recovery_low = int(recovery_high)
                    continue
                lo = recovery_low + 1
                hi = int(recovery_high) - 1
                candidate_nm = int(recovery_high)
                candidate_ser = float(ser_high_full)
                for refine_step in range(20):
                    if lo > hi or CANCEL.is_set():
                        break
                    mid = int((lo + hi) / 2)
                    ser_mid, _, _, _ = _evaluate_nm_for_recovery(
                        mid,
                        "recovery_refine",
                        seq_len_full,
                    )
                    progress_count += 1
                    metrics["iterations"] += 1
                    if ser_mid < best_ser:
                        best_ser = ser_mid
                        best_nm = mid
                    if ser_mid <= target_ser:
                        candidate_nm = mid
                        candidate_ser = float(ser_mid)
                        hi = mid - 1
                    else:
                        lo = mid + 1
                lod_nm = float(candidate_nm)
                best_ser = float(candidate_ser)
                nm_min = int(candidate_nm)
                nm_max = int(candidate_nm)
                if LOD_DEBUG_ENABLED:
                    _lod_debug_log({
                        "phase": "lod_recovery_success",
                        "distance_um": float(dist_um),
                        "lod_nm": int(candidate_nm),
                        "ser": float(candidate_ser),
                        "recovery_step": int(recovery_step + 1),
                    })
                break

            if int(recovery_high) >= nm_ceiling and (
                not math.isfinite(ser_high) or ser_high > target_ser
            ):
                break
            recovery_low = int(recovery_high)
        recovery_exhausted_ceiling = math.isnan(lod_nm) and recovery_low >= nm_ceiling

    final_validation_failed_nm: Optional[int] = None

    # Bound validation retries so a noisy threshold cannot create unbounded work.
    # Single-point validation is valid only after the bracket has collapsed.
    if math.isnan(lod_nm) and nm_min <= nm_ceiling and nm_min == nm_max:
        print(f"    [{dist_um}μm|{ctrl_str}] Final validation at Nm={nm_min}")
        cfg_final = deepcopy(cfg_base)
        cfg_final['pipeline']['Nm_per_symbol'] = nm_min
        if LOD_DEBUG_ENABLED:
            _lod_debug_log({
                "phase": "lod_final_validation_start",
                "distance_um": float(dist_um),
                "nm": int(nm_min),
                "nm_ceiling": int(nm_ceiling),
                "seeds": [int(s) for s in seeds],
            })
        
        # Validation must use the same minimum receiver window as the search phase.
        Ts = float(cfg_final['pipeline'].get(
            'symbol_period_s',
            calculate_dynamic_symbol_period(float(cfg_final['pipeline']['distance_um']), cfg_final)
        ))
        min_win = _enforce_min_window(cfg_final, Ts)
        cfg_final.setdefault('detection', {})
        cfg_final['pipeline']['time_window_s'] = max(cfg_final['pipeline'].get('time_window_s', 0.0), min_win)
        cfg_final['detection']['decision_window_s'] = min_win
        
        cal_seeds = list(validation_cal_seeds)
        with reporting_calibration_failure("LoD final validation", cfg_final):
            thresholds = calibrate_thresholds(cfg_final, cal_seeds, recalibrate=False, save_to_file=True, verbose=False)
        _apply_thresholds_into_cfg(cfg_final, thresholds)

        # Bound validation work while preserving the configured minimum evidence.
        max_validation_seeds = cfg_base.get('max_lod_validation_seeds', len(seeds))
        validation_seeds = seeds[:max_validation_seeds] if max_validation_seeds < len(seeds) else seeds
        if len(validation_seeds) < len(seeds):
            print(f"    [{dist_um}μm|{ctrl_str}] Validation capped at {max_validation_seeds}/{len(seeds)} seeds")

        results2: List[Dict[str, Any]] = []
        last_validation_error: Optional[BaseException] = None
        validation_start = time.perf_counter()
        for i, sd in enumerate(validation_seeds):
            cfg_run2 = deepcopy(cfg_final)
            cfg_run2['pipeline']['random_seed'] = sd
            cfg_run2['disable_progress'] = True
            reject_engine_warmup_symbols(cfg_run2)
            try:
                r2 = run_sequence(cfg_run2)
            except Exception as exc:
                last_validation_error = exc
                r2 = None
            if r2 is not None:
                results2.append(r2)
                progress_count += 1  # Count validation seeds
                if progress_cb is not None:
                    try:
                        progress_cb.put(1)
                    except Exception:
                        pass
                
                # Stop once the confidence criterion is met; additional seeds do not change acceptance.
                if len(results2) >= 5:  # Minimum for statistical validity
                    interim_errors = sum(cast(int, r['errors']) for r in results2)
                    validation_seq_len = int(cfg_final['pipeline']['sequence_length'])
                    interim_symbols = sum(_result_sequence_length(r, validation_seq_len) for r in results2)
                    interim_ser = interim_errors / interim_symbols if interim_symbols > 0 else 1.0
                    if interim_ser <= target_ser * 0.8:  # Clear success margin
                        print(f"    [{dist_um}μm|{ctrl_str}] Early validation success after {len(results2)} seeds (SER={interim_ser:.4f})")
                        break

        validation_time = time.perf_counter() - validation_start

        if not results2 and validation_seeds and not CANCEL.is_set():
            raise _every_seed_failed(
                "final validation", dist_um, int(nm_min), len(validation_seeds), last_validation_error
            )
        if results2:
            validation_seq_len = int(cfg_final['pipeline']['sequence_length'])
            total_symbols = sum(_result_sequence_length(r, validation_seq_len) for r in results2)
            total_errors = sum(cast(int, r['errors']) for r in results2)
            final_ser = total_errors / total_symbols if total_symbols > 0 else 1.0
            if final_ser < best_ser:
                best_ser = float(final_ser)
                best_nm = int(nm_min)
            _record_trace_entry(
                int(nm_min),
                "validation_summary",
                int(total_errors),
                int(total_symbols),
                float(final_ser),
                len(results2),
                {
                    "status": "pass" if final_ser <= target_ser else "fail",
                    "validation_time_s": float(validation_time),
                },
            )
            if final_ser <= target_ser:
                # Account for the bounded search, validation seeds, and fixed setup work.
                actual_progress = 20 + len(seeds) + 5  # max 20 iterations + validation seeds + overhead
                if LOD_DEBUG_ENABLED:
                    _lod_debug_log({
                        "phase": "lod_final_validation_success",
                        "distance_um": float(dist_um),
                        "nm": int(nm_min),
                        "final_ser": float(final_ser),
                        "validation_seeds": len(results2),
                    })
                return nm_min, final_ser, actual_progress, _final_metrics()
            final_validation_failed_nm = int(nm_min)

    # Last-chance guard: do not return NaN from an inconclusive local bracket
    # without testing the configured global ceiling. If the ceiling passes,
    # refine downward with full-length evaluations.
    if math.isnan(lod_nm) and not CANCEL.is_set() and not recovery_exhausted_ceiling:
        if final_validation_failed_nm is not None:
            ceiling_low = int(final_validation_failed_nm)
        else:
            ceiling_low = max(int(nm_floor_default) - 1, int(nm_min) - 1)

        if ceiling_low >= nm_ceiling:
            if final_validation_failed_nm is not None:
                recovery_exhausted_ceiling = True
        else:
            print(
                f"    [{dist_um}μm|{ctrl_str}] No LoD found below Nm={max(0, ceiling_low)}; "
                f"probing configured ceiling Nm={nm_ceiling}",
                flush=True,
            )
            ser_ceiling, _, _, _ = _evaluate_nm_for_recovery(
                int(nm_ceiling),
                "ceiling_probe",
                seq_len_full,
            )
            progress_count += 1
            metrics["iterations"] += 1
            if math.isfinite(ser_ceiling) and ser_ceiling < best_ser:
                best_ser = float(ser_ceiling)
                best_nm = int(nm_ceiling)

            if not math.isfinite(ser_ceiling):
                skip_reason = skip_reason or "simulation_failed"
            elif ser_ceiling > target_ser:
                recovery_exhausted_ceiling = True
            else:
                lo = max(int(nm_floor_default), int(ceiling_low) + 1)
                hi = int(nm_ceiling) - 1
                candidate_nm = int(nm_ceiling)
                candidate_ser = float(ser_ceiling)
                for refine_step in range(20):
                    if lo > hi or CANCEL.is_set():
                        break
                    mid = int((lo + hi) / 2)
                    ser_mid, _, _, _ = _evaluate_nm_for_recovery(
                        mid,
                        "ceiling_refine",
                        seq_len_full,
                    )
                    progress_count += 1
                    metrics["iterations"] += 1
                    if math.isfinite(ser_mid) and ser_mid < best_ser:
                        best_ser = float(ser_mid)
                        best_nm = mid
                    if math.isfinite(ser_mid) and ser_mid <= target_ser:
                        candidate_nm = mid
                        candidate_ser = float(ser_mid)
                        hi = mid - 1
                    else:
                        lo = mid + 1
                lod_nm = float(candidate_nm)
                best_ser = float(candidate_ser)
                nm_min = int(candidate_nm)
                nm_max = int(candidate_nm)
                if LOD_DEBUG_ENABLED:
                    _lod_debug_log({
                        "phase": "lod_ceiling_probe_success",
                        "distance_um": float(dist_um),
                        "lod_nm": int(candidate_nm),
                        "ser": float(candidate_ser),
                    })

    if recovery_exhausted_ceiling and math.isnan(lod_nm):
        skip_reason = "nm_ceiling_exhausted"
        _save_skip_state(skip_reason)
    final_lod_nm = lod_nm if not math.isnan(lod_nm) else float('nan')
    final_ser = best_ser
    
    if LOD_DEBUG_ENABLED:
        _lod_debug_log({
            "phase": "lod_find_result",
            "distance_um": float(cfg_base['pipeline'].get('distance_um', float('nan'))),
            "lod_nm": float(final_lod_nm),
            "best_ser": float(final_ser),
            "progress_count": int(progress_count),
            "nm_min_final": int(nm_min),
            "nm_max_final": int(nm_max),
        })
    
    # Report completed work so parent progress remains accurate after early exits.
    return final_lod_nm, final_ser, progress_count, _final_metrics()




def validate_lod_point_with_full_seeds(
    backend: Any,
    cfg_base: Dict[str, Any],
    lod_nm: int,
    full_seeds: List[int],
    frozen_distance_payload: Optional[Dict[str, Any]] = None,
    *,
    target_ser: float = 0.01,
    progress_cb: Optional[Any] = None,
) -> Tuple[float, float, float, float]:
    """Revalidate the accepted LoD with full seeds and return SER/rate confidence bounds."""
    _get_distance_freeze_payload = backend._get_distance_freeze_payload
    _get_correlation_mode = getattr(backend, "_get_correlation_mode", lambda cfg: "legacy")
    _compose_correlation_cache_tag = getattr(
        backend,
        "_compose_correlation_cache_tag",
        lambda tag, corr_mode: f"{tag}__corr_{corr_mode}",
    )
    _enforce_min_window = backend._enforce_min_window
    calibrate_thresholds_cached = backend.calibrate_thresholds_cached
    _apply_thresholds_into_cfg = backend._apply_thresholds_into_cfg
    read_seed_cache = getattr(backend, "read_seed_cache", lambda *args, **kwargs: None)
    run_param_seed_combo = backend.run_param_seed_combo
    _lod_config_hash = getattr(backend, "_lod_config_hash", lambda cfg, target, seeds: "legacy-validation-cache")
    calculate_dynamic_symbol_period = backend.calculate_dynamic_symbol_period
    cfg = deepcopy(cfg_base)
    distance_um = float(cfg['pipeline'].get('distance_um', cfg_base.get('pipeline', {}).get('distance_um', 0.0)))
    if frozen_distance_payload is None:
        frozen_distance_payload = _get_distance_freeze_payload(cfg_base, distance_um, keep_window=False)
    # Rebuild timing after distance materialization so validation matches the search channel.
    Ts = calculate_dynamic_symbol_period(float(cfg['pipeline']['distance_um']), cfg)
    cfg['pipeline']['symbol_period_s'] = Ts
    min_win = _enforce_min_window(cfg, Ts)
    cfg['pipeline']['time_window_s'] = max(cfg['pipeline'].get('time_window_s', 0.0), min_win)
    cfg.setdefault('detection', {})
    cfg['detection']['decision_window_s'] = min_win

    frozen_payload = deepcopy(frozen_distance_payload) if frozen_distance_payload else None
    if frozen_payload is None:
        frozen_payload = _get_distance_freeze_payload(cfg_base, distance_um, keep_window=False)
    if frozen_payload:
        cfg['pipeline']['_frozen_noise'] = frozen_payload
        cfg['_prefer_distance_freeze'] = True
    else:
        cfg['pipeline'].pop('_frozen_noise', None)
        cfg.pop('_prefer_distance_freeze', None)
    
    cfg['pipeline']['Nm_per_symbol'] = int(round(float(lod_nm)))

    # A validation-only sequence length may strengthen evidence without changing search cost.
    lod_validate_seq_len = cfg_base.get('_lod_validate_seq_len', None)
    if lod_validate_seq_len:
        cfg['pipeline']['sequence_length'] = int(lod_validate_seq_len)
        print(f"    📏 LoD validation using shorter sequences: {lod_validate_seq_len} symbols/seed")

    # Apply thresholds at this exact operating point
    with reporting_calibration_failure("LoD full-seed validation", cfg):
        th = calibrate_thresholds_cached(cfg, calibration_seeds_for_evaluation(full_seeds, 10))
    _apply_thresholds_into_cfg(cfg, th)
    corr_mode = _get_correlation_mode(cfg)
    mode_name = str(cfg["pipeline"].get("modulation", "unknown"))
    use_ctrl = bool(cfg["pipeline"].get("use_control_channel", True))
    cache_tag = _compose_correlation_cache_tag(
        f"d{int(distance_um)}um__lod_full_validation",
        corr_mode,
    )
    validation_hash = _phase_config_hash(
        _lod_config_hash,
        cfg,
        float(target_ser),
        full_seeds,
        "lod_full_validation",
        {"lod_nm": int(round(float(lod_nm)))},
    )
    cfg["_lod_seed_cache_hash"] = validation_hash

    # Adaptive stopping is driven by confidence width after the minimum seed count.
    target_ci = float(cfg_base.get('_stage13_target_ci', 0.0))  # reuse runner knob
    min_ci_seeds = int(cfg_base.get('_stage13_min_ci_seeds', 8))

    def _wilson_halfwidth(k_err: int, n_tot: int, z: float = 1.96) -> float:
        if n_tot <= 0:
            return 1.0
        p = k_err / n_tot
        denom = 1 + z*z/n_tot
        rad = z * math.sqrt(p*(1-p)/n_tot + z*z/(4*n_tot*n_tot)) / denom
        return rad

    # Determine bits/symbol
    mode = cfg['pipeline']['modulation']
    if mode == 'MoSK':
        bpsym = 1.0
    elif mode == 'CSK':
        M = int(cfg['pipeline'].get('csk_levels', 4))
        bpsym = float(math.log2(max(M, 2)))
    else:
        bpsym = 2.0

    per_seed_rates, per_seed_ser = [], []
    rate_weights: List[int] = []
    Ts_list = []
    
    # Running counts support confidence checks without retaining every decoded symbol.
    k_err, n_tot = 0, 0
    processed_seeds = 0
    cfg_base['_last_lod_validation_errors'] = 0
    cfg_base['_last_lod_validation_symbols'] = 0
    cfg_base['_last_lod_validation_seeds'] = 0
    clear_seed_failure()

    for i, seed in enumerate(full_seeds):
        res = _cached_seed_result(
            read_seed_cache,
            mode=mode_name,
            sweep="lod_full_validation",
            value=int(round(float(lod_nm))),
            seed=int(seed),
            use_ctrl=use_ctrl,
            cache_tag=cache_tag,
            cache_hash=validation_hash,
            min_sequence_length=int(cfg["pipeline"].get("sequence_length", 0)),
        )
        if res is None:
            res = run_param_seed_combo(
                cfg,
                "pipeline.Nm_per_symbol",
                int(round(float(lod_nm))),
                seed,
                debug_calibration=False,
                thresholds_override=th,
                sweep_name="lod_full_validation",
                cache_tag=cache_tag,
            )
        if res is None:
            continue
        _emit_progress(progress_cb)
        L = int(res.get('sequence_length', cfg['pipeline']['sequence_length']))
        e = res.get('errors', None)
        ser_seed = float(res.get('ser', res.get('SER', (e / L) if (e is not None and L > 0) else 1.0)))
        Ts_seed = float(res.get('symbol_period_s', Ts))

        # Accumulate actual validation work for adaptive stopping and trace bookkeeping.
        if L > 0:
            if e is not None:
                seed_errors = int(e)
            else:
                seed_errors = int(round(min(max(ser_seed, 0.0), 1.0) * L))
            k_err += seed_errors
            n_tot += L
            processed_seeds += 1

        per_seed_rates.append((bpsym / Ts_seed) * (1.0 - ser_seed))
        per_seed_ser.append(ser_seed)
        rate_weights.append(max(1, int(L)))
        Ts_list.append(Ts_seed)

        # Stop only after both minimum evidence and confidence-width requirements are satisfied.
        if target_ci > 0 and (i + 1) >= min_ci_seeds:
            if _wilson_halfwidth(k_err, n_tot) <= target_ci:
                print(f"    ✓ Early CI stop: {i+1}/{len(full_seeds)} seeds (CI half-width ≤ {target_ci:.3f})")
                break

    if per_seed_rates:
        cfg_base['_last_lod_validation_errors'] = int(k_err)
        cfg_base['_last_lod_validation_symbols'] = int(n_tot)
        cfg_base['_last_lod_validation_seeds'] = int(processed_seeds)
        ser_pooled = float(k_err / n_tot) if n_tot > 0 else float(np.mean(per_seed_ser))
        mean_rate = float(np.average(per_seed_rates, weights=rate_weights)) if rate_weights else float(np.mean(per_seed_rates))
        std_rate = float(np.std(per_seed_rates, ddof=1)) if len(per_seed_rates) > 1 else 0.0
        n = max(1, len(per_seed_rates))
        try:
            from scipy.stats import t
            t_val = t.ppf(0.975, n - 1) if n > 1 else 1.96
        except Exception:
            t_val = 1.96
        ci_half = t_val * std_rate / math.sqrt(n)
        Ts_mean = float(np.mean(Ts_list)) if Ts_list else Ts
        return (ser_pooled,
                mean_rate,
                max(0.0, mean_rate - ci_half),
                min(bpsym / Ts_mean, mean_rate + ci_half))
    else:
        cfg_base['_last_lod_validation_errors'] = 0
        cfg_base['_last_lod_validation_symbols'] = 0
        cfg_base['_last_lod_validation_seeds'] = 0
        if full_seeds:
            raise _every_seed_failed(
                "full-seed validation",
                distance_um,
                int(round(float(lod_nm))),
                len(full_seeds),
                last_error_text=last_seed_failure(),
            )
        # Conservative fallback
        Ts_mean = float(np.mean(Ts_list)) if Ts_list else Ts
        ser_fallback = 1.0
        rate = (bpsym / Ts_mean) * (1.0 - ser_fallback)
        return (ser_fallback, rate, rate, rate)


def _alphabet_size_for_lod(config: Dict[str, Any]) -> int:
    mode = str(config["pipeline"].get("modulation", "Hybrid"))
    if mode == "MoSK":
        return 2
    if mode.startswith("CSK"):
        return max(2, int(config["pipeline"].get("csk_levels", 4)))
    if mode == "Hybrid":
        return 4
    raise ValueError(f"unsupported LoD modulation {mode!r}")


def _tested_molecule_counts(lod_trace: List[Dict[str, Any]]) -> List[int]:
    tested: set[int] = set()
    for entry in lod_trace:
        try:
            value = int(round(float(entry.get("nm"))))
        except (TypeError, ValueError):
            continue
        if value > 0:
            tested.add(value)
    return sorted(tested)


def _qualify_fixed_lod_candidate(
    backend: Any,
    cfg_base: Dict[str, Any],
    *,
    dist_um: float,
    candidate_nm: int,
    tested_nm: List[int],
    search_seeds: List[int],
    target_ser: float,
    frozen_distance_payload: Optional[Dict[str, Any]],
    args: Optional[Any],
    progress_cb: Optional[Any],
) -> Tuple[HeldoutLodQualification, int]:
    """Evaluate one fixed adaptive candidate and lower neighbor on holdout seeds."""

    settings = resolve_lod_qualification_settings(cfg_base, args=args)
    if not settings.enabled:
        raise ValueError("held-out LoD qualification is not enabled")
    adaptive: AdaptiveLodCandidate = select_adaptive_lod_candidate(
        candidate_nm=int(candidate_nm),
        tested_nm=tested_nm,
        search_seed_ids=search_seeds,
    )
    holdout_seeds = settings.holdout_seed_ids or derive_disjoint_holdout_seeds(
        base_seed=settings.base_seed,
        search_seed_ids=adaptive.search_seed_ids,
        count=settings.holdout_seed_count,
    )
    overlap = set(adaptive.search_seed_ids).intersection(holdout_seeds)
    if overlap:
        overlap_text = ", ".join(str(seed) for seed in sorted(overlap))
        raise ValueError(f"adaptive-search and held-out seed IDs overlap: {overlap_text}")

    calibration_seeds = derive_disjoint_holdout_seeds(
        base_seed=(settings.base_seed + 0x43414C) % (2**31 - 1),
        search_seed_ids=tuple(sorted({*adaptive.search_seed_ids, *holdout_seeds})),
        count=settings.calibration_seed_count,
    )
    corr_mode = backend._get_correlation_mode(cfg_base)
    mode_name = str(cfg_base["pipeline"].get("modulation", "unknown"))
    use_ctrl = bool(cfg_base["pipeline"].get("use_control_channel", True))
    completed = 0

    def _records_for(nm_value: int, phase: str) -> List[HeldoutSymbolSequence]:
        nonlocal completed
        cfg_nm = deepcopy(cfg_base)
        pipeline = cfg_nm.setdefault("pipeline", {})
        pipeline["distance_um"] = float(dist_um)
        pipeline["Nm_per_symbol"] = int(nm_value)
        pipeline["sequence_length"] = settings.sequence_length
        symbol_period = float(backend.calculate_dynamic_symbol_period(float(dist_um), cfg_nm))
        pipeline["symbol_period_s"] = symbol_period
        decision_window = float(backend._enforce_min_window(cfg_nm, symbol_period))
        pipeline["time_window_s"] = max(
            float(pipeline.get("time_window_s", 0.0)),
            decision_window,
        )
        cfg_nm.setdefault("detection", {})["decision_window_s"] = decision_window
        if frozen_distance_payload:
            pipeline["_frozen_noise"] = deepcopy(frozen_distance_payload)
            cfg_nm["_prefer_distance_freeze"] = True
        else:
            pipeline.pop("_frozen_noise", None)
            cfg_nm.pop("_prefer_distance_freeze", None)

        with reporting_calibration_failure("held-out LoD qualification", cfg_nm):
            thresholds = backend.calibrate_thresholds_cached(cfg_nm, list(calibration_seeds))
        backend._apply_thresholds_into_cfg(cfg_nm, thresholds)
        cache_tag = backend._compose_correlation_cache_tag(
            f"d{int(dist_um)}um__{phase}",
            corr_mode,
        )
        phase_hash = _phase_config_hash(
            backend._lod_config_hash,
            cfg_nm,
            float(target_ser),
            list(holdout_seeds),
            phase,
            {
                "candidate_nm": adaptive.candidate_nm,
                "lower_neighbor_nm": adaptive.lower_neighbor_nm,
                "nm": int(nm_value),
                "block_length": settings.block_length_symbols,
                "bootstrap_replicates": settings.bootstrap_replicates,
                "bootstrap_random_seed": settings.bootstrap_random_seed,
            },
        )
        cfg_nm["_lod_seed_cache_hash"] = phase_hash
        records: List[HeldoutSymbolSequence] = []
        for seed in holdout_seeds:
            result = _cached_seed_result(
                backend.read_seed_cache,
                mode=mode_name,
                sweep=phase,
                value=int(nm_value),
                seed=int(seed),
                use_ctrl=use_ctrl,
                cache_tag=cache_tag,
                cache_hash=phase_hash,
                min_sequence_length=settings.sequence_length,
            )
            if result is None:
                result = backend.run_param_seed_combo(
                    cfg_nm,
                    "pipeline.Nm_per_symbol",
                    int(nm_value),
                    int(seed),
                    debug_calibration=False,
                    thresholds_override=thresholds,
                    sweep_name=phase,
                    cache_tag=cache_tag,
                )
            if not isinstance(result, dict):
                raise RuntimeError(f"{phase} simulation failed for seed {seed}")
            symbols_tx = result.get("symbols_tx")
            symbols_rx = result.get("symbols_rx")
            if symbols_tx is None or symbols_rx is None:
                raise RuntimeError(f"{phase} result for seed {seed} omitted symbol records")
            records.append(
                HeldoutSymbolSequence(
                    seed_id=int(seed),
                    symbols_tx=symbols_tx,
                    symbols_rx=symbols_rx,
                )
            )
            completed += 1
            _emit_progress(progress_cb)
        return records

    candidate_records = _records_for(adaptive.candidate_nm, "lod_holdout_candidate")
    lower_records = _records_for(adaptive.lower_neighbor_nm, "lod_holdout_lower_neighbor")
    qualification = qualify_heldout_lod(
        adaptive,
        candidate_records,
        lower_records,
        target_ser=target_ser,
        block_length=settings.block_length_symbols,
        bootstrap_replicates=settings.bootstrap_replicates,
        bootstrap_random_seed=settings.bootstrap_random_seed,
        alphabet_size=_alphabet_size_for_lod(cfg_base),
        confidence_level=settings.confidence_level,
    )
    return qualification, completed


def process_distance_for_lod(
    backend: Any,
    dist_um: float,
    cfg_base: Dict[str, Any],
    seeds: List[int],
    target_ser: float = 0.01,
    debug_calibration: bool = False,
    progress_cb: Optional[Any] = None,
    resume: bool = False,
    args: Optional[Any] = None,
    warm_lod_guess: Optional[int] = None,
    warm_bracket: Optional[Tuple[int, int]] = None,
    force_analytic_bracket: Optional[bool] = None,
) -> Dict[str, Any]:
    """Backend-driven per-distance LoD orchestration helper."""
    _get_correlation_mode = backend._get_correlation_mode
    _get_distance_freeze_payload = backend._get_distance_freeze_payload
    estimate_isi_overlap_ratio = backend.estimate_isi_overlap_ratio
    _maybe_warn_isi_overlap = backend._maybe_warn_isi_overlap
    calculate_dynamic_symbol_period = backend.calculate_dynamic_symbol_period
    _enforce_min_window = backend._enforce_min_window
    find_lod_for_ser_local = find_lod_for_ser
    _validate_lod_point_with_full_seeds_local = validate_lod_point_with_full_seeds
    calibrate_thresholds_cached = backend.calibrate_thresholds_cached
    _apply_thresholds_into_cfg = backend._apply_thresholds_into_cfg
    run_param_seed_combo = backend.run_param_seed_combo
    read_seed_cache = getattr(backend, "read_seed_cache", lambda *args, **kwargs: None)
    _compose_correlation_cache_tag = backend._compose_correlation_cache_tag
    _lod_config_hash = getattr(backend, "_lod_config_hash", lambda cfg_hash, target, seeds: "legacy-phase-cache")
    _lod_state_load = backend._lod_state_load
    _lod_state_save = backend._lod_state_save
    _lod_state_path = backend._lod_state_path
    _lod_debug_log = backend._lod_debug_log
    LOD_DEBUG_ENABLED = bool(getattr(backend, "LOD_DEBUG_ENABLED", False))
    actual_progress = 0
    skipped_reason = None
    cfg = deepcopy(cfg_base)
    corr_mode = _get_correlation_mode(cfg)
    qualification_settings = resolve_lod_qualification_settings(cfg_base, args=args)
    qualification_enabled = qualification_settings.enabled
    if qualification_enabled:
        cfg["_lod_qualification_resume_settings"] = qualification_settings.to_fingerprint()
    qualification_audit = lod_qualification_audit_defaults(enabled=qualification_enabled)
    if qualification_enabled:
        qualification_audit.update(
            {
                "lod_qualification_search_seed_ids": ";".join(str(seed) for seed in sorted(seeds)),
                "lod_qualification_holdout_seed_count": qualification_settings.holdout_seed_count,
                "lod_qualification_block_length_symbols": (
                    qualification_settings.block_length_symbols
                ),
                "lod_qualification_bootstrap_replicates": (
                    qualification_settings.bootstrap_replicates
                ),
                "lod_qualification_bootstrap_random_seed": (
                    qualification_settings.bootstrap_random_seed
                ),
                "lod_qualification_confidence_level": qualification_settings.confidence_level,
            }
        )
    distance_freeze_payload = _get_distance_freeze_payload(cfg_base, float(dist_um), keep_window=False)
    lod_trace: List[Dict[str, Any]] = []
    validation_time = 0.0
    sigma_time = 0.0
    
    # Distance must be materialized before symbol-period and decision-window derivation.
    cfg['pipeline']['distance_um'] = float(dist_um)
    
    # Timing derives from the distance-specific channel before policy checks.
    Ts_dyn = calculate_dynamic_symbol_period(float(dist_um), cfg)
    cfg['pipeline']['symbol_period_s'] = Ts_dyn
    min_win = _enforce_min_window(cfg, Ts_dyn)
    cfg['pipeline']['time_window_s'] = max(cfg['pipeline'].get('time_window_s', 0.0), min_win)
    cfg.setdefault('detection', {})
    cfg['detection']['decision_window_s'] = min_win

    if LOD_DEBUG_ENABLED:
        # Start the distance-level trace before any policy can skip or alter the search.
        _lod_debug_log({
            "phase": "lod_distance_start",
            "distance_um": float(dist_um),
            "target_ser": float(target_ser),
            "seeds": [int(s) for s in seeds],
            "resume": bool(resume),
            "warm_lod_guess": int(warm_lod_guess) if warm_lod_guess else None,
            "analytic_lod_bracket": bool(cfg.get('_analytic_lod_bracket', False)),
            "lod_nm_min": int(cfg_base['pipeline'].get('lod_nm_min', 50)),
            "lod_nm_max": int(cfg_base.get('pipeline', {}).get('lod_nm_max', cfg_base.get('lod_max_nm', 1000000))),
            "decision_window_s": float(cfg['detection']['decision_window_s']),
            "decision_window_policy": str(cfg.get('detection', {}).get('decision_window_policy', 'unknown')),
            "sequence_length": int(cfg['pipeline'].get('sequence_length', 0)),
            "progress_mode": getattr(args, "progress", None) if args else None,
        })

    if distance_freeze_payload:
        cfg['pipeline']['_frozen_noise'] = deepcopy(distance_freeze_payload)
        cfg['_prefer_distance_freeze'] = True
    else:
        cfg['pipeline'].pop('_frozen_noise', None)
        cfg.pop('_prefer_distance_freeze', None)

    isi_overlap_ratio_initial = estimate_isi_overlap_ratio(cfg)
    _maybe_warn_isi_overlap(cfg, isi_overlap_ratio_initial, context=f"LoD distance {dist_um:.0f} um")

    # CLI policy takes precedence; configuration supplies the non-CLI default.
    allow_ts_arg = getattr(args, "allow_ts_exceed", None)
    allow_ts = bool(allow_ts_arg) if allow_ts_arg is not None else False
    if allow_ts_arg is None:
        allow_ts = bool(cfg_base.get('analysis', {}).get('allow_ts_exceed', False))
    # Warning-only mode records the policy breach but keeps the distance in the sweep.
    warn_only = bool(getattr(args, "ts_warn_only", False))

    def _early_failure_result(skipped_reason: str, *, rate_value: float = float('nan')) -> Dict[str, Any]:
        try:
            lod_ceiling = int(cfg['pipeline'].get('lod_nm_max', cfg.get('lod_max_nm', 1000000)))
        except Exception:
            lod_ceiling = 1000000
        row = {
            'distance_um': dist_um,
            'lod_nm': float('nan'),
            'ser_at_lod': float('nan'),
            'lod_config_hash': "",
            'correlation_mode': corr_mode,
            'data_rate_bps': rate_value,
            'data_rate_ci_low': float('nan'),
            'data_rate_ci_high': float('nan'),
            'symbol_period_s': Ts_dyn,
            'isi_enabled': bool(cfg['pipeline'].get('enable_isi', False)),
            'isi_memory_symbols': int(cfg['pipeline'].get('isi_memory_symbols', 0)) if cfg['pipeline'].get('enable_isi', False) else 0,
            'decision_window_s': float(cfg.get('detection', {}).get('decision_window_s', Ts_dyn)),
            'isi_overlap_ratio': isi_overlap_ratio_initial,
            'use_ctrl': bool(cfg['pipeline'].get('use_control_channel', True)),
            'mode': cfg['pipeline']['modulation'],
            'noise_sigma_I_diff': float('nan'),
            'noise_sigma_thermal': float('nan'),
            'noise_sigma_flicker': float('nan'),
            'noise_sigma_drift': float('nan'),
            'noise_thermal_fraction': float('nan'),
            'noise_sigma_I_diff_measured': float('nan'),
            'noise_sigma_thermal_measured': float('nan'),
            'noise_sigma_flicker_measured': float('nan'),
            'noise_sigma_drift_measured': float('nan'),
            'noise_thermal_fraction_measured': float('nan'),
            'noise_sigma_I_diff_is_measured': False,
            'noise_sigma_thermal_is_measured': False,
            'noise_sigma_flicker_is_measured': False,
            'noise_sigma_drift_is_measured': False,
            'noise_thermal_fraction_is_measured': False,
            'I_dc_used_A': float('nan'),
            'V_g_bias_V_used': float('nan'),
            'gm_S': float('nan'),
            'C_tot_F': float('nan'),
            'actual_progress': 0,
            'skipped_reason': skipped_reason,
            'lod_time_search_wall_s': 0.0,
            'lod_time_calibration_s': 0.0,
            'lod_time_simulation_s': 0.0,
            'lod_time_downstep_s': 0.0,
            'lod_time_overhead_s': 0.0,
            'lod_time_total_s': 0.0,
            'lod_time_validation_s': 0.0,
            'lod_time_sigma_s': 0.0,
            'lod_time_search_iterations': 0,
            'lod_seeds_simulated': 0,
            'lod_found': False,
            'best_seen_ser': float('nan'),
            'lod_nm_ceiling': int(lod_ceiling),
            'lod_nm_search': float('nan'),
            'lod_trace': [],
        }
        row.update(rho_audit_defaults())
        row.update(qualification_audit)
        return row

    # Apply the configured symbol-period policy before allocating an expensive search.
    max_symbol_duration_s = cfg_base.get('max_symbol_duration_s', None)
    if (not allow_ts) and (max_symbol_duration_s is not None) and (max_symbol_duration_s > 0) and (Ts_dyn > max_symbol_duration_s):
        if warn_only:
            print(f"⚠️  WARNING: distance {dist_um}μm has long symbol period {Ts_dyn:.1f}s (exceeds {max_symbol_duration_s}s), continuing anyway")
            # Warning-only policy preserves the point for expert review.
        else:
            print(f"⚠️  Skipping distance {dist_um}μm: symbol period {Ts_dyn:.1f}s exceeds limit {max_symbol_duration_s}s")
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_distance_skip",
                    "distance_um": float(dist_um),
                    "reason": "ts_explosion",
                    "Ts_dyn": float(Ts_dyn),
                    "max_symbol_duration_s": float(max_symbol_duration_s),
                })
            return _early_failure_result(f'Ts_explosion_{Ts_dyn:.1f}s', rate_value=0.0)
    # The CLI cap can further tighten the configuration-level duration policy.
    cap_cli = getattr(args, "max_ts_for_lod", None) if args else None
    if (not allow_ts) and (cap_cli is not None) and (float(cap_cli) > 0) and (Ts_dyn > float(cap_cli)):
        if warn_only:
            print(f"⚠️  WARNING: distance {dist_um}μm has long symbol period {Ts_dyn:.1f}s (exceeds CLI limit {cap_cli}s), continuing anyway")
            # Warning-only policy preserves the point for expert review.
        else:
            if LOD_DEBUG_ENABLED:
                _lod_debug_log({
                    "phase": "lod_distance_skip",
                    "distance_um": float(dist_um),
                    "reason": "ts_cli_limit",
                    "Ts_dyn": float(Ts_dyn),
                    "cli_limit": float(cap_cli),
                })
            return _early_failure_result(f'Ts>{cap_cli}s')
    
    # LoD search can use shorter sequences to bracket quickly
    if args and getattr(args, "lod_seq_len", None):
        cfg['pipeline']['sequence_length'] = args.lod_seq_len
    
    # Pass the distance-local warm guess into the search bracket.
    if warm_lod_guess and warm_lod_guess > 0:
        cfg['_warm_lod_guess'] = int(warm_lod_guess)
    else:
        cfg.pop('_warm_lod_guess', None)

    if warm_bracket:
        lb, ub = warm_bracket
        cfg['_warm_bracket_min'] = int(lb)
        cfg['_warm_bracket_max'] = int(ub)
    else:
        cfg.pop('_warm_bracket_min', None)
        cfg.pop('_warm_bracket_max', None)
    
    analytic_flag = force_analytic_bracket
    if analytic_flag is None:
        analytic_flag = bool(getattr(args, "analytic_lod_bracket", False)) if args else False
    if analytic_flag:
        cfg['_analytic_lod_bracket'] = True
    else:
        cfg.pop('_analytic_lod_bracket', None)
    
    # Materialize the resolved ceiling under the canonical pipeline key.
    cfg['pipeline']['lod_nm_max'] = resolve_lod_nm_max(cfg, getattr(args, "lod_max_nm", None))
    
    search_metrics: Dict[str, Any] = {
        "calibration_s": 0.0,
        "simulation_s": 0.0,
        "downstep_s": 0.0,
        "overhead_s": 0.0,
        "total_s": 0.0,
        "seeds_simulated": 0,
        "iterations": 0,
    }
    search_wall = 0.0
    search_start = time.perf_counter()
    search_done = False
    # The value the search returns, before any validation; recorded in the row as lod_nm_search.
    lod_nm_search = float('nan')
    # Later steps without any seed result leave their fields empty and name the step in skipped_reason.
    step_reasons: List[str] = []
    step_errors: List[str] = []

    def _step_without_result(step: str, fields: str, exc: Optional[BaseException] = None) -> None:
        if exc is not None:
            detail = f"{type(exc).__name__}: {exc}"
        else:
            detail = last_seed_failure() or "no seed returned a result"
        step_reasons.append(f"lod_{step}_no_result")
        step_errors.append(f"{step}: {detail}")
        if step == "full_seed_validation":
            # Without the validation no LoD is reported; the search value stays visible.
            consequence = (
                f"no LoD is reported for this distance (lod_nm and {fields} are left empty); "
                f"the value found by the search, Nm={lod_nm}, is recorded in lod_nm_search"
            )
        else:
            consequence = f"the validated LoD, Nm={lod_nm}, is kept and {fields} are left empty"
        _warn(
            f"LoD at distance {dist_um} um: the {step.replace('_', ' ')} step has no result ({detail}); "
            f"{consequence}"
        )

    def _data_rate_without_result(exc: Optional[BaseException]) -> None:
        # The data rate of the row comes from the validation that follows; nothing is recorded here.
        detail = f"{type(exc).__name__}: {exc}" if exc is not None else (last_seed_failure() or "no seed returned a result")
        _warn(
            f"LoD at distance {dist_um} um: the data-rate step at Nm={lod_nm} has no result ({detail}); "
            "the LoD of the search is kept"
        )

    def _run_cached_phase_seed(
        cfg_phase: Dict[str, Any],
        phase: str,
        param_value: Union[int, float],
        seed: int,
        thresholds: Dict[str, Union[float, List[float], str]],
        seeds_for_hash: List[int],
        *,
        min_sequence_length: int = 0,
        debug: bool = False,
    ) -> Optional[Dict[str, Any]]:
        phase_cache_tag = _compose_correlation_cache_tag(f"d{int(dist_um)}um__{phase}", corr_mode)
        cfg_phase.pop("_lod_seed_cache_hash", None)
        phase_hash = _phase_config_hash(
            _lod_config_hash,
            cfg_phase,
            float(target_ser),
            seeds_for_hash,
            phase,
            {"param_value": float(param_value)},
        )
        cfg_phase["_lod_seed_cache_hash"] = phase_hash
        cached = _cached_seed_result(
            read_seed_cache,
            mode=str(cfg_phase["pipeline"].get("modulation", "unknown")),
            sweep=phase,
            value=param_value,
            seed=int(seed),
            use_ctrl=bool(cfg_phase["pipeline"].get("use_control_channel", True)),
            cache_tag=phase_cache_tag,
            cache_hash=phase_hash,
            min_sequence_length=min_sequence_length,
        )
        if cached is not None:
            return cached
        return run_param_seed_combo(
            cfg_phase,
            "pipeline.Nm_per_symbol",
            param_value,
            seed,
            debug_calibration=debug,
            thresholds_override=thresholds,
            sweep_name=phase,
            cache_tag=phase_cache_tag,
        )

    try:
        cache_tag = _compose_correlation_cache_tag(f"d{int(dist_um)}um", corr_mode)
        lod_nm, ser_at_lod, actual_progress, search_metrics = find_lod_for_ser_local(
            backend,
            cfg,
            seeds,
            target_ser,
            bool(debug_calibration),
            progress_cb,
            resume=resume, cache_tag=cache_tag
        )
        if isinstance(search_metrics, dict) and search_metrics.get("skip_reason"):
            skipped_reason = search_metrics.get("skip_reason")
        try:
            lod_nm_search = float(lod_nm)
        except (TypeError, ValueError):
            lod_nm_search = float('nan')
        search_wall = time.perf_counter() - search_start
        search_done = True
        raw_trace = cfg.pop('_lod_eval_trace', [])
        if isinstance(raw_trace, list):
            lod_trace = [dict(entry) for entry in raw_trace if isinstance(entry, dict)]
        else:
            lod_trace = []
        
        # Derive rate from per-seed SER at the accepted LoD operating point.
        if not np.isnan(lod_nm):
            cfg['pipeline']['Nm_per_symbol'] = int(round(float(lod_nm)))
            
            # Reapply the timing contract before independent rate simulations.
            Ts = cfg['pipeline']['symbol_period_s']
            min_win = _enforce_min_window(cfg, Ts)
            cfg['pipeline']['time_window_s'] = max(cfg['pipeline'].get('time_window_s', 0.0), min_win)
            cfg.setdefault('detection', {})
            cfg['detection']['decision_window_s'] = min_win

            # Rate estimates use the same calibrated detector contract as the search.
            cal_seeds = calibration_seeds_for_evaluation(seeds, 10)
            with reporting_calibration_failure("LoD data rate", cfg):
                th = calibrate_thresholds_cached(cfg, cal_seeds)
            _apply_thresholds_into_cfg(cfg, th)
            
            per_seed_rates = []
            per_seed_ser = []
            per_seed_Ts = []
            clear_seed_failure()

            # Bits per symbol by mode
            if cfg['pipeline']['modulation'] == 'MoSK':
                bits_per_symbol = 1.0
            elif cfg['pipeline']['modulation'] == 'CSK':
                M = int(cfg['pipeline'].get('csk_levels', 4))
                bits_per_symbol = float(math.log2(max(M, 2)))
            else:  # Hybrid
                bits_per_symbol = 2.0

            for seed in seeds:
                try:
                    res = _run_cached_phase_seed(
                        cfg,
                        "lod_data_rate",
                        int(round(float(lod_nm))),
                        seed,
                        th,
                        list(seeds),
                        min_sequence_length=int(cfg["pipeline"].get("sequence_length", 0)),
                    )
                    if res is None:
                        continue
                    actual_progress += 1

                    # Symbol period per seed (usually constant, but read if present)
                    Ts_seed = float(res.get('symbol_period_s', cfg['pipeline']['symbol_period_s']))

                    # SER per seed: prefer explicit keys, fall back to errors/sequence_length,
                    # and finally to ser_at_lod as a last resort.
                    L = int(cfg['pipeline']['sequence_length'])
                    e = res.get('errors', None)
                    ser_seed = res.get('ser', res.get('SER', (e / L) if (e is not None and L > 0) else ser_at_lod))
                    ser_seed = float(min(max(ser_seed, 0.0), 1.0))

                    per_seed_rates.append((bits_per_symbol / Ts_seed) * (1.0 - ser_seed))
                    per_seed_ser.append(ser_seed)
                    per_seed_Ts.append(Ts_seed)

                    _emit_progress(progress_cb)
                except Exception:
                    continue

            # Aggregate data rate with 95% t-CI (fallback to normal if SciPy missing)
            if per_seed_rates:
                mean_rate = float(np.mean(per_seed_rates))
                std_rate = float(np.std(per_seed_rates, ddof=1)) if len(per_seed_rates) > 1 else 0.0
                n = max(1, len(per_seed_rates))
                try:
                    from scipy.stats import t  # type: ignore
                    t_val = t.ppf(0.975, n - 1) if n > 1 else 1.96
                except Exception:
                    t_val = 1.96
                ci_half = t_val * std_rate / math.sqrt(n)

                data_rate_bps = mean_rate
                data_rate_ci_low = max(0.0, float(mean_rate - ci_half))  # Clamp to physical bounds
                # Optional: clamp upper bound to theoretical maximum
                Ts = float(cfg['pipeline']['symbol_period_s'])
                theoretical_max = float(bits_per_symbol / Ts)
                data_rate_ci_high = min(theoretical_max, float(mean_rate + ci_half))
            else:
                data_rate_bps = float('nan')
                data_rate_ci_low = float('nan')
                data_rate_ci_high = float('nan')
                _data_rate_without_result(None)
        else:
            data_rate_bps = float('nan')
            data_rate_ci_low = float('nan')
            data_rate_ci_high = float('nan')
    
    except Exception as e:
        if search_done:
            # Only the data-rate step failed (for example its calibration).
            data_rate_bps = float('nan')
            data_rate_ci_low = float('nan')
            data_rate_ci_high = float('nan')
            _data_rate_without_result(e)
        else:
            search_wall = time.perf_counter() - search_start
            print(f"Error processing distance {dist_um}: {e}")
            lod_nm = float('nan')
            ser_at_lod = float('nan')
            data_rate_bps = float('nan')
            data_rate_ci_low = float('nan')
            data_rate_ci_high = float('nan')
            skipped_reason = 'lod_search_failed'
            search_metrics = {
                "calibration_s": 0.0,
                "simulation_s": 0.0,
                "downstep_s": 0.0,
                "overhead_s": 0.0,
                "total_s": 0.0,
                "seeds_simulated": 0,
                "iterations": 0,
            }
    finally:
        cfg.pop('_warm_lod_guess', None)
        cfg.pop('_warm_bracket_min', None)
        cfg.pop('_warm_bracket_max', None)
        cfg.pop('_analytic_lod_bracket', None)
    
    # The rigorous path fixes the adaptive candidate before any holdout record is
    # inspected. A failed candidate remains failed and is never replaced by a
    # holdout-driven upward scan.
    if qualification_enabled and not np.isnan(lod_nm) and lod_nm > 0:
        qualification_start = time.perf_counter()
        try:
            qualification, qualification_progress = _qualify_fixed_lod_candidate(
                backend,
                cfg_base,
                dist_um=float(dist_um),
                candidate_nm=int(round(float(lod_nm))),
                tested_nm=_tested_molecule_counts(lod_trace),
                search_seeds=[int(seed) for seed in seeds],
                target_ser=float(target_ser),
                frozen_distance_payload=distance_freeze_payload,
                args=args,
                progress_cb=progress_cb,
            )
            actual_progress += int(qualification_progress)
            qualification_audit = qualification.to_stage_record()
            ser_at_lod = float(qualification.candidate_ser)
            lod_trace.append(
                {
                    "phase": "heldout_qualification",
                    "nm": int(qualification.candidate_nm),
                    "lower_neighbor_nm": int(qualification.lower_neighbor_nm),
                    "candidate_upper": float(qualification.candidate_qualification_upper),
                    "lower_neighbor_upper": float(
                        qualification.lower_neighbor_qualification_upper
                    ),
                    "qualified": bool(qualification.qualified),
                    "failure_reason": qualification.failure_reason or "",
                    "target_ser": float(target_ser),
                    "timestamp": time.time(),
                }
            )
            if qualification.qualified:
                lod_nm = int(qualification.candidate_nm)
                theoretical_rate = math.log2(_alphabet_size_for_lod(cfg)) / float(
                    cfg["pipeline"]["symbol_period_s"]
                )
                data_rate_bps = theoretical_rate * (1.0 - qualification.candidate_ser)
                data_rate_ci_low = theoretical_rate * (
                    1.0 - qualification.candidate_qualification_upper
                )
                data_rate_ci_high = theoretical_rate * (
                    1.0 - qualification.candidate_bootstrap_lower
                )
            else:
                skipped_reason = f"lod_heldout_{qualification.failure_reason or 'failed'}"
                lod_nm = float("nan")
                data_rate_bps = float("nan")
                data_rate_ci_low = float("nan")
                data_rate_ci_high = float("nan")
        except Exception as exc:
            qualification_audit["lod_qualification_failure_reason"] = (
                f"qualification_execution_failed: {exc}"
            )
            skipped_reason = "lod_heldout_qualification_execution_failed"
            lod_trace.append(
                {
                    "phase": "heldout_qualification",
                    "nm": int(round(float(lod_nm))),
                    "qualified": False,
                    "failure_reason": str(exc),
                    "target_ser": float(target_ser),
                    "timestamp": time.time(),
                }
            )
            lod_nm = float("nan")
            ser_at_lod = float("nan")
            data_rate_bps = float("nan")
            data_rate_ci_low = float("nan")
            data_rate_ci_high = float("nan")
        finally:
            validation_time += time.perf_counter() - qualification_start

    # Legacy runs retain the existing full-seed validation and bounded upward
    # correction for backward compatibility.
    full_seeds = getattr(args, "full_seeds", seeds)  # default to reduced set if absent
    validation_without_result = False
    if not qualification_enabled and not np.isnan(lod_nm) and lod_nm > 0:
        # Materialize distance so validation recomputes channel timing independently.
        cfg_base_with_distance = deepcopy(cfg_base)
        cfg_base_with_distance['pipeline']['distance_um'] = dist_um
        clear_seed_failure()
        try:
            ser_at_lod, data_rate_bps, data_rate_ci_low, data_rate_ci_high = \
                _validate_lod_point_with_full_seeds_local(
                    backend,
                    cfg_base_with_distance,
                    int(lod_nm),
                    full_seeds,
                    distance_freeze_payload,
                    target_ser=target_ser,
                    progress_cb=progress_cb,
                )
        except Exception as exc:
            # Nothing was measured: the validated SER and the data rate stay empty, and no LoD
            # is reported, because a LoD is a value that the full-seed validation confirmed.
            # The value of the search remains in lod_nm_search.
            validation_without_result = True
            ser_at_lod = float('nan')
            data_rate_bps = float('nan')
            data_rate_ci_low = float('nan')
            data_rate_ci_high = float('nan')
            _step_without_result("full_seed_validation", "the validated SER and the data rate", exc)
            lod_nm = float('nan')
        actual_progress += int(cfg_base_with_distance.get('_last_lod_validation_seeds', 0))
        
        # Full-seed rejection triggers bounded upward correction within the ceiling.
        if not validation_without_result and (not math.isfinite(float(ser_at_lod)) or ser_at_lod > target_ser):
            nm_try = int(max(lod_nm, 1))
            lod_ceiling = int(cfg_base_with_distance.get('pipeline', {}).get(
                'lod_nm_max',
                cfg.get('pipeline', {}).get('lod_nm_max', cfg.get('lod_max_nm', 1000000)),
            ))
            adjusted_to_valid_lod = False
            # Bound correction probes when full-seed validation rejects the search result.
            for _ in range(6):
                next_nm = int(math.ceil(nm_try * 1.25))
                if next_nm > lod_ceiling:
                    if nm_try >= lod_ceiling:
                        break
                    next_nm = int(lod_ceiling)
                nm_try = int(next_nm)
                clear_seed_failure()
                try:
                    ser2, rate2, lo2, hi2 = _validate_lod_point_with_full_seeds_local(
                        backend,
                        cfg_base_with_distance,
                        nm_try,
                        full_seeds,
                        distance_freeze_payload,
                        target_ser=target_ser,
                        progress_cb=progress_cb,
                    )
                except Exception as exc:
                    # No measurement at the larger Nm; the measured rejection stands.
                    step_errors.append(f"validation_adjust at Nm={nm_try}: {type(exc).__name__}: {exc}")
                    _warn(
                        f"LoD at distance {dist_um} um: the upward correction at Nm={nm_try} has no result "
                        f"({type(exc).__name__}: {exc}); the correction stops"
                    )
                    break
                actual_progress += int(cfg_base_with_distance.get('_last_lod_validation_seeds', 0))
                if math.isfinite(float(ser2)) and ser2 <= target_ser:
                    lod_nm, ser_at_lod = nm_try, ser2
                    data_rate_bps, data_rate_ci_low, data_rate_ci_high = rate2, lo2, hi2
                    adjusted_to_valid_lod = True
                    n_seen_adjust = int(cfg_base_with_distance.get('_last_lod_validation_symbols', 0))
                    if n_seen_adjust <= 0:
                        seq_len_val = int(cfg_base_with_distance['pipeline'].get('sequence_length', cfg['pipeline']['sequence_length']))
                        n_seen_adjust = seq_len_val * len(full_seeds)
                    k_err_adjust = int(cfg_base_with_distance.get(
                        '_last_lod_validation_errors',
                        round(ser2 * n_seen_adjust),
                    ))
                    lod_trace.append({
                        "phase": "validation_adjust",
                        "nm": int(nm_try),
                        "ser": float(ser2),
                        "distance_um": float(dist_um),
                        "n_seen": int(n_seen_adjust),
                        "k_err": int(k_err_adjust),
                        "validation_seeds": int(cfg_base_with_distance.get('_last_lod_validation_seeds', 0)),
                        "status": "pass",
                        "target_ser": float(target_ser),
                        "timestamp": time.time(),
                    })
                    break
            if (
                not adjusted_to_valid_lod
                and (not math.isfinite(float(ser_at_lod)) or ser_at_lod > target_ser)
            ):
                skipped_reason = skipped_reason or "lod_validation_failed"
                data_rate_bps = float("nan")
                data_rate_ci_low = float("nan")
                data_rate_ci_high = float("nan")
                lod_trace.append({
                    "phase": "validation_failed",
                    "nm": int(nm_try),
                    "ser": float(ser_at_lod),
                    "distance_um": float(dist_um),
                    "status": "fail",
                    "target_ser": float(target_ser),
                    "timestamp": time.time(),
                })
                lod_nm = float("nan")
    
    if (
        qualification_enabled
        and not qualification_audit["lod_qualification_qualified"]
        and not qualification_audit["lod_qualification_failure_reason"]
    ):
        qualification_audit["lod_qualification_failure_reason"] = (
            "adaptive_search_did_not_nominate_candidate"
        )

    # Aggregate noise scale only when callers request persistence diagnostics.
    lod_found = (
        isinstance(lod_nm, (int, float))
        and math.isfinite(float(lod_nm))
        and float(lod_nm) > 0
        and math.isfinite(ser_at_lod)
        and ser_at_lod <= target_ser
    )
    if lod_found:
        # A dedicated LoD-point pass records receiver-noise decomposition.
        cfg_lod = deepcopy(cfg_base)
        cfg_lod['pipeline']['distance_um'] = dist_um
        Ts_lod = calculate_dynamic_symbol_period(dist_um, cfg_lod)

        min_win = _enforce_min_window(cfg_lod, Ts_lod)

        cfg_lod['pipeline']['symbol_period_s'] = Ts_lod
        cfg_lod['pipeline']['time_window_s'] = max(cfg_lod['pipeline'].get('time_window_s', 0.0), min_win)
        cfg_lod.setdefault('detection', {})
        cfg_lod['detection']['decision_window_s'] = min_win

        if distance_freeze_payload:
            cfg_lod['pipeline']['_frozen_noise'] = deepcopy(distance_freeze_payload)
            cfg_lod['_prefer_distance_freeze'] = True
        else:
            cfg_lod['pipeline'].pop('_frozen_noise', None)
            cfg_lod.pop('_prefer_distance_freeze', None)

        cfg_lod['pipeline']['Nm_per_symbol'] = int(round(float(lod_nm)))

        # Noise decomposition uses calibration at the accepted operating point.
        clear_seed_failure()
        noise_seeds = list(seeds[:5])  # Limited seeds for efficiency
        noise_results = 0
        th_lod: Dict[str, Union[float, List[float], str]] = {}
        try:
            with reporting_calibration_failure("LoD noise decomposition", cfg_lod):
                th_lod = calibrate_thresholds_cached(cfg_lod, calibration_seeds_for_evaluation(seeds[:5], 4))
            _apply_thresholds_into_cfg(cfg_lod, th_lod)
        except Exception as exc:
            noise_seeds = []
            _step_without_result("noise_decomposition", "the noise fields", exc)
        
        def _as_float(val: Any) -> float:
            try:
                return float(val)
            except (TypeError, ValueError):
                return float('nan')

        cfg_lod['pipeline']['_collect_noise_components'] = True

        sigma_start = time.perf_counter()
        sigma_values: List[float] = []
        sigma_values_measured: List[float] = []
        sigma_thermal_values: List[float] = []
        sigma_thermal_measured: List[float] = []
        sigma_flicker_values: List[float] = []
        sigma_flicker_measured: List[float] = []
        sigma_drift_values: List[float] = []
        sigma_drift_measured: List[float] = []
        thermal_fraction_values: List[float] = []
        thermal_fraction_measured: List[float] = []
        i_dc_values: List[float] = []
        v_g_bias_values: List[float] = []
        gm_values: List[float] = []
        c_tot_values: List[float] = []
        rho_numeric_values: Dict[str, List[float]] = {key: [] for key in RHO_NUMERIC_FIELDS}
        rho_string_values: Dict[str, List[str]] = {key: [] for key in RHO_STRING_FIELDS}
        rho_bool_values: Dict[str, List[bool]] = {key: [] for key in RHO_BOOL_FIELDS}
        for seed in noise_seeds:
            result = _run_cached_phase_seed(
                cfg_lod,
                "lod_sigma",
                lod_nm,
                seed,
                th_lod,
                list(seeds[:5]),
                min_sequence_length=int(cfg_lod["pipeline"].get("sequence_length", 0)),
                debug=debug_calibration,
            )
            if result is None:
                continue
            actual_progress += 1
            noise_results += 1
            result_dict = cast(Dict[str, Any], result)

            sigma_meas = _as_float(result_dict.get('noise_sigma_I_diff_measured'))
            if math.isfinite(sigma_meas):
                sigma_values_measured.append(sigma_meas)
                sigma_values.append(sigma_meas)
            else:
                sigma_val = _as_float(result_dict.get('noise_sigma_I_diff'))
                if math.isfinite(sigma_val):
                    sigma_values.append(sigma_val)

            sigma_thermal_meas = _as_float(result_dict.get('noise_sigma_thermal_measured'))
            if math.isfinite(sigma_thermal_meas):
                sigma_thermal_measured.append(sigma_thermal_meas)
                sigma_thermal_values.append(sigma_thermal_meas)
            else:
                sigma_thermal_val = _as_float(result_dict.get('noise_sigma_thermal'))
                if math.isfinite(sigma_thermal_val):
                    sigma_thermal_values.append(sigma_thermal_val)

            sigma_flicker_meas = _as_float(result_dict.get('noise_sigma_flicker_measured'))
            if math.isfinite(sigma_flicker_meas):
                sigma_flicker_measured.append(sigma_flicker_meas)
                sigma_flicker_values.append(sigma_flicker_meas)
            else:
                sigma_flicker_val = _as_float(result_dict.get('noise_sigma_flicker'))
                if math.isfinite(sigma_flicker_val):
                    sigma_flicker_values.append(sigma_flicker_val)

            sigma_drift_meas = _as_float(result_dict.get('noise_sigma_drift_measured'))
            if math.isfinite(sigma_drift_meas):
                sigma_drift_measured.append(sigma_drift_meas)
                sigma_drift_values.append(sigma_drift_meas)
            else:
                sigma_drift_val = _as_float(result_dict.get('noise_sigma_drift'))
                if math.isfinite(sigma_drift_val):
                    sigma_drift_values.append(sigma_drift_val)

            thermal_frac_meas = _as_float(result_dict.get('noise_thermal_fraction_measured'))
            if math.isfinite(thermal_frac_meas):
                thermal_fraction_measured.append(thermal_frac_meas)
                thermal_fraction_values.append(thermal_frac_meas)
            else:
                thermal_frac_val = _as_float(result_dict.get('noise_thermal_fraction'))
                if math.isfinite(thermal_frac_val):
                    thermal_fraction_values.append(thermal_frac_val)

            if 'I_dc_used_A' in result_dict:
                i_dc_values.append(result_dict['I_dc_used_A'])
            if 'V_g_bias_V_used' in result_dict:
                v_g_bias_values.append(result_dict['V_g_bias_V_used'])
            if 'gm_S' in result_dict:
                gm_values.append(result_dict['gm_S'])
            if 'C_tot_F' in result_dict:
                c_tot_values.append(result_dict['C_tot_F'])

            for key in RHO_NUMERIC_FIELDS:
                val = _as_float(result_dict.get(key))
                if math.isfinite(val):
                    rho_numeric_values[key].append(val)
            for key in RHO_STRING_FIELDS:
                val = result_dict.get(key)
                if val is not None:
                    text = str(val)
                    if text:
                        rho_string_values[key].append(text)
            for key in RHO_BOOL_FIELDS:
                val = result_dict.get(key)
                if isinstance(val, bool):
                    rho_bool_values[key].append(val)
                elif isinstance(val, (int, float)) and math.isfinite(float(val)):
                    rho_bool_values[key].append(bool(val))
            # Progress callback for completed noise sigma seed
            _emit_progress(progress_cb)
        
        sigma_time = time.perf_counter() - sigma_start
        if noise_seeds and noise_results == 0:
            _step_without_result("noise_decomposition", "the noise fields")

        cfg_lod['pipeline'].pop('_collect_noise_components', None)

        def _finite_list_median(values):
            arr = np.asarray(values, dtype=float)
            finite = arr[np.isfinite(arr)]
            return float(np.median(finite)) if finite.size else float('nan')

        lod_sigma_median = _finite_list_median(sigma_values)
        lod_sigma_measured = _finite_list_median(sigma_values_measured)
        lod_sigma_thermal = _finite_list_median(sigma_thermal_values)
        lod_sigma_thermal_measured = _finite_list_median(sigma_thermal_measured)
        lod_sigma_flicker = _finite_list_median(sigma_flicker_values)
        lod_sigma_flicker_measured = _finite_list_median(sigma_flicker_measured)
        lod_sigma_drift = _finite_list_median(sigma_drift_values)
        lod_sigma_drift_measured = _finite_list_median(sigma_drift_measured)
        lod_thermal_fraction = _finite_list_median(thermal_fraction_values)
        lod_thermal_fraction_measured = _finite_list_median(thermal_fraction_measured)
        lod_I_dc = _finite_list_median(i_dc_values)
        lod_V_g_bias = _finite_list_median(v_g_bias_values)
        lod_gm = _finite_list_median(gm_values)
        lod_c_tot = _finite_list_median(c_tot_values)
        lod_rho_audit = rho_audit_defaults()
        for key, values in rho_numeric_values.items():
            lod_rho_audit[key] = _finite_list_median(values)
        if not math.isfinite(float(lod_rho_audit["rho_between_channels_after_ctrl_measured"])):
            lod_rho_audit["rho_between_channels_after_ctrl_measured"] = lod_rho_audit["rho_cc_measured"]
        if not math.isfinite(float(lod_rho_audit["rho_cc_measured"])):
            lod_rho_audit["rho_cc_measured"] = lod_rho_audit["rho_between_channels_after_ctrl_measured"]
        if not math.isfinite(float(lod_rho_audit["rho_cc"])):
            lod_rho_audit["rho_cc"] = lod_rho_audit["rho_cc_used"]
        for key, values in rho_string_values.items():
            lod_rho_audit[key] = values[0] if values else ""
        for key, values in rho_bool_values.items():
            lod_rho_audit[key] = any(values)
    else:
        lod_sigma_median = float('nan')
        lod_sigma_measured = float('nan')
        lod_sigma_thermal = float('nan')
        lod_sigma_thermal_measured = float('nan')
        lod_sigma_flicker = float('nan')
        lod_sigma_flicker_measured = float('nan')
        lod_sigma_drift = float('nan')
        lod_sigma_drift_measured = float('nan')
        lod_thermal_fraction = float('nan')
        lod_thermal_fraction_measured = float('nan')
        lod_I_dc = float('nan')
        lod_V_g_bias = float('nan')
        lod_gm = float('nan')
        lod_c_tot = float('nan')
        lod_rho_audit = rho_audit_defaults()

    search_total = float(search_metrics.get("total_s", float(search_metrics.get("calibration_s", 0.0))
                                           + float(search_metrics.get("simulation_s", 0.0))
                                           + float(search_metrics.get("overhead_s", 0.0))))

    lod_trace.append({
        "phase": "timing_summary",
        "distance_um": float(dist_um),
        "search_wall_s": float(search_wall),
        "search_calibration_s": float(search_metrics.get("calibration_s", 0.0)),
        "search_simulation_s": float(search_metrics.get("simulation_s", 0.0)),
        "search_downstep_s": float(search_metrics.get("downstep_s", 0.0)),
        "search_overhead_s": float(search_metrics.get("overhead_s", 0.0)),
        "search_total_s": float(search_total),
        "search_iterations": int(search_metrics.get("iterations", 0)),
        "search_seeds": int(search_metrics.get("seeds_simulated", 0)),
        "validation_s": float(validation_time),
        "sigma_s": float(sigma_time),
    })

    # Only a validated passing point may become reusable completed state.
    try:
        if lod_found:
            state_config_hash = search_metrics.get("config_hash") if isinstance(search_metrics, dict) else None
            current_state = _lod_state_load(cfg['pipeline']['modulation'], float(dist_um),
                                            bool(cfg['pipeline'].get('use_control_channel', True)), cache_tag) or {}
            current_state.update({
                "done": True,
                "nm_min": int(lod_nm),
                "nm_max": int(lod_nm),
                "lod_nm": int(lod_nm),
                "ser_at_lod": float(ser_at_lod),
                "target_ser": float(target_ser),
                "timestamp": time.time(),
            })
            if qualification_enabled:
                current_state["lod_qualification"] = dict(qualification_audit)
            if state_config_hash:
                current_state["config_hash"] = state_config_hash
            _lod_state_save(cfg['pipeline']['modulation'], float(dist_um),
                            bool(cfg['pipeline'].get('use_control_channel', True)), current_state, cache_tag)
    except Exception:
        pass
    
    # If LoD was not found, remove stale state so the next --resume starts clean.
    # Keep explicit ceiling-exhausted markers: those are valid negative results
    # for the current ceiling and config hash, not stale partial search state.
    try:
        preserve_partial_reasons = {"cancelled", "interrupted", "lod_search_failed"}
        if (
            not lod_found
            and skipped_reason != "nm_ceiling_exhausted"
            and skipped_reason not in preserve_partial_reasons
        ):
            p = _lod_state_path(
                cfg['pipeline']['modulation'],
                float(dist_um),
                bool(cfg['pipeline'].get('use_control_channel', True)),
                cache_tag,
            )
            if p.exists():
                p.unlink()
    except Exception:
        pass
    
    if (math.isnan(lod_nm) or lod_nm <= 0) and not validation_without_result:
        skipped_reason = skipped_reason or 'not_bracketed'
    if step_reasons:
        skipped_reason = ";".join(([str(skipped_reason)] if skipped_reason else []) + step_reasons)

    isi_overlap_ratio_final = estimate_isi_overlap_ratio(cfg)

    if LOD_DEBUG_ENABLED:
        _lod_debug_log({
            "phase": "lod_distance_result",
            "distance_um": float(dist_um),
            "lod_nm": float(lod_nm),
            "ser_at_lod": float(ser_at_lod),
            "skipped_reason": skipped_reason,
            "actual_progress": int(actual_progress),
        })

    return {
        'distance_um': dist_um,
        'lod_nm': lod_nm,
        'ser_at_lod': ser_at_lod,
        'lod_config_hash': str(search_metrics.get("config_hash", "")) if isinstance(search_metrics, dict) else "",
        'correlation_mode': corr_mode,
        'data_rate_bps': data_rate_bps,
        'data_rate_ci_low': data_rate_ci_low,
        'data_rate_ci_high': data_rate_ci_high,
        'symbol_period_s': cfg['pipeline']['symbol_period_s'],
        'isi_enabled': bool(cfg['pipeline'].get('enable_isi', False)),
        'isi_memory_symbols': int(cfg['pipeline'].get('isi_memory_symbols', 0)) if cfg['pipeline'].get('enable_isi', False) else 0,
        'decision_window_s': float(cfg.get('detection', {}).get(
            'decision_window_s', cfg['pipeline']['symbol_period_s'])),
        'isi_overlap_ratio': isi_overlap_ratio_final,
        'use_ctrl': bool(cfg['pipeline'].get('use_control_channel', True)),
        'mode': cfg['pipeline']['modulation'],
        'noise_sigma_I_diff': lod_sigma_median,
        'noise_sigma_thermal': lod_sigma_thermal,
        'noise_sigma_flicker': lod_sigma_flicker,
        'noise_sigma_drift': lod_sigma_drift,
        'noise_thermal_fraction': lod_thermal_fraction,
        'noise_sigma_I_diff_measured': lod_sigma_measured,
        'noise_sigma_thermal_measured': lod_sigma_thermal_measured,
        'noise_sigma_flicker_measured': lod_sigma_flicker_measured,
        'noise_sigma_drift_measured': lod_sigma_drift_measured,
        'noise_thermal_fraction_measured': lod_thermal_fraction_measured,
        'noise_sigma_I_diff_is_measured': bool(math.isfinite(lod_sigma_measured)),
        'noise_sigma_thermal_is_measured': bool(math.isfinite(lod_sigma_thermal_measured)),
        'noise_sigma_flicker_is_measured': bool(math.isfinite(lod_sigma_flicker_measured)),
        'noise_sigma_drift_is_measured': bool(math.isfinite(lod_sigma_drift_measured)),
        'noise_thermal_fraction_is_measured': bool(math.isfinite(lod_thermal_fraction_measured)),
        'I_dc_used_A': float(lod_I_dc),
        'V_g_bias_V_used': float(lod_V_g_bias),
        'gm_S': float(lod_gm),
        'C_tot_F': float(lod_c_tot),
        **lod_rho_audit,
        **qualification_audit,
        'actual_progress': int(actual_progress),
        'skipped_reason': skipped_reason,
        'error': "; ".join(step_errors),
        'lod_trace': lod_trace,
        'lod_time_search_wall_s': float(search_wall),
        'lod_time_calibration_s': float(search_metrics.get('calibration_s', 0.0)),
        'lod_time_simulation_s': float(search_metrics.get('simulation_s', 0.0)),
        'lod_time_downstep_s': float(search_metrics.get('downstep_s', 0.0)),
        'lod_time_overhead_s': float(search_metrics.get('overhead_s', 0.0)),
        'lod_time_total_s': float(search_total),
        'lod_time_validation_s': float(validation_time),
        'lod_time_sigma_s': float(sigma_time),
        'lod_time_search_iterations': int(search_metrics.get('iterations', 0)),
        'lod_seeds_simulated': int(search_metrics.get('seeds_simulated', 0)),
        'lod_found': bool(lod_found),
        'best_seen_ser': float(ser_at_lod),
        'lod_nm_ceiling': int(cfg['pipeline'].get('lod_nm_max', cfg.get('lod_max_nm', 1000000))),
        'lod_nm_search': float(lod_nm_search),
    }

