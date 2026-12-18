"""Execute generic parameter sweeps through a backend-independent service API.

Preparation, per-seed execution, and completion accounting are separate contracts.
Stage-specific services can add parameters while retaining consistent cache hashes,
resume behavior, cancellation, and progress reporting.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import os
import threading
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Union, cast

import numpy as np
from concurrent.futures import TimeoutError, as_completed

from analysis.common.config_validation import reject_engine_warmup_symbols
from analysis.services.calibration import (
    CALIBRATION_SEED_SCHEME,
    calibration_seeds_for_evaluation,
    reporting_calibration_failure,
    should_apply_threshold_key,
)


@dataclass
class SweepPreparation:
    """Shared sweep precomputation used by generic parameter sweeps."""

    values_to_run: List[Union[float, int]]
    completed_values: set[str]
    thresholds_map: Dict[Union[float, int], Dict[str, Union[float, List[float], str]]]
    freeze_snapshot: Optional[Dict[str, Any]]
    effective_cache_tag: Optional[str]
    desired_ctrl: bool
    resume_hashes: Dict[str, str]
    use_ctrl_by_value: Dict[str, bool]


@dataclass
class SweepValueExecution:
    """Per-value seed execution outcome for a generic sweep.

    ``failed_seeds`` counts the seeds that returned no result and ``last_error``
    holds the error of the last of them, so that a caller can name it;
    ``budget_refused_seeds`` counts those the engine refused for a sample budget.
    """

    results: List[Dict[str, Any]]
    inline_done: int
    cancelled: bool = False
    failed_seeds: int = 0
    last_error: str = ""
    budget_refused_seeds: int = 0


# Error of the last seed that failed in this thread (worker processes run one seed at a time).
_SEED_FAILURE = threading.local()

# Key of the record that run_param_seed_combo returns for a failed seed when asked to.
SEED_FAILURE_KEY = "__seed_failed"


def _record_seed_failure(seed: Any, exc: BaseException) -> None:
    _SEED_FAILURE.message = f"seed {seed}: {type(exc).__name__}: {exc}"


def is_sample_budget_refusal(message: str) -> bool:
    """True for the engine's refusal of a record that exceeds one of its sample budgets."""
    return "sampling budget exceeded" in str(message).lower()


def clear_seed_failure() -> None:
    """Forget the error recorded for the last failed seed of this thread."""
    _SEED_FAILURE.message = ""


def last_seed_failure() -> str:
    """Return the error of the last failed seed of this thread, or an empty string."""
    return str(getattr(_SEED_FAILURE, "message", "") or "")


def _integer_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    if isinstance(value, int):
        return int(value)
    text = str(value).strip().replace("_", "")
    if not text:
        raise ValueError(f"{name} must be an integer.")
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{name} must be an integer.")
    return int(number)


def _positive_integer_count(value: Any, name: str) -> int:
    count = _integer_count(value, name)
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return count


def _nonnegative_integer_count(value: Any, name: str) -> int:
    count = _integer_count(value, name)
    if count < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return count


def _resolve_backend_ref(backend: Any) -> Any:
    """Resolve string backend references inside worker processes."""
    if isinstance(backend, str):
        return importlib.import_module(backend)
    return backend


def _backend_submit_ref(backend: Any) -> Any:
    """Return a process-safe backend reference for pool submissions."""
    module_name = getattr(backend, "__name__", None)
    if isinstance(module_name, str) and module_name:
        return module_name
    return backend


# Entries of the threshold metadata block that apply_thresholds_into_cfg reads
# into the run configuration; the rest of the block (time stamp, provenance) is
# not an input of the simulation.
_RESUME_HASH_THRESHOLD_META_KEYS = ("decision_window_used", "decision_window_s")


def _is_nan_value(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _threshold_resume_identity(thresholds: Any) -> Any:
    """Return the threshold entries that reach the simulation, for resume hashes.

    The metadata block is left out except for the decision window it carries,
    and so are calibration diagnostics and measured correlations without a
    value (NaN), which the engine ignores. The threshold values stay in.
    """
    if not isinstance(thresholds, dict):
        return thresholds
    identity: Dict[Any, Any] = {}
    for key, value in thresholds.items():
        if not should_apply_threshold_key(key):
            continue
        if isinstance(key, str) and key.endswith("_measured") and _is_nan_value(value):
            continue
        identity[key] = value
    meta = thresholds.get("__meta__")
    if isinstance(meta, dict):
        for key in _RESUME_HASH_THRESHOLD_META_KEYS:
            if key in meta:
                identity[f"__meta__.{key}"] = meta[key]
    return identity


def _freeze_snapshot_resume_identity(freeze_snapshot: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the frozen calibration snapshot without its volatile entries, for resume hashes.

    The baseline id is left out: it is a digest of the entries that stay in,
    and leaving it out keeps resume hashes written by earlier versions, whose
    baseline id also covered the time stamp of the thresholds.
    """
    if not isinstance(freeze_snapshot, dict):
        return {}
    identity = {key: value for key, value in freeze_snapshot.items() if key != "baseline_id"}
    if "thresholds" in identity:
        identity["thresholds"] = _threshold_resume_identity(identity["thresholds"])
    return identity


def _sweep_resume_hash(
    backend: Any,
    cfg: Dict[str, Any],
    sweep_param: str,
    value: Union[float, int],
    seeds: Sequence[int],
    effective_cache_tag: Optional[str],
    thresholds_override: Optional[Dict[str, Union[float, List[float], str]]] = None,
    freeze_snapshot: Optional[Dict[str, Any]] = None,
) -> str:
    """Stable fingerprint for generic sweep CSV rows and seed caches."""
    cfg_hash = deepcopy(cfg)
    for volatile_key in (
        "_resume_active",
        "_last_lod_validation_seeds",
        "_last_lod_validation_symbols",
        "_last_lod_validation_errors",
        "_lod_seed_cache_hash",
    ):
        cfg_hash.pop(volatile_key, None)
    try:
        backend._apply_sweep_param(cfg_hash, sweep_param, value)
    except Exception:
        section, field = str(sweep_param).split(".", 1) if "." in str(sweep_param) else ("pipeline", str(sweep_param))
        cfg_hash.setdefault(section, {})[field] = value

    json_safe = getattr(backend, "_json_safe", lambda payload: payload)
    noise_token_fn = getattr(backend, "_noise_cache_token", None)
    transport_token_fn = getattr(backend, "_transport_cache_token", None)
    try:
        noise_token = str(noise_token_fn(cfg_hash)) if callable(noise_token_fn) else ""
    except Exception:
        noise_token = ""
    try:
        transport_token = str(transport_token_fn(cfg_hash)) if callable(transport_token_fn) else ""
    except Exception:
        transport_token = ""
    payload = {
        "resume_hash_schema": "sweep_resume_v3_runtime_thresholds",
        "cfg": json_safe(cfg_hash),
        "sweep_param": str(sweep_param),
        "value": float(value) if isinstance(value, (int, float)) else str(value),
        "seeds": [int(seed) for seed in seeds],
        "cache_tag": str(effective_cache_tag or ""),
        "thresholds_override": json_safe(_threshold_resume_identity(thresholds_override or {})),
        "freeze_snapshot": json_safe(_freeze_snapshot_resume_identity(freeze_snapshot)),
        "transport_model_version": str(getattr(backend, "TRANSPORT_MODEL_VERSION", "")),
        "electrical_noise_model_version": str(getattr(backend, "ELECTRICAL_NOISE_MODEL_VERSION", "")),
        "rng_stream_schema_version": str(getattr(backend, "RNG_STREAM_SCHEMA_VERSION", "")),
        "transport_cache_token": transport_token,
        "noise_cache_token": noise_token,
    }
    try:
        blob = json.dumps(payload, sort_keys=True, default=str)
    except Exception:
        blob = json.dumps(str(payload), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _cached_sweep_hash_matches(cached: Dict[str, Any], expected_hash: Optional[str]) -> bool:
    if not expected_hash:
        return True
    cached_hash = cached.get("__sweep_resume_hash")
    if cached_hash is None:
        return False
    return str(cached_hash) == str(expected_hash)


def run_single_instance(
    backend: Any,
    config: Dict[str, Any],
    seed: int,
    attach_isi_meta: bool = True,
) -> Optional[Dict[str, Any]]:
    """Run a single sequence; returns None on failure."""
    reject_engine_warmup_symbols(config)
    try:
        cfg_run = deepcopy(config)
        cfg_run["pipeline"]["random_seed"] = int(seed)
        mode = cfg_run["pipeline"]["modulation"]

        rho_seed = backend._measure_rho_for_seed(cfg_run, mode)
        override_rho = bool(cfg_run["pipeline"].get("override_rho_signal_ctrl_with_measured", False))
        if override_rho and np.isfinite(rho_seed):
            cfg_run.setdefault("noise", {})["rho_signal_ctrl"] = float(np.clip(rho_seed, -1.0, 1.0))

        _, _, available_gb = backend.check_memory_usage()
        if available_gb < 2.0:
            gc.collect()
        result = backend.run_sequence(cfg_run)
        if not isinstance(result, dict):
            return None

        noise_cfg = cfg_run.get("noise", {})
        use_ctrl = bool(cfg_run["pipeline"].get("use_control_channel", True))
        rho_pre_cfg = noise_cfg.get("rho_corr", noise_cfg.get("rho_correlated", float("nan")))
        rho_post_cfg = noise_cfg.get("rho_between_channels_after_ctrl", float("nan"))
        try:
            result["rho_pre_cfg"] = float(rho_pre_cfg)
        except Exception:
            result["rho_pre_cfg"] = float("nan")
        try:
            result["rho_post_cfg"] = float(rho_post_cfg)
        except Exception:
            result["rho_post_cfg"] = float("nan")

        rho_signal_used = result.get("rho_signal_ctrl", float("nan"))
        if isinstance(rho_signal_used, (int, float)) and math.isfinite(float(rho_signal_used)):
            result["rho_signal_ctrl_used"] = float(rho_signal_used)
        else:
            result["rho_signal_ctrl_used"] = float("nan")
        result["rho_signal_ctrl_measured"] = float(rho_seed) if math.isfinite(rho_seed) else float("nan")

        if mode in ("CSK", "Hybrid"):
            rho_pre_used = result.get("rho_pre_ctrl", float("nan"))
            rho_post_used = result.get("rho_post_ctrl", float("nan"))
            try:
                rho_pre_used_f = float(rho_pre_used)
            except Exception:
                rho_pre_used_f = float("nan")
            try:
                rho_post_used_f = float(rho_post_used)
            except Exception:
                rho_post_used_f = float("nan")
            rho_cc_used = rho_post_used_f if use_ctrl else rho_pre_used_f
            result["rho_cc_used"] = rho_cc_used if math.isfinite(rho_cc_used) else float("nan")
            rho_cc_measured = result.get("noise_rho_measured", result.get("rho_cc_measured", float("nan")))
            try:
                rho_cc_measured_f = float(rho_cc_measured)
            except Exception:
                rho_cc_measured_f = float("nan")
            result["rho_cc_measured"] = rho_cc_measured_f if math.isfinite(rho_cc_measured_f) else float("nan")
            result["rho_cc_reason"] = "ctrl_on_post" if use_ctrl else "ctrl_off_pre"
        else:
            result["rho_cc_used"] = float("nan")
            result["rho_cc_measured"] = float("nan")
            result["rho_cc_reason"] = ""

        if attach_isi_meta:
            result["isi_enabled"] = bool(cfg_run["pipeline"].get("enable_isi", False))
            result["symbol_period_s"] = float(cfg_run["pipeline"].get("symbol_period_s", np.nan))
            result["decision_window_s"] = float(
                cfg_run["detection"].get("decision_window_s", result["symbol_period_s"])
            )
            isi_mem_val = cfg_run["pipeline"].get("isi_memory_symbols", None)
            if result["isi_enabled"]:
                isi_mem_num = (
                    float(_nonnegative_integer_count(isi_mem_val, "pipeline.isi_memory_symbols"))
                    if isi_mem_val is not None
                    else float("nan")
                )
                if not (math.isfinite(isi_mem_num) and isi_mem_num > 0):
                    try:
                        dist_um = float(cfg_run["pipeline"].get("distance_um", float("nan")))
                        ts = float(result["symbol_period_s"])
                        win = float(result["decision_window_s"])
                        if math.isfinite(dist_um) and math.isfinite(ts) and math.isfinite(win) and ts > 0 and win > 0:
                            cap = _positive_integer_count(
                                cfg_run["pipeline"].get("isi_memory_cap_symbols", 60),
                                "pipeline.isi_memory_cap_symbols",
                            )
                            eps = float(cfg_run.get("analysis", {}).get("isi_tail_eps", 1e-3))
                            cap_eff = cap if cap > 0 else 60
                            isi_calc = backend.compute_isi_memory_symbols(
                                cfg_run, dist_um, ts, win, eps=eps, max_symbols=cap_eff
                            )
                            if cap_eff > 0:
                                isi_calc = min(isi_calc, cap_eff)
                            isi_memory = _positive_integer_count(
                                isi_calc,
                                "pipeline.isi_memory_symbols",
                            )
                            isi_mem_num = float(isi_memory)
                            cfg_run["pipeline"]["isi_memory_symbols"] = isi_memory
                    except ValueError:
                        raise
                    except Exception:
                        isi_mem_num = float("nan")
                result["isi_memory_symbols"] = (
                    _positive_integer_count(isi_mem_num, "pipeline.isi_memory_symbols")
                    if math.isfinite(isi_mem_num) and isi_mem_num > 0 else 0
                )
            else:
                result["isi_memory_symbols"] = 0
            result["isi_overlap_ratio"] = backend.estimate_isi_overlap_ratio(cfg_run)

        gc.collect()
        return result
    except MemoryError as exc:
        print(f"❌ Memory error with seed {seed}")
        _record_seed_failure(seed, exc)
        return None
    except Exception as exc:
        print(f"❌ Simulation failed with seed {seed}: {exc}")
        _record_seed_failure(seed, exc)
        return None


def apply_sweep_param(
    backend: Any,
    cfg_obj: Dict[str, Any],
    param_name: str,
    param_value: Union[float, int],
) -> None:
    """
    Apply a sweep parameter value while keeping Ts, decision window, and ISI memory consistent.
    """
    if "." in param_name:
        keys = param_name.split(".")
        target = cfg_obj
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = param_value
    else:
        cfg_obj[param_name] = param_value

    detection = cfg_obj.setdefault("detection", {})

    if param_name == "pipeline.distance_um":
        ts = backend.calculate_dynamic_symbol_period(float(param_value), cfg_obj)
        min_win = backend._enforce_min_window(cfg_obj, ts)
        cfg_obj["pipeline"]["symbol_period_s"] = ts
        cfg_obj["pipeline"]["time_window_s"] = max(cfg_obj["pipeline"].get("time_window_s", 0.0), min_win)
        detection["decision_window_s"] = min_win
        if cfg_obj["pipeline"].get("enable_isi", False):
            cap = _positive_integer_count(
                cfg_obj["pipeline"].get("isi_memory_cap_symbols", 60),
                "pipeline.isi_memory_cap_symbols",
            )
            eps = float(cfg_obj.get("analysis", {}).get("isi_tail_eps", 1e-3))
            cap_eff = cap if cap > 0 else 60
            isi_memory = backend.compute_isi_memory_symbols(
                cfg_obj, float(param_value), ts, min_win, eps=eps, max_symbols=cap_eff
            )
            cfg_obj["pipeline"]["isi_memory_symbols"] = min(isi_memory, cap_eff) if cap_eff > 0 else isi_memory
    elif param_name == "pipeline.guard_factor":
        dist = float(cfg_obj["pipeline"]["distance_um"])
        guard_val = max(float(param_value), -0.95)
        cfg_obj["pipeline"]["guard_factor"] = guard_val
        ts = backend.calculate_dynamic_symbol_period(dist, cfg_obj)
        min_win = backend._enforce_min_window(cfg_obj, ts)
        cfg_obj["pipeline"]["symbol_period_s"] = ts
        cfg_obj["pipeline"]["time_window_s"] = max(cfg_obj["pipeline"].get("time_window_s", 0.0), min_win)
        detection["decision_window_s"] = min_win
        if cfg_obj["pipeline"].get("enable_isi", False):
            cap = _positive_integer_count(
                cfg_obj["pipeline"].get("isi_memory_cap_symbols", 60),
                "pipeline.isi_memory_cap_symbols",
            )
            eps = float(cfg_obj.get("analysis", {}).get("isi_tail_eps", 1e-3))
            cap_eff = cap if cap > 0 else 60
            isi_memory = backend.compute_isi_memory_symbols(
                cfg_obj, dist, ts, min_win, eps=eps, max_symbols=cap_eff
            )
            cfg_obj["pipeline"]["isi_memory_symbols"] = min(isi_memory, cap_eff) if cap_eff > 0 else isi_memory
    elif param_name == "pipeline.Nm_per_symbol":
        ts = float(
            cfg_obj["pipeline"].get(
                "symbol_period_s",
                backend.calculate_dynamic_symbol_period(float(cfg_obj["pipeline"].get("distance_um", 50.0)), cfg_obj),
            )
        )
        min_win = backend._enforce_min_window(cfg_obj, ts)
        cfg_obj["pipeline"]["time_window_s"] = max(cfg_obj["pipeline"].get("time_window_s", 0.0), min_win)
        detection["decision_window_s"] = min_win
    elif param_name in ["oect.gm_S", "oect.C_tot_F"]:
        ts = float(
            cfg_obj["pipeline"].get(
                "symbol_period_s",
                backend.calculate_dynamic_symbol_period(float(cfg_obj["pipeline"].get("distance_um", 50.0)), cfg_obj),
            )
        )
        min_win = backend._enforce_min_window(cfg_obj, ts)
        cfg_obj["pipeline"]["symbol_period_s"] = ts
        cfg_obj["pipeline"]["time_window_s"] = max(cfg_obj["pipeline"].get("time_window_s", 0.0), min_win)
        detection["decision_window_s"] = min_win


def resolve_sweep_folder(sweep_param: str) -> str:
    """Map a sweep parameter to the canonical seed-cache folder label."""
    if "Nm_per_symbol" in sweep_param:
        return "ser_vs_nm"
    if "distance_um" in sweep_param:
        return "lod_vs_distance"
    if "guard_factor" in sweep_param:
        return "isi_tradeoff"
    return "custom_sweep"


def _worker_label(
    *,
    mode_name: str,
    use_ctrl: bool,
    sweep_name: str,
    sweep_param: str,
    value: Union[float, int],
    seed: int,
) -> str:
    ctrl_label = "CTRL on" if use_ctrl else "CTRL off"
    param_label = str(sweep_param).split(".")[-1]
    if param_label == "distance_um":
        value_label = f"d={float(value):.0f} um"
    elif param_label in {"Nm_per_symbol", "pipeline_Nm_per_symbol"}:
        value_label = f"Nm={float(value):.0f}"
    elif param_label == "guard_factor":
        value_label = f"g={float(value):.2f}"
    else:
        value_label = f"{param_label}={value}"
    return f"{mode_name} | {ctrl_label} | {sweep_name} | {value_label} | seed {int(seed)}"


def run_param_seed_combo(
    backend: Any,
    cfg_base: Dict[str, Any],
    param_name: str,
    param_value: Union[float, int],
    seed: int,
    *,
    debug_calibration: bool = False,
    thresholds_override: Optional[Dict[str, Union[float, List[float], str]]] = None,
    sweep_name: str = "ser_vs_nm",
    cache_tag: Optional[str] = None,
    recalibrate: bool = False,
    freeze_snapshot: Optional[Dict[str, Any]] = None,
    resume_hash: Optional[str] = None,
    report_failure: bool = False,
) -> Optional[Dict[str, Any]]:
    """Worker for a single parameter/seed combination within a generic sweep.

    A failed seed returns None, or with ``report_failure`` a record that carries
    ``SEED_FAILURE_KEY`` and the error, so that the caller can report it.
    """
    clear_seed_failure()
    result = _run_param_seed_combo(
        backend,
        cfg_base,
        param_name,
        param_value,
        seed,
        debug_calibration=debug_calibration,
        thresholds_override=thresholds_override,
        sweep_name=sweep_name,
        cache_tag=cache_tag,
        recalibrate=recalibrate,
        freeze_snapshot=freeze_snapshot,
        resume_hash=resume_hash,
    )
    if result is None and report_failure:
        return {
            SEED_FAILURE_KEY: True,
            "__seed": int(seed),
            "error": last_seed_failure() or f"seed {seed}: no result returned",
        }
    return result


def _run_param_seed_combo(
    backend: Any,
    cfg_base: Dict[str, Any],
    param_name: str,
    param_value: Union[float, int],
    seed: int,
    *,
    debug_calibration: bool,
    thresholds_override: Optional[Dict[str, Union[float, List[float], str]]],
    sweep_name: str,
    cache_tag: Optional[str],
    recalibrate: bool,
    freeze_snapshot: Optional[Dict[str, Any]],
    resume_hash: Optional[str],
) -> Optional[Dict[str, Any]]:
    try:
        backend = _resolve_backend_ref(backend)
        cfg_run = deepcopy(cfg_base)
        cfg_run["disable_progress"] = True
        cfg_run["verbose"] = False
        pipeline = cfg_run.setdefault("pipeline", {})
        force_analytic_noise = bool(cfg_run.get("_force_analytic_noise", False))

        preexisting_freeze = pipeline.get("_frozen_noise")
        have_distance_freeze = isinstance(preexisting_freeze, dict) and bool(preexisting_freeze)
        prefer_distance_freeze = bool(cfg_run.get("_prefer_distance_freeze", False))

        backend._apply_sweep_param(cfg_run, param_name, param_value)

        payload: Optional[Dict[str, Any]] = None
        if not force_analytic_noise:
            noise_freeze_map = cfg_run.get("_noise_freeze_map")
            if isinstance(noise_freeze_map, dict):
                param_noise_map = noise_freeze_map.get(param_name) or {}
                candidate = param_noise_map.get(backend._value_key(param_value))
                if isinstance(candidate, dict) and candidate:
                    payload = candidate

        if freeze_snapshot:
            thresholds_freeze = freeze_snapshot.get("thresholds", {})
            if thresholds_override:
                merged = dict(thresholds_freeze)
                merged.update(thresholds_override)
                thresholds_override = merged
            else:
                thresholds_override = dict(thresholds_freeze)
            freeze_noise = bool(freeze_snapshot.get("freeze_noise", True))
            freeze_payload = freeze_snapshot.get("noise", {})
            pipeline["_freeze_calibration_active"] = True
            pipeline["_freeze_baseline_id"] = freeze_snapshot.get("baseline_id", "")
            if not freeze_noise and isinstance(thresholds_override, dict):
                thresholds_override = {
                    key: val
                    for key, val in thresholds_override.items()
                    if not (isinstance(key, str) and key.startswith("noise."))
                }
            if freeze_noise:
                if not force_analytic_noise and isinstance(freeze_payload, dict) and freeze_payload:
                    pipeline["_frozen_noise"] = freeze_payload
                    payload = None
                else:
                    pipeline.pop("_frozen_noise", None)
            else:
                pipeline.pop("_frozen_noise", None)

        if force_analytic_noise:
            payload = None
            pipeline.pop("_frozen_noise", None)
        elif param_name == "pipeline.Nm_per_symbol" and prefer_distance_freeze and have_distance_freeze:
            pass
        else:
            if isinstance(payload, dict) and payload:
                keep_window = param_name != "pipeline.distance_um"
                sanitized_payload = backend._cached_sanitized_freeze_payload(
                    cfg_base,
                    param_name,
                    param_value,
                    payload,
                    keep_window=keep_window,
                )
                if sanitized_payload:
                    pipeline["_frozen_noise"] = sanitized_payload
                else:
                    pipeline.pop("_frozen_noise", None)
            else:
                if not isinstance(pipeline.get("_frozen_noise"), dict) or not pipeline.get("_frozen_noise"):
                    pipeline.pop("_frozen_noise", None)

        expect_frozen_noise = isinstance(cfg_run["pipeline"].get("_frozen_noise"), dict) and bool(
            cfg_run["pipeline"].get("_frozen_noise")
        )

        if thresholds_override is not None:
            backend._apply_thresholds_into_cfg(cfg_run, thresholds_override)
        elif cfg_run["pipeline"]["modulation"] in ["MoSK", "CSK", "Hybrid"] and param_name in [
            "pipeline.Nm_per_symbol",
            "pipeline.distance_um",
            "pipeline.guard_factor",
            "oect.gm_S",
            "oect.C_tot_F",
        ]:
            cal_seeds = list(range(10))
            with reporting_calibration_failure(f"sweep {sweep_name} seed {seed}", cfg_run):
                thresholds = backend.calibrate_thresholds_cached(cfg_run, cal_seeds, recalibrate)
            backend._apply_thresholds_into_cfg(cfg_run, thresholds)
            if debug_calibration and cfg_run["pipeline"]["modulation"] == "CSK":
                target_ch = cfg_run["pipeline"].get("csk_target_channel", "DA").lower()
                key = f"csk_thresholds_{target_ch}"
                if key in cfg_run["pipeline"]:
                    print(f"[DEBUG] CSK Thresholds @ {param_value}: {cfg_run['pipeline'][key]}")

        if expect_frozen_noise and not isinstance(cfg_run["pipeline"].get("_frozen_noise"), dict):
            backend._warn_synthetic_noise(
                f"no measured noise payload for {param_name}={param_value}; falling back to analytic sigmas."
            )

        result = backend.run_single_instance(cfg_run, seed, attach_isi_meta=True)
        if result is not None:
            try:
                result["__seed"] = int(seed)
            except Exception:
                pass
            lod_cache_hash = cfg_run.get("_lod_seed_cache_hash")
            if lod_cache_hash is not None:
                result["__lod_seed_cache_hash"] = str(lod_cache_hash)
            if resume_hash is not None:
                result["__sweep_resume_hash"] = str(resume_hash)
            if freeze_snapshot:
                result["calibration_frozen"] = True
                result["calibration_baseline_id"] = freeze_snapshot.get("baseline_id", "")
            mode = cfg_base["pipeline"]["modulation"]
            eff_use_ctrl = bool(
                (thresholds_override or {}).get("use_control_channel", cfg_run["pipeline"].get("use_control_channel", True))
            )
            result_safe = cast(Dict[str, Any], backend._json_safe(result))
            backend.write_seed_cache(mode, sweep_name, param_value, seed, result_safe, eff_use_ctrl, cache_tag)
        return result
    except Exception as exc:
        print(f"Error in param_seed_combo: {exc}")
        _record_seed_failure(seed, exc)
        return None


def prepare_sweep_execution(
    backend: Any,
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    sweep_param: str,
    sweep_values: Sequence[Union[float, int]],
    persist_csv,
    resume: bool,
    cache_tag: Optional[str],
    recalibrate: bool,
) -> SweepPreparation:
    """Prepare resume state, cache tags, and threshold maps for a parameter sweep."""
    if resume:
        cfg["_resume_active"] = True

    if persist_csv is not None:
        backend.flush_staged_rows(persist_csv)

    values_to_run = list(sweep_values)
    key = "pipeline_Nm_per_symbol" if sweep_param == "pipeline.Nm_per_symbol" else sweep_param
    desired_ctrl = bool(cfg["pipeline"].get("use_control_channel", True))
    corr_mode = backend._get_correlation_mode(cfg)
    effective_cache_tag = backend._compose_correlation_cache_tag(cache_tag, corr_mode)

    thresholds_map: Dict[Union[float, int], Dict[str, Union[float, List[float], str]]] = {}
    # Calibration keeps the IDs 0..9 unless an evaluation seed uses one of them;
    # then it fits on derived IDs that no evaluation seed uses.
    default_cal_seeds = calibration_seeds_for_evaluation(seeds, 10)
    cal_seeds: List[int] = []
    if cfg["pipeline"]["modulation"] in ["MoSK", "CSK", "Hybrid"] and sweep_param in [
        "pipeline.Nm_per_symbol",
        "pipeline.distance_um",
        "pipeline.guard_factor",
        "oect.gm_S",
        "oect.C_tot_F",
    ]:
        cal_seeds = list(default_cal_seeds)

    freeze_enabled = bool(cfg.get("analysis", {}).get("freeze_calibration", False))
    freeze_snapshot: Optional[Dict[str, Any]] = None
    if freeze_enabled and values_to_run:
        baseline_value = backend._get_param_value(cfg, sweep_param)
        snapshot_seeds = cal_seeds if cal_seeds else list(default_cal_seeds)
        freeze_snapshot = backend._build_freeze_snapshot(cfg, sweep_param, baseline_value, snapshot_seeds, recalibrate)
        if freeze_snapshot:
            for value in values_to_run:
                thresholds_map[value] = dict(freeze_snapshot.get("thresholds", {}))
        else:
            print(f"?? Freeze calibration requested but baseline snapshot unavailable for {sweep_param}; proceeding without freeze.")
            freeze_snapshot = None
            freeze_enabled = False

    if not freeze_enabled:
        for value in values_to_run:
            cfg_v = deepcopy(cfg)
            backend._apply_sweep_param(cfg_v, sweep_param, value)
            thresholds_map[value] = backend.calibrate_thresholds_cached(cfg_v, cal_seeds, recalibrate)

    # Results fitted on overlapping seed IDs by earlier versions are not reused.
    cfg_for_hash = cfg
    if default_cal_seeds != list(range(10)):
        cfg_for_hash = dict(cfg, _sweep_calibration_seed_scheme=CALIBRATION_SEED_SCHEME)
    resume_hashes = {
        backend._value_key(value): _sweep_resume_hash(
            backend,
            cfg_for_hash,
            sweep_param,
            value,
            seeds,
            effective_cache_tag,
            thresholds_map.get(value, {}),
            freeze_snapshot,
        )
        for value in sweep_values
    }
    use_ctrl_by_value = {
        backend._value_key(value): bool(thresholds_map.get(value, {}).get("use_control_channel", desired_ctrl))
        for value in sweep_values
    }

    completed_values: set[str] = set()
    if resume and persist_csv is not None and persist_csv.exists():
        completed_values = backend.load_completed_values(
            persist_csv,
            key,
            None,
            correlation_mode=corr_mode,
            resume_hash_by_value=resume_hashes,
        )
        values_to_run = [value for value in sweep_values if backend._value_key(value) not in completed_values]
        if completed_values:
            print(f"↩️  Resume: skipping {len(completed_values)} already-completed value(s) with matching sweep fingerprints")

    return SweepPreparation(
        values_to_run=values_to_run,
        completed_values=completed_values,
        thresholds_map=thresholds_map,
        freeze_snapshot=freeze_snapshot,
        effective_cache_tag=effective_cache_tag,
        desired_ctrl=desired_ctrl,
        resume_hashes=resume_hashes,
        use_ctrl_by_value=use_ctrl_by_value,
    )


def count_done_seed_jobs(
    backend: Any,
    *,
    sweep_values: Sequence[Union[float, int]],
    seeds: Sequence[int],
    completed_values: set[str],
    mode_name: str,
    sweep_folder: str,
    use_ctrl: bool,
    effective_cache_tag: Optional[str],
    resume_hashes: Optional[Dict[str, str]] = None,
    use_ctrl_by_value: Optional[Dict[str, bool]] = None,
) -> int:
    """Count already completed seed jobs for progress prefill."""
    done_jobs = 0
    for value in sweep_values:
        if backend._value_key(value) in completed_values:
            done_jobs += len(seeds)
        else:
            value_key = backend._value_key(value)
            expected_hash = (resume_hashes or {}).get(value_key)
            effective_use_ctrl = (use_ctrl_by_value or {}).get(value_key, use_ctrl)
            for seed in seeds:
                cached = backend.read_seed_cache(mode_name, sweep_folder, value, seed, effective_use_ctrl, effective_cache_tag)
                if cached is not None and _cached_sweep_hash_matches(cached, expected_hash):
                    done_jobs += 1
    return done_jobs


def _cancel_pending_futures(pending: set, *, reason: str) -> int:
    """Cancel queued futures and report already-running work left to pool shutdown."""
    running = 0
    for future in list(pending):
        try:
            if future.done():
                continue
            if not future.cancel() and not future.done():
                running += 1
        except Exception as exc:
            running += 1
            print(f"        ⚠️  {reason}: future cancellation raised {exc!r}")
    if running:
        print(
            f"        ⚠️  {reason}: {running} already-running future(s) could not be cancelled; "
            "bounded pool shutdown will clean them up"
        )
    pending.clear()
    return running


def execute_value_seed_jobs(
    backend: Any,
    *,
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    value: Union[float, int],
    sweep_param: str,
    sweep_name: str,
    resume: bool,
    debug_calibration: bool,
    recalibrate: bool,
    thresholds_override: Dict[str, Union[float, List[float], str]],
    freeze_snapshot: Optional[Dict[str, Any]],
    effective_cache_tag: Optional[str],
    sweep_folder: str,
    mode_name: str,
    pm: Any,
    job_bar: Any,
    inline_done: int,
    resume_hash: Optional[str] = None,
) -> SweepValueExecution:
    """Run or load the seed-level jobs for one sweep value with retry/timeout logic."""
    use_ctrl_for_value = bool(thresholds_override.get("use_control_channel", cfg["pipeline"].get("use_control_channel", True)))

    cached_results: List[Dict[str, Any]] = []
    seeds_to_run: List[int] = []
    if resume:
        for seed in seeds:
            cached = backend.read_seed_cache(mode_name, sweep_folder, value, seed, use_ctrl_for_value, effective_cache_tag)
            if cached is not None and _cached_sweep_hash_matches(cached, resume_hash):
                cached_results.append(cached)
            else:
                seeds_to_run.append(seed)
    else:
        seeds_to_run = list(seeds)

    results: List[Dict[str, Any]] = list(cached_results)
    failed_seeds = 0
    last_error = ""
    budget_refused_seeds = 0
    target_ci = float(cfg.get("_stage13_target_ci", 0.0))
    min_ci_seeds = int(cfg.get("_stage13_min_ci_seeds", 6))
    seq_len = int(cfg["pipeline"]["sequence_length"])

    def _current_halfwidth() -> float:
        n = len(results) * seq_len
        k = sum(int(record.get("errors", 0)) for record in results)
        return backend._wilson_halfwidth(k, n) if n > 0 else float("inf")

    if target_ci > 0.0 and len(results) >= min_ci_seeds and len(seeds_to_run) > 0:
        if _current_halfwidth() <= target_ci:
            print(f"        ✓ Pre-submission CI satisfied: halfwidth {_current_halfwidth():.6f} ≤ {target_ci}")
            seeds_to_run = []

    max_workers = getattr(backend.global_pool, "_max_workers", None) or os.cpu_count() or 4
    batch_size = max(1, min(len(seeds_to_run), max_workers))
    idx = 0
    pending: set = set()
    slot_count = max(1, getattr(backend.global_pool, "_max_workers", backend.CPU_COUNT or 4))
    free_slots = deque(range(slot_count))
    fut_slot: Dict[Any, int] = {}
    fut_seed: Dict[Any, int] = {}
    max_seed_timeouts = max(1, int(cfg.get("_seed_timeout_retry_budget", backend.DEFAULT_SEED_TIMEOUT_RETRIES)))
    max_seed_restarts = max(1, int(cfg.get("_seed_restart_limit", backend.DEFAULT_SEED_RESTART_LIMIT)))
    seed_timeout_counts: Dict[int, int] = defaultdict(int)
    seed_restart_counts: Dict[int, int] = defaultdict(int)
    timeout_s = int(cfg.get("_watchdog_secs", 600)) if sweep_param == "pipeline.distance_um" else int(
        cfg.get("_nonlod_watchdog_secs", cfg.get("_watchdog_secs", 600))
    )
    timeout_wait = timeout_s if timeout_s and timeout_s > 0 else None
    pool = backend.global_pool.get_pool()
    backend_submit_ref = _backend_submit_ref(backend)
    ctrl_label = "CTRL on" if bool(cfg["pipeline"].get("use_control_channel", True)) else "CTRL off"
    worker_scope = (mode_name, "ctrl_on" if use_ctrl_for_value else "ctrl_off")

    def _worker_display(slot: int) -> str:
        return f"{mode_name} | {ctrl_label} | Worker {slot:02d}"

    def _worker_update(slot: int, label: str) -> None:
        if pm and hasattr(pm, "worker_update"):
            pm.worker_update(
                slot,
                label,
                worker_key=("worker", *worker_scope, int(slot)),
                worker_display=_worker_display(int(slot)),
            )

    def _drain_pending_futures() -> List[int]:
        stalled: List[int] = []
        for stale_future in list(pending):
            pending.remove(stale_future)
            seed_s = fut_seed.pop(stale_future, None)
            slot_s = fut_slot.pop(stale_future, -1)
            if slot_s >= 0:
                _worker_update(slot_s, "idle")
            if seed_s is not None:
                stalled.append(seed_s)
        return sorted(stalled)

    while (idx < len(seeds_to_run) or pending) and not backend.CANCEL.is_set():
        while idx < len(seeds_to_run) and len(pending) < batch_size and not backend.CANCEL.is_set():
            seed = seeds_to_run[idx]
            current_value_label = _worker_label(
                mode_name=mode_name,
                use_ctrl=use_ctrl_for_value,
                sweep_name=sweep_name,
                sweep_param=sweep_param,
                value=value,
                seed=seed,
            )
            future = pool.submit(
                run_param_seed_combo,
                backend_submit_ref,
                cfg,
                sweep_param,
                value,
                seed,
                debug_calibration=debug_calibration,
                thresholds_override=thresholds_override,
                sweep_name=sweep_folder,
                cache_tag=effective_cache_tag,
                recalibrate=recalibrate,
                freeze_snapshot=freeze_snapshot,
                resume_hash=resume_hash,
                report_failure=True,
            )
            pending.add(future)
            fut_seed[future] = seed
            if pm:
                slot = 0 if not free_slots else free_slots.popleft()
                fut_slot[future] = slot
                if hasattr(job_bar, "set_description"):
                    job_bar.set_description(f"{mode_name} | {ctrl_label} | {sweep_name} | {str(sweep_param).split('.')[-1]}={value}")
                _worker_update(slot, current_value_label)
            idx += 1

        if pending and not backend.CANCEL.is_set():
            try:
                done_future = next(as_completed(pending, timeout=timeout_wait))
                sid = fut_seed.pop(done_future, -1)
                pending.remove(done_future)
                try:
                    result = done_future.result(timeout=10)
                    if result is not None:
                        try:
                            result.setdefault("__seed", int(sid))
                        except Exception:
                            pass
                except Exception as exc:
                    print(f"        ??  Result extraction failed for {sweep_param}={value}: {exc}")
                    result = None
                    failed_seeds += 1
                    last_error = f"seed {sid}: {type(exc).__name__}: {exc}"
                if isinstance(result, dict) and result.get(SEED_FAILURE_KEY):
                    failed_seeds += 1
                    last_error = str(result.get("error", "")) or f"seed {sid}: no result returned"
                    if is_sample_budget_refusal(last_error):
                        budget_refused_seeds += 1
                    result = None
                if result is not None:
                    results.append(result)
                if pm:
                    slot = fut_slot.pop(done_future, -1)
                    if slot >= 0:
                        _worker_update(slot, "idle")
                        free_slots.append(slot)
                job_bar.update(1)
                inline_done += 1
            except TimeoutError:
                timeout_desc = f"{timeout_s}s" if timeout_wait is not None else "inf"
                print(f"        ??  Timeout ({timeout_desc}) for {sweep_param}={value}, {len(pending)} futures pending")
                if pending:
                    to_retry = min(pending, key=lambda future: fut_seed.get(future, 1 << 31))
                    seed_r = fut_seed.get(to_retry, seeds_to_run[0] if seeds_to_run else 12345)
                    print(
                        f"        ?? Timeout details: {sweep_param}={value}, seed={seed_r}, timeout={timeout_desc}, "
                        f"pending_count={len(pending)}, worker_count={getattr(backend.global_pool, '_max_workers', 'unknown')}"
                    )
                    if to_retry.cancel():
                        print(f"        ? Cancelled stale future for seed {seed_r}")
                        pending.remove(to_retry)
                        fut_seed.pop(to_retry, None)
                        slot = fut_slot.pop(to_retry, -1)
                        if slot >= 0:
                            _worker_update(slot, "idle")
                            free_slots.append(slot)
                        print(f"        ?? Retrying seed {seed_r} for {sweep_param}={value}")
                        retry_future = pool.submit(
                            run_param_seed_combo,
                            backend_submit_ref,
                            cfg,
                            sweep_param,
                            value,
                            seed_r,
                            debug_calibration=debug_calibration,
                            thresholds_override=thresholds_override,
                            sweep_name=sweep_folder,
                            cache_tag=effective_cache_tag,
                            recalibrate=recalibrate,
                            freeze_snapshot=freeze_snapshot,
                            resume_hash=resume_hash,
                            report_failure=True,
                        )
                        pending.add(retry_future)
                        fut_seed[retry_future] = seed_r
                    else:
                        print(f"        ??  Could not cancel running future for seed {seed_r}; waiting for completion without spawning a duplicate")
                        seed_timeout_counts[seed_r] += 1
                        used_budget = seed_timeout_counts[seed_r]
                        if used_budget >= max_seed_timeouts:
                            seed_restart_counts[seed_r] += 1
                            restart_attempt = seed_restart_counts[seed_r]
                            print(
                                f"        ??  Seed {seed_r} exceeded timeout budget ({used_budget}/{max_seed_timeouts}); "
                                f"restarting worker pool (attempt {restart_attempt}/{max_seed_restarts})"
                            )
                            stalled_seeds = _drain_pending_futures()
                            try:
                                backend.global_pool.force_kill()
                            except Exception as kill_err:
                                print(f"        ??  Worker termination raised {kill_err!r}; continuing with restart")
                            resolved_workers = getattr(backend.global_pool, "_max_workers", None)
                            new_max = resolved_workers or max_workers
                            pool = backend.global_pool.get_pool(max_workers=new_max)
                            max_workers = new_max
                            slot_count = max(1, getattr(backend.global_pool, "_max_workers", backend.CPU_COUNT or 4))
                            free_slots = deque(range(slot_count))
                            fut_seed.clear()
                            fut_slot.clear()
                            pending.clear()
                            seed_timeout_counts[seed_r] = 0
                            for stalled_seed in stalled_seeds:
                                if stalled_seed != seed_r:
                                    seed_timeout_counts.pop(stalled_seed, None)
                            if restart_attempt > max_seed_restarts:
                                raise RuntimeError(
                                    f"Seed {seed_r} for {sweep_param}={value} exceeded restart limit ({max_seed_restarts}); aborting sweep."
                                )
                            requeue: List[int] = []
                            seen: set[int] = set()
                            for stalled_seed in [seed_r] + stalled_seeds:
                                if stalled_seed is None or stalled_seed in seen:
                                    continue
                                seen.add(stalled_seed)
                                requeue.append(stalled_seed)
                            if requeue:
                                seeds_to_run[idx:idx] = requeue
                            remaining = len(seeds_to_run) - idx
                            batch_size = max(1, min(remaining if remaining > 0 else max_workers, max_workers))
                            continue
                        else:
                            print(f"        ??  Timeout budget used for seed {seed_r}: {used_budget}/{max_seed_timeouts}")
                continue

            if target_ci > 0.0 and len(results) >= min_ci_seeds:
                if _current_halfwidth() <= target_ci:
                    print(f"        ✓ Early stop: CI halfwidth {_current_halfwidth():.6f} ≤ {target_ci}")
                    remaining_not_submitted = len(seeds_to_run) - idx
                    still_pending = len(pending)
                    remaining = remaining_not_submitted + still_pending
                    if remaining > 0:
                        job_bar.update(remaining)
                        inline_done += remaining
                    _cancel_pending_futures(pending, reason="Early stop")
                    break

    if backend.CANCEL.is_set():
        backend.global_pool.cancel_pending()
        _cancel_pending_futures(pending, reason="Cancellation")
        return SweepValueExecution(
            results=results,
            inline_done=inline_done,
            cancelled=True,
            failed_seeds=failed_seeds,
            last_error=last_error,
            budget_refused_seeds=budget_refused_seeds,
        )

    if any("__seed" in record for record in results):
        by_seed: Dict[int, Dict[str, Any]] = {}
        for record in results:
            sid = int(record.get("__seed", -1))
            by_seed[sid] = record
        results = list(by_seed.values())

    return SweepValueExecution(
        results=results,
        inline_done=inline_done,
        cancelled=False,
        failed_seeds=failed_seeds,
        last_error=last_error,
        budget_refused_seeds=budget_refused_seeds,
    )
