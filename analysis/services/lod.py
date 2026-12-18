"""Bracket, predict, and persist limit-of-detection search state.

These helpers are independent of the Monte Carlo search engine. Alternative LoD
search strategies can therefore reuse analytic bounds, warm history, and trace
formats without inheriting one search implementation.
"""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.services.calibration import reporting_calibration_failure, warn_calibration_failure


def analytic_lod_bracket(
    backend: Any,
    cfg_base: Dict[str, Any],
    seeds: List[int],
    target_ser: float = 0.01,
    nm_ceiling: int = 1000000,
) -> Tuple[int, int]:
    """
    Gaussian SER approximation to bracket LoD.
    Returns (nm_min_guess, nm_max_guess) or (0, 0) if estimation fails.
    """
    try:
        mode = cfg_base["pipeline"]["modulation"]
        if mode not in ["MoSK", "CSK"]:
            return (0, 0)

        def _Q(x: float) -> float:
            return 0.5 * math.erfc(x / math.sqrt(2.0))

        cal_cfg = deepcopy(cfg_base)
        cal_cfg["pipeline"]["sequence_length"] = 40
        cal_cfg["pipeline"]["enable_isi"] = False

        probes = [1000, 10000]
        estimates: List[Tuple[int, float]] = []

        for _ in range(3):
            estimates.clear()
            for nm_probe in probes:
                cfg_p = deepcopy(cal_cfg)
                cfg_p["pipeline"]["Nm_per_symbol"] = int(nm_probe)

                ts = float(
                    cfg_p["pipeline"].get(
                        "symbol_period_s",
                        backend.calculate_dynamic_symbol_period(float(cfg_p["pipeline"]["distance_um"]), cfg_p),
                    )
                )
                min_win = backend._enforce_min_window(cfg_p, ts)
                cfg_p.setdefault("detection", {})
                cfg_p["pipeline"]["time_window_s"] = max(cfg_p["pipeline"].get("time_window_s", 0.0), min_win)
                cfg_p["detection"]["decision_window_s"] = min_win

                with reporting_calibration_failure("analytic LoD bracket", cfg_p):
                    th = backend.calibrate_thresholds_cached(cfg_p, list(range(min(3, len(seeds)))))
                backend._apply_thresholds_into_cfg(cfg_p, th)

                if mode == "MoSK":
                    stats_0, stats_1 = [], []
                    for _seed in seeds[:3]:
                        r0 = backend.run_calibration_symbols(cfg_p, 0, mode="MoSK", num_symbols=20)
                        r1 = backend.run_calibration_symbols(cfg_p, 1, mode="MoSK", num_symbols=20)
                        if r0 and "q_values" in r0:
                            stats_0.extend(r0["q_values"])
                        if r1 and "q_values" in r1:
                            stats_1.extend(r1["q_values"])

                    if len(stats_0) >= 5 and len(stats_1) >= 5:
                        mu0, mu1 = float(np.mean(stats_0)), float(np.mean(stats_1))
                        s0, s1 = max(1e-15, float(np.std(stats_0))), max(1e-15, float(np.std(stats_1)))
                        threshold_raw = th.get("mosk_threshold", (mu0 + mu1) / 2.0)
                        if isinstance(threshold_raw, list):
                            threshold_val = float(threshold_raw[0]) if threshold_raw else (mu0 + mu1) / 2.0
                        else:
                            threshold_val = float(threshold_raw)
                        ser_est = 0.5 * (_Q((threshold_val - mu0) / s0) + _Q((mu1 - threshold_val) / s1))
                        estimates.append((nm_probe, max(1e-8, min(1.0, ser_est))))

                elif mode == "CSK":
                    M = int(cfg_p["pipeline"].get("csk_levels", 4))
                    level_stats: List[List[float]] = [[] for _ in range(M)]
                    for _seed in seeds[:3]:
                        for level in range(M):
                            r = backend.run_calibration_symbols(cfg_p, level, mode="CSK", num_symbols=20)
                            if r and "q_values" in r:
                                level_stats[level].extend(r["q_values"])

                    means, stds = [], []
                    for level in range(M):
                        if len(level_stats[level]) < 5:
                            break
                        means.append(float(np.mean(level_stats[level])))
                        stds.append(max(1e-15, float(np.std(level_stats[level]))))
                    if len(means) == M:
                        target_ch = cfg_p["pipeline"].get("csk_target_channel", "DA").lower()
                        tau = th.get(f"csk_thresholds_{target_ch}", [])
                        tau = [float(x) for x in (tau if isinstance(tau, list) else [])]
                        if len(tau) == M - 1:
                            ser_sum = 0.0
                            for level in range(M):
                                if level > 0:
                                    ser_sum += 0.5 * math.erfc((tau[level - 1] - means[level]) / (stds[level] * math.sqrt(2)))
                                if level < M - 1:
                                    ser_sum += 0.5 * math.erfc((means[level] - tau[level]) / (stds[level] * math.sqrt(2)))
                            ser_est = ser_sum / M
                            estimates.append((nm_probe, max(1e-8, min(1.0, ser_est))))

            if len(estimates) == 2:
                ser1, ser2 = estimates[0][1], estimates[1][1]
                if ser1 > 10 * target_ser and ser2 > 10 * target_ser:
                    probes = [max(50, min(p * 3, nm_ceiling)) for p in probes]
                    if all(p >= nm_ceiling for p in probes):
                        print("    ⚠️ Analytic probes saturated at ceiling; aborting analytic bracket.")
                        break
                    print(f"    🔄 Analytic probes too high ({ser1:.1e}, {ser2:.1e} >> {target_ser:.1e}), expanding up: {probes}")
                    continue
                if ser1 < 0.1 * target_ser and ser2 < 0.1 * target_ser:
                    probes = [max(50, p // 3) for p in probes]
                    print(f"    🔄 Analytic probes too low ({ser1:.1e}, {ser2:.1e} << {target_ser:.1e}), expanding down: {probes}")
                    continue
                print(f"    ✓ Good analytic bracket found: {probes} -> SER [{ser1:.1e}, {ser2:.1e}]")
                break
            else:
                break

        if len(estimates) == 2 and estimates[0][1] != estimates[1][1]:
            nm1, ser1 = estimates[0]
            nm2, ser2 = estimates[1]
            lnm1, lnm2 = math.log(nm1), math.log(nm2)
            lser1, lser2 = math.log(ser1), math.log(ser2)
            lser_t = math.log(target_ser)
            alpha = max(0.0, min(1.0, (lser_t - lser1) / (lser2 - lser1)))
            lnm_t = lnm1 + alpha * (lnm2 - lnm1)
            nm_t = nm_ceiling if lnm_t > 25 else int(math.exp(lnm_t))
            nm_min_est = max(50, int(nm_t * 0.5))
            nm_max_est = min(nm_ceiling, int(nm_t * 1.5))
            print(f"    📊 Analytic interpolation: target SER {target_ser:.1e} → Nm ≈ {nm_t}, bracket [{nm_min_est}-{nm_max_est}]")
            return (nm_min_est, nm_max_est)

        print("    ⚠️  Analytic bracketing failed: insufficient data")
        return (0, 0)
    except Exception as exc:
        print(f"    ⚠️  Analytic bracketing failed: {exc}")
        return (0, 0)


def validate_and_fix_bracket(
    backend: Any,
    cfg_base: Dict[str, Any],
    nm_min: int,
    nm_max: int,
    nm_ceiling: int,
    target_ser: float,
    seeds: List[int],
    cache_tag: Optional[str] = None,
) -> Tuple[int, int, Optional[str]]:
    """
    Ensure the bracket satisfies SER(nm_min) > target >= SER(nm_max).
    If the configured search floor already meets the target, returns that
    collapsed floor candidate as the constrained-domain LoD.
    Returns (corrected_nm_min, corrected_nm_max, skip_reason_if_any).
    """
    try:
        nm_floor = int(cfg_base.get("pipeline", {}).get("lod_nm_min", nm_min))
    except Exception:
        nm_floor = int(nm_min)
    nm_ceiling = max(1, int(nm_ceiling))
    nm_floor = min(max(1, nm_floor), nm_ceiling)
    nm_min = max(nm_floor, int(nm_min))
    nm_max = min(nm_ceiling, max(nm_min, int(nm_max)))
    quick_seeds = seeds[: min(3, len(seeds))]
    dist_um = cfg_base.get("pipeline", {}).get("distance_um", float("nan"))
    cache_label = cache_tag or "none"
    print(
        f"    [bracket] Validate @ {dist_um}μm target={target_ser:g} ceiling={nm_ceiling} "
        f"cache_tag={cache_label} start=[{nm_min}-{nm_max}]",
        flush=True,
    )

    lod_debug_enabled = bool(getattr(backend, "LOD_DEBUG_ENABLED", False))
    read_seed_cache = getattr(backend, "read_seed_cache", None)
    lod_config_hash_fn = getattr(backend, "_lod_config_hash", None)

    def _debug_log(payload: Dict[str, Any]) -> None:
        if lod_debug_enabled and hasattr(backend, "_lod_debug_log"):
            backend._lod_debug_log(payload)

    def _maybe_float(val: Any) -> Optional[float]:
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _result_sequence_length(result: Dict[str, Any], default_len: int) -> int:
        try:
            seq_val = int(result.get("sequence_length", default_len))
        except Exception:
            seq_val = int(default_len)
        return max(0, seq_val)

    def _quick_ser(nm: int, sequence_length: int = 100) -> Tuple[float, int, int]:
        cfg_test = deepcopy(cfg_base)
        cfg_test["pipeline"]["Nm_per_symbol"] = nm
        cfg_test["pipeline"]["sequence_length"] = int(sequence_length)
        mode_name = str(cfg_test["pipeline"].get("modulation", "unknown"))
        use_ctrl = bool(cfg_test["pipeline"].get("use_control_channel", True))
        quick_hash: Optional[str] = None
        if callable(lod_config_hash_fn):
            cfg_hash = deepcopy(cfg_test)
            cfg_hash["_resume_phase"] = "bracket_validation"
            cfg_hash["_resume_phase_extra"] = {
                "nm": int(nm),
                "sequence_length": int(sequence_length),
            }
            try:
                quick_hash = str(lod_config_hash_fn(cfg_hash, float(target_ser), quick_seeds))
                cfg_test["_lod_seed_cache_hash"] = quick_hash
            except Exception:
                quick_hash = None

        mode = str(cfg_test["pipeline"].get("modulation", "MoSK")).upper()
        th_override: Dict[str, Any] = {}
        if mode in ("CSK", "HYBRID"):
            try:
                cfg_cal = deepcopy(cfg_test)
                th_override = backend.calibrate_thresholds_cached(cfg_cal, list(range(4)))
            except Exception as exc:
                # The seed runs below then calibrate at this Nm themselves.
                warn_calibration_failure("LoD bracket quick SER", cfg_cal, exc)
                th_override = {}

        debug_entry: Optional[Dict[str, Any]] = None
        if lod_debug_enabled:
            meta = th_override.get("__meta__") if isinstance(th_override, dict) else None
            debug_entry = {
                "phase": "lod_quick_ser_start",
                "distance_um": float(cfg_base["pipeline"].get("distance_um", float("nan"))),
                "nm": int(nm),
                "mode": mode,
                "sequence_length": int(cfg_test["pipeline"].get("sequence_length", 0)),
                "decision_window_s": float(cfg_test.get("detection", {}).get("decision_window_s", float("nan"))),
                "decision_window_policy": str(cfg_test.get("detection", {}).get("decision_window_policy", "unknown")),
                "threshold_meta": {
                    "decision_window_used": _maybe_float(meta.get("decision_window_used")),
                    "Ts": _maybe_float(meta.get("Ts")),
                    "lod_nm": _maybe_float(meta.get("Nm")),
                } if isinstance(meta, dict) else None,
                "quick_seeds": [int(s) for s in quick_seeds],
            }

        results = []
        seed_logs: List[Dict[str, Any]] = []
        for seed in quick_seeds:
            res = None
            if quick_hash and callable(read_seed_cache):
                try:
                    cached = read_seed_cache(
                        mode_name,
                        "bracket_validation",
                        nm,
                        int(seed),
                        use_ctrl,
                        cache_tag=cache_tag,
                    )
                except Exception:
                    cached = None
                if (
                    isinstance(cached, dict)
                    and str(cached.get("__lod_seed_cache_hash", "")) == quick_hash
                    and _result_sequence_length(cached, 0) >= int(sequence_length)
                ):
                    res = cached
            if res is None:
                res = backend.run_param_seed_combo(
                    cfg_test,
                    "pipeline.Nm_per_symbol",
                    nm,
                    seed,
                    sweep_name="bracket_validation",
                    cache_tag=cache_tag,
                    thresholds_override=th_override if th_override else None,
                )
            if res:
                results.append(res)
                if debug_entry is not None:
                    seed_logs.append(
                        {
                            "seed": int(seed),
                            "errors": int(res.get("errors", 0)),
                            "sequence_length": _result_sequence_length(res, int(cfg_test["pipeline"]["sequence_length"])),
                            "ser": float(res.get("ser", res.get("SER", float("nan")))),
                            "decision_window_s": float(res.get("decision_window_s", float("nan"))),
                            "symbol_period_s": float(res.get("symbol_period_s", float("nan"))),
                        }
                    )

        if not results:
            if debug_entry is not None:
                debug_entry.update(
                    {
                        "phase": "lod_quick_ser_result",
                        "result_ser": float("nan"),
                        "seed_results": seed_logs,
                        "status": "no_results",
                    }
                )
                _debug_log(debug_entry)
            return float("nan"), 0, 0

        seq_len_used = int(cfg_test["pipeline"]["sequence_length"])
        total_symbols = sum(_result_sequence_length(r, seq_len_used) for r in results)
        total_errors = sum(int(r.get("errors", 0)) for r in results)
        ser_val = total_errors / total_symbols if total_symbols > 0 else 1.0

        if debug_entry is not None:
            debug_entry.update(
                {
                    "phase": "lod_quick_ser_result",
                    "result_ser": float(ser_val),
                    "total_errors": int(total_errors),
                    "total_symbols": int(total_symbols),
                    "seed_results": seed_logs,
                    "status": "ok",
                }
            )
            _debug_log(debug_entry)

        return ser_val, int(total_errors), int(total_symbols)

    ser_min, _, n_min = _quick_ser(nm_min)
    _debug_log(
        {
            "phase": "lod_quick_ser_lower_bound",
            "distance_um": float(cfg_base["pipeline"].get("distance_um", float("nan"))),
            "nm": int(nm_min),
            "ser": float(ser_min),
            "target_ser": float(target_ser),
        }
    )
    if not math.isfinite(ser_min):
        print(
            f"    [bracket] validation_failed @ lower {nm_min}: no successful seed measurements",
            flush=True,
        )
        return nm_min, nm_max, "simulation_failed"
    if ser_min <= target_ser:
        upper_from_lower: Optional[int] = nm_min
        while nm_min > nm_floor and ser_min <= target_ser:
            upper_from_lower = nm_min
            nm_min = max(nm_floor, int(nm_min / 2))
            ser_min, _, n_min = _quick_ser(nm_min)
            if not math.isfinite(ser_min):
                print(
                    f"    [bracket] validation_failed @ lower {nm_min}: no successful seed measurements",
                    flush=True,
                )
                return nm_min, nm_max, "simulation_failed"
            print(f"    [bracket] Lower bound ↓ to {nm_min} (ser≈{ser_min:.3g})", flush=True)
        if ser_min <= target_ser:
            print(
                f"    [bracket] floor candidate @ {nm_min} already meets target "
                f"(ser≈{ser_min:.3g}, target={target_ser:g})",
                flush=True,
            )
            return nm_min, nm_min, None
        if upper_from_lower is not None:
            nm_max = min(nm_max, int(upper_from_lower))

    ser_max, _, n_max = _quick_ser(nm_max)
    _debug_log(
        {
            "phase": "lod_quick_ser_upper_bound",
            "distance_um": float(cfg_base["pipeline"].get("distance_um", float("nan"))),
            "nm": int(nm_max),
            "ser": float(ser_max),
            "target_ser": float(target_ser),
            "nm_ceiling": int(nm_ceiling),
        }
    )
    if not math.isfinite(ser_max):
        print(
            f"    [bracket] validation_failed @ upper {nm_max}: no successful seed measurements",
            flush=True,
        )
        return nm_min, nm_max, "simulation_failed"
    if ser_max > target_ser:
        while nm_max < nm_ceiling and ser_max > target_ser:
            nm_max = min(nm_ceiling, nm_max * 2)
            ser_max, _, n_max = _quick_ser(nm_max)
            if not math.isfinite(ser_max):
                print(
                    f"    [bracket] validation_failed @ upper {nm_max}: no successful seed measurements",
                    flush=True,
                )
                return nm_min, nm_max, "simulation_failed"
            print(f"    [bracket] Upper bound ↑ to {nm_max} (ser≈{ser_max:.3g})", flush=True)

        if nm_max >= nm_ceiling and ser_max > target_ser:
            _debug_log(
                {
                    "phase": "lod_quick_ser_ceiling",
                    "distance_um": float(cfg_base["pipeline"].get("distance_um", float("nan"))),
                    "nm_min": int(nm_min),
                    "nm_max": int(nm_max),
                    "ser_min": float(ser_min),
                    "ser_max": float(ser_max),
                    "target_ser": float(target_ser),
                }
            )
            print(f"    [bracket] nm_ceiling_exhausted @ {nm_max} (ser_max={ser_max:.3g}, target={target_ser:g})", flush=True)
            return nm_min, nm_max, "nm_ceiling_exhausted"

    confirm_symbols_min = int(cfg_base.get("_lod_bracket_confirm_symbols_min", 1000))
    confirm_seq_len = int(cfg_base.get("_lod_bracket_confirm_seq_len", 400))
    upper_near_target = ser_max <= target_ser
    upper_undersampled = n_max < confirm_symbols_min
    if upper_near_target and upper_undersampled and confirm_seq_len > 100:
        ser_confirm, _, n_confirm = _quick_ser(nm_max, sequence_length=confirm_seq_len)
        if not math.isfinite(ser_confirm):
            print(
                f"    [bracket] validation_failed @ upper {nm_max}: no successful confirmation measurements",
                flush=True,
            )
            return nm_min, nm_max, "simulation_failed"
        print(
            f"    [bracket] Upper bound confirmation @ {nm_max}: "
            f"ser≈{ser_confirm:.3g} over {n_confirm} symbols",
            flush=True,
        )
        ser_max = ser_confirm
        n_max = n_confirm
        if ser_max > target_ser:
            while nm_max < nm_ceiling and ser_max > target_ser:
                nm_max = min(nm_ceiling, nm_max * 2)
                ser_max, _, n_max = _quick_ser(nm_max, sequence_length=confirm_seq_len)
                if not math.isfinite(ser_max):
                    print(
                        f"    [bracket] validation_failed @ upper {nm_max}: no successful confirmation measurements",
                        flush=True,
                    )
                    return nm_min, nm_max, "simulation_failed"
                print(f"    [bracket] Upper bound ↑ to {nm_max} (ser≈{ser_max:.3g})", flush=True)
            if nm_max >= nm_ceiling and ser_max > target_ser:
                print(f"    [bracket] nm_ceiling_exhausted @ {nm_max} (ser_max={ser_max:.3g}, target={target_ser:g})", flush=True)
                return nm_min, nm_max, "nm_ceiling_exhausted"

    if ser_min <= target_ser or ser_max > target_ser:
        _debug_log(
            {
                "phase": "lod_quick_ser_bracket_failure",
                "distance_um": float(cfg_base["pipeline"].get("distance_um", float("nan"))),
                "nm_min": int(nm_min),
                "nm_max": int(nm_max),
                "ser_min": float(ser_min),
                "ser_max": float(ser_max),
                "target_ser": float(target_ser),
            }
        )
        print(f"    [bracket] validation_failed [{nm_min}-{nm_max}] ser_min={ser_min:.3g} ser_max={ser_max:.3g}", flush=True)
        return nm_min, nm_max, "bracket_validation_failed"

    print(f"    [bracket] valid [{nm_min}-{nm_max}] ser_min={ser_min:.3g} ser_max={ser_max:.3g}", flush=True)
    return nm_min, nm_max, None


def default_bracket_from_guess(guess_nm: float, distance_um: float, nm_min: int, nm_max: int) -> Tuple[int, int]:
    """Generate a conservative bracket around an Nm guess for the next LoD search."""
    if not math.isfinite(guess_nm) or guess_nm <= 0:
        return (nm_min, nm_max)
    if distance_um >= 175:
        lower_mult, upper_mult = 0.45, 1.85
    elif distance_um >= 125:
        lower_mult, upper_mult = 0.5, 1.7
    elif distance_um >= 75:
        lower_mult, upper_mult = 0.55, 1.55
    else:
        lower_mult, upper_mult = 0.6, 1.45
    lower = max(nm_min, max(50, int(guess_nm * lower_mult)))
    upper = min(nm_max, max(lower + 1, int(guess_nm * upper_mult)))
    return (lower, upper)


def predict_lod_from_history(
    distance_um: float,
    history_points: Sequence[Dict[str, Any]],
    target_ser: float,
    nm_min: int,
    nm_max: int,
) -> Tuple[Optional[float], Optional[Tuple[int, int]]]:
    """
    Fit a simple log-linear model using historical (distance, Nm, SER) samples.
    Returns (nm_guess, (nm_lower, nm_upper)) or (None, None).
    """
    candidates: List[Tuple[float, float, float, float]] = []
    for entry in history_points:
        try:
            d_val = float(entry.get("distance_um", float("nan")))
            nm_val = float(entry.get("nm", 0.0))
            ser_val = float(entry.get("ser", float("nan")))
            n_seen = float(entry.get("n_seen", entry.get("samples", 0.0)))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(d_val) and math.isfinite(nm_val) and math.isfinite(ser_val)):
            continue
        if d_val <= 0 or nm_val <= 0:
            continue
        if ser_val <= 0.0:
            ser_val = 1e-6
        if ser_val >= 0.6:
            continue
        candidates.append((d_val, nm_val, ser_val, max(n_seen, 1.0)))

    if len(candidates) < 3:
        return (None, None)

    X_rows: List[List[float]] = []
    y_vals: List[float] = []
    for d_val, nm_val, ser_val, n_seen in candidates:
        weight = math.sqrt(max(n_seen, 1.0))
        log_nm = math.log(nm_val)
        log_ser = math.log(max(ser_val, 1e-6))
        X_rows.append([weight, weight * log_nm, weight * d_val])
        y_vals.append(weight * log_ser)

    X = np.array(X_rows, dtype=float)
    y = np.array(y_vals, dtype=float)
    try:
        beta, residuals, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        return (None, None)

    if rank < 3:
        return (None, None)

    a, b, c = (float(beta[0]), float(beta[1]), float(beta[2]))
    if not math.isfinite(b) or abs(b) < 1e-4 or b >= 0:
        return (None, None)

    log_target = math.log(max(target_ser, 1e-6))
    log_nm = (log_target - a - c * distance_um) / b
    if not math.isfinite(log_nm):
        return (None, None)
    nm_guess = math.exp(log_nm)
    nm_guess = max(float(nm_min), min(float(nm_max), nm_guess))

    if residuals.size > 0 and len(candidates) > 3:
        dof = max(len(candidates) - 3, 1)
        sigma = math.sqrt(max(residuals[0] / dof, 1e-10))
    else:
        fitted = X @ beta
        residual_vec = y - fitted
        sigma = math.sqrt(max(float(np.mean(residual_vec ** 2)), 1e-10))

    delta_log_nm = sigma / max(abs(b), 1e-4)
    safety = max(delta_log_nm * 1.75, math.log(1.4))
    lower = int(max(nm_min, max(50.0, math.exp(log_nm - safety))))
    upper = int(min(nm_max, max(lower + 1, math.exp(log_nm + safety))))

    below = [nm for d, nm, ser, _ in candidates if d <= distance_um and ser <= target_ser * 1.5]
    above = [nm for d, nm, ser, _ in candidates if d >= distance_um and ser >= target_ser * 0.67]
    if below:
        lower = max(lower, int(0.75 * max(below)))
    if above:
        upper = min(upper, int(1.25 * min(above)))
        upper = max(upper, lower + 1)

    return (nm_guess, (lower, upper))


def extend_history_with_lod_rows(history: List[Dict[str, Any]], df: Optional[pd.DataFrame], target_ser: float = 0.01) -> None:
    """Populate history with (distance, Nm, SER) samples derived from existing LoD rows."""
    if df is None or df.empty:
        return
    for _, row in df.iterrows():
        try:
            dist = float(row.get("distance_um", float("nan")))
            nm_val = float(row.get("lod_nm", float("nan")))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(dist) and math.isfinite(nm_val)):
            continue
        if nm_val <= 0 or dist <= 0:
            continue
        ser_val = row.get("ser_at_lod", target_ser)
        try:
            ser_val_f = float(ser_val)
        except (TypeError, ValueError):
            ser_val_f = target_ser
        if not math.isfinite(ser_val_f) or ser_val_f <= 0:
            ser_val_f = target_ser
        samples = row.get("symbols_evaluated")
        try:
            n_seen = float(samples) if samples is not None else 0.0
        except (TypeError, ValueError):
            n_seen = 0.0
        history.append(
            {
                "distance_um": dist,
                "nm": nm_val,
                "ser": max(ser_val_f, 1e-6),
                "n_seen": max(n_seen, 1.0),
                "source": "lod_csv",
            }
        )


def normalize_lod_trace_entries(
    distance_um: float,
    entries: Sequence[Dict[str, Any]],
    default_target: float = 0.01,
) -> List[Dict[str, Any]]:
    """Normalize raw LoD trace entries into a consistent persistence schema."""
    normalized: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            nm_val = float(entry.get("nm", float("nan")))
            ser_val = float(entry.get("ser", float("nan")))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(nm_val) and math.isfinite(ser_val)):
            continue
        if nm_val <= 0:
            continue
        try:
            n_seen = float(entry.get("n_seen", entry.get("samples", 0.0)))
        except (TypeError, ValueError):
            n_seen = 0.0
        try:
            k_err = float(entry.get("k_err", 0.0))
        except (TypeError, ValueError):
            k_err = 0.0
        timestamp = entry.get("timestamp", time.time())
        try:
            timestamp_f = float(timestamp)
        except (TypeError, ValueError):
            timestamp_f = time.time()
        normalized.append(
            {
                "distance_um": float(distance_um),
                "nm": nm_val,
                "ser": max(ser_val, 1e-6),
                "n_seen": max(n_seen, 0.0),
                "k_err": max(k_err, 0.0),
                "phase": str(entry.get("phase", "unknown")),
                "status": str(entry.get("status", "")),
                "timestamp": timestamp_f,
                "target_ser": float(entry.get("target_ser", default_target)),
            }
        )
    return normalized


def lod_history_cache_path(project_root: Path, mode: str, use_ctrl: bool, suffix: str = "") -> Path:
    """Return the per-mode LoD trace cache path."""
    ctrl_seg = "wctrl" if use_ctrl else "noctrl"
    base = project_root / "results" / "cache" / mode.lower() / "lod_history"
    base.mkdir(parents=True, exist_ok=True)
    suffix_clean = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in suffix)
    return base / f"lod_trace_{ctrl_seg}{suffix_clean}.jsonl"


def load_lod_history_cache(project_root: Path, mode: str, use_ctrl: bool, suffix: str = "") -> List[Dict[str, Any]]:
    """Load cached LoD trace entries for a mode/CTRL branch."""
    path = lod_history_cache_path(project_root, mode, use_ctrl, suffix)
    if not path.exists():
        return []
    points: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    points.append({str(key): value for key, value in obj.items()})
    except Exception:
        return []
    return points


def append_lod_history_cache(
    project_root: Path,
    mode: str,
    use_ctrl: bool,
    suffix: str,
    entries: Sequence[Dict[str, Any]],
    json_safe_fn: Optional[Callable[[Any], Any]] = None,
) -> None:
    """Append normalized LoD trace entries to the per-mode cache."""
    if not entries:
        return
    path = lod_history_cache_path(project_root, mode, use_ctrl, suffix)
    try:
        with path.open("a", encoding="utf-8") as fh:
            for entry in entries:
                payload = json_safe_fn(entry) if json_safe_fn is not None else entry
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        return
