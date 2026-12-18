"""Evaluate guard-time and intersymbol-interference trade-offs.

The service consumes generic backend primitives and produces stage-ready result
tables. Transport-model version filtering prevents incompatible cached rows from
being merged when channel physics changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analysis.services import stage_results
from analysis.services.calibration import (
    CALIBRATION_SEED_SCHEME,
    calibration_seeds_for_evaluation,
    warn_calibration_failure,
)
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import RNG_STREAM_SCHEMA_VERSION


def _filter_current_transport_rows(df: pd.DataFrame) -> pd.DataFrame:
    return stage_results.filter_dataframe_by_transport_model(df)


def run_guard_frontier(
    backend: Any,
    cfg_base: Dict[str, Any],
    seeds: List[int],
    mode: str,
    data_dir,
    suffix: str,
    df_lod: Optional[pd.DataFrame],
    distances: List[float],
    guard_values: List[float],
    args,
    pm: Optional[Any] = None,
    mode_key: Optional[Any] = None,
) -> None:
    """Compute distance-wise guard frontiers under optional SER constraints."""

    _stage_csv_paths = backend._stage_csv_paths
    _ensure_ablation_branch = backend._ensure_ablation_branch
    _dedupe_guard_dataframe = backend._dedupe_guard_dataframe
    _dedupe_guard_frontier_dataframe = backend._dedupe_guard_frontier_dataframe
    _calculate_guard_sampling_load = backend._calculate_guard_sampling_load
    calculate_dynamic_symbol_period = backend.calculate_dynamic_symbol_period
    _enforce_min_window = backend._enforce_min_window
    run_sweep = backend.run_sweep
    _atomic_write_csv = backend._atomic_write_csv
    _merge_branch_csv = backend._merge_branch_csv
    _load_stage_csv = backend._load_stage_csv
    _coerce_float = backend._coerce_float
    if not guard_values:
        return

    resume_flag = bool(getattr(args, 'resume', False))
    ablation_parallel = bool(getattr(args, "ablation_parallel", False))

    mode_lower = mode.lower()
    if mode_lower == "mosk":
        bits_per_symbol = 1.0
    elif mode_lower == "csk":
        levels = int(cfg_base['pipeline'].get('csk_levels', 4))
        bits_per_symbol = math.log2(max(levels, 2))
    else:
        bits_per_symbol = 2.0

    guard_ser_target = getattr(args, "guard_ser_target", None)
    if guard_ser_target is None:
        guard_ser_target = cfg_base.get("analysis", {}).get("guard_ser_target", None)
    if guard_ser_target is None:
        guard_ser_target = getattr(args, "ser_target", 0.01)
    if guard_ser_target is not None:
        try:
            guard_ser_target = float(guard_ser_target)
        except (TypeError, ValueError):
            guard_ser_target = None
    if guard_ser_target is not None and not (0.0 < guard_ser_target < 1.0):
        guard_ser_target = None

    df_lod_ref = df_lod if df_lod is not None else pd.DataFrame()
    combined_candidates: List[float] = []
    if distances:
        combined_candidates.extend(float(d) for d in distances)
    if not df_lod_ref.empty and 'distance_um' in df_lod_ref.columns:
        dist_vals = pd.to_numeric(df_lod_ref['distance_um'], errors='coerce').dropna()
        if not dist_vals.empty:
            combined_candidates.extend(float(v) for v in dist_vals.tolist())

    def _dedupe_preserve(vals: List[float]) -> List[float]:
        seen: set = set()
        ordered: List[float] = []
        for v in vals:
            key = round(float(v), 6)
            if key in seen:
                continue
            seen.add(key)
            ordered.append(float(v))
        return ordered

    distance_candidates = _dedupe_preserve(combined_candidates)
    if not distance_candidates:
        distance_candidates = [float(cfg_base['pipeline'].get('distance_um', 50.0))]

    guard_values_sorted = [round(float(g), 4) for g in guard_values]
    analysis_cfg = cfg_base.get('analysis', {})
    guard_max_ts = float(cfg_base.get('_guard_max_ts', 0.0))
    guard_seed_cap = analysis_cfg.get('stage4_frontier_seed_count', analysis_cfg.get('guard_frontier_seed_count', 6))
    try:
        guard_seed_cap = int(guard_seed_cap)
    except (TypeError, ValueError):
        guard_seed_cap = 6
    guard_seed_cap = max(int(guard_seed_cap), 0)
    guard_seed_count = min(len(seeds), guard_seed_cap) if len(seeds) > 0 else 0
    if guard_seed_count == 0:
        return
    guard_seeds = seeds[:guard_seed_count]

    ctrl_states = [False, True]
    frames_all: List[pd.DataFrame] = []
    nm_lookup_all: Dict[Tuple[float, bool], float] = {}
    tradeoff_csv = tradeoff_branch = tradeoff_other = Path()
    frontier_csv = frontier_branch = frontier_other = Path()

    existing_tradeoff = pd.DataFrame()
    existing_frontier = pd.DataFrame()

    for use_ctrl in ctrl_states:
        tradeoff_csv, tradeoff_branch, tradeoff_other = _stage_csv_paths(
            "guard", data_dir, mode, suffix, use_ctrl
        )
        frontier_csv, frontier_branch, frontier_other = _stage_csv_paths(
            "guard_frontier", data_dir, mode, suffix, use_ctrl
        )
        existing_tradeoff = _ensure_ablation_branch(
            "guard",
            tradeoff_csv,
            tradeoff_branch,
            use_ctrl,
            resume_flag,
            _dedupe_guard_dataframe,
        )
        existing_frontier = _ensure_ablation_branch(
            "guard_frontier",
            frontier_csv,
            frontier_branch,
            use_ctrl,
            resume_flag,
            _dedupe_guard_frontier_dataframe,
        )
        if existing_tradeoff is None:
            existing_tradeoff = pd.DataFrame()
        if existing_frontier is None:
            existing_frontier = pd.DataFrame()

        distance_task = None
        if pm:
            try:
                pm.set_status(mode=mode, sweep='Guard Frontier')
            except Exception:
                pass
            try:
                distance_task = pm.task(
                    total=len(distance_candidates),
                    description=f"{mode} Guard frontier ({'CTRL' if use_ctrl else 'NoCtrl'})",
                    parent=mode_key if mode_key is not None else None,
                    kind='stage'
                )
            except Exception:
                distance_task = None

        def _nm_for_distance(distance: float) -> float:
            if df_lod_ref.empty or 'lod_nm' not in df_lod_ref.columns:
                return float(cfg_base['pipeline'].get('Nm_per_symbol', 1e4))
            df_match = df_lod_ref.copy()
            if 'use_ctrl' in df_match.columns:
                df_match = df_match[df_match['use_ctrl'] == use_ctrl]
            if df_match.empty:
                return float(cfg_base['pipeline'].get('Nm_per_symbol', 1e4))
            df_match = df_match.assign(__dist=pd.to_numeric(df_match['distance_um'], errors='coerce'))
            df_match = df_match.dropna(subset=['__dist'])
            if df_match.empty:
                return float(cfg_base['pipeline'].get('Nm_per_symbol', 1e4))
            dist_arr = df_match['__dist'].to_numpy(dtype=float)
            idx = int(np.argmin(np.abs(dist_arr - float(distance))))
            nm_candidate = float(pd.to_numeric(df_match.iloc[idx]['lod_nm'], errors='coerce'))
            if math.isfinite(nm_candidate) and nm_candidate > 0:
                return nm_candidate
            return float(cfg_base['pipeline'].get('Nm_per_symbol', 1e4))

        frames_local: List[pd.DataFrame] = []

        for dist in distance_candidates:
            dist_float = float(dist)
            nm_target = _nm_for_distance(dist_float)
            nm_lookup_all[(dist_float, use_ctrl)] = nm_target

            existing_for_dist = existing_tradeoff.copy()
            if not existing_for_dist.empty:
                existing_for_dist['distance_um'] = pd.to_numeric(existing_for_dist['distance_um'], errors='coerce')
                existing_for_dist = existing_for_dist.dropna(subset=['distance_um'])
                existing_for_dist = existing_for_dist[np.isclose(existing_for_dist['distance_um'], dist_float, atol=1e-6)]
                if 'use_ctrl' in existing_for_dist.columns:
                    existing_for_dist = existing_for_dist[existing_for_dist['use_ctrl'] == use_ctrl]
                else:
                    existing_for_dist = pd.DataFrame()
            else:
                existing_for_dist = pd.DataFrame()

            if not resume_flag:
                run_values = guard_values_sorted
            else:
                done_values = {
                    round(float(v), 4)
                    for v in pd.to_numeric(
                        existing_for_dist.get('guard_factor', existing_for_dist.get('pipeline.guard_factor', pd.Series(dtype=float))),
                        errors='coerce',
                    ).dropna()
                }
                run_values = [g for g in guard_values_sorted if round(g, 4) not in done_values]

            df_guard_new = pd.DataFrame()
            guard_pairs: List[Tuple[float, float]] = []
            for g in run_values:
                cfg_probe = deepcopy(cfg_base)
                cfg_probe['pipeline']['distance_um'] = dist_float
                cfg_probe['pipeline']['guard_factor'] = g
                ts_est = calculate_dynamic_symbol_period(dist_float, cfg_probe)
                guard_pairs.append((g, ts_est))

            filtered_pairs = guard_pairs
            if guard_max_ts > 0.0:
                filtered_pairs = [(g, ts) for g, ts in guard_pairs if ts <= guard_max_ts]
                skipped_ts = [(g, ts) for g, ts in guard_pairs if ts > guard_max_ts]
                if skipped_ts:
                    preview = ', '.join(f"g={g:.1f}(Ts={ts:.1f}s)" for g, ts in skipped_ts[:5])
                    more = '...' if len(skipped_ts) > 5 else ''
                    print(f"??  Guard frontier: skipping guard factors {preview}{more} at {dist_float:.0f}um (Ts limit {guard_max_ts:.1f}s).")
            else:
                warn_values = [(g, ts) for g, ts in guard_pairs if ts > 900.0]
                if warn_values:
                    warn_g, warn_ts = warn_values[0]
                    print(f"??  Guard frontier: guard {warn_g:.1f} at {dist_float:.0f}um yields Ts={warn_ts:.1f}s; consider --guard-max-ts to cap runtime.")

            allowed_pairs, skipped_samples, samples_cap = _calculate_guard_sampling_load(cfg_base, filtered_pairs)
            if skipped_samples and samples_cap > 0:
                preview = ', '.join(
                    f"g={g:.1f}(Ts={ts:.1f}s, ~{total/1e6:.1f}M samples)"
                    for g, ts, total in skipped_samples[:5]
                )
                more = '...' if len(skipped_samples) > 5 else ''
                cap_desc = f"{samples_cap/1e6:.1f}M"
                print(f"??  Guard frontier: skipping guard factors {preview}{more} at {dist_float:.0f}um (>~{cap_desc} samples per seed).")

            run_values = [g for g, _, _ in allowed_pairs]
            if not run_values:
                if distance_task:
                    try:
                        distance_task.update(1, description=f"{mode} d={dist_float:.0f}um (skipped, {'CTRL' if use_ctrl else 'NoCtrl'})")
                    except Exception:
                        pass
                continue

            cfg_dist = deepcopy(cfg_base)
            frontier_seq_len = analysis_cfg.get(
                'stage4_frontier_sequence_length',
                500,
            )
            try:
                frontier_seq_len = int(frontier_seq_len) if frontier_seq_len is not None else None
            except (TypeError, ValueError):
                frontier_seq_len = None
            if frontier_seq_len is not None and frontier_seq_len > 0:
                cfg_dist['pipeline']['sequence_length'] = frontier_seq_len
            cfg_dist['pipeline']['distance_um'] = dist_float
            cfg_dist['pipeline']['Nm_per_symbol'] = nm_target
            cfg_dist['pipeline']['enable_isi'] = True
            cfg_dist['pipeline']['use_control_channel'] = use_ctrl
            cfg_dist['_cal_enable_isi'] = True  # ISI-aware calibration for guard sweep
            cfg_dist.setdefault('analysis', {})['collect_isi_metrics'] = True
            cfg_dist['collect_isi_metrics'] = True
            Ts_ref = calculate_dynamic_symbol_period(dist_float, cfg_dist)
            min_win = _enforce_min_window(cfg_dist, Ts_ref)
            cfg_dist['pipeline']['symbol_period_s'] = Ts_ref
            cfg_dist['pipeline']['time_window_s'] = max(cfg_dist['pipeline'].get('time_window_s', 0.0), min_win)
            cfg_dist.setdefault('detection', {})['decision_window_s'] = min_win

            df_guard_new = run_sweep(
                cfg_dist,
                guard_seeds,
                'pipeline.guard_factor',
                run_values,
                f"Guard sweep ({mode}, d={dist_float:.0f} um, {'CTRL' if use_ctrl else 'NoCtrl'})",
                progress_mode=args.progress,
                persist_csv=tradeoff_branch,
                resume=resume_flag,
                debug_calibration=args.debug_calibration,
                cache_tag=f"guard_frontier_{mode_lower}_{int(round(dist_float))}_{'ctrl' if use_ctrl else 'noctrl'}",
                pm=pm,
                sweep_key=("sweep", mode, f"GuardFrontier_d{int(round(dist_float))}_{'CTRL' if use_ctrl else 'NoCtrl'}") if (pm and mode_key is not None) else None,
                parent_key=mode_key if (pm and mode_key is not None) else None,
                recalibrate=args.recalibrate,
            )
            if not df_guard_new.empty:
                df_guard_new = df_guard_new.copy()
                df_guard_new['distance_um'] = dist_float
                df_guard_new['use_ctrl'] = use_ctrl
                frames_local.append(df_guard_new)

            if distance_task:
                try:
                    distance_task.update(1, description=f"{mode} d={dist_float:.0f}um ({'CTRL' if use_ctrl else 'NoCtrl'})")
                except Exception:
                    pass

        if distance_task is not None:
            try:
                distance_task.close()
            except Exception:
                pass

        if frames_local:
            frames_all.append(pd.concat(frames_local, ignore_index=True))

    if frames_all:
        new_rows = pd.concat(frames_all, ignore_index=True)
        combined_tradeoff = pd.concat([existing_tradeoff, new_rows], ignore_index=True)
    else:
        combined_tradeoff = existing_tradeoff

    combined_tradeoff = _dedupe_guard_dataframe(combined_tradeoff)
    if not combined_tradeoff.empty:
        _atomic_write_csv(tradeoff_branch, combined_tradeoff)
        if not ablation_parallel:
            _merge_branch_csv(tradeoff_csv, [tradeoff_branch, tradeoff_other], _dedupe_guard_dataframe)
            merged_guard = _load_stage_csv("guard", tradeoff_csv, _dedupe_guard_dataframe)
            print(f"?? Guard trade-off data saved to {tradeoff_csv} ({len(merged_guard)} rows)")
        else:
            print(f"?? Guard trade-off branch saved to {tradeoff_branch} ({len(combined_tradeoff)} rows; merge deferred)")
    else:
        print(f"?? Guard trade-off not updated (no new data) at {tradeoff_branch}")

    def _compute_frontier(df_source: pd.DataFrame) -> pd.DataFrame:
        if df_source.empty:
            return pd.DataFrame()
        df_front = df_source.copy()
        guard_name = 'guard_factor' if 'guard_factor' in df_front.columns else 'pipeline.guard_factor'
        df_front['distance_um'] = pd.to_numeric(df_front['distance_um'], errors='coerce')
        df_front[guard_name] = pd.to_numeric(df_front[guard_name], errors='coerce')
        df_front['symbol_period_s'] = pd.to_numeric(df_front['symbol_period_s'], errors='coerce')
        df_front['ser'] = pd.to_numeric(df_front['ser'], errors='coerce')
        if 'use_ctrl' not in df_front.columns:
            df_front['use_ctrl'] = False
        df_front['use_ctrl'] = pd.to_numeric(df_front['use_ctrl'], errors='coerce').astype(bool)
        df_front = df_front.dropna(subset=['distance_um', guard_name, 'symbol_period_s', 'ser'])
        if df_front.empty:
            return pd.DataFrame()
        df_front['IRT'] = (bits_per_symbol / df_front['symbol_period_s']) * (1.0 - df_front['ser'])
        rows: List[Dict[str, Any]] = []
        for (dist_val, ctrl_flag), group in df_front.groupby(['distance_um', 'use_ctrl']):
            if group.empty:
                continue
            candidate = group
            if guard_ser_target is not None:
                candidate = group[group['ser'] <= guard_ser_target]
            if candidate.empty:
                dist_key = _coerce_float(dist_val)
                ctrl_key = bool(ctrl_flag)
                nm_default = _coerce_float(
                    nm_lookup_all.get((dist_key, ctrl_key), cfg_base['pipeline'].get('Nm_per_symbol', 1e4))
                )
                rows.append({
                    'distance_um': dist_key,
                    'best_guard_factor': float('nan'),
                    'max_irt_bps': float('nan'),
                    'ser_at_best_guard': float('nan'),
                    'symbol_period_s': float('nan'),
                    'Nm_per_symbol': nm_default,
                    'use_ctrl': ctrl_key,
                    'mode': mode,
                    'bits_per_symbol': bits_per_symbol,
                    'ser_target': guard_ser_target,
                    'feasible': False,
                    'feasible_reason': 'ser_target_unmet',
                })
                continue
            idx = candidate['IRT'].idxmax()
            if idx is None or idx not in group.index:
                continue
            row = group.loc[idx]
            dist_key = _coerce_float(dist_val)
            ctrl_key = bool(ctrl_flag)
            nm_raw = row.get('Nm_per_symbol')
            nm_default = _coerce_float(
                nm_lookup_all.get((dist_key, ctrl_key), cfg_base['pipeline'].get('Nm_per_symbol', 1e4))
            )
            nm_val = _coerce_float(nm_raw, nm_default)
            if not math.isfinite(nm_val):
                nm_val = nm_default
            rows.append({
                'distance_um': dist_key,
                'best_guard_factor': _coerce_float(row.get(guard_name)),
                'max_irt_bps': _coerce_float(row.get('IRT')),
                'ser_at_best_guard': _coerce_float(row.get('ser')),
                'symbol_period_s': _coerce_float(row.get('symbol_period_s')),
                'Nm_per_symbol': nm_val,
                'use_ctrl': ctrl_key,
                'mode': mode,
                'bits_per_symbol': bits_per_symbol,
                'ser_target': guard_ser_target,
                'feasible': True,
                'feasible_reason': '',
            })
        return pd.DataFrame(rows)

    combined_frontier = _compute_frontier(combined_tradeoff)
    combined_frontier = _dedupe_guard_frontier_dataframe(combined_frontier)
    if not combined_frontier.empty:
        _atomic_write_csv(frontier_branch, combined_frontier)
        if not ablation_parallel:
            _merge_branch_csv(frontier_csv, [frontier_branch, frontier_other], _dedupe_guard_frontier_dataframe)
            merged_frontier = _load_stage_csv("guard_frontier", frontier_csv, _dedupe_guard_frontier_dataframe)
            print(f"?? Guard frontier saved to {frontier_csv} ({len(merged_frontier)} rows)")
        else:
            print(f"?? Guard frontier branch saved to {frontier_branch} ({len(combined_frontier)} rows; merge deferred)")




def write_hybrid_isi_distance_grid(
    backend: Any,
    cfg_base: Dict[str, Any],
    distances_um: List[float],
    guard_grid: List[float],
    out_csv,
    seeds: List[int],
    pm: Optional[Any] = None,
    parent_key: Optional[Any] = None,
    ablation_parallel: bool = False,
    resume: bool = False,
) -> None:
    """Generate the Hybrid distance/guard grid used by two-dimensional ISI views."""

    _apply_sweep_param = backend._apply_sweep_param
    calibrate_thresholds_cached = backend.calibrate_thresholds_cached
    _apply_thresholds_into_cfg = backend._apply_thresholds_into_cfg
    get_nt_params = backend.get_nt_params
    _atomic_write_json = backend._atomic_write_json
    _stable_cache_token = backend._stable_cache_token
    _robust_read_csv = backend._robust_read_csv
    flush_staged_rows = backend.flush_staged_rows
    append_row_atomic = backend.append_row_atomic
    _dedupe_guard_dataframe = backend._dedupe_guard_dataframe
    _atomic_write_csv = backend._atomic_write_csv
    _merge_branch_csv = backend._merge_branch_csv
    _load_stage_csv = backend._load_stage_csv
    run_single_instance = backend.run_single_instance
    calculate_dynamic_symbol_period = backend.calculate_dynamic_symbol_period
    print(f"🔧 Generating Hybrid ISI-distance grid: {len(distances_um)} distances × {len(guard_grid)} guard factors")
    
    # Extract CTRL state from base config
    use_ctrl = bool(cfg_base['pipeline'].get('use_control_channel', True))

    rows: List[Dict[str, Any]] = []
    guard_max_ts = float(cfg_base.get('_guard_max_ts', 0.0))
    mode_label = str(cfg_base.get('pipeline', {}).get('modulation', 'Hybrid'))
    branch_csv = out_csv.with_name(f"{out_csv.stem}__{'ctrl' if use_ctrl else 'noctrl'}{out_csv.suffix}")
    other_branch = out_csv.with_name(f"{out_csv.stem}__{'noctrl' if use_ctrl else 'ctrl'}{out_csv.suffix}")
    analysis_cfg = cfg_base.get('analysis', {})
    grid_sequence_length = analysis_cfg.get('stage4_grid_sequence_length', 200)
    try:
        grid_sequence_length = int(grid_sequence_length)
    except (TypeError, ValueError):
        grid_sequence_length = 200
    if grid_sequence_length <= 0:
        grid_sequence_length = 200
    grid_seed_cap = analysis_cfg.get('stage4_grid_seed_count', 3)
    try:
        grid_seed_cap = int(grid_seed_cap)
    except (TypeError, ValueError):
        grid_seed_cap = 3
    grid_seed_cap = max(grid_seed_cap, 1)
    seed_subset = [int(s) for s in seeds[:grid_seed_cap]]
    # Thresholds are fitted on as many seed IDs as the grid evaluates, none of
    # which is an evaluation seed (calibration and evaluation records with the
    # same seed ID share their noise).
    cal_seeds = calibration_seeds_for_evaluation(seed_subset, max(len(seed_subset), 1))

    def _grid_key(distance: float, guard: float, ctrl_flag: bool) -> Tuple[float, float, bool]:
        return (round(float(distance), 6), round(float(guard), 4), bool(ctrl_flag))

    def _grid_fingerprint() -> str:
        cfg_subset = {
            "pipeline": cfg_base.get("pipeline", {}),
            "transport": cfg_base.get("transport", {}),
            "noise": cfg_base.get("noise", {}),
            "detection": cfg_base.get("detection", {}),
            "oect": cfg_base.get("oect", {}),
            "analysis": cfg_base.get("analysis", {}),
            "binding": cfg_base.get("binding", {}),
            "neurotransmitters": cfg_base.get("neurotransmitters", {}),
            "sim": cfg_base.get("sim", {}),
            "guard_max_ts": guard_max_ts,
            "guard_samples_cap": cfg_base.get("_guard_samples_cap", None),
        }
        payload = {
            "version": "v3_continuous_sequence_noise",
            "transport_model_version": TRANSPORT_MODEL_VERSION,
            "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
            "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
            "distances_um": [float(d) for d in distances_um],
            "guard_grid": [float(g) for g in guard_grid],
            "use_ctrl": use_ctrl,
            "seed_subset": seed_subset,
            "calibration_seed_scheme": CALIBRATION_SEED_SCHEME,
            "calibration_seeds": cal_seeds,
            "sequence_length": grid_sequence_length,
            "cfg": cfg_subset,
        }
        token = _stable_cache_token(payload)
        return hashlib.sha1(token.encode("utf-8")).hexdigest()

    def _clear_staging(csv_path: Path) -> None:
        staging = csv_path.parent / ".staging"
        if not staging.exists():
            return
        pattern = f"{csv_path.stem}__*.csv"
        for shard in staging.glob(pattern):
            try:
                shard.unlink()
            except Exception:
                pass

    def _backup_path(path: Path) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return path.with_suffix(path.suffix + f".bak_{stamp}")

    def _backup_file(path: Path) -> None:
        backup = _backup_path(path)
        try:
            path.replace(backup)
            print(f"??  Backed up {path.name} -> {backup.name}")
        except Exception as exc:
            print(f"??  Failed to backup {path.name}: {exc}")

    def _ensure_hybrid_thresholds(cfg: Dict[str, Any], cal_seeds: List[int]) -> Tuple[bool, str]:
        """
        Calibrate + apply hybrid thresholds for a grid point. Returns (ok, reason).
        Ensures orientation flags exist to avoid random CSK decisions.
        """
        try:
            th = calibrate_thresholds_cached(cfg, cal_seeds)
            _apply_thresholds_into_cfg(cfg, th)
        except Exception as exc:
            warn_calibration_failure("Hybrid guard/ISI grid", cfg, exc)
            return False, f"calibration error: {exc}"

        pipe = cfg.get('pipeline', {})
        missing: List[str] = []
        for key in ("hybrid_threshold_da", "hybrid_threshold_sero"):
            val = pipe.get(key)
            try:
                if val is None or not math.isfinite(float(val)):
                    missing.append(key)
            except Exception:
                missing.append(key)
        if missing:
            return False, f"missing {', '.join(missing)}"

        # Orientation fallback (q_eff sign) if older caches lack the flags.
        if "hybrid_threshold_da_increasing" not in pipe:
            q_eff_da = float(get_nt_params(cfg, "DA").get("q_eff_e", 0.0))
            pipe["hybrid_threshold_da_increasing"] = bool(q_eff_da >= 0.0)
        if "hybrid_threshold_sero_increasing" not in pipe:
            q_eff_sero = float(get_nt_params(cfg, "SERO").get("q_eff_e", 0.0))
            pipe["hybrid_threshold_sero_increasing"] = bool(q_eff_sero >= 0.0)
        return True, ""

    # The resume record has a file of its own: the CSV writer keeps its metadata
    # sidecar at <csv>.meta.json and replaces it on every write of the branch.
    meta_path = branch_csv.with_name(f"{branch_csv.stem}.resume.json")
    fingerprint = _grid_fingerprint()
    meta_payload = {
        "version": "v3_continuous_sequence_noise",
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "use_ctrl": use_ctrl,
        "distances_um": [float(d) for d in distances_um],
        "guard_grid": [float(g) for g in guard_grid],
        "seed_subset": seed_subset,
        "calibration_seed_scheme": CALIBRATION_SEED_SCHEME,
        "calibration_seeds": cal_seeds,
        "sequence_length": grid_sequence_length,
        "timestamp": time.time(),
    }

    resume_allowed = False
    if resume:
        meta_ok = False
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta_ok = meta.get("fingerprint") == fingerprint
            except Exception:
                meta_ok = False
        if not meta_ok:
            reason = "missing metadata" if not meta_path.exists() else "fingerprint mismatch"
            print(f"??  ISI grid resume disabled ({reason}); starting fresh for use_ctrl={use_ctrl}.")
            if branch_csv.exists():
                _backup_file(branch_csv)
            if meta_path.exists():
                _backup_file(meta_path)
            if out_csv.exists():
                _backup_file(out_csv)
            _clear_staging(branch_csv)
        resume_allowed = meta_ok

    _atomic_write_json(meta_path, meta_payload)
    combos: List[Tuple[float, float, float]] = []
    skipped: List[Tuple[float, float, float]] = []
    for d in distances_um:
        for g in guard_grid:
            cfg_probe = deepcopy(cfg_base)
            cfg_probe['pipeline']['distance_um'] = d
            cfg_probe['pipeline']['enable_isi'] = True
            cfg_probe['_cal_enable_isi'] = True
            cfg_probe.setdefault('analysis', {})['collect_isi_metrics'] = True
            cfg_probe['collect_isi_metrics'] = True
            _apply_sweep_param(cfg_probe, 'pipeline.guard_factor', g)
            ts_est = float(cfg_probe['pipeline'].get('symbol_period_s', calculate_dynamic_symbol_period(d, cfg_probe)))
            if guard_max_ts > 0.0 and ts_est > guard_max_ts:
                skipped.append((d, g, ts_est))
            else:
                combos.append((d, g, ts_est))
    if guard_max_ts > 0.0 and skipped:
        preview = ', '.join(f'{dist:.0f}um:g={gf:.1f}(Ts={ts:.1f}s)' for dist, gf, ts in skipped[:5])
        more = '...' if len(skipped) > 5 else ''
        print(f'??  Hybrid grid: skipping guard factors {preview}{more} (Ts limit {guard_max_ts:.1f}s).')
    elif guard_max_ts <= 0.0:
        warn_cases = [(dist, gf, ts) for dist, gf, ts in combos if ts > 900.0]
        if warn_cases:
            sample_dist, sample_gf, sample_ts = warn_cases[0]
            print(f'??  Hybrid grid: guard {sample_gf:.1f} at {sample_dist:.0f}um yields Ts={sample_ts:.1f}s; consider --guard-max-ts to cap runtime.')
    total_points = len(combos)
    if total_points == 0:
        if guard_max_ts > 0.0:
            print(f'??  Hybrid ISI-distance grid skipped: no guard factors meet Ts <= {guard_max_ts:.1f}s.')
        else:
            print('??  Hybrid ISI-distance grid skipped: no valid guard factors available.')
        return
    grid_task = None
    if pm:
        desc = f'{mode_label} ISI-distance grid ({total_points} pts)'
        try:
            grid_task = pm.task(total=total_points, description=desc, parent=parent_key, kind='stage')
        except Exception:
            grid_task = None
    flush_staged_rows(branch_csv)
    existing_df = pd.DataFrame()
    if resume_allowed and branch_csv.exists():
        try:
            existing_df = _filter_current_transport_rows(_robust_read_csv(branch_csv))
        except Exception as exc:
            print(f"??  Could not read existing grid branch CSV: {exc}")
            existing_df = pd.DataFrame()
    existing_df = _dedupe_guard_dataframe(existing_df)
    if resume_allowed and not existing_df.empty and "use_ctrl" in existing_df.columns:
        existing_df = existing_df[existing_df["use_ctrl"] == use_ctrl]
    done_keys: set[Tuple[float, float, bool]] = set()
    if resume_allowed and not existing_df.empty:
        guard_col = None
        if "guard_factor" in existing_df.columns:
            guard_col = "guard_factor"
        elif "pipeline.guard_factor" in existing_df.columns:
            guard_col = "pipeline.guard_factor"
        if guard_col:
            dist_vals = pd.to_numeric(existing_df.get("distance_um", pd.Series(dtype=float)), errors="coerce")
            guard_vals = pd.to_numeric(existing_df.get(guard_col, pd.Series(dtype=float)), errors="coerce")
            ctrl_vals = existing_df.get("use_ctrl", pd.Series([use_ctrl] * len(existing_df))).astype(bool)
            for dist_val, guard_val, ctrl_val in zip(dist_vals, guard_vals, ctrl_vals):
                if pd.isna(dist_val) or pd.isna(guard_val):
                    continue
                done_keys.add(_grid_key(dist_val, guard_val, bool(ctrl_val)))
    try:
        for d, g, ts_hint in combos:
            if resume_allowed and _grid_key(d, g, use_ctrl) in done_keys:
                if grid_task:
                    try:
                        grid_task.update(1, description=f'{mode_label} d={d:.0f}um g={g:.1f} (cached)')
                    except Exception:
                        pass
                continue
            seed_results = []
            cfg_point = deepcopy(cfg_base)
            cfg_point['pipeline']['distance_um'] = d
            cfg_point['pipeline']['sequence_length'] = grid_sequence_length  # Faster for grid generation
            cfg_point['pipeline']['enable_isi'] = True
            cfg_point['_cal_enable_isi'] = True
            cfg_point.setdefault('analysis', {})['collect_isi_metrics'] = True
            cfg_point['collect_isi_metrics'] = True
            _apply_sweep_param(cfg_point, 'pipeline.guard_factor', g)

            cal_ok, cal_err = _ensure_hybrid_thresholds(cfg_point, cal_seeds)
            if not cal_ok:
                print(f"⚠️  Hybrid grid: calibration failed at d={d:.0f}um g={g:.2f} ({cal_err}); skipping.")
                if grid_task:
                    try:
                        grid_task.update(1, description=f'{mode_label} d={d:.0f}um g={g:.1f} (cal failed)')
                    except Exception:
                        pass
                continue

            for seed in seed_subset:  # Use first 3 seeds for speed
                try:
                    cfg = deepcopy(cfg_point)
                    cfg['pipeline']['random_seed'] = int(seed)  # Set seed in config
                    res = run_single_instance(cfg, seed, attach_isi_meta=True)
                    if res is not None:
                        ser_val = float(res.get('ser', res.get('SER', 1.0)))
                        mosk_err = int(res.get('subsymbol_errors', {}).get('mosk', 0))
                        csk_err = int(res.get('subsymbol_errors', {}).get('csk', 0))
                        L = int(cfg['pipeline']['sequence_length'])
                        mosk_ser_val = (mosk_err / L) if L > 0 else float('nan')
                        csk_ser_val = (csk_err / L) if L > 0 else float('nan')
                        ts_val = float(res.get('symbol_period_s', cfg['pipeline'].get('symbol_period_s', ts_hint)))
                        isi_mem_val = float(res.get('isi_memory_symbols', cfg['pipeline'].get('isi_memory_symbols', float('nan'))))
                        isi_overlap_val = float(res.get('isi_overlap_ratio', float('nan')))
                        isi_ratio_mean_val = float(res.get('isi_ratio_mean', float('nan')))
                        isi_ratio_median_val = float(res.get('isi_ratio_median', float('nan')))
                        exposures = max(L - mosk_err, 0)
                        den = max(exposures, 1)
                        csk_ser_cond_seed = (csk_err / den)
                        mosk_exposure_frac_seed = (exposures / L) if L > 0 else float('nan')
                        csk_ser_eff_seed = mosk_exposure_frac_seed * csk_ser_cond_seed
                        seed_results.append({
                            'ser': ser_val
                            , 'mosk_ser': mosk_ser_val
                            , 'csk_ser': csk_ser_val
                            , 'csk_ser_cond': csk_ser_cond_seed
                            , 'mosk_exposure_frac': mosk_exposure_frac_seed
                            , 'csk_ser_eff': csk_ser_eff_seed
                            , 'symbol_period_s': ts_val
                            , 'isi_memory_symbols': isi_mem_val
                            , 'isi_overlap_ratio': isi_overlap_val
                            , 'isi_ratio_mean': isi_ratio_mean_val
                            , 'isi_ratio_median': isi_ratio_median_val
                        })
                except Exception as e:
                    print(f'??  Grid point failed (d={d}, g={g}, seed={seed}): {e}')
                    continue
            if seed_results:
                median_ser = np.median([r['ser'] for r in seed_results])
                median_ts = np.median([r['symbol_period_s'] for r in seed_results])
                median_mem = float(np.nanmedian([r.get('isi_memory_symbols', float('nan')) for r in seed_results]))
                median_overlap = float(np.nanmedian([r.get('isi_overlap_ratio', float('nan')) for r in seed_results]))
                median_isi_ratio_mean = float(np.nanmedian([r.get('isi_ratio_mean', float('nan')) for r in seed_results]))
                median_isi_ratio_median = float(np.nanmedian([r.get('isi_ratio_median', float('nan')) for r in seed_results]))
                bits_per_symbol = 2.0
                R_eff_bps = float(bits_per_symbol / median_ts * (1.0 - median_ser)) if (
                    median_ts > 0 and math.isfinite(median_ts) and math.isfinite(median_ser)
                ) else float('nan')
                rows.append({
                    'distance_um': d
                    , 'guard_factor': g
                    , 'symbol_period_s': median_ts
                    , 'ser': median_ser
                    , 'mosk_ser': float(np.nanmedian([r['mosk_ser'] for r in seed_results]))
                    , 'csk_ser': float(np.nanmedian([r['csk_ser'] for r in seed_results]))
                    , 'csk_ser_cond': float(np.nanmedian([r['csk_ser_cond'] for r in seed_results]))
                    , 'mosk_exposure_frac': float(np.nanmedian([r['mosk_exposure_frac'] for r in seed_results]))
                    , 'csk_ser_eff': float(np.nanmedian([r['csk_ser_eff'] for r in seed_results]))
                    , 'isi_memory_symbols': median_mem
                    , 'isi_overlap_ratio': median_overlap
                    , 'isi_ratio_mean': median_isi_ratio_mean
                    , 'isi_ratio_median': median_isi_ratio_median
                    , 'R_eff_bps': R_eff_bps
                    , 'use_ctrl': use_ctrl
                    , 'hybrid_thresholds_ok': True
                    , 'transport_model_version': TRANSPORT_MODEL_VERSION
                    , 'electrical_noise_model_version': ELECTRICAL_NOISE_MODEL_VERSION
                    , 'rng_stream_schema_version': RNG_STREAM_SCHEMA_VERSION
                })
                append_row_atomic(branch_csv, rows[-1])
            if grid_task:
                try:
                    grid_task.update(1, description=f'{mode_label} d={d:.0f}um g={g:.1f}')
                except Exception:
                    pass
    finally:
        if grid_task is not None:
            try:
                grid_task.close()
            except Exception:
                pass
    flush_staged_rows(branch_csv)
    combined_df = pd.DataFrame()
    if branch_csv.exists():
        try:
            combined_df = _filter_current_transport_rows(_robust_read_csv(branch_csv))
        except Exception as exc:
            print(f"??  Could not read existing grid branch CSV: {exc}")
            combined_df = pd.DataFrame()
    if not combined_df.empty:
        combined_df = _dedupe_guard_dataframe(combined_df)
        _atomic_write_csv(branch_csv, combined_df)
    if rows:
        new_df = pd.DataFrame(rows)
        if {'csk_ser', 'csk_ser_eff'}.issubset(new_df.columns):
            diff = (new_df['csk_ser'] - new_df['csk_ser_eff']).abs().max()
            if pd.notna(diff) and diff > 5e-3:
                print(f"??  median(csk_ser) and median(exposure*cond) differ by up to {diff:.3f}")
    if not combined_df.empty:
        if not ablation_parallel:
            _merge_branch_csv(out_csv, [branch_csv, other_branch], _dedupe_guard_dataframe)
            merged_df = _load_stage_csv("guard", out_csv, _dedupe_guard_dataframe)
            if rows:
                print(f"?? Saved ISI-distance grid: {out_csv} ({len(rows)} new points, {len(merged_df)} total)")
            else:
                print(f"?? Resume: ISI grid already complete for use_ctrl={use_ctrl} ({len(merged_df)} total)")
        else:
            if rows:
                print(f"?? Saved ISI-distance grid branch: {branch_csv} ({len(rows)} new points, {len(combined_df)} total; merge deferred)")
            else:
                print(f"?? Resume: ISI grid branch already complete for use_ctrl={use_ctrl} ({len(combined_df)} total)")
    else:
        print("??  No valid grid points generated")

