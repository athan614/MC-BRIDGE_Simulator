"""Run OECT device figure-of-merit sweeps independently of stage orchestration.

The backend supplies simulation and persistence primitives; this service owns
device-specific sharding and aggregation. That separation permits new OECT
parameters or device models without expanding the core runner.
"""

from __future__ import annotations

import math
import os
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd


def run_device_param_sweep_parallel(
    backend: Any,
    cfg_template: Dict[str, Any],
    device_seeds: Sequence[int],
    sweep_param: str,
    sweep_values: Sequence[Union[float, int]],
    sweep_name: str,
    cache_tag: str,
    args,
) -> pd.DataFrame:
    """Shard device values across threads while reusing the backend worker pool."""
    global_pool = backend.global_pool
    run_sweep = backend.run_sweep
    _device_value_shard_count = backend._device_value_shard_count
    _round_robin_partitions = backend._round_robin_partitions
    values = [float(v) for v in sweep_values]
    if not values:
        return pd.DataFrame()

    pool_workers = getattr(global_pool, "_max_workers", None) or os.cpu_count() or 4
    global_pool.get_pool(max_workers=pool_workers)
    shard_count = _device_value_shard_count(len(values), len(device_seeds), pool_workers)
    shards = _round_robin_partitions(values, shard_count)

    def _run_one_shard(shard_values: Sequence[Union[float, int]], shard_idx: int) -> pd.DataFrame:
        cfg_shard = deepcopy(cfg_template)
        return run_sweep(
            cfg_shard,
            list(device_seeds),
            sweep_param,
            list(shard_values),
            f"{sweep_name} [shard {shard_idx}/{len(shards)}]",
            progress_mode="none",
            persist_csv=None,
            resume=False,
            debug_calibration=args.debug_calibration,
            cache_tag=cache_tag,
            pm=None,
            recalibrate=args.recalibrate,
        )

    if len(shards) <= 1:
        return _run_one_shard(shards[0], 1)

    print(
        f"⚙️  {sweep_name}: parallel sharding {len(values)} values into {len(shards)} groups "
        f"(pool={pool_workers}, seeds/value={len(device_seeds)})."
    )

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=len(shards)) as tpool:
        future_map = {
            tpool.submit(_run_one_shard, shard_values, shard_idx): (shard_idx, shard_values)
            for shard_idx, shard_values in enumerate(shards, start=1)
        }
        for future in as_completed(future_map):
            shard_idx, shard_values = future_map[future]
            df_chunk = future.result()
            if df_chunk is not None and not df_chunk.empty:
                frames.append(df_chunk)
            print(f"   • {sweep_name}: shard {shard_idx}/{len(shards)} complete ({len(shard_values)} values)")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)




def run_device_fom_sweeps(
    backend: Any,
    cfg_base: Dict[str, Any],
    seeds: List[int],
    mode: str,
    data_dir,
    suffix: str,
    df_lod: Optional[pd.DataFrame],
    resume: bool,
    args,
    pm: Optional[Any] = None,
    mode_key: Optional[Any] = None,
    device_key: Optional[Any] = None,
    device_bar: Optional[Any] = None,
) -> None:
    """Sweep OECT parameters and persist delta-over-sigma device metrics."""

    _stage_csv_paths = backend._stage_csv_paths
    _ensure_ablation_branch = backend._ensure_ablation_branch
    _dedupe_device_dataframe = backend._dedupe_device_dataframe
    _resolve_anchor_distance = backend._resolve_anchor_distance
    _shared_nm_anchor_key = backend._shared_nm_anchor_key
    _SHARED_NM_ANCHOR_CACHE = backend._SHARED_NM_ANCHOR_CACHE
    _SHARED_NM_ANCHOR_LOCK = backend._SHARED_NM_ANCHOR_LOCK
    _load_persisted_nm_anchor = backend._load_persisted_nm_anchor
    _claim_persisted_nm_anchor = backend._claim_persisted_nm_anchor
    calculate_dynamic_symbol_period = backend.calculate_dynamic_symbol_period
    _enforce_min_window = backend._enforce_min_window
    _atomic_write_csv = backend._atomic_write_csv
    _merge_branch_csv = backend._merge_branch_csv
    _load_stage_csv = backend._load_stage_csv
    _run_device_param_sweep_parallel = run_device_param_sweep_parallel
    if not seeds:
        return

    desired_ctrl = bool(cfg_base['pipeline'].get('use_control_channel', True))
    gm_grid = [1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3, 4.0e-3, 5.0e-3, 6.5e-3, 8.0e-3, 1.0e-2]
    c_grid = [1.0e-8, 1.5e-8, 2.0e-8, 2.5e-8, 3.0e-8, 4.0e-8, 5.0e-8, 6.5e-8, 8.0e-8, 1.0e-7]

    device_csv, device_csv_branch, device_csv_other = _stage_csv_paths(
        "device", data_dir, mode, suffix, desired_ctrl
    )
    existing = _ensure_ablation_branch(
        "device",
        device_csv,
        device_csv_branch,
        desired_ctrl,
        resume,
        _dedupe_device_dataframe,
    )
    if existing is None:
        existing = pd.DataFrame()

    def _filter(values: List[float], param_type: str) -> List[float]:
        vals = [float(v) for v in values]
        if not resume or existing.empty or 'param_type' not in existing.columns:
            return vals
        df_match = existing[existing['param_type'] == param_type]
        if 'use_ctrl' in df_match.columns:
            df_match = df_match[df_match['use_ctrl'] == desired_ctrl]
        done = {
            round(float(v), 12)
            for v in pd.to_numeric(df_match.get('param_value', pd.Series(dtype=float)), errors='coerce').dropna()
        }
        return [v for v in vals if round(v, 12) not in done]

    gm_values = _filter(gm_grid, 'gm_S') if gm_grid else []
    c_values = _filter(c_grid, 'C_tot_F') if c_grid else []

    df_ref = df_lod if df_lod is not None else pd.DataFrame()
    nm_ref: Optional[float] = None
    per_ctrl_nm_anchor = bool(getattr(args, "device_fom_nm_per_ctrl", False))
    d_ref = _resolve_anchor_distance(
        cfg_base,
        df_ref,
        fallback_distances=None,
        use_ctrl=desired_ctrl,
        override_keys=("anchor_distance_um", "device_anchor_distance_um"),
    )
    if not math.isfinite(d_ref):
        d_ref = float(cfg_base['pipeline'].get('distance_um', 50.0))

    shared_cache_key = _shared_nm_anchor_key("device", mode, suffix)
    if not per_ctrl_nm_anchor:
        with _SHARED_NM_ANCHOR_LOCK:
            cached_nm = _SHARED_NM_ANCHOR_CACHE.get(shared_cache_key)
        if cached_nm is not None and math.isfinite(cached_nm) and cached_nm > 0:
            nm_ref = float(cached_nm)
        else:
            persisted_nm = _load_persisted_nm_anchor(data_dir, "device", mode, suffix)
            if persisted_nm is not None:
                nm_ref = float(persisted_nm)
                with _SHARED_NM_ANCHOR_LOCK:
                    _SHARED_NM_ANCHOR_CACHE[shared_cache_key] = float(persisted_nm)

    if nm_ref is None and not df_ref.empty and {'distance_um', 'lod_nm'}.issubset(df_ref.columns):
        df_match = df_ref.copy()
        if per_ctrl_nm_anchor and 'use_ctrl' in df_match.columns:
            df_match = df_match[df_match['use_ctrl'] == desired_ctrl]
        df_valid = df_match.dropna(subset=['lod_nm'])
        if not df_valid.empty:
            df_valid = df_valid.assign(
                __dist=pd.to_numeric(df_valid['distance_um'], errors='coerce')
            ).dropna(subset=['__dist'])
            if not df_valid.empty:
                dist_vals = df_valid['__dist'].to_numpy(dtype=float)
                dist_delta = np.abs(dist_vals - float(d_ref))
                idx = int(np.argmin(dist_delta))
                nm_candidate = float(pd.to_numeric(df_valid.iloc[idx]['lod_nm'], errors='coerce'))
                if math.isfinite(nm_candidate) and nm_candidate > 0:
                    nm_ref = nm_candidate
    if nm_ref is None or not math.isfinite(nm_ref) or nm_ref <= 0:
        nm_ref = float(cfg_base['pipeline'].get('Nm_per_symbol', 1e4))
    if not per_ctrl_nm_anchor and math.isfinite(nm_ref) and nm_ref > 0:
        canonical_nm = _claim_persisted_nm_anchor(data_dir, "device", mode, suffix, float(nm_ref))
        if math.isfinite(canonical_nm) and canonical_nm > 0:
            nm_ref = float(canonical_nm)
        with _SHARED_NM_ANCHOR_LOCK:
            existing_nm = _SHARED_NM_ANCHOR_CACHE.get(shared_cache_key)
            if existing_nm is not None and math.isfinite(existing_nm) and existing_nm > 0:
                nm_ref = float(existing_nm)
            else:
                _SHARED_NM_ANCHOR_CACHE[shared_cache_key] = float(nm_ref)

    device_seed_count = min(len(seeds), 6) if len(seeds) > 0 else 0
    if device_seed_count == 0:
        return
    device_seeds = seeds[:device_seed_count]

    cfg_template = deepcopy(cfg_base)
    cfg_template['pipeline']['distance_um'] = d_ref
    cfg_template['pipeline']['Nm_per_symbol'] = nm_ref
    # Keep calibration and runtime decode in the same ISI regime for this sweep.
    cfg_template['_cal_enable_isi'] = bool(cfg_template.get('pipeline', {}).get('enable_isi', False))
    Ts_ref = calculate_dynamic_symbol_period(d_ref, cfg_template)
    min_win = _enforce_min_window(cfg_template, Ts_ref)
    cfg_template['pipeline']['symbol_period_s'] = Ts_ref
    cfg_template['pipeline']['time_window_s'] = max(cfg_template['pipeline'].get('time_window_s', 0.0), min_win)
    cfg_template.setdefault('detection', {})['decision_window_s'] = min_win

    seq_len_base = int(cfg_template['pipeline'].get('sequence_length', args.sequence_length))
    device_sequence_length = min(seq_len_base, 400)

    print(f"?? Device FoM anchor ({mode}): distance={d_ref} um, Nm={nm_ref:.3g}, seeds={device_seed_count}")

    frames: List[pd.DataFrame] = []
    if gm_values:
        cfg_gm = deepcopy(cfg_template)
        cfg_gm['pipeline']['sequence_length'] = device_sequence_length
        df_gm = _run_device_param_sweep_parallel(
            backend,
            cfg_gm,
            device_seeds,
            'oect.gm_S',
            gm_values,
            f"Device FoM gm ({mode})",
            f"device_fom_gm_{mode.lower()}",
            args,
        )
        if not df_gm.empty:
            df_gm = df_gm.copy()
            df_gm['param_type'] = 'gm_S'
            df_gm['param_value'] = pd.to_numeric(df_gm['oect.gm_S'], errors='coerce')
            frames.append(df_gm)
        if device_bar is not None:
            device_bar.update(len(gm_values) * len(device_seeds))
    else:
        print("?? Device FoM gm sweep already up-to-date (resume)")

    if c_values:
        cfg_c = deepcopy(cfg_template)
        cfg_c['pipeline']['sequence_length'] = device_sequence_length
        df_c = _run_device_param_sweep_parallel(
            backend,
            cfg_c,
            device_seeds,
            'oect.C_tot_F',
            c_values,
            f"Device FoM C_tot ({mode})",
            f"device_fom_c_{mode.lower()}",
            args,
        )
        if not df_c.empty:
            df_c = df_c.copy()
            df_c['param_type'] = 'C_tot_F'
            df_c['param_value'] = pd.to_numeric(df_c['oect.C_tot_F'], errors='coerce')
            frames.append(df_c)
        if device_bar is not None:
            device_bar.update(len(c_values) * len(device_seeds))
    else:
        print("?? Device FoM C_tot sweep already up-to-date (resume)")

    if frames:
        new_data = pd.concat(frames, ignore_index=True)
    else:
        new_data = pd.DataFrame()

    if not existing.empty and 'use_ctrl' not in existing.columns:
        existing = existing.copy()
        existing['use_ctrl'] = desired_ctrl
    if not new_data.empty and 'use_ctrl' not in new_data.columns:
        new_data = new_data.copy()
        new_data['use_ctrl'] = desired_ctrl

    combined = pd.concat([existing, new_data], ignore_index=True) if (not existing.empty or not new_data.empty) else pd.DataFrame()
    combined = _dedupe_device_dataframe(combined)

    if combined.empty:
        return

    _atomic_write_csv(device_csv_branch, combined)

    if not getattr(args, "ablation_parallel", False):
        _merge_branch_csv(device_csv, [device_csv_branch, device_csv_other], _dedupe_device_dataframe)
        merged_df = _load_stage_csv("device", device_csv, _dedupe_device_dataframe)
        print(f"?? Device FoM sweep saved to {device_csv} ({len(merged_df)} rows)")
    else:
        print(f"?? Device FoM branch saved to {device_csv_branch} ({len(combined)} rows; merge deferred)")
