"""Stage 12: Hybrid hierarchical-decision-surface grid generation.

Each distance/Nm row is fingerprinted with the physical configuration,
calibration anchor, CTRL state, and correlation policy. Resume reuses a row only
when its fingerprint matches, allowing the grid to expand without recomputing
unchanged points or mixing detector contracts.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from concurrent.futures import Future, as_completed
from copy import deepcopy
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd

from analysis.common.run_transcript import get_active_recorder
from analysis.services import stage_results
from analysis.stages.base import core_stage
from analysis.stages.runtime import AnalysisStageContext, close_progress


def _record_hds_note(context: AnalysisStageContext, message: str, **payload: Any) -> None:
    recorder = get_active_recorder()
    if recorder is not None:
        recorder.note(
            "stage12",
            message,
            mode=context.mode,
            use_ctrl=bool(context.use_ctrl_flag),
            stage_id=12,
            **payload,
        )


def _ensure_lod_dataframe(context: AnalysisStageContext) -> Optional[str]:
    if not context.df_lod.empty:
        return "in-memory"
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
        return lod_source_path.name
    return None


def _hds_config_hash(
    context: AnalysisStageContext,
    backend: Any,
    *,
    distance_um: float,
    nm_value: float,
    lod_anchor_nm: float,
) -> str:
    """Stable fingerprint for a single HDS grid row."""
    cfg_hash = deepcopy(context.cfg)
    cfg_hash.setdefault("pipeline", {})
    cfg_hash.setdefault("detection", {})
    cfg_hash["pipeline"]["distance_um"] = float(distance_um)
    cfg_hash["pipeline"]["Nm_per_symbol"] = float(nm_value)

    calculate_ts = getattr(backend, "calculate_dynamic_symbol_period", None)
    enforce_window = getattr(backend, "_enforce_min_window", None)
    if callable(calculate_ts) and callable(enforce_window):
        try:
            ts_dyn = float(calculate_ts(float(distance_um), cfg_hash))
            cfg_hash["pipeline"]["symbol_period_s"] = ts_dyn
            min_win = float(enforce_window(cfg_hash, ts_dyn))
            cfg_hash["pipeline"]["time_window_s"] = max(float(cfg_hash["pipeline"].get("time_window_s", 0.0)), min_win)
            cfg_hash["detection"]["decision_window_s"] = min_win
        except Exception:
            pass

    freeze_fn = getattr(backend, "_get_distance_freeze_payload", None)
    try:
        freeze_payload = freeze_fn(context.cfg, float(distance_um), keep_window=False) if callable(freeze_fn) else None
    except Exception:
        freeze_payload = None
    if freeze_payload:
        cfg_hash["pipeline"]["_frozen_noise"] = deepcopy(freeze_payload)
        cfg_hash["_prefer_distance_freeze"] = True
    else:
        cfg_hash["pipeline"].pop("_frozen_noise", None)
        cfg_hash.pop("_prefer_distance_freeze", None)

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
        "fingerprint_schema": "hds_v2_continuous_sequence_noise",
        "cfg": json_safe(cfg_hash),
        "seeds": [int(seed) for seed in context.seeds],
        "lod_anchor_nm": float(lod_anchor_nm) if math.isfinite(float(lod_anchor_nm)) else None,
        "correlation_mode": str(context.corr_mode or "").strip().lower(),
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


def _hds_row_hash_matches(row: Any, expected_hash: str) -> bool:
    try:
        row_hash = row.get("hds_config_hash")
    except Exception:
        row_hash = None
    if row_hash is None or pd.isna(row_hash):
        return False
    return str(row_hash) == str(expected_hash)


def _with_hds_config_hashes(
    df: pd.DataFrame,
    context: AnalysisStageContext,
    backend: Any,
    lod_by_distance: Dict[int, Dict[str, Any]],
) -> pd.DataFrame:
    if df.empty or "distance_um" not in df.columns:
        return df
    nm_col = "pipeline_Nm_per_symbol" if "pipeline_Nm_per_symbol" in df.columns else "pipeline.Nm_per_symbol"
    if nm_col not in df.columns:
        return df
    out = df.copy()
    hashes: List[str] = []
    for row in out.to_dict("records"):
        try:
            dist_val = int(round(float(row.get("distance_um"))))
            nm_val = float(row.get(nm_col))
            lod_anchor_raw = row.get("lod_anchor_nm")
            lod_anchor = float(lod_anchor_raw) if lod_anchor_raw is not None and not pd.isna(lod_anchor_raw) else float("nan")
            if not math.isfinite(lod_anchor):
                lod_entry = lod_by_distance.get(dist_val)
                lod_anchor = float(lod_entry.get("lod_nm", float("nan"))) if lod_entry else float("nan")
            hashes.append(
                _hds_config_hash(
                    context,
                    backend,
                    distance_um=float(dist_val),
                    nm_value=float(nm_val),
                    lod_anchor_nm=float(lod_anchor),
                )
            )
        except Exception:
            hashes.append("")
    out["hds_config_hash"] = hashes
    return out


def _run_hybrid_hds_grid(context: AnalysisStageContext, backend: Any) -> None:
    args = context.args
    cfg = context.cfg
    data_dir = context.data_dir
    lod_distance_grid = context.lod_distance_grid
    nm_values = context.nm_values

    print("\n2B. Updating Hybrid HDS grid (Nm x distance)...")
    grid_csv = data_dir / "hybrid_hds_grid.csv"
    hds_distances = [int(float(distance)) for distance in lod_distance_grid] or [25, 50, 100, 150, 200]
    nm_min_default = int(cfg["pipeline"].get("lod_nm_min", 50))
    nm_max_default = int(cfg.get("pipeline", {}).get("lod_nm_max", cfg.get("lod_max_nm", 1000000)))
    default_nm_list: Sequence[Union[int, float]] = (
        nm_values if nm_values else [500, 1000, 1600, 2500, 4000, 6300, 10000]
    )

    cfg_hds_base = deepcopy(cfg)
    use_ctrl_flag = bool(cfg["pipeline"].get("use_control_channel", True))
    lod_by_distance: Dict[int, Dict[str, Any]] = {}
    if not context.df_lod.empty:
        df_lod_hds = context.df_lod.copy()
        if "use_ctrl" in df_lod_hds.columns:
            df_lod_hds = df_lod_hds[df_lod_hds["use_ctrl"] == use_ctrl_flag]
        df_lod_hds = stage_results.dedupe_lod_dataframe(df_lod_hds)
        for lod_row_raw in df_lod_hds.to_dict("records"):
            entry_record: Dict[str, Any] = {str(key): value for key, value in lod_row_raw.items()}
            dist_val = entry_record.get("distance_um")
            if dist_val is None:
                continue
            try:
                dist_int = int(float(dist_val))
            except Exception:
                continue
            lod_by_distance[dist_int] = entry_record

    existing_hds = pd.DataFrame()
    existing_nm_by_dist: Dict[int, Set[int]] = {}
    if grid_csv.exists():
        try:
            existing_hds = stage_results.read_current_transport_csv(grid_csv)
        except Exception as exc:
            print(f"⚠️  HDS grid resume: could not read {grid_csv.name} ({exc}); recomputing.")
            existing_hds = pd.DataFrame()

    def _coerce_bool(val: Any) -> Optional[bool]:
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if val is None:
            return None
        text = str(val).strip().lower()
        if text in ("1", "true", "t", "yes", "y"):
            return True
        if text in ("0", "false", "f", "no", "n"):
            return False
        return None

    if not existing_hds.empty:
        existing_hds = stage_results.filter_dataframe_by_correlation_mode(existing_hds, context.corr_mode)
        if grid_csv.exists() and existing_hds.empty and args.resume:
            print(
                f"↻  HDS resume cache ignored for correlation_mode={context.corr_mode}; "
                "rebuilding the current branch."
            )

    if not existing_hds.empty and "distance_um" in existing_hds.columns:
        nm_col_existing = None
        if "pipeline_Nm_per_symbol" in existing_hds.columns:
            nm_col_existing = "pipeline_Nm_per_symbol"
        elif "pipeline.Nm_per_symbol" in existing_hds.columns:
            nm_col_existing = "pipeline.Nm_per_symbol"

        if nm_col_existing and "use_ctrl" in existing_hds.columns:
            df_exist = existing_hds.copy()
            df_exist["distance_um"] = pd.to_numeric(df_exist["distance_um"], errors="coerce")
            df_exist[nm_col_existing] = pd.to_numeric(df_exist[nm_col_existing], errors="coerce")
            df_exist["__use_ctrl"] = df_exist["use_ctrl"].map(_coerce_bool)
            df_exist = df_exist[df_exist["__use_ctrl"].notna()]
            if args.resume:
                df_resume = df_exist[df_exist["__use_ctrl"] == use_ctrl_flag].copy()
                if "lod_anchor_nm" not in df_resume.columns:
                    print(
                        "ℹ️  HDS resume: existing grid lacks lod_anchor_nm; "
                        "cannot safely skip without current LoD anchors, recomputing current branch."
                    )
                    keep_index = df_exist.loc[df_exist["__use_ctrl"] != use_ctrl_flag].index
                    existing_hds = existing_hds.loc[keep_index].copy()
                elif "hds_config_hash" not in df_resume.columns:
                    print(
                        "ℹ️  HDS resume: existing grid lacks hds_config_hash; "
                        "recomputing the current branch under the current configuration."
                    )
                    keep_index = df_exist.loc[df_exist["__use_ctrl"] != use_ctrl_flag].index
                    existing_hds = existing_hds.loc[keep_index].copy()
                else:
                    df_resume["lod_anchor_nm"] = pd.to_numeric(df_resume["lod_anchor_nm"], errors="coerce")
                    df_resume = df_resume.dropna(subset=["distance_um", nm_col_existing, "lod_anchor_nm"])
                    safe_resume_indices: Set[Any] = set()
                    stale_resume_count = 0
                    for row_index, row in df_resume.iterrows():
                        try:
                            dist_val = int(round(float(row["distance_um"])))
                            nm_val = int(round(float(row[nm_col_existing])))
                            lod_anchor_val = float(row["lod_anchor_nm"])
                        except Exception:
                            continue
                        current_lod_entry = lod_by_distance.get(dist_val)
                        current_lod_anchor = float(current_lod_entry.get("lod_nm", float("nan"))) if current_lod_entry else float("nan")
                        if not (math.isfinite(current_lod_anchor) and backend._float_close(lod_anchor_val, current_lod_anchor)):
                            stale_resume_count += 1
                            continue
                        expected_hash = _hds_config_hash(
                            context,
                            backend,
                            distance_um=float(dist_val),
                            nm_value=float(nm_val),
                            lod_anchor_nm=float(current_lod_anchor),
                        )
                        if not _hds_row_hash_matches(row, expected_hash):
                            stale_resume_count += 1
                            continue
                        existing_nm_by_dist.setdefault(dist_val, set()).add(nm_val)
                        safe_resume_indices.add(row_index)
                    keep_index = set(df_exist.loc[df_exist["__use_ctrl"] != use_ctrl_flag].index)
                    keep_index.update(safe_resume_indices)
                    existing_hds = existing_hds.loc[sorted(keep_index)].copy() if keep_index else pd.DataFrame(columns=existing_hds.columns)
                    if stale_resume_count:
                        print(
                            f"↻  HDS resume: ignored {stale_resume_count} stale current-branch row(s) "
                            "with mismatched LoD anchors or HDS fingerprints."
                        )
            else:
                # A fresh single-branch run replaces its active branch while
                # preserving rows from the opposite CTRL branch.
                keep_index = df_exist.loc[df_exist["__use_ctrl"] != use_ctrl_flag].index
                existing_hds = existing_hds.loc[keep_index].copy()
        elif args.resume:
            print("ℹ️  HDS resume: existing grid lacks use_ctrl; cannot safely skip by CTRL state, recomputing missing points.")
            existing_hds = pd.DataFrame()

    def _lod_cache_tag(dist: int) -> str:
        compose = getattr(backend, "_compose_correlation_cache_tag", None)
        if callable(compose):
            return str(compose(f"d{int(dist)}um", context.corr_mode))
        return f"d{int(dist)}um"

    distance_jobs: List[tuple[int, List[int], float, str]] = []
    completed_cached = 0
    for dist in sorted(set(hds_distances)):
        lod_cache_tag = _lod_cache_tag(int(dist))
        lod_state = backend._lod_state_load(context.mode, float(dist), use_ctrl_flag, lod_cache_tag)
        lod_entry = lod_by_distance.get(dist)
        nm_candidates = backend._derive_hds_nm_values(lod_entry, lod_state, default_nm_list, nm_min_default, nm_max_default)
        if not nm_candidates:
            continue
        if existing_nm_by_dist:
            cached = existing_nm_by_dist.get(int(dist), set())
            if cached:
                remaining = [nm for nm in nm_candidates if int(round(nm)) not in cached]
                if not remaining:
                    if args.resume:
                        print(f"↩️  HDS resume: distance {dist}μm already complete; skipping.")
                    completed_cached += 1
                    continue
                if args.resume and len(remaining) != len(nm_candidates):
                    print(
                        f"↩️  HDS resume: distance {dist}μm has "
                        f"{len(nm_candidates) - len(remaining)} cached Nm; scheduling {len(remaining)} new points."
                    )
                nm_candidates = remaining
        lod_anchor_nm = float(lod_entry.get("lod_nm", float("nan"))) if lod_entry else float("nan")
        distance_jobs.append((dist, nm_candidates, lod_anchor_nm, lod_cache_tag))

    total_jobs = len(distance_jobs) + completed_cached
    print(
        f"ℹ️  HDS preflight: {len(lod_by_distance)} LoD anchor distance(s), "
        f"{completed_cached} cached distance(s), {len(distance_jobs)} distance job(s) scheduled."
    )
    _record_hds_note(
        context,
        "Hybrid HDS preflight completed",
        anchor_distances=sorted(lod_by_distance),
        cached_distances=completed_cached,
        scheduled_distances=[dist for dist, _, _, _ in distance_jobs],
        total_jobs=total_jobs,
        resume=bool(args.resume),
    )
    context.hds_jobs = total_jobs
    if context.hds_bar is not None and hasattr(context.pm, "update_total"):
        context.pm.update_total(
            key=context.hds_key,
            total=total_jobs,
            label="Hybrid HDS grid",
            kind="sweep",
            parent=context.mode_key,
        )
        if context.mode_bar is not None and context.mode_key is not None:
            context.pm.update_total(
                key=context.mode_key,
                total=context.ser_jobs + context.lod_jobs + context.dist_jobs + context.hds_jobs + context.device_jobs + context.isi_jobs,
                label=f"{context.mode} Mode",
                kind="mode",
                parent=context.overall_key,
            )
        if context.overall is not None and context.overall_key is not None:
            context.pm.update_total(
                key=context.overall_key,
                total=context.ser_jobs + context.lod_jobs + context.dist_jobs + context.hds_jobs + context.device_jobs + context.isi_jobs,
                label=f"Overall ({context.mode})",
                kind="overall",
            )
        if completed_cached > 0:
            context.hds_bar.update(completed_cached)

    pool = backend.global_pool.get_pool(max_workers=context.max_workers)
    hds_pending: Set[Future] = set()
    hds_futures: Dict[Future, int] = {}
    hds_rows: List[pd.DataFrame] = []

    for dist, nm_candidates, lod_anchor_nm, lod_cache_tag in distance_jobs:
        future = pool.submit(
            backend._compute_hds_distance,
            float(dist),
            cfg_hds_base,
            nm_candidates,
            context.seeds,
            args.progress,
            args.resume,
            args.debug_calibration,
            lod_cache_tag,
            lod_anchor_nm=lod_anchor_nm,
            correlation_mode=context.corr_mode,
        )
        hds_pending.add(future)
        hds_futures[future] = dist

    if args.resume and not distance_jobs and not existing_hds.empty:
        print(f"↩️  HDS resume: grid already complete for use_ctrl={use_ctrl_flag}; skipping recomputation.")

    for done_future in as_completed(list(hds_pending)):
        dist = hds_futures.pop(done_future, -1)
        if dist == -1:
            continue
        try:
            df_result = done_future.result()
        except Exception as exc:
            print(f"⚠️  HDS grid failed at distance {dist}: {exc}")
            df_result = None
        if context.hds_bar is not None:
            context.hds_bar.update(1)
        if isinstance(df_result, pd.DataFrame) and not df_result.empty:
            hds_rows.append(_with_hds_config_hashes(df_result, context, backend, lod_by_distance))

    if hds_rows or (args.resume and not existing_hds.empty):
        frames = []
        if not existing_hds.empty:
            frames.append(existing_hds)
        if hds_rows:
            frames.extend(hds_rows)
        grid = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        nm_key = "pipeline_Nm_per_symbol" if "pipeline_Nm_per_symbol" in grid.columns else "pipeline.Nm_per_symbol"
        subset_cols = ["distance_um", nm_key]
        if "use_ctrl" in grid.columns:
            subset_cols.append("use_ctrl")
        if "correlation_mode" in grid.columns:
            subset_cols.append("correlation_mode")
        grid = grid.drop_duplicates(subset=subset_cols, keep="last").sort_values(subset_cols)
        stage_results.atomic_write_csv(grid_csv, grid)
        print(f"✅ HDS grid saved to {grid_csv} ({len(grid)} rows)")
        _record_hds_note(
            context,
            "Hybrid HDS grid persisted",
            output=str(grid_csv),
            rows=int(len(grid)),
            recomputed_distances=len(hds_rows),
            cached_distances=completed_cached,
        )
    else:
        print("⚠️ HDS grid: no rows produced (skipping update).")
        _record_hds_note(
            context,
            "Hybrid HDS grid produced no rows",
            cached_distances=completed_cached,
            scheduled_distances=[dist for dist, _, _, _ in distance_jobs],
        )


def execute(context: AnalysisStageContext, backend: Any) -> None:
    """Run Stage 12 for a single modulation mode."""
    if context.mode != "Hybrid":
        print("[stage] Stage 12 (Hybrid HDS grid) is Hybrid-only; skipping this mode.")
        if context.hds_bar is not None:
            remaining = max(0, int(getattr(context.hds_bar, "total", 1) or 1) - int(getattr(context.hds_bar, "completed", 0)))
            if remaining > 0:
                context.hds_bar.update(remaining)
        close_progress(context.hds_bar)
        context.advance_manual_progress(f"{context.mode} - Hybrid HDS skipped")
        return

    context.pm.set_status(mode=context.mode, sweep="Hybrid HDS grid")
    lod_source = _ensure_lod_dataframe(context)
    lod_distances = []
    if not context.df_lod.empty and "distance_um" in context.df_lod.columns:
        try:
            lod_distances = sorted({int(float(value)) for value in context.df_lod["distance_um"].dropna().tolist()})
        except Exception:
            lod_distances = []
    print(
        f"ℹ️  Hybrid HDS source check: source={lod_source or 'none'}, "
        f"LoD rows={len(context.df_lod)}, distances={len(lod_distances)}."
    )
    _record_hds_note(
        context,
        "Hybrid HDS source check",
        lod_source=lod_source,
        lod_rows=int(len(context.df_lod)),
        lod_distances=lod_distances,
        resume=bool(context.args.resume),
    )
    if context.df_lod.empty:
        print("⚠️  Hybrid HDS grid skipped: no LoD outputs are available. Run Stage 2A first.")
        _record_hds_note(context, "Hybrid HDS skipped because no LoD outputs are available")
        if context.hds_bar is not None:
            remaining = max(0, int(getattr(context.hds_bar, "total", 1) or 1) - int(getattr(context.hds_bar, "completed", 0)))
            if remaining > 0:
                context.hds_bar.update(remaining)
        close_progress(context.hds_bar)
        context.advance_manual_progress(f"{context.mode} - Hybrid HDS skipped")
        return

    _run_hybrid_hds_grid(context, backend)

    close_progress(context.hds_bar)
    context.advance_manual_progress(f"{context.mode} - Hybrid HDS completed")


STAGE = core_stage(12, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
