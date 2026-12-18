"""Stage 4: intersymbol-interference and guard-frontier analysis.

Guard factor is dimensionless, symbol period is in seconds, and effective
throughput is reported in bit/s. The frontier selects among simulated candidates
only; it does not extrapolate beyond the configured guard or distance grid.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import math
from copy import deepcopy
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.services import stage_results
from analysis.services.calibration import calibration_seeds_for_evaluation
from analysis.stages.base import core_stage
from analysis.stages.runtime import AnalysisStageContext, close_progress


def isi_anchor_probe_seeds(seeds: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Return the evaluation seeds of the ISI anchor probe and the seeds its thresholds are fitted on.

    The probe evaluates the first three seeds. Its calibration keeps the IDs
    0..3 unless a probe seed uses one of them; then it uses derived IDs that no
    probe seed uses.
    """
    probe_seeds = [int(seed) for seed in list(seeds)[: min(3, len(seeds))]]
    return probe_seeds, calibration_seeds_for_evaluation(probe_seeds, 4)


def execute(context: AnalysisStageContext, backend: Any) -> None:
    """Run Stage 4 for a single modulation mode."""
    args = context.args
    cfg = context.cfg
    mode = context.mode
    data_dir = context.data_dir
    suffix = context.suffix

    stage4_distances = backend.resolve_stage4_distance_grid(cfg, context.lod_distance_grid, context.df_lod)
    print(
        "⚠️  Stage 4 Guard Frontier is experimental. "
        "Large distances, long Ts, or dense guard grids can run for a very long time; use guard/Ts caps when iterating."
    )
    stage4_policy = cfg.get("analysis", {}).get("stage4_symbol_period_policy", None)
    if stage4_policy:
        cfg["pipeline"]["symbol_period_policy"] = str(stage4_policy).strip()
    analysis_cfg = cfg.get("analysis", {})

    stage4_guard_max_ts = analysis_cfg.get("stage4_guard_max_ts", None)
    if stage4_guard_max_ts is None:
        stage4_guard_max_ts = analysis_cfg.get("ts_cap_s", None)
    try:
        stage4_guard_max_ts = float(stage4_guard_max_ts) if stage4_guard_max_ts is not None else None
    except (TypeError, ValueError):
        stage4_guard_max_ts = None
    explicit_guard_max_ts = bool(cfg.get("_guard_max_ts_explicit", False))
    if stage4_guard_max_ts is not None and stage4_guard_max_ts > 0 and not explicit_guard_max_ts:
        current_guard_max_ts = float(cfg.get("_guard_max_ts", 0.0) or 0.0)
        if not (current_guard_max_ts and current_guard_max_ts > 0):
            cfg["_guard_max_ts"] = float(stage4_guard_max_ts)

    if context.do_isi:
        print("\n3. Running ISI trade-off sweep (guard factor)…")

    nm_ref = None
    lod_found = False
    ctrl_flag = bool(cfg["pipeline"].get("use_control_channel", True))
    d_ref = backend._resolve_anchor_distance(
        cfg,
        context.df_lod,
        fallback_distances=stage4_distances,
        use_ctrl=ctrl_flag,
        override_keys=("isi_anchor_distance_um", "anchor_distance_um"),
    )
    lod_canonical_path = data_dir / f"lod_vs_distance_{mode.lower()}{suffix}.csv"
    lod_anchor_path = context.lod_results_path if context.lod_results_path.exists() else lod_canonical_path
    if not lod_anchor_path.exists() and lod_canonical_path.exists():
        lod_anchor_path = lod_canonical_path
    if lod_anchor_path.exists():
        df_lod_all = stage_results.read_current_transport_csv(lod_anchor_path)
        df_lod_all = stage_results.filter_dataframe_by_correlation_mode(df_lod_all, context.corr_mode)
        if "use_ctrl" in df_lod_all.columns:
            df_lod_all = df_lod_all[df_lod_all["use_ctrl"] == bool(cfg["pipeline"].get("use_control_channel", True))]
        if {"distance_um", "lod_nm"}.issubset(df_lod_all.columns):
            dist_numeric = pd.to_numeric(df_lod_all["distance_um"], errors="coerce")
            lod_numeric = pd.to_numeric(df_lod_all["lod_nm"], errors="coerce")
            valid_mask = dist_numeric.notna() & lod_numeric.notna()
            if valid_mask.any():
                dist_numeric = dist_numeric[valid_mask]
                lod_numeric = lod_numeric[valid_mask]
                d_anchor = d_ref if d_ref is not None else float(np.median(dist_numeric))
                nearest_idx = (dist_numeric - float(d_anchor)).abs().idxmin()
                nm_ref = float(lod_numeric.loc[nearest_idx])
                if math.isfinite(nm_ref) and nm_ref > 0:
                    lod_found = True

    if d_ref is None:
        d_ref = int(cfg["pipeline"].get("distance_um", 50))
    if nm_ref is None:
        nm_ref = float(cfg["pipeline"].get("Nm_per_symbol", 2000.0))

    fixed_nm = analysis_cfg.get("stage4_fixed_nm", None)
    if fixed_nm is not None:
        try:
            fixed_nm_val = float(fixed_nm)
        except (TypeError, ValueError):
            fixed_nm_val = float("nan")
        if math.isfinite(fixed_nm_val) and fixed_nm_val > 0:
            nm_ref = fixed_nm_val
            lod_found = True

    if not lod_found:
        fallback_nm = float(cfg["pipeline"].get("Nm_per_symbol", 2000.0))
        anchor_label = f"{d_ref:.0f}um" if d_ref is not None else "unknown"
        ctrl_label = "CTRL-on" if ctrl_flag else "CTRL-off"
        source_hint = str(lod_anchor_path) if lod_anchor_path.exists() else "missing LoD CSV"
        print(
            f"⚠️  Stage-4: LoD not found for anchor {anchor_label} ({ctrl_label}); "
            f"falling back to Nm_per_symbol={fallback_nm:.0f}. Source: {source_hint}. "
            "Run Stage-2 or set analysis.stage4_fixed_nm to pin Nm."
        )

    cfg["pipeline"]["distance_um"] = d_ref
    cfg["pipeline"]["Nm_per_symbol"] = nm_ref

    symbol_period = backend.calculate_dynamic_symbol_period(d_ref, cfg)
    min_win = backend._enforce_min_window(cfg, symbol_period)
    cfg["pipeline"]["symbol_period_s"] = symbol_period
    cfg["pipeline"]["time_window_s"] = max(cfg["pipeline"].get("time_window_s", 0.0), min_win)
    cfg.setdefault("detection", {})["decision_window_s"] = min_win
    cfg["pipeline"]["enable_isi"] = True
    cfg["_cal_enable_isi"] = True
    cfg.setdefault("analysis", {})["collect_isi_metrics"] = True
    cfg["collect_isi_metrics"] = True

    tradeoff_seq_len = analysis_cfg.get(
        "stage4_tradeoff_sequence_length",
        cfg["pipeline"].get("sequence_length", args.sequence_length),
    )
    try:
        tradeoff_seq_len = int(tradeoff_seq_len)
    except (TypeError, ValueError):
        tradeoff_seq_len = None
    if tradeoff_seq_len is not None and tradeoff_seq_len > 0:
        cfg["pipeline"]["sequence_length"] = tradeoff_seq_len

    backend._apply_sweep_param(cfg, "pipeline.guard_factor", cfg["pipeline"].get("guard_factor", 0.1))

    guard_values_candidates_raw = analysis_cfg.get(
        "stage4_guard_values_tradeoff",
        analysis_cfg.get("stage4_guard_values", None),
    )
    guard_values_candidates_raw = backend._coerce_float_sequence(guard_values_candidates_raw)
    if not guard_values_candidates_raw:
        guard_values_candidates_raw = [-0.75, -0.5, -0.33, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    allow_negative_guard = bool(analysis_cfg.get("stage4_allow_negative_guard", False))
    guard_values_candidates_raw = backend._filter_stage4_guard_values(guard_values_candidates_raw, allow_negative_guard)
    if not guard_values_candidates_raw:
        guard_values_candidates_raw = [0.0, 0.25, 0.5, 1.0]

    guard_values_candidates: List[float] = []
    for g_val in guard_values_candidates_raw:
        g_eff = max(float(g_val), -0.95)
        if g_eff not in guard_values_candidates:
            guard_values_candidates.append(g_eff)
    guard_values_tradeoff_raw = list(guard_values_candidates)

    guard_pairs = []
    for g_val in guard_values_candidates:
        cfg_probe = deepcopy(cfg)
        cfg_probe["pipeline"]["guard_factor"] = g_val
        ts_est = backend.calculate_dynamic_symbol_period(d_ref, cfg_probe)
        guard_pairs.append((g_val, ts_est))

    guard_max_ts = float(cfg.get("_guard_max_ts", 0.0))
    if guard_max_ts > 0.0:
        allowed_ts_pairs = [(g, ts) for g, ts in guard_pairs if ts <= guard_max_ts]
        skipped_ts_pairs = [(g, ts) for g, ts in guard_pairs if ts > guard_max_ts]
        guard_pairs = allowed_ts_pairs
        if skipped_ts_pairs:
            preview = ", ".join(f"g={g:.1f}(Ts={ts:.1f}s)" for g, ts in skipped_ts_pairs[:5])
            more = "..." if len(skipped_ts_pairs) > 5 else ""
            print(f"⚠️  ISI trade-off: skipping guard factors {preview}{more} at d={d_ref:.0f}um (Ts limit {guard_max_ts:.1f}s).")
    else:
        warn_pairs = [(g, ts) for g, ts in guard_pairs if ts > 900.0]
        if warn_pairs:
            g_warn, ts_warn = warn_pairs[0]
            print(f"⚠️  ISI trade-off: guard {g_warn:.1f} gives Ts={ts_warn:.1f}s at d={d_ref:.0f}um; consider --guard-max-ts to cap runtime.")

    allowed_pairs, skipped_samples, samples_cap = backend._calculate_guard_sampling_load(cfg, guard_pairs)
    if skipped_samples and samples_cap > 0:
        preview = ", ".join(
            f"g={g:.1f}(Ts={ts:.1f}s, ~{total/1e6:.1f}M samples)"
            for g, ts, total in skipped_samples[:5]
        )
        more = "..." if len(skipped_samples) > 5 else ""
        cap_desc = f"{samples_cap/1e6:.1f}M"
        print(f"⚠️  ISI trade-off: skipping guard factors {preview}{more} at d={d_ref:.0f}um (>~{cap_desc} samples per seed).")

    guard_values = [g for g, _, _ in allowed_pairs]
    if not guard_values:
        print("⚠️  ISI trade-off skipped: no guard factors within runtime limits.")
        context.isi_jobs = 0
    else:
        context.isi_jobs = len(guard_values) * len(context.seeds)

    isi_anchor_mode = str(analysis_cfg.get("stage4_isi_anchor_mode", analysis_cfg.get("isi_anchor_mode", "target_ser"))).lower()
    anchor_enabled = isi_anchor_mode not in ("fixed", "fixed_nm", "off", "none", "false", "0")
    if anchor_enabled and guard_values:
        probe_guard = max(guard_values) if guard_values else max(float(cfg["pipeline"].get("guard_factor", 0.1)), -0.95)
        target_ser = float(cfg.get("analysis", {}).get("isi_target_ser", 0.01))
        nm_cap_default = float(cfg.get("pipeline", {}).get("lod_nm_max", 1e6))
        nm_cap = float(cfg.get("analysis", {}).get("isi_nm_cap", nm_cap_default))
        if not (math.isfinite(nm_cap) and nm_cap > 0.0):
            nm_cap = nm_cap_default
        probe_seeds, probe_cal_seeds = isi_anchor_probe_seeds(context.seeds)

        def _probe_ser_at_nm(nm_val: float) -> float:
            cfg_probe = deepcopy(cfg)
            cfg_probe["_cal_enable_isi"] = True
            cfg_probe["collect_isi_metrics"] = True
            cfg_probe["pipeline"]["Nm_per_symbol"] = nm_val
            backend._apply_sweep_param(cfg_probe, "pipeline.guard_factor", probe_guard)
            # A calibration error stops the probe: without thresholds for this point
            # the probe would decide with the thresholds already in the configuration.
            thresholds = backend.calibrate_thresholds_cached(cfg_probe, probe_cal_seeds, args.recalibrate)
            backend._apply_thresholds_into_cfg(cfg_probe, thresholds)
            total_err = 0
            total_sym = 0
            for seed in probe_seeds:
                result = backend.run_single_instance(cfg_probe, int(seed), attach_isi_meta=True)
                if result is None:
                    continue
                total_err += int(result.get("errors", 0))
                total_sym += int(cfg_probe["pipeline"].get("sequence_length", 0))
            if total_sym <= 0:
                return float("nan")
            return float(total_err / total_sym)

        nm_candidate = nm_ref
        ser_probe = _probe_ser_at_nm(nm_candidate)
        while math.isfinite(ser_probe) and ser_probe > target_ser and nm_candidate < nm_cap:
            nm_next = min(nm_cap, nm_candidate * 2.0)
            if nm_next <= nm_candidate:
                break
            nm_candidate = nm_next
            ser_probe = _probe_ser_at_nm(nm_candidate)
        if math.isfinite(ser_probe):
            print(f"   ISI anchor: Nm={nm_candidate:.0f}, g={probe_guard:.2f}, SER~{ser_probe:.3g}")
            if ser_probe > target_ser and nm_candidate >= nm_cap:
                print(f"⚠️  ISI anchor: target SER={target_ser:.2%} not reached at Nm cap {nm_cap:.0f}; consider raising analysis.isi_nm_cap.")
        else:
            print("   ISI anchor: probe SER unavailable, keeping Nm reference.")
        nm_ref = nm_candidate
        cfg["pipeline"]["Nm_per_symbol"] = nm_ref

    isi_csv, isi_csv_branch, isi_csv_other = stage_results.stage_csv_paths("isi", data_dir, mode, suffix, ctrl_flag)
    isi_results_path = isi_csv if not args.ablation_parallel else isi_csv_branch
    existing_isi_branch = stage_results.ensure_ablation_branch(
        "isi",
        isi_csv,
        isi_csv_branch,
        ctrl_flag,
        bool(args.resume),
        stage_results.dedupe_isi_dataframe,
    )
    context.isi_key = ("sweep", mode, "ISI_tradeoff")
    context.pm.set_status(mode=mode, sweep="ISI trade-off")
    isi_bar = None
    if context.hierarchy_supported:
        isi_bar = context.pm.task(
            total=context.isi_jobs,
            description="ISI trade-off (guard)",
            parent=context.mode_key,
            key=context.isi_key,
            kind="sweep",
        )

    if guard_values:
        df_isi = backend.run_sweep(
            cfg,
            context.seeds,
            "pipeline.guard_factor",
            guard_values,
            f"ISI trade-off ({mode})",
            progress_mode=args.progress,
            persist_csv=isi_csv_branch,
            resume=args.resume,
            debug_calibration=args.debug_calibration,
            pm=context.pm,
            sweep_key=context.isi_key if context.hierarchy_supported else None,
            parent_key=context.mode_key if context.hierarchy_supported else None,
            recalibrate=args.recalibrate,
        )
    else:
        df_isi = pd.DataFrame()

    close_progress(isi_bar)
    isi_branch_combined = stage_results.update_branch_csv(
        "isi",
        isi_csv_branch,
        [df_isi],
        ctrl_flag,
        stage_results.dedupe_isi_dataframe,
        existing_isi_branch,
    )
    if not args.ablation_parallel:
        stage_results.merge_branch_csv(isi_csv, [isi_csv_branch, isi_csv_other], stage_results.dedupe_isi_dataframe)

    try:
        df_isi_merged = (
            stage_results.read_current_transport_csv(isi_results_path)
            if isi_results_path.exists()
            else pd.DataFrame()
        )
    except Exception:
        df_isi_merged = pd.DataFrame()
    df_isi_merged = stage_results.filter_dataframe_by_correlation_mode(df_isi_merged, context.corr_mode)
    if not df_isi_merged.empty and "use_ctrl" in df_isi_merged.columns:
        df_isi_merged = df_isi_merged[df_isi_merged["use_ctrl"] == ctrl_flag]

    if not isi_branch_combined.empty:
        merged_note = ""
        if not df_isi_merged.empty:
            merged_note = f"; {'branch' if args.ablation_parallel else 'merged'} total {len(df_isi_merged)}"
        target_label = "branch" if args.ablation_parallel else "canonical"
        print(f"✅ ISI trade-off saved to {isi_results_path} ({len(isi_branch_combined)} points{merged_note}; {target_label} {isi_results_path.name})")
    elif not df_isi_merged.empty:
        status_label = "branch" if args.ablation_parallel else "merged"
        print(f"↩️  ISI trade-off already up-to-date for use_ctrl={ctrl_flag} ({status_label} total {len(df_isi_merged)})")
    else:
        print(f"⚠️  No ISI trade-off data to save for use_ctrl={ctrl_flag}")
    context.advance_manual_progress(f"{mode} - ISI Trade-off completed")

    if mode.lower() == "hybrid":
        print("\n4. Generating Hybrid ISI-distance grid for 2D visualization…")
        guard_grid = backend._coerce_float_sequence(analysis_cfg.get("stage4_guard_values_grid", None))
        if not guard_grid:
            guard_grid = np.round(np.linspace(-0.75, 1.0, 10), 2).tolist()
        guard_grid = backend._filter_stage4_guard_values(guard_grid, allow_negative_guard)
        if not guard_grid:
            guard_grid = np.round(np.linspace(0.0, 1.0, 6), 2).tolist()
        backend._write_hybrid_isi_distance_grid(
            cfg_base=cfg,
            distances_um=[float(d) for d in stage4_distances],
            guard_grid=guard_grid,
            out_csv=data_dir / "isi_grid_hybrid.csv",
            seeds=context.seeds,
            pm=context.pm,
            parent_key=context.mode_key if context.hierarchy_supported else None,
            ablation_parallel=bool(getattr(args, "ablation_parallel", False)),
            resume=bool(args.resume),
        )
    else:
        print(f"\n4. Hybrid ISI-distance grid not written: it is computed for Hybrid only (mode {mode}).")

    try:
        frontier_values_raw = analysis_cfg.get("stage4_guard_values_frontier", None)
        guard_values_frontier = backend._coerce_float_sequence(frontier_values_raw)
        if not guard_values_frontier:
            frontier_count = analysis_cfg.get("stage4_frontier_guard_count", 6)
            try:
                frontier_count = int(frontier_count) if frontier_count is not None else None
            except (TypeError, ValueError):
                frontier_count = None
            if frontier_count:
                guard_values_frontier = backend._downsample_guard_values(guard_values_tradeoff_raw, frontier_count)
            else:
                guard_values_frontier = list(guard_values_tradeoff_raw)
        guard_values_frontier = backend._filter_stage4_guard_values(guard_values_frontier, allow_negative_guard)
        if not guard_values_frontier:
            guard_values_frontier = [0.0, 0.5, 1.0]
        guard_values_frontier = [max(float(g), -0.95) for g in guard_values_frontier]
        backend._run_guard_frontier(
            cfg,
            context.seeds,
            mode,
            data_dir,
            suffix,
            context.df_lod,
            [float(d) for d in stage4_distances],
            [float(g) for g in guard_values_frontier],
            args,
            pm=context.pm,
            mode_key=context.mode_key if context.hierarchy_supported else None,
        )
    except Exception as exc:
        print(f"⚠️  Guard frontier sweep skipped: {exc}")


STAGE = core_stage(4, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
