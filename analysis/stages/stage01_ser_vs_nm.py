"""Stage 1: symbol error ratio versus released molecules per symbol.

This executor assembles the Nm grid, zero-signal noise baseline, and Monte Carlo
sweep for one modulation/CTRL branch. Numerical simulation and threshold reuse
remain in the core backend; this module owns only stage ordering and artifacts.
Existing rows are reused only after the backend validates their configuration
and branch metadata.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from typing import Any, Sequence

import pandas as pd

from analysis.services import stage_results
from analysis.services.calibration import calibration_seeds_for_evaluation
from analysis.stages.base import core_stage
from analysis.stages.runtime import AnalysisStageContext, close_progress


def execute(context: AnalysisStageContext, backend: Any) -> None:
    """Run Stage 1 for a single modulation mode."""
    args = context.args
    cfg = context.cfg
    mode = context.mode
    data_dir = context.data_dir
    suffix = context.suffix
    use_ctrl_flag = bool(cfg["pipeline"].get("use_control_channel", True))
    context.use_ctrl_flag = use_ctrl_flag

    ser_csv, ser_csv_branch, ser_csv_other = stage_results.stage_csv_paths("ser", data_dir, mode, suffix, use_ctrl_flag)
    ser_results_path = ser_csv if not args.ablation_parallel else ser_csv_branch
    existing_ser_branch = stage_results.ensure_ablation_branch(
        "ser",
        ser_csv,
        ser_csv_branch,
        use_ctrl_flag,
        bool(args.resume),
        stage_results.dedupe_ser_dataframe,
    )

    print("\n1. Running SER vs. Nm sweep...")

    if mode in ["CSK", "Hybrid"]:
        print(f"\n📊 Initial calibration for {mode} mode...")
        # The IDs 0..9, as the sweep's own calibration, unless an evaluation seed uses one.
        cal_seeds = calibration_seeds_for_evaluation(context.seeds, 10)
        calibration_bar = None
        if context.hierarchy_supported:
            calibration_bar = context.pm.task(
                total=1,
                description="Detector calibration",
                parent=context.mode_key,
                key=("sweep", mode, "SER_calibration"),
                kind="calibration",
            )
            calibration_bar.update(0)
        initial_thresholds = backend.calibrate_thresholds(
            cfg,
            cal_seeds,
            recalibrate=False,
            save_to_file=True,
            verbose=args.debug_calibration,
        )
        if calibration_bar:
            remaining = max(0, 1 - int(getattr(calibration_bar, "completed", 0) or 0))
            if remaining:
                calibration_bar.update(remaining)
            close_progress(calibration_bar)
        print("✅ Calibration complete")
        backend._apply_thresholds_into_cfg(cfg, initial_thresholds)

    context.df_ser_nm = backend.run_sweep(
        cfg,
        context.seeds,
        "pipeline.Nm_per_symbol",
        context.nm_values,
        f"SER vs Nm ({mode})",
        progress_mode=args.progress,
        persist_csv=ser_csv_branch,
        resume=args.resume,
        debug_calibration=args.debug_calibration,
        pm=context.pm,
        sweep_key=context.ser_key if context.hierarchy_supported else None,
        parent_key=context.mode_key if context.hierarchy_supported else None,
        recalibrate=args.recalibrate,
    )
    close_progress(context.ser_bar)

    branch_combined = stage_results.update_branch_csv(
        "ser",
        ser_csv_branch,
        [context.df_ser_nm] if not context.df_ser_nm.empty else [],
        use_ctrl_flag,
        stage_results.dedupe_ser_dataframe,
        existing_ser_branch,
    )
    if not args.ablation_parallel:
        stage_results.merge_branch_csv(ser_csv, [ser_csv_branch, ser_csv_other], stage_results.dedupe_ser_dataframe)

    if args.ablation_parallel:
        print(f"✅ SER vs Nm results saved to {ser_results_path} (branch; canonical merge deferred)")
    else:
        print(f"✅ SER vs Nm results saved to {ser_results_path}")
    context.advance_manual_progress(f"{mode} - SER vs Nm completed")

    if args.ser_refine:
        try:
            df_ser_all = (
                stage_results.read_current_transport_csv(ser_results_path)
                if ser_results_path.exists()
                else context.df_ser_nm
            )
            refine_candidates = backend._auto_refine_nm_points_from_df(
                df_ser_all,
                target=float(args.ser_target),
                extra_points=int(args.ser_refine_points),
            )
            if refine_candidates:
                desired_ctrl = bool(cfg["pipeline"].get("use_control_channel", True))
                done = stage_results.load_completed_values(ser_results_path, "pipeline_Nm_per_symbol", desired_ctrl)
                refine_candidates = [nm for nm in refine_candidates if stage_results.canonical_value_key(nm) not in done]

            if refine_candidates:
                print(f"🔎 SER auto-refine around {args.ser_target:.2%}: {refine_candidates}")
                ser_refine_key = ("sweep", mode, "SER_refine")
                df_refined = backend.run_sweep(
                    cfg,
                    context.seeds,
                    "pipeline.Nm_per_symbol",
                    [float(nm) for nm in refine_candidates],
                    f"SER refine near {args.ser_target:.2%} ({mode})",
                    progress_mode=args.progress,
                    persist_csv=ser_csv_branch,
                    resume=args.resume,
                    debug_calibration=args.debug_calibration,
                    pm=context.pm,
                    sweep_key=ser_refine_key if context.hierarchy_supported else None,
                    parent_key=context.mode_key if context.hierarchy_supported else None,
                    recalibrate=args.recalibrate,
                )
                stage_results.update_branch_csv(
                    "ser",
                    ser_csv_branch,
                    [df_refined],
                    use_ctrl_flag,
                    stage_results.dedupe_ser_dataframe,
                )
                if not args.ablation_parallel:
                    stage_results.merge_branch_csv(ser_csv, [ser_csv_branch, ser_csv_other], stage_results.dedupe_ser_dataframe)
                    print(f"✅ SER auto-refine appended; CSV updated: {ser_csv}")
                else:
                    print(f"✅ SER auto-refine appended; branch updated: {ser_csv_branch.name}")
            else:
                print("ℹ️  SER auto-refine: no bracket found or all refine Nm already present.")
        except stage_results.SupersededRowsArchiveError:
            # The table was left unchanged because the rows it would drop could not be kept.
            raise
        except Exception as exc:
            print(f"⚠️  SER auto-refine failed: {exc}")

    if not context.df_ser_nm.empty:
        nm_col = "pipeline_Nm_per_symbol" if "pipeline_Nm_per_symbol" in context.df_ser_nm.columns else "pipeline.Nm_per_symbol"
        cols_to_show = [column for column in [nm_col, "ser", "snr_db", "use_ctrl"] if column in context.df_ser_nm.columns]
        print(f"\nSER vs Nm Results (head) for {mode}:")
        print(context.df_ser_nm[cols_to_show].head().to_string(index=False))

    if mode == "CSK" and (args.nt_pairs or ""):
        backend.run_csk_nt_pair_sweeps(args, cfg, context.seeds, context.nm_values)

    context.force_lod_analytic = args.lod_analytic_noise or args.analytic_noise_all
    if args.analytic_noise_all:
        print("ℹ️  Skipping zero-signal noise sweep: analytic noise forced.")
    else:
        backend.run_zero_signal_noise_analysis(
            cfg=cfg,
            mode=mode,
            args=args,
            nm_values=context.nm_values,
            lod_distance_grid=context.lod_distance_grid,
            seeds=context.seeds,
            data_dir=data_dir,
            suffix=suffix,
            pm=context.pm,
            hierarchy_supported=context.hierarchy_supported,
            mode_key=context.mode_key,
        )

    det_cfg = cfg.setdefault("detection", {})
    if context.baseline_detection.get("decision_window_policy") is not None:
        det_cfg["decision_window_policy"] = context.baseline_detection["decision_window_policy"]
    if context.baseline_detection.get("decision_window_fraction") is not None:
        det_cfg["decision_window_fraction"] = context.baseline_detection["decision_window_fraction"]
    if context.baseline_detection.get("decision_window_anchor") is not None:
        det_cfg["decision_window_anchor"] = context.baseline_detection["decision_window_anchor"]


STAGE = core_stage(1, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
