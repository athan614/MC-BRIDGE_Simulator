"""Stage 8: physical, binding, device, and correlation sensitivity sweeps.

Each perturbation changes one declared parameter family around a common
operating point. Detector thresholds may be frozen for comparability, but noise
statistics are recomputed when the perturbed parameter affects them.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import argparse
import sys
from typing import Sequence

from analysis.stages.base import pipeline_stage
from analysis.stages.pipeline_runtime import PipelineStageContext
from analysis.stages.shared import stage_extra_args


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 8 master-pipeline passthroughs. "
            "Pipeline-level progress, logging, reset/resume, freeze calibration, and point-worker controls "
            "are handled by the parent runner."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--target-ser",
        type=float,
        default=0.01,
        help="Target SER for the Stage 8 LoD anchor search.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=4,
        help="Per-point seed count for Stage 8 sensitivity sweeps.",
    )
    parser.add_argument(
        "--seed-workers",
        type=int,
        default=0,
        help="Parallel workers for per-seed Stage 8 simulations (0 = auto P-core count, 1 = serial).",
    )
    parser.add_argument(
        "--enable-isi",
        action="store_true",
        help="Enable ISI during Stage 8 sensitivity sweeps.",
    )
    parser.add_argument(
        "--detector-mode",
        choices=["raw", "zscore", "whitened"],
        default=None,
        help="Detector mode override for the T/D/rho sensitivity sweeps.",
    )
    parser.add_argument(
        "--metric",
        choices=["lod", "snr", "ser"],
        default="snr",
        help="Metric for the Stage 8 sensitivity panels.",
    )
    parser.add_argument(
        "--dual-ctrl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Stage 8 sweeps with CTRL on and off (use --no-dual-ctrl for CTRL-on only).",
    )
    return parser


def _append_child_logging_flags(cmd: list[str], args: argparse.Namespace) -> None:
    if getattr(args, "no_log", False):
        cmd.append("--no-log")
        return
    logdir = getattr(args, "logdir", None)
    if logdir:
        cmd.extend(["--logdir", str(logdir)])
    if getattr(args, "fsync_logs", False):
        cmd.append("--fsync-logs")


def execute(context: PipelineStageContext, backend) -> None:
    step_key = "study_sensitivity"
    if not context.has_step(step_key):
        return
    context.ensure_not_cancelled(step_key, "[stop] Master pipeline stopped by user")
    if not context.step_done(step_key):
        print()
        print("[study] Running parameter sensitivity sweeps...")
        cmd = [sys.executable, "-u", "analysis/studies/sensitivity_study.py", "--progress", context.args.progress]
        if context.args.resume and not context.args.reset:
            cmd.append("--resume")
        if context.args.recalibrate:
            cmd.append("--force")
        if getattr(context.args, "freeze_calibration", False):
            cmd.append("--freeze-calibration")
        if context.args.point_workers is not None:
            cmd.extend(["--point-workers", str(context.args.point_workers)])
        _append_child_logging_flags(cmd, context.args)
        cmd.extend(stage_extra_args(context.args, 8))
        context.run_command(step_key, cmd, cancel_message="[stop] Master pipeline stopped by user")
        context.mark_done(step_key)
    context.complete_step(step_key)


STAGE = pipeline_stage(8, execute, studies=("sensitivity",))


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
