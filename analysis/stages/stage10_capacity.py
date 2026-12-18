"""Stage 10: memoryless mutual-information receiver diagnostics.

The reported hard- and soft-decision values are operating-point MI estimates,
not diffusion-channel capacity or a finite-memory information rate. This stage
delegates estimation to ``capacity_analysis`` and records the assumptions with
its artifacts.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import sys
from typing import Sequence

from analysis.stages.base import pipeline_stage
from analysis.stages.pipeline_runtime import PipelineStageContext
from analysis.stages.shared import stage_extra_args


def execute(context: PipelineStageContext, backend) -> None:
    step_key = "study_capacity"
    if not context.has_step(step_key):
        return
    context.ensure_not_cancelled(step_key, "[stop] Master pipeline stopped by user")
    if not context.step_done(step_key):
        print()
        print("[study] Running the information-retention proxy analysis...")
        cmd = [sys.executable, "-u", "analysis/studies/capacity_analysis.py", "--progress", context.args.progress]
        modes_arg = getattr(context.args, "modes", None)
        if modes_arg:
            cmd.extend(["--modes", modes_arg])
        cmd.extend(["--ablation", context.args.ablation])
        isi_state = "on" if bool(getattr(context.args, "enable_isi", False)) else str(
            getattr(context.args, "baseline_isi", "off")
        ).strip().lower()
        if isi_state not in {"on", "off"}:
            isi_state = "off"
        cmd.extend(["--isi-state", isi_state])
        if context.args.resume and not context.args.reset:
            cmd.append("--resume")
        cmd.extend(stage_extra_args(context.args, 10))
        context.run_command(step_key, cmd, cancel_message="[stop] Master pipeline stopped by user")
        context.mark_done(step_key)
    context.complete_step(step_key)


STAGE = pipeline_stage(10, execute, studies=("capacity",))


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
