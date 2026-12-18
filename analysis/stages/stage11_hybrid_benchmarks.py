"""Stage 11: Hybrid decision, charge-separation, and throughput benchmarks.

The stage renders derived HDS, QNSI, and IRT metrics from existing simulation
artifacts. These receiver-design diagnostics are kept distinct from capacity
and experimental-validation claims.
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
    if not context.has_step("hybrid"):
        return
    context.ensure_not_cancelled("hybrid", "Master pipeline stopped by user")
    if not context.step_done("hybrid"):
        hybrid_script = "analysis/plots/plot_hybrid_multidim_benchmarks.py"
        if not (backend.project_root / hybrid_script).is_file():
            print("Hybrid benchmark script not found")
            raise SystemExit(2)
        cmd = [sys.executable, "-u", hybrid_script]
        if context.args.realistic_onsi:
            cmd.append("--realistic-onsi")
        cmd.extend(stage_extra_args(context.args, 11))
        context.run_command("hybrid", cmd)
        context.mark_done("hybrid")
    context.complete_step("hybrid")


STAGE = pipeline_stage(11, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
