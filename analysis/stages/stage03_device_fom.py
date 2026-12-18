"""Stage 3: OECT device figure-of-merit parameter sweeps.

Transconductance is represented in siemens and total capacitance in farads in
the configuration and CSV data. The stage delegates device perturbations to the
backend and preserves the nominal operating point for comparison.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from typing import Any, Sequence

from analysis.stages.base import core_stage
from analysis.stages.runtime import AnalysisStageContext, close_progress


def execute(context: AnalysisStageContext, backend: Any) -> None:
    """Run Stage 3 for a single modulation mode."""
    try:
        backend._run_device_fom_sweeps(
            context.cfg,
            context.seeds,
            context.mode,
            context.data_dir,
            context.suffix,
            context.df_lod,
            context.args.resume,
            context.args,
            pm=context.pm,
            mode_key=context.mode_key if context.hierarchy_supported else None,
            device_key=context.device_key if context.hierarchy_supported else None,
            device_bar=context.device_bar if context.hierarchy_supported else None,
        )
    except Exception as exc:
        print(f"⚠️  Device FoM sweep skipped: {exc}")
    close_progress(context.device_bar)
    context.advance_manual_progress(f"{context.mode} - Device FoM completed")


STAGE = core_stage(3, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
