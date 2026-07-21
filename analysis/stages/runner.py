"""Run one registered stage through its public CLI contract.

The thin dispatcher is intentionally free of stage-specific branches; new
stages become runnable when their catalog entry and executor are registered.
"""

from __future__ import annotations

from typing import Sequence

from analysis.stages.registry import load_stage_executor


def run_registered_stage(stage_id: int, argv: Sequence[str] | None = None) -> int:
    """Run one registered stage by canonical id through its CLI adapter."""
    executor = load_stage_executor(stage_id)
    return executor.run_cli(argv=argv)
