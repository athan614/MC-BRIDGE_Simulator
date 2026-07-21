"""Shared executor contract for registered analysis stages.

An executor binds immutable catalog metadata to an in-process ``execute``
function and a CLI adapter. The scoped stage ID is attached to artifacts and
progress events, allowing new front ends to invoke stages without importing
their implementation details.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

from analysis.common.stage_metadata import scoped_stage_ids
from analysis.stages.catalog import STAGE_BY_ID, StageEntrypoint
from analysis.stages.shared import run_final_stage, run_master_stage

StageKind = Literal["core", "pipeline"]
StageExecuteFn = Callable[[Any, Any], None]
StageCliRunner = Callable[[Sequence[str] | None], int]


@dataclass(frozen=True)
class StageExecutor:
    """Immutable binding between stage metadata, implementation, and CLI."""

    entrypoint: StageEntrypoint
    kind: StageKind
    execute_fn: StageExecuteFn
    cli_runner: StageCliRunner

    @property
    def stage_id(self) -> int:
        return self.entrypoint.stage_id

    def execute(self, context: Any, backend: Any) -> None:
        """Execute in-process while attaching the stage ID to written artifacts."""
        with scoped_stage_ids(self.stage_id):
            self.execute_fn(context, backend)

    def run_cli(self, argv: Sequence[str] | None = None) -> int:
        """Run through the stage's public command-line adapter."""
        return self.cli_runner(argv)


def core_stage(stage_id: int, execute_fn: StageExecuteFn) -> StageExecutor:
    """Create a registered core-stage executor."""
    entrypoint = STAGE_BY_ID[int(stage_id)]

    def _run(argv: Sequence[str] | None = None) -> int:
        return run_final_stage(stage_id, argv=argv)

    return StageExecutor(
        entrypoint=entrypoint,
        kind="core",
        execute_fn=execute_fn,
        cli_runner=_run,
    )


def pipeline_stage(
    stage_id: int,
    execute_fn: StageExecuteFn,
    *,
    required_flags: Sequence[str] = (),
    remove_flags: Sequence[str] = (),
    studies: Sequence[str] = (),
) -> StageExecutor:
    """Create a registered pipeline-stage executor."""
    entrypoint = STAGE_BY_ID[int(stage_id)]

    def _run(argv: Sequence[str] | None = None) -> int:
        return run_master_stage(
            stage_id,
            argv=argv,
            required_flags=required_flags,
            remove_flags=remove_flags,
            studies=studies,
        )

    return StageExecutor(
        entrypoint=entrypoint,
        kind="pipeline",
        execute_fn=execute_fn,
        cli_runner=_run,
    )
