"""Lazy loader for registered stage executors.

Entrypoint strings in the catalog are resolved only when requested. This keeps
optional plotting dependencies out of core-stage startup and gives extensions a
single discovery mechanism.
"""

from __future__ import annotations

import importlib
from typing import Iterable, Iterator

from analysis.stages.base import StageExecutor
from analysis.stages.catalog import STAGE_BY_ID, STAGE_ENTRYPOINTS, StageEntrypoint


def load_stage_module(stage_id: int):
    """Import the module named by a catalog entry."""
    entry = STAGE_BY_ID[int(stage_id)]
    return importlib.import_module(entry.module)


def load_stage_executor(stage_id: int) -> StageExecutor:
    """Load and validate a module's ``STAGE`` executor."""
    module = load_stage_module(stage_id)
    stage = getattr(module, "STAGE", None)
    if stage is None:
        raise AttributeError(f"{module.__name__} does not define STAGE")
    if not isinstance(stage, StageExecutor):
        raise TypeError(f"{module.__name__}.STAGE is not a StageExecutor")
    return stage


def iter_stage_executors(stage_ids: Iterable[int] | None = None) -> Iterator[StageExecutor]:
    """Yield executors in catalog order, or in caller-supplied order."""
    if stage_ids is None:
        for entry in STAGE_ENTRYPOINTS:
            yield load_stage_executor(entry.stage_id)
        return
    for stage_id in stage_ids:
        yield load_stage_executor(int(stage_id))


def get_stage_entrypoint(stage_id: int) -> StageEntrypoint:
    """Return immutable catalog metadata for one stage."""
    return STAGE_BY_ID[int(stage_id)]
