"""Stable stage interfaces for the MC-BRIDGE analysis registry.

Stage modules own orchestration and artifact contracts; numerical kernels stay
in the backend or study modules. Stage IDs are persisted in metadata and must
not be renumbered when the pipeline is extended.
"""

from analysis.stages.base import StageExecutor
from analysis.stages.catalog import (
    CORE_STAGE_IDS,
    STAGE_BY_ID,
    STAGE_ENTRYPOINTS,
    StageEntrypoint,
    is_core_stage,
    sort_stage_entries,
    sort_stage_ids,
    stage_display_code,
    stage_ui_sort_key,
)
from analysis.stages.pipeline_runtime import PipelineStageContext
from analysis.stages.registry import iter_stage_executors, load_stage_executor
from analysis.stages.runner import run_registered_stage

__all__ = [
    "CORE_STAGE_IDS",
    "STAGE_BY_ID",
    "STAGE_ENTRYPOINTS",
    "PipelineStageContext",
    "StageEntrypoint",
    "StageExecutor",
    "is_core_stage",
    "iter_stage_executors",
    "load_stage_executor",
    "run_registered_stage",
    "sort_stage_entries",
    "sort_stage_ids",
    "stage_display_code",
    "stage_ui_sort_key",
]
