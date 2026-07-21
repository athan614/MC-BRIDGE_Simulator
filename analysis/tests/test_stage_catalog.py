"""Tests for release-stage registration and executor discovery."""

import importlib

from analysis.stages.base import StageExecutor
from analysis.stages.catalog import CORE_STAGE_IDS, STAGE_ENTRYPOINTS
from analysis.stages.manager import run_core_analysis, run_full_pipeline, run_stage
from analysis.stages.registry import iter_stage_executors, load_stage_executor


def test_stage_entrypoints_cover_public_release_pipeline() -> None:
    assert [entry.stage_id for entry in STAGE_ENTRYPOINTS] == [1, 2, 3, 4, 8, 9, 10, 11, 12]
    assert next(entry for entry in STAGE_ENTRYPOINTS if entry.stage_id == 11).title.endswith("(Experimental)")


def test_stage_entrypoints_import_cleanly() -> None:
    for entry in STAGE_ENTRYPOINTS:
        module = importlib.import_module(entry.module)
        assert callable(getattr(module, "main"))
        assert isinstance(getattr(module, "STAGE"), StageExecutor)


def test_core_stages_expose_execute_hooks() -> None:
    for entry in STAGE_ENTRYPOINTS:
        if entry.stage_id not in CORE_STAGE_IDS:
            continue
        module = importlib.import_module(entry.module)
        assert callable(getattr(module, "execute"))


def test_registered_post_simulation_execute_hooks_are_exposed() -> None:
    for module_name in (
        "analysis.stages.stage08_sensitivity",
        "analysis.stages.stage09_ts_suite",
        "analysis.stages.stage10_capacity",
        "analysis.stages.stage11_hybrid_benchmarks",
    ):
        module = importlib.import_module(module_name)
        assert callable(getattr(module, "execute"))


def test_registry_loads_all_registered_stage_executors() -> None:
    executors = list(iter_stage_executors())
    assert [executor.stage_id for executor in executors] == [1, 2, 3, 4, 8, 9, 10, 11, 12]
    assert all(isinstance(executor, StageExecutor) for executor in executors)


def test_load_stage_executor_matches_catalog_module() -> None:
    for entry in STAGE_ENTRYPOINTS:
        executor = load_stage_executor(entry.stage_id)
        assert executor.entrypoint == entry


def test_manager_entrypoints_are_callable() -> None:
    assert callable(run_core_analysis)
    assert callable(run_full_pipeline)
    assert callable(run_stage)
