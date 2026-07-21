"""Front-end-neutral helpers for stage and pipeline entry points.

This layer resolves requested stages and delegates to registered executors. It
contains no scientific defaults, which keeps CLI, dashboard, and future API
front ends consistent.
"""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from typing import Iterator, Sequence

from analysis.stages.catalog import STAGE_BY_ID
from analysis.stages.runner import run_registered_stage


@contextmanager
def _patched_argv(argv: Sequence[str] | None) -> Iterator[None]:
    original = list(sys.argv)
    if argv is not None:
        sys.argv = [original[0], *list(argv)]
    try:
        yield
    finally:
        sys.argv = original


def _call_main(module_name: str, argv: Sequence[str] | None = None) -> int:
    module = importlib.import_module(module_name)
    entry = getattr(module, "main")
    with _patched_argv(argv):
        result = entry()
    return int(result) if isinstance(result, int) else 0


def run_core_analysis(argv: Sequence[str] | None = None) -> int:
    """Run the core-stage backend through its module entrypoint."""
    return _call_main("analysis.core_analysis_backend", argv=argv)


def run_full_pipeline(argv: Sequence[str] | None = None) -> int:
    """Run the full multi-stage pipeline through the master entrypoint."""
    return _call_main("analysis.run_master", argv=argv)


def run_stage(stage_id: int, argv: Sequence[str] | None = None) -> int:
    """Run one registered stage by canonical registry id."""
    if int(stage_id) not in STAGE_BY_ID:
        raise KeyError(stage_id)
    return run_registered_stage(int(stage_id), argv=argv)
