"""Registry linking dashboard control panels to authoritative CLI parsers.

Adding a runner or stage panel requires an entry here and, when safe, a stage
passthrough mapping. Import failures are reported as unavailable controls rather
than breaking the rest of the dashboard.
"""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class ParserEntry:
    """Lazy reference to a module-level ``ArgumentParser`` factory."""
    label: str
    module_name: str
    builder_name: str
    description: str


PARSER_REGISTRY: dict[str, ParserEntry] = {
    "master": ParserEntry(
        label="Pipeline Runner",
        module_name="analysis.run_master",
        builder_name="build_argument_parser",
        description="Top-level pipeline orchestration flags, including ablation, concurrency, and runner passthrough controls.",
    ),
    "core": ParserEntry(
        label="Core Runner",
        module_name="analysis.core_analysis_backend",
        builder_name="build_argument_parser",
        description="Core-stage Monte Carlo, LoD, Hybrid HDS, device, and guard runner flags.",
    ),
    "stage8": ParserEntry(
        label="Stage 8",
        module_name="analysis.stages.stage08_sensitivity",
        builder_name="build_argument_parser",
        description="Suite-compatible sensitivity passthroughs for Stage 8 child runs.",
    ),
    "stage9": ParserEntry(
        label="Stage 9",
        module_name="analysis.stages.stage09_ts_suite",
        builder_name="build_argument_parser",
        description="Suite-compatible Ts sweep passthroughs for Stage 9 child runs.",
    ),
    "stage10": ParserEntry(
        label="Stage 10",
        module_name="analysis.studies.capacity_analysis",
        builder_name="build_argument_parser",
        description="Memoryless soft-MI information-retention controls.",
    ),
    "stage11": ParserEntry(
        label="Stage 11",
        module_name="analysis.plots.plot_hybrid_multidim_benchmarks",
        builder_name="build_argument_parser",
        description="Hybrid benchmark visualization controls.",
    ),
}

STAGE_TO_PARSER_KEY: dict[int, str] = {
    8: "stage8",
    9: "stage9",
    10: "stage10",
    11: "stage11",
}

# Parsers whose structured controls can be safely serialized through
# --stageN-extra-args for dashboard-launched pipeline runs.
STAGE_TO_LAUNCH_PASSTHROUGH_PARSER_KEY: dict[int, str] = {
    8: "stage8",
    9: "stage9",
    10: "stage10",
    11: "stage11",
}


def load_parser(key: str) -> Optional[argparse.ArgumentParser]:
    """Load and type-check a registered parser without caching module state."""
    entry = PARSER_REGISTRY.get(key)
    if entry is None:
        return None
    module = importlib.import_module(entry.module_name)
    builder = getattr(module, entry.builder_name, None)
    if not callable(builder):
        return None
    parser = builder()
    if not isinstance(parser, argparse.ArgumentParser):
        return None
    return parser
