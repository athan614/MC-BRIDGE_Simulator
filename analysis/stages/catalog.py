"""Canonical metadata and ordering for the release analysis stages.

Numeric IDs and codes are external identifiers: CSV sidecars, dashboard state,
and resume records persist them. Extend the catalog by adding a new ID; do not
reuse or renumber existing entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple


@dataclass(frozen=True)
class StageEntrypoint:
    """Human-readable metadata for a release-stage module."""

    stage_id: int
    slug: str
    title: str
    module: str
    backend: str
    description: str


STAGE_ENTRYPOINTS: Tuple[StageEntrypoint, ...] = (
    StageEntrypoint(
        stage_id=1,
        slug="ser-vs-nm",
        title="SER vs Nm",
        module="analysis.stages.stage01_ser_vs_nm",
        backend="analysis/run_core_stages.py --run-stages 1",
        description="Monte Carlo SER sweeps over released molecules per symbol.",
    ),
    StageEntrypoint(
        stage_id=2,
        slug="lod-vs-distance",
        title="LoD vs Distance",
        module="analysis.stages.stage02_lod_vs_distance",
        backend="analysis/run_core_stages.py --run-stages 2",
        description="Limit-of-detection search and validation across transport distance.",
    ),
    StageEntrypoint(
        stage_id=3,
        slug="device-fom",
        title="Device FoM",
        module="analysis.stages.stage03_device_fom",
        backend="analysis/run_core_stages.py --run-stages 3",
        description="OECT gm/C figure-of-merit sweeps and device-side ablations.",
    ),
    StageEntrypoint(
        stage_id=4,
        slug="guard-frontier",
        title="Guard Frontier (Experimental)",
        module="analysis.stages.stage04_guard_frontier",
        backend="analysis/run_core_stages.py --run-stages 4",
        description="Experimental guard-factor and ISI frontier sweeps; runtime can become extremely long.",
    ),
    StageEntrypoint(
        stage_id=8,
        slug="sensitivity",
        title="Sensitivity",
        module="analysis.stages.stage08_sensitivity",
        backend="analysis/run_master.py --run-stages 8 --studies sensitivity",
        description="Temperature, diffusion, binding, device, and correlation sensitivity sweeps.",
    ),
    StageEntrypoint(
        stage_id=9,
        slug="ts-sweep",
        title="Ts Sweep",
        module="analysis.stages.stage09_ts_suite",
        backend="analysis/run_pipeline.py --run-stages 9",
        description=(
            "Ts sweep orchestration for throughput-versus-ISI curves. "
            "Fixed-rho uses configured covariance values; calibration-rho is an explicit robustness check."
        ),
    ),
    StageEntrypoint(
        stage_id=10,
        slug="capacity",
        title="Information-retention proxy",
        module="analysis.stages.stage10_capacity",
        backend="analysis/run_master.py --run-stages 10 --studies capacity",
        description="Memoryless scalar soft-MI proxy dashboards and export tables.",
    ),
    StageEntrypoint(
        stage_id=11,
        slug="hybrid-benchmarks",
        title="Hybrid Benchmarks (Experimental)",
        module="analysis.stages.stage11_hybrid_benchmarks",
        backend="analysis/run_master.py --run-stages 11",
        description="Experimental Hybrid multidimensional benchmark figures and summaries.",
    ),
    StageEntrypoint(
        stage_id=12,
        slug="hybrid-hds-grid",
        title="Hybrid HDS Grid",
        module="analysis.stages.stage12_hybrid_hds",
        backend="analysis/run_core_stages.py --run-stages 12",
        description="Hybrid-only Nm x distance decision-surface grid anchored to Stage-2 LoD outputs.",
    ),
)

STAGE_BY_ID: Dict[int, StageEntrypoint] = {entry.stage_id: entry for entry in STAGE_ENTRYPOINTS}
CORE_STAGE_IDS = frozenset({1, 2, 3, 4, 12})

_STAGE_DISPLAY_CODES: Dict[int, str] = {
    2: "02A",
    12: "02B",
}

_STAGE_UI_ORDER: Dict[int, float] = {
    12: 2.5,
}


def is_core_stage(stage_id: int) -> bool:
    """Return whether a stage executes inside the core simulation runner."""
    return int(stage_id) in CORE_STAGE_IDS


def stage_display_code(stage_id: int) -> str:
    """Return the stable human-facing code used by documentation and the UI."""
    stage_id = int(stage_id)
    return _STAGE_DISPLAY_CODES.get(stage_id, f"{stage_id:02d}")


def stage_ui_sort_key(stage_id: int) -> tuple[float, int]:
    """Return the presentation order without changing persistent stage IDs."""
    stage_id = int(stage_id)
    return (_STAGE_UI_ORDER.get(stage_id, float(stage_id)), stage_id)


def sort_stage_ids(stage_ids: Iterable[int]) -> tuple[int, ...]:
    """Deduplicate stage IDs and order them for presentation."""
    return tuple(sorted({int(stage_id) for stage_id in stage_ids}, key=stage_ui_sort_key))


def sort_stage_entries(entries: Iterable[StageEntrypoint]) -> tuple[StageEntrypoint, ...]:
    """Order catalog entries using the same rule as stage ID lists."""
    return tuple(sorted(entries, key=lambda entry: stage_ui_sort_key(entry.stage_id)))
