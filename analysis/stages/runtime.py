"""Mutable per-mode context shared by core-stage executors.

The context carries resolved grids, paths, branch identity, progress handles,
and in-memory DataFrames between Stages 1--4 and 12. It does not choose physical
parameters; those must already be resolved by the backend so resume and direct
stage execution see the same configuration.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from analysis.common.stage_metadata import stage_metadata_payload


def _task_stage_payload(stage_ids: Sequence[int] | None = None, *, stage_id: int | None = None) -> Dict[str, object]:
    return dict(stage_metadata_payload(stage_id=stage_id, stage_ids=stage_ids))


class _StageScopedProgressManager:
    def __init__(
        self,
        pm: Any,
        *,
        default_stage_ids: Sequence[int] | None = None,
        key_stage_payloads: Optional[Dict[Any, Dict[str, object]]] = None,
    ) -> None:
        self._pm = pm
        self._default_stage_payload = _task_stage_payload(default_stage_ids or ())
        self._key_stage_payloads: Dict[Any, Dict[str, object]] = {
            key: dict(payload)
            for key, payload in (key_stage_payloads or {}).items()
            if payload
        }

    def _resolve_stage_payload(
        self,
        *,
        key: Any = None,
        parent: Any = None,
        stage_id: int | None = None,
        stage_ids: Sequence[int] | None = None,
    ) -> Dict[str, object]:
        explicit = _task_stage_payload(stage_ids, stage_id=stage_id)
        if explicit:
            return explicit
        if key is not None and key in self._key_stage_payloads:
            return dict(self._key_stage_payloads[key])
        if parent is not None and parent in self._key_stage_payloads:
            return dict(self._key_stage_payloads[parent])
        return dict(self._default_stage_payload)

    def _remember(self, key: Any, payload: Dict[str, object]) -> None:
        if key is None or not payload:
            return
        self._key_stage_payloads[key] = dict(payload)

    def task(
        self,
        total: int,
        description: str,
        parent: Any = None,
        key: Any = None,
        kind: Optional[str] = None,
        *,
        stage_id: int | None = None,
        stage_ids: Sequence[int] | None = None,
    ):
        stage_payload = self._resolve_stage_payload(
            key=key,
            parent=parent,
            stage_id=stage_id,
            stage_ids=stage_ids,
        )
        task = self._pm.task(
            total=total,
            description=description,
            parent=parent,
            key=key,
            kind=kind,
            **stage_payload,
        )
        self._remember(key, stage_payload)
        return task

    def update_total(
        self,
        key: Any,
        total: int,
        label: Optional[str] = None,
        kind: Optional[str] = None,
        parent: Any = None,
        *,
        stage_id: int | None = None,
        stage_ids: Sequence[int] | None = None,
    ) -> None:
        stage_payload = self._resolve_stage_payload(
            key=key,
            parent=parent,
            stage_id=stage_id,
            stage_ids=stage_ids,
        )
        self._pm.update_total(
            key=key,
            total=total,
            label=label,
            kind=kind,
            parent=parent,
            **stage_payload,
        )
        self._remember(key, stage_payload)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pm, name)


@dataclass
class AnalysisStageContext:
    """Per-mode stage state with explicit artifact and progress ownership."""

    args: argparse.Namespace
    mode: str
    canonical_mode: str
    cfg: Dict[str, Any]
    seeds: List[int]
    max_workers: int
    start_time: float
    results_dir: Path
    figures_dir: Path
    data_dir: Path
    suffix: str
    lod_results_path: Path
    lod_distance_grid: List[int]
    nm_values: List[Union[float, int]]
    use_ctrl_flag: bool
    corr_mode: str
    hierarchy_supported: bool
    pm: Any
    manual_total: int
    ser_jobs: int
    lod_jobs: int
    dist_jobs: int
    hds_jobs: int
    device_jobs: int
    isi_jobs: int
    distance_policy: str
    do_distance_metrics: bool
    do_isi: bool
    baseline_detection: Dict[str, Any]
    overall_key: Any = None
    overall: Any = None
    mode_key: Any = None
    mode_bar: Any = None
    ser_key: Any = None
    lod_key: Any = None
    dist_key: Any = None
    hds_key: Any = None
    device_key: Any = None
    isi_key: Any = None
    ser_bar: Any = None
    dist_bar: Any = None
    hds_bar: Any = None
    device_bar: Any = None
    overall_manual: Any = None
    force_lod_analytic: bool = False
    stage_ids: List[int] = field(default_factory=list)
    df_ser_nm: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_lod: pd.DataFrame = field(default_factory=pd.DataFrame)
    df_distance_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        self.stage_ids = self._active_stage_ids()
        key_stage_payloads = self._key_stage_payloads()
        if not isinstance(self.pm, _StageScopedProgressManager):
            self.pm = _StageScopedProgressManager(
                self.pm,
                default_stage_ids=self.stage_ids,
                key_stage_payloads=key_stage_payloads,
            )
        self._refresh_existing_progress_metadata()

    def _active_stage_ids(self) -> List[int]:
        active: list[int] = []
        if self.ser_jobs > 0 or self.ser_key is not None or self.ser_bar is not None:
            active.append(1)
        if self.lod_jobs > 0 or self.lod_key is not None or self.do_distance_metrics or self.dist_key is not None:
            active.append(2)
        if self.device_jobs > 0 or self.device_key is not None or self.device_bar is not None:
            active.append(3)
        if self.isi_jobs > 0 or self.isi_key is not None or self.do_isi:
            active.append(4)
        if self.hds_jobs > 0 or self.hds_key is not None or self.hds_bar is not None:
            active.append(12)
        return sorted(dict.fromkeys(active))

    def _key_stage_payloads(self) -> Dict[Any, Dict[str, object]]:
        payloads: Dict[Any, Dict[str, object]] = {}
        if self.overall_key is not None and self.stage_ids:
            payloads[self.overall_key] = _task_stage_payload(self.stage_ids)
        if self.mode_key is not None and self.stage_ids:
            payloads[self.mode_key] = _task_stage_payload(self.stage_ids)
        for key, stage_id in (
            (self.ser_key, 1),
            (self.lod_key, 2),
            (self.dist_key, 2),
            (self.device_key, 3),
            (self.isi_key, 4),
            (self.hds_key, 12),
        ):
            if key is not None:
                payloads[key] = _task_stage_payload(stage_id=stage_id)
        return payloads

    def _refresh_existing_progress_metadata(self) -> None:
        if not hasattr(self.pm, "update_total"):
            return
        overall_total = self.ser_jobs + self.lod_jobs + self.dist_jobs + self.hds_jobs + self.device_jobs + self.isi_jobs
        if self.overall is not None and self.overall_key is not None:
            self.pm.update_total(
                key=self.overall_key,
                total=overall_total,
                label=f"Overall ({self.mode})",
                kind="overall",
            )
        if self.mode_bar is not None and self.mode_key is not None:
            self.pm.update_total(
                key=self.mode_key,
                total=overall_total,
                label=f"{self.mode} Mode",
                kind="mode",
                parent=self.overall_key,
            )
        if self.ser_bar is not None and self.ser_key is not None:
            self.pm.update_total(
                key=self.ser_key,
                total=self.ser_jobs,
                label="SER vs Nm",
                kind="sweep",
                parent=self.mode_key,
            )
        if self.dist_bar is not None and self.dist_key is not None:
            self.pm.update_total(
                key=self.dist_key,
                total=self.dist_jobs,
                label="SER/SNR vs distance",
                kind="sweep",
                parent=self.mode_key,
            )
        if self.hds_bar is not None and self.hds_key is not None:
            self.pm.update_total(
                key=self.hds_key,
                total=self.hds_jobs,
                label="Hybrid HDS grid",
                kind="sweep",
                parent=self.mode_key,
            )
        if self.device_bar is not None and self.device_key is not None:
            self.pm.update_total(
                key=self.device_key,
                total=self.device_jobs,
                label="Device FoM sweeps",
                kind="sweep",
                parent=self.mode_key,
            )

    def ensure_manual_progress(self) -> Any:
        """Create a lightweight non-hierarchical progress row on demand."""
        if self.overall_manual is None:
            self.overall_manual = self.pm.task(total=self.manual_total, description=f"{self.mode} Progress")
        return self.overall_manual

    def advance_manual_progress(self, description: str) -> None:
        """Advance the shared non-GUI progress row by one stage."""
        if self.hierarchy_supported:
            return
        self.ensure_manual_progress().update(1, description=description)


def close_progress(bar: Any) -> None:
    """Close a progress item defensively."""
    if bar is None:
        return
    try:
        bar.close()
    except Exception:
        return
