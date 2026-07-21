"""Runtime context for post-simulation pipeline stages.

The context centralizes subprocess execution, cancellation, logging, and
completion markers for registered post-simulation stages. A step is marked complete only after its
command succeeds and expected outputs exist; failed or cancelled work therefore
remains eligible for resume.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

from analysis.stages.runtime import _StageScopedProgressManager, _task_stage_payload


def _pipeline_step_stage_ids(step_key: str) -> List[int]:
    step_map = {
        "study_sensitivity": [8],
        "snr_ts": [9],
        "snr_panels": [9],
        "study_capacity": [10],
        "hybrid": [11],
    }
    return list(step_map.get(step_key, []))


def _pipeline_step_label(step_key: str) -> str:
    labels = {
        "study_sensitivity": "Stage 08 Sensitivity",
        "snr_ts": "Stage 09 Ts Sweeps",
        "snr_panels": "Stage 09 Summary Panels",
        "study_capacity": "Stage 10 Information Retention",
        "hybrid": "Stage 11 Hybrid Benchmarks (Experimental)",
    }
    return labels.get(step_key, step_key.replace("_", " ").title())


@dataclass
class PipelineStageContext:
    """Mutable execution state shared across release-pipeline stage modules."""

    args: argparse.Namespace
    pm: Any
    overall: Any
    sub: Dict[str, Any]
    state: Dict[str, Any]
    mode_list: List[str]
    isi_states: List[bool]
    use_isi_suffix: bool
    results_dir: Path
    project_root: Path
    master_cancelled: Any
    run_tracked: Callable[[List[str]], int]
    close_all_fn: Callable[[str | None], None]
    mark_done_fn: Callable[[str], None]
    stage_ids: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stage_ids = sorted(
            dict.fromkeys(stage_id for step in self.sub for stage_id in _pipeline_step_stage_ids(step))
        )
        key_stage_payloads: Dict[Any, Dict[str, object]] = {}
        if self.stage_ids:
            key_stage_payloads["overall"] = _task_stage_payload(self.stage_ids)
        for step_key in self.sub:
            step_stage_ids = _pipeline_step_stage_ids(step_key)
            if step_stage_ids:
                key_stage_payloads[("step", step_key)] = _task_stage_payload(step_stage_ids)
        if not isinstance(self.pm, _StageScopedProgressManager):
            self.pm = _StageScopedProgressManager(
                self.pm,
                default_stage_ids=self.stage_ids,
                key_stage_payloads=key_stage_payloads,
            )
        self._refresh_existing_progress_metadata()

    def _refresh_existing_progress_metadata(self) -> None:
        if not hasattr(self.pm, "update_total"):
            return
        if self.overall is not None:
            self.pm.update_total(
                key="overall",
                total=len(self.sub),
                label="Master Pipeline",
                kind="overall",
            )
        for step_key in self.sub:
            self.pm.update_total(
                key=("step", step_key),
                total=1,
                label=_pipeline_step_label(step_key),
                kind="step",
                parent="overall",
            )

    def has_step(self, step_key: str) -> bool:
        """Return whether the current stage selection created this step."""
        return step_key in self.sub

    def step_done(self, step_key: str) -> bool:
        """Return whether resume state marks the selected step complete."""
        return bool(self.args.resume and self.state.get(step_key, {}).get("done"))

    def close_all(self, step_key: str | None = None) -> None:
        """Close progress resources through the master runner's callback."""
        self.close_all_fn(step_key)

    def mark_done(self, step_key: str) -> None:
        """Persist completion through the master runner's state writer."""
        self.mark_done_fn(step_key)

    def complete_step(self, step_key: str) -> None:
        """Advance progress after successful output validation."""
        if step_key not in self.sub:
            return
        self.sub[step_key].update(1)
        self.sub[step_key].close()
        self.overall.update(1)

    def ensure_not_cancelled(
        self,
        step_key: str | None = None,
        message: str = "Master pipeline stopped by user",
    ) -> None:
        """Raise the conventional exit code 130 after cooperative cancellation."""
        if self.master_cancelled.is_set():
            self.close_all(step_key)
            print(message)
            raise SystemExit(130)

    def handle_rc(
        self,
        step_key: str,
        rc: int,
        *,
        cancel_message: str = "Master pipeline stopped by user",
    ) -> int:
        """Translate child return codes into pipeline cancellation or failure."""
        if rc == 130:
            self.close_all(step_key)
            print(cancel_message)
            raise SystemExit(130)
        if rc != 0:
            self.close_all(step_key)
            raise SystemExit(rc)
        return rc

    def run_command(
        self,
        step_key: str,
        cmd: List[str],
        *,
        cancel_message: str = "Master pipeline stopped by user",
    ) -> int:
        """Run one tracked child command under the pipeline failure contract."""
        self.ensure_not_cancelled(step_key, cancel_message)
        rc = self.run_tracked(cmd)
        return self.handle_rc(step_key, rc, cancel_message=cancel_message)
