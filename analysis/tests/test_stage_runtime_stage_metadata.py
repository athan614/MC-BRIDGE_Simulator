"""Tests for stage metadata propagation through analysis and pipeline runtime contexts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis.stages.pipeline_runtime import PipelineStageContext
from analysis.stages.runtime import AnalysisStageContext


class _FakeBar:
    def __init__(self) -> None:
        self.completed = 0

    def update(self, n: int = 1, description: str | None = None) -> None:
        self.completed += n

    def close(self) -> None:
        return


class _FakeProgressManager:
    def __init__(self) -> None:
        self.task_calls: list[dict[str, object]] = []
        self.update_total_calls: list[dict[str, object]] = []

    def task(self, total: int, description: str, parent=None, key=None, kind=None, **kwargs):
        self.task_calls.append(
            {
                "total": total,
                "description": description,
                "parent": parent,
                "key": key,
                "kind": kind,
                **kwargs,
            }
        )
        return _FakeBar()

    def update_total(self, key, total, label=None, kind=None, parent=None, **kwargs) -> None:
        self.update_total_calls.append(
            {
                "key": key,
                "total": total,
                "label": label,
                "kind": kind,
                "parent": parent,
                **kwargs,
            }
        )


def test_analysis_stage_context_reannotates_existing_tasks_and_scopes_children() -> None:
    fake_pm = _FakeProgressManager()
    context = AnalysisStageContext(
        args=argparse.Namespace(),
        mode="Hybrid",
        canonical_mode="Hybrid",
        cfg={},
        seeds=[1, 2],
        max_workers=2,
        start_time=0.0,
        results_dir=Path("."),
        figures_dir=Path("."),
        data_dir=Path("."),
        suffix="",
        lod_results_path=Path("lod.csv"),
        lod_distance_grid=[65],
        nm_values=[100],
        use_ctrl_flag=True,
        corr_mode="none",
        hierarchy_supported=True,
        pm=fake_pm,
        manual_total=4,
        ser_jobs=10,
        lod_jobs=20,
        dist_jobs=5,
        hds_jobs=3,
        device_jobs=7,
        isi_jobs=0,
        distance_policy="auto",
        do_distance_metrics=True,
        do_isi=False,
        baseline_detection={},
        overall_key=("overall", "Hybrid"),
        overall=_FakeBar(),
        mode_key=("mode", "Hybrid"),
        mode_bar=_FakeBar(),
        ser_key=("sweep", "Hybrid", "SER_vs_Nm"),
        lod_key=("sweep", "Hybrid", "LoD_vs_distance"),
        dist_key=("sweep", "Hybrid", "SER_SNR_vs_distance"),
        hds_key=("sweep", "Hybrid", "HybridHDS"),
        device_key=("sweep", "Hybrid", "DeviceFoM"),
        ser_bar=_FakeBar(),
        dist_bar=_FakeBar(),
        hds_bar=_FakeBar(),
        device_bar=_FakeBar(),
        df_ser_nm=pd.DataFrame(),
        df_lod=pd.DataFrame(),
        df_distance_metrics=pd.DataFrame(),
    )

    assert context.stage_ids == [1, 2, 3, 12]
    by_key = {call["key"]: call for call in fake_pm.update_total_calls}
    assert by_key[("overall", "Hybrid")]["stage_ids"] == [1, 2, 3, 12]
    assert by_key[("mode", "Hybrid")]["stage_ids"] == [1, 2, 3, 12]
    assert by_key[("sweep", "Hybrid", "SER_vs_Nm")]["stage_id"] == 1
    assert by_key[("sweep", "Hybrid", "SER_SNR_vs_distance")]["stage_id"] == 2
    assert by_key[("sweep", "Hybrid", "DeviceFoM")]["stage_id"] == 3
    assert by_key[("sweep", "Hybrid", "HybridHDS")]["stage_id"] == 12

    context.ensure_manual_progress()
    context.pm.task(
        total=5,
        description="LoD distance worker",
        key=("dist", "Hybrid", "LoD", 65.0),
        parent=context.lod_key,
        kind="dist",
    )

    assert fake_pm.task_calls[-2]["stage_ids"] == [1, 2, 3, 12]
    assert fake_pm.task_calls[-1]["stage_id"] == 2


def test_pipeline_stage_context_reannotates_steps_and_scopes_children() -> None:
    fake_pm = _FakeProgressManager()
    context = PipelineStageContext(
        args=argparse.Namespace(resume=False),
        pm=fake_pm,
        overall=_FakeBar(),
        sub={"study_sensitivity": _FakeBar(), "snr_ts": _FakeBar()},
        state={},
        mode_list=["Hybrid"],
        isi_states=[False],
        use_isi_suffix=False,
        results_dir=Path("."),
        project_root=Path("."),
        master_cancelled=type("CancelToken", (), {"is_set": lambda self: False})(),
        run_tracked=lambda cmd: 0,
        close_all_fn=lambda step_key=None: None,
        mark_done_fn=lambda step_key: None,
    )

    assert context.stage_ids == [8, 9]
    by_key = {call["key"]: call for call in fake_pm.update_total_calls}
    assert by_key["overall"]["stage_ids"] == [8, 9]
    assert by_key[("step", "study_sensitivity")]["stage_id"] == 8
    assert by_key[("step", "snr_ts")]["stage_id"] == 9

    context.pm.task(
        total=2,
        description="Ts summary child",
        key=("step-child", "snr_ts"),
        parent=("step", "snr_ts"),
        kind="mode",
    )

    assert fake_pm.task_calls[-1]["stage_id"] == 9
