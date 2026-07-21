"""Tests for progress aggregation and stage-status presentation."""

import json

import pytest

from analysis.dashboard import progress_view
from analysis.dashboard.progress_view import (
    clear_progress_state_cache,
    current_stage,
    flowchart_html,
    load_progress_state,
    recent_results,
    run_progress_summary,
    stage_statuses,
    stage_task_breakdown,
)


def test_progress_state_aggregates_tasks_and_stage_statuses(tmp_path) -> None:
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {"type": "set_status", "timestamp": 2.0, "mode": "Hybrid", "sweep": "LoD vs distance"},
        {
            "type": "create_task",
            "timestamp": 3.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD vs distance",
            "kind": "sweep",
            "parent": ["mode", "Hybrid"],
            "parent_id": '["mode", "Hybrid"]',
        },
        {
            "type": "update_task",
            "timestamp": 4.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 4,
            "label": "LoD vs distance",
        },
        {
            "type": "create_task",
            "timestamp": 5.0,
            "key": ["sweep", "Hybrid", "DeviceFoM"],
            "key_id": '["sweep", "Hybrid", "DeviceFoM"]',
            "total": 6,
            "label": "Device FoM sweeps",
            "kind": "sweep",
            "parent": ["mode", "Hybrid"],
            "parent_id": '["mode", "Hybrid"]',
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)

    assert progress.status_mode == "Hybrid"
    assert progress.status_sweep == "LoD vs distance"
    assert progress.event_count == len(events)

    stages = stage_statuses(progress, [2, 3], running=True)
    assert stages[0].stage_id == 2
    assert stages[0].status == "running"
    assert stages[0].progress == 0.4
    assert stages[1].stage_id == 3
    assert stages[1].status in {"queued", "pending"}
    assert current_stage(stages).stage_id == 2


def test_load_progress_state_skips_malformed_events_without_breaking_replay(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    lines = [
        json.dumps({"type": "session_start", "timestamp": ["bad"], "session_meta": {"modes": ["Bad"]}}),
        "{not-json",
        json.dumps(["not", "an", "event"]),
        json.dumps(
            {
                "type": "create_task",
                "timestamp": 2.0,
                "key": ["sweep", "Hybrid", "Bad"],
                "key_id": "bad-task",
                "total": ["bad"],
                "label": "LoD vs distance",
            }
        ),
        json.dumps({"type": "session_start", "timestamp": 3.0, "session_meta": {"modes": ["Hybrid"]}}),
        json.dumps(
            {
                "type": "create_task",
                "timestamp": 4.0,
                "key": ["sweep", "Hybrid", "LoD"],
                "key_id": '["sweep", "Hybrid", "LoD"]',
                "total": 10,
                "label": "LoD vs distance",
                "kind": "sweep",
            }
        ),
        json.dumps(
            {
                "type": "update_task",
                "timestamp": 5.0,
                "key": ["sweep", "Hybrid", "LoD"],
                "key_id": '["sweep", "Hybrid", "LoD"]',
                "inc": 4,
            }
        ),
    ]
    progress_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    progress = load_progress_state(progress_path)
    stages = stage_statuses(progress, [2], running=True)

    assert progress.event_count == 3
    assert progress.session_meta == {"modes": ["Hybrid"]}
    assert len(progress.warnings) == 2
    assert all("Skipped malformed progress event" in warning for warning in progress.warnings)
    assert "bad-task" not in progress.tasks
    assert progress.tasks['["sweep", "Hybrid", "LoD"]'].completed == 4
    assert stages[0].status == "running"


def test_load_progress_state_handles_file_disappearing_between_stat_and_open(tmp_path, monkeypatch) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    progress_path.write_text(json.dumps({"type": "session_start", "timestamp": 1.0}) + "\n", encoding="utf-8")

    def disappearing_open(self, *args, **kwargs):
        raise FileNotFoundError("gone")

    monkeypatch.setattr(progress_view.Path, "open", disappearing_open)

    progress = load_progress_state(progress_path)

    assert progress.event_count == 0


def test_stage_statuses_report_partial_tasks_incomplete_after_stop() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    task = TaskSnapshot(
        key_id='["sweep","Hybrid","LoD"]',
        label="LoD vs distance",
        total=10,
        completed=4,
        key=["sweep", "Hybrid", "LoD"],
        updated_at=20.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"lod": task}})()

    stages = stage_statuses(progress, [2, 3], running=False)

    stage2 = next(stage for stage in stages if stage.stage_id == 2)
    stage3 = next(stage for stage in stages if stage.stage_id == 3)
    assert task.status == "running"
    assert stage2.status == "incomplete"
    assert stage2.progress == 0.4
    assert stage3.status == "idle"
    assert current_stage(stages).stage_id == 2
    html = flowchart_html(stage2)
    assert 'class="mcvd-flow-node is-incomplete"' in html
    assert 'class="mcvd-flow-node is-running"' not in html


def test_stopped_run_marks_next_unstarted_stage_incomplete() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    task = TaskSnapshot(
        key_id='["sweep","Hybrid","SER"]',
        label="SER vs Nm",
        total=10,
        completed=10,
        key=["sweep", "Hybrid", "SER"],
        closed=True,
    )
    progress = type("P", (), {"tasks": {"ser": task}})()

    stages = stage_statuses(progress, [1, 2], running=False)
    summary = run_progress_summary(stages, running=False)

    assert stages[0].status == "completed"
    assert stages[1].status == "incomplete"
    assert summary.status == "incomplete"
    assert summary.focus_stage_id == 2


def test_early_stopped_run_without_task_events_marks_first_stage_incomplete() -> None:
    progress = type("P", (), {"tasks": {}})()

    stages = stage_statuses(progress, [1, 2], running=False)
    summary = run_progress_summary(stages, running=False)

    assert stages[0].status == "incomplete"
    assert stages[1].status == "idle"
    assert summary.status == "incomplete"
    assert summary.focus_stage_id == 1


def test_stage_progress_peak_is_weighted_by_task_size() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    small_done = TaskSnapshot(
        key_id='["small"]',
        label="Small setup",
        total=1,
        completed=1,
        stage_ids=(2,),
        key=["small"],
        closed=True,
    )
    large_pending = TaskSnapshot(
        key_id='["large"]',
        label="LoD distance batch",
        total=100,
        completed=0,
        stage_ids=(2,),
        key=["large"],
    )
    progress = type("P", (), {"tasks": {"small": small_done, "large": large_pending}})()

    stage = stage_statuses(progress, [2], running=True)[0]

    assert stage.progress == pytest.approx(1 / 101)


def test_progress_replay_keeps_task_progress_monotonic_when_total_increases(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {
            "type": "create_task",
            "timestamp": 1.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep","Hybrid","LoD"]',
            "total": 10,
            "label": "LoD vs distance",
            "kind": "sweep",
        },
        {
            "type": "update_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep","Hybrid","LoD"]',
            "inc": 8,
        },
        {
            "type": "create_task",
            "timestamp": 3.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep","Hybrid","LoD"]',
            "total": 20,
            "label": "LoD vs distance",
            "kind": "sweep",
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)
    task = progress.tasks['["sweep","Hybrid","LoD"]']
    stage = stage_statuses(progress, [2], running=True)[0]

    assert task.progress == 0.8
    assert stage.progress == 0.8


def test_stage_statuses_ignore_aggregate_tasks_in_stage_progress() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    overall = TaskSnapshot(
        key_id='["overall","Hybrid"]',
        label="Overall (Hybrid)",
        total=100,
        completed=10,
        stage_ids=(1, 2),
        kind="overall",
        updated_at=30.0,
        created_at=10.0,
    )
    mode = TaskSnapshot(
        key_id='["mode","Hybrid"]',
        label="Hybrid mode",
        total=100,
        completed=10,
        stage_ids=(1, 2),
        kind="mode",
        updated_at=30.0,
        created_at=10.0,
    )
    stage1_task = TaskSnapshot(
        key_id='["sweep","Hybrid","SER"]',
        label="SER vs Nm",
        total=10,
        completed=5,
        stage_ids=(1,),
        kind="sweep",
        updated_at=40.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"overall": overall, "mode": mode, "ser": stage1_task}})()

    stage1 = stage_statuses(progress, [1], running=True)[0]

    assert stage1.status == "running"
    assert stage1.progress == 0.5
    assert stage1.subtitle == "1 task"
    assert stage_task_breakdown(stage1) == [stage1_task]


def test_pipeline_step_tasks_count_as_stage_work() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    overall = TaskSnapshot(
        key_id="overall",
        label="Master Pipeline",
        total=1,
        completed=0,
        stage_ids=(8,),
        kind="overall",
        updated_at=30.0,
        created_at=10.0,
    )
    step = TaskSnapshot(
        key_id='["step","study_sensitivity"]',
        label="Stage 08 Sensitivity",
        total=1,
        completed=0,
        stage_ids=(8,),
        kind="step",
        key=["step", "study_sensitivity"],
        parent_id="overall",
        updated_at=30.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"overall": overall, "sensitivity": step}})()

    stage8 = stage_statuses(progress, [8], running=True)[0]

    assert stage8.status == "running"
    assert stage8.progress == 0.0
    assert stage8.subtitle == "1 task"
    assert stage_task_breakdown(stage8) == [step]


def test_stage1_ser_calibration_task_matches_stage_without_explicit_metadata() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    calibration = TaskSnapshot(
        key_id='["sweep","Hybrid","SER_calibration"]',
        label="Detector calibration",
        total=1,
        completed=1,
        kind="calibration",
        key=["sweep", "Hybrid", "SER_calibration"],
        closed=True,
    )
    progress = type("P", (), {"tasks": {"calibration": calibration}})()

    stage1 = stage_statuses(progress, [1], running=False)[0]

    assert stage1.status == "completed"
    assert stage1.progress == 1.0
    assert stage_task_breakdown(stage1) == [calibration]


def test_stage_statuses_use_leaf_tasks_for_nested_stage_progress() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    parent = TaskSnapshot(
        key_id='["sweep","Hybrid","LoD"]',
        label="LoD vs distance",
        total=100,
        completed=0,
        stage_ids=(2,),
        kind="sweep",
        key=["sweep", "Hybrid", "LoD"],
        updated_at=20.0,
        created_at=10.0,
    )
    child_a = TaskSnapshot(
        key_id='["dist","Hybrid","LoD",50.0]',
        label="LoD @ 50 um",
        total=10,
        completed=10,
        stage_ids=(2,),
        kind="dist",
        parent_id='["sweep","Hybrid","LoD"]',
        key=["dist", "Hybrid", "LoD", 50.0],
        updated_at=40.0,
        created_at=10.0,
        closed=True,
    )
    child_b = TaskSnapshot(
        key_id='["dist","Hybrid","LoD",75.0]',
        label="LoD @ 75 um",
        total=10,
        completed=4,
        stage_ids=(2,),
        kind="dist",
        parent_id='["sweep","Hybrid","LoD"]',
        key=["dist", "Hybrid", "LoD", 75.0],
        updated_at=50.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"parent": parent, "a": child_a, "b": child_b}})()

    stage2 = stage_statuses(progress, [2], running=True)[0]

    assert stage2.status == "running"
    assert stage2.progress == 0.7
    assert [task.label for task in stage_task_breakdown(stage2)] == ["LoD @ 75 um", "LoD vs distance", "LoD @ 50 um"]


def test_worker_only_stage1_activity_marks_stage_running() -> None:
    from analysis.dashboard.progress_view import ProgressState

    progress = ProgressState(
        workers={
            "worker:1": (
                "Worker 01",
                "Stage 01 SER | Hybrid | CTRL on | Nm=1000 | seed=1",
            )
        }
    )

    stages = stage_statuses(progress, [1, 2], running=True)
    stage1 = next(stage for stage in stages if stage.stage_id == 1)

    assert stage1.status == "running"
    assert stage1.progress == 0.0
    assert stage1.subtitle == "Active worker"


def test_worker_only_stage2_lod_activity_marks_stage_running() -> None:
    from analysis.dashboard.progress_view import ProgressState

    progress = ProgressState(
        workers={
            "worker:1": (
                "Worker 01",
                "Stage 02 LoD | Hybrid | CTRL on | d=50 um",
            )
        }
    )

    stages = stage_statuses(progress, [1, 2, 3], running=True)
    stage2 = next(stage for stage in stages if stage.stage_id == 2)

    assert stage2.status == "running"
    assert stage2.progress == 0.0
    assert stage2.subtitle == "Active worker"


def test_multiple_worker_only_stage_activity_marks_multiple_stages_running() -> None:
    from analysis.dashboard.progress_view import ProgressState

    progress = ProgressState(
        workers={
            "worker:1": (
                "Worker 01",
                "Stage 01 SER | Hybrid | CTRL on | Nm=1000 | seed=1",
            ),
            "worker:2": (
                "Worker 02",
                "Stage 02 LoD | Hybrid | CTRL on | d=50 um",
            ),
        }
    )

    stages = stage_statuses(progress, [1, 2], running=True)

    assert [(stage.stage_id, stage.status) for stage in stages] == [(1, "running"), (2, "running")]
    assert all(stage.progress == 0.0 for stage in stages)


def test_explicit_running_tasks_keep_multiple_stages_running() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    stage1_task = TaskSnapshot(
        key_id="stage1",
        label="background stage 1",
        total=10,
        completed=0,
        stage_ids=(1,),
        kind="sweep",
        updated_at=20.0,
        created_at=10.0,
    )
    stage2_task = TaskSnapshot(
        key_id="stage2",
        label="background stage 2",
        total=10,
        completed=0,
        stage_ids=(2,),
        kind="sweep",
        updated_at=21.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"stage1": stage1_task, "stage2": stage2_task}})()

    stages = stage_statuses(progress, [1, 2], running=True)

    assert next(stage for stage in stages if stage.stage_id == 1).status == "running"
    assert next(stage for stage in stages if stage.stage_id == 2).status == "running"


def test_running_parent_with_queued_child_keeps_stage_running() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot

    parent = TaskSnapshot(
        key_id='["sweep","Hybrid","LoD"]',
        label="LoD vs distance",
        total=100,
        completed=0,
        stage_ids=(2,),
        kind="sweep",
        key=["sweep", "Hybrid", "LoD"],
        updated_at=20.0,
        created_at=10.0,
    )
    child = TaskSnapshot(
        key_id='["dist","Hybrid","LoD",50.0]',
        label="LoD @ 50 um",
        total=10,
        completed=0,
        stage_ids=(2,),
        kind="dist",
        parent_id='["sweep","Hybrid","LoD"]',
        key=["dist", "Hybrid", "LoD", 50.0],
        updated_at=10.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"parent": parent, "child": child}})()

    stage2 = stage_statuses(progress, [2], running=True)[0]

    assert parent.status == "running"
    assert child.status == "queued"
    assert stage2.status == "running"
    assert stage2.progress == 0.0


def test_completed_stage_is_not_kept_running_by_stale_worker_label() -> None:
    from analysis.dashboard.progress_view import ProgressState, TaskSnapshot

    completed_task = TaskSnapshot(
        key_id="stage1",
        label="SER vs Nm",
        total=10,
        completed=10,
        stage_ids=(1,),
        kind="sweep",
        closed=True,
    )
    progress = ProgressState(
        tasks={"stage1": completed_task},
        workers={"worker:1": ("Worker 01", "Stage 01 SER | Hybrid | CTRL on | Nm=1000 | seed=1")},
    )

    stage1 = stage_statuses(progress, [1], running=True)[0]

    assert stage1.status == "completed"
    assert stage1.progress == 1.0


def test_current_stage_prefers_most_recent_running_stage() -> None:
    from analysis.dashboard.progress_view import StageStatus, TaskSnapshot

    older_task = TaskSnapshot(key_id="stage1", label="SER vs Nm", total=10, completed=4, updated_at=10.0, created_at=1.0)
    newer_task = TaskSnapshot(key_id="stage2", label="LoD vs distance", total=10, completed=2, updated_at=30.0, created_at=2.0)

    stages = [
        StageStatus(stage_id=1, title="SER vs Nm", status="running", progress=0.4, subtitle="1 task", tasks=[older_task]),
        StageStatus(stage_id=2, title="LoD vs Distance", status="running", progress=0.2, subtitle="1 task", tasks=[newer_task]),
    ]

    assert current_stage(stages).stage_id == 2


def test_run_progress_summary_reports_overall_running_progress() -> None:
    from analysis.dashboard.progress_view import StageStatus, TaskSnapshot

    completed_task = TaskSnapshot(key_id="stage1", label="SER vs Nm", total=10, completed=10)
    running_task = TaskSnapshot(key_id="stage2", label="LoD vs distance", total=10, completed=4)
    stages = [
        StageStatus(stage_id=1, title="SER vs Nm", status="completed", progress=1.0, subtitle="1 task", tasks=[completed_task]),
        StageStatus(stage_id=2, title="LoD vs Distance", status="running", progress=0.4, subtitle="1 task", tasks=[running_task]),
        StageStatus(stage_id=3, title="Device FoM", status="pending", progress=0.0, subtitle="queued", tasks=[]),
    ]

    summary = run_progress_summary(stages, running=True)

    assert summary.status == "running"
    assert summary.progress == (1.0 + 0.4 + 0.0) / 3.0
    assert summary.completed_stages == 1
    assert summary.running_stages == 1
    assert summary.waiting_stages == 1
    assert summary.focus_stage_id == 2
    assert "02A LoD vs Distance is running." == summary.detail


def test_run_progress_summary_reports_queued_before_first_task() -> None:
    from analysis.dashboard.progress_view import StageStatus

    stages = [
        StageStatus(stage_id=1, title="SER vs Nm", status="queued", progress=0.0, subtitle="waiting", tasks=[]),
        StageStatus(stage_id=2, title="LoD vs Distance", status="pending", progress=0.0, subtitle="waiting", tasks=[]),
    ]

    summary = run_progress_summary(stages, running=True)

    assert summary.status == "queued"
    assert summary.progress == 0.0
    assert summary.waiting_stages == 2
    assert summary.focus_stage_id == 1


def test_run_progress_summary_reports_finalizing_before_session_stop() -> None:
    from analysis.dashboard.progress_view import StageStatus, TaskSnapshot

    completed_task = TaskSnapshot(key_id="stage1", label="SER vs Nm", total=10, completed=10, closed=True)
    stages = [
        StageStatus(stage_id=1, title="SER vs Nm", status="completed", progress=1.0, subtitle="1 task", tasks=[completed_task]),
    ]

    summary = run_progress_summary(stages, running=True, session_stopped=False)

    assert summary.status == "finalizing"
    assert summary.progress == 1.0
    assert "finalizing outputs" in summary.detail


def test_run_progress_summary_reports_completed_after_session_stop() -> None:
    from analysis.dashboard.progress_view import StageStatus, TaskSnapshot

    completed_task = TaskSnapshot(key_id="stage1", label="SER vs Nm", total=10, completed=10, closed=True)
    stages = [
        StageStatus(stage_id=1, title="SER vs Nm", status="completed", progress=1.0, subtitle="1 task", tasks=[completed_task]),
    ]

    summary = run_progress_summary(stages, running=True, session_stopped=True)

    assert summary.status == "completed"
    assert summary.detail == "All selected stages have completed."


def test_load_progress_state_captures_run_completion_summary(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    summary = {
        "status": "completed",
        "completed": [{"name": "simulate_ctrl_off"}],
        "finalized": [{"name": "ablation_csv_merge", "mode": "Hybrid"}],
        "outputs": [{"path": "results/data/ser_vs_nm_hybrid.csv"}],
    }
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {"type": "run_completion_summary", "timestamp": 2.0, "summary": summary},
        {"type": "session_stop", "timestamp": 3.0},
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)

    assert progress.completion_summary == summary
    assert progress.stopped_at == 3.0


def test_pipeline_step_task_does_not_activate_unrelated_stage_by_label() -> None:
    from analysis.dashboard.progress_view import StageStatus, TaskSnapshot, stage_statuses

    task = TaskSnapshot(
        key_id='["step","snr_ts"]',
        label="Stage 09 | Hybrid Ts sweep",
        total=1,
        completed=0,
        key=["step", "snr_ts"],
        updated_at=20.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"a": task}})()

    stages = stage_statuses(progress, [9, 11], running=True)

    stage9 = next(stage for stage in stages if stage.stage_id == 9)
    stage11 = next(stage for stage in stages if stage.stage_id == 11)
    assert stage9.status == "running"
    assert stage11.status in {"queued", "pending"}


def test_stage4_isi_task_does_not_activate_unrelated_stage() -> None:
    from analysis.dashboard.progress_view import TaskSnapshot, stage_statuses

    task = TaskSnapshot(
        key_id='["sweep","Hybrid","ISI"]',
        label="ISI trade-off",
        total=1,
        completed=0,
        key=["sweep", "Hybrid", "ISI trade-off"],
        updated_at=20.0,
        created_at=10.0,
    )
    progress = type("P", (), {"tasks": {"a": task}})()

    stages = stage_statuses(progress, [4, 8], running=True)

    stage4 = next(stage for stage in stages if stage.stage_id == 4)
    stage8 = next(stage for stage in stages if stage.stage_id == 8)
    assert stage4.status == "running"
    assert stage8.status in {"queued", "pending"}


def test_explicit_progress_stage_id_overrides_label_inference(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["plot", "hybrid"],
            "key_id": '["plot","hybrid"]',
            "total": 1,
            "label": "ISI trade-off",
            "kind": "plot",
            "stage_id": 8,
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["plot", "hybrid"],
            "key_id": '["plot","hybrid"]',
            "inc": 0,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)
    stages = stage_statuses(progress, [4, 8], running=True)

    stage4 = next(stage for stage in stages if stage.stage_id == 4)
    stage8 = next(stage for stage in stages if stage.stage_id == 8)
    assert progress.tasks['["plot","hybrid"]'].stage_ids == (8,)
    assert stage4.status in {"queued", "pending"}
    assert stage8.status == "running"


def test_explicit_progress_stage_ids_activate_multiple_stages(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["export", "bundle"],
            "key_id": '["export","bundle"]',
            "total": 2,
            "label": "background export",
            "kind": "export",
            "stage_ids": [8, 9],
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["export", "bundle"],
            "key_id": '["export","bundle"]',
            "inc": 1,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)
    stages = stage_statuses(progress, [8, 9, 10], running=True)

    assert progress.tasks['["export","bundle"]'].stage_ids == (8, 9)
    assert next(stage for stage in stages if stage.stage_id == 8).status == "running"
    assert next(stage for stage in stages if stage.stage_id == 9).status == "running"
    assert next(stage for stage in stages if stage.stage_id == 10).status in {"queued", "pending"}


def test_numeric_progress_keys_are_not_treated_as_explicit_stage_ids(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["worker", 9, 25.0],
            "key_id": '["worker",9,25.0]',
            "total": 4,
            "label": "background worker",
            "kind": "worker",
            "parent": ["parent", 8],
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["worker", 9, 25.0],
            "key_id": '["worker",9,25.0]',
            "inc": 1,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)
    stages = stage_statuses(progress, [8, 9], running=True)

    assert progress.tasks['["worker",9,25.0]'].stage_ids == ()
    assert next(stage for stage in stages if stage.stage_id == 8).status == "queued"
    assert next(stage for stage in stages if stage.stage_id == 9).status == "pending"


def test_hds_stage_sorts_between_lod_and_device() -> None:
    progress = type(
        "P",
        (),
        {
            "tasks": {
                "hds": type(
                    "Task",
                    (),
                    {
                        "label": "Hybrid HDS grid",
                        "key_text": "sweep hybrid hybridhds",
                        "key": ["sweep", "Hybrid", "HybridHDS"],
                        "status": "running",
                        "total": 4,
                        "completed": 1,
                        "progress": 0.25,
                        "updated_at": 10.0,
                        "created_at": 5.0,
                    },
                )()
            }
        },
    )()

    stages = stage_statuses(progress, [2, 12, 3], running=True)

    assert [stage.stage_id for stage in stages] == [2, 12, 3]
    assert stages[1].stage_id == 12
    assert stages[1].status == "running"


def test_load_progress_state_applies_appended_events_across_reads(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    initial_events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD vs distance",
            "kind": "sweep",
            "parent": ["mode", "Hybrid"],
            "parent_id": '["mode", "Hybrid"]',
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 4,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in initial_events), encoding="utf-8")

    progress = load_progress_state(progress_path)
    task = progress.tasks['["sweep", "Hybrid", "LoD"]']
    assert progress.event_count == 3
    assert task.completed == 4

    appended_events = [
        {
            "type": "update_task",
            "timestamp": 4.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 2,
        },
        {
            "type": "worker_update",
            "timestamp": 5.0,
            "worker_id": 1,
            "worker_key_id": '["worker", 1]',
            "worker_display": "Worker 01",
            "label": "Hybrid | active",
        },
    ]
    with progress_path.open("a", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(event) + "\n" for event in appended_events))

    updated = load_progress_state(progress_path)
    updated_task = updated.tasks['["sweep", "Hybrid", "LoD"]']
    assert updated.event_count == 5
    assert updated_task.completed == 6
    assert updated.workers['["worker", 1]'] == ("Worker 01", "Hybrid | active")


def test_load_progress_state_caps_newline_sparse_initial_replay(tmp_path, monkeypatch) -> None:
    clear_progress_state_cache()
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_REPLAY_MAX_BYTES", 128)
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_READ_CHUNK_BYTES", 32)
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_PENDING_MAX_BYTES", 64)

    progress_path = tmp_path / "progress.jsonl"
    progress_path.write_bytes(b"x" * 4096)

    progress = load_progress_state(progress_path)
    cache_key = str(progress_path.resolve(strict=False))

    assert progress.event_count == 0
    assert progress.session_meta["_dashboard_progress_truncated"] is True
    with progress_view._PROGRESS_FILE_CACHE_LOCK:
        cache = progress_view._PROGRESS_FILE_CACHE[cache_key]
        assert cache.offset == progress_path.stat().st_size
        assert len(cache.pending_bytes) <= 64


def test_load_progress_state_replays_tail_when_append_delta_is_too_large(tmp_path, monkeypatch) -> None:
    clear_progress_state_cache()
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_REPLAY_MAX_BYTES", 256)
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_READ_CHUNK_BYTES", 32)
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_APPEND_MAX_BYTES", 64)

    progress_path = tmp_path / "progress.jsonl"
    initial_event = {
        "type": "create_task",
        "timestamp": 1.0,
        "key": ["sweep", "Hybrid", "LoD"],
        "key_id": '["sweep", "Hybrid", "LoD"]',
        "total": 5,
        "label": "LoD vs distance",
        "kind": "sweep",
    }
    progress_path.write_text(json.dumps(initial_event) + "\n", encoding="utf-8")
    assert load_progress_state(progress_path).event_count == 1

    tail_event = {
        "type": "update_task",
        "timestamp": 2.0,
        "key": ["sweep", "Hybrid", "LoD"],
        "key_id": '["sweep", "Hybrid", "LoD"]',
        "inc": 2,
        "label": "LoD vs distance",
        "stage_ids": [2],
    }
    with progress_path.open("ab") as handle:
        handle.write(b"x" * 512)
        handle.write(b"\n")
        handle.write(json.dumps(tail_event).encode("utf-8") + b"\n")

    progress = load_progress_state(progress_path)
    task = progress.tasks['["sweep", "Hybrid", "LoD"]']

    assert progress.event_count == 1
    assert task.completed == 2
    assert task.stage_ids == (2,)
    assert progress.session_meta["_dashboard_progress_truncated"] is True


def test_load_progress_state_replay_does_not_chase_active_file_growth(tmp_path, monkeypatch) -> None:
    clear_progress_state_cache()
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_READ_CHUNK_BYTES", 64)
    progress_path = tmp_path / "progress.jsonl"
    initial_event = {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}}
    appended_event = {"type": "set_status", "timestamp": 2.0, "mode": "Hybrid", "sweep": "LoD"}
    progress_path.write_text(json.dumps(initial_event) + "\n", encoding="utf-8")

    original_decode = progress_view._decode_progress_events
    decode_calls = 0

    def append_during_first_decode(chunk: bytes, *, pending: bytes = b""):
        nonlocal decode_calls
        decode_calls += 1
        if decode_calls == 1:
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(appended_event) + "\n")
        return original_decode(chunk, pending=pending)

    monkeypatch.setattr(progress_view, "_decode_progress_events", append_during_first_decode)

    first = load_progress_state(progress_path)
    second = load_progress_state(progress_path)

    assert first.event_count == 1
    assert first.status_mode is None
    assert second.event_count == 2
    assert second.status_mode == "Hybrid"
    assert second.status_sweep == "LoD"


def test_load_progress_state_replays_from_scratch_after_truncation(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    initial_events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD vs distance",
            "kind": "sweep",
            "parent": ["mode", "Hybrid"],
            "parent_id": '["mode", "Hybrid"]',
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 5,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in initial_events), encoding="utf-8")
    first = load_progress_state(progress_path)
    assert first.event_count == 3
    assert first.tasks['["sweep", "Hybrid", "LoD"]'].completed == 5

    replacement_events = [
        {"type": "session_start", "timestamp": 10.0, "session_meta": {"modes": ["CSK"]}},
        {
            "type": "create_task",
            "timestamp": 11.0,
            "key": ["sweep", "CSK", "SER"],
            "key_id": '["sweep", "CSK", "SER"]',
            "total": 3,
            "label": "SER vs Nm",
            "kind": "sweep",
            "parent": ["mode", "CSK"],
            "parent_id": '["mode", "CSK"]',
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in replacement_events), encoding="utf-8")

    replayed = load_progress_state(progress_path)
    assert replayed.event_count == 2
    assert replayed.status_mode is None
    assert list(replayed.tasks) == ['["sweep", "CSK", "SER"]']
    assert replayed.tasks['["sweep", "CSK", "SER"]'].completed == 0


def test_load_progress_state_replays_from_scratch_after_same_path_larger_rewrite(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    old_events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD old",
            "kind": "sweep",
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 4,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in old_events), encoding="utf-8")
    initial_size = progress_path.stat().st_size
    first = load_progress_state(progress_path)
    assert list(first.tasks) == ['["sweep", "Hybrid", "LoD"]']

    replacement_events = [
        {"type": "session_start", "timestamp": 10.0, "session_meta": {"modes": ["CSK"]}},
        {
            "type": "create_task",
            "timestamp": 11.0,
            "key": ["sweep", "CSK", "SER"],
            "key_id": '["sweep", "CSK", "SER"]',
            "total": 20,
            "label": "SER new",
            "kind": "sweep",
        },
        {
            "type": "set_status",
            "timestamp": 12.0,
            "mode": "CSK",
            "sweep": "SER",
        },
        {
            "type": "update_task",
            "timestamp": 13.0,
            "key": ["sweep", "CSK", "SER"],
            "key_id": '["sweep", "CSK", "SER"]',
            "inc": 7,
        },
        {
            "type": "worker_update",
            "timestamp": 14.0,
            "worker_id": 1,
            "worker_key_id": "worker:1",
            "worker_display": "Worker 01",
            "label": "CSK | active",
        },
        {
            "type": "session_stop",
            "timestamp": 15.0,
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in replacement_events), encoding="utf-8")
    assert progress_path.stat().st_size > initial_size

    replaced = load_progress_state(progress_path)
    assert replaced.event_count == len(replacement_events)
    assert replaced.status_mode == "CSK"
    assert replaced.status_sweep == "SER"
    assert list(replaced.tasks) == ['["sweep", "CSK", "SER"]']
    assert replaced.tasks['["sweep", "CSK", "SER"]'].completed == 7
    assert replaced.workers["worker:1"] == ("Worker 01", "CSK | active")


def test_load_progress_state_returns_isolated_snapshots(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD vs distance",
            "kind": "sweep",
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    first = load_progress_state(progress_path)
    second = load_progress_state(progress_path)

    assert first is not second
    assert first.tasks['["sweep", "Hybrid", "LoD"]'] is not second.tasks['["sweep", "Hybrid", "LoD"]']
    first.tasks['["sweep", "Hybrid", "LoD"]'].label = "mutated by caller"

    third = load_progress_state(progress_path)
    assert third.tasks['["sweep", "Hybrid", "LoD"]'].label == "LoD vs distance"


def test_load_progress_state_preserves_launch_session_metadata_across_child_sessions(tmp_path) -> None:
    clear_progress_state_cache()
    progress_path = tmp_path / "progress.jsonl"
    events = [
        {
            "type": "session_start",
            "timestamp": 1.0,
            "session_meta": {"modes": ["Hybrid"], "session_name": "master"},
        },
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD vs distance",
            "kind": "sweep",
        },
        {
            "type": "session_start",
            "timestamp": 5.0,
            "session_meta": {"modes": ["Hybrid"], "session_name": "child"},
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    progress = load_progress_state(progress_path)

    assert progress.started_at == 1.0
    assert progress.session_meta == {"modes": ["Hybrid"], "session_name": "master"}


def test_progress_state_cache_evicts_old_entries(tmp_path, monkeypatch) -> None:
    clear_progress_state_cache()
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_CACHE_MAX_ENTRIES", 2)
    monkeypatch.setattr(progress_view, "PROGRESS_FILE_CACHE_TTL_SECONDS", 10_000.0)

    paths = [tmp_path / f"progress_{idx}.jsonl" for idx in range(3)]
    for idx, path in enumerate(paths):
        path.write_text(
            json.dumps({"type": "session_start", "timestamp": float(idx + 1), "session_meta": {"modes": ["Hybrid"]}}) + "\n",
            encoding="utf-8",
        )
        load_progress_state(path)

    assert len(progress_view._PROGRESS_FILE_CACHE) == 2
    cache_keys = set(progress_view._PROGRESS_FILE_CACHE)
    assert str(paths[0].resolve(strict=False)) not in cache_keys


def test_recent_results_excludes_transcript_sidecars_from_logs(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    figure_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"
    logs_dir = tmp_path / "logs"
    transcript_dir = logs_dir / "transcripts"
    data_dir.mkdir()
    figure_dir.mkdir()
    tables_dir.mkdir()
    transcript_dir.mkdir(parents=True)

    kept_log = logs_dir / "dashboard_run_example.log"
    kept_log.write_text("dashboard log\n", encoding="utf-8")
    skipped_log = transcript_dir / "run.events.jsonl"
    skipped_log.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(progress_view, "DATA_DIR", data_dir)
    monkeypatch.setattr(progress_view, "FIGURES_DIR", figure_dir)
    monkeypatch.setattr(progress_view, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(progress_view, "LOGS_DIR", logs_dir)

    results = recent_results(0.0)

    assert [item["path"] for item in results["Logs"]] == [progress_view.repo_relative(kept_log)]


def test_recent_results_includes_tables(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    figure_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"
    logs_dir = tmp_path / "logs"
    for root in (data_dir, figure_dir, tables_dir, logs_dir):
        root.mkdir()

    latex_table = tables_dir / "capacity_bounds_table.tex"
    latex_table.write_text("\\begin{table}\\end{table}\n", encoding="utf-8")

    monkeypatch.setattr(progress_view, "DATA_DIR", data_dir)
    monkeypatch.setattr(progress_view, "FIGURES_DIR", figure_dir)
    monkeypatch.setattr(progress_view, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(progress_view, "LOGS_DIR", logs_dir)

    results = recent_results(0.0)

    assert [item["path"] for item in results["Tables"]] == [progress_view.repo_relative(latex_table)]
