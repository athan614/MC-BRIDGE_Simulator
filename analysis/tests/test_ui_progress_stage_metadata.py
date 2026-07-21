"""Tests for stage metadata emitted with progress events."""

import json

from analysis.common.ui_progress import _ProgressEventRecorder


def test_progress_event_recorder_promotes_session_and_task_stage_metadata(tmp_path) -> None:
    progress_path = tmp_path / "dashboard_progress.jsonl"
    recorder = _ProgressEventRecorder(progress_path, session_meta={"stages": [5, 7]})

    recorder.create_task(("tables", "latex"), 3, "Tables", "mode", stage_id=7)
    recorder.update_task(("tables", "latex"), 1)
    recorder.close_task(("tables", "latex"))
    recorder.stop()

    events = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()]

    session_start = next(event for event in events if event["type"] == "session_start")
    create_task = next(event for event in events if event["type"] == "create_task")
    update_task = next(event for event in events if event["type"] == "update_task")
    close_task = next(event for event in events if event["type"] == "close_task")

    assert session_start["stage_ids"] == [5, 7]
    assert "stage_id" not in session_start
    assert create_task["stage_id"] == 7
    assert create_task["stage_ids"] == [7]
    assert update_task["stage_id"] == 7
    assert update_task["stage_ids"] == [7]
    assert close_task["stage_id"] == 7
    assert close_task["stage_ids"] == [7]
