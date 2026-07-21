"""Tests for progress summaries and mixed-ablation metadata."""

import json

from analysis.common.stage_metadata import STAGE_IDS_ENV
from analysis.common.ui_progress import ProgressManager, _GuiBackend


def test_meta_summary_reports_ctrl_both_for_mixed_ablation() -> None:
    backend = _GuiBackend(session_meta={"modes": ["Hybrid"], "with_ctrl": None, "resume": True, "progress": "gui"})

    summary = backend._meta_summary()

    assert "CTRL: BOTH" in summary


def test_progress_manager_records_stage_metadata_from_env(tmp_path, monkeypatch) -> None:
    progress_path = tmp_path / "progress.jsonl"
    monkeypatch.setenv("MCVD_PROGRESS_PATH", str(progress_path))
    monkeypatch.setenv(STAGE_IDS_ENV, "9")

    pm = ProgressManager("none", gui_session_meta={"progress": "none"})
    task = pm.task(total=4, description="Stage 09 task")
    task.update(1)
    task.close()
    pm.stop()

    events = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()]
    session_start = next(event for event in events if event["type"] == "session_start")
    create_event = next(event for event in events if event["type"] == "create_task")
    update_event = next(event for event in events if event["type"] == "update_task")

    assert session_start["session_meta"]["stage_id"] == 9
    assert session_start["session_meta"]["stage_ids"] == [9]
    assert create_event["stage_id"] == 9
    assert create_event["stage_ids"] == [9]
    assert update_event["stage_id"] == 9
    assert update_event["stage_ids"] == [9]
