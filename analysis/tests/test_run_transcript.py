"""Tests for run-transcript lifecycle, nesting, and concurrent event recording."""

from concurrent.futures import ThreadPoolExecutor
import json

from analysis.common import run_transcript
from analysis.common.stage_metadata import STAGE_IDS_ENV


def test_run_transcript_bundle_captures_raw_stream_and_progress(tmp_path, monkeypatch) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_final_analysis_demo.log"

    monkeypatch.setenv(run_transcript.TRANSCRIPT_SESSION_ENV, "session-123")

    recorder = run_transcript.start_recorder(log_path, role="unit-test", metadata={"mode": "Hybrid"})
    assert recorder is not None

    recorder.record_stream_chunk("stdout", "step 1\rstep 2\n")
    recorder.record_transcript_fragment("stdout", "step 1\rstep 2\n")
    recorder.create_task(("lod", 65), 100, "LoD @ 65um", "dist")
    recorder.update_task(("lod", 65), 25)
    recorder.close_task(("lod", 65))
    run_transcript.close_active_recorder()

    raw_bytes = recorder.paths.raw_path.read_bytes()
    transcript_text = recorder.paths.transcript_path.read_text(encoding="utf-8")
    events = [json.loads(line) for line in recorder.paths.events_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(recorder.paths.manifest_path.read_text(encoding="utf-8"))

    assert b"step 1\rstep 2\r\n" in raw_bytes
    assert "step 2" in transcript_text
    assert "LoD @ 65um: 25/100 (25.0%)" in transcript_text
    assert any(event["type"] == "create_task" for event in events)
    assert manifest["session_id"] == "session-123"
    assert manifest["role"] == "unit-test"


def test_run_transcript_promotes_session_and_task_stage_metadata(tmp_path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_final_analysis_demo.log"

    recorder = run_transcript.start_recorder(
        log_path,
        role="unit-test",
        metadata={"mode": "Hybrid", "stages": [2, 12]},
    )
    assert recorder is not None

    recorder.create_task(("lod", 65), 100, "LoD @ 65um", "dist", stage_id=2)
    recorder.update_task(("lod", 65), 25)
    recorder.close_task(("lod", 65))
    run_transcript.close_active_recorder()

    events = [json.loads(line) for line in recorder.paths.events_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(recorder.paths.manifest_path.read_text(encoding="utf-8"))

    session_start = next(event for event in events if event["type"] == "session_start")
    create_task = next(event for event in events if event["type"] == "create_task")
    update_task = next(event for event in events if event["type"] == "update_task")
    close_task = next(event for event in events if event["type"] == "close_task")
    progress_lines = [event for event in events if event["type"] == "transcript_line" and event.get("source") == "progress"]

    assert session_start["stage_ids"] == [2, 12]
    assert "stage_id" not in session_start
    assert manifest["stage_ids"] == [2, 12]
    assert "stage_id" not in manifest
    assert create_task["stage_id"] == 2
    assert create_task["stage_ids"] == [2]
    assert update_task["stage_id"] == 2
    assert update_task["stage_ids"] == [2]
    assert close_task["stage_id"] == 2
    assert close_task["stage_ids"] == [2]
    assert progress_lines
    assert all(event["stage_id"] == 2 for event in progress_lines)


def test_run_transcript_inherits_stage_metadata_from_env(tmp_path, monkeypatch) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_final_analysis_stage.log"

    monkeypatch.setenv(run_transcript.TRANSCRIPT_SESSION_ENV, "session-stage")
    monkeypatch.setenv(STAGE_IDS_ENV, "2")

    recorder = run_transcript.start_recorder(log_path, role="unit-test", metadata={"mode": "Hybrid"})
    assert recorder is not None

    recorder.create_task(("lod", 75), 10, "LoD @ 75um", "dist")
    recorder.update_task(("lod", 75), 1)
    run_transcript.close_active_recorder()

    events = [json.loads(line) for line in recorder.paths.events_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(recorder.paths.manifest_path.read_text(encoding="utf-8"))
    create_event = next(event for event in events if event["type"] == "create_task")

    assert create_event["stage_id"] == 2
    assert create_event["stage_ids"] == [2]
    assert manifest["stage_id"] == 2
    assert manifest["stage_ids"] == [2]


def test_run_transcript_manifest_replace_retries_transient_permission_error(tmp_path, monkeypatch) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_final_analysis_retry.log"

    monkeypatch.setattr(run_transcript, "_MANIFEST_REPLACE_RETRY_DELAYS_S", (0.0,))
    path_class = type(log_path)
    original_replace = path_class.replace
    attempts = {"blocked": 0}

    def flaky_replace(self, target):
        if str(target).endswith(".manifest.json") and attempts["blocked"] == 0:
            attempts["blocked"] += 1
            raise PermissionError(13, "Access is denied")
        return original_replace(self, target)

    monkeypatch.setattr(path_class, "replace", flaky_replace)

    recorder = run_transcript.start_recorder(log_path, role="unit-test", metadata={"mode": "MoSK"})
    assert recorder is not None
    recorder.record_event("checkpoint")
    run_transcript.close_active_recorder()

    manifest = json.loads(recorder.paths.manifest_path.read_text(encoding="utf-8"))
    assert attempts["blocked"] == 1
    assert manifest["role"] == "unit-test"
    assert manifest["stopped_at"] is not None


def test_run_transcript_manifest_replace_failure_is_nonfatal(tmp_path, monkeypatch) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_final_analysis_blocked.log"

    monkeypatch.setattr(run_transcript, "_MANIFEST_REPLACE_RETRY_DELAYS_S", (0.0,))
    path_class = type(log_path)
    original_replace = path_class.replace

    def blocked_replace(self, target):
        if str(target).endswith(".manifest.json"):
            raise PermissionError(13, "Access is denied")
        return original_replace(self, target)

    monkeypatch.setattr(path_class, "replace", blocked_replace)

    recorder = run_transcript.start_recorder(log_path, role="unit-test", metadata={"mode": "MoSK"})
    assert recorder is not None
    recorder.record_stream_chunk("stdout", "still running\n")
    recorder.create_task(("sweep", "MoSK"), 5, "SER vs Nm", "sweep")
    recorder.update_task(("sweep", "MoSK"), 1)
    run_transcript.close_active_recorder()

    events = [json.loads(line) for line in recorder.paths.events_path.read_text(encoding="utf-8").splitlines()]
    transcript_text = recorder.paths.transcript_path.read_text(encoding="utf-8")

    assert any(event["type"] == "session_start" for event in events)
    assert any(event["type"] == "update_task" for event in events)
    assert "SER vs Nm: 1/5 (20.0%)" in transcript_text
    assert not recorder.paths.manifest_path.exists()
    assert not list(recorder.paths.manifest_path.parent.glob("*.manifest.json.*.tmp"))


def test_run_transcript_manifest_writes_are_thread_safe(tmp_path, monkeypatch) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_final_analysis_threads.log"

    monkeypatch.setattr(run_transcript, "_MANIFEST_REPLACE_RETRY_DELAYS_S", (0.0,))
    recorder = run_transcript.start_recorder(log_path, role="unit-test", metadata={"mode": "Hybrid"})
    assert recorder is not None

    def emit_events(worker_id: int) -> None:
        for index in range(10):
            recorder.record_event("worker_tick", worker_id=worker_id, index=index)
            recorder._write_manifest()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(emit_events, range(6)):
            assert result is None

    run_transcript.close_active_recorder()

    manifest = json.loads(recorder.paths.manifest_path.read_text(encoding="utf-8"))
    assert manifest["role"] == "unit-test"
    assert manifest["stopped_at"] is not None
    assert manifest["stats"]["event_count"] >= 60
    assert not list(recorder.paths.manifest_path.parent.glob("*.manifest.json.*.tmp"))


def test_run_transcript_records_completion_summary_in_manifest_and_events(tmp_path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_master_summary.log"

    recorder = run_transcript.start_recorder(log_path, role="unit-test", metadata={"stage_ids": [1, 2]})
    assert recorder is not None

    recorder.record_completion_summary(
        status="completed",
        completed=[{"name": "simulate_ctrl_off"}],
        skipped=[{"name": "stage08", "reason": "disabled_by_run_stages"}],
        finalized=[{"name": "ablation_csv_merge", "mode": "CSK"}],
        outputs=[{"name": "csv", "path": "results/data/ser_vs_nm_csk.csv"}],
        message="Unit-test completion summary.",
    )
    run_transcript.close_active_recorder()

    transcript_text = recorder.paths.transcript_path.read_text(encoding="utf-8")
    events = [json.loads(line) for line in recorder.paths.events_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(recorder.paths.manifest_path.read_text(encoding="utf-8"))

    assert "[summary] status=completed" in transcript_text
    assert any(event["type"] == "run_completion_summary" for event in events)
    assert manifest["completion_summary"]["status"] == "completed"
    assert manifest["completion_summary"]["finalized"][0]["mode"] == "CSK"
