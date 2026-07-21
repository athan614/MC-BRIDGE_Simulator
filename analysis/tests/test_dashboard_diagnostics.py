"""Tests for dashboard session diagnostics and failure summaries."""

import json
from pathlib import Path

import pytest

from analysis.dashboard import diagnostics


def _guard_bounded_reads(monkeypatch, caps_by_path: dict[Path, int]) -> dict[Path, int]:
    original_open = Path.open
    resolved_caps = {path.resolve(strict=False): cap for path, cap in caps_by_path.items()}
    bytes_read = {path: 0 for path in resolved_caps}

    class GuardedFile:
        def __init__(self, handle, path: Path) -> None:
            self._handle = handle
            self._path = path

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._handle.__exit__(exc_type, exc, tb)

        def __getattr__(self, name: str):
            return getattr(self._handle, name)

        def read(self, size=-1):
            if size is None or int(size) < 0:
                raise AssertionError(f"unbounded diagnostic read from {self._path}")
            data = self._handle.read(size)
            consumed = len(data.encode("utf-8")) if isinstance(data, str) else len(data)
            bytes_read[self._path] += consumed
            if bytes_read[self._path] > resolved_caps[self._path]:
                raise AssertionError(
                    f"diagnostic reads exceeded {resolved_caps[self._path]} bytes for {self._path}"
                )
            return data

    def guarded_open(self, *args, **kwargs):
        handle = original_open(self, *args, **kwargs)
        resolved = Path(self).resolve(strict=False)
        if resolved not in resolved_caps:
            return handle
        return GuardedFile(handle, resolved)

    monkeypatch.setattr(Path, "open", guarded_open)
    return bytes_read


def test_parse_stage_ids_from_command_line() -> None:
    log_text = "# command: python -u analysis/run_pipeline.py --run-stages 8,9,10 --progress rich"

    assert diagnostics.parse_stage_ids_from_command(log_text) == (8, 9, 10)


def test_summarize_latest_dashboard_run_extracts_stage_rows_and_error(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    transcript_dir = results_root / "logs" / "transcripts"
    progress_dir = results_root / "dashboard" / "progress"
    log_dir.mkdir(parents=True)
    transcript_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    stamp = "20260415-210000"
    log_path = log_dir / f"dashboard_run_{stamp}.log"
    log_path.write_text(
        "\n".join(
            [
                "# dashboard launch @ 2026-04-15T21:00:00",
                "# command: python -u analysis/run_pipeline.py --run-stages 2,3 --progress rich",
                "[error] Stage 2 failed on cached state",
            ]
        ),
        encoding="utf-8",
    )
    progress_path = progress_dir / f"dashboard_progress_{stamp}.jsonl"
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
        },
        {
            "type": "update_task",
            "timestamp": 4.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 10,
            "label": "LoD vs distance",
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    transcript_log = transcript_dir / "run_final_analysis_hybrid_wctrl_s2_20260415-210001.transcript.log"
    transcript_log.write_text("[progress][dist] LoD @ 65um: 25/100 (25.0%)\n", encoding="utf-8")
    transcript_events = transcript_dir / "run_final_analysis_hybrid_wctrl_s2_20260415-210001.events.jsonl"
    transcript_events.write_text(json.dumps({"type": "session_start"}) + "\n", encoding="utf-8")
    transcript_manifest = transcript_dir / "run_final_analysis_hybrid_wctrl_s2_20260415-210001.manifest.json"
    transcript_manifest.write_text(
        json.dumps(
            {
                "schema_version": "mcvd_transcript_bundle.v1",
                "run_id": "run_final_analysis_hybrid_wctrl_s2_20260415-210001",
                "session_id": stamp,
                "role": "run_final_analysis",
                "transcript_path": str(transcript_log),
                "raw_path": str(transcript_dir / "run_final_analysis_hybrid_wctrl_s2_20260415-210001.raw.log"),
                "events_path": str(transcript_events),
                "stats": {"event_count": 1, "transcript_lines": 1},
                "started_at": 1.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_latest_dashboard_run()

    assert summary["session_id"] == stamp
    assert summary["stage_ids"] == (2, 3)
    assert summary["status_mode"] == "Hybrid"
    assert summary["status_sweep"] == "LoD vs distance"
    assert summary["last_error"] is not None
    assert "[error]" in summary["last_error"]
    assert summary["stage_rows"][0]["Stage"].startswith("02A ")
    assert summary["transcript_count"] == 1
    assert "LoD @ 65um" in summary["latest_transcript_tail"]


def test_summarize_dashboard_run_reports_stopped_partial_stage_incomplete(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    stamp = "20260415-213000"
    (log_dir / f"dashboard_run_{stamp}.log").write_text(
        "\n".join(
            [
                "# dashboard launch @ 2026-04-15T21:30:00",
                "# command: python -u analysis/run_pipeline.py --run-stages 2 --progress rich",
            ]
        ),
        encoding="utf-8",
    )
    progress_path = progress_dir / f"dashboard_progress_{stamp}.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"]}},
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "total": 10,
            "label": "LoD vs distance",
        },
        {
            "type": "update_task",
            "timestamp": 3.0,
            "key": ["sweep", "Hybrid", "LoD"],
            "key_id": '["sweep", "Hybrid", "LoD"]',
            "inc": 4,
            "label": "LoD vs distance",
        },
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_dashboard_run(session_id=stamp)

    assert summary["stage_rows"][0]["Status"] == "incomplete"
    assert summary["stage_rows"][0]["Progress"] == 40


def test_summarize_dashboard_run_uses_progress_session_stage_metadata(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    progress_dir = results_root / "dashboard" / "progress"
    progress_dir.mkdir(parents=True)

    stamp = "20260415-220000"
    progress_path = progress_dir / f"dashboard_progress_{stamp}.jsonl"
    events = [
        {"type": "session_start", "timestamp": 1.0, "session_meta": {"modes": ["Hybrid"], "stage_ids": [8, 9]}},
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_dashboard_run(session_id=stamp)

    assert summary["stage_ids"] == (8, 9)
    assert [row["Stage"][:2] for row in summary["stage_rows"]] == ["08", "09"]


def test_summarize_dashboard_run_uses_progress_task_stage_metadata(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    progress_dir = results_root / "dashboard" / "progress"
    progress_dir.mkdir(parents=True)

    stamp = "20260415-230000"
    progress_path = progress_dir / f"dashboard_progress_{stamp}.jsonl"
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
    ]
    progress_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_dashboard_run(session_id=stamp)

    assert summary["stage_ids"] == (8, 9)
    assert [row["Stage"][:2] for row in summary["stage_rows"]] == ["08", "09"]


def test_list_dashboard_sessions_returns_newest_first(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    older = "20260415-210000"
    newer = "20260416-101500"
    (log_dir / f"dashboard_run_{older}.log").write_text("# older", encoding="utf-8")
    (progress_dir / f"dashboard_progress_{newer}.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    sessions = diagnostics.list_dashboard_sessions()

    assert [session["session_id"] for session in sessions] == [newer, older]


@pytest.mark.parametrize(
    ("artifact_name", "filename_template"),
    [
        ("log-only", "dashboard_run_{session_id}.log"),
        ("progress-only", "dashboard_progress_{session_id}.jsonl"),
    ],
)
def test_dashboard_session_selection_prefers_newer_unrecorded_sessions(
    tmp_path, monkeypatch, artifact_name: str, filename_template: str
) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    session_dir = results_root / "dashboard" / "state" / "sessions"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    older = "20260415-210000-deadbeef"
    newer = "20260416-101500"
    older_log = log_dir / f"dashboard_run_{older}.log"
    older_progress = progress_dir / f"dashboard_progress_{older}.jsonl"
    older_log.write_text("# recorded session", encoding="utf-8")
    older_progress.write_text("", encoding="utf-8")
    (session_dir / f"dashboard_session_{older}.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "session_id": older,
                "log_path": str(older_log),
                "progress_path": str(older_progress),
                "started_at": 1713214800.0,
            }
        ),
        encoding="utf-8",
    )

    newer_artifact = (
        log_dir / filename_template.format(session_id=newer)
        if artifact_name == "log-only"
        else progress_dir / filename_template.format(session_id=newer)
    )
    newer_artifact.write_text("" if artifact_name == "progress-only" else "# newer session", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    sessions = diagnostics.list_dashboard_sessions()
    latest = diagnostics.dashboard_session_files()

    assert [session["session_id"] for session in sessions[:2]] == [newer, older]
    assert latest["session_id"] == newer


def test_dashboard_session_files_unknown_explicit_session_does_not_fallback_to_latest(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    log_dir.mkdir(parents=True)
    session_id = "20260416-101500"
    (log_dir / f"dashboard_run_{session_id}.log").write_text("# newer session", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    assert diagnostics.dashboard_session_files(session_id="missing-session") == {}
    assert diagnostics.dashboard_session_files()["session_id"] == session_id


def test_summarize_dashboard_run_can_target_selected_session(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    older = "20260415-210000"
    newer = "20260416-101500"
    (log_dir / f"dashboard_run_{older}.log").write_text(
        "\n".join(
            [
                "# dashboard launch @ 2026-04-15T21:00:00",
                "# command: python -u analysis/run_pipeline.py --run-stages 2,3 --progress rich",
                "[error] Older failure",
            ]
        ),
        encoding="utf-8",
    )
    (log_dir / f"dashboard_run_{newer}.log").write_text(
        "\n".join(
            [
                "# dashboard launch @ 2026-04-16T10:15:00",
                "# command: python -u analysis/run_pipeline.py --run-stages 9 --progress rich",
                "[error] Newer failure",
            ]
        ),
        encoding="utf-8",
    )
    (progress_dir / f"dashboard_progress_{older}.jsonl").write_text("", encoding="utf-8")
    (progress_dir / f"dashboard_progress_{newer}.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_dashboard_run(session_id=older)

    assert summary["session_id"] == older
    assert summary["stage_ids"] == (2, 3)
    assert "Older failure" in str(summary["last_error"])


def test_summarize_dashboard_run_uses_recorded_transcript_directory_for_selected_launch(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    session_dir = results_root / "dashboard" / "state" / "sessions"
    custom_transcript_dir = results_root / "custom_transcripts"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)
    custom_transcript_dir.mkdir(parents=True)

    launch_id = "20260421-093000-deadbeef"
    log_path = log_dir / f"dashboard_run_{launch_id}.log"
    log_path.write_text(
        "\n".join(
            [
                "# dashboard launch @ 2026-04-21T09:30:00",
                "# launch_id: 20260421-093000-deadbeef",
                "# command: python -u analysis/run_pipeline.py --run-stages 9 --progress rich --transcript-dir results/custom_transcripts",
            ]
        ),
        encoding="utf-8",
    )
    progress_path = progress_dir / f"dashboard_progress_{launch_id}.jsonl"
    progress_path.write_text("", encoding="utf-8")
    (session_dir / f"dashboard_session_{launch_id}.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "session_id": launch_id,
                "launch_id": launch_id,
                "log_path": str(log_path),
                "progress_path": str(progress_path),
                "transcript_session_id": launch_id,
                "transcript_dir": str(custom_transcript_dir),
                "transcript_enabled": True,
                "started_at": 1713691800.0,
            }
        ),
        encoding="utf-8",
    )
    transcript_log = custom_transcript_dir / "run_pipeline_20260421-093000.transcript.log"
    transcript_log.write_text("[progress][ts] Ts sweep: 4/16 (25.0%)\n", encoding="utf-8")
    transcript_events = custom_transcript_dir / "run_pipeline_20260421-093000.events.jsonl"
    transcript_events.write_text(json.dumps({"type": "session_start"}) + "\n", encoding="utf-8")
    (custom_transcript_dir / "run_pipeline_20260421-093000.manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "mcvd_transcript_bundle.v1",
                "run_id": "run_pipeline_20260421-093000",
                "session_id": launch_id,
                "role": "run_pipeline",
                "transcript_path": str(transcript_log),
                "raw_path": str(custom_transcript_dir / "run_pipeline_20260421-093000.raw.log"),
                "events_path": str(transcript_events),
                "stats": {"event_count": 1, "transcript_lines": 1},
                "started_at": 1713691801.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_dashboard_run(session_id=launch_id)

    assert summary["session_id"] == launch_id
    assert summary["transcript_dir"] == custom_transcript_dir
    assert summary["transcript_session_id"] == launch_id
    assert summary["transcript_count"] == 1
    assert "Ts sweep" in summary["latest_transcript_tail"]


def test_coerce_path_rejects_paths_outside_results_root(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    inside = results_root / "logs" / "dashboard" / "run.log"
    outside = tmp_path / "outside.log"
    inside.parent.mkdir(parents=True)
    inside.write_text("inside", encoding="utf-8")
    outside.write_text("outside", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    assert diagnostics._coerce_path(str(inside)) == inside.resolve(strict=False)
    assert diagnostics._coerce_path(str(outside)) is None


def test_summarize_dashboard_run_ignores_recorded_paths_outside_results(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    session_dir = results_root / "dashboard" / "state" / "sessions"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    session_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    launch_id = "20260421-093000-deadbeef"
    outside_log = tmp_path / "secret.log"
    outside_log.write_text("[error] outside results\n", encoding="utf-8")
    (session_dir / f"dashboard_session_{launch_id}.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "session_id": launch_id,
                "log_path": str(outside_log),
                "progress_path": str(tmp_path / "secret.jsonl"),
                "started_at": 1713691800.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    summary = diagnostics.summarize_dashboard_run(session_id=launch_id)

    assert summary["session_id"] == launch_id
    assert summary["log_path"] is None
    assert summary["progress_path"] is None
    assert summary["log_tail"] == ""
    assert summary["last_error"] is None


def test_summarize_dashboard_run_uses_bounded_log_reads(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    stamp = "20260416-120000"
    log_path = log_dir / f"dashboard_run_{stamp}.log"
    log_path.write_text(
        "\n".join(
            [
                *(f"debug filler line {idx}" for idx in range(30_000)),
                "# command: python -u analysis/run_pipeline.py --run-stages 2,3 --progress rich",
                "[error] bounded log failure",
            ]
        ),
        encoding="utf-8",
    )
    (progress_dir / f"dashboard_progress_{stamp}.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)
    bytes_read = _guard_bounded_reads(monkeypatch, {log_path: 128 * 1024})

    summary = diagnostics.summarize_dashboard_run(session_id=stamp)

    assert summary["stage_ids"] == (2, 3)
    assert "bounded log failure" in str(summary["last_error"])
    assert bytes_read[log_path.resolve(strict=False)] <= 128 * 1024


def test_summarize_dashboard_run_caps_newline_sparse_log_tail_reads(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    log_dir = results_root / "logs" / "dashboard"
    progress_dir = results_root / "dashboard" / "progress"
    log_dir.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    stamp = "20260416-121500"
    log_path = log_dir / f"dashboard_run_{stamp}.log"
    log_path.write_text(
        "# command: python -u analysis/run_pipeline.py --run-stages 2,3 --progress rich\n"
        + ("x" * (512 * 1024))
        + "[error] newline sparse failure",
        encoding="utf-8",
    )
    (progress_dir / f"dashboard_progress_{stamp}.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)
    bytes_read = _guard_bounded_reads(monkeypatch, {log_path: 128 * 1024})

    summary = diagnostics.summarize_dashboard_run(session_id=stamp)

    assert summary["stage_ids"] == (2, 3)
    assert bytes_read[log_path.resolve(strict=False)] <= 128 * 1024


def test_summarize_dashboard_run_uses_bounded_progress_reads(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    progress_dir = results_root / "dashboard" / "progress"
    progress_dir.mkdir(parents=True)

    stamp = "20260416-123000"
    progress_path = progress_dir / f"dashboard_progress_{stamp}.jsonl"
    filler_event = json.dumps(
        {
            "type": "worker_update",
            "timestamp": 1.0,
            "worker_id": 1,
            "worker_key_id": "worker:1",
            "label": "filler",
        }
    )
    stage_event = json.dumps(
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["export", "bundle"],
            "key_id": '["export","bundle"]',
            "total": 1,
            "label": "bounded diagnostic tail",
            "stage_ids": [8, 9],
        }
    )
    progress_path.write_text((filler_event + "\n") * 20_000 + stage_event + "\n", encoding="utf-8")

    monkeypatch.setattr(diagnostics, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)
    bytes_read = _guard_bounded_reads(monkeypatch, {progress_path: 128 * 1024})

    summary = diagnostics.summarize_dashboard_run(session_id=stamp)

    assert summary["session_id"] == stamp
    assert summary["progress_path"] == progress_path
    assert bytes_read[progress_path.resolve(strict=False)] <= 128 * 1024


def test_diagnostics_bounded_progress_replay_skips_malformed_tail_event(tmp_path, monkeypatch) -> None:
    progress_path = tmp_path / "dashboard_progress_20260416-124500.jsonl"
    filler_event = json.dumps(
        {
            "type": "worker_update",
            "timestamp": 1.0,
            "worker_id": 1,
            "worker_key_id": "worker:1",
            "label": "filler",
        }
    )
    malformed_event = json.dumps(
        {
            "type": "worker_update",
            "timestamp": "not-a-number",
            "worker_id": "not-an-int",
            "worker_key_id": "worker:bad",
        }
    )
    valid_event = json.dumps(
        {
            "type": "create_task",
            "timestamp": 2.0,
            "key": ["diagnostics", "tail"],
            "key_id": '["diagnostics","tail"]',
            "total": 1,
            "label": "diagnostics tail",
            "stage_ids": [8],
        }
    )
    progress_path.write_text(
        (filler_event + "\n") * 20_000 + malformed_event + "\n" + valid_event + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", tmp_path)

    state, replay_skipped = diagnostics._load_progress_state_for_diagnostics(progress_path)

    assert replay_skipped is True
    assert any("Skipped malformed progress event" in warning for warning in state.warnings)
    assert state.tasks['["diagnostics","tail"]'].stage_ids == (8,)


def test_diagnostics_progress_replay_handles_safe_small_progress_file(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    progress_dir = results_root / "dashboard" / "progress"
    progress_dir.mkdir(parents=True)
    progress_path = progress_dir / "dashboard_progress_20260416-125000.jsonl"
    progress_path.write_text(
        json.dumps(
            {
                "type": "create_task",
                "timestamp": 1.0,
                "key": ["diagnostics", "small"],
                "key_id": '["diagnostics","small"]',
                "total": 1,
                "label": "diagnostics small replay",
                "stage_ids": [9],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)

    state, replay_skipped = diagnostics._load_progress_state_for_diagnostics(progress_path)

    assert replay_skipped is False
    assert state.tasks['["diagnostics","small"]'].stage_ids == (9,)


def test_diagnostics_safe_read_helpers_refuse_reparse_or_symlink_paths(tmp_path, monkeypatch) -> None:
    blocked = tmp_path / "blocked.log"
    blocked.write_text("blocked\n", encoding="utf-8")

    opened: list[Path] = []
    original_open = Path.open

    def guarded_open(self, *args, **kwargs):
        opened.append(Path(self))
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(diagnostics, "_is_reparse_or_symlink", lambda path: Path(path) == blocked)
    monkeypatch.setattr(Path, "open", guarded_open)

    assert diagnostics._read_text_prefix(blocked, max_bytes=64) == ""
    assert diagnostics._tail_text(blocked, max_lines=5, max_bytes=64) == ""
    assert diagnostics._read_json_payload(blocked) is None
    state, replay_skipped = diagnostics._load_progress_state_for_diagnostics(blocked)
    assert state.event_count == 0
    assert replay_skipped is False
    assert opened == []


def test_diagnostics_safe_read_helpers_refuse_paths_outside_results(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    results_root.mkdir()
    outside = tmp_path / "outside.log"
    outside.write_text("outside\n", encoding="utf-8")

    opened: list[Path] = []
    original_open = Path.open

    def guarded_open(self, *args, **kwargs):
        opened.append(Path(self))
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)
    monkeypatch.setattr(Path, "open", guarded_open)

    assert diagnostics._read_text_prefix(outside, max_bytes=64) == ""
    assert diagnostics._tail_text(outside, max_lines=5, max_bytes=64) == ""
    assert diagnostics._read_json_payload(outside) is None
    state, replay_skipped = diagnostics._load_progress_state_for_diagnostics(outside)
    assert state.event_count == 0
    assert replay_skipped is False
    assert opened == []


def test_diagnostics_session_records_skip_reparse_or_symlink_manifests(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    session_dir = results_root / "dashboard" / "state" / "sessions"
    session_dir.mkdir(parents=True)
    session_id = "20260421-100000"
    record_path = session_dir / f"dashboard_session_{session_id}.json"
    record_path.write_text(
        json.dumps({"schema_version": 1, "session_id": session_id, "started_at": 1713693600.0}),
        encoding="utf-8",
    )

    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)
    monkeypatch.setattr(diagnostics, "_is_reparse_or_symlink", lambda path: Path(path) == record_path)

    assert diagnostics.dashboard_session_files(session_id=session_id) == {}


def test_transcript_manifest_skip_reparse_or_symlink_paths(tmp_path, monkeypatch) -> None:
    results_root = tmp_path / "results"
    transcript_dir = results_root / "logs" / "transcripts"
    transcript_dir.mkdir(parents=True)
    manifest_path = transcript_dir / "run_pipeline_20260421-100000.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "mcvd_transcript_bundle.v1",
                "run_id": "run_pipeline_20260421-100000",
                "session_id": "20260421-100000",
                "transcript_path": str(transcript_dir / "run_pipeline_20260421-100000.transcript.log"),
                "started_at": 1713693600.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(diagnostics, "RESULTS_DIR", results_root)
    monkeypatch.setattr(diagnostics, "_is_reparse_or_symlink", lambda path: Path(path) == manifest_path)

    assert diagnostics.transcript_bundles_for_session("20260421-100000", transcript_dir=transcript_dir) == []
