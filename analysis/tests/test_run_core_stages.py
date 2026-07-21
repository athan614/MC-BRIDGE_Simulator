"""Tests for core-stage CLI completion state and transcript reporting."""

import json

import pytest

from analysis import run_core_stages


def _progress_events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_core_stages_records_completion_summary_to_progress_jsonl(tmp_path, monkeypatch) -> None:
    progress_path = tmp_path / "progress.jsonl"
    monkeypatch.setenv("MCVD_PROGRESS_PATH", str(progress_path))
    monkeypatch.setattr(run_core_stages, "run_core_analysis", lambda argv=None: 0)

    assert run_core_stages.main(["--demo"]) == 0

    summaries = [event for event in _progress_events(progress_path) if event["type"] == "run_completion_summary"]
    assert len(summaries) == 1
    assert summaries[0]["summary"]["status"] == "completed"
    assert summaries[0]["summary"]["completed"][0]["name"] == "core_stages"


def test_run_core_stages_classifies_exit_130_as_cancelled(tmp_path, monkeypatch) -> None:
    progress_path = tmp_path / "progress.jsonl"
    monkeypatch.setenv("MCVD_PROGRESS_PATH", str(progress_path))

    def _raise_cancel(argv=None):
        raise SystemExit(130)

    monkeypatch.setattr(run_core_stages, "run_core_analysis", _raise_cancel)

    with pytest.raises(SystemExit) as exc_info:
        run_core_stages.main(["--demo"])

    assert exc_info.value.code == 130
    summaries = [event for event in _progress_events(progress_path) if event["type"] == "run_completion_summary"]
    assert len(summaries) == 1
    assert summaries[0]["summary"]["status"] == "cancelled"
    assert summaries[0]["summary"]["failed"][0]["exit_code"] == 130
