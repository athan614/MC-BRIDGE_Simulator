"""Tests for analysis file-lock ownership, recovery, and write safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis import core_analysis_backend as core


def test_with_file_lock_normal_path_invokes_fn_under_lock(tmp_path: Path) -> None:
    csv_path = tmp_path / "normal.csv"
    lock_path = csv_path.with_suffix(".csv.lock")
    calls: list[bool] = []

    def write_fn() -> None:
        calls.append(lock_path.exists())
        csv_path.write_text("written", encoding="utf-8")

    core._with_file_lock(csv_path, write_fn, timeout_s=1.0)

    assert calls == [True]
    assert csv_path.read_text(encoding="utf-8") == "written"
    assert not lock_path.exists()


def test_with_file_lock_timeout_does_not_invoke_fn_or_remove_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "blocked.csv"
    lock_path = csv_path.with_suffix(".csv.lock")
    lock_path.write_text("active", encoding="utf-8")
    calls: list[str] = []
    open_attempts = 0
    times = iter([0.0, 1.0])

    def always_locked(*args: object, **kwargs: object) -> int:
        nonlocal open_attempts
        open_attempts += 1
        raise FileExistsError("still locked")

    def write_fn() -> None:
        calls.append("called")
        csv_path.write_text("should not write", encoding="utf-8")

    monkeypatch.setattr(core.os, "open", always_locked)
    monkeypatch.setattr(core.time, "time", lambda: next(times, 1.0))
    monkeypatch.setattr(core.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="Refusing to write without lock protection"):
        core._with_file_lock(csv_path, write_fn, timeout_s=0.1)

    assert calls == []
    assert open_attempts == 1
    assert not csv_path.exists()
    assert lock_path.exists()
