"""A maintenance dry run lists its targets without asking and removes nothing."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis.common import maintenance_suite


def _results_tree(root: Path) -> tuple[Path, Path]:
    csv_path = root / "results" / "data" / "ser_vs_nm_mosk.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("pipeline_Nm_per_symbol,ser\n1000,0.1\n", encoding="utf-8")
    seed_dir = root / "results" / "cache" / "mosk" / "ser_vs_nm_ctrl"
    seed_dir.mkdir(parents=True)
    (seed_dir / "seed_1.json").write_text("{}", encoding="utf-8")
    return csv_path, seed_dir


def _stdin(state: str) -> io.StringIO:
    stream = io.StringIO("")
    if state == "closed":
        stream.close()
    return stream


def _args(**overrides) -> SimpleNamespace:
    values = {"yes": False, "maintenance_log": None, "maintenance_dry_run": True}
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("stdin_state", ["at_end", "closed"])
def test_dry_run_reset_stage_lists_targets_without_confirmation(tmp_path, monkeypatch, capsys, stdin_state) -> None:
    csv_path, seed_dir = _results_tree(tmp_path)
    monkeypatch.setattr(sys, "stdin", _stdin(stdin_state))

    assert maintenance_suite.execute_maintenance_flags(_args(reset_stage=["1"]), tmp_path)

    out = capsys.readouterr().out
    assert "Continue?" not in out
    assert f"[dry-run] would remove {csv_path.relative_to(tmp_path)}" in out
    assert f"[dry-run] would remove {seed_dir.relative_to(tmp_path)}" in out
    assert csv_path.exists()
    assert (seed_dir / "seed_1.json").exists()


def test_dry_run_reset_stage_says_when_there_is_nothing_to_remove(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(sys, "stdin", _stdin("closed"))

    assert maintenance_suite.execute_maintenance_flags(_args(reset_stage=["1"]), tmp_path)

    assert "nothing to remove" in capsys.readouterr().out


@pytest.mark.parametrize("stdin_state", ["at_end", "closed"])
def test_dry_run_nuke_results_lists_targets_without_confirmation(tmp_path, monkeypatch, capsys, stdin_state) -> None:
    csv_path, seed_dir = _results_tree(tmp_path)
    monkeypatch.setattr(sys, "stdin", _stdin(stdin_state))

    assert maintenance_suite.execute_maintenance_flags(_args(nuke_results=True), tmp_path)

    out = capsys.readouterr().out
    assert "Continue?" not in out
    assert f"[dry-run] would remove {Path('results') / 'data'}" in out
    assert "Cleared entire results/ tree." not in out
    assert csv_path.exists()
    assert (seed_dir / "seed_1.json").exists()


def test_reset_stage_without_dry_run_still_asks_and_declines_at_end_of_input(tmp_path, monkeypatch, capsys) -> None:
    csv_path, _ = _results_tree(tmp_path)
    monkeypatch.setattr(sys, "stdin", _stdin("at_end"))

    args = _args(reset_stage=["1"], maintenance_dry_run=False, maintenance_log="none")
    assert not maintenance_suite.execute_maintenance_flags(args, tmp_path)

    out = capsys.readouterr().out
    assert "Continue? [y/N]" in out
    assert "Skipped reset_stage (confirmation declined)." in out
    assert csv_path.exists()
