"""Threshold-cache maintenance finds the files where the analysis backend writes them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis.common import maintenance_suite
from analysis.dashboard import workspace
from src.config_utils import preprocess_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_cfg(modulation: str) -> dict:
    payload = yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    cfg = preprocess_config(payload)
    cfg["pipeline"]["modulation"] = modulation
    return cfg


def _write_backend_threshold_file(monkeypatch: pytest.MonkeyPatch, root: Path, modulation: str) -> Path:
    monkeypatch.setattr(core, "project_root", root)
    path = core._thresholds_filename(_default_cfg(modulation), list(range(10)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"mosk_threshold": 0.1}', encoding="utf-8")
    return path


def _args(**overrides) -> SimpleNamespace:
    values = {"yes": False, "maintenance_log": None, "maintenance_dry_run": False}
    values.update(overrides)
    return SimpleNamespace(**values)


def test_backend_threshold_files_lie_in_the_first_maintenance_folder(monkeypatch, tmp_path) -> None:
    path = _write_backend_threshold_file(monkeypatch, tmp_path, "MoSK")

    assert path.parent == tmp_path / maintenance_suite.THRESHOLD_CACHE_DIRS[0]
    assert maintenance_suite.threshold_cache_files(tmp_path) == [path]


def test_dashboard_preview_finds_the_backend_threshold_files(monkeypatch, tmp_path) -> None:
    mosk = _write_backend_threshold_file(monkeypatch, tmp_path, "MoSK")
    hybrid = _write_backend_threshold_file(monkeypatch, tmp_path, "Hybrid")
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "CACHE_DIR", tmp_path / "results" / "cache")

    assert workspace.preview_threshold_cache() == sorted([mosk, hybrid])
    assert workspace.preview_threshold_cache(["hybrid"]) == [hybrid]
    assert workspace.preview_threshold_cache(["all"]) == sorted([mosk, hybrid])


def test_clear_threshold_cache_removes_the_backend_threshold_files(monkeypatch, tmp_path, capsys) -> None:
    mosk = _write_backend_threshold_file(monkeypatch, tmp_path, "MoSK")
    hybrid = _write_backend_threshold_file(monkeypatch, tmp_path, "Hybrid")
    unrelated = tmp_path / "results" / "data" / "ser_vs_nm_mosk.csv"
    unrelated.write_text("x\n", encoding="utf-8")

    assert maintenance_suite.execute_maintenance_flags(_args(clear_threshold_cache=["mosk"]), tmp_path)
    assert not mosk.exists()
    assert hybrid.exists()
    assert unrelated.exists()
    assert "Cleared 1 threshold cache file(s)." in capsys.readouterr().out


def test_clear_threshold_cache_still_clears_the_earlier_folder(monkeypatch, tmp_path) -> None:
    current = _write_backend_threshold_file(monkeypatch, tmp_path, "MoSK")
    earlier = tmp_path / "results" / "cache" / "thresholds_mosk_earlier.json"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)

    assert set(workspace.preview_threshold_cache()) == {current, earlier}
    assert maintenance_suite.execute_maintenance_flags(_args(clear_threshold_cache=[]), tmp_path)
    assert not current.exists()
    assert not earlier.exists()


def test_dry_run_lists_the_backend_threshold_files_and_removes_nothing(monkeypatch, tmp_path, capsys) -> None:
    path = _write_backend_threshold_file(monkeypatch, tmp_path, "MoSK")

    args = _args(clear_threshold_cache=[], maintenance_dry_run=True)
    assert maintenance_suite.execute_maintenance_flags(args, tmp_path)

    out = capsys.readouterr().out
    assert f"[dry-run] would remove {path.relative_to(tmp_path)}" in out
    # The summary line of a dry run does not say that anything was cleared.
    assert "Would clear 1 threshold cache file(s)." in out
    assert "Cleared" not in out
    assert path.exists()


def test_maintenance_listing_shows_the_backend_threshold_files(monkeypatch, tmp_path) -> None:
    path = _write_backend_threshold_file(monkeypatch, tmp_path, "MoSK")
    lines: list[str] = []

    maintenance_suite._list_thresholds(tmp_path, lines.append)

    assert lines == ["Threshold cache files:", f"  {path.relative_to(tmp_path)}"]
