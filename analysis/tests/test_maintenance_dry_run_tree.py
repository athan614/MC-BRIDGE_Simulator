"""A maintenance dry run leaves every file and folder exactly as it was.

Each maintenance action of both runners (``mc-bridge`` through
``core_analysis_backend.main`` and ``mc-bridge-pipeline`` through
``run_master.main``) is run with ``--maintenance-dry-run`` on a populated
temporary project, and the whole tree is compared byte for byte before and
after. Guard tests check that the same actions without a dry run still change
the tables, the resume state and the log as before.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

from analysis import core_analysis_backend as core
from analysis import run_master
from analysis.common import maintenance_suite

LOG_TEXT = "# earlier maintenance session\n"
STATE = {"stage1": {"status": "done"}, "stage2": {"status": "done"}}


def _write_csv(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _populate(root: Path) -> None:
    data = root / "results" / "data"
    cache = root / "results" / "cache"
    _write_csv(data / "lod_vs_distance_mosk.csv", ["distance_um", "lod_nm"], [[25, 100], [45, 200]])
    _write_csv(data / "lod_vs_distance_csk.csv", ["distance_um", "lod_nm"], [[45, 300], [60, 400]])
    _write_csv(data / "hybrid_hds_grid.csv", ["distance_um", "ser"], [[45, 0.1], [75, 0.2]])
    _write_csv(data / "ser_vs_nm_mosk.csv", ["pipeline_Nm_per_symbol", "ser"], [[1000, 0.1], [2000, 0.05]])
    _write_csv(data / "ser_vs_nm_csk_ctrl.csv", ["Nm", "ser"], [[1000, 0.2], [4000, 0.01]])
    _write_csv(data / "noise_only_mosk.csv", ["sigma"], [[1.0]])
    _write_csv(data / "device_fom_mosk.csv", ["gm_S", "snr"], [[0.005, 3.0]])
    _write(data / "ser_vs_nm_mosk.csv.meta.json", "{}")
    _write(data / "thresholds_mosk_Nm1000_d45um_Ts5_x_0123456789abcdef.json", "{}")
    _write(cache / "thresholds_csk_old.json", "{}")
    _write(cache / "mosk" / "ser_vs_nm_wctrl" / "1000" / "seed_1.json", "{}")
    _write(cache / "mosk" / "ser_vs_nm_wctrl" / "2000" / "seed_1.json", "{}")
    _write(cache / "mosk" / "lod_state" / "wctrl" / "d45um_state.json", "{}")
    _write(cache / "mosk" / "lod_state" / "noctrl" / "d25um_state.json", "{}")
    _write(cache / "mosk" / "d45um" / "seed_1.json", "{}")
    _write(cache / "mosk" / "lod_search_wctrl" / "seed_1.json", "{}")
    _write(cache / "csk" / "guard_frontier_wctrl" / "seed_1.json", "{}")
    (cache / "hybrid" / "empty_dir").mkdir(parents=True)
    _write(cache / "run_master_state.json", json.dumps(STATE, indent=2))
    _write(root / "results" / "logs" / "maintenance.log", LOG_TEXT)
    _write(root / "outside_results.txt", "not part of results\n")


def _snapshot(root: Path) -> Dict[str, Tuple[str, Any]]:
    """Every folder and file below ``root`` with its bytes and modification time."""
    snap: Dict[str, Tuple[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            snap[rel] = ("dir", None)
        else:
            snap[rel] = ("file", (path.read_bytes(), path.stat().st_mtime_ns))
    return snap


def _assert_unchanged(before: Dict[str, Tuple[str, Any]], after: Dict[str, Tuple[str, Any]]) -> None:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(key for key in set(before) & set(after) if before[key] != after[key])
    assert (added, removed, changed) == ([], [], [])


def _closed_stdin() -> io.StringIO:
    stream = io.StringIO("")
    stream.close()
    return stream


# Every maintenance option of execute_maintenance_flags, each with the
# argument values that reach the most targets in the populated tree.
SUITE_ACTIONS: Dict[str, Dict[str, Any]] = {
    "nuke_results": {"nuke_results": True},
    "clear_threshold_cache all": {"clear_threshold_cache": []},
    "clear_threshold_cache mosk": {"clear_threshold_cache": ["mosk"]},
    "clear_lod_state all": {"clear_lod_state": []},
    "clear_lod_state mosk:45": {"clear_lod_state": ["mosk:45"]},
    "clear_lod_state 45": {"clear_lod_state": ["45"]},
    "clear_lod_state mosk": {"clear_lod_state": ["mosk"]},
    "clear_seed_cache all": {"clear_seed_cache": []},
    "clear_seed_cache ser_vs_nm": {"clear_seed_cache": ["ser_vs_nm"]},
    "clear_distance": {"clear_distance": [45.0]},
    "clear_nm": {"clear_nm": [1000.0]},
    "list_maintenance": {"list_maintenance": list(maintenance_suite.AVAILABLE_LIST_CATEGORIES)},
    "list_stages": {"list_stages": True},
    **{
        f"reset_stage {stage_id}": {"reset_stage": [stage_id]}
        for stage_id in sorted(maintenance_suite.STAGE_REGISTRY, key=int)
    },
    "reset_stage all stages": {"reset_stage": sorted(maintenance_suite.STAGE_REGISTRY, key=int)},
}


def _suite_args(dry_run: bool, log: Any, **action: Any) -> SimpleNamespace:
    values: Dict[str, Any] = {"yes": True, "maintenance_log": log, "maintenance_dry_run": dry_run}
    values.update(action)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("log", [None, "results/logs/maintenance.log"])
@pytest.mark.parametrize("name", sorted(SUITE_ACTIONS))
def test_dry_run_of_each_maintenance_action_changes_nothing(tmp_path, monkeypatch, name, log) -> None:
    _populate(tmp_path)
    monkeypatch.setattr(sys, "stdin", _closed_stdin())
    before = _snapshot(tmp_path)

    maintenance_suite.execute_maintenance_flags(_suite_args(True, log, **SUITE_ACTIONS[name]), tmp_path)

    _assert_unchanged(before, _snapshot(tmp_path))


def test_dry_run_of_clear_distance_reports_rows_per_table(tmp_path, capsys) -> None:
    _populate(tmp_path)

    maintenance_suite.execute_maintenance_flags(_suite_args(True, None, clear_distance=[45.0]), tmp_path)

    out = capsys.readouterr().out
    data = Path("results") / "data"
    assert f"[dry-run] would remove 1 row(s) from {data / 'lod_vs_distance_csk.csv'}" in out
    assert f"[dry-run] would remove 1 row(s) from {data / 'lod_vs_distance_mosk.csv'}" in out
    assert f"[dry-run] would remove 1 row(s) from {data / 'hybrid_hds_grid.csv'}" in out
    assert f"[dry-run] would remove {Path('results') / 'cache' / 'mosk' / 'd45um'}" in out
    assert "updated " not in out


def test_dry_run_of_clear_nm_reports_rows_per_table(tmp_path, capsys) -> None:
    _populate(tmp_path)

    maintenance_suite.execute_maintenance_flags(_suite_args(True, None, clear_nm=[1000.0]), tmp_path)

    out = capsys.readouterr().out
    data = Path("results") / "data"
    assert f"[dry-run] would remove 1 row(s) from {data / 'ser_vs_nm_mosk.csv'}" in out
    assert f"[dry-run] would remove 1 row(s) from {data / 'ser_vs_nm_csk_ctrl.csv'}" in out
    seed_dir = Path("results") / "cache" / "mosk" / "ser_vs_nm_wctrl" / "1000"
    assert f"[dry-run] would remove {seed_dir}" in out


def test_dry_run_says_that_the_log_is_not_written(tmp_path, capsys) -> None:
    _populate(tmp_path)

    maintenance_suite.execute_maintenance_flags(
        _suite_args(True, "results/logs/maintenance.log", clear_nm=[1000.0]), tmp_path
    )

    assert "[dry-run] maintenance log not written:" in capsys.readouterr().out
    assert (tmp_path / "results" / "logs" / "maintenance.log").read_text(encoding="utf-8") == LOG_TEXT


# --- the two runners ---------------------------------------------------------

RUNNER_FLAGS: Dict[str, List[str]] = {
    "--nuke-results": ["--nuke-results"],
    "--clear-threshold-cache": ["--clear-threshold-cache"],
    "--clear-lod-state": ["--clear-lod-state", "all"],
    "--clear-seed-cache": ["--clear-seed-cache"],
    "--clear-distance": ["--clear-distance", "45"],
    "--clear-nm": ["--clear-nm", "1000"],
    "--reset-stage": ["--reset-stage", "1", "2", "12"],
    "--list-maintenance": ["--list-maintenance", "overview", "thresholds"],
    "--list-stages": ["--list-stages"],
    "all options together": [
        "--nuke-results", "--clear-threshold-cache", "--clear-lod-state", "all",
        "--clear-seed-cache", "--clear-distance", "45", "--clear-nm", "1000",
        "--reset-stage", "1", "2",
    ],
}

PIPELINE_ONLY_FLAGS: Dict[str, List[str]] = {
    "--clear-run-state": ["--clear-run-state", "stage1", "missing_step"],
    "--reset cache": ["--reset", "cache"],
    "--reset all": ["--reset", "all"],
    "--clear-run-state with the suite options": [
        "--clear-run-state", "stage1", "--clear-distance", "45", "--clear-nm", "1000",
    ],
}


def _run_pipeline_main(monkeypatch, root: Path, argv: List[str]) -> None:
    monkeypatch.setattr(run_master, "project_root", root)
    monkeypatch.setattr(run_master, "STATE_FILE", root / "results" / "cache" / "run_master_state.json")
    monkeypatch.setattr(sys, "argv", ["run_master.py", *argv])
    monkeypatch.setattr(sys, "stdin", _closed_stdin())
    run_master.main()


def _run_core_main(monkeypatch, root: Path, argv: List[str]) -> None:
    monkeypatch.setattr(core, "project_root", root)
    monkeypatch.setattr(core, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(sys, "argv", ["core_analysis_backend.py", *argv])
    monkeypatch.setattr(sys, "stdin", _closed_stdin())
    core.main()


@pytest.mark.parametrize("log", [[], ["--maintenance-log", "results/logs/maintenance.log"]])
@pytest.mark.parametrize("name", sorted({**RUNNER_FLAGS, **PIPELINE_ONLY_FLAGS}))
def test_pipeline_runner_dry_run_changes_nothing(tmp_path, monkeypatch, name, log) -> None:
    _populate(tmp_path)
    before = _snapshot(tmp_path)
    flags = {**RUNNER_FLAGS, **PIPELINE_ONLY_FLAGS}[name]

    _run_pipeline_main(monkeypatch, tmp_path, ["--maintenance-only", "--maintenance-dry-run", *flags, *log])

    _assert_unchanged(before, _snapshot(tmp_path))


@pytest.mark.parametrize("log", [[], ["--maintenance-log", "results/logs/maintenance.log"]])
@pytest.mark.parametrize("name", sorted(RUNNER_FLAGS))
def test_core_runner_dry_run_changes_nothing(tmp_path, monkeypatch, name, log) -> None:
    _populate(tmp_path)
    before = _snapshot(tmp_path)

    _run_core_main(monkeypatch, tmp_path, ["--maintenance-only", "--maintenance-dry-run", *RUNNER_FLAGS[name], *log])

    _assert_unchanged(before, _snapshot(tmp_path))


def test_dry_run_of_clear_run_state_lists_the_steps(tmp_path, monkeypatch, capsys) -> None:
    _populate(tmp_path)

    _run_pipeline_main(
        monkeypatch,
        tmp_path,
        ["--maintenance-only", "--maintenance-dry-run", "--clear-run-state", "stage1", "missing_step"],
    )

    out = capsys.readouterr().out
    assert "[dry-run] would clear resume step 'stage1' from run_master_state.json" in out
    assert "[dry-run] resume step 'missing_step' not found in run_master_state.json" in out
    assert "Cleared resume step" not in out


# --- without a dry run the actions work as before ------------------------------

def _rows(path: Path) -> List[List[str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def test_clear_distance_without_dry_run_still_rewrites_the_tables(tmp_path, capsys) -> None:
    _populate(tmp_path)
    data = tmp_path / "results" / "data"

    maintenance_suite.execute_maintenance_flags(_suite_args(False, "none", clear_distance=[45.0]), tmp_path)

    assert _rows(data / "lod_vs_distance_mosk.csv") == [["distance_um", "lod_nm"], ["25", "100"]]
    assert _rows(data / "lod_vs_distance_csk.csv") == [["distance_um", "lod_nm"], ["60", "400"]]
    assert _rows(data / "hybrid_hds_grid.csv") == [["distance_um", "ser"], ["75", "0.2"]]
    assert not (tmp_path / "results" / "cache" / "mosk" / "d45um").exists()
    assert not (tmp_path / "results" / "cache" / "mosk" / "lod_state" / "wctrl" / "d45um_state.json").exists()
    assert (tmp_path / "results" / "cache" / "mosk" / "lod_state" / "noctrl" / "d25um_state.json").exists()
    assert "(removed 1 row(s))" in capsys.readouterr().out


def test_clear_nm_without_dry_run_still_rewrites_the_tables(tmp_path) -> None:
    _populate(tmp_path)
    data = tmp_path / "results" / "data"
    ctx = maintenance_suite.MaintenanceContext(project_root=tmp_path, dry_run=False, log_path=None)

    removed = maintenance_suite.clear_nm(tmp_path, [1000.0], ctx, verbose=False)

    assert _rows(data / "ser_vs_nm_mosk.csv") == [["pipeline_Nm_per_symbol", "ser"], ["2000", "0.05"]]
    assert _rows(data / "ser_vs_nm_csk_ctrl.csv") == [["Nm", "ser"], ["4000", "0.01"]]
    assert not (tmp_path / "results" / "cache" / "mosk" / "ser_vs_nm_wctrl" / "1000").exists()
    assert (tmp_path / "results" / "cache" / "mosk" / "ser_vs_nm_wctrl" / "2000" / "seed_1.json").exists()
    assert removed == 3  # one seed folder and two table rows


def test_dry_run_counts_the_same_targets_as_the_real_run(tmp_path) -> None:
    _populate(tmp_path / "dry")
    _populate(tmp_path / "real")
    dry_ctx = maintenance_suite.MaintenanceContext(project_root=tmp_path / "dry", dry_run=True)
    real_ctx = maintenance_suite.MaintenanceContext(project_root=tmp_path / "real", dry_run=False)

    for action, value in ((maintenance_suite.clear_distance, [45.0]), (maintenance_suite.clear_nm, [1000.0])):
        dry = action(tmp_path / "dry", value, dry_ctx, verbose=False)
        real = action(tmp_path / "real", value, real_ctx, verbose=False)
        assert dry == real > 0


def test_clear_run_state_without_dry_run_still_edits_the_resume_state(tmp_path, monkeypatch, capsys) -> None:
    _populate(tmp_path)

    _run_pipeline_main(monkeypatch, tmp_path, ["--maintenance-only", "--clear-run-state", "stage1"])

    state = json.loads((tmp_path / "results" / "cache" / "run_master_state.json").read_text(encoding="utf-8"))
    assert state == {"stage2": {"status": "done"}}
    assert "Cleared resume step 'stage1' from run_master_state.json." in capsys.readouterr().out


def test_maintenance_log_is_still_written_without_dry_run(tmp_path) -> None:
    _populate(tmp_path)
    log = tmp_path / "results" / "logs" / "maintenance.log"

    maintenance_suite.execute_maintenance_flags(
        _suite_args(False, "results/logs/maintenance.log", clear_nm=[1000.0]), tmp_path
    )

    text = log.read_text(encoding="utf-8")
    assert text.startswith(LOG_TEXT)
    assert "maintenance session started" in text
    assert "removed results" in text
