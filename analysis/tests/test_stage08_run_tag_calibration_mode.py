"""Stage 08 rows computed with frozen thresholds and with per-point thresholds are kept apart.

The study is run through its main() with the engine replaced by a stand-in whose
error rate tells the two calibration modes apart, and with only the temperature
sweep enabled.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from analysis.studies import sensitivity_study

FROZEN_SER = 0.0
PER_POINT_SER = 0.25
T_POINTS = 10 * 2  # ten temperatures, CTRL on and off


class _Stopped(Exception):
    """Stands for a run that is stopped part way."""


def _base_cfg() -> dict[str, Any]:
    return {
        "pipeline": {
            "modulation": "MoSK",
            "distance_um": 15.0,
            "use_control_channel": True,
            "Nm_per_symbol": 1000,
            "sequence_length": 50,
        },
        "neurotransmitters": {"DA": {"D_m2_s": 7.6e-10}, "SERO": {"D_m2_s": 4.5e-10}},
        "detection": {},
        "noise": {},
        "sim": {"dt_s": 0.01, "temperature_K": 310.0},
    }


class _Engine:
    """Counts the points the study computes and marks each with its calibration mode."""

    def __init__(self) -> None:
        self.points = 0
        self.fail_after: int | None = None

    def calibrate(self, cfg: dict, seeds: list[int], *args: Any, **kwargs: Any) -> dict:
        return {"mosk_threshold": 0.0}

    def run(self, cfg: dict, seed: int, attach_isi_meta: bool = True) -> dict:
        return {"frozen": bool(cfg["pipeline"].get("_freeze_calibration_active", False))}

    def aggregate(self, cfg: dict, results: list[dict]) -> dict:
        if self.fail_after is not None and self.points >= self.fail_after:
            raise _Stopped("run stopped")
        self.points += 1
        metrics = sensitivity_study._nan_metric_dict()
        frozen = all(res["frozen"] for res in results)
        metrics["snr_db"] = 12.0
        metrics["ser_eval"] = FROZEN_SER if frozen else PER_POINT_SER
        return metrics


class _Recorder:
    def __init__(self) -> None:
        self.figures: list[tuple[str, set]] = []

    def plot_param(self, df: pd.DataFrame, x: str, out_png: Path, *args: Any, **kwargs: Any) -> None:
        tags = set(df["run_tag"]) if "run_tag" in df.columns else set()
        self.figures.append((out_png.name, tags))


def _snapshots(base_cfg, anchor_distance, nm_anchor, ctrl_states, detector_mode, seeds):
    return {
        bool(use_ctrl): {"thresholds": {"mosk_threshold": 0.0}, "baseline_id": "frozen", "freeze_noise": False}
        for use_ctrl in ctrl_states
    }


def _run_points_in_process(tasks, progress, context) -> None:
    sensitivity_study._point_worker_init(context)
    for task in tasks:
        sensitivity_study._run_point_task(task)
        progress.update(1)


def _detection_window(cfg: dict, Ts: float) -> float:
    cfg.setdefault("detection", {})["decision_window_s"] = Ts
    cfg["pipeline"]["time_window_s"] = Ts
    cfg["sim"]["time_window_s"] = Ts
    return Ts


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    engine = _Engine()
    recorder = _Recorder()
    monkeypatch.setattr(sensitivity_study, "project_root", tmp_path)
    monkeypatch.setattr(sensitivity_study, "_SEED_WORKERS", 1)
    monkeypatch.setattr(sensitivity_study, "_POINT_WORKERS", 1)
    monkeypatch.setattr(sensitivity_study, "_POINT_WORKER_CONTEXT", {})
    monkeypatch.setattr(sensitivity_study, "_STAGE8_FREEZE_SNAPSHOTS", {})
    monkeypatch.setattr(sensitivity_study, "_load_cfg", lambda: copy.deepcopy(_base_cfg()))
    monkeypatch.setattr(sensitivity_study, "_resolve_anchor_nm", lambda *args, **kwargs: (1000.0, "calibrated"))
    monkeypatch.setattr(sensitivity_study, "_ensure_anchor_nm", lambda base_cfg, d, nm, *args, **kwargs: (nm, "calibrated", 0.0))
    monkeypatch.setattr(sensitivity_study, "calculate_dynamic_symbol_period", lambda distance, cfg: 5.0)
    monkeypatch.setattr(sensitivity_study, "_resolve_detection_window", _detection_window)
    monkeypatch.setattr(sensitivity_study, "_build_stage8_freeze_snapshots", _snapshots)
    monkeypatch.setattr(sensitivity_study, "calibrate_thresholds_cached", engine.calibrate)
    monkeypatch.setattr(sensitivity_study, "run_single_instance", engine.run)
    monkeypatch.setattr(sensitivity_study, "_aggregate_results", engine.aggregate)
    monkeypatch.setattr(sensitivity_study, "worker_init", lambda: None)
    monkeypatch.setattr(sensitivity_study, "_run_point_tasks_parallel", _run_points_in_process)
    monkeypatch.setattr(sensitivity_study, "_plot_param", recorder.plot_param)
    monkeypatch.setattr(sensitivity_study, "_plot_ctrl_delta_1d", lambda *args, **kwargs: None)
    for name in (
        "run_sensitivity_D",
        "run_sensitivity_binding",
        "run_sensitivity_device",
        "run_sensitivity_correlation",
        "run_ctrl_benefit_regime",
    ):
        monkeypatch.setattr(sensitivity_study, name, lambda *args, **kwargs: pd.DataFrame())

    def run(*flags: str) -> int:
        """Run the study; return the number of points it computed."""
        sensitivity_study._STAGE8_FREEZE_SNAPSHOTS = {}
        before = engine.points
        monkeypatch.setattr(
            sys,
            "argv",
            ["sensitivity_study.py", "--seeds", "2", "--seed-workers", "1", "--progress", "none", "--no-log", *flags],
        )
        sensitivity_study.main()
        return engine.points - before

    table = tmp_path / "results" / "data" / "sensitivity_T_mosk_snr.csv"
    delta = tmp_path / "results" / "data" / "sensitivity_T_ctrl_delta_mosk_snr.csv"
    return run, engine, recorder, table, delta


def _rows_by_tag(table: Path) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(table)
    return {str(tag): group for tag, group in df.groupby("run_tag")}


def test_run_tag_depends_on_the_calibration_mode() -> None:
    cfg = _base_cfg()
    frozen = argparse.Namespace(metric="snr", detector_mode=None, seeds=2, target_ser=0.01, freeze_calibration=True)
    per_point = argparse.Namespace(metric="snr", detector_mode=None, seeds=2, target_ser=0.01, freeze_calibration=False)

    assert sensitivity_study._build_run_tag(cfg, 15.0, 1000.0, False, frozen) != sensitivity_study._build_run_tag(
        cfg, 15.0, 1000.0, False, per_point
    )


@pytest.mark.parametrize("point_workers", ["1", "2"])
def test_run_without_freezing_after_a_frozen_run_computes_its_own_points(study, point_workers: str) -> None:
    run, _engine, recorder, table, delta = study

    assert run("--point-workers", point_workers, "--freeze-calibration") == T_POINTS
    assert run("--point-workers", point_workers) == T_POINTS

    groups = _rows_by_tag(table)
    current = [tag for tag, rows in groups.items() if not rows["freeze_calibration"].astype(bool).any()]
    assert len(current) == 1
    rows = groups[current[0]]
    assert len(rows) == T_POINTS
    assert set(rows["ser_eval"]) == {PER_POINT_SER}
    # Every tag holds rows of one calibration mode only.
    for rows_of_tag in groups.values():
        assert rows_of_tag["freeze_calibration"].nunique() == 1
    # The figure and the CTRL difference table of the second run use its own rows only.
    assert recorder.figures[-1] == ("fig_sensitivity_T_mosk_snr.png", {current[0]})
    df_delta = pd.read_csv(delta)
    assert set(df_delta["run_tag"]) == {current[0]}
    assert set(df_delta["ser_on"]) == {PER_POINT_SER}


@pytest.mark.parametrize("point_workers", ["1", "2"])
def test_frozen_rows_stay_beside_per_point_rows(study, point_workers: str) -> None:
    """Serial points keep the rows of the other run tag, as parallel points do."""
    run, _engine, _recorder, table, _delta = study

    run("--point-workers", point_workers, "--freeze-calibration")
    run("--point-workers", point_workers)

    groups = _rows_by_tag(table)
    assert len(groups) == 2
    modes = sorted(bool(rows["freeze_calibration"].iloc[0]) for rows in groups.values())
    assert modes == [False, True]
    assert all(len(rows) == T_POINTS for rows in groups.values())
    # The rows of the first run are still there, so the same command finds them again.
    assert run("--point-workers", point_workers, "--freeze-calibration") == 0


def test_appending_a_row_keeps_rows_of_other_run_tags_and_distances(tmp_path: Path) -> None:
    table = tmp_path / "sensitivity_T_mosk_snr.csv"
    keys = ["run_tag", "distance_um", "T_K", "use_ctrl"]
    pd.DataFrame(
        [
            {"run_tag": "earlier", "distance_um": 15.0, "T_K": 310.0, "use_ctrl": True, "ser_eval": 0.1},
            {"run_tag": "earlier", "distance_um": 15.0, "T_K": 320.0, "use_ctrl": True, "ser_eval": 0.2},
            {"run_tag": "current", "distance_um": 25.0, "T_K": 310.0, "use_ctrl": True, "ser_eval": 0.3},
            {"run_tag": "current", "distance_um": 15.0, "T_K": 310.0, "use_ctrl": True, "ser_eval": 0.4},
        ]
    ).to_csv(table, index=False)

    row = {"run_tag": "current", "distance_um": 15.0, "T_K": 310.0, "use_ctrl": True, "ser_eval": 0.5}
    sensitivity_study._append_row_atomic(table, row, keys, run_tag="current", distance_um=15.0)

    df = pd.read_csv(table)
    # The row with the same keys is replaced; every other row stays.
    assert len(df) == 4
    assert sorted(df["ser_eval"]) == [0.1, 0.2, 0.3, 0.5]


def test_resume_in_the_other_mode_does_not_reuse_or_mix_rows(study) -> None:
    run, engine, recorder, table, _delta = study

    run("--point-workers", "2", "--freeze-calibration")
    # A recomputation without freezing is stopped after three points ...
    engine.fail_after = engine.points + 3
    with pytest.raises(_Stopped):
        run("--point-workers", "2", "--force")
    engine.fail_after = None
    # ... and resumed: it keeps its three points and computes the other ones.
    assert run("--point-workers", "2", "--resume") == T_POINTS - 3

    groups = _rows_by_tag(table)
    for rows in groups.values():
        assert rows["freeze_calibration"].nunique() == 1
        assert len(rows) == T_POINTS
    per_point = [rows for rows in groups.values() if not bool(rows["freeze_calibration"].iloc[0])]
    assert len(per_point) == 1
    assert set(per_point[0]["ser_eval"]) == {PER_POINT_SER}
    assert len(recorder.figures[-1][1]) == 1


def test_same_mode_without_resume_still_reuses_its_rows(study) -> None:
    run, _engine, _recorder, table, _delta = study

    assert run("--point-workers", "1", "--freeze-calibration") == T_POINTS
    assert run("--point-workers", "1", "--freeze-calibration") == 0
    assert len(pd.read_csv(table)) == T_POINTS


@pytest.mark.parametrize("persistent", [False, True])
def test_sensitivity_csv_handles_windows_file_locks(monkeypatch, tmp_path: Path, persistent: bool) -> None:
    path = tmp_path / "sensitivity.csv"
    path.write_text("value\n1\n", encoding="utf-8")
    original = path.read_bytes()
    replace = sensitivity_study.os.replace
    calls = 0

    def locked_replace(source, target):
        nonlocal calls
        calls += 1
        if persistent or calls == 1:
            error = PermissionError("file in use")
            setattr(error, "winerror", 5)
            raise error
        return replace(source, target)

    monkeypatch.setattr(sensitivity_study.os, "replace", locked_replace)
    updated = pd.DataFrame({"value": [1, 2]})
    if persistent:
        with pytest.raises(PermissionError, match="file in use"):
            sensitivity_study._save_csv_atomic(updated, path)
        assert calls == 4
        assert path.read_bytes() == original
    else:
        sensitivity_study._save_csv_atomic(updated, path)
        assert calls == 2
        pd.testing.assert_frame_equal(pd.read_csv(path), updated)
