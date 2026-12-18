"""The baseline id of a frozen calibration names what decides, not when it was fitted."""

from __future__ import annotations

import itertools
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis import run_core_stages
from src.config_utils import preprocess_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _config(mode: str = "MoSK") -> dict:
    cfg = preprocess_config(yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8")))
    cfg["pipeline"]["modulation"] = mode
    return cfg


def _thresholds(timestamp: float, *, threshold: float = 0.25, window: float = 4.0) -> dict:
    return {
        "mosk_threshold": threshold,
        "rho_cc_measured": float("nan"),
        "q_values": [timestamp],
        "__meta__": {
            "timestamp": timestamp,
            "calibration_seed_ids": [0, 1, 2],
            "decision_window_used": window,
        },
    }


def _snapshot(monkeypatch: pytest.MonkeyPatch, thresholds: dict) -> dict:
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: thresholds)
    snapshot = core._build_freeze_snapshot(_config(), "pipeline.Nm_per_symbol", 5000, [0, 1, 2], False)
    assert snapshot is not None
    return snapshot


def test_baseline_id_does_not_change_with_the_calibration_time_stamp(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _snapshot(monkeypatch, _thresholds(1000.0))
    second = _snapshot(monkeypatch, _thresholds(2000.0))

    assert first["baseline_id"] == second["baseline_id"]


def test_snapshot_still_stores_the_thresholds_with_their_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    thresholds = _thresholds(1000.0)
    snapshot = _snapshot(monkeypatch, thresholds)

    assert snapshot["thresholds"] is thresholds
    assert snapshot["thresholds"]["__meta__"]["timestamp"] == 1000.0
    assert set(snapshot) == {
        "thresholds", "noise", "freeze_noise", "detector_mode", "baseline_id", "sweep_param", "baseline_value"
    }
    assert len(snapshot["baseline_id"]) == 12


@pytest.mark.parametrize(
    "changed",
    [
        _thresholds(1000.0, threshold=0.5),
        _thresholds(1000.0, window=5.0),
    ],
    ids=["threshold value", "calibrated decision window"],
)
def test_baseline_id_changes_with_what_decides(monkeypatch: pytest.MonkeyPatch, changed: dict) -> None:
    reference = _snapshot(monkeypatch, _thresholds(1000.0))
    other = _snapshot(monkeypatch, changed)

    assert other["baseline_id"] != reference["baseline_id"]


def test_baseline_id_changes_with_the_noise_of_the_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: _thresholds(1000.0))
    cfg = _config()
    reference = core._build_freeze_snapshot(cfg, "pipeline.Nm_per_symbol", 5000, [0, 1, 2], False)
    hotter = _config()
    hotter["sim"]["temperature_K"] = float(hotter["sim"].get("temperature_K", 310.0)) + 20.0
    other = core._build_freeze_snapshot(hotter, "pipeline.Nm_per_symbol", 5000, [0, 1, 2], False)

    assert reference is not None and other is not None
    assert reference["noise"] != other["noise"]
    assert other["baseline_id"] != reference["baseline_id"]


class _InlinePool:
    _max_workers = 1

    def get_pool(self, max_workers: Any = None) -> "_InlinePool":
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    def cancel_pending(self) -> None:
        pass

    def force_kill(self) -> None:
        pass

    def shutdown(self, *args: Any, **kwargs: Any) -> None:
        pass


def test_frozen_stage1_rerun_after_recalibration_keeps_one_baseline_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A resumed run after --recalibrate with equal thresholds names the same baseline."""
    clock = itertools.count(1000)

    def fake_run_sequence(cfg: dict) -> dict:
        return {"errors": 1, "sequence_length": int(cfg["pipeline"]["sequence_length"]), "stats_da": [], "stats_sero": []}

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(core, "global_pool", _InlinePool())
    # Every calibration returns the same threshold with a new time stamp, as a refit does.
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: _thresholds(float(next(clock))))
    monkeypatch.setattr(core, "_measure_rho_for_seed", lambda cfg, mode: float("nan"))
    monkeypatch.setattr(core, "estimate_isi_overlap_ratio", lambda cfg: 0.0)
    monkeypatch.setattr(core, "read_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(core, "project_root", tmp_path)
    monkeypatch.setattr(core, "run_zero_signal_noise_analysis", lambda **kwargs: None)
    for name in ("MCVD_CONFIG_PATH", "MCVD_PROGRESS_PATH", "MCVD_DASHBOARD_CLEANUP_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    config_path = tmp_path / "default.yaml"
    config_path.write_text((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    def run(nm_grid: str, *extra: str) -> None:
        exit_code = run_core_stages.main(
            [
                "--config", str(config_path), "--mode", "MoSK", "--run-stages", "1", "--nm-grid", nm_grid,
                "--num-seeds", "2", "--sequence-length", "10", "--progress", "none", "--no-log",
                "--no-transcript", "--disable-isi", "--max-workers", "1", "--freeze-calibration", *extra,
            ]
        )
        assert exit_code == 0

    run("5000")
    run("5000,8000", "--resume", "--recalibrate")

    table = pd.read_csv(tmp_path / "results" / "data" / "ser_vs_nm_mosk.csv")
    assert sorted(table["pipeline_Nm_per_symbol"]) == [5000, 8000]
    assert table["calibration_frozen"].all()
    assert table["calibration_baseline_id"].nunique() == 1
