"""Stage 9: a symbol period at which no seed returns a result gets no row."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest

from analysis.services import sweeps
from analysis.stages import stage09_ts_sweep

BUDGET_ERROR = (
    "Electrical sampling budget exceeded: Ts*sample_rate*sequence_length=22540000 samples "
    "exceeds noise.max_electrical_sequence_samples=20000000."
)


def _sweep_cfg() -> Dict[str, Any]:
    return {
        "pipeline": {
            "modulation": "MoSK",
            "Nm_per_symbol": 2000,
            "csk_levels": 4,
            "use_control_channel": False,
            "channel_profile": "dual",
            "sequence_length": 50,
        },
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
        "sim": {"dt_s": 0.01},
        "noise": {},
    }


def _run_sweep_main(
    monkeypatch, tmp_path: Path, run_single_instance, calibrate=None, *, seeds: int = 2, resume: bool = False
) -> int:
    monkeypatch.setattr(stage09_ts_sweep, "_load_cfg", _sweep_cfg)
    monkeypatch.setattr(stage09_ts_sweep, "_apply_correlation_policy", lambda cfg, mode: None)
    monkeypatch.setattr(stage09_ts_sweep, "resolve_anchor_distance", lambda cfg, mode: (25.0, 2000.0))
    monkeypatch.setattr(stage09_ts_sweep, "calculate_dynamic_symbol_period", lambda distance, cfg: 10.0)
    monkeypatch.setattr(stage09_ts_sweep, "_resolve_decision_window", lambda cfg, ts, dt: 0.6 * ts)
    monkeypatch.setattr(stage09_ts_sweep, "calibrate_thresholds_cached", calibrate or (lambda cfg, seeds: {}))
    monkeypatch.setattr(stage09_ts_sweep, "run_single_instance", run_single_instance)
    monkeypatch.setattr(stage09_ts_sweep, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(stage09_ts_sweep, "plot_results", lambda *args, **kwargs: None)
    monkeypatch.setattr(stage09_ts_sweep, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep_snr_vs_ts.py",
            "--mode", "MoSK",
            "--no-ctrl",
            "--anchor-nm-policy", "cli",
            "--nm", "2000",
            "--ts-grid", "1x,2x",
            "--seeds", str(seeds),
            *(["--resume"] if resume else []),
            "--output-dir", str(tmp_path),
            "--progress", "none",
            "--no-log",
        ],
    )
    return stage09_ts_sweep.main()


def _seed_result(cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    return {"modulation": "MoSK", "sequence_length": 50, "errors": 10 + seed, "detector_mode": "zscore"}


@pytest.mark.parametrize("resume", [False, True])
def test_changing_seed_count_recomputes_cached_periods(monkeypatch, tmp_path: Path, resume: bool) -> None:
    # Isolate the CSV reuse check from the per-seed cache on disk.
    monkeypatch.setattr(stage09_ts_sweep, "read_seed_cache", lambda *args, **kwargs: None)
    calls = []

    def run(cfg, seed, attach_isi_meta=True):
        calls.append(seed)
        return _seed_result(cfg, seed)

    assert _run_sweep_main(monkeypatch, tmp_path, run, seeds=1) == 0
    path = tmp_path / "snr_vs_ts_mosk.csv"
    previous = pd.read_csv(path)
    assert previous["ser"].tolist() == pytest.approx([0.20, 0.20])
    calls.clear()
    assert _run_sweep_main(monkeypatch, tmp_path, run, seeds=3, resume=resume) == 0
    current = pd.read_csv(path)
    assert calls == [0, 1, 2, 0, 1, 2]
    assert current["ser"].tolist() == pytest.approx([0.22, 0.22])
    assert set(previous["stage09_config_hash"]).isdisjoint(current["stage09_config_hash"])

    calls.clear()
    assert _run_sweep_main(monkeypatch, tmp_path, run, seeds=3, resume=resume) == 0
    assert not calls


def test_point_without_seed_result_is_skipped_with_warning(monkeypatch, tmp_path: Path, capsys) -> None:
    def run_single_instance(cfg, seed, attach_isi_meta=True):
        if cfg["pipeline"]["symbol_period_s"] > 15.0:
            sweeps._record_seed_failure(seed, RuntimeError("engine failed at this period"))
            return None
        return _seed_result(cfg, seed)

    rc = _run_sweep_main(monkeypatch, tmp_path, run_single_instance)

    out = capsys.readouterr().out
    assert rc == 0
    table = pd.read_csv(tmp_path / "snr_vs_ts_mosk.csv")
    assert table["Ts_multiplier"].tolist() == [1.0]
    assert table["ser"].tolist() == [pytest.approx(21 / 100)]
    assert "WARNING:" in out
    assert "point Ts_multiplier=2 skipped, no row written" in out
    assert "seed 1: RuntimeError: engine failed at this period" in out
    assert "1 point(s) skipped without a row (Ts_multiplier = 2)" in out


def test_sweep_without_any_seed_result_fails_and_writes_no_table(monkeypatch, tmp_path: Path, capsys) -> None:
    def run_single_instance(cfg, seed, attach_isi_meta=True):
        sweeps._record_seed_failure(seed, RuntimeError("engine failed"))
        return None

    rc = _run_sweep_main(monkeypatch, tmp_path, run_single_instance)

    out = capsys.readouterr().out
    assert rc != 0
    assert not (tmp_path / "snr_vs_ts_mosk.csv").exists()
    assert "ERROR:" in out
    assert "no row was written" in out
    assert "seed 1: RuntimeError: engine failed" in out


def test_sweep_refused_for_sample_budget_fails_and_writes_no_table(monkeypatch, tmp_path: Path, capsys) -> None:
    def calibrate(cfg, seeds):
        raise RuntimeError(
            "MoSK threshold calibration collected no finite samples; 12 calibration run(s) failed; "
            f"last error: ValueError: {BUDGET_ERROR}"
        )

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        raise AssertionError("no seed is run without thresholds")

    rc = _run_sweep_main(monkeypatch, tmp_path, run_single_instance, calibrate=calibrate)

    out = capsys.readouterr().out
    # A sweep process without any row ends with an error, also when the cause is a sample budget:
    # the suite merges the part tables it finds, and must not find one of an earlier run.
    assert rc == 1
    assert not (tmp_path / "snr_vs_ts_mosk.csv").exists()
    assert "point Ts_multiplier=1 skipped, no row written" in out
    assert "point Ts_multiplier=2 skipped, no row written" in out
    assert "ERROR:" in out
    assert "refuses the record of every point for a sample budget" in out
    assert "Electrical sampling budget exceeded" in out


def test_sweep_without_a_row_fails_beside_the_table_of_an_earlier_run(monkeypatch, tmp_path: Path, capsys) -> None:
    """The process must not end normally and leave the table of another configuration to be merged."""
    earlier = tmp_path / "snr_vs_ts_mosk.csv"
    pd.DataFrame(
        [{"Ts_multiplier": 1.0, "ser": 0.4, "Nm_per_symbol": 2000.0, "stage09_config_hash": "another_configuration"}]
    ).to_csv(earlier, index=False)

    def calibrate(cfg, seeds):
        raise RuntimeError(f"MoSK threshold calibration collected no finite samples; last error: ValueError: {BUDGET_ERROR}")

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        raise AssertionError("no seed is run without thresholds")

    rc = _run_sweep_main(monkeypatch, tmp_path, run_single_instance, calibrate=calibrate)

    out = capsys.readouterr().out
    assert rc == 1
    assert "ERROR:" in out and "no row was written" in out
