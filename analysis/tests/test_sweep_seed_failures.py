"""Sweep points at which no seed returned a result.

Such a point is skipped with a warning that names the sweep, the point, the number
of seeds and the last engine error, and a summary line lists the skipped points;
the rows of the other points are written. A sweep that writes no row at all,
although points and seeds were requested and the run was not cancelled, raises.
"""

from __future__ import annotations

import logging
import math
import re
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pandas as pd
import pytest

from analysis import core_analysis_backend as core
from analysis import run_core_stages
from analysis import run_final_analysis
from analysis.services import lod_search

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _InlinePool:
    """Runs each submitted job at once in this process."""

    _max_workers = 1

    def __init__(self) -> None:
        self.get_pool_calls = 0

    def get_pool(self, max_workers: Any = None) -> "_InlinePool":
        self.get_pool_calls += 1
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # pragma: no cover - the workers catch their own errors
            future.set_exception(exc)
        return future

    def cancel_pending(self) -> None:
        pass

    def force_kill(self) -> None:
        pass

    def shutdown(self, *args: Any, **kwargs: Any) -> None:
        pass


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Replace the engine and the worker pool; ``state['run']`` decides each seed's outcome."""
    state: dict[str, Any] = {"calls": [], "run": None, "pool": _InlinePool()}

    def fake_run_sequence(cfg: dict) -> dict:
        state["calls"].append(int(cfg["pipeline"]["random_seed"]))
        return state["run"](cfg)

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(core, "global_pool", state["pool"])
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: {})
    monkeypatch.setattr(core, "_measure_rho_for_seed", lambda cfg, mode: float("nan"))
    monkeypatch.setattr(core, "estimate_isi_overlap_ratio", lambda cfg: 0.0)
    monkeypatch.setattr(core, "read_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(core, "project_root", tmp_path)
    for name in ("MCVD_CONFIG_PATH", "MCVD_PROGRESS_PATH", "MCVD_DASHBOARD_CLEANUP_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    return state


def _sweep_cfg() -> dict:
    cfg = core.load_processed_config(core.preprocess_config_full, PROJECT_ROOT / "config" / "default.yaml")
    cfg["pipeline"].update(
        {"modulation": "MoSK", "sequence_length": 10, "enable_isi": False, "use_control_channel": False}
    )
    return cfg


def _seed_result(errors: int, length: int = 10) -> dict:
    return {
        "errors": errors,
        "sequence_length": length,
        "stats_da": [],
        "stats_sero": [],
        "transport_boundary": "free_space",
        "detection_window_anchor": "tail",
        "detection_window_start_s": float("nan"),
        "warmup_symbols": 0,
    }


def _run_sweep(csv_path: Path, seeds: list[int], values: list[float]) -> pd.DataFrame:
    return core.run_sweep(
        _sweep_cfg(),
        seeds,
        "pipeline.Nm_per_symbol",
        values,
        "SER vs Nm (MoSK)",
        progress_mode="none",
        persist_csv=csv_path,
        resume=False,
    )


def _engine_error(cfg: dict) -> dict:
    raise ValueError("engine refused the configuration")


def _ser_csv(tmp_path: Path) -> Path:
    return tmp_path / "data" / "ser_vs_nm_mosk__noctrl.csv"


def test_sweep_without_any_row_raises_and_writes_nothing(engine, tmp_path: Path) -> None:
    engine["run"] = _engine_error
    csv_path = _ser_csv(tmp_path)

    with pytest.raises(
        RuntimeError,
        match=r"SER vs Nm \(MoSK\): no row was written; no seed returned a result at any of the 2 point\(s\) "
        r"\(pipeline.Nm_per_symbol = 1000, 2000\); last error: seed 13: ValueError: engine refused the configuration",
    ):
        _run_sweep(csv_path, [11, 12, 13], [1000.0, 2000.0])

    assert sorted(engine["calls"]) == [11, 11, 12, 12, 13, 13]
    assert not csv_path.exists()
    staging = csv_path.parent / ".staging"
    assert not staging.exists() or not any(staging.iterdir())


def _budget_refusal_at(nm_refused: float) -> Callable[[dict], dict]:
    def run(cfg: dict) -> dict:
        if float(cfg["pipeline"]["Nm_per_symbol"]) == nm_refused:
            raise ValueError(
                "Electrical sampling budget exceeded: Ts*sample_rate*sequence_length=20278000 samples "
                "exceeds noise.max_electrical_sequence_samples=20000000."
            )
        return _seed_result(errors=1)

    return run


def test_refused_point_is_skipped_with_a_warning_and_the_other_points_are_written(
    engine, tmp_path: Path, caplog, capsys
) -> None:
    engine["run"] = _budget_refusal_at(2000.0)
    csv_path = _ser_csv(tmp_path)

    with caplog.at_level(logging.WARNING, logger=core.logger.name):
        df = _run_sweep(csv_path, [11, 12], [1000.0, 2000.0, 3000.0])

    assert list(df["pipeline.Nm_per_symbol"]) == [1000.0, 3000.0]
    written = pd.read_csv(csv_path)
    assert list(written["pipeline.Nm_per_symbol"]) == [1000.0, 3000.0]
    assert list(written["num_runs"]) == [2, 2]

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    point_warning = (
        "SER vs Nm (MoSK): point pipeline.Nm_per_symbol=2000 skipped, no row written: none of 2 seed(s) "
        "returned a result; last error: seed 12: ValueError: Electrical sampling budget exceeded: "
        "Ts*sample_rate*sequence_length=20278000 samples exceeds noise.max_electrical_sequence_samples=20000000."
    )
    summary = "SER vs Nm (MoSK): 1 point(s) skipped without a row (pipeline.Nm_per_symbol = 2000)"
    assert warnings == [point_warning, summary]
    out = capsys.readouterr().out
    assert f"WARNING: {point_warning}" in out
    assert f"WARNING: {summary}" in out


def test_sweep_refused_for_a_sample_budget_at_every_point_warns_instead_of_raising(
    engine, tmp_path: Path, caplog
) -> None:
    # As the guard trade-off of Stage 4 for CSK with the default configuration: every point exceeds a budget.
    engine["run"] = _budget_refusal_at(2000.0)
    csv_path = _ser_csv(tmp_path)

    with caplog.at_level(logging.WARNING, logger=core.logger.name):
        df = _run_sweep(csv_path, [11, 12], [2000.0])

    assert df.empty
    assert not csv_path.exists()
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings[-1].startswith(
        "SER vs Nm (MoSK): no row was written: the engine refuses the record of every point for a sample "
        "budget (pipeline.Nm_per_symbol = 2000); last error: seed 12: ValueError: Electrical sampling budget exceeded"
    )


def test_sweep_without_rows_raises_when_one_point_failed_for_another_reason(engine, tmp_path: Path) -> None:
    refuse_2000 = _budget_refusal_at(2000.0)

    def run(cfg: dict) -> dict:
        if float(cfg["pipeline"]["Nm_per_symbol"]) == 1000.0:
            raise ValueError("engine refused the configuration")
        return refuse_2000(cfg)

    engine["run"] = run

    with pytest.raises(RuntimeError, match=r"no row was written; no seed returned a result at any of the 2 point"):
        _run_sweep(_ser_csv(tmp_path), [11], [1000.0, 2000.0])


def test_warning_reaches_stderr_once_when_logging_has_no_handler(engine, tmp_path: Path, capsys, monkeypatch) -> None:
    engine["run"] = _budget_refusal_at(2000.0)
    # As in a stage run: no handler configured, so the logging module writes to stderr itself.
    monkeypatch.setattr(core.logger, "propagate", False)
    monkeypatch.setattr(core.logger, "handlers", [])

    _run_sweep(_ser_csv(tmp_path), [11], [1000.0, 2000.0])

    captured = capsys.readouterr()
    assert captured.err.count("point pipeline.Nm_per_symbol=2000 skipped") == 1
    assert "1 point(s) skipped without a row" in captured.err
    assert "WARNING:" not in captured.out


def test_cancelled_sweep_without_rows_does_not_raise(engine, tmp_path: Path) -> None:
    def fail_then_cancel(cfg: dict) -> dict:
        if float(cfg["pipeline"]["Nm_per_symbol"]) == 2000.0:
            core.CANCEL.set()
        raise ValueError("engine refused the configuration")

    engine["run"] = fail_then_cancel
    assert not core.CANCEL.is_set()
    try:
        df = _run_sweep(_ser_csv(tmp_path), [11, 12], [1000.0, 2000.0, 3000.0])
    finally:
        core.CANCEL.clear()

    # The first point was skipped, the run was cancelled at the second: no row, no error.
    assert df.empty
    assert engine["calls"] == [11, 12, 11]


def test_empty_seed_list_does_not_raise(engine, tmp_path: Path) -> None:
    engine["run"] = _engine_error

    df = _run_sweep(_ser_csv(tmp_path), [], [1000.0, 2000.0])

    assert df.empty
    assert engine["calls"] == []


def test_failed_seed_is_not_cached_and_the_worker_still_returns_none_by_default(engine, monkeypatch) -> None:
    from analysis.services import sweeps

    engine["run"] = _engine_error
    cached: list[Any] = []
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: cached.append(args))
    cfg = _sweep_cfg()

    assert sweeps.run_param_seed_combo(core, cfg, "pipeline.Nm_per_symbol", 1000.0, 7) is None
    failure = sweeps.run_param_seed_combo(core, cfg, "pipeline.Nm_per_symbol", 1000.0, 7, report_failure=True)

    assert failure == {
        sweeps.SEED_FAILURE_KEY: True,
        "__seed": 7,
        "error": "seed 7: ValueError: engine refused the configuration",
    }
    assert cached == []


def test_one_failed_seed_of_three_divides_by_the_two_that_returned(engine, tmp_path: Path) -> None:
    def run(cfg: dict) -> dict:
        seed = int(cfg["pipeline"]["random_seed"])
        if seed == 12:
            raise ValueError("engine failed for this seed")
        return _seed_result(errors=3 if seed == 11 else 5)

    engine["run"] = run

    df = _run_sweep(tmp_path / "data" / "ser_vs_nm_mosk__noctrl.csv", [11, 12, 13], [1000.0])

    row = df.iloc[0]
    assert int(row["num_runs"]) == 2
    assert int(row["symbols_evaluated"]) == 20
    assert row["ser"] == pytest.approx(8 / 20)
    assert math.isclose(float(row["R_eff_bps"]), float(row["symbol_period_s"]) ** -1 * (1 - 8 / 20))


def _stage1_argv(*extra: str) -> list[str]:
    return [
        "--mode", "MoSK", "--run-stages", "1", "--nm-grid", "1000", "--num-seeds", "2",
        "--progress", "none", "--no-log", "--no-transcript", "--disable-isi", "--max-workers", "1",
        *extra,
    ]


def test_stage_runner_fails_without_success_lines_when_every_seed_fails(engine, tmp_path: Path, capsys) -> None:
    engine["run"] = _engine_error

    with pytest.raises(RuntimeError, match="no row was written"):
        run_core_stages.main(_stage1_argv("--sequence-length", "10"))

    out = capsys.readouterr().out
    assert engine["calls"]
    assert "results saved" not in out
    assert "ANALYSIS COMPLETE" not in out
    assert not list((tmp_path / "results" / "data").glob("ser_vs_nm_*.csv"))


@pytest.mark.parametrize(
    "sequence_length",
    [
        "0",
        # 6000 samples per symbol in the default configuration; 20000 symbols exceed the sample budget.
        "20000",
    ],
)
@pytest.mark.parametrize("entry_script", ["run_core_stages", "run_final_analysis"])
def test_command_line_override_is_validated_before_any_seed_runs(
    engine, entry_script: str, sequence_length: str, capsys
) -> None:
    engine["run"] = lambda cfg: _seed_result(errors=0)
    # mc-bridge enters through run_core_stages; mc-bridge-pipeline starts run_final_analysis for its core stages.
    main = {"run_core_stages": run_core_stages.main, "run_final_analysis": run_final_analysis.main}[entry_script]

    # The runner reports a refused configuration in one line and exits with code 2, without a traceback.
    assert main(_stage1_argv("--sequence-length", sequence_length)) == 2

    out = capsys.readouterr().out
    refusal = [line for line in out.splitlines() if line.startswith("[error] Invalid configuration: ")]
    assert len(refusal) == 1
    assert re.search("sequence_length|sample budget", refusal[0])
    assert "Traceback" not in out
    assert engine["calls"] == []
    assert engine["pool"].get_pool_calls == 0


class _CancelFlag:
    def is_set(self) -> bool:
        return False


def _lod_backend(run_param_seed_combo: Callable[..., Any], run_sequence: Callable[..., Any]) -> SimpleNamespace:
    return SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (50, 100),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            nm_min,
            nm_max,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=run_param_seed_combo,
        run_sequence=run_sequence,
    )


def _lod_cfg(nm_min: int, nm_max: int) -> dict:
    return {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_min": nm_min,
            "lod_nm_max": nm_max,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }


def test_lod_search_point_without_any_seed_result_raises() -> None:
    tested: list[int] = []

    def failing_seed(cfg_test, *args, **kwargs):
        tested.append(int(cfg_test["pipeline"]["Nm_per_symbol"]))
        return None

    backend = _lod_backend(failing_seed, lambda cfg: {"errors": 0})

    with pytest.raises(RuntimeError, match=r"LoD search at distance 25.0 um: every seed failed at Nm=75"):
        lod_search.find_lod_for_ser(
            backend, _lod_cfg(50, 100), seeds=[1, 2], target_ser=0.05, resume=False,
            cache_tag="d25um-measured", use_seed_cache=False,
        )

    # Without the error the search would have moved its lower bound past Nm=75.
    assert tested == [75, 75]


def test_lod_final_validation_without_any_seed_result_names_the_last_error() -> None:
    def failing_engine(cfg):
        raise ValueError(f"engine failed for seed {cfg['pipeline']['random_seed']}")

    backend = _lod_backend(lambda *args, **kwargs: {"errors": 0}, failing_engine)
    # A bracket collapsed at Nm=0 skips the search and goes straight to the final validation.
    backend._validate_and_fix_bracket = lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
        0,
        0,
        None,
    )

    with pytest.raises(RuntimeError, match=r"final validation .* Nm=0 .*last seed error: ValueError: engine failed for seed 2"):
        lod_search.find_lod_for_ser(
            backend, _lod_cfg(0, 100), seeds=[1, 2], target_ser=0.05, resume=False,
            cache_tag="d25um-measured", use_seed_cache=False,
        )


def test_full_seed_validation_without_any_seed_result_raises() -> None:
    backend = SimpleNamespace(
        _get_distance_freeze_payload=lambda cfg, dist, keep_window=False: None,
        _enforce_min_window=lambda cfg, ts: 0.5,
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=lambda *args, **kwargs: None,
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
    )

    with pytest.raises(RuntimeError, match=r"full-seed validation at distance 25.0 um: every seed failed at Nm=400"):
        lod_search.validate_lod_point_with_full_seeds(backend, _lod_cfg(50, 1000), 400, [1, 2, 3])
