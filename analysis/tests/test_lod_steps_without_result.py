"""LoD distances whose later steps have no seed result.

The search establishes a LoD with short records (--lod-seq-len); the full-seed
validation and the noise decomposition run with the stage's sequence length. With
the default configuration and 1000 symbols the engine's electrical sample budget
refuses those records from 75 um upward. A LoD is a value that the full-seed
validation confirmed: without a validation result the row reports no LoD (lod_nm
is empty, as are the validated SER and the data rate), the value found by the
search is recorded in lod_nm_search, skipped_reason names the step and error
gives the engine's message, and a warning is logged. Nothing is made up. When
only the noise decomposition has no result, the validated LoD is kept and the
noise fields stay empty. A search point without any seed result still fails the
distance, and the stage goes on with the other distances.
"""

from __future__ import annotations

import inspect
import logging
import math
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pandas as pd
import pytest

import src.pipeline as engine_pipeline
from analysis import core_analysis_backend as core
from analysis import run_core_stages
from analysis.services import lod_search
from analysis.stages import stage02_lod_vs_distance as stage02

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOD_LOGGER = "analysis.services.lod_search"


class _InlinePool:
    """Runs each submitted job at once in this process."""

    _max_workers = 1

    def get_pool(self, max_workers: Any = None) -> "_InlinePool":
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # pragma: no cover - the stage handles it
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
    """A stand-in engine that applies the engine's own sample budgets and returns no errors.

    ``state['refuse']`` may return an error text to refuse a record for another reason;
    ``state['calibrate']`` may replace the threshold calibration.
    """
    state: dict[str, Any] = {"lengths": [], "refuse": None, "calibrate": None}

    def fake_run_sequence(cfg: dict) -> dict:
        length = int(cfg["pipeline"]["sequence_length"])
        # The checks run_sequence makes before it simulates anything.
        engine_pipeline._validate_sampling_budget(cfg, sequence_length=length)
        engine_pipeline._validate_electrical_sampling_budget(cfg, sequence_length=length)
        refuse: Optional[Callable[[dict], Optional[str]]] = state["refuse"]
        reason = refuse(cfg) if refuse else None
        if reason:
            raise ValueError(reason)
        state["lengths"].append(length)
        return {
            "errors": 0,
            "sequence_length": length,
            "stats_da": [],
            "stats_sero": [],
            "noise_sigma_I_diff": 1e-9,
            "transport_boundary": "free_space",
            "detection_window_anchor": "tail",
            "detection_window_start_s": float("nan"),
            "warmup_symbols": 0,
        }

    def fake_calibrate(cfg: dict, seeds: Any, *args: Any, **kwargs: Any) -> dict:
        if state["calibrate"] is not None:
            return state["calibrate"](cfg, seeds)
        return {}

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(core, "calibrate_thresholds_cached", fake_calibrate)
    monkeypatch.setattr(core, "calibrate_thresholds", fake_calibrate)
    monkeypatch.setattr(core, "_measure_rho_for_seed", lambda cfg, mode: float("nan"))
    monkeypatch.setattr(core, "estimate_isi_overlap_ratio", lambda cfg: 0.0)
    monkeypatch.setattr(core, "read_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "global_pool", _InlinePool())
    monkeypatch.setattr(core, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(core, "project_root", tmp_path)
    for name in ("MCVD_CONFIG_PATH", "MCVD_PROGRESS_PATH", "MCVD_DASHBOARD_CLEANUP_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    return state


def _lod_cfg() -> dict:
    cfg = core.load_processed_config(core.preprocess_config_full, PROJECT_ROOT / "config" / "default.yaml")
    cfg["pipeline"].update(
        {"modulation": "MoSK", "sequence_length": 1000, "enable_isi": False, "use_control_channel": False}
    )
    return cfg


def _args(seeds: list[int]) -> SimpleNamespace:
    # The stage defaults: the search uses 250 symbols, the validation the stage's 1000.
    return SimpleNamespace(lod_seq_len=250, lod_max_nm=1000000, full_seeds=list(seeds))


def _process(distance_um: float, seeds: list[int]) -> dict:
    return lod_search.process_distance_for_lod(
        core, distance_um, _lod_cfg(), list(seeds), 0.01, False, None, False, _args(seeds)
    )


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name == LOD_LOGGER
    ]


def test_no_lod_is_reported_when_the_full_seed_validation_is_refused(engine, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=LOD_LOGGER):
        row = _process(75.0, [101, 102])

    # No LoD without a validation result; the value of the search stays visible in its own column.
    assert math.isnan(float(row["lod_nm"]))
    assert math.isfinite(float(row["lod_nm_search"])) and float(row["lod_nm_search"]) > 0
    for field in ("ser_at_lod", "data_rate_bps", "data_rate_ci_low", "data_rate_ci_high", "best_seen_ser"):
        assert math.isnan(float(row[field])), field
    for field in ("noise_sigma_I_diff", "noise_sigma_thermal", "noise_sigma_flicker", "noise_sigma_drift"):
        assert math.isnan(float(row[field])), field
    assert row["lod_found"] is False
    assert row["lod_config_hash"]
    assert row["skipped_reason"] == "lod_full_seed_validation_no_result"
    assert row["error"].startswith("full_seed_validation: RuntimeError: LoD full-seed validation at distance 75.0 um: ")
    assert "last seed error: seed 102: ValueError: Electrical sampling budget exceeded: " in row["error"]
    # The noise decomposition belongs to a validated LoD and is not started without one.
    assert "noise_decomposition" not in row["error"]
    # The search steps ran with short records; no record of 1000 symbols was simulated.
    assert 250 in engine["lengths"] and 1000 not in engine["lengths"]

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert warnings[0].startswith("LoD at distance 75.0 um: the full seed validation step has no result (")
    assert (
        "no LoD is reported for this distance (lod_nm and the validated SER and the data rate are left empty)"
        in warnings[0]
    )
    assert "is recorded in lod_nm_search" in warnings[0]


def test_validated_lod_is_kept_when_the_noise_decomposition_has_no_result(engine, caplog) -> None:
    # Only the records of the noise decomposition are refused; the validation ran.
    engine["refuse"] = lambda cfg: (
        "engine refused this record" if cfg["pipeline"].get("_collect_noise_components") else None
    )
    with caplog.at_level(logging.WARNING, logger=LOD_LOGGER):
        row = _process(25.0, [101, 102])

    assert row["lod_found"] is True
    assert float(row["lod_nm"]) > 0 and row["ser_at_lod"] == 0.0
    assert float(row["lod_nm_search"]) == float(row["lod_nm"])
    assert math.isfinite(float(row["data_rate_bps"]))
    for field in ("noise_sigma_I_diff_measured", "noise_sigma_thermal_measured"):
        assert math.isnan(float(row[field])), field
    assert row["skipped_reason"] == "lod_noise_decomposition_no_result"
    assert row["error"].startswith("noise_decomposition: ")
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert warnings[0].startswith("LoD at distance 25.0 um: the noise decomposition step has no result (")
    assert "the validated LoD, Nm=" in warnings[0] and "is kept and the noise fields are left empty" in warnings[0]


def test_lod_within_the_budget_is_validated_as_before(engine, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=LOD_LOGGER):
        row = _process(25.0, [101, 102])

    assert float(row["lod_nm"]) > 0
    assert float(row["lod_nm_search"]) == float(row["lod_nm"])
    assert row["ser_at_lod"] == 0.0
    assert row["lod_found"] is True
    assert row["skipped_reason"] is None
    assert row.get("error", "") == ""
    assert math.isfinite(float(row["data_rate_bps"]))
    assert 1000 in engine["lengths"]
    assert _warnings(caplog) == []


def test_lod_is_kept_when_the_data_rate_calibration_fails(engine, caplog) -> None:
    data_rate_calls: list[int] = []

    def calibrate(cfg: dict, seeds: Any) -> dict:
        caller = inspect.currentframe().f_back.f_back.f_code.co_name
        if caller == "process_distance_for_lod" and len(list(seeds)) == 10:
            # The calibration of the data-rate step (the noise decomposition uses four seeds).
            data_rate_calls.append(1)
            raise RuntimeError("calibration failed")
        return {}

    engine["calibrate"] = calibrate
    with caplog.at_level(logging.WARNING, logger=LOD_LOGGER):
        row = _process(25.0, [101, 102])

    # The data rate of the row comes from the full-seed validation, which ran.
    assert row["lod_found"] is True
    assert float(row["lod_nm"]) > 0
    assert row["skipped_reason"] is None
    assert math.isfinite(float(row["data_rate_bps"]))
    assert len(data_rate_calls) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "the data-rate step at Nm=" in warnings[0]
    assert "RuntimeError: calibration failed" in warnings[0]


def _stage2_argv(*extra: str) -> list[str]:
    return [
        "--mode", "MoSK", "--run-stages", "2", "--distances", "MoSK=25,75", "--num-seeds", "2",
        "--distance-sweep", "never", "--progress", "none", "--no-log", "--no-transcript",
        "--disable-isi", "--max-workers", "1", *extra,
    ]


def _lod_table(tmp_path: Path) -> pd.DataFrame:
    df = pd.read_csv(tmp_path / "results" / "data" / "lod_vs_distance_mosk.csv")
    return df.sort_values("distance_um").reset_index(drop=True)


def test_stage_reports_no_lod_for_a_distance_whose_validation_is_refused(engine, tmp_path: Path, capsys) -> None:
    assert run_core_stages.main(_stage2_argv()) == 0

    table = _lod_table(tmp_path)
    assert list(table["distance_um"]) == [25, 75]
    near, far = table.iloc[0], table.iloc[1]
    assert near["lod_nm"] > 0 and near["ser_at_lod"] == 0.0 and pd.isna(near["skipped_reason"])
    assert near["lod_nm_search"] == near["lod_nm"]
    assert pd.isna(far["lod_nm"]) and pd.isna(far["ser_at_lod"])
    assert far["lod_nm_search"] > 0
    assert far["skipped_reason"] == "lod_full_seed_validation_no_result"
    assert "Electrical sampling budget exceeded" in far["error"]
    out = capsys.readouterr().out
    assert "75μm: no validated LoD; the search gave " in out
    assert "(lod_full_seed_validation_no_result)" in out


def test_stage_goes_on_when_the_search_has_no_seed_result_at_one_distance(engine, tmp_path: Path) -> None:
    # The records of the search (250 symbols) are refused at 75 um; the bracket check before it passes.
    engine["refuse"] = lambda cfg: (
        "engine refused this record"
        if float(cfg["pipeline"]["distance_um"]) == 75.0 and int(cfg["pipeline"]["sequence_length"]) == 250
        else None
    )

    assert run_core_stages.main(_stage2_argv()) == 0

    table = _lod_table(tmp_path)
    assert list(table["distance_um"]) == [25, 75]
    assert table.iloc[0]["lod_nm"] > 0
    assert pd.isna(table.iloc[1]["lod_nm"])
    assert table.iloc[1]["skipped_reason"] == "lod_search_failed"


def test_resume_recognises_a_row_in_which_a_later_step_had_no_result() -> None:
    unvalidated = {
        "lod_nm": float("nan"), "lod_nm_search": 50.0, "ser_at_lod": float("nan"),
        "skipped_reason": "lod_full_seed_validation_no_result",
    }
    without_noise = {"lod_nm": 50.0, "ser_at_lod": 0.0, "skipped_reason": "lod_noise_decomposition_no_result"}
    validated = {"lod_nm": 50.0, "ser_at_lod": 0.0, "skipped_reason": float("nan")}

    assert stage02._lod_row_lacks_a_later_step(pd.Series(unvalidated)) is True
    assert stage02._lod_row_lacks_a_later_step(pd.Series(without_noise)) is True
    assert stage02._lod_row_lacks_a_later_step(pd.Series(validated)) is False
    assert stage02._lod_row_lacks_a_later_step(pd.Series({"lod_nm": float("nan"), "skipped_reason": "lod_search_failed"})) is False
