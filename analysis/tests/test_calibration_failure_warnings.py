"""A calibration error that a caller catches must be logged with its operating point."""

from __future__ import annotations

import argparse
import json
import logging
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from analysis import core_analysis_backend as core
from analysis.services import guard_isi, lod, sweeps
from analysis.stages import stage04_guard_frontier

CALIBRATION_LOGGER = "analysis.services.calibration"
ERROR_TEXT = "MoSK threshold calibration collected no finite samples"


def _raise_calibration_error(*_args: Any, **_kwargs: Any) -> dict:
    raise RuntimeError(ERROR_TEXT)


def _apply_sweep_param(cfg: dict, name: str, value: Any) -> None:
    section, key = name.split(".", 1)
    cfg.setdefault(section, {})[key] = value


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def _assert_logged(caplog: pytest.LogCaptureFixture, *parts: str) -> None:
    messages = _warnings(caplog)
    assert any(all(part in message for part in parts) for message in messages), messages


def test_analytic_lod_bracket_logs_a_calibration_error(caplog: pytest.LogCaptureFixture) -> None:
    backend = SimpleNamespace(
        calculate_dynamic_symbol_period=lambda distance, cfg: 1.0,
        _enforce_min_window=lambda cfg, ts: 0.5,
        calibrate_thresholds_cached=_raise_calibration_error,
    )
    cfg = {"pipeline": {"modulation": "MoSK", "distance_um": 25.0, "symbol_period_s": 1.0}}

    with caplog.at_level(logging.WARNING, logger=CALIBRATION_LOGGER):
        assert lod.analytic_lod_bracket(backend, cfg, [11, 12, 13]) == (0, 0)

    _assert_logged(caplog, "analytic LoD bracket", "modulation=MoSK", "Nm=1000", "distance_um=25.0", ERROR_TEXT)


def test_lod_bracket_quick_ser_logs_a_calibration_error_and_goes_on(caplog: pytest.LogCaptureFixture) -> None:
    overrides: list[Any] = []

    def run_param_seed_combo(cfg, param, value, seed, **kwargs):
        overrides.append(kwargs.get("thresholds_override"))
        return {"errors": 0, "sequence_length": 100}

    backend = SimpleNamespace(
        calibrate_thresholds_cached=_raise_calibration_error,
        run_param_seed_combo=run_param_seed_combo,
    )
    cfg = {"pipeline": {"modulation": "CSK", "distance_um": 25.0, "symbol_period_s": 1.0, "lod_nm_min": 50}}

    with caplog.at_level(logging.WARNING, logger=CALIBRATION_LOGGER):
        result = lod.validate_and_fix_bracket(backend, cfg, 100, 200, 1000, 0.01, [11, 12, 13])

    assert result == (50, 50, None)
    # Unchanged control flow: the seed runs go on and calibrate at their own Nm.
    assert overrides and all(override is None for override in overrides)
    _assert_logged(caplog, "LoD bracket quick SER", "modulation=CSK", "Nm=100", ERROR_TEXT)


def test_stage04_probe_stops_on_a_calibration_error(tmp_path) -> None:
    runs: list[int] = []

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        runs.append(int(seed))
        return {"errors": 0}

    backend = SimpleNamespace(
        resolve_stage4_distance_grid=lambda cfg, grid, df_lod: [25.0],
        _resolve_anchor_distance=lambda cfg, df_lod, **kwargs: 25.0,
        calculate_dynamic_symbol_period=lambda distance, cfg: 1.0,
        _enforce_min_window=lambda cfg, ts: 0.5,
        _apply_sweep_param=_apply_sweep_param,
        _coerce_float_sequence=lambda values: list(values or []),
        _filter_stage4_guard_values=lambda values, allow_negative: [v for v in values if v >= 0.0],
        _calculate_guard_sampling_load=lambda cfg, pairs: ([(g, ts, 0.0) for g, ts in pairs], [], 0.0),
        calibrate_thresholds_cached=_raise_calibration_error,
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        run_single_instance=run_single_instance,
    )
    cfg = {
        "pipeline": {
            "modulation": "MoSK",
            "Nm_per_symbol": 1000.0,
            "distance_um": 25.0,
            "use_control_channel": False,
            "guard_factor": 0.1,
            "sequence_length": 10,
        },
        "detection": {},
        "analysis": {},
    }
    context = SimpleNamespace(
        args=SimpleNamespace(recalibrate=False, sequence_length=10),
        cfg=cfg,
        mode="MoSK",
        data_dir=tmp_path,
        suffix="",
        lod_distance_grid=[25.0],
        df_lod=None,
        lod_results_path=tmp_path / "missing_lod.csv",
        corr_mode="legacy",
        do_isi=False,
        seeds=[11, 12, 13],
    )

    # Going on would decide with thresholds that were not fitted for the probe point.
    with pytest.raises(RuntimeError, match=ERROR_TEXT):
        stage04_guard_frontier.execute(context, backend)

    assert runs == []


def test_zero_signal_noise_sweep_logs_a_pre_noise_calibration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    built: list[str] = []

    def build_noise_freeze_map(cfg, param_name, values, seeds, **kwargs):
        built.append(param_name)
        return {}, []

    monkeypatch.setattr(core, "calibrate_thresholds", _raise_calibration_error)
    monkeypatch.setattr(core, "_noise_fingerprint", lambda **kwargs: "fingerprint")
    monkeypatch.setattr(core, "_build_noise_freeze_map", build_noise_freeze_map)
    monkeypatch.setattr(core, "_warn_synthetic_noise", lambda reason: None)
    args = argparse.Namespace(
        skip_noise_sweep=False,
        noise_only_seeds=2,
        noise_only_seq_len=8,
        resume=False,
        recalibrate=False,
        force_noise_resample=False,
    )
    cfg = {"pipeline": {"modulation": "MoSK", "Nm_per_symbol": 1000.0, "distance_um": 25.0, "symbol_period_s": 1.0}}

    with caplog.at_level(logging.WARNING, logger=CALIBRATION_LOGGER):
        core.run_zero_signal_noise_analysis(cfg, "MoSK", args, [1000.0], [25.0], [11, 12], tmp_path, "", None, False, None)

    # Unchanged control flow: the noise-only measurements still run.
    assert built == ["pipeline.Nm_per_symbol", "pipeline.distance_um"]
    _assert_logged(caplog, "zero-signal noise sweep", "modulation=MoSK", "symbol_period_s=1.0", ERROR_TEXT)


def _csk_cache_cfg() -> dict[str, Any]:
    return {
        "binding": {"mode": "reversible", "N_sites": 200_000_000},
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "q_eff_e": -0.35, "D_m2_s": 4.9e-10, "lambda": 1.6},
            "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "q_eff_e": 0.35, "D_m2_s": 5.3e-10, "lambda": 1.6},
        },
        "pipeline": {
            "modulation": "CSK",
            "Nm_per_symbol": 1000.0,
            "distance_um": 45.0,
            "symbol_period_s": 5.0,
            "use_control_channel": True,
            "enable_isi": False,
            "csk_levels": 4,
        },
        "detection": {"decision_window_policy": "full_ts"},
        "noise": {},
        "oect": {},
        "sim": {"dt_s": 0.01},
        "_correlation_mode": "measured",
    }


def test_threshold_correlation_backfill_logs_its_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    fitted = {"csk_thresholds_da": [0.1, 0.2, 0.3]}
    monkeypatch.setattr(core, "project_root", tmp_path)
    monkeypatch.setattr(core, "calibration_cache", {})
    monkeypatch.setattr(core, "calibrate_thresholds", lambda cfg, seeds, **kwargs: dict(fitted))
    monkeypatch.setattr(core, "_measure_rho_for_seed", _raise_calibration_error)

    with caplog.at_level(logging.WARNING, logger=CALIBRATION_LOGGER):
        thresholds = core.calibrate_thresholds_cached(_csk_cache_cfg(), [0])

    # Unchanged control flow: the fitted thresholds are returned without the backfill.
    assert thresholds == fitted
    _assert_logged(caplog, "correlation backfill", "modulation=CSK", "Nm=1000", ERROR_TEXT)


def test_sweep_seed_run_logs_a_calibration_error(caplog: pytest.LogCaptureFixture) -> None:
    backend = SimpleNamespace(
        _apply_sweep_param=_apply_sweep_param,
        calibrate_thresholds_cached=_raise_calibration_error,
    )
    cfg = {"pipeline": {"modulation": "MoSK", "distance_um": 25.0, "symbol_period_s": 1.0}}

    with caplog.at_level(logging.WARNING, logger=CALIBRATION_LOGGER):
        result = sweeps.run_param_seed_combo(backend, cfg, "pipeline.Nm_per_symbol", 2000, 3, sweep_name="lod_search")

    assert result is None
    _assert_logged(caplog, "sweep lod_search seed 3", "modulation=MoSK", "Nm=2000", ERROR_TEXT)


def test_hybrid_guard_grid_logs_a_calibration_error(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    runs: list[int] = []

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        runs.append(int(seed))
        return {"errors": 0}

    backend = SimpleNamespace(
        _apply_sweep_param=_apply_sweep_param,
        calibrate_thresholds_cached=_raise_calibration_error,
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        get_nt_params=lambda cfg, name: {},
        _atomic_write_json=lambda path, payload: None,
        _stable_cache_token=lambda value: json.dumps(value, sort_keys=True, default=str),
        _robust_read_csv=lambda path: pd.DataFrame(),
        flush_staged_rows=lambda path: None,
        append_row_atomic=lambda path, row: None,
        _dedupe_guard_dataframe=lambda df: df,
        _atomic_write_csv=lambda path, df: None,
        _merge_branch_csv=lambda *args, **kwargs: None,
        _load_stage_csv=lambda *args, **kwargs: pd.DataFrame(),
        run_single_instance=run_single_instance,
        calculate_dynamic_symbol_period=lambda distance, cfg: 1.0,
    )
    cfg = {
        "pipeline": {
            "modulation": "Hybrid",
            "Nm_per_symbol": 1000.0,
            "distance_um": 25.0,
            "symbol_period_s": 1.0,
            "use_control_channel": False,
        },
        "analysis": {},
    }

    with caplog.at_level(logging.WARNING, logger=CALIBRATION_LOGGER):
        guard_isi.write_hybrid_isi_distance_grid(backend, cfg, [25.0], [0.1], tmp_path / "grid.csv", [11, 12, 13])

    # Unchanged control flow: the grid point is skipped.
    assert runs == []
    _assert_logged(caplog, "Hybrid guard/ISI grid", "modulation=Hybrid", "distance_um=25.0", ERROR_TEXT)
