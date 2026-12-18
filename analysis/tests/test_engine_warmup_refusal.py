"""The packaged analysis layer never runs the engine with pipeline.warmup_symbols."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis.common.config_validation import (
    ConfigValidationError,
    validate_launch_config_schema,
    validate_physical_config,
)
from analysis.services import lod_search, sweeps


def _default_config() -> dict:
    payload = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _with_warmup(cfg: dict, warmup: Any) -> dict:
    cfg = deepcopy(cfg)
    cfg["pipeline"]["warmup_symbols"] = warmup
    return cfg


def _forbid_engine(_cfg: dict) -> dict:
    raise AssertionError("the engine must not run with pipeline.warmup_symbols")


def test_launch_validation_refuses_engine_warmup_with_guidance() -> None:
    cfg = _with_warmup(_default_config(), 5)

    with pytest.raises(ConfigValidationError) as excinfo:
        validate_launch_config_schema(cfg)

    message = str(excinfo.value)
    assert "pipeline.warmup_symbols=5" in message
    assert "run_sequence" in message
    assert "analysis.calibration_warmup_symbols" in message


def test_stage_preprocessing_refuses_engine_warmup() -> None:
    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        core.preprocess_config_full(_with_warmup(_default_config(), 5))


def test_physical_validation_keeps_accepting_engine_warmup() -> None:
    validate_physical_config(_with_warmup(_default_config(), 5))


@pytest.mark.parametrize("warmup", [None, 0, "0"])
def test_launch_validation_accepts_absent_or_zero_warmup(warmup: Any) -> None:
    cfg = _default_config()
    if warmup is not None:
        cfg = _with_warmup(cfg, warmup)
    validate_launch_config_schema(cfg)


def _engine_cfg(mode: str = "CSK") -> dict:
    return {
        "sim": {"dt_s": 0.01},
        "pipeline": {
            "modulation": mode,
            "symbol_period_s": 1.0,
            "sequence_length": 20,
            "random_seed": 3,
            "Nm_per_symbol": 1000,
            "use_control_channel": True,
            "csk_levels": 4,
            "csk_target_channel": "DA",
            "warmup_symbols": 2,
        },
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
        "noise": {},
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "q_eff_e": -0.35, "D_m2_s": 4.9e-10, "lambda": 1.6},
            "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "q_eff_e": 0.35, "D_m2_s": 5.3e-10, "lambda": 1.6},
        },
    }


def test_calibration_run_refuses_engine_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "run_sequence", _forbid_engine)

    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        core.run_calibration_symbols(_engine_cfg("MoSK"), 0, mode="MoSK", num_symbols=10)


def test_rho_measurement_refuses_engine_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "run_sequence", _forbid_engine)

    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        core._measure_rho_for_seed(_engine_cfg("CSK"), "CSK")


def test_sequence_wrapper_refuses_engine_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.pipeline.run_sequence", _forbid_engine)

    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        core.run_sequence_wrapper(_engine_cfg("MoSK"), seed=1)


def test_threshold_calibration_refuses_engine_warmup(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(core, "run_sequence", _forbid_engine)
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: tmp_path / "thresholds.json")
    cfg = _with_warmup(_engine_cfg("MoSK"), 150)
    cfg["pipeline"]["sequence_length"] = 400

    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        core.calibrate_thresholds(cfg, [0], recalibrate=True, save_to_file=False)


def test_sweep_seed_run_refuses_engine_warmup() -> None:
    backend = SimpleNamespace(
        _measure_rho_for_seed=lambda _cfg, _mode: float("nan"),
        check_memory_usage=lambda: (0.0, 16.0, 16.0),
        run_sequence=_forbid_engine,
    )

    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        sweeps.run_single_instance(backend, _engine_cfg("CSK"), seed=4)


class _CancelFlag:
    def is_set(self) -> bool:
        return False


def test_lod_final_validation_refuses_engine_warmup() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_min": 0,
            "lod_nm_max": 100,
            "warmup_symbols": 3,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    engine_runs: list[dict] = []

    def fake_run_sequence(cfg_run: dict) -> dict:
        engine_runs.append(cfg_run)
        return {"errors": 0, "sequence_length": cfg_run["pipeline"]["sequence_length"]}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (0, 0),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        # A bracket collapsed at Nm=0 skips the search and goes straight to the final validation.
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            0,
            0,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=lambda *args, **kwargs: {"errors": 0},
        run_sequence=fake_run_sequence,
    )

    with pytest.raises(ConfigValidationError, match="pipeline.warmup_symbols"):
        lod_search.find_lod_for_ser(
            backend,
            cfg,
            seeds=[1, 2],
            target_ser=0.05,
            resume=False,
            cache_tag="d25um-warmup",
            use_seed_cache=False,
        )
    assert engine_runs == []
