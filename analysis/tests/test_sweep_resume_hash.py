"""The sweep resume hash depends on the simulation inputs only, not on calibration metadata."""

from __future__ import annotations

import itertools
from copy import deepcopy

import pytest

from analysis import core_analysis_backend as backend
from analysis.services import sweeps


def _cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "MoSK",
            "Nm_per_symbol": 5000,
            "distance_um": 25.0,
            "symbol_period_s": 6.0,
            "use_control_channel": False,
        },
        "detection": {"decision_window_policy": "fixed", "decision_window_s": 2.0},
        "noise": {"model": "continuous_sequence", "sample_rate_Hz": 200.0},
        "sim": {"dt_s": 0.01, "temperature_K": 310.0},
    }


def _thresholds(timestamp: float = 1795173799.0975602) -> dict:
    return {
        "mosk_threshold": -0.11695977978155975,
        "mosk_direction": ">",
        "detector_mode": "zscore",
        "noise.rho_signal_ctrl": 0.9,
        "noise.rho_between_channels_after_ctrl": 0.5,
        "rho_signal_ctrl_used": 0.9,
        "rho_cc_measured": float("nan"),
        "rho_signal_ctrl_measured": float("nan"),
        "rho_signal_ctrl_source": "legacy_correlation_mode",
        "__meta__": {
            "mode": "MoSK",
            "Nm": 5000.0,
            "decision_window_used": 2.0,
            "calibration_seed_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "threshold_file_identity": "thresholds_mosk_example",
            "timestamp": timestamp,
        },
    }


def _hash(thresholds=None, freeze_snapshot=None, cfg=None) -> str:
    return sweeps._sweep_resume_hash(
        backend,
        cfg if cfg is not None else _cfg(),
        "pipeline.Nm_per_symbol",
        5000,
        [2727543821],
        "corr_legacy",
        thresholds,
        freeze_snapshot,
    )


def test_resume_hash_does_not_depend_on_the_threshold_metadata() -> None:
    first = _thresholds(timestamp=1795173799.0975602)
    second = _thresholds(timestamp=1795174041.7712345)
    second["__meta__"]["threshold_file_identity"] = "thresholds_mosk_other_name"
    second["__meta__"]["calibration_seed_ids"] = [0, 1, 2]

    assert _hash(first) == _hash(second)


def test_resume_hash_does_not_depend_on_diagnostics_that_are_not_simulation_inputs() -> None:
    plain = _thresholds()
    with_diagnostics = _thresholds()
    with_diagnostics["_calibration_trace"] = [{"seed": 0, "tau": -0.1}]
    with_diagnostics["raw_stats"] = {"da": [1.0, 2.0]}
    without_nan_measurements = _thresholds()
    del without_nan_measurements["rho_cc_measured"]
    del without_nan_measurements["rho_signal_ctrl_measured"]

    assert _hash(plain) == _hash(with_diagnostics) == _hash(without_nan_measurements)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mosk_threshold", -0.12),
        ("mosk_direction", "<"),
        ("noise.rho_signal_ctrl", 0.8),
        ("rho_signal_ctrl_used", 0.8),
        ("rho_cc_measured", 0.42),
        ("use_control_channel", True),
    ],
)
def test_resume_hash_changes_with_each_threshold_value(key: str, value: object) -> None:
    changed = _thresholds()
    changed[key] = value

    assert _hash(changed) != _hash(_thresholds())


def test_resume_hash_keeps_the_decision_window_of_the_metadata() -> None:
    changed = _thresholds()
    changed["__meta__"]["decision_window_used"] = 3.0

    assert _hash(changed) != _hash(_thresholds())


def test_resume_hash_changes_with_csk_threshold_lists() -> None:
    base = {"csk_thresholds_da": [0.1, 0.2, 0.3], "__meta__": {"timestamp": 1.0}}
    same_values = {"csk_thresholds_da": [0.1, 0.2, 0.3], "__meta__": {"timestamp": 2.0}}
    other_values = {"csk_thresholds_da": [0.1, 0.25, 0.3], "__meta__": {"timestamp": 1.0}}

    assert _hash(base) == _hash(same_values)
    assert _hash(base) != _hash(other_values)


def test_resume_hash_of_a_frozen_snapshot_does_not_depend_on_its_metadata() -> None:
    def _snapshot(timestamp: float, baseline_id: str, sigma_da: float = 1.0e-9) -> dict:
        return {
            "thresholds": _thresholds(timestamp=timestamp),
            "noise": {"sigma_da": sigma_da, "sigma_sero": 2.0e-9},
            "freeze_noise": True,
            "detector_mode": "zscore",
            "baseline_id": baseline_id,
            "sweep_param": "pipeline.Nm_per_symbol",
            "baseline_value": 5000,
        }

    first = _snapshot(1.0, "aaaaaaaaaaaa")
    second = _snapshot(2.0, "bbbbbbbbbbbb")
    other_noise = _snapshot(1.0, "aaaaaaaaaaaa", sigma_da=1.5e-9)

    assert _hash(first["thresholds"], first) == _hash(second["thresholds"], second)
    assert _hash(first["thresholds"], first) != _hash(other_noise["thresholds"], other_noise)


def test_resume_hash_still_tracks_the_configuration() -> None:
    changed = _cfg()
    changed["pipeline"]["distance_um"] = 30.0

    assert _hash(_thresholds(), cfg=changed) != _hash(_thresholds())


class _RecalibratingBackend:
    """A backend whose calibration returns equal thresholds with a new time stamp on each call."""

    def __init__(self) -> None:
        self._clock = itertools.count(1795173799)

    def flush_staged_rows(self, _path):
        return None

    def _value_key(self, value):
        return f"{float(value):.10g}"

    def _get_correlation_mode(self, _cfg):
        return "legacy"

    def _compose_correlation_cache_tag(self, cache_tag, corr_mode):
        return f"{cache_tag}__corr_{corr_mode}" if cache_tag else f"corr_{corr_mode}"

    def _apply_sweep_param(self, cfg, param, value):
        section, field = param.split(".", 1)
        cfg.setdefault(section, {})[field] = value

    def calibrate_thresholds_cached(self, _cfg, _seeds, _recalibrate):
        return _thresholds(timestamp=float(next(self._clock)))

    def _json_safe(self, payload):
        return backend._json_safe(payload)


def test_two_preparations_of_the_same_sweep_get_the_same_resume_hashes() -> None:
    fake = _RecalibratingBackend()
    cfg = _cfg()

    def _prepare() -> dict:
        prep = sweeps.prepare_sweep_execution(
            fake,
            deepcopy(cfg),
            [2727543821],
            "pipeline.Nm_per_symbol",
            [5000, 8000],
            None,
            resume=True,
            cache_tag=None,
            recalibrate=False,
        )
        return prep.resume_hashes

    first = _prepare()
    second = _prepare()

    assert first == second
    assert first["5000"] != first["8000"]
