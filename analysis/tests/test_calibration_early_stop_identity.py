"""Threshold-cache identity: the early-stop settings of calibration must refit when changed."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from analysis import core_analysis_backend as core


def _cfg() -> dict[str, Any]:
    return {
        "N_apt": 200_000_000,
        "binding": {"mode": "reversible", "N_sites": 200_000_000},
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "q_eff_e": -0.35, "D_m2_s": 4.9e-10, "lambda": 1.6},
            "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "q_eff_e": 0.35, "D_m2_s": 5.3e-10, "lambda": 1.6},
            "CTRL": {"k_on_M_s": 0.0, "k_off_s": 0.0, "q_eff_e": 0.0, "D_m2_s": 4.9e-10, "lambda": 1.6},
        },
        "pipeline": {
            "modulation": "MoSK",
            "Nm_per_symbol": 1000.0,
            "distance_um": 45.0,
            "symbol_period_s": 5.0,
            "use_control_channel": False,
            "enable_isi": False,
        },
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.6,
            "decision_window_anchor": "tail",
        },
        "noise": {},
        "oect": {},
        "sim": {"dt_s": 0.01, "deterministic_mode": False},
        "_cal_use_policy_window": True,
    }


# One changed value per setting the command line or the configuration can set.
EARLY_STOP_CHANGES: dict[str, Any] = {
    "_cal_eps_rel": 0.05,
    "_cal_patience": 5,
    "_cal_min_seeds": 2,
    "_cal_max_seeds": 3,
    "_cal_min_samples_per_class": 10,
    "_cal_enable_es_mosk": False,
    "_cal_enable_es_hybrid": False,
}

EXPLICIT_DEFAULTS: dict[str, Any] = {
    "_cal_eps_rel": 0.01,
    "_cal_patience": 2,
    "_cal_min_seeds": 4,
    "_cal_max_seeds": 0,
    "_cal_min_samples_per_class": 50,
    "_cal_enable_es_mosk": True,
    "_cal_enable_es_hybrid": True,
}


def _changed(key: str) -> dict[str, Any]:
    cfg = _cfg()
    cfg[key] = EARLY_STOP_CHANGES[key]
    return cfg


@pytest.mark.parametrize("key", sorted(EARLY_STOP_CHANGES))
def test_each_early_stop_setting_changes_key_and_file_name(key: str) -> None:
    baseline = _cfg()
    changed = _changed(key)

    assert core.get_cache_key(changed) != core.get_cache_key(baseline)
    assert core.get_cache_key(changed, [0, 1, 2]) != core.get_cache_key(baseline, [0, 1, 2])
    assert core._thresholds_filename(changed).name != core._thresholds_filename(baseline).name


def test_explicit_defaults_share_the_identity_of_omitted_settings() -> None:
    explicit = _cfg()
    explicit.update(EXPLICIT_DEFAULTS)
    spelled = _cfg()
    spelled.update({"_cal_eps_rel": "0.01", "_cal_patience": 2.0, "_cal_enable_es_mosk": 1})

    assert core.get_cache_key(explicit) == core.get_cache_key(_cfg())
    assert core.get_cache_key(spelled) == core.get_cache_key(_cfg())


@pytest.fixture
def calibration_calls(monkeypatch: pytest.MonkeyPatch, tmp_path) -> list[dict]:
    calls: list[dict] = []

    def fake_run_calibration_symbols(cfg, symbol, mode, **_kwargs):
        calls.append(deepcopy(cfg))
        seed = int(cfg["pipeline"]["random_seed"])
        center = (0.0 if int(symbol) == 0 else 10.0) + 0.1 * seed
        return {"q_values": [center, center + 0.5]}

    monkeypatch.setattr(core, "run_calibration_symbols", fake_run_calibration_symbols)
    monkeypatch.setattr(core, "calibration_cache", {})
    monkeypatch.setattr(core, "project_root", tmp_path)
    return calls


@pytest.mark.parametrize("key", sorted(EARLY_STOP_CHANGES))
def test_cached_calibration_refits_when_an_early_stop_setting_changes(
    key: str, calibration_calls: list[dict]
) -> None:
    seeds = list(range(6))
    core.calibrate_thresholds_cached(_cfg(), seeds)
    assert calibration_calls
    calibration_calls.clear()

    core.calibrate_thresholds_cached(_cfg(), seeds)
    assert calibration_calls == []

    core.calibrate_thresholds_cached(_changed(key), seeds)
    assert calibration_calls


def test_early_stop_settings_change_the_fitted_threshold(calibration_calls: list[dict]) -> None:
    seeds = list(range(6))
    stops_early = _cfg()
    stops_early.update({"_cal_min_seeds": 1, "_cal_min_samples_per_class": 1, "_cal_patience": 1, "_cal_eps_rel": 1.0})
    uses_every_seed = deepcopy(stops_early)
    uses_every_seed["_cal_enable_es_mosk"] = False

    early = core.calibrate_thresholds_cached(stops_early, seeds)["mosk_threshold"]
    full = core.calibrate_thresholds_cached(uses_every_seed, seeds)["mosk_threshold"]

    # Different thresholds: a cache that ignored the setting would have returned the first one.
    assert early != pytest.approx(full)
