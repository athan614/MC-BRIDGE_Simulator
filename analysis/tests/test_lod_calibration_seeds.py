"""The LoD search must calibrate on seed IDs that it does not evaluate on."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from analysis.services import calibration
from analysis.services import lod_search
from analysis.stages import stage09_ts_anchors
from analysis.studies import sensitivity_study


class _CancelFlag:
    def is_set(self) -> bool:
        return False


def _seed_sequence_ids(count: int) -> list[int]:
    # The main LoD stage draws its evaluation seeds this way.
    return [int(seed) for seed in np.random.SeedSequence(2026).generate_state(count)]


def _cfg(nm_min: int = 50, nm_max: int = 50) -> dict[str, Any]:
    return {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "use_control_channel": False,
            "sequence_length": 10,
            "symbol_period_s": 1.0,
            "time_window_s": 0.5,
            "lod_nm_min": nm_min,
            "lod_nm_max": nm_max,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }


def _backend(record: dict[str, list], bracket: tuple[int, int] | None = None) -> SimpleNamespace:
    def calibrate_cached(_cfg: dict, seeds: list[int]) -> dict:
        record["search_calibration"].append(list(seeds))
        return {}

    def calibrate(_cfg: dict, seeds: list[int], **_kwargs: Any) -> dict:
        record["validation_calibration"].append(list(seeds))
        return {}

    def run_param_seed_combo(_cfg: dict, _param: str, _value: Any, seed: int, **_kwargs: Any) -> dict:
        record["evaluation"].append(int(seed))
        return {"errors": 0}

    def run_sequence(cfg: dict) -> dict:
        record["evaluation"].append(int(cfg["pipeline"]["random_seed"]))
        return {"errors": 0}

    def lod_config_hash(cfg: dict, _target_ser: float, _seeds: list[int]) -> str:
        record["hashed_cfg"].append(dict(cfg))
        return "hash"

    def validate_bracket(cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None):
        if bracket is not None:
            return bracket[0], bracket[1], None
        return nm_min, nm_max, None

    return SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (0, 0),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: 0.5,
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lod_config_hash,
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=validate_bracket,
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=calibrate,
        calibrate_thresholds_cached=calibrate_cached,
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=run_param_seed_combo,
        run_sequence=run_sequence,
    )


def _new_record() -> dict[str, list]:
    return {"search_calibration": [], "validation_calibration": [], "evaluation": [], "hashed_cfg": []}


@pytest.mark.parametrize("seed_count", [3, 8])
def test_lod_search_with_range_seeds_calibrates_on_disjoint_seeds(seed_count: int) -> None:
    record = _new_record()
    seeds = list(range(seed_count))

    lod_search.find_lod_for_ser(_backend(record), _cfg(), seeds, target_ser=0.05, use_seed_cache=False)

    assert set(record["evaluation"]) == set(seeds)
    assert record["search_calibration"]
    for cal_seeds in record["search_calibration"]:
        assert len(cal_seeds) == 6
        assert set(cal_seeds).isdisjoint(seeds)
    # Resume states and seed caches of the earlier, overlapping calibration are not reused.
    assert all(
        cfg.get("_lod_calibration_seed_scheme") == calibration.CALIBRATION_SEED_SCHEME
        for cfg in record["hashed_cfg"]
    )


def test_lod_search_with_seed_sequence_seeds_keeps_its_calibration_seeds() -> None:
    record = _new_record()
    seeds = _seed_sequence_ids(4)

    lod_search.find_lod_for_ser(_backend(record), _cfg(), seeds, target_ser=0.05, use_seed_cache=False)

    assert set(record["evaluation"]) == set(seeds)
    assert record["search_calibration"]
    assert all(cal_seeds == list(range(6)) for cal_seeds in record["search_calibration"])
    assert all("_lod_calibration_seed_scheme" not in cfg for cfg in record["hashed_cfg"])


@pytest.mark.parametrize(
    ("seeds", "expected"),
    [
        (list(range(5)), None),
        ([7], None),
        (_seed_sequence_ids(5), list(range(10))),
    ],
)
def test_lod_final_validation_calibrates_on_seeds_disjoint_from_evaluation(
    seeds: list[int], expected: list[int] | None
) -> None:
    record = _new_record()
    # A collapsed bracket that the bisection does not evaluate goes to final validation.
    backend = _backend(record, bracket=(0, 0))

    lod_search.find_lod_for_ser(backend, _cfg(), seeds, target_ser=0.05, use_seed_cache=False)

    assert record["evaluation"]
    assert set(record["evaluation"]) <= set(seeds)
    assert len(record["validation_calibration"]) == 1
    cal_seeds = record["validation_calibration"][0]
    assert len(cal_seeds) == 10
    assert set(cal_seeds).isdisjoint(seeds)
    if expected is not None:
        assert cal_seeds == expected


def test_calibration_seeds_for_evaluation_keeps_or_derives_seeds() -> None:
    assert calibration.calibration_seeds_for_evaluation(_seed_sequence_ids(6), 6) == list(range(6))
    assert calibration.calibration_seeds_for_evaluation([], 4) == list(range(4))

    derived = calibration.calibration_seeds_for_evaluation(list(range(8)), 6)
    assert len(derived) == 6
    assert set(derived).isdisjoint(range(8))
    assert derived == calibration.calibration_seeds_for_evaluation(list(reversed(range(8))), 6)
    assert derived == calibration.calibration_seeds_for_evaluation(list(range(8)), 10)[:6]


def test_stage09_anchor_fingerprint_depends_on_the_calibration_seed_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    current = stage09_ts_anchors._anchor_config_fingerprint(cfg)

    monkeypatch.setattr(stage09_ts_anchors, "CALIBRATION_SEED_SCHEME", "overlapping_range")

    assert stage09_ts_anchors._anchor_config_fingerprint(cfg) != current


def test_sensitivity_anchor_from_an_earlier_seed_scheme_is_recomputed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    lod_calls: list[list[int]] = []

    def fake_compute_lod(cfg, seeds, target_ser, cache_label, resume_search=True, use_seed_cache=True):
        lod_calls.append(list(seeds))
        return 1234.0, 0.005, {}

    monkeypatch.setattr(sensitivity_study, "project_root", tmp_path)
    monkeypatch.setattr(sensitivity_study, "_compute_lod", fake_compute_lod)
    monkeypatch.setattr(sensitivity_study, "calculate_dynamic_symbol_period", lambda distance, cfg: 1.0)
    monkeypatch.setattr(sensitivity_study, "_resolve_detection_window", lambda cfg, ts: None)
    cache_path = tmp_path / "results" / "cache" / "stage8_anchor_mosk_d25_ser0.01_isi0.json"
    cache_path.parent.mkdir(parents=True)
    stale = {
        "nm_anchor": 999.0,
        "anchor_ctrl": False,
        "detector_mode": None,
        "decision_window_policy": "fraction_of_ts",
        "decision_window_fraction": 0.9,
    }
    cache_path.write_text(json.dumps(stale), encoding="utf-8")

    def resolve() -> tuple[float, str]:
        return sensitivity_study._resolve_anchor_nm(_cfg(), 25, 0.01, [0, 1, 2], None, False, False, False)

    assert resolve() == (1234.0, "calibrated")
    assert lod_calls == [[0, 1, 2]]
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert saved["calibration_seed_scheme"] == calibration.CALIBRATION_SEED_SCHEME

    assert resolve() == (1234.0, "calibrated")
    assert lod_calls == [[0, 1, 2]]
