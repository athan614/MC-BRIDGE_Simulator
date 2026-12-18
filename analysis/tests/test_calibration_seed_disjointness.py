"""Calibration records must not share seed IDs (and so random streams) with evaluation records."""

from __future__ import annotations

import argparse
from typing import Any

import pytest

from analysis.services.calibration import disjoint_calibration_seeds
from analysis.stages import stage09_ts_sweep
from analysis.studies import sensitivity_study


def test_disjoint_calibration_seeds_are_deterministic_and_disjoint() -> None:
    evaluation = list(range(12))

    first = disjoint_calibration_seeds(evaluation, 12)
    second = disjoint_calibration_seeds(list(reversed(evaluation)), 12)

    assert first == second
    assert len(first) == 12
    assert len(set(first)) == 12
    assert set(first).isdisjoint(evaluation)


def _stage_cfg() -> dict[str, Any]:
    return {
        "pipeline": {
            "modulation": "MoSK",
            "csk_levels": 4,
            "use_control_channel": False,
            "symbol_period_s": 1.0,
            "distance_um": 45.0,
        },
        "detection": {"decision_window_policy": "full_ts"},
        "sim": {"dt_s": 0.1},
    }


@pytest.mark.parametrize("seed_count", [3, 6, 9])
def test_stage09_point_calibrates_on_seeds_disjoint_from_evaluation(
    monkeypatch: pytest.MonkeyPatch, seed_count: int
) -> None:
    calibration_seeds: list[list[int]] = []
    evaluation_seeds: list[int] = []

    def fake_calibrate(_cfg: dict, seeds: list[int]) -> dict:
        calibration_seeds.append(list(seeds))
        return {"mosk_threshold": 0.0}

    def fake_run_single_instance(_cfg: dict, seed: int, attach_isi_meta: bool = True) -> dict:
        evaluation_seeds.append(int(seed))
        return {"errors": 0}

    monkeypatch.setattr(stage09_ts_sweep, "calibrate_thresholds_cached", fake_calibrate)
    monkeypatch.setattr(stage09_ts_sweep, "run_single_instance", fake_run_single_instance)
    monkeypatch.setattr(stage09_ts_sweep, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(stage09_ts_sweep, "aggregate_ts_metrics", lambda results, levels: {})

    seeds = list(range(seed_count))
    stage09_ts_sweep._collect_point(_stage_cfg(), 1.0, 1000, seeds)

    assert evaluation_seeds == seeds
    assert len(calibration_seeds) == 1
    assert len(calibration_seeds[0]) == max(6, seed_count)
    assert set(calibration_seeds[0]).isdisjoint(seeds)


@pytest.mark.parametrize("seed_count", [3, 8])
def test_sensitivity_profile_calibrates_on_seeds_disjoint_from_evaluation(
    monkeypatch: pytest.MonkeyPatch, seed_count: int
) -> None:
    calibration_seeds: list[list[int]] = []
    evaluation_seeds: list[int] = []

    def fake_calibrate(_cfg: dict, seeds: list[int]) -> dict:
        calibration_seeds.append(list(seeds))
        return {"mosk_threshold": 0.0}

    def fake_run_single_instance(_cfg: dict, seed: int, attach_isi_meta: bool = True) -> dict:
        evaluation_seeds.append(int(seed))
        return {"errors": 0}

    monkeypatch.setattr(sensitivity_study, "calibrate_thresholds_cached", fake_calibrate)
    monkeypatch.setattr(sensitivity_study, "run_single_instance", fake_run_single_instance)
    monkeypatch.setattr(sensitivity_study, "_aggregate_results", lambda cfg, results: {})
    monkeypatch.setattr(sensitivity_study, "_SEED_WORKERS", 1)

    seeds = list(range(seed_count))
    sensitivity_study._collect_metric_profile(_stage_cfg(), seeds)

    assert evaluation_seeds == seeds
    assert len(calibration_seeds) == 1
    assert set(calibration_seeds[0]).isdisjoint(seeds)


def test_sensitivity_freeze_snapshot_calibrates_on_seeds_disjoint_from_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot_seeds: list[list[int]] = []

    def fake_build_freeze_snapshot(cfg, param_name, baseline_value, cal_seeds, recalibrate):
        snapshot_seeds.append(list(cal_seeds))
        return {"thresholds": {}, "noise": {}}

    monkeypatch.setattr(sensitivity_study, "_build_freeze_snapshot", fake_build_freeze_snapshot)

    seeds = list(range(4))
    snapshots = sensitivity_study._build_stage8_freeze_snapshots(
        _stage_cfg(), 45, 1000.0, [True, False], None, seeds
    )

    assert set(snapshots) == {True, False}
    assert len(snapshot_seeds) == 2
    for cal_seeds in snapshot_seeds:
        assert len(cal_seeds) == 6
        assert set(cal_seeds).isdisjoint(seeds)


def test_stage09_results_from_the_earlier_seed_scheme_are_not_reused() -> None:
    cfg = _stage_cfg()
    base_tag = stage09_ts_sweep.build_stage09_cache_tag(cfg, 45.0, 1000)

    tag = stage09_ts_sweep._sweep_cache_tag(cfg, 45.0, 1000)

    assert tag != base_tag
    assert tag.startswith(base_tag)


def test_sensitivity_run_tag_depends_on_the_calibration_seed_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    args = argparse.Namespace(metric="ser", detector_mode=None, seeds=4, target_ser=0.01)
    current = sensitivity_study._build_run_tag(_stage_cfg(), 45.0, 1000.0, False, args)

    monkeypatch.setattr(sensitivity_study, "CALIBRATION_SEED_SCHEME", "overlapping_range")

    assert sensitivity_study._build_run_tag(_stage_cfg(), 45.0, 1000.0, False, args) != current
