"""The Hybrid guard/ISI grid and the generic sweeps calibrate on seed IDs they do not evaluate."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis.services import guard_isi, sweeps
from analysis.services.calibration import CALIBRATION_SEED_SCHEME


def _seed_sequence_seeds(count: int) -> list[int]:
    return [int(seed) for seed in np.random.SeedSequence(2026).generate_state(count)]


def _apply_sweep_param(cfg, param, value):
    section, field = param.split(".", 1)
    cfg.setdefault(section, {})[field] = value


def _grid_backend(calls: dict) -> SimpleNamespace:
    def calibrate_thresholds_cached(cfg, seeds, recalibrate=False):
        calls["calibration"].append([int(seed) for seed in seeds])
        return {"hybrid_threshold_da": 0.1, "hybrid_threshold_sero": 0.2}

    def apply_thresholds_into_cfg(cfg, thresholds):
        cfg["pipeline"].update(thresholds)

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        calls["evaluation"].append(int(seed))
        return {
            "ser": 0.0,
            "subsymbol_errors": {"mosk": 0, "csk": 0},
            "symbol_period_s": 1.0,
            "isi_memory_symbols": 1.0,
            "isi_overlap_ratio": 0.0,
            "isi_ratio_mean": 0.0,
            "isi_ratio_median": 0.0,
        }

    return SimpleNamespace(
        _apply_sweep_param=_apply_sweep_param,
        calibrate_thresholds_cached=calibrate_thresholds_cached,
        _apply_thresholds_into_cfg=apply_thresholds_into_cfg,
        get_nt_params=lambda cfg, name: {},
        _atomic_write_json=lambda path, payload: calls["meta"].append(dict(payload)),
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


def _grid_cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "Hybrid",
            "Nm_per_symbol": 1000.0,
            "distance_um": 25.0,
            "symbol_period_s": 1.0,
            "use_control_channel": False,
        },
        "analysis": {"stage4_grid_seed_count": 3},
    }


def _run_grid(tmp_path, seeds: list[int]) -> dict:
    calls: dict = {"calibration": [], "evaluation": [], "meta": []}
    guard_isi.write_hybrid_isi_distance_grid(
        _grid_backend(calls), _grid_cfg(), [25.0, 45.0], [0.1], tmp_path / "grid.csv", seeds
    )
    return calls


@pytest.mark.parametrize("seeds", [[0, 1, 2], [2, 0, 5, 9], _seed_sequence_seeds(3)])
def test_hybrid_grid_calibrates_on_seeds_disjoint_from_its_evaluation_seeds(tmp_path, seeds) -> None:
    calls = _run_grid(tmp_path, seeds)

    evaluated = set(calls["evaluation"])
    assert evaluated == set(seeds[:3])
    assert len(calls["calibration"]) == 2
    for cal_seeds in calls["calibration"]:
        assert len(cal_seeds) == 3
        assert not set(cal_seeds) & evaluated


def test_hybrid_grid_keeps_ids_zero_to_two_when_the_evaluation_seeds_avoid_them(tmp_path) -> None:
    calls = _run_grid(tmp_path, _seed_sequence_seeds(3))

    assert calls["calibration"] == [[0, 1, 2], [0, 1, 2]]


def test_hybrid_grid_fingerprint_depends_on_the_calibration_seed_scheme(tmp_path, monkeypatch) -> None:
    current = _run_grid(tmp_path, [0, 1, 2])["meta"][0]
    assert current["calibration_seed_scheme"] == CALIBRATION_SEED_SCHEME
    assert not set(current["calibration_seeds"]) & {0, 1, 2}

    monkeypatch.setattr(guard_isi, "CALIBRATION_SEED_SCHEME", "earlier_scheme")
    earlier = _run_grid(tmp_path, [0, 1, 2])["meta"][0]

    assert earlier["fingerprint"] != current["fingerprint"]


class _SweepBackend:
    def __init__(self) -> None:
        self.calibration_seeds: list[list[int]] = []
        self.snapshot_seeds: list[list[int]] = []

    def flush_staged_rows(self, _path):
        return None

    def _value_key(self, value):
        return f"{float(value):.10g}"

    def _get_correlation_mode(self, _cfg):
        return "legacy"

    def _compose_correlation_cache_tag(self, cache_tag, corr_mode):
        return f"{cache_tag}__corr_{corr_mode}" if cache_tag else f"corr_{corr_mode}"

    def _apply_sweep_param(self, cfg, param, value):
        _apply_sweep_param(cfg, param, value)

    def _get_param_value(self, cfg, param):
        section, field = param.split(".", 1)
        return cfg.get(section, {}).get(field)

    def _build_freeze_snapshot(self, cfg, param, baseline_value, cal_seeds, recalibrate):
        self.snapshot_seeds.append([int(seed) for seed in cal_seeds])
        return {"thresholds": {"mosk_threshold": 0.1}, "noise": {}, "baseline_id": "x"}

    def calibrate_thresholds_cached(self, _cfg, seeds, _recalibrate):
        self.calibration_seeds.append([int(seed) for seed in seeds])
        return {"mosk_threshold": 0.1}

    def _json_safe(self, payload):
        return payload


def _sweep_cfg(freeze: bool = False) -> dict:
    return {
        "pipeline": {"modulation": "MoSK", "use_control_channel": False, "sequence_length": 16, "guard_factor": 0.1},
        "analysis": {"freeze_calibration": freeze},
    }


def _prepare(backend: _SweepBackend, seeds: list[int], freeze: bool = False):
    return sweeps.prepare_sweep_execution(
        backend,
        _sweep_cfg(freeze),
        seeds,
        "pipeline.guard_factor",
        [0.1, 0.5],
        None,
        resume=False,
        cache_tag=None,
        recalibrate=False,
    )


@pytest.mark.parametrize("seeds", [list(range(6)), [3, 7], [9]])
def test_sweep_calibrates_on_seeds_disjoint_from_its_evaluation_seeds(seeds) -> None:
    backend = _SweepBackend()
    _prepare(backend, seeds)

    assert backend.calibration_seeds
    for cal_seeds in backend.calibration_seeds:
        assert len(cal_seeds) == 10
        assert not set(cal_seeds) & set(seeds)


def test_frozen_sweep_snapshot_calibrates_on_seeds_disjoint_from_its_evaluation_seeds() -> None:
    backend = _SweepBackend()
    _prepare(backend, [0, 1, 2], freeze=True)

    assert len(backend.snapshot_seeds) == 1
    assert len(backend.snapshot_seeds[0]) == 10
    assert not set(backend.snapshot_seeds[0]) & {0, 1, 2}


def test_sweep_keeps_ids_zero_to_nine_and_its_hashes_for_seed_sequence_seeds(monkeypatch) -> None:
    seeds = _seed_sequence_seeds(4)
    backend = _SweepBackend()
    hashes = _prepare(backend, seeds).resume_hashes

    assert backend.calibration_seeds == [list(range(10))] * 2
    monkeypatch.setattr(sweeps, "CALIBRATION_SEED_SCHEME", "earlier_scheme")
    assert _prepare(_SweepBackend(), seeds).resume_hashes == hashes


def test_sweep_hashes_with_derived_calibration_seeds_depend_on_the_seed_scheme(monkeypatch) -> None:
    hashes = _prepare(_SweepBackend(), [0, 1, 2]).resume_hashes

    monkeypatch.setattr(sweeps, "CALIBRATION_SEED_SCHEME", "earlier_scheme")
    assert _prepare(_SweepBackend(), [0, 1, 2]).resume_hashes != hashes
