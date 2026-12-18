"""Calibrations that used fixed seed IDs keep them only when no evaluation seed uses one.

Stage 1's initial CSK and Hybrid calibration, the neurotransmitter-pair sweep
and the ISI anchor probe of Stage 4 fitted their thresholds on the IDs 0..9
(0..3 for the probe) whatever the evaluation seeds were. With the seeds the
packaged stages derive (SeedSequence values) nothing changes; with seed lists
that contain small IDs the thresholds are fitted on derived IDs instead.
"""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis import run_core_stages
from analysis.services import calibration
from analysis.stages import stage01_ser_vs_nm, stage04_guard_frontier
from src.config_utils import preprocess_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Stop(Exception):
    pass


def _seed_sequence_ids(count: int, base: int = 2026) -> list[int]:
    # run_core_stages derives its evaluation seeds this way (--seed-base, default 2026).
    return [int(seed) for seed in np.random.SeedSequence(base).generate_state(count)]


def _config(mode: str) -> dict:
    cfg = preprocess_config(yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8")))
    cfg["pipeline"]["modulation"] = mode
    return cfg


def _stage1_calibration_seeds(tmp_path: Path, mode: str, seeds: list[int]) -> list[int]:
    recorded: list[list[int]] = []

    def calibrate_thresholds(_cfg: dict, cal_seeds: list[int], **_kwargs: Any) -> dict:
        recorded.append([int(seed) for seed in cal_seeds])
        raise _Stop

    context = SimpleNamespace(
        args=SimpleNamespace(ablation_parallel=False, resume=False, debug_calibration=False),
        cfg=_config(mode),
        mode=mode,
        data_dir=tmp_path,
        suffix="",
        seeds=list(seeds),
        hierarchy_supported=False,
    )
    with pytest.raises(_Stop):
        stage01_ser_vs_nm.execute(context, SimpleNamespace(calibrate_thresholds=calibrate_thresholds))
    assert len(recorded) == 1
    return recorded[0]


@pytest.mark.parametrize("mode", ["CSK", "Hybrid"])
def test_stage1_initial_calibration_keeps_ids_0_to_9_for_seed_sequence_seeds(tmp_path: Path, mode: str) -> None:
    assert _stage1_calibration_seeds(tmp_path, mode, _seed_sequence_ids(5)) == list(range(10))


@pytest.mark.parametrize("mode", ["CSK", "Hybrid"])
def test_stage1_initial_calibration_avoids_small_evaluation_seeds(tmp_path: Path, mode: str) -> None:
    evaluation = [0, 1, 2, 3, 4]
    cal_seeds = _stage1_calibration_seeds(tmp_path, mode, evaluation)

    assert len(cal_seeds) == 10
    assert not set(cal_seeds) & set(evaluation)
    # The same IDs as the sweep's own calibration for these evaluation seeds.
    assert cal_seeds == calibration.calibration_seeds_for_evaluation(evaluation, 10)


def _nt_pair_calibration_seeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seeds: list[int]) -> list[int]:
    recorded: list[list[int]] = []

    def calibrate_thresholds_cached(_cfg: dict, cal_seeds: list[int], _recalibrate: bool = False) -> dict:
        recorded.append([int(seed) for seed in cal_seeds])
        raise _Stop

    monkeypatch.setattr(core, "project_root", tmp_path)
    monkeypatch.setattr(core, "calibrate_thresholds_cached", calibrate_thresholds_cached)
    args = SimpleNamespace(nt_pairs="DA-SERO", recalibrate=False)
    with pytest.raises(_Stop):
        core.run_csk_nt_pair_sweeps(args, _config("CSK"), list(seeds), [1000])
    assert len(recorded) == 1
    return recorded[0]


def test_nt_pair_calibration_keeps_ids_0_to_9_for_seed_sequence_seeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _nt_pair_calibration_seeds(monkeypatch, tmp_path, _seed_sequence_ids(5)) == list(range(10))


def test_nt_pair_calibration_avoids_small_evaluation_seeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    evaluation = [3, 9, 12]
    cal_seeds = _nt_pair_calibration_seeds(monkeypatch, tmp_path, evaluation)

    assert len(cal_seeds) == 10
    assert not set(cal_seeds) & set(evaluation)


def test_isi_anchor_probe_keeps_ids_0_to_3_for_seed_sequence_seeds() -> None:
    seeds = _seed_sequence_ids(5)
    probe_seeds, cal_seeds = stage04_guard_frontier.isi_anchor_probe_seeds(seeds)

    assert probe_seeds == seeds[:3]
    assert cal_seeds == [0, 1, 2, 3]


@pytest.mark.parametrize("seeds", [[0, 1, 2, 3, 4], [2], [7, 3]])
def test_isi_anchor_probe_calibrates_on_ids_it_does_not_evaluate(seeds: list[int]) -> None:
    probe_seeds, cal_seeds = stage04_guard_frontier.isi_anchor_probe_seeds(seeds)

    assert probe_seeds == seeds[:3]
    assert len(cal_seeds) == 4
    assert not set(cal_seeds) & set(probe_seeds)


def test_threshold_cache_keys_of_seed_sequence_runs_are_those_of_ids_0_to_9() -> None:
    cfg = _config("CSK")
    cal_seeds = calibration.calibration_seeds_for_evaluation(_seed_sequence_ids(20), 10)

    assert core.get_cache_key(cfg, cal_seeds) == core.get_cache_key(cfg, list(range(10)))
    assert core._thresholds_filename(cfg, cal_seeds) == core._thresholds_filename(cfg, list(range(10)))


class _InlinePool:
    _max_workers = 1

    def get_pool(self, max_workers: Any = None) -> "_InlinePool":
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    def cancel_pending(self) -> None:
        pass

    def force_kill(self) -> None:
        pass

    def shutdown(self, *args: Any, **kwargs: Any) -> None:
        pass


def _run_stage1(monkeypatch: pytest.MonkeyPatch, root: Path, mode: str) -> tuple[pd.DataFrame, list[list[int]], list[str]]:
    """Run Stage 1 with a stand-in engine; return the table, the calibration seeds and their cache keys."""
    calibration_seeds: list[list[int]] = []
    cache_keys: list[str] = []

    def calibrate_thresholds(cfg: dict, seeds: list[int], **_kwargs: Any) -> dict:
        calibration_seeds.append([int(seed) for seed in seeds])
        cache_keys.append(core.get_cache_key(cfg, seeds))
        # Thresholds that depend on the seeds, so that the resume hashes do too.
        return {"mosk_threshold": float(sum(seeds))}

    def fake_run_sequence(cfg: dict) -> dict:
        return {"errors": 1, "sequence_length": int(cfg["pipeline"]["sequence_length"]), "stats_da": [], "stats_sero": []}

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(core, "global_pool", _InlinePool())
    monkeypatch.setattr(core, "calibrate_thresholds", calibrate_thresholds)
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: {})
    monkeypatch.setattr(core, "_measure_rho_for_seed", lambda cfg, mode: float("nan"))
    monkeypatch.setattr(core, "estimate_isi_overlap_ratio", lambda cfg: 0.0)
    monkeypatch.setattr(core, "read_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(core, "project_root", root)
    monkeypatch.setattr(core, "run_zero_signal_noise_analysis", lambda **kwargs: None)
    for name in ("MCVD_CONFIG_PATH", "MCVD_PROGRESS_PATH", "MCVD_DASHBOARD_CLEANUP_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "default.yaml"
    config_path.write_text((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    exit_code = run_core_stages.main(
        [
            "--config", str(config_path), "--mode", mode, "--run-stages", "1", "--nm-grid", "5000,8000",
            "--num-seeds", "2", "--sequence-length", "10", "--progress", "none", "--no-log",
            "--no-transcript", "--disable-isi", "--max-workers", "1",
        ]
    )
    assert exit_code == 0
    table = pd.read_csv(root / "results" / "data" / f"ser_vs_nm_{mode.lower()}.csv")
    return table, calibration_seeds, cache_keys


@pytest.mark.parametrize("mode", ["CSK", "Hybrid"])
def test_stage1_resume_hashes_of_seed_sequence_runs_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    current, current_seeds, current_keys = _run_stage1(monkeypatch, tmp_path / "current", mode)
    # The earlier behaviour: the initial calibration always used the IDs 0..9.
    monkeypatch.setattr(stage01_ser_vs_nm, "calibration_seeds_for_evaluation", lambda _seeds, count: list(range(count)))
    earlier, earlier_seeds, earlier_keys = _run_stage1(monkeypatch, tmp_path / "earlier", mode)

    assert current_seeds == earlier_seeds == [list(range(10))]
    assert current_keys == earlier_keys
    columns = ["pipeline_Nm_per_symbol", "use_ctrl", "sweep_config_hash", "sweep_base_config_hash"]
    pd.testing.assert_frame_equal(
        current[columns].reset_index(drop=True), earlier[columns].reset_index(drop=True)
    )
    assert current["sweep_config_hash"].nunique() == 2
