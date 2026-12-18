"""Stage 2 recognises a finished LoD distance whatever seed IDs its search used.

find_lod_for_ser adds the calibration seed scheme to the configuration it hashes
when a search seed is below 10; the expected resume hash of Stage 2 is built
through the same helper, so that such a distance is recognised as complete.
"""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from analysis import core_analysis_backend as core
from analysis.services import lod_search
from analysis.stages import stage02_lod_vs_distance as stage02

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _InlinePool:
    _max_workers = 1

    def get_pool(self, max_workers: Any = None) -> "_InlinePool":
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A stand-in engine without errors; only the configuration identity matters here."""

    def fake_run_sequence(cfg: dict) -> dict:
        length = int(cfg["pipeline"]["sequence_length"])
        return {"errors": 0, "sequence_length": length, "stats_da": [], "stats_sero": []}

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: {})
    monkeypatch.setattr(core, "calibrate_thresholds", lambda *args, **kwargs: {})
    monkeypatch.setattr(core, "_measure_rho_for_seed", lambda cfg, mode: float("nan"))
    monkeypatch.setattr(core, "estimate_isi_overlap_ratio", lambda cfg: 0.0)
    monkeypatch.setattr(core, "read_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "global_pool", _InlinePool())
    monkeypatch.setattr(core, "project_root", tmp_path)


def _lod_cfg() -> dict:
    cfg = core.load_processed_config(core.preprocess_config_full, PROJECT_ROOT / "config" / "default.yaml")
    cfg["pipeline"].update(
        {"modulation": "MoSK", "sequence_length": 1000, "enable_isi": False, "use_control_channel": False}
    )
    return cfg


def _args(seeds: list[int]) -> SimpleNamespace:
    return SimpleNamespace(lod_seq_len=250, lod_max_nm=1000000, full_seeds=list(seeds))


@pytest.mark.parametrize("seeds", [[101, 102], [3, 4]])
def test_expected_resume_hash_matches_the_hash_of_the_search(engine, seeds: list[int]) -> None:
    row = lod_search.process_distance_for_lod(
        core, 25.0, _lod_cfg(), list(seeds), 0.01, False, None, False, _args(seeds)
    )
    expected = stage02._expected_lod_resume_hash(
        core, _lod_cfg(), distance_um=25.0, seeds=seeds, target_ser=0.01, args=_args(seeds)
    )

    assert row["lod_config_hash"]
    assert row["lod_config_hash"] == expected


def test_search_hash_config_adds_the_scheme_only_for_seed_ids_below_ten() -> None:
    cfg = {"pipeline": {"distance_um": 25.0}}

    assert lod_search.lod_search_hash_config(cfg, [101, 102]) is cfg
    marked = lod_search.lod_search_hash_config(cfg, [3, 4])
    assert marked["_lod_calibration_seed_scheme"]
    assert "_lod_calibration_seed_scheme" not in cfg
