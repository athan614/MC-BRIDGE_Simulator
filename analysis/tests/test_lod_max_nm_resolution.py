"""The LoD search ceiling: --lod-max-nm when given, else pipeline.lod_nm_max, else 1,000,000."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import pytest

from analysis import core_analysis_backend as core
from analysis import run_master
from analysis.services import lod_search


def _cfg(lod_nm_max: Optional[int]) -> dict[str, Any]:
    pipeline: dict[str, Any] = {
        "distance_um": 25.0,
        "modulation": "Hybrid",
        "use_control_channel": True,
        "sequence_length": 10,
        "time_window_s": 0.5,
    }
    if lod_nm_max is not None:
        pipeline["lod_nm_max"] = lod_nm_max
    return {"pipeline": pipeline, "sim": {"dt_s": 0.1}, "detection": {}}


@pytest.mark.parametrize(
    ("config_value", "cli_value", "expected"),
    [(20_000, None, 20_000), (20_000, 50_000, 50_000), (None, None, 1_000_000), (None, 300, 300)],
)
def test_resolution_order(config_value: Optional[int], cli_value: Optional[int], expected: int) -> None:
    assert lod_search.resolve_lod_nm_max(_cfg(config_value), cli_value) == expected


def test_older_top_level_key_is_still_read() -> None:
    cfg = _cfg(None)
    cfg["lod_max_nm"] = 7_000

    assert lod_search.resolve_lod_nm_max(cfg, None) == 7_000


@pytest.mark.parametrize(
    ("config_value", "argv", "expected"),
    [(20_000, [], 20_000), (20_000, ["--lod-max-nm", "50000"], 50_000), (None, [], 1_000_000)],
)
def test_core_runner_overrides_keep_the_configured_ceiling(
    config_value: Optional[int], argv: list[str], expected: int
) -> None:
    args = core.parse_arguments(argv)
    cfg = _cfg(config_value)

    core.apply_cli_overrides(cfg, args)

    assert cfg["pipeline"]["lod_nm_max"] == expected
    # The LoD stage reads the ceiling from the arguments as well.
    assert args.lod_max_nm == expected


@pytest.mark.parametrize(
    ("config_value", "cli_value", "expected"),
    [(20_000, None, 20_000), (20_000, 50_000, 50_000), (None, None, 1_000_000)],
)
def test_lod_search_runs_up_to_the_resolved_ceiling(
    monkeypatch: pytest.MonkeyPatch, tmp_path, config_value: Optional[int], cli_value: Optional[int], expected: int
) -> None:
    ceilings: list[int] = []

    def fake_find_lod_for_ser(backend, cfg, *args, **kwargs):
        ceilings.append(int(cfg["pipeline"]["lod_nm_max"]))
        return 100.0, 0.04, 1, {"total_s": 0.0, "seeds_simulated": 1, "iterations": 1}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        _get_correlation_mode=lambda cfg: "measured",
        _get_distance_freeze_payload=lambda cfg, dist, keep_window=False: None,
        estimate_isi_overlap_ratio=lambda cfg: 0.0,
        _maybe_warn_isi_overlap=lambda *args, **kwargs: None,
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        _enforce_min_window=lambda cfg, ts: 0.5,
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        run_single_instance=lambda cfg, seed, attach_isi_meta=False: {"ser": 0.04, "symbol_period_s": 1.0},
        run_param_seed_combo=lambda *args, **kwargs: {},
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: tmp_path / "lod_state.json",
        _lod_debug_log=lambda payload: None,
    )
    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", lambda *a, **k: (0.04, 1.9, 1.8, 2.0))

    lod_search.process_distance_for_lod(
        backend,
        25.0,
        _cfg(config_value),
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=cli_value, full_seeds=[1], allow_ts_exceed=True),
    )

    assert ceilings == [expected]


def _child_command(monkeypatch: pytest.MonkeyPatch, cli_argv: list[str]) -> list[str]:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    args = run_master.finalize_execution_args(parser.parse_args(cli_argv), parser, cli_argv)
    return run_master._build_run_final_cmd_for_mode(args, "Hybrid", use_ctrl=True)


@pytest.mark.parametrize("preset", [[], ["--preset", "production"]])
def test_pipeline_runner_does_not_forward_an_unset_ceiling(monkeypatch: pytest.MonkeyPatch, preset: list[str]) -> None:
    cmd = _child_command(monkeypatch, preset)

    assert "--lod-max-nm" not in cmd


def test_pipeline_runner_forwards_an_explicit_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = _child_command(monkeypatch, ["--lod-max-nm", "20000"])

    assert cmd.count("--lod-max-nm") == 1
    assert cmd[cmd.index("--lod-max-nm") + 1] == "20000"
