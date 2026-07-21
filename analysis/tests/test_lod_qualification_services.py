"""Public-service tests for rigorous Stage-2 LoD qualification."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.services import lod_search
from analysis.services.lod_qualification import (
    AdaptiveLodCandidate,
    HeldoutSymbolSequence,
    lod_qualification_audit_defaults,
    qualify_heldout_lod,
    resolve_lod_qualification_settings,
    select_adaptive_lod_candidate,
)


def _config(*, enabled: bool) -> dict:
    return {
        "analysis": {
            "lod_qualification": {
                "enabled": enabled,
                "holdout_seed_count": 2,
                "sequence_length": 200,
                "block_length_symbols": 5,
                "bootstrap_replicates": 100,
                "bootstrap_random_seed": 731,
                "confidence_level": 0.95,
                "calibration_seed_count": 3,
            }
        },
        "pipeline": {
            "random_seed": 2025,
            "sequence_length": 100,
            "distance_um": 45.0,
            "symbol_period_s": 1.0,
            "time_window_s": 1.0,
            "Nm_per_symbol": 6400,
            "modulation": "MoSK",
            "use_control_channel": True,
            "enable_isi": False,
            "lod_nm_max": 100_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }


def _records(
    seed_ids: tuple[int, ...],
    *,
    errors: int,
    length: int = 200,
) -> list[HeldoutSymbolSequence]:
    output: list[HeldoutSymbolSequence] = []
    for seed in seed_ids:
        tx = np.resize(np.array([0, 1], dtype=int), length)
        rx = tx.copy()
        if errors:
            rx[:errors] = 1 - rx[:errors]
        output.append(HeldoutSymbolSequence(seed_id=seed, symbols_tx=tx, symbols_rx=rx))
    return output


def test_settings_default_to_legacy_and_support_a_future_cli_override() -> None:
    legacy = resolve_lod_qualification_settings(_config(enabled=False))
    overridden = resolve_lod_qualification_settings(
        _config(enabled=False),
        args=SimpleNamespace(lod_heldout_qualification=True),
    )

    assert not legacy.enabled
    assert overridden.enabled
    assert overridden.holdout_seed_count == 2
    assert overridden.sequence_length == 200
    assert overridden.block_length_symbols == 5


def test_candidate_selection_uses_immediate_lower_tested_point() -> None:
    candidate = select_adaptive_lod_candidate(
        candidate_nm=6400,
        tested_nm=[7200, 5600, 6000, 6000, 6400],
        search_seed_ids=[3, 1, 2],
    )

    assert candidate == AdaptiveLodCandidate(6400, 6000, (1, 2, 3))
    with pytest.raises(ValueError, match="did not test a point below"):
        select_adaptive_lod_candidate(
            candidate_nm=6400,
            tested_nm=[6400, 7000],
            search_seed_ids=[1],
        )


def test_stage_record_contains_claim_critical_qualification_audit() -> None:
    adaptive = AdaptiveLodCandidate(6400, 6000, (1, 2))
    holdout = (901, 902)
    result = qualify_heldout_lod(
        adaptive,
        _records(holdout, errors=0),
        _records(holdout, errors=40),
        target_ser=0.05,
        block_length=5,
        bootstrap_replicates=100,
        bootstrap_random_seed=731,
        alphabet_size=2,
    )
    record = result.to_stage_record()

    assert result.qualified
    assert record["lod_qualification_candidate_nm"] == 6400
    assert record["lod_qualification_lower_neighbor_nm"] == 6000
    assert record["lod_qualification_holdout_seed_ids"] == "901;902"
    assert record["lod_qualification_candidate_upper"] <= 0.05
    assert record["lod_qualification_lower_upper"] > 0.05
    assert record["lod_qualification_qualified"] is True
    assert set(record) == set(lod_qualification_audit_defaults())


def test_stage2_holdout_runner_uses_disjoint_evaluation_and_calibration_panels() -> None:
    cfg = _config(enabled=True)
    calls: list[tuple[str, int, int]] = []
    calibration_panels: list[tuple[int, ...]] = []

    def run_param(cfg_run, _param, nm, seed, **kwargs):
        phase = str(kwargs["sweep_name"])
        calls.append((phase, int(nm), int(seed)))
        length = int(cfg_run["pipeline"]["sequence_length"])
        tx = np.resize(np.array([0, 1], dtype=int), length)
        rx = tx.copy()
        if int(nm) < 6400:
            rx[:40] = 1 - rx[:40]
        return {
            "symbols_tx": tx.tolist(),
            "symbols_rx": rx.tolist(),
            "sequence_length": length,
        }

    backend = SimpleNamespace(
        _get_correlation_mode=lambda _cfg: "configured",
        calculate_dynamic_symbol_period=lambda _distance, _cfg: 1.0,
        _enforce_min_window=lambda _cfg, _ts: 1.0,
        calibrate_thresholds_cached=lambda _cfg, seeds: (
            calibration_panels.append(tuple(seeds)) or {}
        ),
        _apply_thresholds_into_cfg=lambda _cfg, _thresholds: None,
        _compose_correlation_cache_tag=lambda tag, mode: f"{tag}-{mode}",
        _lod_config_hash=lambda _cfg, _target, _seeds: "qualification-hash",
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=run_param,
    )

    result, completed = lod_search._qualify_fixed_lod_candidate(
        backend,
        cfg,
        dist_um=45.0,
        candidate_nm=6400,
        tested_nm=[5600, 6000, 6400],
        search_seeds=[1, 2],
        target_ser=0.05,
        frozen_distance_payload=None,
        args=SimpleNamespace(),
        progress_cb=None,
    )

    assert result.qualified
    assert completed == 4
    assert set(result.holdout_seed_ids).isdisjoint({1, 2})
    assert {phase for phase, _, _ in calls} == {
        "lod_holdout_candidate",
        "lod_holdout_lower_neighbor",
    }
    assert all(set(panel).isdisjoint({1, 2, *result.holdout_seed_ids}) for panel in calibration_panels)


@pytest.mark.parametrize("candidate_errors", [0, 40])
def test_process_distance_records_fixed_holdout_result_without_replacement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    candidate_errors: int,
) -> None:
    cfg = _config(enabled=True)
    adaptive = AdaptiveLodCandidate(6400, 6000, (1, 2))
    qualification = qualify_heldout_lod(
        adaptive,
        _records((901, 902), errors=candidate_errors),
        _records((901, 902), errors=60),
        target_ser=0.05,
        block_length=5,
        bootstrap_replicates=100,
        bootstrap_random_seed=731,
        alphabet_size=2,
    )
    saved_states: list[dict] = []

    def fake_find(_backend, cfg_search, *_args, **_kwargs):
        cfg_search["_lod_eval_trace"] = [
            {"nm": 5600, "ser": 0.2},
            {"nm": 6000, "ser": 0.1},
            {"nm": 6400, "ser": 0.04},
        ]
        return 6400, 0.04, 2, {
            "total_s": 0.0,
            "seeds_simulated": 2,
            "iterations": 3,
            "config_hash": "search-hash",
        }

    def fake_qualify(*_args, **kwargs):
        assert kwargs["candidate_nm"] == 6400
        assert kwargs["tested_nm"] == [5600, 6000, 6400]
        return qualification, 4

    def legacy_validation(*_args, **_kwargs):
        raise AssertionError("legacy validation must not run in the rigorous path")

    def run_param(_cfg, _param, _value, _seed, **_kwargs):
        return {
            "ser": 0.04,
            "errors": 4,
            "sequence_length": 100,
            "symbol_period_s": 1.0,
        }

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        _get_correlation_mode=lambda _cfg: "configured",
        _get_distance_freeze_payload=lambda _cfg, _distance, keep_window=False: None,
        estimate_isi_overlap_ratio=lambda _cfg: 0.0,
        _maybe_warn_isi_overlap=lambda *_args, **_kwargs: None,
        calculate_dynamic_symbol_period=lambda _distance, _cfg: 1.0,
        _enforce_min_window=lambda _cfg, _ts: 1.0,
        calibrate_thresholds_cached=lambda _cfg, _seeds: {},
        _apply_thresholds_into_cfg=lambda _cfg, _thresholds: None,
        run_param_seed_combo=run_param,
        read_seed_cache=lambda *_args, **_kwargs: None,
        _compose_correlation_cache_tag=lambda tag, mode: f"{tag}-{mode}",
        _lod_config_hash=lambda _cfg, _target, _seeds: "phase-hash",
        _lod_state_load=lambda *_args, **_kwargs: {},
        _lod_state_save=lambda _mode, _dist, _ctrl, state, _tag: saved_states.append(state),
        _lod_state_path=lambda *_args, **_kwargs: tmp_path / "lod-state.json",
        _lod_debug_log=lambda _payload: None,
    )
    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find)
    monkeypatch.setattr(lod_search, "_qualify_fixed_lod_candidate", fake_qualify)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", legacy_validation)

    result = lod_search.process_distance_for_lod(
        backend,
        45.0,
        cfg,
        seeds=[1, 2],
        target_ser=0.05,
        args=SimpleNamespace(
            lod_max_nm=100_000,
            full_seeds=[1, 2],
            allow_ts_exceed=True,
        ),
    )

    assert result["lod_qualification_candidate_nm"] == 6400
    assert result["lod_qualification_lower_neighbor_nm"] == 6000
    assert result["lod_qualification_bootstrap_random_seed"] == 731
    assert result["lod_qualification_candidate_upper"] == pytest.approx(
        qualification.candidate_qualification_upper
    )
    assert result["lod_qualification_lower_upper"] == pytest.approx(
        qualification.lower_neighbor_qualification_upper
    )
    if qualification.qualified:
        assert result["lod_nm"] == 6400
        assert result["lod_found"] is True
        assert saved_states[-1]["lod_qualification"]["lod_qualification_qualified"] is True
    else:
        assert np.isnan(result["lod_nm"])
        assert result["lod_found"] is False
        assert result["skipped_reason"].startswith("lod_heldout_")
        assert saved_states == []
