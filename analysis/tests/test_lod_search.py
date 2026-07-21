"""Tests for limit-of-detection search bounds, convergence, and cache behavior."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from analysis.services import lod_search


class _CancelFlag:
    def is_set(self) -> bool:
        return False


def test_process_distance_for_lod_preserves_requested_target_ser(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_max": 1_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }

    def fake_find_lod_for_ser(*args, **kwargs):
        return 100.0, 0.04, 1, {"total_s": 0.0, "seeds_simulated": 1, "iterations": 1}

    def fake_validate_lod_point(*args, **kwargs):
        return 0.04, 1.92, 1.8, 2.0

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
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", fake_validate_lod_point)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=1_000, full_seeds=[1], allow_ts_exceed=True),
    )

    assert result["lod_found"] is True
    assert result["ser_at_lod"] == 0.04
    assert result["lod_nm"] == 100.0


def test_process_distance_for_lod_validation_adjust_uses_actual_validation_stats(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 1000,
            "time_window_s": 0.5,
            "lod_nm_max": 1_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }

    def fake_find_lod_for_ser(*args, **kwargs):
        return 100.0, 0.2, 1, {"total_s": 0.0, "seeds_simulated": 1, "iterations": 1}

    def fake_validate_lod_point(_backend, cfg_validation, lod_nm, *_args, **_kwargs):
        cfg_validation["_last_lod_validation_errors"] = 3
        cfg_validation["_last_lod_validation_symbols"] = 300
        cfg_validation["_last_lod_validation_seeds"] = 3
        if int(lod_nm) == 100:
            return 0.2, 1.6, 1.5, 1.7
        return 0.01, 1.98, 1.9, 2.0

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
        run_single_instance=lambda cfg, seed, attach_isi_meta=False: {"ser": 0.01, "symbol_period_s": 1.0},
        run_param_seed_combo=lambda *args, **kwargs: {},
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: tmp_path / "lod_state.json",
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", fake_validate_lod_point)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=1_000, full_seeds=[1, 2, 3, 4], allow_ts_exceed=True),
    )

    adjust_entries = [entry for entry in result["lod_trace"] if entry.get("phase") == "validation_adjust"]
    assert adjust_entries
    assert adjust_entries[0]["n_seen"] == 300
    assert adjust_entries[0]["k_err"] == 3
    assert adjust_entries[0]["validation_seeds"] == 3


def test_process_distance_for_lod_clears_lod_when_full_validation_never_passes(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_max": 300,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }

    def fake_find_lod_for_ser(*args, **kwargs):
        return 100.0, 0.01, 1, {
            "total_s": 0.0,
            "seeds_simulated": 1,
            "iterations": 1,
            "config_hash": "hash-current",
        }

    def fake_validate_lod_point(_backend, cfg_validation, lod_nm, *_args, **_kwargs):
        cfg_validation["_last_lod_validation_errors"] = 20
        cfg_validation["_last_lod_validation_symbols"] = 100
        cfg_validation["_last_lod_validation_seeds"] = 1
        return 0.2, 1.6, 1.5, 1.7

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
        run_single_instance=lambda cfg, seed, attach_isi_meta=False: {"ser": 0.2, "symbol_period_s": 1.0},
        run_param_seed_combo=lambda cfg_test, *args, **kwargs: {
            "errors": 0,
            "sequence_length": int(cfg_test["pipeline"]["sequence_length"]),
            "symbol_period_s": 1.0,
        },
        read_seed_cache=lambda *args, **kwargs: None,
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_config_hash=lambda cfg, target, seeds: "hash-current",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: tmp_path / "lod_state.json",
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", fake_validate_lod_point)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=300, full_seeds=[1], allow_ts_exceed=True),
    )

    assert result["lod_found"] is False
    assert math.isnan(float(result["lod_nm"]))
    assert result["skipped_reason"] == "lod_validation_failed"
    assert math.isnan(float(result["data_rate_bps"]))
    assert any(entry["phase"] == "validation_failed" for entry in result["lod_trace"])


def test_find_lod_for_ser_checkpoints_include_config_hash() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 50,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    saved_states: list[dict] = []

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (50, 50),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda mode, dist, use_ctrl, state, cache_tag=None: saved_states.append(dict(state)),
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            nm_min,
            nm_max,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=lambda *args, **kwargs: {"errors": 0},
        run_sequence=lambda cfg: {"errors": 0},
    )

    lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1],
        target_ser=0.05,
        resume=False,
        cache_tag="d25um-measured",
        use_seed_cache=False,
    )

    assert len(saved_states) >= 2
    assert all(state["config_hash"] == "hash-current" for state in saved_states)
    assert all(state["done"] is False for state in saved_states)
    assert saved_states[-1]["tested"]["50"]["k_err"] == 0
    assert saved_states[-1]["tested"]["50"]["n_seen"] > 0


def test_find_lod_for_ser_resume_uses_saved_bounds_without_tested_tallies() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 100,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    tested_nm: list[int] = []

    def fake_run_param_seed_combo(cfg_test, *args, **kwargs):
        tested_nm.append(int(cfg_test["pipeline"]["Nm_per_symbol"]))
        return {"errors": 0}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (50, 100),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: {
            "config_hash": "hash-current",
            "nm_min": 80,
            "nm_max": 90,
            "th_cache": {},
        },
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            nm_min,
            nm_max,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=fake_run_param_seed_combo,
        run_sequence=lambda cfg: {"errors": 0},
    )

    lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1],
        target_ser=0.05,
        resume=True,
        cache_tag="d25um-measured",
        use_seed_cache=False,
    )

    assert tested_nm[0] == 85


def test_find_lod_for_ser_resume_ignores_done_state_above_ceiling() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 100,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    tested_nm: list[int] = []

    def fake_run_param_seed_combo(cfg_test, *args, **kwargs):
        tested_nm.append(int(cfg_test["pipeline"]["Nm_per_symbol"]))
        return {"errors": 0, "sequence_length": int(cfg_test["pipeline"]["sequence_length"])}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (50, 100),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: {
            "config_hash": "hash-current",
            "done": True,
            "nm_min": 200,
            "nm_max": 200,
            "th_cache": {},
        },
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            50,
            100,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=fake_run_param_seed_combo,
        run_sequence=lambda cfg: {"errors": 0, "sequence_length": cfg["pipeline"]["sequence_length"]},
    )

    lod_nm, _ser, _progress, _metrics = lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1],
        target_ser=0.05,
        resume=True,
        cache_tag="d25um-measured",
        use_seed_cache=False,
    )

    assert tested_nm
    assert int(lod_nm) <= 100


def test_find_lod_for_ser_resume_does_not_double_count_checkpoint_without_seed_cache() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 100,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }

    def fake_run_param_seed_combo(cfg_test, *args, **kwargs):
        return {"errors": 0, "sequence_length": int(cfg_test["pipeline"]["sequence_length"])}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (50, 100),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (False, False),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: {
            "config_hash": "hash-current",
            "nm_min": 50,
            "nm_max": 100,
            "tested": {"75": {"k_err": 0, "n_seen": 100}},
            "th_cache": {},
        },
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            50,
            100,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=fake_run_param_seed_combo,
        run_sequence=lambda cfg: {"errors": 0, "sequence_length": cfg["pipeline"]["sequence_length"]},
    )

    lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1, 2, 3, 4],
        target_ser=0.05,
        resume=True,
        cache_tag="d25um-measured",
        use_seed_cache=True,
    )

    binary_entries = [
        entry
        for entry in cfg["_lod_eval_trace"]
        if entry.get("phase") == "binary_search" and entry.get("nm") == 75
    ]
    assert binary_entries
    assert binary_entries[0]["seeds_completed"] == 4
    assert binary_entries[0]["n_seen"] == binary_entries[0]["sequence_length"] * 4


def test_find_lod_for_ser_expands_exhausted_local_bracket_below_ceiling() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 65.0,
            "modulation": "MoSK",
            "use_control_channel": False,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 300,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    tested_nm: list[int] = []

    def fake_run_param_seed_combo(cfg_test, *args, **kwargs):
        nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
        tested_nm.append(nm)
        seq_len = int(cfg_test["pipeline"]["sequence_length"])
        errors = 0 if nm >= 180 else max(1, int(math.ceil(seq_len * 0.2)))
        return {"errors": errors, "sequence_length": seq_len}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (0, 0),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (
            n_seen > 0 and (k_err + (total_planned - n_seen)) / total_planned < target_ser,
            n_seen > 0 and k_err / total_planned > target_ser,
        ),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            50,
            100,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=fake_run_param_seed_combo,
        run_sequence=lambda cfg: {"errors": 0, "sequence_length": cfg["pipeline"]["sequence_length"]},
    )

    lod_nm, ser, _, metrics = lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1],
        target_ser=0.1,
        resume=False,
        cache_tag="d65um-measured",
        use_seed_cache=False,
    )

    assert math.isfinite(float(lod_nm))
    assert 100 < float(lod_nm) <= 300
    assert ser <= 0.1
    assert metrics["skip_reason"] is None
    assert any(entry["phase"] == "recovery_expand" for entry in cfg["_lod_eval_trace"])
    assert max(tested_nm) > 100


def test_find_lod_for_ser_confirms_recovery_candidate_with_full_sequence() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 65.0,
            "modulation": "MoSK",
            "use_control_channel": False,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 300,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    calls: list[tuple[int, int]] = []

    def fake_run_param_seed_combo(cfg_test, *args, **kwargs):
        nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
        seq_len = int(cfg_test["pipeline"]["sequence_length"])
        calls.append((nm, seq_len))
        if nm == 160 and seq_len < 100:
            errors = 0
        elif nm >= 256:
            errors = 0
        else:
            errors = max(1, int(math.ceil(seq_len * 0.2)))
        return {"errors": errors, "sequence_length": seq_len}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (0, 0),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (
            n_seen > 0 and (k_err + (total_planned - n_seen)) / total_planned < target_ser,
            n_seen > 0 and k_err / total_planned > target_ser,
        ),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            50,
            100,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=fake_run_param_seed_combo,
        run_sequence=lambda cfg: {"errors": 0, "sequence_length": cfg["pipeline"]["sequence_length"]},
    )

    lod_nm, ser, _, metrics = lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1],
        target_ser=0.1,
        resume=False,
        cache_tag="d65um-measured",
        use_seed_cache=False,
    )

    assert float(lod_nm) == 256.0
    assert ser <= 0.1
    assert metrics["skip_reason"] is None
    assert (160, 50) in calls
    assert (160, 100) in calls
    assert any(
        entry["phase"] == "recovery_confirm" and entry["nm"] == 160 and entry["ser"] > 0.1
        for entry in cfg["_lod_eval_trace"]
    )


def test_find_lod_for_ser_rechecks_ceiling_at_full_length_after_short_recovery_failure() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 65.0,
            "modulation": "MoSK",
            "use_control_channel": False,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 300,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    calls: list[tuple[int, int]] = []

    def fake_run_param_seed_combo(cfg_test, *args, **kwargs):
        nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
        seq_len = int(cfg_test["pipeline"]["sequence_length"])
        calls.append((nm, seq_len))
        errors = 0 if nm >= 300 and seq_len >= 100 else max(1, int(math.ceil(seq_len * 0.2)))
        return {"errors": errors, "sequence_length": seq_len}

    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        CANCEL=_CancelFlag(),
        _analytic_lod_bracket=lambda cfg, seeds, target_ser: (0, 0),
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        _deterministic_screen=lambda k_err, n_seen, total_planned, target_ser: (
            n_seen > 0 and (k_err + (total_planned - n_seen)) / total_planned < target_ser,
            n_seen > 0 and k_err / total_planned > target_ser,
        ),
        _enforce_min_window=lambda cfg, ts: cfg["pipeline"].get("time_window_s", 0.5),
        _hoeffding_bounds=lambda k_err, n_seen, delta: (0.0, 1.0),
        _lod_config_hash=lambda cfg, target_ser, seeds: "hash-current",
        _lod_debug_log=lambda payload: None,
        _lod_state_load=lambda *args, **kwargs: None,
        _lod_state_save=lambda *args, **kwargs: None,
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            50,
            100,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda *args, **kwargs: None,
        run_param_seed_combo=fake_run_param_seed_combo,
        run_sequence=lambda cfg: {"errors": 0, "sequence_length": cfg["pipeline"]["sequence_length"]},
    )

    lod_nm, ser, _, metrics = lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1],
        target_ser=0.1,
        resume=False,
        cache_tag="d65um-measured",
        use_seed_cache=False,
    )

    assert float(lod_nm) == 300.0
    assert ser <= 0.1
    assert metrics["skip_reason"] is None
    assert (300, 50) in calls
    assert (300, 100) in calls
    assert any(entry["phase"] == "ceiling_probe" and entry["nm"] == 300 for entry in cfg["_lod_eval_trace"])


def test_find_lod_for_ser_cached_results_use_actual_sequence_lengths() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "use_control_channel": False,
            "sequence_length": 50,
            "time_window_s": 0.5,
            "lod_nm_min": 50,
            "lod_nm_max": 50,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    saved_states: list[dict] = []
    cache_by_seed = {
        1: {"errors": 1, "sequence_length": 50, "__lod_seed_cache_hash": "hash-current"},
        2: {"errors": 2, "sequence_length": 80, "__lod_seed_cache_hash": "hash-current"},
    }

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
        _lod_state_save=lambda mode, dist, use_ctrl, state, cache_tag=None: saved_states.append(dict(state)),
        _sanitize_thresholds_for_resume=lambda payload: payload,
        _validate_and_fix_bracket=lambda cfg, nm_min, nm_max, nm_ceiling, target_ser, seeds, cache_tag=None: (
            nm_min,
            nm_max,
            None,
        ),
        _wilson_interval=lambda k_err, n_seen, z: (0.0, 1.0),
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        calibrate_thresholds=lambda *args, **kwargs: {},
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        read_seed_cache=lambda mode, sweep, value, seed, use_ctrl, cache_tag=None: cache_by_seed.get(seed),
        run_param_seed_combo=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache should be used")),
        run_sequence=lambda cfg: {"errors": 0, "sequence_length": cfg["pipeline"]["sequence_length"]},
    )

    lod_search.find_lod_for_ser(
        backend,
        cfg,
        seeds=[1, 2],
        target_ser=0.05,
        resume=False,
        cache_tag="d25um-measured",
        use_seed_cache=True,
    )

    assert saved_states
    assert saved_states[-1]["tested"]["50"]["k_err"] == 3
    assert saved_states[-1]["tested"]["50"]["n_seen"] == 130


def test_process_distance_for_lod_preserves_ceiling_exhausted_marker(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 65.0,
            "modulation": "MoSK",
            "use_control_channel": False,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_max": 300,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    state_path = tmp_path / "lod_state.json"
    state_path.write_text('{"skip_reason":"nm_ceiling_exhausted"}', encoding="utf-8")

    def fake_find_lod_for_ser(*args, **kwargs):
        return (
            float("nan"),
            float("nan"),
            1,
            {
                "total_s": 0.0,
                "seeds_simulated": 1,
                "iterations": 1,
                "skip_reason": "nm_ceiling_exhausted",
                "config_hash": "hash-current",
            },
        )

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
        run_single_instance=lambda cfg, seed, attach_isi_meta=False: {"ser": 0.2, "symbol_period_s": 1.0},
        run_param_seed_combo=lambda *args, **kwargs: {},
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: state_path,
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)

    result = lod_search.process_distance_for_lod(
        backend,
        65.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=300, full_seeds=[1], allow_ts_exceed=True),
    )

    assert result["lod_found"] is False
    assert result["skipped_reason"] == "nm_ceiling_exhausted"
    assert state_path.exists()


def test_final_validation_early_success_uses_actual_sequence_lengths() -> None:
    source = lod_search.find_lod_for_ser.__code__.co_consts
    joined_source_literals = "\n".join(str(item) for item in source if isinstance(item, str))

    assert "Early validation success" in joined_source_literals
    assert "interim_symbols = len(results2) * cfg_final['pipeline']['sequence_length']" not in Path(
        lod_search.__file__
    ).read_text(encoding="utf-8")
    assert "sum(_result_sequence_length(r, validation_seq_len) for r in results2)" in Path(
        lod_search.__file__
    ).read_text(encoding="utf-8")


def test_find_lod_for_ser_has_last_chance_ceiling_probe_before_nan() -> None:
    source = Path(lod_search.__file__).read_text(encoding="utf-8")

    assert '"ceiling_probe"' in source
    assert '"ceiling_refine"' in source
    assert "probing configured ceiling Nm={nm_ceiling}" in source


def test_process_distance_for_lod_marks_done_in_active_cache_tag_with_config_hash(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_max": 1_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    load_calls: list[tuple] = []
    save_calls: list[tuple] = []

    def fake_find_lod_for_ser(*args, **kwargs):
        return 100.0, 0.04, 1, {
            "total_s": 0.0,
            "seeds_simulated": 1,
            "iterations": 1,
            "config_hash": "hash-current",
        }

    def fake_validate_lod_point(*args, **kwargs):
        return 0.04, 1.92, 1.8, 2.0

    def fake_lod_state_load(mode, dist, use_ctrl, cache_tag=None):
        load_calls.append((mode, dist, use_ctrl, cache_tag))
        return {"config_hash": "hash-current", "th_cache": {"100": {}}}

    def fake_lod_state_save(mode, dist, use_ctrl, state, cache_tag=None):
        save_calls.append((mode, dist, use_ctrl, dict(state), cache_tag))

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
        _lod_state_load=fake_lod_state_load,
        _lod_state_save=fake_lod_state_save,
        _lod_state_path=lambda *args, **kwargs: tmp_path / "lod_state.json",
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", fake_validate_lod_point)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=1_000, full_seeds=[1], allow_ts_exceed=True),
    )

    assert result["lod_found"] is True
    assert load_calls[-1] == ("Hybrid", 25.0, True, "d25um-measured")
    assert save_calls
    mode, dist, use_ctrl, saved_state, cache_tag = save_calls[-1]
    assert (mode, dist, use_ctrl, cache_tag) == ("Hybrid", 25.0, True, "d25um-measured")
    assert saved_state["done"] is True
    assert saved_state["nm_min"] == 100
    assert saved_state["nm_max"] == 100
    assert saved_state["config_hash"] == "hash-current"


def test_process_distance_for_lod_does_not_mark_done_when_validation_fails(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_max": 1_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    state_path = tmp_path / "tagged_state.json"
    state_path.write_text("{}", encoding="utf-8")
    save_calls: list[tuple] = []
    path_calls: list[tuple] = []

    def fake_find_lod_for_ser(*args, **kwargs):
        return 100.0, 0.04, 1, {
            "total_s": 0.0,
            "seeds_simulated": 1,
            "iterations": 1,
            "config_hash": "hash-current",
        }

    def fake_validate_lod_point(*args, **kwargs):
        return 0.20, 1.92, 1.8, 2.0

    def fake_lod_state_path(mode, dist, use_ctrl, cache_tag=None):
        path_calls.append((mode, dist, use_ctrl, cache_tag))
        return state_path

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
        run_single_instance=lambda cfg, seed, attach_isi_meta=False: {"ser": 0.20, "symbol_period_s": 1.0},
        run_param_seed_combo=lambda *args, **kwargs: {},
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: save_calls.append(args),
        _lod_state_path=fake_lod_state_path,
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", fake_validate_lod_point)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=1_000, full_seeds=[1], allow_ts_exceed=True),
    )

    assert result["lod_found"] is False
    assert result["ser_at_lod"] == 0.20
    assert save_calls == []
    assert path_calls[-1] == ("Hybrid", 25.0, True, "d25um-measured")
    assert not state_path.exists()


def test_process_distance_for_lod_preserves_partial_state_on_cancelled_search(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 10,
            "time_window_s": 0.5,
            "lod_nm_max": 1_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    state_path = tmp_path / "tagged_state.json"
    state_path.write_text('{"tested":{"75":{"k_err":1,"n_seen":100}}}', encoding="utf-8")

    def fake_find_lod_for_ser(*args, **kwargs):
        return float("nan"), 1.0, 2, {
            "total_s": 0.0,
            "seeds_simulated": 1,
            "iterations": 1,
            "skip_reason": "cancelled",
            "config_hash": "hash-current",
        }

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
        run_single_instance=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("not used")),
        run_param_seed_combo=lambda *args, **kwargs: {},
        read_seed_cache=lambda *args, **kwargs: None,
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_config_hash=lambda cfg, target, seeds: "hash-current",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: state_path,
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=1_000, full_seeds=[1], allow_ts_exceed=True),
    )

    assert result["lod_found"] is False
    assert result["skipped_reason"] == "cancelled"
    assert result["lod_config_hash"] == "hash-current"
    assert state_path.exists()
    assert '"75"' in state_path.read_text(encoding="utf-8")


def test_validate_lod_point_with_full_seeds_uses_lod_full_validation_cache() -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "Nm_per_symbol": 100,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    read_calls: list[tuple] = []

    class Progress:
        def __init__(self) -> None:
            self.count = 0

        def put_nowait(self, amount: int) -> None:
            self.count += int(amount)

    cache_by_seed = {
        1: {
            "__lod_seed_cache_hash": "hash-validation",
            "errors": 1,
            "sequence_length": 100,
            "ser": 0.01,
            "symbol_period_s": 1.0,
        },
        2: {
            "__lod_seed_cache_hash": "hash-validation",
            "errors": 3,
            "sequence_length": 150,
            "ser": 0.02,
            "symbol_period_s": 1.0,
        },
    }

    def read_seed_cache(mode, sweep, value, seed, use_ctrl, cache_tag=None):
        read_calls.append((mode, sweep, value, seed, use_ctrl, cache_tag))
        return cache_by_seed.get(seed)

    backend = SimpleNamespace(
        _get_distance_freeze_payload=lambda cfg, dist, keep_window=False: None,
        _get_correlation_mode=lambda cfg: "measured",
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _enforce_min_window=lambda cfg, ts: 0.5,
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        read_seed_cache=read_seed_cache,
        run_param_seed_combo=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache should be used")),
        _lod_config_hash=lambda cfg, target, seeds: "hash-validation",
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
    )
    progress = Progress()

    ser, rate, ci_low, ci_high = lod_search.validate_lod_point_with_full_seeds(
        backend,
        cfg,
        100,
        [1, 2],
        target_ser=0.05,
        progress_cb=progress,
    )

    assert math.isclose(ser, 4 / 250)
    assert math.isclose(rate, 1.968)
    assert ci_low <= rate <= ci_high
    assert cfg["_last_lod_validation_errors"] == 4
    assert cfg["_last_lod_validation_symbols"] == 250
    assert cfg["_last_lod_validation_seeds"] == 2
    assert progress.count == 2
    assert [call[1] for call in read_calls] == ["lod_full_validation", "lod_full_validation"]
    assert all(call[5] == "d25um__lod_full_validation-measured" for call in read_calls)


def test_process_distance_for_lod_uses_data_rate_and_sigma_seed_caches(monkeypatch, tmp_path) -> None:
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_max": 1_000,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    read_calls: list[tuple] = []

    def fake_find_lod_for_ser(*args, **kwargs):
        return 100.0, 0.01, 0, {
            "total_s": 0.0,
            "seeds_simulated": 0,
            "iterations": 1,
            "config_hash": "search-hash",
        }

    def fake_validate_lod_point(_backend, cfg_validation, *_args, **_kwargs):
        cfg_validation["_last_lod_validation_errors"] = 1
        cfg_validation["_last_lod_validation_symbols"] = 100
        cfg_validation["_last_lod_validation_seeds"] = 0
        return 0.01, 1.98, 1.98, 1.98

    def fake_lod_hash(cfg_hash, target, seeds):
        phase = cfg_hash.get("_resume_phase")
        return f"hash-{phase}" if phase else "search-hash"

    def fake_read_seed_cache(mode, sweep, value, seed, use_ctrl, cache_tag=None):
        read_calls.append((mode, sweep, value, seed, use_ctrl, cache_tag))
        if sweep == "lod_data_rate":
            return {
                "__lod_seed_cache_hash": "hash-lod_data_rate",
                "errors": 1,
                "sequence_length": 100,
                "ser": 0.01,
                "symbol_period_s": 1.0,
            }
        if sweep == "lod_sigma":
            base = 2.0e-12 if int(seed) == 1 else 4.0e-12
            rho_base = 0.2 if int(seed) == 1 else 0.4
            return {
                "__lod_seed_cache_hash": "hash-lod_sigma",
                "errors": 0,
                "sequence_length": 100,
                "ser": 0.0,
                "symbol_period_s": 1.0,
                "noise_sigma_I_diff_measured": base,
                "noise_sigma_thermal_measured": base / 2.0,
                "noise_sigma_flicker_measured": base / 4.0,
                "noise_sigma_drift_measured": base / 8.0,
                "noise_thermal_fraction_measured": 0.5,
                "rho_pre_cfg": 0.9,
                "rho_post_cfg": 0.5,
                "rho_pre_ctrl": 0.9,
                "rho_post_ctrl": rho_base,
                "rho_signal_ctrl": 0.6 + rho_base,
                "rho_signal_ctrl_used": 0.6 + rho_base,
                "rho_signal_ctrl_measured": 0.55 + rho_base,
                "rho_between_channels_after_ctrl_used": 0.5,
                "rho_between_channels_after_ctrl_measured": rho_base,
                "rho_cc_used": rho_base,
                "rho_cc_measured": rho_base + 0.02,
                "rho_cc": rho_base,
                "rho_cc_floor": 0.2,
                "rho_cc_reason": "ctrl_on_post",
                "rho_signal_ctrl_source": "measured",
                "rho_between_channels_after_ctrl_source": "configured_fallback",
                "rho_signal_ctrl_fallback_reason": "",
                "rho_between_channels_after_ctrl_fallback_reason": "measured_below_floor",
                "rho_signal_ctrl_fallback_applied": False,
                "rho_between_channels_after_ctrl_fallback_applied": int(seed) == 2,
            }
        return None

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
        run_single_instance=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("not used")),
        run_param_seed_combo=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache should be used")),
        read_seed_cache=fake_read_seed_cache,
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_config_hash=fake_lod_hash,
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: tmp_path / "lod_state.json",
        _lod_debug_log=lambda payload: None,
    )

    monkeypatch.setattr(lod_search, "find_lod_for_ser", fake_find_lod_for_ser)
    monkeypatch.setattr(lod_search, "validate_lod_point_with_full_seeds", fake_validate_lod_point)

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1, 2],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=1_000, full_seeds=[1, 2], allow_ts_exceed=True),
    )

    sweeps = [call[1] for call in read_calls]
    assert sweeps.count("lod_data_rate") == 2
    assert sweeps.count("lod_sigma") == 2
    assert result["lod_found"] is True
    assert result["lod_config_hash"] == "search-hash"
    assert math.isclose(result["noise_sigma_I_diff_measured"], 3.0e-12)
    assert result["noise_sigma_I_diff_is_measured"] is True
    assert math.isclose(result["rho_signal_ctrl_used"], 0.9)
    assert math.isclose(result["rho_signal_ctrl_measured"], 0.85)
    assert math.isclose(result["rho_between_channels_after_ctrl_used"], 0.5)
    assert math.isclose(result["rho_between_channels_after_ctrl_measured"], 0.3)
    assert math.isclose(result["rho_cc_used"], 0.3)
    assert math.isclose(result["rho_cc_measured"], 0.32)
    assert math.isclose(result["rho_cc"], 0.3)
    assert result["rho_cc_reason"] == "ctrl_on_post"
    assert result["rho_signal_ctrl_source"] == "measured"
    assert result["rho_between_channels_after_ctrl_source"] == "configured_fallback"
    assert result["rho_between_channels_after_ctrl_fallback_applied"] is True


def test_process_distance_for_lod_early_ts_skip_uses_full_audit_schema(tmp_path) -> None:
    cfg = {
        "max_symbol_duration_s": 0.5,
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "time_window_s": 0.5,
            "lod_nm_max": 300,
        },
        "sim": {"dt_s": 0.1},
        "detection": {},
    }
    backend = SimpleNamespace(
        LOD_DEBUG_ENABLED=False,
        _get_correlation_mode=lambda cfg: "measured",
        _get_distance_freeze_payload=lambda cfg, dist, keep_window=False: None,
        estimate_isi_overlap_ratio=lambda cfg: 0.0,
        _maybe_warn_isi_overlap=lambda *args, **kwargs: None,
        calculate_dynamic_symbol_period=lambda dist, cfg: 1.0,
        _enforce_min_window=lambda cfg, ts: ts,
        calibrate_thresholds_cached=lambda cfg, seeds: {},
        _apply_thresholds_into_cfg=lambda cfg, thresholds: None,
        run_param_seed_combo=lambda *args, **kwargs: {},
        read_seed_cache=lambda *args, **kwargs: None,
        _compose_correlation_cache_tag=lambda prefix, corr_mode: f"{prefix}-{corr_mode}",
        _lod_config_hash=lambda cfg, target, seeds: "hash-current",
        _lod_state_load=lambda *args, **kwargs: {},
        _lod_state_save=lambda *args, **kwargs: None,
        _lod_state_path=lambda *args, **kwargs: tmp_path / "lod_state.json",
        _lod_debug_log=lambda payload: None,
    )

    result = lod_search.process_distance_for_lod(
        backend,
        25.0,
        cfg,
        seeds=[1],
        target_ser=0.05,
        args=SimpleNamespace(lod_max_nm=300, full_seeds=[1], allow_ts_exceed=False, ts_warn_only=False),
    )

    assert result["lod_found"] is False
    assert result["lod_nm_ceiling"] == 300
    assert result["lod_time_total_s"] == 0.0
    assert result["noise_sigma_I_diff_is_measured"] is False
    assert "rho_signal_ctrl_used" in result
    assert "rho_between_channels_after_ctrl_used" in result
    assert result["rho_signal_ctrl_source"] == ""
    assert result["rho_between_channels_after_ctrl_source"] == ""
    assert result["rho_signal_ctrl_fallback_applied"] is False
    assert result["rho_between_channels_after_ctrl_fallback_applied"] is False
    assert result["skipped_reason"] == "Ts_explosion_1.0s"
