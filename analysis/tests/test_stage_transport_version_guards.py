"""Tests for transport-model version isolation in stage caches and resume paths."""

from pathlib import Path

from analysis import core_analysis_backend as backend_module


def _source(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def test_stage02_lod_resume_fallbacks_use_transport_filtered_reads() -> None:
    source = _source("analysis/stages/stage02_lod_vs_distance.py")

    assert "stage_results.read_current_transport_csv(lod_csv_branch)" in source
    assert "stage_results.read_current_transport_csv(lod_csv)" in source
    assert "stage_results.read_current_transport_csv(lod_results_path)" in source


def test_stage04_anchor_and_isi_reads_use_transport_filtered_reads() -> None:
    source = _source("analysis/stages/stage04_guard_frontier.py")

    assert "stage_results.read_current_transport_csv(lod_anchor_path)" in source
    assert "stage_results.read_current_transport_csv(isi_results_path)" in source
    assert "filter_dataframe_by_correlation_mode(df_lod_all, context.corr_mode)" in source
    assert "filter_dataframe_by_correlation_mode(df_isi_merged, context.corr_mode)" in source


def test_stage09_and_stage12_resume_reads_use_transport_filtered_reads() -> None:
    stage09_anchors = _source("analysis/stages/stage09_ts_anchors.py")
    stage09_sweep = _source("analysis/stages/stage09_ts_sweep.py")
    stage09_suite = _source("analysis/stages/stage09_ts_suite.py")
    stage12 = _source("analysis/stages/stage12_hybrid_hds.py")

    assert "stage_results.read_current_transport_csv(data_path)" in stage09_anchors
    assert "stage_results.read_current_transport_csv(lod_path)" in stage09_anchors
    assert "stage_results.read_current_transport_csv(csv_path)" in stage09_sweep
    assert "stage_results.read_current_transport_csv(csv_path)" in stage09_suite
    assert "stage_results.read_current_transport_csv(path)" in stage09_suite
    assert "stage_results.atomic_write_csv(out_csv, merged, stage_ids=(9,))" in stage09_suite
    assert "stage_results.read_current_transport_csv(grid_csv)" in stage12


def test_stage04_guard_isi_grid_is_transport_version_scoped() -> None:
    source = _source("analysis/services/guard_isi.py")

    assert "transport_model_version" in source
    assert "TRANSPORT_MODEL_VERSION" in source
    assert "_filter_current_transport_rows(_robust_read_csv(branch_csv))" in source


def test_lod_resume_hash_ignores_search_hint_fields() -> None:
    source = _source("analysis/core_analysis_backend.py")

    assert "cfg_for_hash = deepcopy(cfg)" in source
    assert '"_warm_lod_guess"' in source
    assert '"_warm_bracket_min"' in source
    assert '"_warm_bracket_max"' in source
    assert '"_analytic_lod_bracket"' in source
    assert '"_sanitized_freeze_cache"' in source
    assert '"_sanitized_distance_freeze_cache"' in source
    assert '"cfg": _json_safe(cfg_for_hash)' in source


def test_stage12_uses_correlation_scoped_lod_cache_tags() -> None:
    source = _source("analysis/stages/stage12_hybrid_hds.py")

    assert "_compose_correlation_cache_tag" in source
    assert "backend._lod_state_load(context.mode, float(dist), use_ctrl_flag, lod_cache_tag)" in source
    assert "lod_cache_tag," in source


def test_hds_lod_cache_replay_requires_scoped_hash_matching_seed_cache(monkeypatch) -> None:
    cfg = {
        "pipeline": {
            "modulation": "Hybrid",
            "use_control_channel": True,
            "sequence_length": 100,
            "symbol_period_s": 1.0,
        },
        "detection": {"decision_window_s": 0.5},
    }
    payload = {
        "__lod_seed_cache_hash": "current",
        "symbol_period_s": 1.0,
        "decision_window_s": 0.5,
        "sequence_length": 100,
        "errors": 0,
        "subsymbol_errors": {"mosk": 0, "csk": 0},
        "n_mosk_correct": 100,
    }

    def unscoped_only(_mode, _sweep, _value, _seed, _use_ctrl, cache_tag=None):
        return dict(payload) if cache_tag == "d25um" else None

    monkeypatch.setattr(backend_module, "read_seed_cache", unscoped_only)

    replay = backend_module._replay_hds_from_lod_cache(
        25.0,
        cfg,
        [100],
        [1],
        "d25um__corr_empirical",
        expected_lod_seed_hash="current",
        correlation_mode="empirical",
    )

    assert replay is None

    def scoped_current(_mode, _sweep, _value, _seed, _use_ctrl, cache_tag=None):
        return dict(payload) if cache_tag == "d25um__corr_empirical" else None

    monkeypatch.setattr(backend_module, "read_seed_cache", scoped_current)

    replay = backend_module._replay_hds_from_lod_cache(
        25.0,
        cfg,
        [100],
        [1],
        "d25um__corr_empirical",
        expected_lod_seed_hash="current",
        correlation_mode="empirical",
    )

    assert replay is not None
    assert replay.iloc[0]["source"] == "lod_cache_replay"


def test_lod_validation_adjustment_is_clamped_to_ceiling() -> None:
    source = _source("analysis/services/lod_search.py")

    assert "next_nm > lod_ceiling" in source
    assert "next_nm = int(lod_ceiling)" in source
