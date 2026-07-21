"""Tests for Stage 02 correlation scoping, cache identity, and resume behavior."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis import core_analysis_backend as backend
from analysis import run_final_analysis as rfa


def _model_versions() -> dict[str, str]:
    return {
        "transport_model_version": backend.TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": backend.ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": backend.RNG_STREAM_SCHEMA_VERSION,
    }


def _cache_cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "Hybrid",
            "Nm_per_symbol": 1000.0,
            "distance_um": 45.0,
            "symbol_period_s": 1.0,
            "use_control_channel": True,
            "channel_profile": "tri",
        },
        "detection": {
            "decision_window_s": 1.0,
        },
        "neurotransmitters": {
            "DA": {
                "name": "DA",
                "k_on_M_s": 1.0e5,
                "k_off_s": 0.015,
                "q_eff_e": -0.35,
                "D_m2_s": 4.9e-10,
                "lambda": 1.6,
            },
            "SERO": {
                "name": "SERO",
                "k_on_M_s": 1.0e5,
                "k_off_s": 0.003,
                "q_eff_e": 0.35,
                "D_m2_s": 5.3e-10,
                "lambda": 1.6,
            },
        },
        "oect": {},
        "noise": {},
    }


def test_merge_branch_csv_prefers_fresh_branch_rows(tmp_path) -> None:
    canonical = tmp_path / "ser_snr_vs_distance_csk.csv"
    branch_ctrl = tmp_path / "ser_snr_vs_distance_csk__ctrl.csv"

    pd.DataFrame(
        [{"distance_um": 50.0, "use_ctrl": True, "ser": 0.2, "correlation_mode": "measured"}]
    ).to_csv(canonical, index=False)
    pd.DataFrame(
        [
            {
                "distance_um": 50.0,
                "use_ctrl": True,
                "ser": 0.1,
                "correlation_mode": "legacy",
                **_model_versions(),
            }
        ]
    ).to_csv(branch_ctrl, index=False)

    rfa._merge_branch_csv(canonical, [branch_ctrl], rfa._dedupe_distance_dataframe)

    merged = pd.read_csv(canonical)
    assert len(merged) == 1
    assert float(merged.loc[0, "ser"]) == pytest.approx(0.1)
    assert str(merged.loc[0, "correlation_mode"]) == "legacy"
    assert str(merged.loc[0, "transport_model_version"]) == backend.TRANSPORT_MODEL_VERSION


def test_load_completed_values_filters_by_correlation_mode(tmp_path) -> None:
    csv_path = tmp_path / "ser_snr_vs_distance_csk__ctrl.csv"
    pd.DataFrame(
        [
            {"distance_um": 50.0, "use_ctrl": True, "correlation_mode": "measured", **_model_versions()},
            {"distance_um": 100.0, "use_ctrl": True, "correlation_mode": "legacy", **_model_versions()},
            {"distance_um": 150.0, "use_ctrl": False, "correlation_mode": "legacy", **_model_versions()},
        ]
    ).to_csv(csv_path, index=False)

    legacy_done = rfa.load_completed_values(
        csv_path,
        "distance_um",
        use_ctrl=True,
        correlation_mode="legacy",
    )
    measured_done = rfa.load_completed_values(
        csv_path,
        "distance_um",
        use_ctrl=True,
        correlation_mode="measured",
    )

    assert legacy_done == {"100"}
    assert measured_done == {"50"}


def test_load_completed_values_requires_correlation_column_when_scoped(tmp_path) -> None:
    csv_path = tmp_path / "ser_snr_vs_distance_csk__ctrl.csv"
    pd.DataFrame([{"distance_um": 50.0, "use_ctrl": True}]).to_csv(csv_path, index=False)

    done = rfa.load_completed_values(
        csv_path,
        "distance_um",
        use_ctrl=True,
        correlation_mode="legacy",
    )

    assert done == set()


def test_load_completed_values_ignores_missing_transport_model_version(tmp_path) -> None:
    csv_path = tmp_path / "ser_snr_vs_distance_csk__ctrl.csv"
    pd.DataFrame([{"distance_um": 50.0, "use_ctrl": True, "correlation_mode": "legacy"}]).to_csv(csv_path, index=False)

    done = rfa.load_completed_values(
        csv_path,
        "distance_um",
        use_ctrl=True,
        correlation_mode="legacy",
    )

    assert done == set()


def test_transport_model_version_scopes_threshold_seed_and_lod_caches(monkeypatch, tmp_path) -> None:
    cfg = _cache_cfg()
    monkeypatch.setattr(backend, "project_root", tmp_path)

    key_before = backend.get_cache_key(cfg)
    lod_before = backend._lod_config_hash(cfg, 0.01, [1, 2])
    noise_before = backend._noise_fingerprint(
        "Hybrid",
        "",
        [1000.0],
        [45.0],
        [1, 2],
        8,
        cfg,
    )

    assert backend.TRANSPORT_MODEL_VERSION in backend._thresholds_filename(cfg).name
    assert f"transport_{backend.TRANSPORT_MODEL_VERSION}" in backend.seed_cache_path(
        "Hybrid", "ser_vs_nm", 1000, 1, True
    ).parts

    monkeypatch.setattr(backend, "TRANSPORT_MODEL_VERSION", "rectangular_test")
    monkeypatch.setattr(backend, "TRANSPORT_CACHE_SEGMENT", "transport_rectangular_test")

    assert backend.get_cache_key(cfg) != key_before
    assert backend._lod_config_hash(cfg, 0.01, [1, 2]) != lod_before
    assert backend._noise_fingerprint(
        "Hybrid",
        "",
        [1000.0],
        [45.0],
        [1, 2],
        8,
        cfg,
    ) != noise_before
    assert "rectangular_test" in backend._thresholds_filename(cfg).name
    assert "transport_rectangular_test" in backend.seed_cache_path("Hybrid", "ser_vs_nm", 1000, 1, True).parts


def test_compute_isi_memory_symbols_returns_runtime_history_length(monkeypatch) -> None:
    monkeypatch.setattr(backend, "tail_threshold_isi_memory_symbols", lambda *_args, **_kwargs: 5)

    history_symbols = backend.compute_isi_memory_symbols(_cache_cfg(), 45.0, 1.0, 0.6)

    assert history_symbols == 4


def test_dynamic_symbol_period_rejects_non_grid_minimum() -> None:
    cfg = _cache_cfg()
    cfg["sim"] = {"dt_s": 0.3}
    cfg["pipeline"]["min_symbol_period_s"] = 1.05

    with pytest.raises(ValueError, match="pipeline.min_symbol_period_s"):
        backend.calculate_dynamic_symbol_period(45.0, cfg)


def test_distance_anchor_cache_is_scoped_by_correlation_mode(tmp_path) -> None:
    with rfa._SHARED_NM_ANCHOR_LOCK:
        rfa._SHARED_NM_ANCHOR_CACHE.clear()

    cfg_measured = {"pipeline": {"Nm_per_symbol": 2000.0}, "_correlation_mode": "measured"}
    cfg_legacy = {"pipeline": {"Nm_per_symbol": 2000.0}, "_correlation_mode": "legacy"}
    df_measured = pd.DataFrame([{"lod_nm": 100.0, "use_ctrl": True}])
    df_legacy = pd.DataFrame([{"lod_nm": 250.0, "use_ctrl": True}])

    measured_anchor = rfa._select_distance_nm_anchor(
        cfg_measured,
        df_measured,
        "CSK",
        "",
        True,
        data_dir=tmp_path,
    )
    legacy_anchor = rfa._select_distance_nm_anchor(
        cfg_legacy,
        df_legacy,
        "CSK",
        "",
        True,
        data_dir=tmp_path,
    )

    assert measured_anchor == pytest.approx(100.0)
    assert legacy_anchor == pytest.approx(250.0)

    with rfa._SHARED_NM_ANCHOR_LOCK:
        rfa._SHARED_NM_ANCHOR_CACHE.clear()
