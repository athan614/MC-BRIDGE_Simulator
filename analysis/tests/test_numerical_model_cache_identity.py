"""Regression tests for corrected-engine cache and resume isolation."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd

from analysis import core_analysis_backend as backend
from analysis.services import stage_results, sweeps


def _cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "Hybrid",
            "Nm_per_symbol": 250_000,
            "distance_um": 45.0,
            "symbol_period_s": 20.0,
            "use_control_channel": True,
            "ctrl_reference_gain": 1.0,
        },
        "transport": {
            "observer_model": "square_area_average",
            "gate_side_um": 200.0,
            "quadrature_order": 24,
        },
        "noise": {
            "model": "continuous_sequence",
            "sample_rate_Hz": 128.0,
            "low_frequency_cutoff_Hz": 1.0e-3,
            "correlation_matrices": {
                "thermal": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "flicker": [[1.0, 0.9, 0.9], [0.9, 1.0, 0.9], [0.9, 0.9, 1.0]],
                "drift": [[1.0, 0.9, 0.9], [0.9, 1.0, 0.9], [0.9, 0.9, 1.0]],
            },
        },
        "oect": {"gm_S": 1.0e-3, "C_tot_F": 1.0e-9, "I_dc_A": 1.0e-6},
        "sim": {"dt_s": 0.25, "temperature_K": 298.15},
    }


def test_lod_hash_tracks_engine_noise_observer_and_ctrl_identity(monkeypatch) -> None:
    cfg = _cfg()
    baseline = backend._lod_config_hash(cfg, 0.01, [1, 2])

    variants = []
    observer_variant = deepcopy(cfg)
    observer_variant["transport"]["observer_model"] = "point"
    variants.append(observer_variant)
    sample_rate_variant = deepcopy(cfg)
    sample_rate_variant["noise"]["sample_rate_Hz"] = 256.0
    variants.append(sample_rate_variant)
    ctrl_variant = deepcopy(cfg)
    ctrl_variant["pipeline"]["ctrl_reference_gain"] = 0.85
    variants.append(ctrl_variant)

    assert all(backend._lod_config_hash(item, 0.01, [1, 2]) != baseline for item in variants)

    monkeypatch.setattr(backend, "ELECTRICAL_NOISE_MODEL_VERSION", "continuous_sequence_test_v2")
    assert backend._lod_config_hash(cfg, 0.01, [1, 2]) != baseline


def test_sweep_resume_hash_tracks_model_versions_and_configuration(monkeypatch) -> None:
    cfg = _cfg()
    baseline = sweeps._sweep_resume_hash(
        backend,
        cfg,
        "pipeline.Nm_per_symbol",
        250_000,
        [1, 2],
        "corr_fixed",
    )

    observer_variant = deepcopy(cfg)
    observer_variant["transport"]["quadrature_order"] = 32
    assert sweeps._sweep_resume_hash(
        backend,
        observer_variant,
        "pipeline.Nm_per_symbol",
        250_000,
        [1, 2],
        "corr_fixed",
    ) != baseline

    monkeypatch.setattr(backend, "RNG_STREAM_SCHEMA_VERSION", "seedsequence_test_v2")
    assert sweeps._sweep_resume_hash(
        backend,
        cfg,
        "pipeline.Nm_per_symbol",
        250_000,
        [1, 2],
        "corr_fixed",
    ) != baseline


def test_noise_summary_fingerprint_tracks_continuous_model_and_covariance(monkeypatch) -> None:
    cfg = _cfg()
    baseline = backend._noise_fingerprint(
        "Hybrid", "", [250_000], [45.0], [1, 2], 64, cfg
    )

    covariance_variant = deepcopy(cfg)
    covariance_variant["noise"]["correlation_matrices"]["flicker"][0][2] = 0.7
    covariance_variant["noise"]["correlation_matrices"]["flicker"][2][0] = 0.7
    assert backend._noise_fingerprint(
        "Hybrid", "", [250_000], [45.0], [1, 2], 64, covariance_variant
    ) != baseline

    oect_variant = deepcopy(cfg)
    oect_variant["oect"]["gm_S"] = 2.0e-3
    assert backend._noise_fingerprint(
        "Hybrid", "", [250_000], [45.0], [1, 2], 64, oect_variant
    ) != baseline

    monkeypatch.setattr(backend, "ELECTRICAL_NOISE_MODEL_VERSION", "continuous_sequence_test_v2")
    assert backend._noise_fingerprint(
        "Hybrid", "", [250_000], [45.0], [1, 2], 64, cfg
    ) != baseline


def test_seed_cache_reuses_current_payload_and_quarantines_stale_model(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(backend, "project_root", tmp_path)
    backend.write_seed_cache("Hybrid", "ser_vs_nm", 250_000, 7, {"ser": 0.1}, True, "identity")

    current = backend.read_seed_cache("Hybrid", "ser_vs_nm", 250_000, 7, True, "identity")
    assert current is not None
    assert current["ser"] == 0.1
    assert current["__electrical_noise_model_version"] == backend.ELECTRICAL_NOISE_MODEL_VERSION
    assert current["__rng_stream_schema_version"] == backend.RNG_STREAM_SCHEMA_VERSION

    quarantined: list[tuple[str, str]] = []

    def _quarantine(path, reason, exc=None):
        quarantined.append((str(path), reason))
        path.unlink(missing_ok=True)

    monkeypatch.setattr(backend, "_quarantine_runtime_artifact", _quarantine)
    monkeypatch.setattr(backend, "ELECTRICAL_NOISE_MODEL_VERSION", "continuous_sequence_test_v2")

    assert backend.read_seed_cache("Hybrid", "ser_vs_nm", 250_000, 7, True, "identity") is None
    assert quarantined and quarantined[0][1] == "stale_seed_cache_numerical_model"


def test_stage_results_require_complete_current_model_identity(tmp_path) -> None:
    current = {"value": 1, **stage_results.NUMERICAL_MODEL_VERSION_COLUMNS}
    stale_noise = dict(current, value=2, electrical_noise_model_version="per_symbol_legacy")
    missing_rng = {key: value for key, value in dict(current, value=3).items() if key != "rng_stream_schema_version"}

    filtered = stage_results.filter_dataframe_by_transport_model(
        pd.DataFrame([current, stale_noise, missing_rng])
    )
    assert filtered["value"].tolist() == [1]

    csv_path = tmp_path / "ser_vs_nm_hybrid.csv"
    stage_results.atomic_write_csv(csv_path, pd.DataFrame([{"value": 4}]), stage_ids=(1,))
    written = pd.read_csv(csv_path)
    for column, expected in stage_results.NUMERICAL_MODEL_VERSION_COLUMNS.items():
        assert written.loc[0, column] == expected
