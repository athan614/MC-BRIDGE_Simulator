"""Tests for atomic stage-result persistence, metadata, and version filtering."""

import json
from pathlib import Path

import pandas as pd

from analysis.services import stage_results


def test_stage_csv_paths_include_ablation_branch_tokens() -> None:
    canonical, branch, other = stage_results.stage_csv_paths("ser", Path("results/data"), "CSK", "_demo", True)
    assert canonical.name == "ser_vs_nm_csk_demo.csv"
    assert branch.name == "ser_vs_nm_csk__ctrl_demo.csv"
    assert other.name == "ser_vs_nm_csk__noctrl_demo.csv"


def test_canonical_value_key_normalizes_numeric_strings() -> None:
    assert stage_results.canonical_value_key(1000) == stage_results.canonical_value_key(1000.0)


def test_filter_dataframe_by_correlation_mode_filters_rows() -> None:
    df = pd.DataFrame(
        [
            {"distance_um": 25, "correlation_mode": "measured"},
            {"distance_um": 30, "correlation_mode": "legacy"},
        ]
    )
    filtered = stage_results.filter_dataframe_by_correlation_mode(df, "measured")
    assert filtered["distance_um"].tolist() == [25]


def test_atomic_write_csv_persists_stage_metadata_to_csv_and_sidecar(tmp_path) -> None:
    csv_path = tmp_path / "ser_vs_nm_csk.csv"
    df = pd.DataFrame([{"pipeline.Nm_per_symbol": 100, "ser": 0.1, "mode": "CSK", "T_release_ms": 0.5}])

    stage_results.atomic_write_csv(csv_path, df)

    written = pd.read_csv(csv_path)
    payload = json.loads(csv_path.with_suffix(".csv.meta.json").read_text(encoding="utf-8"))

    assert written["stage_id"].tolist() == [1]
    assert written["transport_model_version"].tolist() == [stage_results.TRANSPORT_MODEL_VERSION]
    assert written["electrical_noise_model_version"].tolist() == [stage_results.ELECTRICAL_NOISE_MODEL_VERSION]
    assert written["rng_stream_schema_version"].tolist() == [stage_results.RNG_STREAM_SCHEMA_VERSION]
    assert payload["stage_id"] == 1
    assert payload["stage_ids"] == [1]
    assert payload["electrical_noise_model_version"] == stage_results.ELECTRICAL_NOISE_MODEL_VERSION
    assert payload["rng_stream_schema_version"] == stage_results.RNG_STREAM_SCHEMA_VERSION
    assert payload["medians"]["T_release_ms"] == 0.5


def test_atomic_write_csv_fills_missing_transport_versions_in_mixed_frame(tmp_path) -> None:
    csv_path = tmp_path / "snr_vs_ts_hybrid.csv"
    df = pd.DataFrame(
        [
            {"Ts_multiplier": 1.0, "transport_model_version": stage_results.TRANSPORT_MODEL_VERSION},
            {"Ts_multiplier": 2.0, "transport_model_version": pd.NA},
        ]
    )

    stage_results.atomic_write_csv(csv_path, df, stage_ids=(9,))

    written = pd.read_csv(csv_path)
    assert written["transport_model_version"].tolist() == [
        stage_results.TRANSPORT_MODEL_VERSION,
        stage_results.TRANSPORT_MODEL_VERSION,
    ]


def test_atomic_write_csv_overwrites_conflicting_single_stage_metadata(tmp_path) -> None:
    csv_path = tmp_path / "ser_vs_nm_csk.csv"
    df = pd.DataFrame(
        [{"pipeline.Nm_per_symbol": 100, "ser": 0.1, "mode": "CSK", "stage_id": 99, "stage_ids": "[99]"}]
    )

    stage_results.atomic_write_csv(csv_path, df)

    written = pd.read_csv(csv_path)
    payload = json.loads(csv_path.with_suffix(".csv.meta.json").read_text(encoding="utf-8"))

    assert written["stage_id"].tolist() == [1]
    assert written["stage_ids"].tolist() == ["[1]"]
    assert payload["stage_id"] == 1
    assert payload["stage_ids"] == [1]


def test_atomic_write_csv_overwrites_conflicting_multi_stage_metadata(tmp_path) -> None:
    csv_path = tmp_path / "combined.csv"
    df = pd.DataFrame([{"value": 1, "stage_id": 99, "stage_ids": "[99]"}])

    stage_results.atomic_write_csv(csv_path, df, stage_ids=(1, 2))

    written = pd.read_csv(csv_path)
    payload = json.loads(csv_path.with_suffix(".csv.meta.json").read_text(encoding="utf-8"))

    assert written["stage_ids"].tolist() == ["[1,2]"]
    assert written["stage_id"].isna().all()
    assert "stage_id" not in payload
    assert payload["stage_ids"] == [1, 2]


def test_flush_staged_rows_does_not_reenter_same_csv_lock(tmp_path, monkeypatch) -> None:
    csv_path = tmp_path / "lod_vs_distance_hybrid.csv"
    active_paths: set[Path] = set()
    original_lock = stage_results._with_file_lock

    def guarded_lock(path, fn, timeout_s=60.0):
        resolved = Path(path).resolve(strict=False)
        assert resolved not in active_paths
        active_paths.add(resolved)
        try:
            return original_lock(path, fn, timeout_s=timeout_s)
        finally:
            active_paths.remove(resolved)

    monkeypatch.setattr(stage_results, "_with_file_lock", guarded_lock)

    stage_results.append_row_atomic(
        csv_path,
        {"distance_um": 25, "lod_nm": 1000, "mode": "Hybrid"},
        ["distance_um", "lod_nm", "mode"],
    )
    stage_results.flush_staged_rows(csv_path)

    written = pd.read_csv(csv_path)
    assert written["stage_id"].tolist() == [2]
    assert written["transport_model_version"].tolist() == [stage_results.TRANSPORT_MODEL_VERSION]


def test_append_row_atomic_flushes_stage_metadata(tmp_path) -> None:
    csv_path = tmp_path / "lod_vs_distance_hybrid.csv"

    stage_results.append_row_atomic(
        csv_path,
        {"distance_um": 25, "lod_nm": 1000, "mode": "Hybrid"},
        ["distance_um", "lod_nm", "mode"],
    )
    stage_results.flush_staged_rows(csv_path)

    written = pd.read_csv(csv_path)
    payload = json.loads(csv_path.with_suffix(".csv.meta.json").read_text(encoding="utf-8"))

    assert written["stage_id"].tolist() == [2]
    assert written["transport_model_version"].tolist() == [stage_results.TRANSPORT_MODEL_VERSION]
    assert payload["stage_id"] == 2
    assert payload["stage_ids"] == [2]


def test_flush_staged_rows_normalizes_conflicting_shard_stage_metadata(tmp_path) -> None:
    csv_path = tmp_path / "lod_vs_distance_hybrid.csv"

    stage_results.append_row_atomic(
        csv_path,
        {"distance_um": 25, "lod_nm": 1000, "mode": "Hybrid", "stage_id": 99, "stage_ids": "[99]"},
        ["distance_um", "lod_nm", "mode", "stage_id", "stage_ids"],
    )
    stage_results.flush_staged_rows(csv_path)

    written = pd.read_csv(csv_path)
    payload = json.loads(csv_path.with_suffix(".csv.meta.json").read_text(encoding="utf-8"))

    assert written["stage_id"].tolist() == [2]
    assert written["stage_ids"].tolist() == ["[2]"]
    assert payload["stage_id"] == 2
    assert payload["stage_ids"] == [2]


def test_load_stage_csv_ignores_unversioned_transport_rows(tmp_path) -> None:
    csv_path = tmp_path / "lod_vs_distance_hybrid.csv"
    pd.DataFrame(
        [
            {"distance_um": 25, "lod_nm": 900, "mode": "Hybrid"},
            {
                "distance_um": 45,
                "lod_nm": 1000,
                "mode": "Hybrid",
                **stage_results.NUMERICAL_MODEL_VERSION_COLUMNS,
            },
        ]
    ).to_csv(csv_path, index=False)

    loaded = stage_results._load_stage_csv("lod", csv_path, stage_results.dedupe_lod_dataframe)

    assert loaded["distance_um"].tolist() == [45]


def test_read_current_transport_csv_ignores_unversioned_rows(tmp_path) -> None:
    csv_path = tmp_path / "snr_vs_ts_hybrid.csv"
    pd.DataFrame(
        [
            {"Ts_multiplier": 1.0, "ser": 0.5},
            {
                "Ts_multiplier": 2.0,
                "ser": 0.1,
                **stage_results.NUMERICAL_MODEL_VERSION_COLUMNS,
            },
        ]
    ).to_csv(csv_path, index=False)

    loaded = stage_results.read_current_transport_csv(csv_path)

    assert loaded["Ts_multiplier"].tolist() == [2.0]


def test_merge_branch_csv_filters_old_transport_rows(tmp_path) -> None:
    canonical = tmp_path / "ser_vs_nm_hybrid.csv"
    branch = tmp_path / "ser_vs_nm_hybrid__ctrl.csv"
    pd.DataFrame([{"pipeline_Nm_per_symbol": 1000, "use_ctrl": True, "ser": 0.5}]).to_csv(canonical, index=False)
    pd.DataFrame(
        [
            {
                "pipeline_Nm_per_symbol": 1000,
                "use_ctrl": True,
                "ser": 0.1,
                **stage_results.NUMERICAL_MODEL_VERSION_COLUMNS,
            }
        ]
    ).to_csv(branch, index=False)

    stage_results.merge_branch_csv(canonical, [branch], stage_results.dedupe_ser_dataframe)

    merged = pd.read_csv(canonical)
    assert merged["ser"].tolist() == [0.1]
    assert merged["transport_model_version"].tolist() == [stage_results.TRANSPORT_MODEL_VERSION]
