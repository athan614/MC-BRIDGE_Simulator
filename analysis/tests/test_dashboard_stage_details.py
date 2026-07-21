"""Tests for stage-detail lookup and artifact-to-stage inference."""

from analysis.dashboard.stage_details import infer_stage_id, stage_ids_from_metadata


def test_stage_ids_from_metadata_normalizes_scalar_sequence_and_string_fields() -> None:
    resolved = stage_ids_from_metadata(
        {"stage_id": "9"},
        {"stage_ids": [11, "8, 10"]},
        {"stage_id": "02A"},
    )

    assert resolved == (8, 9, 10, 11)


def test_infer_stage_id_ignores_weak_token_collisions() -> None:
    assert infer_stage_id("results/data/unclassified.csv") is None
    assert infer_stage_id("notes/dirty.txt") is None


def test_infer_stage_id_matches_boundary_aware_stage_outputs() -> None:
    assert infer_stage_id("results/data/snr_vs_ts_hybrid.csv") == 9
    assert infer_stage_id("results/data/stage09_parts/merged.csv") == 9
    assert infer_stage_id("results/figures/fig_hybrid_multidim_benchmarks.png") == 11
    assert infer_stage_id("results/figures/fig_input_output_gain.png") is None
