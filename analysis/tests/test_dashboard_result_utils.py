"""Tests for dashboard result normalization and presentation helpers."""

import pandas as pd

from analysis.dashboard.result_utils import (
    axis_label,
    build_axis_option_sets,
    build_matplotlib_row_control,
    combine_dataset_frames,
    ctrl_pair_relative_path,
    find_ctrl_pair_record,
    resolve_axis_profile,
    sort_dataset_records,
    with_series_label,
)


def test_build_matplotlib_row_control_handles_empty_dataset() -> None:
    control = build_matplotlib_row_control(0)

    assert control.row_limit == 0
    assert control.uses_slider is False


def test_build_matplotlib_row_control_handles_single_row_without_slider() -> None:
    control = build_matplotlib_row_control(1)

    assert control.row_limit == 1
    assert control.uses_slider is False


def test_build_matplotlib_row_control_handles_small_dataset_with_safe_bounds() -> None:
    control = build_matplotlib_row_control(100)

    assert control.row_limit == 100
    assert control.uses_slider is True
    assert control.min_value == 1
    assert control.max_value == 100
    assert control.value == 100
    assert control.step == 1


def test_build_matplotlib_row_control_caps_large_dataset() -> None:
    control = build_matplotlib_row_control(8000)

    assert control.row_limit == 5000
    assert control.uses_slider is True
    assert control.min_value == 1
    assert control.max_value == 5000
    assert control.value == 1500
    assert control.step == 100


def test_sort_dataset_records_orders_by_relative_path_case_insensitively() -> None:
    records = [
        {"relative_path": "results/data/zeta.csv"},
        {"relative_path": "results/data/Alpha.csv"},
        {"relative_path": "results/data/beta.csv"},
    ]

    ordered = sort_dataset_records(records)

    assert [item["relative_path"] for item in ordered] == [
        "results/data/Alpha.csv",
        "results/data/beta.csv",
        "results/data/zeta.csv",
    ]


def test_sort_dataset_records_pushes_staging_shards_after_official_outputs() -> None:
    records = [
        {"relative_path": "results/data/.staging/aaa.csv"},
        {"relative_path": "results/data/zeta.csv"},
        {"relative_path": "results/data/alpha.csv"},
    ]

    ordered = sort_dataset_records(records)

    assert [item["relative_path"] for item in ordered] == [
        "results/data/alpha.csv",
        "results/data/zeta.csv",
        "results/data/.staging/aaa.csv",
    ]


def test_axis_profile_for_stage1_ser_vs_nm_prefers_nm_over_constant_distance() -> None:
    df = pd.DataFrame(
        {
            "distance_um": [45.0, 45.0, 45.0],
            "Nm_per_symbol": [1000.0, 2000.0, 4000.0],
            "ser": [0.4, 0.2, 0.1],
            "use_ctrl": [True, False, True],
            "mode": ["CSK", "CSK", "CSK"],
        }
    )

    profile = resolve_axis_profile(df, source_name="results/data/ser_vs_nm_csk.csv", stage_ids=(1,))

    assert profile.official is True
    assert profile.kind == "ser_vs_nm"
    assert profile.default_x == "Nm_per_symbol"
    assert profile.default_y == "ser"
    assert profile.default_color == "use_ctrl"
    assert "distance_um" in profile.common_x


def test_axis_profile_for_stage2_lod_vs_distance_uses_lod_axes() -> None:
    df = pd.DataFrame(
        {
            "distance_um": [25.0, 45.0, 65.0],
            "lod_nm": [1000.0, 1500.0, 3000.0],
            "ser_at_lod": [0.05, 0.05, 0.05],
            "use_ctrl": [True, True, True],
            "mode": ["Hybrid", "Hybrid", "Hybrid"],
        }
    )

    profile = resolve_axis_profile(df, source_name="results/data/lod_vs_distance_hybrid__ctrl.csv", stage_ids=(2,))

    assert profile.kind == "lod_vs_distance"
    assert profile.default_x == "distance_um"
    assert profile.default_y == "lod_nm"
    assert profile.default_color is None
    assert profile.common_y[:2] == ("lod_nm", "ser_at_lod")


def test_axis_option_sets_use_common_profile_until_expert_mode() -> None:
    df = pd.DataFrame(
        {
            "Nm_per_symbol": [1000.0, 2000.0],
            "ser": [0.4, 0.2],
            "snr_db": [-3.0, 2.0],
            "debug_metric": [1.0, 2.0],
            "use_ctrl": [True, False],
        }
    )
    profile = resolve_axis_profile(df, source_name="results/data/ser_vs_nm_csk.csv")

    common = build_axis_option_sets(
        profile,
        column_names=tuple(df.columns),
        numeric_columns=tuple(df.select_dtypes(include="number").columns),
        color_columns=("use_ctrl",),
        expert=False,
    )
    expert = build_axis_option_sets(
        profile,
        column_names=tuple(df.columns),
        numeric_columns=tuple(df.select_dtypes(include="number").columns),
        color_columns=("use_ctrl",),
        expert=True,
    )

    assert "debug_metric" not in common.y
    assert "debug_metric" in expert.y
    assert common.color == ("None", "use_ctrl")
    assert axis_label("Nm_per_symbol") == "Molecules per symbol, N_m"


def test_ctrl_pair_relative_path_preserves_suffixes() -> None:
    assert (
        ctrl_pair_relative_path("results/data/ser_vs_nm_csk__ctrl_demo.csv")
        == "results/data/ser_vs_nm_csk__noctrl_demo.csv"
    )
    assert (
        ctrl_pair_relative_path("results/data/ser_vs_nm_csk__noctrl.csv")
        == "results/data/ser_vs_nm_csk__ctrl.csv"
    )
    assert ctrl_pair_relative_path("results/data/ser_vs_nm_csk.csv") is None


def test_find_ctrl_pair_record_matches_relative_path_only() -> None:
    selected = {"relative_path": "results/data/ser_vs_nm_csk__ctrl.csv"}
    pair = {"relative_path": "results/data/ser_vs_nm_csk__noctrl.csv"}
    wrong_mode = {"relative_path": "results/data/ser_vs_nm_hybrid__noctrl.csv"}

    assert find_ctrl_pair_record([wrong_mode, pair], selected) is pair


def test_combine_dataset_frames_adds_source_dataset_column() -> None:
    combined = combine_dataset_frames(
        [
            ("results/data/a.csv", pd.DataFrame({"Nm_per_symbol": [1000], "ser": [0.2]})),
            ("results/data/b.csv", pd.DataFrame({"Nm_per_symbol": [1000], "ser": [0.1]})),
        ]
    )

    assert combined["source_dataset"].tolist() == ["results/data/a.csv", "results/data/b.csv"]
    assert combined["ser"].tolist() == [0.2, 0.1]


def test_with_series_label_splits_ctrl_without_requiring_source_dataset() -> None:
    df = pd.DataFrame(
        {
            "Nm_per_symbol": [1000.0, 1000.0],
            "ser": [0.2, 0.1],
            "mode": ["CSK", "CSK"],
            "use_ctrl": [False, True],
            "source_dataset": ["results/data/ser_vs_nm_csk__noctrl.csv", "results/data/ser_vs_nm_csk__ctrl.csv"],
        }
    )

    labelled = with_series_label(df)

    assert labelled["__series_label"].tolist() == ["CTRL off", "CTRL on"]


def test_with_series_label_uses_source_when_semantic_columns_do_not_distinguish() -> None:
    df = pd.DataFrame(
        {
            "Nm_per_symbol": [1000.0, 1000.0],
            "ser": [0.2, 0.1],
            "mode": ["CSK", "CSK"],
            "use_ctrl": [True, True],
            "source_dataset": ["results/data/a.csv", "results/data/b.csv"],
        }
    )

    labelled = with_series_label(df)

    assert labelled["__series_label"].tolist() == ["a.csv", "b.csv"]


def test_capacity_profile_treats_isi_enabled_as_curated_color() -> None:
    df = pd.DataFrame(
        {
            "distance_um": [100.0, 200.0],
            "capacity_bits_per_symbol": [0.8, 0.5],
            "isi_enabled": [False, True],
        }
    )

    profile = resolve_axis_profile(df, source_name="results/data/capacity_bounds.csv", stage_ids=(10,))
    options = build_axis_option_sets(
        profile,
        column_names=tuple(df.columns),
        numeric_columns=tuple(df.select_dtypes(include="number").columns),
        color_columns=("isi_enabled",),
        expert=False,
    )

    assert profile.default_color == "isi_enabled"
    assert options.color == ("None", "isi_enabled")
    assert axis_label("isi_enabled") == "ISI enabled"


def test_with_series_label_splits_isi_enabled_alias() -> None:
    df = pd.DataFrame(
        {
            "distance_um": [100.0, 100.0],
            "capacity_bits_per_symbol": [0.8, 0.7],
            "isi_enabled": [False, True],
        }
    )

    labelled = with_series_label(df)

    assert labelled["__series_label"].tolist() == ["ISI off", "ISI on"]


def test_isi_tradeoff_profile_treats_isi_enabled_as_curated_color() -> None:
    df = pd.DataFrame(
        {
            "symbol_period_s": [0.5, 1.0],
            "ser": [0.3, 0.1],
            "isi_enabled": [False, True],
        }
    )

    profile = resolve_axis_profile(df, source_name="results/data/isi_tradeoff_mosk.csv", stage_ids=(9,))
    options = build_axis_option_sets(
        profile,
        column_names=tuple(df.columns),
        numeric_columns=tuple(df.select_dtypes(include="number").columns),
        color_columns=("isi_enabled",),
        expert=False,
    )

    assert profile.default_color == "isi_enabled"
    assert options.color == ("None", "isi_enabled")


def test_with_series_label_handles_missing_semantic_values_without_truthy_mislabel() -> None:
    df = combine_dataset_frames(
        [
            (
                "results/data/with_ctrl.csv",
                pd.DataFrame({"Nm_per_symbol": [1000.0], "ser": [0.1], "use_ctrl": [True]}),
            ),
            (
                "results/data/without_ctrl.csv",
                pd.DataFrame({"Nm_per_symbol": [1000.0], "ser": [0.2]}),
            ),
        ]
    )

    labelled = with_series_label(df)

    assert labelled["__series_label"].tolist() == [
        "CTRL on | with_ctrl.csv",
        "CTRL reference: missing | without_ctrl.csv",
    ]
