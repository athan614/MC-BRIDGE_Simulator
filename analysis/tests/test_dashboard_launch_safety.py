"""Tests for workload estimates and dashboard launch safety limits."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from analysis.dashboard.launch_safety import (
    AVOGADRO,
    RELEASE_OVERLAP_CHOICE_ID,
    DashboardSafetyLimits,
    _instantaneous_peak_concentration_m,
    evaluate_launch_safety,
    safety_limits_from_config,
)
from analysis.dashboard.process import LaunchSpec


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _limits() -> DashboardSafetyLimits:
    return DashboardSafetyLimits(
        nm_warning_threshold=1_000_000,
        nm_hard_safety_max=1_000_000_000_000,
        distance_warning_threshold_um=100,
        distance_hard_safety_max_um=10_000,
        max_distance_grid_points=3,
    )


def _scientific_config() -> dict:
    return {
        "alpha": 0.2,
        "clearance_rate": 0.01,
        "neurotransmitters": {
            "DA": {"D_m2_s": 4.9e-10, "lambda": 1.6, "k_on_M_s": 1e5, "k_off_s": 0.015},
            "SERO": {"D_m2_s": 5.3e-10, "lambda": 1.6, "k_on_M_s": 1e5, "k_off_s": 0.003},
            "CTRL": {"D_m2_s": 4.9e-10, "lambda": 1.6, "k_on_M_s": 0.0, "k_off_s": 0.0},
        },
        "sim": {"dt_s": 0.01},
        "pipeline": {
            "Nm_per_symbol": 5000,
            "distance_um": 45,
            "sequence_length": 400,
            "min_symbol_period_s": 5.0,
            "guard_factor": 0.15,
        },
    }


def _default_config() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))


def _continuous_noise_config() -> dict:
    config = _scientific_config()
    config["sim"]["temperature_K"] = 310.0
    config["pipeline"].update(
        {
            "symbol_period_s": 20.0,
            "sequence_length": 10,
            "ctrl_reference_gain": 1.0,
        }
    )
    config["oect"] = {
        "gm_S": 0.005,
        "C_tot_F": 5e-8,
        "R_ch_Ohm": 500.0,
        "I_dc_A": 1e-4,
    }
    config["noise"] = {
        "sample_rate_Hz": 128.0,
        "low_frequency_cutoff_Hz": 1e-3,
        "max_electrical_sequence_samples": 100_000,
        "alpha_H": 1e-3,
        "N_c": 4.5e11,
        "K_d_Hz": 1e-16,
        "detection_bandwidth_Hz": 50.0,
        "correlation_matrices": {
            "thermal": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "flicker": [[1.0, 0.2, 0.8], [0.2, 1.0, 0.6], [0.8, 0.6, 1.0]],
            "drift": [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]],
        },
    }
    return config


def test_default_production_preset_is_inside_dashboard_warning_envelope() -> None:
    config = _default_config()
    limits = safety_limits_from_config(config)
    spec = LaunchSpec(
        stage_ids=(1, 2),
        modes=("MoSK", "CSK", "Hybrid"),
        ablation="both",
        ablation_parallel=True,
        share_ablation_workers=True,
        ablation_total_worker_budget=True,
        preset="production",
    )

    report = evaluate_launch_safety(spec, config, limits=limits)
    warning_sources = [row["Source"] for row in report.warnings]

    assert not any(source.startswith("config lod_distances_um") for source in warning_sources)
    assert "Run setup distance grid" not in warning_sources
    assert "Estimated fixed-Ts workload" not in warning_sources
    assert "Estimated dynamic workload" not in warning_sources


def _absorbing_config(*, allow: bool = False) -> dict:
    config = _scientific_config()
    config["binding"] = {"mode": "irreversible_capture"}
    if allow:
        config["binding"]["allow_absorbing_binding"] = True
    config["neurotransmitters"]["DA"]["k_off_s"] = 0.0
    return config


def test_absorbing_irreversible_binding_queues_run_once_opt_in() -> None:
    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("CSK",), ablation="on"),
        _absorbing_config(allow=False),
        limits=_limits(),
    )

    assert not report.has_errors
    assert report.needs_run_once_override
    assert report.run_once_config_overrides == {"binding.allow_absorbing_binding": True}
    row = next(item for item in report.override_warnings if item["Source"] == "binding.allow_absorbing_binding")
    assert "absorbing receptor memory" in row["Issue"]
    assert "generated run config only" in row["Action"]


def test_absorbing_irreversible_binding_warns_when_explicitly_enabled() -> None:
    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("CSK",), ablation="on"),
        _absorbing_config(allow=True),
        limits=_limits(),
    )

    assert not report.has_errors
    row = next(item for item in report.warnings if item["Source"] == "Irreversible binding memory")
    assert "finite-frame" in row["Action"]


def test_absorbing_irreversible_binding_blocks_binding_aware_dynamic_timing() -> None:
    config = _absorbing_config(allow=True)
    config["analysis"] = {"stage4_symbol_period_policy": "diffusion_binding"}

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(4,), modes=("CSK",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert report.has_errors
    row = next(item for item in report.errors if item["Source"] == "Irreversible binding dynamic Ts")
    assert "infinite binding tail" in row["Issue"]


def test_absorbing_irreversible_binding_uses_launch_modes_not_config_mode() -> None:
    config = _absorbing_config(allow=False)
    config["pipeline"]["modulation"] = "CSK"
    config["pipeline"]["csk_target_channel"] = "SERO"

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert not report.has_errors
    assert report.run_once_config_overrides == {"binding.allow_absorbing_binding": True}
    row = next(item for item in report.override_warnings if item["Source"] == "binding.allow_absorbing_binding")
    assert row["Channels"] == "DA"


def test_legacy_global_binding_rates_warn_when_present_and_different() -> None:
    config = _scientific_config()
    config["binding"] = {"k_on_M_s": 2e5, "k_off_s": 0.1}

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert not report.has_errors
    row = next(item for item in report.warnings if item["Source"] == "Legacy global binding rates")
    assert "differ from DA/SERO per-channel rates" in row["Issue"]
    assert "neurotransmitters.DA/SERO" in row["Action"]
    assert row["neurotransmitters.DA.k_off_s"] == "0.015"
    assert row["neurotransmitters.SERO.k_off_s"] == "0.003"


def test_non_specific_binding_factor_warns_when_nonzero_because_runtime_ignores_it() -> None:
    config = _scientific_config()
    config["pipeline"]["non_specific_binding_factor"] = 0.2

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.warnings if item["Source"] == "pipeline.non_specific_binding_factor")
    assert not report.has_errors
    assert "not consumed by the runtime binding model" in row["Issue"]
    assert row["Runtime binding behavior"] == "per-channel independent DA/SERO binding"


def test_zero_non_specific_binding_factor_remains_silent_for_legacy_configs() -> None:
    config = _scientific_config()
    config["pipeline"]["non_specific_binding_factor"] = 0.0

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert not any(row["Source"] == "pipeline.non_specific_binding_factor" for row in report.warnings)


def test_nonperfect_aptamer_specificity_warns_because_runtime_ignores_it() -> None:
    config = _scientific_config()
    config["pipeline"]["aptamer_specificity"] = {
        "DA": {"DA": 0.8, "SERO": 0.2},
        "SERO": {"DA": 0.1, "SERO": 0.9},
        "CTRL": {"DA": 0.0, "SERO": 0.0},
    }

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.warnings if item["Source"] == "pipeline.aptamer_specificity")
    assert not report.has_errors
    assert "not consumed by the runtime binding model" in row["Issue"]
    assert row["Runtime binding behavior"] == "per-channel independent DA/SERO binding"


def test_perfect_aptamer_specificity_remains_silent_for_legacy_configs() -> None:
    config = _scientific_config()
    config["pipeline"]["aptamer_specificity"] = {
        "DA": {"DA": 1.0, "SERO": 0.0},
        "SERO": {"DA": 0.0, "SERO": 1.0},
        "CTRL": {"DA": 0.0, "SERO": 0.0},
    }

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert not any(row["Source"] == "pipeline.aptamer_specificity" for row in report.warnings)


def test_absorbing_irreversible_binding_blocks_launch_mode_dynamic_timing_mismatch() -> None:
    config = _absorbing_config(allow=True)
    config["pipeline"]["modulation"] = "CSK"
    config["pipeline"]["csk_target_channel"] = "SERO"
    config["analysis"] = {"stage4_symbol_period_policy": "diffusion_binding"}

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(4,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert report.has_errors
    row = next(item for item in report.errors if item["Source"] == "Irreversible binding dynamic Ts")
    assert row["Channels"] == "DA"
    assert "infinite binding tail" in row["Issue"]


def test_high_nm_values_warn_but_remain_launchable() -> None:
    spec = LaunchSpec(
        stage_ids=(9,),
        modes=("Hybrid",),
        ablation="both",
        stage_extra_args=((9, ("--fixed-nm", "2000000")),),
    )

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert not report.has_errors
    assert report.needs_confirmation
    assert report.warnings[0]["Source"] == "Stage 9 child CLI --fixed-nm"
    assert "Nm exceeds warning threshold" in report.warnings[0]["Issue"]


def test_absurd_nm_values_are_blocked() -> None:
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", nm_grid="1e100")

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert report.has_errors
    assert report.errors[0]["Source"] == "Run setup Nm grid"
    assert "hard numerical safety max" in report.errors[0]["Issue"]


def test_mode_specific_nm_grid_passthroughs_are_checked() -> None:
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        runner_extra_args=("--nm-grid-hybrid", "1e100"),
    )

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert report.has_errors
    assert report.errors[0]["Source"] == "Runner advanced CLI --nm-grid-hybrid"


@pytest.mark.parametrize("flag", ("--distance-sweep-nm", "--lod-max-nm"))
def test_advanced_molecule_budget_flags_are_checked(flag: str) -> None:
    cases = (
        (
            f"Runner advanced CLI {flag}",
            LaunchSpec(
                stage_ids=(2,),
                modes=("Hybrid",),
                ablation="on",
                runner_extra_args=(flag, "1e100"),
            ),
        ),
        (
            f"Core child advanced CLI {flag}",
            LaunchSpec(
                stage_ids=(2,),
                modes=("Hybrid",),
                ablation="on",
                run_final_extra_args=(flag, "1e100"),
            ),
        ),
        (
            f"Stage 2 child CLI {flag}",
            LaunchSpec(
                stage_ids=(2,),
                modes=("Hybrid",),
                ablation="on",
                stage_extra_args=((2, (flag, "1e100")),),
            ),
        ),
    )

    for expected_source, spec in cases:
        report = evaluate_launch_safety(
            spec,
            {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}},
            limits=_limits(),
        )

        assert report.has_errors
        assert report.errors[0]["Source"] == expected_source
        assert "hard numerical safety max" in report.errors[0]["Issue"]


def test_config_nm_range_and_lod_nm_max_are_checked_for_relevant_stages() -> None:
    nm_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        {
            "Nm_range": {"Hybrid": [10**100]},
            "pipeline": {"Nm_per_symbol": 5000, "distance_um": 45},
        },
        limits=_limits(),
    )
    lod_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        {
            "pipeline": {
                "Nm_per_symbol": 5000,
                "distance_um": 45,
                "lod_nm_max": 10**100,
            },
        },
        limits=_limits(),
    )

    assert nm_report.has_errors
    assert nm_report.errors[0]["Source"] == "config Nm_range.Hybrid"
    assert lod_report.has_errors
    assert lod_report.errors[0]["Source"] == "config pipeline.lod_nm_max"


def test_high_distance_values_and_large_grids_require_confirmation() -> None:
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        distance_specs=("Hybrid=45,150,200,250",),
    )

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert not report.has_errors
    assert report.needs_confirmation
    assert any("Distance exceeds warning threshold" in row["Issue"] for row in report.warnings)
    assert any("Distance grid has more than 3 explicit points" in row["Issue"] for row in report.warnings)


def test_absurd_distance_values_are_blocked() -> None:
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", distance_specs=("Hybrid=1000000",))

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert report.has_errors
    assert "Distance exceeds hard numerical safety max" in report.errors[0]["Issue"]


def test_near_singular_distance_values_are_blocked() -> None:
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", distance_specs=("Hybrid=0.0005",))

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert report.has_errors
    assert report.errors[0]["Source"] == "Run setup distance grid HYBRID"
    assert "below hard near-field safety min" in report.errors[0]["Issue"]


def test_near_field_distance_values_require_confirmation() -> None:
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", distance_specs=("Hybrid=0.1",))

    report = evaluate_launch_safety(spec, {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}}, limits=_limits())

    assert not report.has_errors
    assert report.needs_confirmation
    assert any("near-field warning threshold" in row["Issue"] for row in report.warnings)


def test_raw_and_stage_distance_passthroughs_are_checked() -> None:
    raw_report = evaluate_launch_safety(
        LaunchSpec(
            stage_ids=(2,),
            modes=("Hybrid",),
            ablation="on",
            runner_extra_args=("--distances", "Hybrid=1000000"),
        ),
        {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}},
        limits=_limits(),
    )
    stage_report = evaluate_launch_safety(
        LaunchSpec(
            stage_ids=(9,),
            modes=("Hybrid",),
            ablation="both",
            stage_extra_args=((9, ("--distance-um", "1000000")),),
        ),
        {"pipeline": {"Nm_per_symbol": 5000, "distance_um": 45}},
        limits=_limits(),
    )

    assert raw_report.has_errors
    assert raw_report.errors[0]["Source"] == "Runner advanced CLI --distances HYBRID"
    assert stage_report.has_errors
    assert stage_report.errors[0]["Source"] == "Stage 9 child CLI --distance-um"


def test_config_lod_distance_grid_values_and_cardinality_are_checked() -> None:
    hard_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        {
            "lod_distances_um": {"Hybrid": [45, 1000000]},
            "pipeline": {"Nm_per_symbol": 5000, "distance_um": 45},
        },
        limits=_limits(),
    )
    grid_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        {
            "lod_distances_um": {"Hybrid": [45, 55, 65, 75]},
            "pipeline": {"Nm_per_symbol": 5000, "distance_um": 45},
        },
        limits=_limits(),
    )

    assert hard_report.has_errors
    assert hard_report.errors[0]["Source"] == "config lod_distances_um.Hybrid"
    assert not grid_report.has_errors
    assert any("Distance grid has more than 3 explicit points" in row["Issue"] for row in grid_report.warnings)


def test_config_channel_distances_respect_near_field_limits() -> None:
    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        {
            "pipeline": {
                "Nm_per_symbol": 5000,
                "distance_um": 45,
                "channel_distances": {"DA": 0.0005, "SERO": 45, "CTRL": 45},
            },
        },
        limits=_limits(),
    )

    assert report.has_errors
    assert report.errors[0]["Source"] == "config pipeline.channel_distances.DA"
    assert "below hard near-field safety min" in report.errors[0]["Issue"]


def test_dynamic_timing_workload_estimates_warn_with_dashboard_context() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1.0,
        samples_per_symbol_warning_threshold=10.0,
        dynamic_total_samples_warning_threshold=1_000.0,
    )
    spec = LaunchSpec(
        stage_ids=(2,),
        modes=("Hybrid",),
        ablation="both",
        num_seeds=7,
        sequence_length=123,
        distance_specs=("Hybrid=45,90",),
    )

    report = evaluate_launch_safety(spec, _scientific_config(), limits=limits)

    assert not report.has_errors
    workload_row = next(row for row in report.warnings if row["Source"] == "Estimated dynamic workload")
    assert "Estimated dynamic sampled workload" in workload_row["Issue"]
    assert workload_row["Modes"] == "Hybrid"
    assert workload_row["Distance points"] == "2"
    assert workload_row["Seeds"] == "7"
    assert workload_row["Sequence length"] == "123"
    assert workload_row["CTRL branches"] == "2"
    assert "Review modes" in workload_row["Action"]
    assert any(row["Source"] == "Estimated dynamic symbol period" for row in report.warnings)
    assert any(row["Source"] == "Estimated samples per symbol" for row in report.warnings)


def test_dynamic_workload_uses_lod_validate_sequence_length_cli_override() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1e30,
        samples_per_symbol_warning_threshold=1e30,
        dynamic_total_samples_warning_threshold=1.0,
        max_samples_per_symbol=10**18,
        max_total_sequence_samples=10**24,
    )
    spec = LaunchSpec(
        stage_ids=(2,),
        modes=("Hybrid",),
        ablation="on",
        sequence_length=50,
        runner_extra_args=("--lod-seq-len", "100", "--lod-validate-seq-len", "900"),
    )

    report = evaluate_launch_safety(spec, _scientific_config(), limits=limits)

    assert not report.has_errors
    workload_row = next(row for row in report.warnings if row["Source"] == "Estimated dynamic workload")
    assert workload_row["Sequence length"] == "900"


def test_fixed_symbol_period_workload_warns_without_dynamic_distance_jobs() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        samples_per_symbol_warning_threshold=10.0,
        dynamic_total_samples_warning_threshold=1_000.0,
        max_samples_per_symbol=10**18,
        max_total_sequence_samples=10**24,
    )
    config = _scientific_config()
    config["pipeline"].pop("distance_um", None)
    config["pipeline"]["symbol_period_s"] = 20.0
    spec = LaunchSpec(
        stage_ids=(9,),
        modes=("Hybrid",),
        ablation="both",
        num_seeds=3,
        sequence_length=20,
    )

    report = evaluate_launch_safety(spec, config, limits=limits)

    assert not report.has_errors
    samples_row = next(row for row in report.warnings if row["Source"] == "Fixed samples per symbol")
    workload_row = next(row for row in report.warnings if row["Source"] == "Estimated fixed-Ts workload")
    assert samples_row["Ts basis"] == "pipeline.symbol_period_s"
    assert samples_row["Sequence length"] == "20"
    assert samples_row["CTRL branches"] == "2"
    assert workload_row["Mode count"] == "1"
    assert "fixed pipeline.symbol_period_s sampled workload" in workload_row["Issue"]


def test_fixed_symbol_period_workload_warns_even_with_anchor_distance() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1e30,
        samples_per_symbol_warning_threshold=1e30,
        dynamic_total_samples_warning_threshold=1e30,
        max_samples_per_symbol=10_000,
        max_total_sequence_samples=10**18,
    )
    config = _scientific_config()
    config["pipeline"]["symbol_period_s"] = 10_000.0
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", sequence_length=2)

    report = evaluate_launch_safety(spec, config, limits=limits)

    assert not report.has_errors
    assert report.needs_budget_override
    fixed_budget_row = next(row for row in report.override_warnings if row["Source"] == "Backend samples per symbol budget")
    assert fixed_budget_row["Ts basis"] == "pipeline.symbol_period_s"
    assert fixed_budget_row["Run-only override"] == "pipeline.max_samples_per_symbol=1000000"
    assert (report.run_once_overrides or {})["pipeline.max_samples_per_symbol"] == 1_000_000


def test_stage4_dynamic_workload_uses_max_stage4_sequence_length_override() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1e30,
        samples_per_symbol_warning_threshold=1e30,
        dynamic_total_samples_warning_threshold=1.0,
        max_samples_per_symbol=10**18,
        max_total_sequence_samples=10**24,
    )
    config = _scientific_config()
    config["analysis"] = {
        "stage4_guard_values": [0.0],
        "stage4_tradeoff_sequence_length": 700,
        "stage4_frontier_sequence_length": 1800,
        "stage4_grid_sequence_length": 1200,
    }
    spec = LaunchSpec(stage_ids=(4,), modes=("Hybrid",), ablation="on", num_seeds=1, sequence_length=100)

    report = evaluate_launch_safety(spec, config, limits=limits)

    assert not report.has_errors
    workload_row = next(row for row in report.warnings if row["Source"] == "Estimated dynamic workload")
    assert workload_row["Sequence length"] == "1800"
    assert workload_row["Stage-4 guard candidates"] == "1"


def test_dynamic_timing_above_backend_budget_requires_run_once_override() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1e30,
        samples_per_symbol_warning_threshold=1e30,
        dynamic_total_samples_warning_threshold=1e30,
        max_samples_per_symbol=100,
        max_total_sequence_samples=1_000,
    )
    spec = LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on", sequence_length=400)

    report = evaluate_launch_safety(spec, _scientific_config(), limits=limits)

    assert not report.has_errors
    assert report.needs_confirmation
    assert report.needs_budget_override
    assert "pipeline.max_samples_per_symbol" in (report.run_once_overrides or {})
    assert "pipeline.max_total_sequence_samples" in (report.run_once_overrides or {})
    assert any(row["Source"] == "Backend samples per symbol budget" for row in report.override_warnings)
    assert any(row["Source"] == "Backend sequence sample budget" for row in report.override_warnings)


def test_dynamic_timing_estimate_honors_stage_distance_override() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1.0,
        samples_per_symbol_warning_threshold=10.0,
        dynamic_total_samples_warning_threshold=1e30,
    )
    spec = LaunchSpec(
        stage_ids=(9,),
        modes=("Hybrid",),
        ablation="on",
        stage_extra_args=((9, ("--distance-um", "1000")),),
    )

    report = evaluate_launch_safety(spec, _scientific_config(), limits=limits)

    symbol_row = next(row for row in report.warnings if row["Source"] == "Estimated dynamic symbol period")
    assert symbol_row["Distance source"] == "Stage 9 child CLI --distance-um"
    assert symbol_row["Distance"] == "1000 um"


def test_dynamic_timing_estimate_honors_launch_guard_factor_override() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1e8,
        samples_per_symbol_warning_threshold=1e30,
        dynamic_total_samples_warning_threshold=1e30,
        max_samples_per_symbol=10**18,
        max_total_sequence_samples=10**24,
    )
    config = _scientific_config()
    spec_without_override = LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on")
    spec_with_override = LaunchSpec(
        stage_ids=(2,),
        modes=("Hybrid",),
        ablation="on",
        guard_factor=1e9,
    )

    baseline_report = evaluate_launch_safety(spec_without_override, config, limits=limits)
    override_report = evaluate_launch_safety(spec_with_override, config, limits=limits)

    assert not any(row["Source"] == "Estimated dynamic symbol period" for row in baseline_report.warnings)
    assert any(row["Source"] == "Estimated dynamic symbol period" for row in override_report.warnings)


def test_dynamic_timing_estimate_uses_config_guard_factor_fallback_and_spec_precedence() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        dynamic_symbol_period_warning_s=1e8,
        samples_per_symbol_warning_threshold=1e30,
        dynamic_total_samples_warning_threshold=1e30,
        max_samples_per_symbol=10**18,
        max_total_sequence_samples=10**24,
    )
    config = _scientific_config()
    config["pipeline"]["guard_factor"] = 1e9

    fallback_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        config,
        limits=limits,
    )
    precedence_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on", guard_factor=0.15),
        config,
        limits=limits,
    )

    assert any(row["Source"] == "Estimated dynamic symbol period" for row in fallback_report.warnings)
    assert not any(row["Source"] == "Estimated dynamic symbol period" for row in precedence_report.warnings)


def test_binding_regime_probability_estimates_block_saturated_steps() -> None:
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1e20,
        nm_hard_safety_max=1e30,
        distance_warning_threshold_um=1e9,
        distance_hard_safety_max_um=1e10,
        max_distance_grid_points=100,
        binding_step_probability_warning_threshold=0.1,
        unbinding_step_probability_warning_threshold=0.1,
    )
    config = _scientific_config()
    config["pipeline"]["Nm_per_symbol"] = 1e15
    config["pipeline"]["distance_um"] = 1.0
    config["neurotransmitters"]["DA"]["k_on_M_s"] = 1e8
    config["neurotransmitters"]["SERO"]["k_off_s"] = 20.0
    spec = LaunchSpec(stage_ids=(9,), modes=("Hybrid",), ablation="on")

    report = evaluate_launch_safety(spec, config, limits=limits)

    assert report.has_errors
    bind_row = next(row for row in report.errors if row["Source"] == "Binding regime DA k_on*C_peak*dt")
    unbind_row = next(row for row in report.errors if row["Source"] == "Binding regime SERO k_off*dt")
    assert "per-step binding probability" in bind_row["Issue"]
    assert "hard scientific limit" in bind_row["Issue"]
    assert bind_row["Transmitter"] == "DA"
    assert bind_row["Nm source"] == "config pipeline.Nm_per_symbol"
    assert bind_row["Distance source"] == "config pipeline.distance_um"
    assert bind_row["Peak model"] == "instantaneous point-source upper-bound"
    assert "binding sub-stepping" in bind_row["Action"]
    assert "per-step unbinding probability" in unbind_row["Issue"]
    assert unbind_row["Transmitter"] == "SERO"


def test_extreme_finite_oect_signal_current_requires_confirmation() -> None:
    config = _scientific_config()
    config["binding"] = {"N_sites": 2e8}
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8, "I_dc_A": 2.0}
    config["neurotransmitters"]["DA"]["q_eff_e"] = -50_000

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not report.has_errors
    row = next(item for item in report.warnings if item["Source"] == "OECT signal current DA")
    assert "exceeds warning threshold" in row["Issue"]
    assert row["Value"] == "0.100136 A"
    assert row["q_eff_e"] == "-31250"
    assert row["q_eff_e_raw"] == "-50000"
    assert row["delta_I/I_DC"] == "0.050068"


def test_oect_signal_current_headroom_requires_confirmation_below_absolute_current_warning() -> None:
    config = _scientific_config()
    config["binding"] = {"N_sites": 2e8}
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8, "I_dc_A": 0.01}
    config["neurotransmitters"]["DA"]["q_eff_e"] = -1_000

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not report.has_errors
    row = next(item for item in report.warnings if item["Source"] == "OECT signal current DA")
    assert "delta_I/I_DC exceeds warning headroom" in row["Issue"]
    assert "signal-current estimate exceeds warning threshold" not in row["Issue"]
    assert row["delta_I/I_DC"] == "0.200272"


def test_oect_signal_current_headroom_above_hard_limit_blocks_below_absolute_current_hard_limit() -> None:
    config = _scientific_config()
    config["binding"] = {"N_sites": 2e8}
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8, "I_dc_A": 0.05}
    config["neurotransmitters"]["DA"]["q_eff_e"] = -50_000

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.errors if item["Source"] == "OECT signal current DA")
    assert report.has_errors
    assert "delta_I/I_DC exceeds hard headroom" in row["Issue"]
    assert "hard safety max" not in row["Issue"]
    assert row["delta_I/I_DC"] == "2.00272"


def test_oect_signal_current_above_hard_limit_blocks() -> None:
    config = _scientific_config()
    config["binding"] = {"N_sites": 2e8}
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8}
    config["neurotransmitters"]["DA"]["q_eff_e"] = -1_000_000

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.errors if item["Source"] == "OECT signal current DA")
    assert report.has_errors
    assert "hard safety max" in row["Issue"]


def test_overflow_prone_oect_signal_current_blocks_without_direct_product_overflow() -> None:
    config = _scientific_config()
    config["binding"] = {"N_sites": 2e8}
    config["oect"] = {"gm_S": 1e308, "C_tot_F": 5e-8}
    config["neurotransmitters"]["DA"]["q_eff_e"] = -1e308

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.errors if item["Source"] == "OECT signal current DA")
    assert report.has_errors
    assert "overflow-prone" in row["Issue"]


def test_default_scale_oect_noise_preflight_is_quiet() -> None:
    config = _scientific_config()
    config["sim"]["temperature_K"] = 310.0
    config["pipeline"]["symbol_period_s"] = 60.0
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8, "R_ch_Ohm": 500.0, "I_dc_A": 1e-4}
    config["noise"] = {
        "alpha_H": 1e-3,
        "N_c": 4.5e11,
        "K_d_Hz": 1e-16,
        "detection_bandwidth_Hz": 50.0,
    }

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not any(row["Source"].startswith("OECT noise") for row in (*report.errors, *report.warnings))


def test_overflow_prone_oect_noise_blocks_before_launch() -> None:
    config = _scientific_config()
    config["sim"]["temperature_K"] = 310.0
    config["pipeline"]["symbol_period_s"] = 60.0
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8, "R_ch_Ohm": 500.0, "I_dc_A": 1e200}
    config["noise"] = {
        "alpha_H": 1e200,
        "N_c": 1e-200,
        "K_d_Hz": 1e200,
        "detection_bandwidth_Hz": 50.0,
    }

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    flicker_row = next(item for item in report.errors if item["Source"] == "OECT noise flicker")
    drift_row = next(item for item in report.errors if item["Source"] == "OECT noise drift")
    assert report.has_errors
    assert "overflows double precision" in flicker_row["Issue"]
    assert "overflows double precision" in drift_row["Issue"]


def test_zero_active_channel_binding_sites_require_confirmation_but_ctrl_does_not() -> None:
    config = _scientific_config()
    config["neurotransmitters"]["5HT"] = {
        "D_m2_s": 5.3e-10,
        "lambda": 1.6,
        "k_on_M_s": 1e5,
        "k_off_s": 0.003,
    }
    config["binding"] = {
        "N_sites_da": 0,
        "N_sites_sero": 0,
        "N_sites_5HT": 0,
        "N_sites_ctrl": 0,
    }

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not report.has_errors
    assert {"Receiver sites DA", "Receiver sites SERO", "Receiver sites 5HT"}.issubset(
        {row["Source"] for row in report.warnings}
    )
    assert "Receiver sites CTRL" not in {row["Source"] for row in report.warnings}


def test_active_channel_zero_q_eff_blocks_launch() -> None:
    config = _scientific_config()
    config["neurotransmitters"]["DA"]["q_eff_e"] = 0.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.errors if item["Source"] == "OECT q_eff_e DA")
    assert report.has_errors
    assert "zero" in row["Issue"]


def test_active_channel_wrong_q_eff_sign_blocks_launch() -> None:
    config = _scientific_config()
    config["neurotransmitters"]["SERO"]["q_eff_e"] = -0.35

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.errors if item["Source"] == "OECT q_eff_e SERO")
    assert report.has_errors
    assert "sign convention" in row["Issue"]


def test_conflicting_sim_transport_physics_blocks_launch() -> None:
    config = _scientific_config()
    config["sim"]["alpha"] = 0.3

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.errors if item["Source"] == "Transport physics config")
    assert report.has_errors
    assert "sim.alpha conflicts" in row["Issue"]


def test_default_scale_physical_warning_bands_are_quiet() -> None:
    config = _scientific_config()
    config["sim"]["temperature_K"] = 310.0
    config["oect"] = {"gm_S": 0.005, "C_tot_F": 5e-8, "R_ch_Ohm": 500.0}

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    warning_sources = {row["Source"] for row in report.warnings}
    assert "neurotransmitters.DA.D_m2_s" not in warning_sources
    assert "neurotransmitters.DA.lambda" not in warning_sources
    assert "neurotransmitters.DA.k_on_M_s" not in warning_sources
    assert "neurotransmitters.DA.k_off_s" not in warning_sources
    assert "sim.temperature_K" not in warning_sources
    assert "oect.gm_S" not in warning_sources
    assert "oect.C_tot_F" not in warning_sources
    assert "oect.R_ch_Ohm" not in warning_sources


def test_diffusion_and_tortuosity_warning_bands_flag_unit_mistakes() -> None:
    config = _scientific_config()
    config["neurotransmitters"]["DA"]["D_m2_s"] = 490.0
    config["neurotransmitters"]["DA"]["lambda"] = 0.35

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    diffusion_row = next(row for row in report.warnings if row["Source"] == "neurotransmitters.DA.D_m2_s")
    tortuosity_row = next(row for row in report.warnings if row["Source"] == "neurotransmitters.DA.lambda")
    assert not report.has_errors
    assert "unit or order-of-magnitude mistake" in diffusion_row["Issue"]
    assert diffusion_row["Warning band"] == "1e-12-5e-09 m^2/s"
    assert "D/lambda^2" in tortuosity_row["Action"]


def test_kinetic_rate_warning_bands_flag_order_of_magnitude_inputs_without_blocking() -> None:
    config = {
        "neurotransmitters": {
            "DA": {"D_m2_s": 4.9e-10, "lambda": 1.6, "k_on_M_s": 1e-2, "k_off_s": 50.0},
            "CTRL": {"D_m2_s": 4.9e-10, "lambda": 1.6, "k_on_M_s": 0.0, "k_off_s": 0.0},
        }
    }

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    k_on_row = next(row for row in report.warnings if row["Source"] == "neurotransmitters.DA.k_on_M_s")
    k_off_row = next(row for row in report.warnings if row["Source"] == "neurotransmitters.DA.k_off_s")
    assert not report.has_errors
    assert "M^-1 s^-1" in k_on_row["Action"]
    assert "per-step probability" in k_off_row["Action"]
    assert "neurotransmitters.CTRL.k_on_M_s" not in {row["Source"] for row in report.warnings}


def test_temperature_warning_band_flags_celsius_like_input() -> None:
    config = _scientific_config()
    config["sim"]["temperature_K"] = 37.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.warnings if item["Source"] == "sim.temperature_K")
    assert not report.has_errors
    assert "looks like a Celsius input" in row["Issue"]
    assert row["Conversion hint"] == "310.15 K"


def test_oect_parameter_warning_bands_flag_si_unit_mistakes() -> None:
    config = _scientific_config()
    config["oect"] = {"gm_S": 5.0, "C_tot_F": 50.0, "R_ch_Ohm": 0.5}

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    sources = {row["Source"] for row in report.warnings}
    assert not report.has_errors
    assert {"oect.gm_S", "oect.C_tot_F", "oect.R_ch_Ohm"}.issubset(sources)
    assert next(row for row in report.warnings if row["Source"] == "oect.gm_S")["Warning band"] == "1e-06-0.1 S"


def test_detection_bandwidth_above_nyquist_warns() -> None:
    config = _scientific_config()
    config["noise"] = {"detection_bandwidth_Hz": 100.0, "sample_rate_Hz": 100.0}

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.warnings if item["Source"] == "noise.detection_bandwidth_Hz")
    assert not report.has_errors
    assert report.needs_confirmation
    assert "independent electrical sampling grid" in row["Issue"]
    assert row["Value"] == "100 Hz"
    assert row["Nyquist/effective simulated bandwidth"] == "50 Hz"


def test_nested_detection_bandwidth_precedence_can_satisfy_nyquist() -> None:
    config = _scientific_config()
    config["detection_bandwidth_Hz"] = 100.0
    config["noise"] = {"detection_bandwidth_Hz": 50.0}

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not any("detection_bandwidth_Hz" in row["Source"] for row in report.warnings)


def test_top_level_detection_bandwidth_above_nyquist_warns_without_nested_override() -> None:
    config = _scientific_config()
    config["detection_bandwidth_Hz"] = 100.0
    config["noise"] = {"sample_rate_Hz": 100.0}

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.warnings if item["Source"] == "detection_bandwidth_Hz")
    assert row["Nyquist/effective simulated bandwidth"] == "50 Hz"


def test_electrical_nyquist_is_independent_of_molecular_time_step() -> None:
    config = _continuous_noise_config()
    config["sim"]["dt_s"] = 1.0

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    assert not any("detection_bandwidth_Hz" in row["Source"] for row in report.warnings)
    assert not any(row["Source"] == "OECT noise config" for row in report.errors)


def test_continuous_noise_preflight_reports_full_sequence_grid_and_ctrl_projection() -> None:
    config = _continuous_noise_config()
    limits = DashboardSafetyLimits(oect_noise_current_warning_A=1e-20)

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=limits,
    )

    row = next(item for item in report.warnings if item["Source"] == "OECT noise thermal")
    assert row["electrical fs_Hz"] == "128"
    assert row["fixed low-frequency cutoff"] == "0.001 Hz"
    assert row["sequence duration"] == "200 s"
    assert row["samples per symbol"] == "2560"
    assert row["full electrical samples"] == "25600"
    assert row["maximum raw/referenced variance factor"] == "2"
    assert row["CTRL reference gain"] == "1"


def test_full_sequence_electrical_sample_budget_blocks_launch() -> None:
    config = _continuous_noise_config()
    config["noise"]["max_electrical_sequence_samples"] = 25_599

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.errors if item["Source"] == "OECT noise config")
    assert "Full-sequence electrical-noise record" in row["Issue"]
    assert "25600 samples requested" in row["Issue"]


def test_non_psd_component_correlation_matrix_blocks_launch() -> None:
    config = _continuous_noise_config()
    config["noise"]["correlation_matrices"]["flicker"] = [
        [1.0, 0.9, 0.9],
        [0.9, 1.0, -0.9],
        [0.9, -0.9, 1.0],
    ]

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.errors if item["Source"] == "OECT noise config")
    assert "positive semidefinite" in row["Issue"]


def test_invalid_ctrl_reference_gain_blocks_launch() -> None:
    config = _continuous_noise_config()
    config["pipeline"]["ctrl_reference_gain"] = -0.1

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.errors if item["Source"] == "OECT noise config")
    assert "ctrl_reference_gain" in row["Issue"]


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("noise", "low_frequency_cutoff_Hz", 51.0, "low_frequency_cutoff_Hz"),
        ("pipeline", "symbol_period_s", 20.01, "integer number of electrical samples"),
    ],
)
def test_invalid_continuous_record_grid_blocks_launch(
    section: str,
    key: str,
    value: float,
    message: str,
) -> None:
    config = _continuous_noise_config()
    config[section][key] = value

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.errors if item["Source"] == "OECT noise config")
    assert message in row["Issue"]


def test_default_scale_release_duration_does_not_require_confirmation() -> None:
    config = _scientific_config()
    config["T_release_ms"] = 10.0
    config["burst_shape"] = "rect"
    config["pipeline"]["symbol_period_s"] = 60.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not any(row["Source"] == "Release duration vs symbol period" for row in report.warnings)
    assert not report.choice_warnings


def test_rect_release_duration_ignores_gamma_tail_parameters() -> None:
    config = _scientific_config()
    config["T_release_ms"] = 10.0
    config["burst_shape"] = "rect"
    config["gamma_shape_k"] = 200.0
    config["gamma_scale_theta"] = 10.0
    config["pipeline"]["symbol_period_s"] = 60.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    assert not any(row["Source"] == "Release duration vs symbol period" for row in report.warnings)
    assert not report.choice_warnings


def test_large_release_fraction_requires_expert_confirmation() -> None:
    config = _scientific_config()
    config["T_release_ms"] = 6_000.0
    config["burst_shape"] = "rect"
    config["pipeline"]["symbol_period_s"] = 60.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.warnings if item["Source"] == "Release duration vs symbol period")
    assert not report.has_errors
    assert report.needs_confirmation
    assert "no longer small" in row["Issue"]
    assert row["T_release/Ts"] == "0.1"


def test_release_overlap_with_isi_off_requires_structured_choice() -> None:
    config = _scientific_config()
    config["T_release_ms"] = 61_000.0
    config["burst_shape"] = "rect"
    config["pipeline"]["symbol_period_s"] = 60.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.choice_warnings if item["Source"] == "Release duration vs symbol period")
    assert not report.has_errors
    assert report.needs_confirmation
    assert row["Choice ID"] == RELEASE_OVERLAP_CHOICE_ID
    assert row["Choice required"] == "yes"
    assert row["ISI-off branch present"] == "yes"


def test_release_overlap_with_isi_on_is_acknowledge_only() -> None:
    config = _scientific_config()
    config["T_release_ms"] = 61_000.0
    config["burst_shape"] = "rect"
    config["pipeline"]["symbol_period_s"] = 60.0

    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", enable_isi=True),
        config,
        limits=_limits(),
    )

    row = next(item for item in report.warnings if item["Source"] == "Release duration vs symbol period")
    assert not report.choice_warnings
    assert row["ISI-off branch present"] == "no"


def test_release_duration_uses_effective_dynamic_symbol_period_candidates_when_relevant() -> None:
    config = _scientific_config()
    config["T_release_ms"] = 40_000.0
    config["burst_shape"] = "rect"
    config["pipeline"]["symbol_period_s"] = 60.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.choice_warnings if item["Source"] == "Release duration vs symbol period")
    assert not report.has_errors
    assert row["Choice ID"] == RELEASE_OVERLAP_CHOICE_ID
    assert row["Ts basis"] == "effective dynamic candidate"
    assert float(row["symbol_period_s"].removesuffix(" s")) < 60.0
    assert float(row["T_release/Ts"]) >= 1.0


def test_gamma_effective_tail_overlap_with_isi_off_requires_structured_choice() -> None:
    config = _scientific_config()
    config["burst_shape"] = "gamma"
    config["gamma_shape_k"] = 2.0
    config["gamma_scale_theta"] = 5.0
    config["pipeline"]["symbol_period_s"] = 30.0

    report = evaluate_launch_safety(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"), config, limits=_limits())

    row = next(item for item in report.choice_warnings if item["Source"] == "Release duration vs symbol period")
    assert not report.has_errors
    assert report.needs_confirmation
    assert row["Choice ID"] == RELEASE_OVERLAP_CHOICE_ID
    assert row["Choice required"] == "yes"
    assert row["Burst shape"] == "gamma"
    assert row["Gamma tail quantile"] == "0.99"
    assert row["Effective duration basis"] == "gamma quantile"
    assert float(row["effective_release_duration/Ts"]) >= 1.0
    assert "Gamma effective release tail" in row["Issue"]


def test_config_grid_checks_ignore_unselected_modes() -> None:
    nm_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"),
        {
            "Nm_range": {"MoSK": [10**100], "Hybrid": [5000]},
            "pipeline": {"Nm_per_symbol": 5000, "distance_um": 45},
        },
        limits=_limits(),
    )
    distance_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        {
            "lod_distances_um": {"MoSK": [1000000], "Hybrid": [45]},
            "pipeline": {"Nm_per_symbol": 5000, "distance_um": 45},
        },
        limits=_limits(),
    )
    all_report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(2,), modes=("Hybrid",), ablation="on"),
        {
            "lod_distances_um": {"ALL": [1000000]},
            "pipeline": {"Nm_per_symbol": 5000, "distance_um": 45},
        },
        limits=_limits(),
    )

    assert not nm_report.has_errors
    assert not distance_report.has_errors
    assert all_report.has_errors
    assert all_report.errors[0]["Source"] == "config lod_distances_um.ALL"


def test_config_sweep_grids_are_ignored_for_unrelated_stage_only_launch() -> None:
    report = evaluate_launch_safety(
        LaunchSpec(stage_ids=(10,), modes=("Hybrid",), ablation="both"),
        {
            "Nm_range": {"Hybrid": [10**100]},
            "lod_distances_um": {"Hybrid": [1000000]},
            "pipeline": {
                "Nm_per_symbol": 5000,
                "distance_um": 45,
                "lod_nm_max": 10**100,
            },
        },
        limits=_limits(),
    )

    assert not report.has_errors
    assert not report.needs_confirmation


def test_safety_limits_from_config_validates_relationships() -> None:
    with pytest.raises(ValueError, match="nm_hard_safety_max"):
        safety_limits_from_config(
            {
                "dashboard": {
                    "nm_warning_threshold": 1000,
                    "nm_hard_safety_max": 1000,
                }
            }
        )
    with pytest.raises(ValueError, match="distance_warning_min_um"):
        safety_limits_from_config(
            {
                "dashboard": {
                    "distance_warning_min_um": 1e-3,
                    "distance_hard_safety_min_um": 1e-3,
                }
            }
        )
    with pytest.raises(ValueError, match="oect_signal_current_hard_max_A"):
        safety_limits_from_config(
            {
                "dashboard": {
                    "oect_signal_current_warning_A": 1.0,
                    "oect_signal_current_hard_max_A": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="oect_signal_current_headroom_hard_max"):
        safety_limits_from_config(
            {
                "dashboard": {
                    "oect_signal_current_headroom_warning_fraction": 1.0,
                    "oect_signal_current_headroom_hard_max": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="release_duration_fraction_warning_threshold"):
        safety_limits_from_config(
            {
                "dashboard": {
                    "release_duration_fraction_warning_threshold": 1.1,
                }
            }
        )
    with pytest.raises(ValueError, match="gamma_release_tail_quantile"):
        safety_limits_from_config(
            {
                "dashboard": {
                    "gamma_release_tail_quantile": 1.0,
                }
            }
        )
    assert (
        safety_limits_from_config(
            {"dashboard": {"release_duration_fraction_warning_threshold": 0.2}}
        ).release_duration_fraction_warning_threshold
        == pytest.approx(0.2)
    )
    assert (
        safety_limits_from_config({"dashboard": {"gamma_release_tail_quantile": 0.95}}).gamma_release_tail_quantile
        == pytest.approx(0.95)
    )


def test_binding_peak_concentration_doubles_with_reflecting_plane() -> None:
    config = _scientific_config()
    nt_cfg = config["neurotransmitters"]["DA"]
    free_space = _instantaneous_peak_concentration_m(nm=5000, distance_um=45.0, nt_cfg=nt_cfg, config=config)

    d_eff = 4.9e-10 / 1.6**2
    distance_m = 45.0e-6
    diffusion_term = distance_m**2 / (4.0 * d_eff)
    t_peak = (-1.5 + math.sqrt(2.25 + 4.0 * 0.01 * diffusion_term)) / (2.0 * 0.01)
    expected = (
        5000
        * math.exp(-diffusion_term / t_peak - 0.01 * t_peak)
        / (0.2 * (4.0 * math.pi * d_eff * t_peak) ** 1.5)
        / (AVOGADRO * 1000.0)
    )
    assert free_space == pytest.approx(expected, rel=1e-12)

    for boundary in ("free_space", None):
        explicit = dict(config, transport={"boundary": boundary})
        assert _instantaneous_peak_concentration_m(nm=5000, distance_um=45.0, nt_cfg=nt_cfg, config=explicit) == free_space

    plane = dict(config, transport={"boundary": "reflecting_plane"})
    assert _instantaneous_peak_concentration_m(nm=5000, distance_um=45.0, nt_cfg=nt_cfg, config=plane) == 2.0 * free_space


def test_binding_regime_guard_applies_reflecting_plane_factor() -> None:
    config = _scientific_config()
    k_on = float(config["neurotransmitters"]["DA"]["k_on_M_s"])
    c_free = _instantaneous_peak_concentration_m(
        nm=5000, distance_um=45.0, nt_cfg=config["neurotransmitters"]["DA"], config=config
    )
    p_free = k_on * c_free * float(config["sim"]["dt_s"])
    limits = DashboardSafetyLimits(
        nm_warning_threshold=1_000_000,
        nm_hard_safety_max=1_000_000_000_000,
        distance_warning_threshold_um=100,
        distance_hard_safety_max_um=10_000,
        max_distance_grid_points=3,
        binding_step_probability_warning_threshold=1.2 * p_free,
        binding_step_probability_hard_max=1.5 * p_free,
    )
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on")
    source = "Binding regime DA k_on*C_peak*dt"

    free_report = evaluate_launch_safety(spec, config, limits=limits)
    assert not any(row["Source"] == source for row in free_report.errors + free_report.warnings)

    plane_config = dict(config, transport={"boundary": "reflecting_plane"})
    plane_report = evaluate_launch_safety(spec, plane_config, limits=limits)
    row = next(item for item in plane_report.errors if item["Source"] == source)
    assert row["Value"] == f"{2.0 * p_free:.6g}"
