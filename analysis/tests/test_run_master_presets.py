"""Tests for master-runner presets and configuration ownership."""

import argparse
import inspect

import pytest

from analysis import run_master
from analysis import run_final_analysis


class _FakeParser:
    def __init__(self, defaults: dict[str, object]) -> None:
        self._defaults = dict(defaults)

    def get_default(self, field: str):
        return self._defaults[field]


def _base_args(**overrides) -> argparse.Namespace:
    defaults = {
        "preset": None,
        "num_seeds": 20,
        "seed_base": 2026,
        "_seed_base_explicit": False,
        "sequence_length": 1000,
        "target_ci": 0.0,
        "min_ci_seeds": 8,
        "lod_screen_delta": 0.0,
        "parallel_modes": 1,
        "ablation": "both",
        "modes": None,
        "distances": [],
        "max_workers": None,
        "extreme_mode": False,
        "beast_mode": False,
        "channel_suite": False,
        "csk_baselines": False,
        "validate_theory": False,
        "baseline_isi": "on",
        "ts_parallel": 1,
        "studies": None,
        "lod_num_seeds": None,
        "lod_seq_len": None,
        "lod_validate_seq_len": None,
        "analytic_lod_bracket": False,
        "max_lod_validation_seeds": None,
        "max_symbol_duration_s": None,
        "progress": "inline",
        "allow_ts_exceed": None,
        "lod_distance_timeout_s": 7200.0,
        "watchdog_secs": 1800,
        "nonlod_watchdog_secs": run_master.DEFAULT_NONLOD_WATCHDOG_SECS,
        "ts_warn_only": None,
        "lod_max_nm": None,
        "lod_distance_concurrency": 8,
        "lod_distance_warmup_count": 0,
        "lod_analytic_noise": False,
        "analytic_noise_all": False,
        "guard_samples_cap": None,
        "store_calibration_stats": False,
        "ser_refine": False,
        "share_ablation_workers": False,
        "ablation_total_worker_budget": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_verify_preset_preserves_explicit_mode_and_ablation(monkeypatch) -> None:
    args = _base_args(preset="verify", modes=["Hybrid"], ablation="both")
    parser = _FakeParser(vars(_base_args()))
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])

    run_master._apply_preset_config(args, parser, ["--modes", "Hybrid", "--ablation", "both"])

    assert args.modes == ["Hybrid"]
    assert args.ablation == "both"
    assert args.parallel_modes == 1
    assert args.lod_seq_len is None


def test_verify_preset_uses_defaults_when_user_did_not_set_modes_or_ablation(monkeypatch) -> None:
    args = _base_args(preset="verify")
    parser = _FakeParser(vars(_base_args()))
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])

    run_master._apply_preset_config(args, parser, [])

    assert args.ablation == "on"
    assert args.parallel_modes == 3


def test_production_preset_keeps_production_only_lod_defaults(monkeypatch) -> None:
    args = _base_args(preset="production")
    parser = _FakeParser(vars(_base_args()))
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])

    run_master._apply_preset_config(args, parser, [])

    assert args.lod_seq_len == 600
    assert args.lod_validate_seq_len == 1000
    assert args.lod_distance_concurrency == 16
    assert args.store_calibration_stats is True


def test_production_preset_preserves_explicit_ts_safety_disables(monkeypatch) -> None:
    args = _base_args(preset="production", allow_ts_exceed=False, ts_warn_only=False)
    parser = _FakeParser(vars(_base_args()))
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])

    run_master._apply_preset_config(args, parser, ["--preset", "production", "--no-allow-ts-exceed", "--no-ts-warn-only"])

    assert args.allow_ts_exceed is False
    assert args.ts_warn_only is False
    assert args.guard_samples_cap is None


def test_run_final_child_command_forwards_explicit_negative_ts_flags(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    cli_argv = ["--preset", "production", "--no-allow-ts-exceed", "--no-ts-warn-only"]
    args = parser.parse_args(cli_argv)

    finalized = run_master.finalize_execution_args(args, parser, cli_argv)
    cmd = run_master._build_run_final_cmd_for_mode(finalized, "Hybrid", use_ctrl=True)

    assert "--no-allow-ts-exceed" in cmd
    assert "--allow-ts-exceed" not in cmd
    assert "--no-ts-warn-only" in cmd
    assert "--ts-warn-only" not in cmd


def test_run_final_child_command_forwards_explicit_guard_sample_cap(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    cli_argv = ["--guard-samples-cap", "12345"]
    args = parser.parse_args(cli_argv)

    finalized = run_master.finalize_execution_args(args, parser, cli_argv)
    cmd = run_master._build_run_final_cmd_for_mode(finalized, "Hybrid", use_ctrl=True)

    assert cmd.count("--guard-samples-cap") == 1
    cap_idx = cmd.index("--guard-samples-cap")
    assert cmd[cap_idx + 1] == "12345.0"


def test_seed_base_child_forwarding_and_fingerprint_are_opt_in(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()

    default_args = run_master.finalize_execution_args(parser.parse_args([]), parser, [])
    default_cmd = run_master._build_run_final_cmd_for_mode(default_args, "Hybrid", use_ctrl=True)
    default_payload = run_master._build_run_fingerprint_payload(default_args)

    explicit_argv = ["--seed-base", "123456"]
    explicit_args = run_master.finalize_execution_args(parser.parse_args(explicit_argv), parser, explicit_argv)
    explicit_cmd = run_master._build_run_final_cmd_for_mode(explicit_args, "Hybrid", use_ctrl=True)
    explicit_payload = run_master._build_run_fingerprint_payload(explicit_args)

    assert "--seed-base" not in default_cmd
    assert "seed_base" not in default_payload
    assert default_args.correlation_mode == "legacy"
    assert explicit_cmd[explicit_cmd.index("--seed-base") + 1] == "123456"
    assert explicit_payload["seed_base"] == 123456


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("fixed-rho", "legacy"), ("calibration-rho", "measured")],
)
def test_run_master_correlation_mode_aliases_are_canonicalized(monkeypatch, alias: str, canonical: str) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()

    args = run_master.finalize_execution_args(
        parser.parse_args(["--correlation-mode", alias]),
        parser,
        ["--correlation-mode", alias],
    )
    cmd = run_master._build_run_final_cmd_for_mode(args, "Hybrid", use_ctrl=True)

    assert args.correlation_mode == canonical
    assert cmd[cmd.index("--correlation-mode") + 1] == canonical


def test_stage9_ts_parallel_defaults_to_cpu_auto(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    monkeypatch.setattr(run_master, "detect_cpu_profile", lambda: object())
    monkeypatch.setattr(
        run_master,
        "recommended_stage9_ts_parallel",
        lambda profile, mode, custom_workers=None: 7,
    )
    parser = run_master.build_argument_parser()
    cli_argv = ["--run-stages", "9"]

    finalized = run_master.finalize_execution_args(parser.parse_args(cli_argv), parser, cli_argv)

    assert finalized.ts_parallel == 7


def test_stage9_ts_parallel_preserves_explicit_integer(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    cli_argv = ["--run-stages", "9", "--ts-parallel", "16"]

    finalized = run_master.finalize_execution_args(parser.parse_args(cli_argv), parser, cli_argv)

    assert finalized.ts_parallel == 16


def test_non_stage9_ts_parallel_auto_resolves_to_sequential(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    cli_argv = ["--run-stages", "10"]

    finalized = run_master.finalize_execution_args(parser.parse_args(cli_argv), parser, cli_argv)

    assert finalized.ts_parallel == 1


def test_run_final_child_command_forwards_lod_distance_parallel_knobs(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    default_args = parser.parse_args([])

    assert default_args.lod_distance_warmup_count == 0

    cli_argv = [
        "--lod-distance-concurrency",
        "12",
        "--lod-distance-warmup-count",
        "2",
    ]
    args = parser.parse_args(cli_argv)
    finalized = run_master.finalize_execution_args(args, parser, cli_argv)
    cmd = run_master._build_run_final_cmd_for_mode(finalized, "Hybrid", use_ctrl=True)

    assert cmd[cmd.index("--lod-distance-concurrency") + 1] == "12"
    assert cmd[cmd.index("--lod-distance-warmup-count") + 1] == "2"
    run_final_args = run_final_analysis.parse_arguments([
        "--lod-distance-concurrency",
        "12",
        "--lod-distance-warmup-count",
        "2",
    ])
    assert run_final_args.lod_distance_warmup_count == 2


def test_production_mixed_data_and_post_stages_preserves_child_data_scope(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    cli_argv = ["--run-stages", "1,2,3,8,10,11", "--preset", "production"]
    args = parser.parse_args(cli_argv)

    finalized = run_master.finalize_execution_args(args, parser, cli_argv)

    assert finalized._run_stage_set == {1, 2, 3, 8, 10, 11}
    assert finalized._run_stage_spec_data == "1,2,3"
    assert finalized.channel_suite is True
    assert finalized.validate_theory is True


def test_run_final_child_command_forwards_ablation_parallel_flag(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    args = parser.parse_args(["--ablation-parallel"])

    finalized = run_master.finalize_execution_args(args, parser, ["--ablation-parallel"])
    cmd = run_master._build_run_final_cmd_for_mode(finalized, "Hybrid", use_ctrl=True)

    assert "--ablation-parallel" in cmd


def test_channel_suite_commands_use_physical_profile_semantics(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    cli_argv = ["--run-stages", "2", "--modes", "MoSK", "CSK", "Hybrid"]
    args = parser.parse_args(cli_argv)
    finalized = run_master.finalize_execution_args(args, parser, cli_argv)

    commands = run_master._build_channel_suite_commands(finalized, ["MoSK", "CSK", "Hybrid"])

    def flag_value(command: list[str], flag: str) -> str | None:
        if flag not in command:
            return None
        idx = command.index(flag)
        return command[idx + 1] if idx + 1 < len(command) else None

    mode_variant_pairs = {
        (flag_value(command, "--mode"), flag_value(command, "--variant"))
        for command in commands
    }

    assert ("MoSK", "single_physical") not in mode_variant_pairs
    assert ("Hybrid", "single_physical") not in mode_variant_pairs
    assert ("CSK", "single_physical") in mode_variant_pairs
    assert ("MoSK", "dual_physical") in mode_variant_pairs
    assert ("Hybrid", "dual_physical") in mode_variant_pairs

    hybrid_dual = [
        command for command in commands
        if flag_value(command, "--mode") == "Hybrid"
        and flag_value(command, "--variant") == "dual_physical"
    ]
    assert len(hybrid_dual) == 1
    assert flag_value(hybrid_dual[0], "--channel-profile") == "dual"
    assert "--no-ctrl" in hybrid_dual[0]
    assert flag_value(hybrid_dual[0], "--csk-dual") == "on"

    csk_single = [
        command for command in commands
        if flag_value(command, "--mode") == "CSK"
        and flag_value(command, "--variant") == "single_physical"
    ]
    assert len(csk_single) == 1
    assert flag_value(csk_single[0], "--channel-profile") == "single"
    assert flag_value(csk_single[0], "--csk-target") == "DA"
    assert flag_value(csk_single[0], "--csk-dual") == "off"


def test_finalize_ablation_csvs_failure_paths_close_finalize_subtask() -> None:
    source = inspect.getsource(run_master.main)

    assert '_safe_close_progress(pm, overall, sub, "finalize_ablation_csvs")' in source
    assert "len(finalized_modes) == len(mode_list)" in source
    assert '"finalize_ablation_csvs",\n                        reason="cancelled"' in source


def test_master_parser_and_child_command_forward_analytic_noise_flags(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    default_args = parser.parse_args([])

    assert default_args.lod_analytic_noise is False
    assert default_args.analytic_noise_all is False

    cli_argv = ["--lod-analytic-noise", "--analytic-noise-all"]
    args = parser.parse_args(cli_argv)
    finalized = run_master.finalize_execution_args(args, parser, cli_argv)
    cmd = run_master._build_run_final_cmd_for_mode(finalized, "Hybrid", use_ctrl=True)

    mode_args = argparse.Namespace()
    for key, value in vars(finalized).items():
        setattr(mode_args, key, value)

    assert mode_args.lod_analytic_noise is True
    assert mode_args.analytic_noise_all is True
    assert "--lod-analytic-noise" in cmd
    assert "--analytic-noise-all" in cmd


def test_run_fingerprint_changes_when_execution_relevant_flags_change() -> None:
    args_a = _base_args(studies="sensitivity", max_workers=8, channel_suite=False)
    args_b = _base_args(studies="capacity", max_workers=8, channel_suite=False)
    args_c = _base_args(studies="sensitivity", max_workers=12, channel_suite=False)

    assert run_master._get_run_fingerprint(args_a) != run_master._get_run_fingerprint(args_b)
    assert run_master._get_run_fingerprint(args_a) != run_master._get_run_fingerprint(args_c)


def test_child_max_workers_splits_total_budget_across_parallel_ctrl_branches() -> None:
    args = _base_args(max_workers=16, ablation_total_worker_budget=True)
    args._concurrent_ablation_branches = 2

    assert run_master._child_max_workers(args, num_modes=1) == 8
    assert run_master._child_max_workers(args, num_modes=2) == 4


def test_child_max_workers_keeps_per_branch_budget_when_total_budget_disabled() -> None:
    args = _base_args(max_workers=16, ablation_total_worker_budget=False)
    args._concurrent_ablation_branches = 2

    assert run_master._child_max_workers(args, num_modes=1) == 16
    assert run_master._child_max_workers(args, num_modes=2) == 8


def test_resolve_launch_state_from_cli_argv_captures_exact_snapshot(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])

    state = run_master.resolve_launch_state_from_cli_argv(
        [
            "--run-stages",
            "1,8",
            "--modes",
            "Hybrid",
            "--ablation",
            "on",
            "--num-seeds",
            "6",
            "--sequence-length",
            "400",
            "--config",
            str(run_master.DEFAULT_CONFIG_PATH),
        ]
    )

    snapshot = state.get("_launch_snapshot")
    assert isinstance(snapshot, dict)
    assert isinstance(state.get("_fingerprint"), str) and state["_fingerprint"]
    assert snapshot["resolved_args"]["run_stages"] == "1,8"
    assert snapshot["resolved_args"]["modes"] == "Hybrid"
    assert snapshot["resolved_args"]["ablation"] == "on"
    assert snapshot["resolved_selection"]["stage_ids"] == [1, 8]
    assert snapshot["resolved_selection"]["modes"] == ["Hybrid"]
    assert snapshot["config"]["resolved_path"] == str(run_master.DEFAULT_CONFIG_PATH)
    assert isinstance(snapshot["config"].get("sha256"), str) and snapshot["config"]["sha256"]
    assert isinstance(snapshot["config"].get("raw_config"), dict)


def test_run_final_extra_args_override_namespace_for_shared_pool_path() -> None:
    args = _base_args()
    args.mode = "Hybrid"
    args.use_ctrl = True
    args.max_workers = 8
    args.lod_debug = False

    run_master._apply_run_final_extra_arg_overrides(
        args,
        "--lod-debug --max-workers 5",
        run_final_analysis.parse_arguments,
    )

    assert args.lod_debug is True
    assert args.max_workers == 5


def test_shared_pool_namespace_hydration_preserves_child_derived_args() -> None:
    args = _base_args(
        distances=["MoSK=25,45,65", "CSK=25,45,65", "Hybrid=25,45,65"],
        nm_grid_csk="1000,2000,4000",
    )

    run_master._hydrate_run_final_namespace(args, run_final_analysis.parse_arguments)

    assert args.distances_by_mode == {
        "MoSK": [25, 45, 65],
        "CSK": [25, 45, 65],
        "Hybrid": [25, 45, 65],
    }
    assert args.cli_nm_overrides == {"CSK": [1000, 2000, 4000]}
    assert args.noise_only_seeds == 8
    assert args.noise_only_seq_len == 200
    assert args.skip_noise_sweep is False


def test_build_run_state_header_captures_config_snapshot(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "custom.yaml"
    config_path.write_text("pipeline:\n  distance_um: 25\n", encoding="utf-8")
    args = _base_args(config=str(config_path), preset="production", studies="capacity")
    args._run_stage_set = {1, 2, 10}
    args._modes_list = ["Hybrid"]
    header = run_master._build_run_state_header(args, cli_argv=["--config", str(config_path), "--preset", "production"])

    assert header["_state_schema"] == run_master.RUN_MASTER_STATE_SCHEMA
    snapshot = header["_launch_snapshot"]
    assert snapshot["config"]["resolved_path"] == str(config_path)
    assert snapshot["config"]["sha256"]
    assert snapshot["resolved_args"]["preset"] == "production"
    assert snapshot["resolved_selection"]["stage_ids"] == [1, 2, 10]
    assert snapshot["resolved_selection"]["modes"] == ["Hybrid"]
    assert snapshot["fingerprint_payload"]["_config_sha256"] == snapshot["config"]["sha256"]


def test_master_transcript_metadata_includes_selected_stage_ids() -> None:
    args = _base_args(progress="rich", preset="verify")
    args._run_stage_set = {9, 1}
    args._modes_list = ["Hybrid"]

    metadata = run_master._build_master_transcript_metadata(args)

    assert metadata["stage_ids"] == [1, 9]
    assert metadata["modes"] == ["Hybrid"]
    assert metadata["progress"] == "rich"
    assert metadata["preset"] == "verify"


def test_finalize_execution_args_defaults_to_all_modes_without_legacy_mode_field(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    args = parser.parse_args([])

    assert hasattr(args, "mode") is False

    finalized = run_master.finalize_execution_args(args, parser, [])

    assert finalized._modes_list == ["MoSK", "CSK", "Hybrid"]
    assert finalized.modes == "all"


def test_finalize_execution_args_rejects_invalid_distance_override(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    args = parser.parse_args(["--run-stages", "1", "--distances", "Hybrid=25.5"])

    try:
        run_master.finalize_execution_args(args, parser, ["--run-stages", "1", "--distances", "Hybrid=25.5"])
    except ValueError as exc:
        assert "integer" in str(exc)
    else:
        raise AssertionError("Expected invalid fractional data-stage distance to fail")


def test_finalize_execution_args_rejects_invalid_nm_grid(monkeypatch) -> None:
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    args = parser.parse_args(["--nm-grid", "100,100.5"])

    try:
        run_master.finalize_execution_args(args, parser, ["--nm-grid", "100,100.5"])
    except ValueError as exc:
        assert "Invalid --nm-grid" in str(exc)
    else:
        raise AssertionError("Expected invalid Nm grid to fail")
