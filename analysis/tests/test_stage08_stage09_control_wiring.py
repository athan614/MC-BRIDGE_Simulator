"""Tests for suite-owned controls across Stages 08-10 and expert CLI passthrough."""

from pathlib import Path
import shlex
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis.stages import stage08_sensitivity, stage09_ts_suite, stage09_ts_sweep
from analysis.stages.shared import parse_stage_extra_args, stage_raw_cli_enabled
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import RNG_STREAM_SCHEMA_VERSION


def _model_versions() -> dict[str, str]:
    return {
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
    }


class _Stage08Context:
    def __init__(self, args: SimpleNamespace) -> None:
        self.args = args
        self.commands: list[list[str]] = []

    def has_step(self, step_key: str) -> bool:
        return step_key == "study_sensitivity"

    def ensure_not_cancelled(self, step_key: str, message: str) -> None:
        return

    def step_done(self, step_key: str) -> bool:
        return False

    def run_command(self, step_key: str, cmd: list[str], cancel_message: str | None = None) -> int:
        self.commands.append(list(cmd))
        return 0

    def mark_done(self, step_key: str) -> None:
        return

    def complete_step(self, step_key: str) -> None:
        return


def test_stage08_execute_propagates_logdir_and_fsync_flags() -> None:
    args = SimpleNamespace(
        progress="rich",
        resume=False,
        reset=False,
        recalibrate=False,
        freeze_calibration=False,
        point_workers=None,
        logdir=Path("results/logs/custom"),
        no_log=False,
        fsync_logs=True,
        stage8_extra_args="",
    )
    context = _Stage08Context(args)

    stage08_sensitivity.execute(context, backend=None)

    assert context.commands
    command = context.commands[0]
    assert "--logdir" in command
    assert Path(command[command.index("--logdir") + 1]) == Path("results/logs/custom")
    assert "--fsync-logs" in command
    assert "--no-log" not in command


def test_stage08_execute_propagates_no_log_flag_without_logdir() -> None:
    args = SimpleNamespace(
        progress="rich",
        resume=False,
        reset=False,
        recalibrate=False,
        freeze_calibration=False,
        point_workers=None,
        logdir=Path("results/logs/custom"),
        no_log=True,
        fsync_logs=True,
        stage8_extra_args="",
    )
    context = _Stage08Context(args)

    stage08_sensitivity.execute(context, backend=None)

    command = context.commands[0]
    assert "--no-log" in command
    assert "--logdir" not in command
    assert "--fsync-logs" not in command


def _stage09_context(
    *,
    no_log: bool,
    fsync_logs: bool,
    anchor_nm_policy: str | None = "fixed",
    fixed_nm: float | None = float(stage09_ts_suite.STAGE09_NM),
    ts_grid: str | None = "1x,2x",
):
    return SimpleNamespace(
        args=SimpleNamespace(
            ablation="on",
            anchor_nm_policy=anchor_nm_policy,
            correlation_mode="measured",
            distances=(),
            fixed_nm=fixed_nm,
            resume=False,
            reset=False,
            progress="rich",
            logdir=Path("results/logs/custom"),
            no_log=no_log,
            fsync_logs=fsync_logs,
            stage9_extra_args="",
            ts_grid=ts_grid,
        ),
        mode_list=["Hybrid"],
        isi_states=[False],
        use_isi_suffix=False,
    )


def test_stage09_ts_jobs_propagate_logdir_and_fsync_flags() -> None:
    jobs, _ = stage09_ts_suite._build_ts_jobs(
        _stage09_context(no_log=False, fsync_logs=True),
        backend=None,
        stage09_parts_dir=Path("results/data/stage09_parts"),
    )

    assert jobs
    command = jobs[0]
    assert "--anchor-nm-policy" in command
    assert command[command.index("--anchor-nm-policy") + 1] == "cli"
    assert "--nm" in command
    assert "--correlation-mode" in command
    assert command[command.index("--correlation-mode") + 1] == "measured"
    assert "--logdir" in command
    assert Path(command[command.index("--logdir") + 1]) == Path("results/logs/custom")
    assert "--fsync-logs" in command
    assert "--no-log" not in command


def test_stage09_ts_suite_default_correlation_mode_is_legacy() -> None:
    args = stage09_ts_suite.build_argument_parser().parse_args([])

    assert args.correlation_mode == "legacy"


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("fixed-rho", "legacy"), ("calibration-rho", "measured")],
)
def test_stage09_parsers_accept_correlation_mode_aliases(alias: str, canonical: str) -> None:
    suite_args = stage09_ts_suite.build_argument_parser().parse_args(["--correlation-mode", alias])
    sweep_args = stage09_ts_sweep._parse_args(["--correlation-mode", alias])

    assert suite_args.correlation_mode == canonical
    assert sweep_args.correlation_mode == canonical


def test_stage09_ts_jobs_propagate_no_log_flag_without_logdir() -> None:
    jobs, _ = stage09_ts_suite._build_ts_jobs(
        _stage09_context(no_log=True, fsync_logs=True),
        backend=None,
        stage09_parts_dir=Path("results/data/stage09_parts"),
    )

    command = jobs[0]
    assert "--no-log" in command
    assert "--correlation-mode" in command
    assert command[command.index("--correlation-mode") + 1] == "measured"
    assert "--logdir" not in command
    assert "--fsync-logs" not in command


def test_stage09_ts_jobs_reject_invalid_ts_grid() -> None:
    context = _stage09_context(no_log=False, fsync_logs=False)
    context.args.ts_grid = "bad"

    with pytest.raises(ValueError, match="invalid multiplier"):
        stage09_ts_suite._build_ts_jobs(
            context,
            backend=None,
            stage09_parts_dir=Path("results/data/stage09_parts"),
        )


def test_stage09_ts_jobs_preserve_child_defaults_when_suite_omits_overrides() -> None:
    context = _stage09_context(
        no_log=False,
        fsync_logs=False,
        anchor_nm_policy=None,
        fixed_nm=None,
        ts_grid=None,
    )

    jobs, _ = stage09_ts_suite._build_ts_jobs(
        context,
        backend=None,
        stage09_parts_dir=Path("results/data/stage09_parts"),
    )

    expected_grid = [f"{value:g}x" for value in stage09_ts_sweep._parse_ts_grid(stage09_ts_sweep.DEFAULT_TS_GRID)]
    assert len(jobs) == len(expected_grid)
    assert [cmd[cmd.index("--ts-grid") + 1] for cmd in jobs] == expected_grid
    assert "--anchor-nm-policy" not in jobs[0]
    assert "--nm" not in jobs[0]


def test_stage09_ts_jobs_infer_fixed_policy_from_explicit_fixed_nm() -> None:
    context = _stage09_context(
        no_log=False,
        fsync_logs=False,
        anchor_nm_policy=None,
        fixed_nm=15000.0,
        ts_grid="1x",
    )

    jobs, _ = stage09_ts_suite._build_ts_jobs(
        context,
        backend=None,
        stage09_parts_dir=Path("results/data/stage09_parts"),
    )

    command = jobs[0]
    assert "--anchor-nm-policy" in command
    assert command[command.index("--anchor-nm-policy") + 1] == "cli"
    assert "--nm" in command
    assert command[command.index("--nm") + 1] == "15000"


class _Stage09MergeContext:
    def __init__(self, args: SimpleNamespace, results_dir: Path) -> None:
        self.args = args
        self.results_dir = results_dir
        self.commands: list[list[str]] = []

    def run_command(self, step_key: str, cmd: list[str]) -> int:
        self.commands.append(list(cmd))
        return 0


def test_stage09_merge_replot_propagates_logdir_and_fsync_flags(tmp_path: Path) -> None:
    stage09_parts_dir = tmp_path / "stage09_parts"
    stage09_parts_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Ts_multiplier": 1.0,
                "symbol_period_s": 1.0,
                "snr_db": 12.0,
                "correlation_mode": "measured",
                **_model_versions(),
            }
        ]
    ).to_csv(
        stage09_parts_dir / "snr_vs_ts_hybrid_ts1x.csv",
        index=False,
    )
    args = _stage09_context(no_log=False, fsync_logs=True).args
    args.ts_grid = "1x"
    context = _Stage09MergeContext(args, tmp_path)

    stage09_ts_suite._merge_stage09_outputs(
        context,
        backend=None,
        group_specs=[
            {
                "mode": "Hybrid",
                "base_suffix": "",
                "ts_suffixes": ["_ts1x"],
                "use_ctrl": True,
                "dist": None,
                "enable_isi": False,
            }
        ],
        stage09_parts_dir=stage09_parts_dir,
    )

    assert context.commands
    command = context.commands[0]
    assert "--logdir" in command
    assert Path(command[command.index("--logdir") + 1]) == Path("results/logs/custom")
    assert "--fsync-logs" in command
    assert "--no-log" not in command


def test_stage09_ts_jobs_prefer_master_correlation_mode_over_stage9_passthrough() -> None:
    context = _stage09_context(no_log=False, fsync_logs=False)
    context.args.correlation_mode = "measured"
    context.args.stage9_extra_args = "--correlation-mode legacy --detector-mode raw"

    jobs, _ = stage09_ts_suite._build_ts_jobs(
        context,
        backend=None,
        stage09_parts_dir=Path("results/data/stage09_parts"),
    )

    command = jobs[0]
    assert command.count("--correlation-mode") == 1
    assert command[command.index("--correlation-mode") + 1] == "measured"
    assert "--detector-mode" in command


def test_stage09_passthrough_correlation_mode_can_override_default_master_legacy() -> None:
    context = _stage09_context(no_log=False, fsync_logs=False)
    context.args.correlation_mode = "legacy"
    context.args.stage9_extra_args = "--correlation-mode calibration-rho --detector-mode raw"

    jobs, _ = stage09_ts_suite._build_ts_jobs(
        context,
        backend=None,
        stage09_parts_dir=Path("results/data/stage09_parts"),
    )

    command = jobs[0]
    assert command.count("--correlation-mode") == 1
    assert command[command.index("--correlation-mode") + 1] == "measured"
    assert "--detector-mode" in command


def test_stage09_merge_ignores_mismatched_correlation_mode(tmp_path: Path) -> None:
    stage09_parts_dir = tmp_path / "stage09_parts"
    stage09_parts_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Ts_multiplier": 1.0,
                "symbol_period_s": 1.0,
                "snr_db": 12.0,
                "correlation_mode": "legacy",
                **_model_versions(),
            }
        ]
    ).to_csv(stage09_parts_dir / "snr_vs_ts_hybrid_ts1x.csv", index=False)
    args = _stage09_context(no_log=False, fsync_logs=False).args
    args.correlation_mode = "measured"
    args.ts_grid = "1x"
    context = _Stage09MergeContext(args, tmp_path)

    combined = stage09_ts_suite._merge_stage09_outputs(
        context,
        backend=None,
        group_specs=[
            {
                "mode": "Hybrid",
                "base_suffix": "",
                "ts_suffixes": ["_ts1x"],
                "use_ctrl": True,
                "dist": None,
                "enable_isi": False,
            }
        ],
        stage09_parts_dir=stage09_parts_dir,
    )

    assert combined == {}
    assert context.commands == []
    assert not (tmp_path / "data" / "snr_vs_ts_hybrid.csv").exists()


def test_stage_specific_expert_cli_is_enabled_for_dashboard_passthrough_stages() -> None:
    assert stage_raw_cli_enabled(8) is True
    assert stage_raw_cli_enabled(9) is True
    assert stage_raw_cli_enabled(10) is True
    assert stage_raw_cli_enabled(11) is True
    assert stage_raw_cli_enabled(6) is False


def test_stage8_expert_cli_rejects_suite_owned_flags() -> None:
    with pytest.raises(ValueError, match="Stage 8 expert CLI cannot override suite-owned flags"):
        parse_stage_extra_args("--point-workers 4", 8)


def test_stage9_expert_cli_rejects_suite_owned_flags() -> None:
    with pytest.raises(ValueError, match="Stage 9 expert CLI cannot override suite-owned flags"):
        parse_stage_extra_args("--ts-grid 1x,2x --nm 12000 --distance-um 8", 9)


def test_stage10_expert_cli_rejects_suite_owned_flags() -> None:
    with pytest.raises(ValueError, match="Stage 10 expert CLI cannot override suite-owned flags"):
        parse_stage_extra_args("--modes Hybrid --samples 32", 10)


def test_stage10_expert_cli_accepts_capacity_controls() -> None:
    assert parse_stage_extra_args("--samples 16 --mc 32 --target-ser 0.05 --force", 10) == [
        "--samples",
        "16",
        "--mc",
        "32",
        "--target-ser",
        "0.05",
        "--force",
    ]


def test_stage09_direct_cli_bridge_routes_suite_owned_flags_into_stage9_extra_args() -> None:
    bridged = stage09_ts_suite._bridge_stage09_cli_args(
        [
            "--progress",
            "rich",
            "--stage9-extra-args",
            "--detector-mode raw",
            "--anchor-nm-policy",
            "calibrate",
            "--ts-grid",
            "1x,2x",
        ]
    )

    assert "--anchor-nm-policy" not in bridged
    assert "--ts-grid" not in bridged
    assert bridged[:2] == ["--progress", "rich"]
    assert bridged.count("--stage9-extra-args") == 1
    extra_args = bridged[bridged.index("--stage9-extra-args") + 1]
    assert shlex.split(extra_args) == [
        "--detector-mode",
        "raw",
        "--anchor-nm-policy",
        "calibrate",
        "--ts-grid",
        "1x,2x",
    ]


def test_stage09_direct_cli_bridge_supports_nm_alias() -> None:
    bridged = stage09_ts_suite._bridge_stage09_cli_args(["--nm", "12000"])

    assert bridged == ["--stage9-extra-args", "--fixed-nm 12000"]


def test_stage09_direct_cli_bridge_preserves_top_level_correlation_mode() -> None:
    bridged = stage09_ts_suite._bridge_stage09_cli_args(["--correlation-mode", "legacy", "--run-stages", "9"])

    assert bridged == ["--correlation-mode", "legacy", "--run-stages", "9"]


def test_unsupported_stage_expert_cli_is_rejected() -> None:
    with pytest.raises(ValueError, match="Stage 12 does not support expert child CLI passthrough"):
        parse_stage_extra_args("--foo bar", 12)


def test_stage09_cli_bridge_preserves_suite_owned_controls() -> None:
    bridged = stage09_ts_suite._bridge_stage09_cli_args(
        ["--ts-grid", "1x,2x,4x", "--fixed-nm", "15000", "--anchor-nm-policy", "fixed", "--run-stages", "9"]
    )

    assert "--stage9-extra-args" in bridged
    raw = bridged[bridged.index("--stage9-extra-args") + 1]
    settings = stage09_ts_suite._stage09_suite_settings(SimpleNamespace(stage9_extra_args=raw))

    assert settings["ts_grid_spec"] == "1x,2x,4x"
    assert settings["anchor_nm_policy"] == "fixed"
    assert settings["fixed_nm"] == 15000.0
    assert settings["passthrough_args"] == []


def test_stage09_cli_bridge_accepts_nm_alias() -> None:
    bridged = stage09_ts_suite._bridge_stage09_cli_args(["--nm", "12345", "--run-stages", "9"])

    assert "--stage9-extra-args" in bridged
    raw = bridged[bridged.index("--stage9-extra-args") + 1]
    settings = stage09_ts_suite._stage09_suite_settings(SimpleNamespace(stage9_extra_args=raw))

    assert settings["fixed_nm"] == 12345.0
