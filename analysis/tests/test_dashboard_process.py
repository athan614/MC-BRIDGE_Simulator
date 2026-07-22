"""Tests for dashboard command construction, persistence, and process control."""

from dataclasses import replace
import json
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from analysis.common.log_utils import utf8_child_env
from analysis.dashboard import process, workspace
from analysis.dashboard.process import LaunchSpec, build_command, build_resume_comparison_context, detect_resume_candidate_paths, read_log, tail_log
from analysis.dashboard.state_paths import DASHBOARD_STATE_DIR_ENV


def _configure_dashboard_state_paths(monkeypatch, tmp_path: Path) -> Path:
    results_dir = tmp_path / "results"
    run_state_dir = results_dir / "dashboard" / "state"
    logs_dir = results_dir / "logs"
    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "RUN_STATE_DIR", run_state_dir)
    monkeypatch.setattr(process, "DASHBOARD_SESSION_DIR", run_state_dir / "sessions")
    monkeypatch.setattr(process, "LAUNCH_DETAIL_BLOB_DIR", run_state_dir / "launch_blobs")
    monkeypatch.setattr(process, "ACTIVE_RUN_MANIFEST", run_state_dir / "active_run.json")
    monkeypatch.setattr(process, "ACTIVE_RUN_LOCK", run_state_dir / "active_run.lock")
    monkeypatch.setattr(process, "LOGS_DIR", logs_dir)
    return process.ACTIVE_RUN_MANIFEST


def test_dashboard_state_dir_env_isolates_manifest_sessions_and_cleanup(monkeypatch, tmp_path: Path) -> None:
    default_state_dir = tmp_path / "default-results" / "dashboard" / "state"
    isolated_state_dir = tmp_path / "isolated-dashboard-state"
    monkeypatch.setenv(DASHBOARD_STATE_DIR_ENV, str(isolated_state_dir))
    monkeypatch.setattr(process, "RUN_STATE_DIR", default_state_dir)
    monkeypatch.setattr(process, "DASHBOARD_SESSION_DIR", default_state_dir / "sessions")
    monkeypatch.setattr(process, "LAUNCH_DETAIL_BLOB_DIR", default_state_dir / "launch_blobs")
    monkeypatch.setattr(process, "ACTIVE_RUN_MANIFEST", default_state_dir / "active_run.json")
    monkeypatch.setattr(process, "ACTIVE_RUN_LOCK", default_state_dir / "active_run.lock")

    process.persist_dashboard_ui_state({"selected_dashboard_page": "Run setup"})
    process._write_dashboard_session_record({"session_id": "session-1"})
    cleanup_manifest = process._write_cleanup_manifest(
        "launch-1",
        LaunchSpec(stage_ids=(1,), clean_paths=("results/data/example.csv",)),
    )

    assert (isolated_state_dir / "active_run.json").exists()
    assert (isolated_state_dir / "active_run.lock").exists()
    assert (isolated_state_dir / "sessions" / "dashboard_session_session-1.json").exists()
    assert cleanup_manifest == isolated_state_dir / "sessions" / "cleanup_launch-1.json"
    assert not default_state_dir.exists()


def test_core_dashboard_launch_stays_on_core_runner() -> None:
    spec = LaunchSpec(
        stage_ids=(1, 2, 4),
        modes=("CSK",),
        ablation="on",
        enable_isi=False,
        progress="tqdm",
        num_seeds=5,
        sequence_length=300,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_core_stages.py"
    assert "--with-ctrl" in command
    assert "--disable-isi" in command
    assert "--ablation" not in command
    assert "--baseline-isi" not in command


def test_launch_spec_defaults_to_isi_off_for_core_runner() -> None:
    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on"))

    assert "--disable-isi" in command
    assert "--enable-isi" not in command


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("target_ci", float("nan"), "Target CI"),
        ("target_ci", float("inf"), "Target CI"),
        ("target_ci", -0.01, "Target CI"),
        ("target_ci", 1.000001, "Target CI"),
        ("guard_factor", float("nan"), "Guard factor"),
        ("guard_factor", -1.0, "Guard factor"),
        ("seed_base", -1, "Seed base"),
        ("lod_seq_len", 0, "LoD search"),
        ("lod_validate_seq_len", -1, "LoD validation"),
    ),
)
def test_build_command_rejects_invalid_numeric_overrides(field: str, value: object, message: str) -> None:
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on")
    spec = replace(spec, **{field: value})

    with pytest.raises(ValueError, match=message):
        build_command(spec)


def test_build_command_omits_target_ci_when_no_dashboard_override() -> None:
    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", target_ci=None))

    assert "--target-ci" not in command


def test_build_command_omits_seed_base_when_not_randomized() -> None:
    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", seed_base=None))

    assert "--seed-base" not in command


def test_build_command_forwards_randomized_seed_base() -> None:
    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", seed_base=123456))

    assert "--seed-base" in command
    assert command[command.index("--seed-base") + 1] == "123456"


def test_build_command_preserves_explicit_zero_target_ci_for_core_runner(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "streamlit", raising=False)

    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", target_ci=0.0))

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_core_stages.py"
    assert "--target-ci" in command
    assert command[command.index("--target-ci") + 1] == "0"


def test_build_command_accepts_probability_scale_target_ci_endpoint() -> None:
    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", target_ci=1.0))

    assert "--target-ci" in command
    assert command[command.index("--target-ci") + 1] == "1"


def test_build_command_uses_spec_target_ci_and_ignores_live_dashboard_state(monkeypatch) -> None:
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", target_ci=0.125)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(session_state={"launch_target_ci": ""}))

    first_command = build_command(spec)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(session_state={"launch_target_ci": "0"}))
    second_command = build_command(spec)

    assert first_command == second_command
    assert "--target-ci" in first_command
    assert first_command[first_command.index("--target-ci") + 1] == "0.125"


def test_atomic_json_writer_creates_and_replaces_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "cleanup.json"

    process._atomic_write_json(manifest_path, {"paths": ["old"], "include_related": False})
    process._atomic_write_json(manifest_path, {"paths": ["new"], "include_related": True})

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {
        "include_related": True,
        "paths": ["new"],
    }
    assert not list(tmp_path.glob(".cleanup.json.*.tmp"))


def test_write_cleanup_manifest_uses_atomic_json_writer(monkeypatch, tmp_path: Path) -> None:
    _configure_dashboard_state_paths(monkeypatch, tmp_path)
    calls: list[tuple[Path, dict[str, object]]] = []

    def fake_atomic_write_json(path: Path, payload: dict[str, object]) -> None:
        calls.append((path, payload))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(process, "_atomic_write_json", fake_atomic_write_json)

    manifest_path = process._write_cleanup_manifest(
        "launch-1",
        LaunchSpec(
            stage_ids=(1,),
            modes=("Hybrid",),
            ablation="on",
            clean_paths=(tmp_path / "results" / "cache" / "Hybrid",),
            clean_include_related=True,
        ),
    )

    assert manifest_path == process.DASHBOARD_SESSION_DIR / "cleanup_launch-1.json"
    assert len(calls) == 1
    assert calls[0][0] == manifest_path
    assert calls[0][1]["paths"] == [str(tmp_path / "results" / "cache" / "Hybrid")]
    assert calls[0][1]["include_related"] is True


def test_launch_background_process_drops_parent_config_env_when_spec_uses_default(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _configure_dashboard_state_paths(monkeypatch, tmp_path)
    monkeypatch.setenv(process.CONFIG_ENV_VAR, str(tmp_path / "external.yaml"))
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    monkeypatch.setattr(process, "_capture_process_create_time", lambda pid: 123.0)
    monkeypatch.setattr(process, "active_run_is_running", lambda active_run: True)
    captured: dict[str, dict[str, str]] = {}

    class FakePopen:
        pid = 4321

        def __init__(self, *args, **kwargs):
            captured["env"] = dict(kwargs.get("env") or {})

    monkeypatch.setattr(process.subprocess, "Popen", FakePopen)

    process.launch_background_process(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", max_workers=1))

    assert process.CONFIG_ENV_VAR not in captured["env"]
    assert captured["env"]["PYTHONUTF8"] == "1"
    assert captured["env"]["PYTHONIOENCODING"] == "utf-8"


def test_utf8_child_env_overrides_bad_parent_encoding() -> None:
    env = utf8_child_env({"PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252", "KEEP": "yes"})

    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["KEEP"] == "yes"


def test_clear_dashboard_active_run_removes_manifest_run_and_preserves_ui_state(monkeypatch, tmp_path: Path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    active_run = {
        "pid": 123,
        "process_create_time": 10.0,
        "runner": "pipeline",
        "command": ["python"],
    }
    monkeypatch.setattr(process, "active_run_is_running", lambda run: True)
    process.save_dashboard_run_state(active_run, ui_state={"selected_dashboard_page": "Run setup"})

    process.clear_dashboard_active_run(active_run=active_run)

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "active_run" not in payload
    assert payload["ui_state"] == {"selected_dashboard_page": "Run setup"}


def test_clear_dashboard_active_run_preserves_nonmatching_live_manifest_run(monkeypatch, tmp_path: Path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    live_run = {
        "pid": 123,
        "process_create_time": 10.0,
        "runner": "pipeline",
        "launch_id": "live-run",
        "command": ["python"],
    }
    stale_session_run = {
        "pid": 456,
        "process_create_time": 20.0,
        "runner": "pipeline",
        "launch_id": "stale-session-run",
        "command": ["python"],
    }
    monkeypatch.setattr(process, "active_run_is_running", lambda run: True)
    process.save_dashboard_run_state(live_run, ui_state={"selected_dashboard_page": "Run setup"})

    process.clear_dashboard_active_run(active_run=stale_session_run, ui_state={"selected_dashboard_page": "Results"})

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["active_run"]["launch_id"] == "live-run"
    assert payload["ui_state"] == {"selected_dashboard_page": "Results"}


def test_clear_dashboard_active_run_without_identity_preserves_live_manifest_run(monkeypatch, tmp_path: Path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    live_run = {
        "pid": 123,
        "process_create_time": 10.0,
        "runner": "pipeline",
        "launch_id": "live-run",
        "command": ["python"],
    }
    monkeypatch.setattr(process, "active_run_is_running", lambda run: True)
    process.save_dashboard_run_state(live_run)

    process.clear_dashboard_active_run()

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["active_run"]["launch_id"] == "live-run"


def test_build_command_rejects_invalid_nm_and_distance_overrides() -> None:
    with pytest.raises(ValueError, match="Invalid Nm grid"):
        build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", nm_grid="100.5"))

    with pytest.raises(ValueError, match="Invalid distance override"):
        build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", distance_specs=("Hybrid=0",)))
    with pytest.raises(ValueError, match="Invalid distance override"):
        build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", distance_specs=("Hybrd=25",)))


def test_launch_spec_enable_isi_passes_enable_flag_for_core_runner() -> None:
    command = build_command(LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", enable_isi=True))

    assert "--enable-isi" in command
    assert "--disable-isi" not in command


def test_launch_spec_defaults_to_isi_off_for_pipeline_runner() -> None:
    command = build_command(LaunchSpec(stage_ids=(1, 8), modes=("Hybrid",), ablation="on"))

    assert command[command.index("--baseline-isi") + 1] == "off"


def test_launch_spec_enable_isi_passes_pipeline_baseline_on() -> None:
    command = build_command(LaunchSpec(stage_ids=(1, 8), modes=("Hybrid",), ablation="on", enable_isi=True))

    assert command[command.index("--baseline-isi") + 1] == "on"


def test_hybrid_hds_stage_stays_on_core_runner() -> None:
    spec = LaunchSpec(
        stage_ids=(2, 12, 3),
        modes=("Hybrid",),
        ablation="on",
        progress="rich",
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_core_stages.py"
    assert command[command.index("--run-stages") + 1] == "2,12,3"


def test_read_log_returns_full_contents(tmp_path) -> None:
    log_path = tmp_path / "run.log"
    log_path.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

    assert read_log(log_path) == "line 1\nline 2\nline 3\n"


def test_tail_log_returns_only_requested_trailing_lines(tmp_path) -> None:
    log_path = tmp_path / "run.log"
    log_path.write_text("".join(f"line {idx}\n" for idx in range(1, 9)), encoding="utf-8")

    assert tail_log(log_path, max_lines=3) == "line 6\nline 7\nline 8\n"


def test_tail_log_caps_newline_sparse_reads_with_max_bytes(tmp_path) -> None:
    log_path = tmp_path / "run.log"
    log_path.write_text("prefix\n" + ("x" * 512), encoding="utf-8")

    tail = tail_log(log_path, max_lines=5, max_bytes=32)

    assert "prefix" not in tail
    assert tail == ("x" * 32) + "\n"


def test_pipeline_dashboard_launch_collects_required_stage_flags() -> None:
    spec = LaunchSpec(
        stage_ids=(8, 9, 10),
        modes=("MoSK", "Hybrid"),
        ablation="both",
        preset="verify",
        progress="rich",
        resume=True,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_pipeline.py"
    assert "--num-seeds" not in command
    assert "--sequence-length" not in command
    assert "--supplementary" not in command
    assert "--ablation" in command and "both" in command
    assert "--studies" in command
    studies = command[command.index("--studies") + 1]
    assert studies == "sensitivity,capacity"


def test_dashboard_mixed_core_and_post_stage_launch_uses_pipeline_runner() -> None:
    spec = LaunchSpec(
        stage_ids=(1, 2, 3, 8, 10, 11),
        modes=("Hybrid",),
        ablation="both",
        preset="production",
        resume=True,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_pipeline.py"
    assert command[command.index("--run-stages") + 1] == "1,2,3,8,10,11"
    assert command[command.index("--preset") + 1] == "production"
    assert "--supplementary" not in command


def test_pipeline_dashboard_launch_supports_ablation_parallel() -> None:
    spec = LaunchSpec(
        stage_ids=(1, 2, 4),
        modes=("Hybrid",),
        ablation="both",
        ablation_parallel=True,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_pipeline.py"
    assert "--ablation-parallel" in command


def test_core_dashboard_launch_forwards_ablation_parallel_hint() -> None:
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        ablation_parallel=True,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_core_stages.py"
    assert "--ablation-parallel" in command


def test_pipeline_dashboard_launch_omits_redundant_total_budget_flag_when_workers_are_shared() -> None:
    spec = LaunchSpec(
        stage_ids=(1, 2),
        modes=("Hybrid",),
        ablation="both",
        ablation_parallel=True,
        share_ablation_workers=True,
        ablation_total_worker_budget=True,
    )

    command = build_command(spec)

    assert "--share-ablation-workers" in command
    assert "--ablation-total-worker-budget" not in command


def test_pipeline_dashboard_launch_supports_total_budget_flag_for_isolated_ablation_pools() -> None:
    spec = LaunchSpec(
        stage_ids=(1, 2),
        modes=("Hybrid",),
        ablation="both",
        ablation_parallel=True,
        share_ablation_workers=False,
        ablation_total_worker_budget=True,
    )

    command = build_command(spec)

    assert "--ablation-total-worker-budget" in command


def test_new_dashboard_launch_id_uses_unique_suffix_even_with_same_timestamp(monkeypatch) -> None:
    suffixes = iter(
        (
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        )
    )
    monkeypatch.setattr(process.uuid, "uuid4", lambda: SimpleNamespace(hex=next(suffixes)))

    first = process._new_dashboard_launch_id(datetime(2026, 4, 21, 12, 34, 56))
    second = process._new_dashboard_launch_id(datetime(2026, 4, 21, 12, 34, 56))

    assert first == "20260421-123456-aaaaaaaa"
    assert second == "20260421-123456-bbbbbbbb"
    assert first != second


def test_pipeline_dashboard_launch_supports_isi_parallel_controls_when_isi_enabled() -> None:
    spec = LaunchSpec(
        stage_ids=(9,),
        modes=("Hybrid",),
        enable_isi=True,
        isi_ablation="both",
        isi_parallel=True,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_pipeline.py"
    assert "--baseline-isi" in command
    assert command[command.index("--baseline-isi") + 1] == "on"
    assert "--isi-ablation" in command
    assert command[command.index("--isi-ablation") + 1] == "both"
    assert "--isi-parallel" in command


def test_pipeline_dashboard_launch_omits_isi_parallel_controls_when_isi_disabled() -> None:
    spec = LaunchSpec(
        stage_ids=(9,),
        modes=("Hybrid",),
        enable_isi=False,
        isi_ablation="both",
        isi_parallel=True,
    )

    command = build_command(spec)

    assert Path(command[2]) == process.PROJECT_ROOT / "analysis" / "run_pipeline.py"
    assert "--baseline-isi" in command
    assert command[command.index("--baseline-isi") + 1] == "off"
    assert "--isi-ablation" not in command
    assert "--isi-parallel" not in command


def test_pipeline_dashboard_launch_scopes_ts_parallel_to_stage9_only() -> None:
    stage9_spec = LaunchSpec(
        stage_ids=(8, 9),
        modes=("Hybrid",),
        ts_parallel=4,
    )
    non_stage9_spec = LaunchSpec(
        stage_ids=(8, 10),
        modes=("Hybrid",),
        ts_parallel=4,
    )

    stage9_command = build_command(stage9_spec)
    non_stage9_command = build_command(non_stage9_spec)

    assert "--ts-parallel" in stage9_command
    assert stage9_command[stage9_command.index("--ts-parallel") + 1] == "4"
    assert "--ts-parallel" not in non_stage9_command


def test_pipeline_dashboard_launch_supports_shared_pool_and_scopes_point_workers_to_stage8() -> None:
    stage8_spec = LaunchSpec(
        stage_ids=(8, 9),
        modes=("Hybrid",),
        shared_pool=True,
        point_workers=3,
    )
    non_stage8_spec = LaunchSpec(
        stage_ids=(9, 10),
        modes=("Hybrid",),
        point_workers=3,
    )

    stage8_command = build_command(stage8_spec)
    non_stage8_command = build_command(non_stage8_spec)

    assert "--shared-pool" in stage8_command
    assert "--point-workers" in stage8_command
    assert stage8_command[stage8_command.index("--point-workers") + 1] == "3"
    assert "--point-workers" not in non_stage8_command


def test_dashboard_launch_supports_config_and_passthrough_layers() -> None:
    spec = LaunchSpec(
        stage_ids=(8, 9, 10),
        modes=("Hybrid",),
        ablation="both",
        config_path="config/default.yaml",
        runner_extra_args=("--channel-suite",),
        run_final_extra_args=("--lod-debug", "--ctrl-auto"),
        stage_extra_args=((9, ("--ts-grid", "1x,2x,4x")),),
    )

    command = build_command(spec)

    assert "--config" in command
    assert "--channel-suite" in command
    assert "--run-final-extra-args" in command
    encoded_run_final = command[command.index("--run-final-extra-args") + 1]
    assert "--lod-debug" in encoded_run_final
    assert "--ctrl-auto" in encoded_run_final
    assert "--stage9-extra-args" in command
    encoded_stage9 = command[command.index("--stage9-extra-args") + 1]
    assert "--ts-grid" in encoded_stage9


def test_dashboard_launch_maps_performance_modes_to_backend_flags() -> None:
    normal = LaunchSpec(stage_ids=(8,), performance_mode="normal", max_workers=12)
    high = LaunchSpec(stage_ids=(8,), performance_mode="beast", max_workers=14)
    maximum = LaunchSpec(stage_ids=(8,), performance_mode="extreme", max_workers=16)

    normal_cmd = build_command(normal)
    high_cmd = build_command(high)
    maximum_cmd = build_command(maximum)

    assert "--max-workers" in normal_cmd and "12" in normal_cmd
    assert "--max-workers" in high_cmd and "14" in high_cmd
    assert "--max-workers" in maximum_cmd and "16" in maximum_cmd
    assert "--beast-mode" not in high_cmd
    assert "--extreme-mode" not in maximum_cmd


def test_dashboard_launch_keeps_seed_and_sequence_flags_when_no_preset_is_selected() -> None:
    spec = LaunchSpec(
        stage_ids=(8, 9),
        modes=("Hybrid",),
        preset=None,
        num_seeds=6,
        sequence_length=400,
    )

    command = build_command(spec)

    assert "--num-seeds" in command
    assert command[command.index("--num-seeds") + 1] == "6"
    assert "--sequence-length" in command
    assert command[command.index("--sequence-length") + 1] == "400"


def test_detect_resume_candidate_paths_finds_pipeline_state_and_mode_specific_outputs(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_file.write_text("{}", encoding="utf-8")
    hybrid_csv = data_dir / "ser_vs_nm_hybrid.csv"
    hybrid_csv.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    csk_csv = data_dir / "ser_vs_nm_csk.csv"
    csk_csv.write_text("Nm,ser\n100,0.2\n", encoding="utf-8")

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(1, 8), modes=("Hybrid",), ablation="both", resume=False)

    candidates = detect_resume_candidate_paths(spec)

    assert state_file in candidates
    assert hybrid_csv in candidates
    assert csk_csv not in candidates


def test_detect_resume_candidate_paths_ignores_pipeline_state_for_unrelated_stages(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_file.write_text(
        json.dumps({"_launch_snapshot": {"resolved_selection": {"stage_ids": [1, 2]}}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)

    spec = LaunchSpec(stage_ids=(3,), modes=("Hybrid",), ablation="both", resume=True)

    candidates = detect_resume_candidate_paths(spec)

    assert candidates == []


def test_detect_resume_candidate_paths_keeps_pipeline_state_for_overlapping_stages(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_file.write_text(
        json.dumps({"_launch_snapshot": {"resolved_selection": {"stage_ids": [1, 3]}}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)

    spec = LaunchSpec(stage_ids=(3,), modes=("Hybrid",), ablation="both", resume=True)

    candidates = detect_resume_candidate_paths(spec)

    assert candidates == [state_file]


def test_detect_resume_candidate_paths_ignores_snapshot_history_without_stage_outputs(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_file.write_text(
        json.dumps(
            {
                "_launch_snapshot": {"resolved_selection": {"stage_ids": [1, 2]}},
                "_snapshot_history": {
                    "older-stage-3": {"resolved_selection": {"stage_ids": [3]}},
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)

    spec = LaunchSpec(stage_ids=(3,), modes=("Hybrid",), ablation="both", resume=True)

    candidates = detect_resume_candidate_paths(spec)

    assert candidates == []


def test_detect_resume_candidate_paths_includes_pipeline_state_when_stage_output_exists(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_file.write_text(
        json.dumps({"_launch_snapshot": {"resolved_selection": {"stage_ids": [1, 2]}}}),
        encoding="utf-8",
    )
    device_fom_csv = data_dir / "device_fom_hybrid.csv"
    device_fom_csv.write_text("gm_S,C_tot_F,fom\n1,2,3\n", encoding="utf-8")

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)

    spec = LaunchSpec(stage_ids=(3,), modes=("Hybrid",), ablation="both", resume=True)

    candidates = detect_resume_candidate_paths(spec)

    assert device_fom_csv in candidates
    assert state_file in candidates


def test_detect_resume_candidate_paths_skips_pipeline_state_for_core_runs(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_file.write_text("{}", encoding="utf-8")
    csk_csv = data_dir / "ser_vs_nm_csk.csv"
    csk_csv.write_text("Nm,ser\n100,0.2\n", encoding="utf-8")

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(1,), modes=("CSK",), ablation="on", resume=False)

    candidates = detect_resume_candidate_paths(spec)

    assert state_file not in candidates


def test_detect_resume_candidate_paths_includes_hds_grid_for_stage12(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    hds_csv = data_dir / "hybrid_hds_grid.csv"
    hds_csv.write_text("distance_um,pipeline_Nm_per_symbol,ser\n25,1000,0.1\n", encoding="utf-8")

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(12,), modes=("Hybrid",), ablation="on", resume=False)

    candidates = detect_resume_candidate_paths(spec)

    assert hds_csv in candidates


def test_detect_resume_candidate_paths_respects_selected_ablation_scope(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    hybrid_ctrl = data_dir / "ser_vs_nm_hybrid__ctrl.csv"
    hybrid_ctrl.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")
    hybrid_noctrl = data_dir / "ser_vs_nm_hybrid__noctrl.csv"
    hybrid_noctrl.write_text("Nm,ser,use_ctrl\n100,0.2,False\n", encoding="utf-8")

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False)

    candidates = detect_resume_candidate_paths(spec)

    assert hybrid_ctrl in candidates
    assert hybrid_noctrl not in candidates


def test_detect_resume_candidate_paths_includes_staging_shards(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)
    staging_dir = data_dir / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    shard = staging_dir / "ser_vs_nm_hybrid__ctrl__123_456.csv"
    shard.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False)
    candidates = detect_resume_candidate_paths(spec)

    assert shard in candidates


def test_build_resume_comparison_context_includes_exact_state_and_artifact_rows(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_payload = {
        "_fingerprint": "prev-fp",
        "_launch_snapshot": {
            "captured_at": 1.0,
            "resolved_args": {
                "run_stages": "1,8",
                "modes": "Hybrid",
                "ablation": "on",
                "num_seeds": 6,
                "sequence_length": 400,
            },
            "config": {"resolved_path": "config/default.yaml", "sha256": "abc123"},
        },
        "_snapshot_history": {
            "artifact-fp": {
                "captured_at": 2.0,
                "resolved_args": {
                    "run_stages": "1",
                    "modes": "Hybrid",
                    "ablation": "on",
                    "num_seeds": 6,
                    "sequence_length": 400,
                },
                "config": {"resolved_path": "config/default.yaml", "sha256": "abc123"},
            }
        },
    }
    state_file.write_text(json.dumps(state_payload), encoding="utf-8")
    csv_path = data_dir / "ser_vs_nm_hybrid__ctrl.csv"
    csv_path.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")
    csv_path.with_suffix(".csv.meta.json").write_text(
        '{"rows":1,"generated_at":2.0,"categories":{"mode":["Hybrid"],"use_ctrl":["True"]},"run_master_fingerprint":"artifact-fp","run_master_config_sha256":"abc123"}',
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(1, 8), modes=("Hybrid",), ablation="on", resume=False)
    context = build_resume_comparison_context(spec, [state_file, csv_path])

    assert context["existing_state"]["quality"] == "exact"
    assert context["existing_state"]["rows"]
    assert context["comparison_rows"]
    assert context["artifact_rows"][0]["Path"] == "results/data/ser_vs_nm_hybrid__ctrl.csv"
    assert context["artifact_rows"][0]["Provenance"] == "Sidecar + run fingerprint"
    assert context["exact_artifact_contexts"]


def test_build_resume_comparison_context_does_not_promote_unrelated_latest_state(tmp_path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    cache_dir = results_dir / "cache"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    for root in (cache_dir, data_dir, figures_dir, tables_dir):
        root.mkdir(parents=True, exist_ok=True)

    state_file = cache_dir / "run_master_state.json"
    state_payload = {
        "_fingerprint": "latest-stage12-fp",
        "_launch_snapshot": {
            "captured_at": 1.0,
            "resolved_selection": {"stage_ids": [1, 2]},
            "resolved_args": {
                "run_stages": "1,2",
                "modes": "Hybrid",
                "ablation": "both",
            },
            "config": {"resolved_path": "config/default.yaml", "sha256": "latest-sha"},
        },
        "_snapshot_history": {
            "stage3-artifact-fp": {
                "captured_at": 2.0,
                "resolved_selection": {"stage_ids": [3]},
                "resolved_args": {
                    "run_stages": "3",
                    "modes": "Hybrid",
                    "ablation": "both",
                },
                "config": {"resolved_path": "config/default.yaml", "sha256": "stage3-sha"},
            }
        },
    }
    state_file.write_text(json.dumps(state_payload), encoding="utf-8")
    csv_path = data_dir / "device_fom_hybrid.csv"
    csv_path.write_text("gm_S,C_tot_F,fom\n1,2,3\n", encoding="utf-8")
    csv_path.with_suffix(".csv.meta.json").write_text(
        '{"rows":1,"generated_at":2.0,"categories":{"mode":["Hybrid"]},"run_master_fingerprint":"stage3-artifact-fp","run_master_config_sha256":"stage3-sha"}',
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(process, "DATA_DIR", data_dir)
    monkeypatch.setattr(process, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(process, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workspace, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(workspace, "DATA_DIR", data_dir)
    monkeypatch.setattr(workspace, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(workspace, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": data_dir,
            "figures": figures_dir,
            "logs": results_dir / "logs",
            "cache": cache_dir,
            "tables": tables_dir,
            "dashboard": results_dir / "dashboard",
        },
    )

    spec = LaunchSpec(stage_ids=(3,), modes=("Hybrid",), ablation="both", resume=False)
    context = build_resume_comparison_context(spec, [state_file, csv_path])

    assert context["existing_state"] is None
    assert context["comparison_rows"] == []
    assert "different stage" in context["comparison_note"]
    assert context["artifact_rows"][0]["Path"] == "results/data/device_fom_hybrid.csv"
    assert context["exact_artifact_contexts"]
    assert context["exact_artifact_contexts"][0]["fingerprint"] == "stage3-artifact-fp"


class _FakeManagedProcess:
    def __init__(
        self,
        *,
        pid: int = 123,
        create_time: float = 123.0,
        cmdline: list[str] | None = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.pid = pid
        self._create_time = create_time
        self._cmdline = cmdline or ["python", "analysis/run_pipeline.py"]
        self._environ = dict(environ or {})
        self.terminated = False
        self.signals: list[object] = []

    def is_running(self) -> bool:
        return True

    def status(self) -> str:
        return "running"

    def cmdline(self) -> list[str]:
        return list(self._cmdline)

    def create_time(self) -> float:
        return self._create_time

    def environ(self) -> dict[str, str]:
        return dict(self._environ)

    def children(self, recursive: bool = True) -> list[object]:
        return []

    def send_signal(self, sig) -> None:
        self.signals.append(sig)

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


def test_active_run_process_requires_persisted_process_identity(monkeypatch) -> None:
    fake_process = _FakeManagedProcess()
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)

    assert process.active_run_process({"pid": 123, "runner_script": "analysis/run_pipeline.py"}) is None


def test_active_run_process_accepts_started_at_fallback_when_create_time_is_missing(monkeypatch) -> None:
    fake_process = _FakeManagedProcess(create_time=123.4)
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)

    active = process.active_run_process(
        {
            "pid": 123,
            "process_create_time": None,
            "started_at": 123.0,
            "runner_script": "analysis/run_pipeline.py",
        }
    )

    assert active is fake_process


def test_active_run_is_running_detects_orphan_worker_by_dashboard_environment(monkeypatch, tmp_path) -> None:
    progress_path = tmp_path / "results" / "dashboard" / "progress" / "run.jsonl"
    worker = _FakeManagedProcess(
        pid=456,
        create_time=321.0,
        cmdline=["python", "-c", "from multiprocessing.spawn import spawn_main"],
        environ={
            process.PROGRESS_ENV_VAR: str(progress_path),
            process.TRANSCRIPT_SESSION_ENV: "run-1",
        },
    )

    def _missing_parent(pid: int):
        raise process.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(process.psutil, "Process", _missing_parent)
    monkeypatch.setattr(process.psutil, "process_iter", lambda attrs=None: [worker])

    active_run = {
        "pid": 123,
        "process_create_time": 100.0,
        "launch_id": "run-1",
        "transcript_session_id": "run-1",
        "progress_path": str(progress_path),
        "runner_script": "analysis/run_pipeline.py",
    }

    assert process.active_run_is_running(active_run) is True
    assert process.active_run_processes(active_run) == (worker,)


def test_stop_active_run_can_stop_orphan_worker_matched_by_dashboard_environment(monkeypatch, tmp_path) -> None:
    progress_path = tmp_path / "results" / "dashboard" / "progress" / "run.jsonl"
    worker = _FakeManagedProcess(
        pid=456,
        create_time=321.0,
        cmdline=["python", "-c", "from multiprocessing.spawn import spawn_main"],
        environ={
            process.PROGRESS_ENV_VAR: str(progress_path),
            process.TRANSCRIPT_SESSION_ENV: "run-1",
        },
    )
    stop_calls: list[tuple[int | None, float | None]] = []

    def _missing_parent(pid: int):
        raise process.psutil.NoSuchProcess(pid)

    def _fake_stop_process_tree(pid: int | None, *, expected_create_time: float | None = None) -> str:
        stop_calls.append((pid, expected_create_time))
        return "stopped"

    monkeypatch.setattr(process.psutil, "Process", _missing_parent)
    monkeypatch.setattr(process.psutil, "process_iter", lambda attrs=None: [worker])
    monkeypatch.setattr(process, "stop_process_tree", _fake_stop_process_tree)

    stopped = process.stop_active_run(
        {
            "pid": 123,
            "process_create_time": 100.0,
            "launch_id": "run-1",
            "transcript_session_id": "run-1",
            "progress_path": str(progress_path),
            "runner_script": "analysis/run_pipeline.py",
        }
    )

    assert stopped == "stopped"
    assert stop_calls == [(456, 321.0)]


def test_stop_active_run_refuses_weak_identity_when_create_time_is_missing(monkeypatch) -> None:
    fake_process = _FakeManagedProcess(create_time=123.4)
    fake_process.cmdline = lambda: (_ for _ in ()).throw(process.psutil.AccessDenied(123))
    stop_calls: list[tuple[int | None, float | None]] = []

    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)

    def _fake_stop_process_tree(pid: int | None, *, expected_create_time: float | None = None) -> str:
        stop_calls.append((pid, expected_create_time))
        return "stopped"

    monkeypatch.setattr(process, "stop_process_tree", _fake_stop_process_tree)

    stopped = process.stop_active_run(
        {
            "pid": 123,
            "process_create_time": None,
            "started_at": 123.0,
            "runner_script": "analysis/run_pipeline.py",
        }
    )

    assert stopped == "not_found"
    assert stop_calls == []


def test_active_run_process_rejects_cmdline_lookup_exit_races(monkeypatch) -> None:
    active_run = {
        "pid": 123,
        "process_create_time": 123.0,
        "runner_script": "analysis/run_pipeline.py",
    }
    exceptions = (
        process.psutil.NoSuchProcess(123),
        process.psutil.ZombieProcess(123),
    )

    for exc in exceptions:
        fake_process = _FakeManagedProcess()
        fake_process.cmdline = lambda exc=exc: (_ for _ in ()).throw(exc)
        monkeypatch.setattr(process.psutil, "Process", lambda pid, fake_process=fake_process: fake_process)

        assert process.active_run_process(active_run) is None


def test_persist_dashboard_ui_state_preserves_live_manifest_run(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    active_run = {
        "pid": 101,
        "process_create_time": 10.0,
        "launch_id": "existing-run",
        "runner_script": "analysis/run_pipeline.py",
    }

    monkeypatch.setattr(process, "active_run_is_running", lambda candidate: candidate.get("pid") == 101)

    process.save_dashboard_run_state(active_run, ui_state={"launch_resume": True})
    process.persist_dashboard_ui_state({"launch_resume": False}, active_run=None)

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["active_run"]["pid"] == 101
    assert payload["active_run"]["launch_id"] == "existing-run"
    assert payload["ui_state"] == {"launch_resume": False}


def test_persist_dashboard_ui_state_skips_unchanged_manifest_write(monkeypatch, tmp_path) -> None:
    _configure_dashboard_state_paths(monkeypatch, tmp_path)

    process.persist_dashboard_ui_state({"launch_resume": True, "selected_results_page": "Logs"})

    writes: list[object] = []

    def tracking_write(payload: object) -> None:
        writes.append(payload)
        raise AssertionError("unchanged manifest should not be rewritten")

    monkeypatch.setattr(process, "_write_run_manifest_payload_unlocked", tracking_write)

    process.persist_dashboard_ui_state({"launch_resume": True, "selected_results_page": "Logs"})

    assert writes == []


def test_load_dashboard_run_state_removes_active_run_paths_outside_results(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    results_log = tmp_path / "results" / "logs" / "dashboard" / "run.log"
    outside_log = tmp_path / "outside.log"
    results_log.parent.mkdir(parents=True)
    results_log.write_text("inside", encoding="utf-8")
    outside_log.write_text("outside", encoding="utf-8")
    active_run = {
        "pid": 101,
        "process_create_time": 10.0,
        "launch_id": "existing-run",
        "runner_script": "analysis/run_pipeline.py",
        "log_path": str(outside_log),
        "progress_path": str(results_log),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "saved_at": 1.0, "active_run": active_run}),
        encoding="utf-8",
    )
    monkeypatch.setattr(process, "active_run_is_running", lambda candidate: candidate.get("pid") == 101)

    payload = process.load_dashboard_run_state()

    assert "log_path" not in payload["active_run"]
    assert payload["active_run"]["progress_path"] == str(results_log.resolve(strict=False))


def test_launch_background_process_reuses_live_manifest_run_without_overwriting_shared_ui_state(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    existing_active_run = {
        "pid": 101,
        "process_create_time": 10.0,
        "launch_id": "existing-run",
        "session_id": "existing-run",
        "runner_script": "analysis/run_pipeline.py",
        "label": "Stages 1",
        "command": ["python", "analysis/run_pipeline.py"],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "saved_at": 1.0, "active_run": existing_active_run, "ui_state": {"a": 1}}, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "active_run_is_running", lambda candidate: candidate.get("pid") == 101)
    monkeypatch.setattr(
        process.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("launch guard should not spawn a second process")),
    )

    reused = process.launch_background_process(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False),
        ui_state={"launch_resume": False},
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert reused == existing_active_run
    assert payload["active_run"]["pid"] == 101
    assert payload["ui_state"] == {"a": 1}


def test_clean_launch_aborts_when_live_manifest_run_exists(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    existing_active_run = {
        "pid": 101,
        "process_create_time": 10.0,
        "launch_id": "existing-run",
        "session_id": "existing-run",
        "runner_script": "analysis/run_pipeline.py",
        "label": "Stages 1",
        "command": ["python", "analysis/run_pipeline.py"],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "saved_at": 1.0, "active_run": existing_active_run, "ui_state": {"a": 1}}, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(process, "active_run_is_running", lambda candidate: candidate.get("pid") == 101)
    monkeypatch.setattr(
        process,
        "_write_cleanup_manifest",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cleanup manifest should not be written")),
    )
    monkeypatch.setattr(
        process.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("clean launch should not spawn a second process")),
    )

    with pytest.raises(RuntimeError, match="Clean launch aborted"):
        process.launch_background_process(
            LaunchSpec(
                stage_ids=(1,),
                modes=("Hybrid",),
                ablation="on",
                resume=False,
                clean_paths=(str(tmp_path / "results" / "data" / "ser_vs_nm_hybrid.csv"),),
            ),
            ui_state={"launch_resume": False},
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["active_run"] == existing_active_run
    assert payload["ui_state"] == {"a": 1}
    assert not list(process.DASHBOARD_SESSION_DIR.glob("cleanup_*.json"))


def test_launch_background_process_reuses_live_manifest_run_when_create_time_lookup_races(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    existing_active_run = {
        "pid": 101,
        "process_create_time": None,
        "started_at": 100.0,
        "launch_id": "existing-run",
        "session_id": "existing-run",
        "runner_script": "analysis/run_pipeline.py",
        "label": "Stages 1",
        "command": ["python", "analysis/run_pipeline.py"],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "saved_at": 1.0, "active_run": existing_active_run, "ui_state": {"a": 1}}, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        process.psutil,
        "Process",
        lambda pid: _FakeManagedProcess(pid=pid, create_time=100.5, cmdline=["python", "analysis/run_pipeline.py"]),
    )
    monkeypatch.setattr(
        process.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("launch guard should not spawn a second process")),
    )

    reused = process.launch_background_process(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False),
        ui_state={"launch_resume": False},
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert reused == existing_active_run
    assert payload["active_run"]["pid"] == 101
    assert payload["ui_state"] == {"a": 1}


def test_launch_background_process_replaces_stale_manifest_run(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "saved_at": 1.0,
                "active_run": {
                    "pid": 101,
                    "process_create_time": 10.0,
                    "launch_id": "stale-run",
                    "runner_script": "analysis/run_pipeline.py",
                },
                "ui_state": {"launch_resume": True},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    popen_calls: list[list[str]] = []

    def _fake_popen(command, **kwargs):
        popen_calls.append(list(command))
        return SimpleNamespace(pid=202)

    monkeypatch.setattr(process, "active_run_is_running", lambda candidate: candidate.get("pid") == 202)
    monkeypatch.setattr(process.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        process.psutil,
        "Process",
        lambda pid: _FakeManagedProcess(pid=pid, create_time=42.0, cmdline=["python", "analysis/run_core_stages.py"]),
    )

    launched = process.launch_background_process(
        LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False),
        ui_state={"launch_resume": False},
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert len(popen_calls) == 1
    assert launched["pid"] == 202
    assert launched["process_create_time"] == 42.0
    assert payload["active_run"]["pid"] == 202
    assert payload["active_run"]["launch_id"] == launched["launch_id"]
    assert payload["ui_state"] == {"launch_resume": False}


def test_launch_background_process_compacts_large_raw_cli_manifest(monkeypatch, tmp_path) -> None:
    manifest_path = _configure_dashboard_state_paths(monkeypatch, tmp_path)
    huge_token = "x" * 80_000
    popen_calls: list[list[str]] = []

    def _fake_popen(command, **kwargs):
        popen_calls.append(list(command))
        return SimpleNamespace(pid=303)

    monkeypatch.setattr(process, "active_run_is_running", lambda candidate: candidate.get("pid") == 303)
    monkeypatch.setattr(process.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        process.psutil,
        "Process",
        lambda pid: _FakeManagedProcess(pid=pid, create_time=42.0, cmdline=["python", "analysis/run_core_stages.py"]),
    )

    launched = process.launch_background_process(
        LaunchSpec(
            stage_ids=(1,),
            modes=("Hybrid",),
            ablation="on",
            resume=False,
            max_workers=1,
            runner_extra_args=("--raw-demo", huge_token),
        ),
        ui_state={"launch_resume": False},
    )
    manifest_text = manifest_path.read_text(encoding="utf-8")
    payload = json.loads(manifest_text)
    active_run = payload["active_run"]
    sidecar_path = Path(active_run["launch_detail_path"])
    sidecar_text = sidecar_path.read_text(encoding="utf-8")

    assert len(popen_calls) == 1
    assert launched["pid"] == 303
    assert len(manifest_text) < 50_000
    assert huge_token not in manifest_text
    assert active_run["command_truncated"] is True
    assert active_run["command"] == ["<full command stored in launch_detail_path>"]
    assert active_run["spec"]["runner_extra_args"][1]["truncated"] is True
    assert sidecar_path.exists()
    assert huge_token in sidecar_text
    assert active_run["launch_detail_bytes"] == len(sidecar_text.encode("utf-8"))
    assert active_run["launch_detail_sha256"]


def test_stop_process_tree_refuses_pid_when_create_time_mismatches(monkeypatch) -> None:
    fake_process = _FakeManagedProcess(create_time=200.0)
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)

    stopped = process.stop_process_tree(123, expected_create_time=100.0)

    assert stopped == "not_found"
    assert fake_process.signals == []
    assert fake_process.terminated is False


def test_stop_process_tree_handles_children_exit_race(monkeypatch) -> None:
    class _RaceProcess(_FakeManagedProcess):
        def children(self, recursive: bool = True) -> list[object]:
            raise process.psutil.NoSuchProcess(123)

    fake_process = _RaceProcess()
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)

    stopped = process.stop_process_tree(123, expected_create_time=123.0)

    assert stopped == "stopped"


def test_stop_process_tree_falls_back_when_ctrl_break_raises_systemerror(monkeypatch) -> None:
    class _CtrlBreakSystemErrorProcess(_FakeManagedProcess):
        def send_signal(self, sig) -> None:
            self.signals.append(sig)
            raise SystemError("<built-in function kill> returned a result with an exception set")

    fake_process = _CtrlBreakSystemErrorProcess(pid=123, create_time=123.0)
    ctrl_break = getattr(process.signal, "CTRL_BREAK_EVENT", object())
    monkeypatch.setattr(process.os, "name", "nt", raising=False)
    monkeypatch.setattr(process.signal, "CTRL_BREAK_EVENT", ctrl_break, raising=False)
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)
    monkeypatch.setattr(process.psutil, "wait_procs", lambda processes, timeout: ([], []))

    stopped = process.stop_process_tree(123, expected_create_time=123.0)

    assert stopped == "stopped"
    assert fake_process.signals == [ctrl_break]
    assert fake_process.terminated is True


def test_stop_process_tree_terminates_snapshot_children_when_parent_exits(monkeypatch) -> None:
    child = _FakeManagedProcess(pid=456, create_time=456.0)

    class _ParentExitAfterSnapshot(_FakeManagedProcess):
        def __init__(self) -> None:
            super().__init__(pid=123, create_time=123.0)
            self.gone = False

        def is_running(self) -> bool:
            if self.gone:
                raise process.psutil.NoSuchProcess(self.pid)
            return True

        def status(self) -> str:
            if self.gone:
                raise process.psutil.NoSuchProcess(self.pid)
            return "running"

        def children(self, recursive: bool = True) -> list[object]:
            if self.gone:
                raise process.psutil.NoSuchProcess(self.pid)
            return [child]

        def send_signal(self, sig) -> None:
            self.gone = True
            raise process.psutil.NoSuchProcess(self.pid)

        def terminate(self) -> None:
            raise process.psutil.NoSuchProcess(self.pid)

    fake_process = _ParentExitAfterSnapshot()
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)
    monkeypatch.setattr(process.psutil, "wait_procs", lambda processes, timeout: (list(processes), []))

    stopped = process.stop_process_tree(123, expected_create_time=123.0)

    assert stopped == "stopped"
    assert child.terminated is True


def test_stop_process_tree_does_not_report_stopped_when_wait_liveness_is_denied(monkeypatch) -> None:
    class _AccessDeniedProcess(_FakeManagedProcess):
        def is_running(self) -> bool:
            raise process.psutil.AccessDenied(self.pid)

        def terminate(self) -> None:
            raise process.psutil.AccessDenied(self.pid)

    fake_process = _AccessDeniedProcess()
    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)
    monkeypatch.setattr(process.psutil, "wait_procs", lambda processes, timeout: ([], list(processes)))

    stopped = process.stop_process_tree(123, expected_create_time=123.0)

    assert stopped == "failed"


def test_stop_active_run_preserves_persisted_create_time(monkeypatch) -> None:
    fake_process = _FakeManagedProcess(create_time=123.0)
    fake_process.pid = 123
    captured: dict[str, object] = {}

    monkeypatch.setattr(process, "active_run_process", lambda active_run, allow_weak_identity=True: fake_process)

    def _fake_stop_process_tree(pid: int | None, *, expected_create_time: float | None = None):
        captured["pid"] = pid
        captured["expected_create_time"] = expected_create_time
        return "stopped"

    monkeypatch.setattr(process, "stop_process_tree", _fake_stop_process_tree)
    monkeypatch.setattr(process, "_process_create_time", lambda proc: None)

    status = process.stop_active_run({"pid": 123, "process_create_time": 456.0})

    assert status == "stopped"
    assert captured["pid"] == 123
    assert captured["expected_create_time"] == 456.0


def test_stop_active_run_allows_strong_identity_even_when_cmdline_access_is_denied(monkeypatch) -> None:
    fake_process = _FakeManagedProcess(create_time=123.0)
    fake_process.cmdline = lambda: (_ for _ in ()).throw(process.psutil.AccessDenied(123))
    stop_calls: list[tuple[int | None, float | None]] = []

    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)

    def _fake_stop_process_tree(pid: int | None, *, expected_create_time: float | None = None) -> str:
        stop_calls.append((pid, expected_create_time))
        return "stopped"

    monkeypatch.setattr(process, "stop_process_tree", _fake_stop_process_tree)

    stopped = process.stop_active_run(
        {
            "pid": 123,
            "process_create_time": 123.0,
            "runner_script": "analysis/run_pipeline.py",
        }
    )

    assert stopped == "stopped"
    assert stop_calls == [(123, 123.0)]


def test_stop_active_run_rescans_environment_marked_late_children(monkeypatch) -> None:
    parent = _FakeManagedProcess(create_time=123.0)
    parent.pid = 123
    late_child = _FakeManagedProcess(create_time=789.0)
    late_child.pid = 789
    stop_calls: list[tuple[int | None, float | None]] = []

    monkeypatch.setattr(process, "active_run_process", lambda active_run, allow_weak_identity=True: parent)
    monkeypatch.setattr(process, "active_run_processes", lambda active_run, allow_weak_identity=True: (late_child,))
    monkeypatch.setattr(process, "_process_create_time", lambda proc: float(proc.create_time()))

    def _fake_stop_process_tree(pid: int | None, *, expected_create_time: float | None = None) -> str:
        stop_calls.append((pid, expected_create_time))
        return "stopped"

    monkeypatch.setattr(process, "stop_process_tree", _fake_stop_process_tree)

    stopped = process.stop_active_run({"pid": 123, "process_create_time": 123.0})

    assert stopped == "stopped"
    assert stop_calls == [(123, 123.0), (789, 789.0)]


def test_stop_active_run_preserves_persisted_create_time_on_second_lookup_race(monkeypatch) -> None:
    fake_process = _FakeManagedProcess(create_time=123.0)
    expected_create_times = iter((123.0, None))
    stop_calls: list[tuple[int, float | None]] = []

    monkeypatch.setattr(process.psutil, "Process", lambda pid: fake_process)
    monkeypatch.setattr(process, "_process_create_time", lambda proc: next(expected_create_times))

    def _fake_stop_process_tree(pid: int | None, *, expected_create_time: float | None = None) -> str:
        stop_calls.append((pid, expected_create_time))
        return "stopped"

    monkeypatch.setattr(process, "stop_process_tree", _fake_stop_process_tree)

    stopped = process.stop_active_run(
        {
            "pid": 123,
            "process_create_time": 123.0,
            "runner_script": "analysis/run_pipeline.py",
        }
    )

    assert stopped == "stopped"
    assert stop_calls == [(123, 123.0)]
