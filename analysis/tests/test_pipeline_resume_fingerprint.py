"""The pipeline resume state of a run is accepted by the same command with --resume."""

from __future__ import annotations

import json

from analysis import run_master


BASE_ARGV = ["--run-stages", "10", "--modes", "MoSK", "--max-workers", "3", "--progress", "none"]


def _finalized(monkeypatch, argv):
    monkeypatch.setattr(run_master, "_distance_cli_specs_from_config", lambda: [])
    parser = run_master.build_argument_parser()
    return run_master.finalize_execution_args(parser.parse_args(argv), parser, argv)


def test_resume_switch_is_not_part_of_the_run_fingerprint(monkeypatch) -> None:
    plain = _finalized(monkeypatch, BASE_ARGV)
    resumed = _finalized(monkeypatch, BASE_ARGV + ["--resume"])
    changed = _finalized(monkeypatch, BASE_ARGV + ["--resume", "--num-seeds", "3"])

    assert "resume" not in run_master._build_run_fingerprint_payload(resumed)
    assert run_master._get_run_fingerprint(plain) == run_master._get_run_fingerprint(resumed)
    assert run_master._get_run_fingerprint(changed) != run_master._get_run_fingerprint(resumed)


def test_resume_keeps_finished_steps_of_a_run_without_resume(monkeypatch, tmp_path, capsys) -> None:
    state_file = tmp_path / "run_master_state.json"
    monkeypatch.setattr(run_master, "STATE_FILE", state_file)
    plain = _finalized(monkeypatch, BASE_ARGV)
    first = run_master._build_run_state_header(plain, cli_argv=BASE_ARGV)
    first["study_capacity"] = {"done": True, "ts": 1.0}
    state_file.write_text(json.dumps(first), encoding="utf-8")

    resumed = _finalized(monkeypatch, BASE_ARGV + ["--resume"])
    state = run_master._load_state(resumed, cli_argv=BASE_ARGV + ["--resume"])

    assert "Configuration changed" not in capsys.readouterr().out
    assert state.get("study_capacity", {}).get("done") is True

    changed_argv = BASE_ARGV + ["--resume", "--num-seeds", "3"]
    changed = _finalized(monkeypatch, changed_argv)
    state = run_master._load_state(changed, cli_argv=changed_argv)

    assert "Configuration changed - invalidating resume state" in capsys.readouterr().out
    assert "study_capacity" not in state
