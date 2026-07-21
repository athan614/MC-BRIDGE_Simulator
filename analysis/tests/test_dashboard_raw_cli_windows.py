"""Tests for Windows command-line passthrough and quoting."""

from __future__ import annotations

import importlib
import sys

import pytest

from analysis.stages import shared
from analysis.dashboard import process
from analysis import run_master
from analysis.stages import stage09_ts_suite


pytestmark = pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows CLI parsing regression")


def _load_app_module():
    return importlib.import_module("analysis.dashboard.app")


def test_split_cli_tokens_preserves_unquoted_windows_paths() -> None:
    tokens = shared.split_cli_tokens(r"--config C:\tmp\file.yaml --notes baseline")

    assert tokens == ["--config", r"C:\tmp\file.yaml", "--notes", "baseline"]


def test_tokens_from_raw_preserves_windows_paths_for_runner_passthrough() -> None:
    app = _load_app_module()

    tokens = app._tokens_from_raw(r"--config C:\tmp\runner.yaml --tag release")

    assert tokens == ("--config", r"C:\tmp\runner.yaml", "--tag", "release")


def test_parse_stage_extra_args_preserves_windows_paths_for_stage_expert_cli() -> None:
    tokens = shared.parse_stage_extra_args(r"--detector-mode raw --probe C:\tmp\stage9.yaml", 9)

    assert tokens == ["--detector-mode", "raw", "--probe", r"C:\tmp\stage9.yaml"]


def test_dashboard_stage_extra_encoding_round_trips_windows_values_with_spaces() -> None:
    tokens = ["--label", "alpha beta", "--probe", r"C:\tmp\stage file.yaml"]

    encoded = process._encode_raw_tokens(tokens)

    assert shared.split_cli_tokens(encoded, windows=True) == tokens


def test_run_master_decodes_dashboard_encoded_run_final_extra_args() -> None:
    tokens = ["--variant", r"C:\tmp\abc", "--notes", "alpha beta"]
    command: list[str] = []

    run_master._append_extra_cli_args(command, process._encode_raw_tokens(tokens))

    assert command == tokens


def test_stage09_suite_decodes_dashboard_encoded_passthrough_args() -> None:
    tokens = ["--probe", r"C:\tmp\stage file.yaml", "--label", "alpha beta"]
    raw = process._encode_raw_tokens(tokens)

    settings = stage09_ts_suite._stage09_suite_settings(
        type("Args", (), {"stage9_extra_args": raw})()
    )

    assert settings["passthrough_args"] == tokens
