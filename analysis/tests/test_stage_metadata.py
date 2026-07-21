"""Tests for stage metadata normalization and process-scope propagation."""

import os
import subprocess
import sys

from analysis.common.stage_metadata import STAGE_IDS_ENV, normalize_stage_ids, scoped_stage_ids, stage_metadata_payload


def test_normalize_stage_ids_parses_scalar_and_list_strings() -> None:
    assert normalize_stage_ids(stage_ids="12") == (12,)
    assert normalize_stage_ids(stage_ids="8, 10") == (8, 10)
    assert normalize_stage_ids(stage_ids="[8,10]") == (8, 10)
    assert normalize_stage_ids(stage_ids="[10, 8, 8, 0, -1, bad]") == (8, 10)


def test_stage_metadata_payload_accepts_string_stage_ids() -> None:
    assert stage_metadata_payload(stage_ids="[8,10]") == {"stage_ids": [8, 10]}


def test_scoped_stage_ids_sets_and_restores_env(monkeypatch) -> None:
    monkeypatch.delenv(STAGE_IDS_ENV, raising=False)

    with scoped_stage_ids(stage_ids="8,10") as scoped:
        assert scoped == (8, 10)
        assert os.environ[STAGE_IDS_ENV] == "8,10"

    assert STAGE_IDS_ENV not in os.environ


def test_scoped_stage_ids_restores_nested_and_empty_env(monkeypatch) -> None:
    monkeypatch.setenv(STAGE_IDS_ENV, "")

    with scoped_stage_ids(stage_ids="8"):
        assert os.environ[STAGE_IDS_ENV] == "8"
        with scoped_stage_ids(stage_ids="10"):
            assert os.environ[STAGE_IDS_ENV] == "10"
        assert os.environ[STAGE_IDS_ENV] == "8"

    assert STAGE_IDS_ENV in os.environ
    assert os.environ[STAGE_IDS_ENV] == ""


def test_scoped_stage_ids_preserves_child_process_inheritance(monkeypatch) -> None:
    monkeypatch.delenv(STAGE_IDS_ENV, raising=False)

    with scoped_stage_ids(stage_ids="[8,10]"):
        inherited = subprocess.check_output(
            [sys.executable, "-c", "import os; print(os.environ.get('MCVD_STAGE_IDS', ''))"],
            text=True,
        ).strip()

    assert inherited == "8,10"
