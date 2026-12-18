"""The SER/SNR-versus-distance sweep says what happened to its table.

The message is decided by the table on disk. The combined frame that the branch helper returns is
no sign of it: the branch accumulator keeps no rows of the distance stage, so a check of that frame
reported "no row was written" after a sweep that had written its rows.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis import core_analysis_backend as core

SAVED = "Distance sweep results saved to"
NOT_WRITTEN = "Distance sweep: no row was written to"


class _Progress:
    def set_status(self, **_kwargs) -> None:
        pass


def _args(**overrides) -> SimpleNamespace:
    values = dict(
        resume=False, ablation_parallel=False, progress="none", debug_calibration=False,
        recalibrate=False, distance_sweep_nm=5000.0, distance_sweep_nm_per_ctrl=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _row(distance_um: float) -> dict:
    return {
        "pipeline_distance_um": distance_um,
        "distance_um": distance_um,
        "ser": 0.25,
        "snr_db": 3.0,
        "use_ctrl": False,
        "mode": "MoSK",
        "correlation_mode": "legacy",
        "transport_model_version": core.TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": core.ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": core.RNG_STREAM_SCHEMA_VERSION,
    }


def _tables(data_dir: Path) -> tuple[Path, Path]:
    canonical, branch, _other = core._stage_csv_paths("dist", data_dir, "MoSK", "", False)
    return canonical, branch


def _run_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, rows: list[dict], **arg_overrides) -> str:
    """Run the real distance-sweep function with an engine sweep that returns and persists ``rows``."""

    def run_sweep(cfg, seeds, sweep_param, sweep_values, sweep_name, *, persist_csv, **_kwargs):
        frame = pd.DataFrame(rows)
        if rows:
            persist_csv.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(persist_csv, index=False)
        return frame

    monkeypatch.setattr(core, "run_sweep", run_sweep)
    cfg = {"pipeline": {"modulation": "MoSK", "enable_isi": False, "Nm_per_symbol": 5000}}
    core._run_distance_metric_sweep(
        cfg, [1, 2], "MoSK", [25.0], tmp_path, "", None, _args(**arg_overrides), _Progress(), False, False, None, None
    )
    return capsys.readouterr().out


def test_sweep_that_wrote_its_rows_announces_the_table(tmp_path: Path, monkeypatch, capsys) -> None:
    out = _run_sweep(tmp_path, monkeypatch, capsys, [_row(25.0)])
    canonical, branch = _tables(tmp_path)

    assert len(pd.read_csv(branch)) == 1
    assert len(pd.read_csv(canonical)) == 1
    assert f"{SAVED} {canonical}" in out
    assert NOT_WRITTEN not in out


def test_sweep_without_any_row_says_that_no_row_was_written(tmp_path: Path, monkeypatch, capsys) -> None:
    out = _run_sweep(tmp_path, monkeypatch, capsys, [])
    canonical, branch = _tables(tmp_path)

    assert not canonical.exists() and not branch.exists()
    assert f"{NOT_WRITTEN} {canonical}" in out
    assert SAVED not in out


def test_parallel_branches_name_the_branch_table(tmp_path: Path, monkeypatch, capsys) -> None:
    out = _run_sweep(tmp_path, monkeypatch, capsys, [_row(25.0)], ablation_parallel=True)
    canonical, branch = _tables(tmp_path)

    # The merge into the canonical table is left to the orchestrator.
    assert not canonical.exists()
    assert f"{SAVED} {branch} (branch; canonical merge deferred)" in out
    assert NOT_WRITTEN not in out

    out = _run_sweep(tmp_path / "empty", monkeypatch, capsys, [], ablation_parallel=True)
    _, empty_branch = _tables(tmp_path / "empty")
    assert f"{NOT_WRITTEN} {empty_branch}" in out
    assert SAVED not in out


def test_rows_of_an_earlier_run_count_as_a_table(tmp_path: Path, monkeypatch, capsys) -> None:
    _run_sweep(tmp_path, monkeypatch, capsys, [_row(25.0)])

    # A later run in which every point was skipped leaves the table as it is and still names it.
    out = _run_sweep(tmp_path, monkeypatch, capsys, [])
    canonical, _branch = _tables(tmp_path)

    assert len(pd.read_csv(canonical)) == 1
    assert f"{SAVED} {canonical}" in out
    assert NOT_WRITTEN not in out


@pytest.mark.parametrize("content", ["", "distance_um,ser\n"])
def test_a_table_without_rows_below_its_header_is_no_table(tmp_path: Path, content: str) -> None:
    path = tmp_path / "table.csv"
    assert core._csv_has_data_rows(path) is False
    path.write_text(content, encoding="utf-8")
    assert core._csv_has_data_rows(path) is False
    path.write_text("distance_um,ser\n25.0,0.25\n", encoding="utf-8")
    assert core._csv_has_data_rows(path) is True
