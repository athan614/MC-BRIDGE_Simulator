"""Rows that the SER-versus-budget table no longer keeps are moved to an archive, not deleted."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pandas as pd
import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis import run_core_stages
from analysis.common import maintenance_suite
from analysis.common.maintenance_suite import MaintenanceContext, reset_stage, resolve_stage_reset_targets
from analysis.dashboard import workspace
from analysis.services import stage_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HASH = stage_results.SWEEP_BASE_CONFIG_HASH_COLUMN
LOGGER = "analysis.services.stage_results"


def _rows(nm_values: list[int], config_hash: str | None, use_ctrl: bool = False, **extra: Any) -> pd.DataFrame:
    rows = []
    for nm in nm_values:
        row: dict[str, Any] = {"pipeline_Nm_per_symbol": nm, "ser": 0.125, "use_ctrl": use_ctrl, **extra}
        if config_hash is not None:
            row[HASH] = config_hash
        rows.append(row)
    return pd.DataFrame(rows)


def _archive(table: Path) -> pd.DataFrame:
    return pd.read_csv(stage_results.superseded_archive_path(table))


def test_archive_lies_in_a_subfolder_with_the_name_of_the_table(tmp_path: Path) -> None:
    table = tmp_path / "results" / "data" / "ser_vs_nm_mosk__ctrl.csv"
    assert stage_results.superseded_archive_path(table) == table.parent / "superseded" / "ser_vs_nm_mosk__ctrl.csv"


def test_branch_update_moves_rows_of_another_configuration_to_the_archive(tmp_path: Path, caplog) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, pd.concat([_rows([8000], "aaaa"), _rows([3000], None)]))

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        stage_results.update_branch_csv("ser", branch, [_rows([5000], "bbbb")], False, stage_results.dedupe_ser_dataframe)

    archive_path = stage_results.superseded_archive_path(branch)
    archived = _archive(branch)
    assert sorted(archived["pipeline_Nm_per_symbol"]) == [3000, 8000]
    assert archived.loc[archived["pipeline_Nm_per_symbol"] == 8000, HASH].tolist() == ["aaaa"]
    assert archived.loc[archived["pipeline_Nm_per_symbol"] == 3000, HASH].isna().all()
    assert sorted(pd.read_csv(branch)["pipeline_Nm_per_symbol"]) == [5000]
    assert f"moved 2 row(s) computed with another configuration" in caplog.text
    assert str(archive_path) in caplog.text
    # The archive is written by the table writer, with its metadata sidecar.
    assert archive_path.with_suffix(".csv.meta.json").exists()


def test_a_row_replaced_at_the_same_budget_by_another_configuration_is_archived(tmp_path: Path) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, _rows([5000], "aaaa", ser=0.5))

    stage_results.update_branch_csv("ser", branch, [_rows([5000], "bbbb")], False, stage_results.dedupe_ser_dataframe)

    assert pd.read_csv(branch)[HASH].tolist() == ["bbbb"]
    archived = _archive(branch)
    assert archived[HASH].tolist() == ["aaaa"]
    assert archived["ser"].tolist() == [0.5]


def test_a_row_recomputed_with_the_same_configuration_is_not_archived(tmp_path: Path) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, _rows([5000], "bbbb", ser=0.5))

    stage_results.update_branch_csv("ser", branch, [_rows([5000], "bbbb")], False, stage_results.dedupe_ser_dataframe)

    assert pd.read_csv(branch)["ser"].tolist() == [0.125]
    assert not stage_results.superseded_archive_path(branch).exists()


def test_archive_keeps_earlier_rows_takes_the_union_of_columns_and_stores_a_row_once(tmp_path: Path) -> None:
    table = tmp_path / "ser_vs_nm_mosk.csv"
    first = _rows([1000, 2000], "aaaa")
    second = pd.concat([_rows([2000], "aaaa"), _rows([3000], "cccc", transport_boundary="reflecting_plane")])

    stage_results.archive_superseded_rows(table, first)
    stage_results.archive_superseded_rows(table, second)
    stage_results.archive_superseded_rows(table, first)

    archived = pd.read_csv(stage_results.superseded_archive_path(table), dtype=str, keep_default_na=False)
    assert archived["pipeline_Nm_per_symbol"].tolist() == ["1000", "2000", "3000"]
    assert list(archived.columns) == ["pipeline_Nm_per_symbol", "ser", "use_ctrl", HASH, "transport_boundary"]
    assert archived["transport_boundary"].tolist() == ["", "", "reflecting_plane"]


def test_archive_keeps_the_text_of_the_values(tmp_path: Path) -> None:
    table = tmp_path / "ser_vs_nm_mosk.csv"
    rows = pd.DataFrame([{"pipeline_Nm_per_symbol": 1000, "ser": 1.0 / 3.0, "snr_db": float("nan"), HASH: "aaaa"}])

    stage_results.archive_superseded_rows(table, rows)
    stage_results.archive_superseded_rows(table, pd.read_csv(stage_results.superseded_archive_path(table)))

    text = stage_results.superseded_archive_path(table).read_text(encoding="utf-8").splitlines()
    assert text == ["pipeline_Nm_per_symbol,ser,snr_db,sweep_base_config_hash", f"1000,{1.0 / 3.0!r},,aaaa"]


@pytest.mark.parametrize("merge", ["services", "backend"])
def test_canonical_merge_moves_the_rows_it_leaves_out_to_the_archive(tmp_path: Path, caplog, merge: str) -> None:
    canonical = tmp_path / "ser_vs_nm_csk.csv"
    branch_ctrl = tmp_path / "ser_vs_nm_csk__ctrl.csv"
    branch_noctrl = tmp_path / "ser_vs_nm_csk__noctrl.csv"
    stage_results.atomic_write_csv(
        canonical,
        pd.concat(
            [
                _rows([3000], "old1", use_ctrl=True),
                _rows([5000], "old1", use_ctrl=True),
                _rows([4000], "old2", use_ctrl=False),
                _rows([6000], None, True),
            ]
        ),
    )
    stage_results.atomic_write_csv(branch_ctrl, _rows([5000, 8000], "cccc", use_ctrl=True))
    stage_results.atomic_write_csv(branch_noctrl, _rows([5000], "nnnn", use_ctrl=False))
    merge_fn = stage_results.merge_branch_csv if merge == "services" else core._merge_branch_csv

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        merge_fn(canonical, [branch_ctrl, branch_noctrl], stage_results.dedupe_ser_dataframe)

    kept = pd.read_csv(canonical)
    assert sorted(zip(kept["use_ctrl"], kept["pipeline_Nm_per_symbol"], kept[HASH])) == [
        (False, 5000, "nnnn"),
        (True, 5000, "cccc"),
        (True, 8000, "cccc"),
    ]
    archived = _archive(canonical)
    assert sorted(zip(archived["use_ctrl"], archived["pipeline_Nm_per_symbol"])) == [
        (False, 4000),
        (True, 3000),
        (True, 5000),
        (True, 6000),
    ]
    archive_path = stage_results.superseded_archive_path(canonical)
    assert "use_ctrl=True): moved 3 row(s)" in caplog.text
    assert "use_ctrl=False): moved 1 row(s)" in caplog.text
    assert caplog.text.count(str(archive_path)) == 2


def _block_archive_folder(data_dir: Path) -> None:
    # A file where the archive folder would go: the archive cannot be written.
    (data_dir / stage_results.SUPERSEDED_DIR_NAME).write_text("not a folder", encoding="utf-8")


def test_branch_update_stops_and_leaves_the_table_when_the_archive_cannot_be_written(tmp_path: Path) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, _rows([8000], "aaaa"))
    before = branch.read_bytes()
    _block_archive_folder(tmp_path)

    with pytest.raises(stage_results.SupersededRowsArchiveError, match="ser_vs_nm_mosk__noctrl.csv was not changed"):
        stage_results.update_branch_csv("ser", branch, [_rows([5000], "bbbb")], False, stage_results.dedupe_ser_dataframe)

    assert branch.read_bytes() == before


@pytest.mark.parametrize("merge", ["services", "backend"])
def test_canonical_merge_stops_and_leaves_the_table_when_the_archive_cannot_be_written(tmp_path: Path, merge: str) -> None:
    canonical = tmp_path / "ser_vs_nm_csk.csv"
    branch = tmp_path / "ser_vs_nm_csk__ctrl.csv"
    stage_results.atomic_write_csv(canonical, _rows([3000], "old1", use_ctrl=True))
    stage_results.atomic_write_csv(branch, _rows([5000], "cccc", use_ctrl=True))
    before = canonical.read_bytes()
    _block_archive_folder(tmp_path)
    merge_fn = stage_results.merge_branch_csv if merge == "services" else core._merge_branch_csv

    with pytest.raises(stage_results.SupersededRowsArchiveError):
        merge_fn(canonical, [branch], stage_results.dedupe_ser_dataframe)

    assert canonical.read_bytes() == before


def test_unreadable_archive_stops_the_write_instead_of_replacing_it(tmp_path: Path) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, _rows([8000], "aaaa"))
    archive_path = stage_results.superseded_archive_path(branch)
    archive_path.parent.mkdir()
    archive_path.write_bytes(b"")
    before = branch.read_bytes()

    with pytest.raises(stage_results.SupersededRowsArchiveError):
        stage_results.update_branch_csv("ser", branch, [_rows([5000], "bbbb")], False, stage_results.dedupe_ser_dataframe)

    assert branch.read_bytes() == before
    assert archive_path.read_bytes() == b""


def test_merge_of_ablation_tables_moves_rows_to_the_archive(tmp_path: Path) -> None:
    canonical = tmp_path / "ser_vs_nm_mosk.csv"
    stage_results.atomic_write_csv(canonical, _rows([3000], "old1", use_ctrl=True))
    stage_results.atomic_write_csv(tmp_path / "ser_vs_nm_mosk__ctrl.csv", _rows([5000], "cccc", use_ctrl=True))

    core.merge_ablation_csvs_for_modes(["MoSK"], ["ser"], tmp_path)

    assert pd.read_csv(canonical)["pipeline_Nm_per_symbol"].tolist() == [5000]
    assert _archive(canonical)["pipeline_Nm_per_symbol"].tolist() == [3000]


def _archived_tree(root: Path) -> tuple[Path, Path]:
    data = root / "results" / "data"
    data.mkdir(parents=True)
    table = data / "ser_vs_nm_mosk.csv"
    stage_results.atomic_write_csv(table, _rows([5000], "bbbb"))
    stage_results.archive_superseded_rows(table, _rows([8000], "aaaa"))
    return table, stage_results.superseded_archive_path(table)


def test_table_patterns_do_not_find_the_archive(tmp_path: Path, monkeypatch, capsys) -> None:
    table, archive = _archived_tree(tmp_path)
    data = table.parent

    assert sorted(data.glob("ser_vs_nm*.csv")) == [table]
    assert stage_results.discover_stage_suffixes("ser", "MoSK", data) == {""}
    maintenance_suite.list_resources(tmp_path, ["ser"])
    assert "superseded" not in capsys.readouterr().out
    monkeypatch.setattr(workspace, "DATA_DIR", data)
    assert workspace.discover_nm_values(["mosk"]) == [5000]


def test_reset_of_stage_1_keeps_the_archive(tmp_path: Path) -> None:
    table, archive = _archived_tree(tmp_path)

    assert not any(path == archive or archive.is_relative_to(path) for path in resolve_stage_reset_targets(tmp_path, ["1"]))
    reset_stage(tmp_path, ["1"], MaintenanceContext(project_root=tmp_path, log_path=None), verbose=False)

    assert not table.exists()
    assert archive.exists()
    assert pd.read_csv(archive)["pipeline_Nm_per_symbol"].tolist() == [8000]


def test_nuke_results_removes_the_archive(tmp_path: Path) -> None:
    _table, archive = _archived_tree(tmp_path)
    args = SimpleNamespace(nuke_results=True, yes=True, maintenance_log="none", maintenance_dry_run=False)

    assert maintenance_suite.execute_maintenance_flags(args, tmp_path)

    assert not archive.exists()
    assert not archive.parent.exists()


class _InlinePool:
    _max_workers = 1

    def get_pool(self, max_workers: Any = None) -> "_InlinePool":
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    def cancel_pending(self) -> None:
        pass

    def force_kill(self) -> None:
        pass

    def shutdown(self, *args: Any, **kwargs: Any) -> None:
        pass


@pytest.fixture
def stage1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., int]:
    """Run Stage 1 for MoSK with a stand-in engine whose SER falls from 0.5 to 0 between 6000 and 7000."""

    def fake_run_sequence(cfg: dict) -> dict:
        nm = float(cfg["pipeline"]["Nm_per_symbol"])
        length = int(cfg["pipeline"]["sequence_length"])
        return {
            "errors": length // 2 if nm < 6500 else 0,
            "sequence_length": length,
            "stats_da": [],
            "stats_sero": [],
            "transport_boundary": str(cfg.get("transport", {}).get("boundary", "free_space")),
        }

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(core, "global_pool", _InlinePool())
    monkeypatch.setattr(core, "calibrate_thresholds_cached", lambda *args, **kwargs: {})
    monkeypatch.setattr(core, "_measure_rho_for_seed", lambda cfg, mode: float("nan"))
    monkeypatch.setattr(core, "estimate_isi_overlap_ratio", lambda cfg: 0.0)
    monkeypatch.setattr(core, "read_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "write_seed_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(core, "project_root", tmp_path)
    monkeypatch.setattr(core, "run_zero_signal_noise_analysis", lambda **kwargs: None)
    for name in ("MCVD_CONFIG_PATH", "MCVD_PROGRESS_PATH", "MCVD_DASHBOARD_CLEANUP_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    default_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))

    def run(boundary: str, nm_grid: str, *extra: str) -> int:
        cfg = core.deepcopy(default_cfg)
        cfg.setdefault("transport", {})["boundary"] = boundary
        config_path = tmp_path / f"{boundary}.yaml"
        config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return run_core_stages.main(
            [
                "--config", str(config_path), "--mode", "MoSK", "--run-stages", "1", "--nm-grid", nm_grid,
                "--num-seeds", "2", "--sequence-length", "10", "--progress", "none", "--no-log",
                "--no-transcript", "--disable-isi", "--max-workers", "1", *extra,
            ]
        )

    return run


def test_stage1_with_automatic_refinement_writes_rows_of_one_configuration(stage1, tmp_path: Path, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert stage1("free_space", "5000,8000", "--ser-refine", "--ser-refine-points", "2") == 0

    data = tmp_path / "results" / "data"
    for name in ("ser_vs_nm_mosk.csv", "ser_vs_nm_mosk__noctrl.csv"):
        table = pd.read_csv(data / name)
        assert len(table) > 2, "the refinement added budgets between 5000 and 8000"
        assert table[HASH].notna().all()
        assert table[HASH].nunique() == 1
    assert "moved" not in caplog.text
    assert not (data / stage_results.SUPERSEDED_DIR_NAME).exists()


def test_stage1_stops_when_the_archive_cannot_be_written(stage1, tmp_path: Path) -> None:
    assert stage1("free_space", "5000,8000") == 0
    data = tmp_path / "results" / "data"
    canonical = data / "ser_vs_nm_mosk.csv"
    branch = data / "ser_vs_nm_mosk__noctrl.csv"
    canonical_before = canonical.read_bytes()
    branch_before = pd.read_csv(branch)
    _block_archive_folder(data)

    with pytest.raises(stage_results.SupersededRowsArchiveError):
        stage1("reflecting_plane", "5000")

    assert canonical.read_bytes() == canonical_before
    # The sweep appends its rows to the branch as it goes; every earlier row is still there.
    branch_after = pd.read_csv(branch)
    key = ["pipeline_Nm_per_symbol", HASH]
    assert set(map(tuple, branch_before[key].values)) <= set(map(tuple, branch_after[key].values))
