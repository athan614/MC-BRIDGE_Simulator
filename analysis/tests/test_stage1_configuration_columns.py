"""The SER-versus-budget table keeps one configuration per curve and records the engine options."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pytest
import yaml

from analysis import core_analysis_backend as core
from analysis import run_core_stages
from analysis.services import stage_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HASH = stage_results.SWEEP_BASE_CONFIG_HASH_COLUMN


def _rows(nm_values: list[int], config_hash: str | None, use_ctrl: bool = False) -> pd.DataFrame:
    rows = []
    for nm in nm_values:
        row: dict[str, Any] = {"pipeline_Nm_per_symbol": nm, "ser": 0.1, "use_ctrl": use_ctrl}
        if config_hash is not None:
            row[HASH] = config_hash
        rows.append(row)
    return pd.DataFrame(rows)


def _nm_values(path: Path) -> list[int]:
    df = pd.read_csv(path)
    return sorted(int(value) for value in df["pipeline_Nm_per_symbol"])


def test_branch_update_drops_rows_of_another_configuration(tmp_path: Path, caplog) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, pd.concat([_rows([8000], "aaaa"), _rows([3000], None)]))

    with caplog.at_level(logging.WARNING, logger="analysis.services.stage_results"):
        combined = stage_results.update_branch_csv(
            "ser", branch, [_rows([5000], "bbbb")], False, stage_results.dedupe_ser_dataframe
        )

    assert sorted(combined["pipeline_Nm_per_symbol"]) == [5000]
    assert _nm_values(branch) == [5000]
    message = caplog.text
    assert "moved 2 row(s) computed with another configuration" in message
    assert str(stage_results.superseded_archive_path(branch)) in message
    assert "1 row(s) of aaaa" in message and "1 row(s) of <none recorded>" in message
    assert "configuration bbbb" in message


def test_branch_update_with_the_same_configuration_keeps_every_budget(tmp_path: Path, caplog) -> None:
    branch = tmp_path / "ser_vs_nm_mosk__noctrl.csv"
    stage_results.atomic_write_csv(branch, _rows([5000], "aaaa"))

    with caplog.at_level(logging.WARNING, logger="analysis.services.stage_results"):
        stage_results.update_branch_csv("ser", branch, [_rows([8000], "aaaa")], False, stage_results.dedupe_ser_dataframe)

    assert _nm_values(branch) == [5000, 8000]
    assert "moved" not in caplog.text
    assert not stage_results.superseded_archive_path(branch).exists()


def test_other_tables_are_not_filtered(tmp_path: Path) -> None:
    branch = tmp_path / "isi_tradeoff_mosk__noctrl.csv"
    old = pd.DataFrame([{"pipeline.guard_factor": 0.1, "ser": 0.1, "use_ctrl": False, HASH: "aaaa"}])
    new = pd.DataFrame([{"pipeline.guard_factor": 0.2, "ser": 0.1, "use_ctrl": False, HASH: "bbbb"}])
    stage_results.atomic_write_csv(branch, old)

    combined = stage_results.update_branch_csv("isi", branch, [new], False, stage_results.dedupe_isi_dataframe)

    assert len(combined) == 2


@pytest.mark.parametrize("merge", ["services", "backend"])
def test_canonical_merge_keeps_each_ctrl_state_to_its_branch_configuration(tmp_path: Path, caplog, merge: str) -> None:
    canonical = tmp_path / "ser_vs_nm_csk.csv"
    branch_ctrl = tmp_path / "ser_vs_nm_csk__ctrl.csv"
    branch_noctrl = tmp_path / "ser_vs_nm_csk__noctrl.csv"
    stage_results.atomic_write_csv(
        canonical,
        pd.concat([_rows([3000], "old1", use_ctrl=True), _rows([4000], "old2", use_ctrl=False), _rows([6000], None, True)]),
    )
    stage_results.atomic_write_csv(branch_ctrl, _rows([5000, 8000], "cccc", use_ctrl=True))
    stage_results.atomic_write_csv(branch_noctrl, _rows([5000], "nnnn", use_ctrl=False))
    merge_fn = stage_results.merge_branch_csv if merge == "services" else core._merge_branch_csv

    with caplog.at_level(logging.WARNING, logger="analysis.services.stage_results"):
        merge_fn(canonical, [branch_ctrl, branch_noctrl], stage_results.dedupe_ser_dataframe)

    df = pd.read_csv(canonical)
    kept = sorted((bool(row.use_ctrl), int(row.pipeline_Nm_per_symbol), row[HASH]) for _, row in df.iterrows())
    assert kept == [(False, 5000, "nnnn"), (True, 5000, "cccc"), (True, 8000, "cccc")]
    assert "use_ctrl=True" in caplog.text and "use_ctrl=False" in caplog.text


def test_canonical_rows_of_a_ctrl_state_without_branch_rows_are_kept(tmp_path: Path) -> None:
    canonical = tmp_path / "ser_vs_nm_csk.csv"
    branch_ctrl = tmp_path / "ser_vs_nm_csk__ctrl.csv"
    stage_results.atomic_write_csv(canonical, _rows([4000], "old2", use_ctrl=False))
    stage_results.atomic_write_csv(branch_ctrl, _rows([5000], "cccc", use_ctrl=True))

    stage_results.merge_branch_csv(canonical, [branch_ctrl], stage_results.dedupe_ser_dataframe)

    assert sorted(pd.read_csv(canonical)["pipeline_Nm_per_symbol"]) == [4000, 5000]


def test_base_hash_ignores_the_swept_value_seed_budget_and_grids() -> None:
    cfg = core.load_processed_config(core.preprocess_config_full, PROJECT_ROOT / "config" / "default.yaml")
    other_point = core.deepcopy(cfg)
    other_point["pipeline"]["Nm_per_symbol"] = 12345
    other_point["pipeline"]["sequence_length"] = 77
    other_point["Nm_range"] = {"MoSK": [1, 2, 3]}
    other_point["_watchdog_secs"] = 5
    other_point["_resume_active"] = True
    reflecting = core.deepcopy(cfg)
    reflecting.setdefault("transport", {})["boundary"] = "reflecting_plane"
    fewer_sites = core.deepcopy(cfg)
    fewer_sites["binding"]["N_sites"] = 6_000_000

    base = core._sweep_base_config_hash(cfg, "pipeline.Nm_per_symbol")

    assert core._sweep_base_config_hash(other_point, "pipeline.Nm_per_symbol") == base
    assert core._sweep_base_config_hash(reflecting, "pipeline.Nm_per_symbol") != base
    assert core._sweep_base_config_hash(fewer_sites, "pipeline.Nm_per_symbol") != base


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
def stage1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., Path]:
    """Run Stage 1 for MoSK with a stand-in engine; returns the canonical table path."""

    def fake_run_sequence(cfg: dict) -> dict:
        boundary = str(cfg.get("transport", {}).get("boundary", "free_space"))
        return {
            "errors": 1,
            "sequence_length": int(cfg["pipeline"]["sequence_length"]),
            "stats_da": [],
            "stats_sero": [],
            "transport_boundary": boundary,
            "detection_window_anchor": str(cfg["detection"].get("decision_window_anchor", "")),
            "detection_window_start_s": float("nan"),
            "warmup_symbols": 0,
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
    # Stage 1 also measures zero-signal noise; that part is not under test here.
    monkeypatch.setattr(core, "run_zero_signal_noise_analysis", lambda **kwargs: None)
    for name in ("MCVD_CONFIG_PATH", "MCVD_PROGRESS_PATH", "MCVD_DASHBOARD_CLEANUP_MANIFEST"):
        monkeypatch.delenv(name, raising=False)

    default_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    plane_cfg = core.deepcopy(default_cfg)
    plane_cfg.setdefault("transport", {})["boundary"] = "reflecting_plane"
    configs = {"free_space": default_cfg, "reflecting_plane": plane_cfg}

    def run(boundary: str, nm_grid: str) -> Path:
        config_path = tmp_path / f"{boundary}.yaml"
        config_path.write_text(yaml.safe_dump(configs[boundary]), encoding="utf-8")
        exit_code = run_core_stages.main(
            [
                "--config", str(config_path), "--mode", "MoSK", "--run-stages", "1", "--nm-grid", nm_grid,
                "--num-seeds", "2", "--sequence-length", "10", "--progress", "none", "--no-log",
                "--no-transcript", "--disable-isi", "--max-workers", "1",
            ]
        )
        assert exit_code == 0
        return tmp_path / "results" / "data" / "ser_vs_nm_mosk.csv"

    return run


def test_stage1_table_holds_one_configuration_and_records_the_options(stage1, caplog) -> None:
    canonical = stage1("free_space", "5000,8000")
    first = pd.read_csv(canonical)
    assert sorted(first["pipeline_Nm_per_symbol"]) == [5000, 8000]
    assert set(first["transport_boundary"]) == {"free_space"}
    assert set(first["decision_window_anchor"]) == {"tail"}
    assert set(first["warmup_symbols"]) == {0}
    assert first["decision_window_start_s"].isna().all()
    assert first[HASH].nunique() == 1

    with caplog.at_level(logging.WARNING, logger="analysis.services.stage_results"):
        stage1("reflecting_plane", "5000")

    second = pd.read_csv(canonical)
    assert sorted(second["pipeline_Nm_per_symbol"]) == [5000]
    assert set(second["transport_boundary"]) == {"reflecting_plane"}
    # Both rows of the first configuration are kept in the archive, also the one
    # at the budget the second run computed again.
    assert f"2 row(s) of {first[HASH].iloc[0]}" in caplog.text
    archived = pd.read_csv(stage_results.superseded_archive_path(canonical))
    assert sorted(archived["pipeline_Nm_per_symbol"]) == [5000, 8000]
    assert set(archived["transport_boundary"]) == {"free_space"}

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="analysis.services.stage_results"):
        stage1("reflecting_plane", "8000")

    third = pd.read_csv(canonical)
    assert sorted(third["pipeline_Nm_per_symbol"]) == [5000, 8000]
    assert third[HASH].nunique() == 1
    assert "moved" not in caplog.text
    assert len(pd.read_csv(stage_results.superseded_archive_path(canonical))) == 2
