"""--reset-stage removes what a stage writes, and only that.

Each stage gets one file of every kind it writes (tables and their branches,
metadata sidecars, resume records, staging shards, seed caches, anchor files,
figures). The paths come from the functions that write them where there is one.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import core_analysis_backend as core
from analysis.common import maintenance_suite
from analysis.common.maintenance_suite import MaintenanceContext, reset_stage, resolve_stage_reset_targets
from analysis.dashboard import workspace
from analysis.stages import stage09_ts_anchors

STAGES = ("1", "2", "3", "4", "8", "9", "10", "11", "12")


def _stage_outputs(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Path]]:
    monkeypatch.setattr(core, "project_root", root)
    monkeypatch.setattr(stage09_ts_anchors, "project_root", root)
    data = root / "results" / "data"
    cache = root / "results" / "cache"
    figures = root / "results" / "figures"

    def tables(*names: str) -> list[Path]:
        paths: list[Path] = []
        for name in names:
            paths += [data / name, data / f"{name}.meta.json"]
        return paths

    def seed(mode: str, sweep: str, value: float, tag: str) -> Path:
        return core.seed_cache_path(mode, sweep, value, 7, True, core._compose_correlation_cache_tag(tag, "measured"))

    return {
        "1": [
            *tables("ser_vs_nm_mosk.csv", "ser_vs_nm_mosk__ctrl.csv", "ser_vs_nm_mosk__noctrl.csv"),
            *tables("ser_vs_nm_csk_da_sero.csv", "noise_only_mosk.csv"),
            data / "noise_only_mosk.meta.json",
            data / ".staging" / "ser_vs_nm_mosk__ctrl__11_22.csv",
            core.seed_cache_path("MoSK", "ser_vs_nm", 5000, 7, True, core._compose_correlation_cache_tag(None, "measured")),
        ],
        "2": [
            *tables("lod_vs_distance_mosk.csv", "lod_vs_distance_mosk__ctrl.csv"),
            *tables("ser_snr_vs_distance_mosk.csv", "ser_snr_vs_distance_mosk__ctrl.csv"),
            data / "lod_vs_distance_mosk__ctrl.csv.lock",
            core._shared_nm_anchor_file(data, "dist", "MoSK", "", "corr_measured"),
            seed("MoSK", "lod_search", 5000, "d25um"),
            seed("MoSK", "lod_vs_distance", 25, "dist"),
            core._lod_state_path("MoSK", 25, True, core._compose_correlation_cache_tag("d25um", "measured")),
        ],
        "3": [
            *tables("device_fom_mosk.csv", "device_fom_mosk__ctrl.csv"),
            core._shared_nm_anchor_file(data, "device", "MoSK", "", ""),
            seed("MoSK", "custom_sweep", 0.001, "device_fom_gm_mosk"),
            figures / "fig_device_fom.png",
        ],
        "4": [
            *tables("guard_frontier_mosk.csv", "guard_tradeoff_mosk__ctrl.csv"),
            *tables("isi_tradeoff_mosk.csv", "isi_tradeoff_mosk__noctrl.csv"),
            *tables("isi_grid_hybrid.csv", "isi_grid_hybrid__ctrl.csv", "isi_grid_hybrid__noctrl.csv"),
            data / "isi_grid_hybrid__ctrl.resume.json",
            data / "isi_grid_hybrid__ctrl.csv.bak_20261120_101010",
            data / "isi_grid_hybrid__ctrl.resume.json.bak_20261120_101010",
            data / ".staging" / "isi_grid_hybrid__noctrl__11_22.csv",
            data / ".staging" / "isi_tradeoff_mosk__ctrl__11_22.csv",
            seed("Hybrid", "isi_tradeoff", 0.5, "guard_frontier_hybrid_25_ctrl"),
            seed("MoSK", "isi_tradeoff", 0.5, ""),
            figures / "fig_guard_frontier.png",
        ],
        "8": [
            data / "sensitivity_T_mosk.csv",
            data / "sensitivity_ctrl_regime_mosk.csv",
            data / "sensitivity_ctrl_regime_ctrl_delta_mosk.csv",
            data / ".tmp_sensitivity" / "sensitivity_T_mosk_run_pid12.csv",
            cache / "stage8_anchor_MoSK_d25_ser0.01_isi1.json",
            figures / "fig_sensitivity_T_mosk.png",
        ],
        "9": [
            *tables("snr_vs_ts_mosk.csv", "snr_panels_summary_mosk.csv", "snr_panels_summary_d25_mosk_all.csv"),
            data / "stage09_parts" / "snr_vs_ts_mosk_part1.csv",
            stage09_ts_anchors.build_anchor_cache_path("MoSK", 25.0, 0.01, True, True, "measured"),
            seed("MoSK", "snr_vs_ts", 20.0, "stage09_mosk_d25_caldisjoint_v2"),
            figures / "fig_snr_vs_ts_mosk.png",
        ],
        "10": [
            data / "capacity_bounds_mosk.csv",
            data / "capacity_bounds_table.tex",
            figures / "fig_capacity_mosk.png",
        ],
        "11": [figures / "fig_hybrid_multidim_benchmarks.png"],
        "12": [*tables("hybrid_hds_grid.csv"), data / "hybrid_hds_grid.csv.lock"],
    }


def _shared_files(root: Path) -> list[Path]:
    """Files that belong to no single stage and that no stage reset may remove."""
    data = root / "results" / "data"
    return [
        data / "thresholds_mosk_0123456789abcdef.json",
        root / "results" / "cache" / "run_master_state.json",
        root / "results" / "logs" / "run.log",
    ]


def _write(paths: list[Path]) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, list[Path]]]:
    outputs = _stage_outputs(tmp_path, monkeypatch)
    _write([path for paths in outputs.values() for path in paths] + _shared_files(tmp_path))
    return tmp_path, outputs


def _covered(path: Path, targets: list[Path]) -> bool:
    resolved = {target.resolve() for target in targets}
    return any(candidate in resolved for candidate in (path.resolve(), *path.resolve().parents))


@pytest.mark.parametrize("stage", STAGES)
def test_reset_targets_cover_every_output_of_the_stage(tree, stage: str) -> None:
    root, outputs = tree
    targets = resolve_stage_reset_targets(root, [stage])

    missing = [str(path.relative_to(root)) for path in outputs[stage] if not _covered(path, targets)]
    assert missing == []
    foreign = [
        str(path.relative_to(root))
        for other, paths in outputs.items()
        if other != stage
        for path in paths
        if _covered(path, targets)
    ]
    foreign += [str(path.relative_to(root)) for path in _shared_files(root) if _covered(path, targets)]
    assert foreign == []


@pytest.mark.parametrize("stage", STAGES)
def test_dry_run_lists_the_files_and_removes_nothing(tree, stage: str, monkeypatch, capsys) -> None:
    root, outputs = tree
    monkeypatch.setattr(sys, "stdin", None)
    args = SimpleNamespace(yes=False, maintenance_log=None, maintenance_dry_run=True, reset_stage=[stage])

    assert maintenance_suite.execute_maintenance_flags(args, root)

    listed = [
        root / line.split("would remove ", 1)[1].strip()
        for line in capsys.readouterr().out.splitlines()
        if "would remove " in line
    ]
    assert all(_covered(path, listed) for path in outputs[stage])
    assert all(path.exists() for paths in outputs.values() for path in paths)


@pytest.mark.parametrize("stage", STAGES)
def test_reset_removes_the_stage_outputs_and_nothing_else(tree, stage: str) -> None:
    root, outputs = tree
    ctx = MaintenanceContext(project_root=root, log_path=None)

    reset_stage(root, [stage], ctx, verbose=False)

    assert [str(path.relative_to(root)) for path in outputs[stage] if path.exists()] == []
    others = [path for other, paths in outputs.items() if other != stage for path in paths] + _shared_files(root)
    assert [str(path.relative_to(root)) for path in others if not path.exists()] == []


@pytest.mark.parametrize("stage", STAGES)
def test_dashboard_reset_preview_matches_the_command_line(tree, stage: str, monkeypatch) -> None:
    root, _outputs = tree
    monkeypatch.setattr(workspace, "PROJECT_ROOT", root)

    preview = workspace.preview_stage_reset([stage])

    assert sorted(map(str, preview)) == sorted(map(str, resolve_stage_reset_targets(root, [stage])))
