"""Tests for workspace discovery, previews, cleanup, and path safety."""

from pathlib import Path
import json
import os
import time

import pandas as pd
import pytest

from analysis.dashboard import workspace
from analysis.dashboard import progress_view
from analysis.dashboard.state_paths import DASHBOARD_STATE_DIR_ENV


def _patch_workspace_roots(monkeypatch, repo_root: Path) -> None:
    results_root = repo_root / "results"
    monkeypatch.setattr(workspace, "PROJECT_ROOT", repo_root)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_root)
    monkeypatch.setattr(workspace, "DATA_DIR", results_root / "data")
    monkeypatch.setattr(workspace, "FIGURES_DIR", results_root / "figures")
    monkeypatch.setattr(workspace, "TABLES_DIR", results_root / "tables")
    monkeypatch.setattr(workspace, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(workspace, "CACHE_DIR", results_root / "cache")
    monkeypatch.setattr(workspace, "DASHBOARD_DIR", results_root / "dashboard")
    monkeypatch.setattr(workspace, "DELETE_STAGING_DIR", results_root / ".dashboard_delete_staging")
    monkeypatch.setattr(workspace, "QUARANTINE_DIR", results_root / "quarantine")
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": workspace.DATA_DIR,
            "figures": workspace.FIGURES_DIR,
            "logs": workspace.LOGS_DIR,
            "cache": workspace.CACHE_DIR,
            "tables": workspace.TABLES_DIR,
            "dashboard": workspace.DASHBOARD_DIR,
            "quarantine": workspace.QUARANTINE_DIR,
        },
    )
    workspace.ensure_results_tree()


def test_delete_workspace_paths_refuses_outside_results(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    outside_file = repo_root / "outside.txt"
    outside_file.write_text("leave me alone", encoding="utf-8")

    result = workspace.delete_workspace_paths([outside_file], include_related=False)

    assert outside_file.exists()
    assert result["removed_count"] == 0
    assert result["errors"]
    assert "outside results/" in result["errors"][0]


def test_delete_workspace_paths_removes_csv_sidecars(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_hybrid_demo.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n", encoding="utf-8")
    meta_path = csv_path.with_suffix(".csv.meta.json")
    meta_path.write_text('{"rows": 1}', encoding="utf-8")

    result = workspace.delete_workspace_paths([csv_path], include_related=True)

    assert result["removed_count"] == 2
    assert not csv_path.exists()
    assert not meta_path.exists()


def test_delete_workspace_paths_refuses_locked_csv_target(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_hybrid_demo.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n", encoding="utf-8")
    lock_path = csv_path.with_suffix(".csv.lock")
    lock_path.write_text("lock", encoding="utf-8")

    result = workspace.delete_workspace_paths([csv_path], include_related=True)

    assert result["removed_count"] == 0
    assert result["errors"]
    assert "locked target" in result["errors"][0]
    assert csv_path.exists()
    assert lock_path.exists()


def test_delete_workspace_paths_include_related_preserves_same_prefix_neighbors(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "foo.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    meta_path = csv_path.with_suffix(".csv.meta.json")
    meta_path.write_text('{"rows": 1}', encoding="utf-8")
    meta_backup = workspace.DATA_DIR / "foo.csv.meta.json.bak"
    meta_backup.write_text("backup", encoding="utf-8")
    lock_backup = workspace.DATA_DIR / "foo.csv.lock.old"
    lock_backup.write_text("backup", encoding="utf-8")
    other_csv = workspace.DATA_DIR / "foo_other.csv"
    other_csv.write_text("Nm,ser\n200,0.2\n", encoding="utf-8")

    result = workspace.delete_workspace_paths([csv_path], include_related=True)

    assert result["removed_count"] == 2
    assert not csv_path.exists()
    assert not meta_path.exists()
    assert meta_backup.exists()
    assert lock_backup.exists()
    assert other_csv.exists()


def test_delete_workspace_paths_directory_target_preserves_sibling_subtrees(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    wctrl_dir = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl" / "100"
    noctrl_dir = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_noctrl" / "100"
    wctrl_dir.mkdir(parents=True, exist_ok=True)
    noctrl_dir.mkdir(parents=True, exist_ok=True)
    (wctrl_dir / "seed_1.json").write_text("{}", encoding="utf-8")
    (noctrl_dir / "seed_2.json").write_text("{}", encoding="utf-8")

    result = workspace.delete_workspace_paths([wctrl_dir.parent], include_related=True)

    assert result["removed_count"] == 1
    assert not wctrl_dir.parent.exists()
    assert noctrl_dir.parent.exists()


def test_delete_workspace_paths_refuses_reparse_or_symlink_targets(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    target = workspace.DATA_DIR / "unsafe.csv"
    target.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    monkeypatch.setattr(workspace, "_is_reparse_or_symlink", lambda path: path == target)

    result = workspace.delete_workspace_paths([target], include_related=False)

    assert target.exists()
    assert result["removed_count"] == 0
    assert result["errors"]
    assert "reparse point" in result["errors"][0]


def test_delete_workspace_paths_relocates_directory_before_recursive_delete(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    target = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl"
    target.mkdir(parents=True, exist_ok=True)
    (target / "seed_1.json").write_text("{}", encoding="utf-8")

    relocated_paths: list[Path] = []
    original_relocate = workspace._relocate_for_deletion

    def tracking_relocate(path: Path) -> Path:
        relocated = original_relocate(path)
        relocated_paths.append(relocated)
        assert not path.exists()
        assert workspace._path_within(workspace.DELETE_STAGING_DIR, relocated)
        return relocated

    monkeypatch.setattr(workspace, "_relocate_for_deletion", tracking_relocate)

    result = workspace.delete_workspace_paths([target], include_related=False)

    assert result["removed_count"] == 1
    assert not target.exists()
    assert relocated_paths
    assert all(not path.exists() for path in relocated_paths)


def test_discover_cache_entries_aggregates_directory_stats_without_rewalking_dirs(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    cache_a = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl" / "100"
    cache_b = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl" / "200"
    cache_a.mkdir(parents=True, exist_ok=True)
    cache_b.mkdir(parents=True, exist_ok=True)
    (cache_a / "seed_1.json").write_text("12345", encoding="utf-8")
    (cache_b / "seed_2.json").write_text("123", encoding="utf-8")

    def fail_rewalk(path: Path) -> tuple[int, int]:
        raise AssertionError(f"unexpected recursive directory stat for {path}")

    monkeypatch.setattr(workspace, "_directory_stats", fail_rewalk)

    records = workspace.discover_cache_entries(max_depth=3)
    by_relative_path = {record["relative_path"]: record for record in records}

    parent_record = by_relative_path["results/cache/hybrid/ser_vs_nm_wctrl"]
    assert parent_record["file_count"] == 2
    assert parent_record["size_bytes"] == 8


def test_recursive_workspace_search_is_query_filtered_and_bounded(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    for idx in range(20):
        path = workspace.DATA_DIR / f"other_{idx}.csv"
        path.write_text("x\n1\n", encoding="utf-8")
    for idx in range(4):
        path = workspace.DATA_DIR / f"target_{idx}.csv"
        path.write_text("x\n1\n", encoding="utf-8")

    original_record_for_path = workspace.workspace_record_for_path
    materialized: list[Path] = []

    def tracking_record_for_path(path: Path, *, include_dir_stats: bool = True) -> dict[str, object]:
        materialized.append(path)
        return original_record_for_path(path, include_dir_stats=include_dir_stats)

    monkeypatch.setattr(workspace, "workspace_record_for_path", tracking_record_for_path)

    records = workspace.discover_workspace_children(
        workspace.RESULTS_DIR,
        recursive=True,
        include_dir_stats=False,
        query="target",
        limit=2,
    )

    assert len(records) == 2
    assert all("target" in str(record["relative_path"]) for record in records)
    assert len(materialized) == 2


def test_recursive_workspace_search_scan_limit_bounds_sparse_queries(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    for idx in range(20):
        path = workspace.DATA_DIR / f"other_{idx}.csv"
        path.write_text("x\n1\n", encoding="utf-8")

    checked: list[Path] = []

    def never_matches(path: Path, tokens: tuple[str, ...]) -> bool:
        checked.append(path)
        return False

    monkeypatch.setattr(workspace, "_path_matches_workspace_query", never_matches)

    records = workspace.discover_workspace_children(
        workspace.DATA_DIR,
        recursive=True,
        include_dir_stats=False,
        query="missing",
        limit=2,
        scan_limit=5,
    )

    assert records == []
    assert len(checked) == 5


def test_preview_seed_cache_requires_explicit_sweep_selection(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    mode_dir = workspace.CACHE_DIR / "hybrid"
    seed_dir = mode_dir / "ser_vs_nm_wctrl" / "100"
    lod_dir = mode_dir / "lod_state" / "wctrl"
    seed_dir.mkdir(parents=True, exist_ok=True)
    lod_dir.mkdir(parents=True, exist_ok=True)

    assert workspace.preview_seed_cache(None, ["Hybrid"]) == []
    assert workspace.preview_seed_cache(["all"], ["Hybrid"]) == []

    preview = {workspace.repo_relative(path) for path in workspace.preview_seed_cache(["ser_vs_nm"], ["Hybrid"])}

    assert "results/cache/hybrid/ser_vs_nm_wctrl" in preview
    assert "results/cache/hybrid/lod_state" not in preview


def test_run_clear_seed_cache_refuses_whole_mode_cache_clears(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    mode_dir = workspace.CACHE_DIR / "hybrid"
    (mode_dir / "ser_vs_nm_wctrl" / "100").mkdir(parents=True, exist_ok=True)

    result = workspace.run_clear_seed_cache(["all"], ["Hybrid"])

    assert result["removed_count"] == 0
    assert result["errors"]
    assert mode_dir.exists()


def test_preview_stage_reset_scopes_to_matching_stage_outputs(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    stage1_csv = workspace.DATA_DIR / "ser_vs_nm_csk.csv"
    stage1_csv.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    stage2_csv = workspace.DATA_DIR / "lod_vs_distance_csk.csv"
    stage2_csv.write_text("distance_um,lod_nm\n25,1200\n", encoding="utf-8")

    preview = workspace.preview_stage_reset([1])
    preview_paths = {path.name for path in preview}

    assert "ser_vs_nm_csk.csv" in preview_paths
    assert "lod_vs_distance_csk.csv" not in preview_paths


def test_preview_stage_reset_includes_stage_owned_staging_shards(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    staging_dir = workspace.DATA_DIR / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    stage1_shard = staging_dir / "ser_vs_nm_hybrid__ctrl__123_456.csv"
    stage1_shard.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")
    stage2_shard = staging_dir / "lod_vs_distance_hybrid__123_456.csv"
    stage2_shard.write_text("distance_um,lod_nm\n25,1200\n", encoding="utf-8")

    preview = workspace.preview_stage_reset([1])
    preview_paths = {path.name for path in preview}

    assert "ser_vs_nm_hybrid__ctrl__123_456.csv" in preview_paths
    assert "lod_vs_distance_hybrid__123_456.csv" not in preview_paths


def test_run_stage_reset_removes_stage_owned_staging_shards(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    staging_dir = workspace.DATA_DIR / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    stage1_shard = staging_dir / "ser_vs_nm_hybrid__ctrl__123_456.csv"
    stage1_shard.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")
    stage2_shard = staging_dir / "lod_vs_distance_hybrid__123_456.csv"
    stage2_shard.write_text("distance_um,lod_nm\n25,1200\n", encoding="utf-8")

    result = workspace.run_stage_reset([1])

    assert result["removed_count"] >= 1
    assert not stage1_shard.exists()
    assert stage2_shard.exists()


def test_plan_stage_reset_scope_preserves_other_modes_and_shared_ablation_outputs(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csk_csv = workspace.DATA_DIR / "ser_vs_nm_csk.csv"
    csk_csv.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")

    hybrid_csv = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    hybrid_csv.write_text("Nm,ser,use_ctrl\n100,0.1,True\n100,0.2,False\n", encoding="utf-8")
    hybrid_meta = hybrid_csv.with_suffix(".csv.meta.json")
    hybrid_meta.write_text(
        json.dumps({"categories": {"use_ctrl": ["True", "False"]}}, indent=2),
        encoding="utf-8",
    )

    hybrid_ctrl_branch = workspace.DATA_DIR / "ser_vs_nm_hybrid__ctrl.csv"
    hybrid_ctrl_branch.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")
    hybrid_noctrl_branch = workspace.DATA_DIR / "ser_vs_nm_hybrid__noctrl.csv"
    hybrid_noctrl_branch.write_text("Nm,ser,use_ctrl\n100,0.2,False\n", encoding="utf-8")

    plan = workspace.plan_stage_reset_scope([1], modes=["Hybrid"], ablation="on")

    selective_names = {path.name for path in plan["selective_targets"]}
    other_names = {path.name for path in plan["preserved_other_scope"]}
    shared_names = {path.name for path in plan["preserved_shared_outputs"]}

    assert "ser_vs_nm_hybrid__ctrl.csv" in selective_names
    assert "ser_vs_nm_csk.csv" in other_names
    assert "ser_vs_nm_hybrid__noctrl.csv" in other_names
    assert "ser_vs_nm_hybrid.csv" in shared_names
    assert plan["has_other_scope_conflict"] is True


def test_plan_stage_reset_scope_selectively_targets_branch_cache_directories(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    (workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl" / "100").mkdir(parents=True)
    (workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_noctrl" / "100").mkdir(parents=True)

    plan = workspace.plan_stage_reset_scope([1], modes=["Hybrid"], ablation="on")

    selective_paths = {workspace.repo_relative(path) for path in plan["selective_targets"]}
    other_paths = {workspace.repo_relative(path) for path in plan["preserved_other_scope"]}

    assert "results/cache/hybrid/ser_vs_nm_wctrl" in selective_paths
    assert "results/cache/hybrid/ser_vs_nm_wctrl/100" in selective_paths
    assert "results/cache/hybrid/ser_vs_nm_noctrl" in other_paths
    assert "results/cache/hybrid/ser_vs_nm_noctrl/100" in other_paths


def test_summarize_artifact_provenance_reads_exact_run_state_and_sidecars(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    state_file = workspace.CACHE_DIR / "run_master_state.json"
    state_file.write_text(
        json.dumps(
            {
                "_fingerprint": "abc123",
                "_launch_snapshot": {
                    "captured_at": 123.0,
                    "resolved_selection": {"stage_ids": [12]},
                    "resolved_args": {"run_stages": "1,8", "modes": "Hybrid", "ablation": "on"},
                    "config": {"resolved_path": "config/default.yaml", "sha256": "deadbeef"},
                },
            }
        ),
        encoding="utf-8",
    )
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid__ctrl.csv"
    csv_path.write_text("Nm,ser,use_ctrl\n100,0.1,True\n", encoding="utf-8")
    csv_path.with_suffix(".csv.meta.json").write_text(
        json.dumps(
            {
                "rows": 1,
                "generated_at": 456.0,
                "stage_ids": [9],
                "categories": {"mode": ["Hybrid"], "use_ctrl": ["True"]},
            }
        ),
        encoding="utf-8",
    )

    state_summary = workspace.summarize_artifact_provenance(state_file)
    csv_summary = workspace.summarize_artifact_provenance(csv_path)

    assert state_summary["kind"] == "pipeline_state"
    assert state_summary["provenance"] == "exact"
    assert state_summary["stage_ids"] == (12,)
    assert state_summary["config_sha256"] == "deadbeef"
    assert csv_summary["provenance"] == "best_effort"
    assert csv_summary["stage_ids"] == (9,)
    assert csv_summary["rows"] == 1
    assert csv_summary["mode_scope"] == "hybrid"
    assert csv_summary["ablation_scope"] == "ctrl"


def test_workspace_record_for_path_prefers_csv_sidecar_stage_metadata(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "unclassified.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    csv_path.with_suffix(".csv.meta.json").write_text(json.dumps({"stage_id": 9}), encoding="utf-8")

    record = workspace.workspace_record_for_path(csv_path)

    assert record["stage_id"] == 9
    assert record["stage_ids"] == (9,)
    assert record["stage_title"] == "09 Ts Sweep"


def test_discover_lod_distances_collects_csv_and_cache_values(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    (workspace.DATA_DIR / "lod_vs_distance_csk.csv").write_text(
        "distance_um,lod_nm\n25,1000\n50,1400\n",
        encoding="utf-8",
    )
    (workspace.CACHE_DIR / "csk" / "d75um").mkdir(parents=True)

    assert workspace.discover_lod_distances(["CSK"]) == [25, 50, 75]


def test_discover_lod_distances_includes_checkpoint_only_lod_state(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    state_path = workspace.CACHE_DIR / "hybrid" / "lod_state" / "wctrl" / "d125um_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{}", encoding="utf-8")

    assert workspace.discover_lod_distances(["Hybrid"]) == [125]


def test_run_clear_distance_updates_matching_rows_and_cache(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_csk.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n50,1400\n", encoding="utf-8")
    (workspace.CACHE_DIR / "csk" / "d25um").mkdir(parents=True)
    (workspace.CACHE_DIR / "csk" / "d50um").mkdir(parents=True)

    result = workspace.run_clear_distance([25], ["CSK"])

    remaining = pd.read_csv(csv_path)
    assert result["removed_count"] >= 1
    assert remaining["distance_um"].tolist() == [50]
    assert not (workspace.CACHE_DIR / "csk" / "d25um").exists()
    assert (workspace.CACHE_DIR / "csk" / "d50um").exists()


def test_run_clear_distance_updates_transport_scoped_cache(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_csk.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n50,1400\n", encoding="utf-8")
    cache_root = workspace.CACHE_DIR / "csk" / "transport_rectangular_v2" / "corr_measured"
    (cache_root / "d25um").mkdir(parents=True)
    (cache_root / "d50um").mkdir(parents=True)
    state_path = cache_root / "lod_state" / "wctrl" / "d25um_state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text("{}", encoding="utf-8")

    result = workspace.run_clear_distance([25], ["CSK"])

    remaining = pd.read_csv(csv_path)
    assert result["removed_count"] >= 1
    assert remaining["distance_um"].tolist() == [50]
    assert not (cache_root / "d25um").exists()
    assert not state_path.exists()
    assert (cache_root / "d50um").exists()


def test_run_clear_distance_aborts_if_corrupt_csv_quarantine_fails(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_csk.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n50,1400,extra\n", encoding="utf-8")
    cache_dir = workspace.CACHE_DIR / "csk" / "d25um"
    cache_dir.mkdir(parents=True)

    monkeypatch.setattr(
        workspace,
        "quarantine_artifact_bundle",
        lambda *args, **kwargs: {"quarantined": [], "errors": ["quarantine failed"]},
    )

    result = workspace.run_clear_distance([25], ["CSK"])

    assert result["removed_count"] == 0
    assert result["errors"]
    assert "quarantine failed" in result["errors"][0]
    assert csv_path.exists()
    assert cache_dir.exists()


def test_run_clear_nm_updates_matching_rows_and_cache(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "ser_vs_nm_csk.csv"
    csv_path.write_text("Nm,ser\n100,0.2\n200,0.1\n", encoding="utf-8")
    (workspace.CACHE_DIR / "csk" / "ser_vs_nm_demo" / "100").mkdir(parents=True)
    (workspace.CACHE_DIR / "csk" / "ser_vs_nm_demo" / "200").mkdir(parents=True)

    result = workspace.run_clear_nm([100], ["CSK"])

    remaining = pd.read_csv(csv_path)
    assert result["removed_count"] >= 1
    assert remaining["Nm"].tolist() == [200]
    assert not (workspace.CACHE_DIR / "csk" / "ser_vs_nm_demo" / "100").exists()
    assert (workspace.CACHE_DIR / "csk" / "ser_vs_nm_demo" / "200").exists()


def test_run_clear_nm_updates_transport_scoped_cache(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "ser_vs_nm_csk.csv"
    csv_path.write_text("Nm,ser\n100,0.2\n200,0.1\n", encoding="utf-8")
    cache_root = workspace.CACHE_DIR / "csk" / "transport_rectangular_v2" / "corr_measured" / "ser_vs_nm_wctrl"
    (cache_root / "100").mkdir(parents=True)
    (cache_root / "200").mkdir(parents=True)

    result = workspace.run_clear_nm([100], ["CSK"])

    remaining = pd.read_csv(csv_path)
    assert result["removed_count"] >= 1
    assert remaining["Nm"].tolist() == [200]
    assert not (cache_root / "100").exists()
    assert (cache_root / "200").exists()


def test_run_clear_nm_aborts_if_corrupt_csv_quarantine_fails(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "ser_vs_nm_csk.csv"
    csv_path.write_text("Nm,ser\n100,0.2\n200,0.1,extra\n", encoding="utf-8")
    cache_dir = workspace.CACHE_DIR / "csk" / "ser_vs_nm_demo" / "100"
    cache_dir.mkdir(parents=True)

    monkeypatch.setattr(
        workspace,
        "quarantine_artifact_bundle",
        lambda *args, **kwargs: {"quarantined": [], "errors": ["quarantine failed"]},
    )

    result = workspace.run_clear_nm([100], ["CSK"])

    assert result["removed_count"] == 0
    assert result["errors"]
    assert "quarantine failed" in result["errors"][0]
    assert csv_path.exists()
    assert cache_dir.exists()


def test_run_clear_distance_quarantines_corrupted_csv_before_cleanup(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_csk.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n50,1400,extra\n", encoding="utf-8")
    (workspace.CACHE_DIR / "csk" / "d25um").mkdir(parents=True)

    result = workspace.run_clear_distance([25], ["CSK"])

    assert result["quarantined"]
    assert not csv_path.exists()
    assert not (workspace.CACHE_DIR / "csk" / "d25um").exists()
    quarantine_root = repo_root / "results" / "quarantine"
    assert quarantine_root.exists()


def test_load_dataset_preview_reports_corrupt_csv(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "ser_vs_nm_csk.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n200,0.2,extra\n", encoding="utf-8")

    preview = workspace.load_dataset_preview(csv_path)

    assert preview["health"]["status"] == "corrupt"
    assert not preview["df"].empty


def test_load_dataset_preview_uses_bounded_csv_validation(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    seen_limits: list[int | None] = []

    def _fake_validate(path, *, kind="result", max_preview_rows=None):
        seen_limits.append(max_preview_rows)
        return pd.DataFrame({"Nm": [100], "ser": [0.1]}), workspace.ArtifactHealthReport(
            path=str(path),
            kind=kind,
            status="healthy",
            summary="ok",
            preview_safe=True,
        )

    monkeypatch.setattr(workspace, "validate_csv_artifact", _fake_validate)

    preview = workspace.load_dataset_preview(csv_path)

    assert seen_limits == [250]
    assert preview["health"]["status"] == "healthy"


def test_load_dataset_plot_data_uses_larger_bounded_frame(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    seen_limits: list[int | None] = []

    def _fake_validate(path, *, kind="result", max_preview_rows=None):
        seen_limits.append(max_preview_rows)
        return pd.DataFrame({"Nm": [100, 200], "ser": [0.1, 0.2]}), workspace.ArtifactHealthReport(
            path=str(path),
            kind=kind,
            status="healthy",
            summary="ok",
            preview_safe=True,
        )

    monkeypatch.setattr(workspace, "validate_csv_artifact", _fake_validate)

    payload = workspace.load_dataset_plot_data(csv_path, max_rows=1234)

    assert seen_limits == [1234]
    assert len(payload["df"]) == 2
    assert payload["row_limit"] == 1234
    assert payload["row_limited"] is False


def test_load_dataset_plot_data_marks_row_limited_frame(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")

    def _fake_validate(path, *, kind="result", max_preview_rows=None):
        return pd.DataFrame({"Nm": [100, 200], "ser": [0.1, 0.2]}), workspace.ArtifactHealthReport(
            path=str(path),
            kind=kind,
            status="healthy",
            summary="ok",
            preview_safe=True,
        )

    monkeypatch.setattr(workspace, "validate_csv_artifact", _fake_validate)

    payload = workspace.load_dataset_plot_data(csv_path, max_rows=2)

    assert payload["row_limited"] is True


def test_load_dataset_preview_refuses_reparse_or_symlink_path(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    monkeypatch.setattr(workspace, "_is_reparse_or_symlink", lambda path: Path(path) == csv_path)

    preview = workspace.load_dataset_preview(csv_path)

    assert preview["df"].empty
    assert preview["health"]["status"] == "warning"
    assert preview["health"]["preview_safe"] is False
    assert "symlink or reparse" in preview["health"]["summary"]


def test_artifact_health_summary_reports_corrupt_csv(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    csv_path = workspace.DATA_DIR / "lod_vs_distance_csk.csv"
    csv_path.write_text("distance_um,lod_nm\n25,1000\n50,1400,extra\n", encoding="utf-8")

    health = workspace.artifact_health_summary(csv_path, category="data")

    assert health["status"] == "corrupt"


def test_filter_workspace_records_handles_empty_categories_and_multi_token_search() -> None:
    records = [
        {
            "category": "cache",
            "category_label": "Cache",
            "stage_title": "02A LoD vs Distance",
            "relative_path": "results/cache/hybrid/lod_state.json",
            "description": "LoD checkpoint cache for Hybrid runs.",
            "parent": "results/cache/hybrid",
            "name": "lod_state.json",
            "size_bytes": 10,
            "modified": 10.0,
        },
        {
            "category": "data",
            "category_label": "Datasets",
            "stage_title": "09 Ts Sweep",
            "relative_path": "results/data/snr_vs_ts_hybrid.csv",
            "description": "Stage 9 timing sweep export.",
            "parent": "results/data",
            "name": "snr_vs_ts_hybrid.csv",
            "size_bytes": 20,
            "modified": 20.0,
        },
    ]

    assert workspace.filter_workspace_records(records, categories=[]) == []

    filtered = workspace.filter_workspace_records(
        records,
        categories=["cache"],
        stage_title="02A LoD vs Distance",
        query="hybrid lod",
    )

    assert [item["relative_path"] for item in filtered] == ["results/cache/hybrid/lod_state.json"]


def test_summarize_workspace_groups_aggregates_parent_scope() -> None:
    records = [
        {
            "parent": "results/cache/hybrid/ser_vs_nm",
            "name": "seed_1.json",
            "size_bytes": 3,
            "modified": 10.0,
            "is_dir": False,
        },
        {
            "parent": "results/cache/hybrid/ser_vs_nm",
            "name": "seed_2.json",
            "size_bytes": 5,
            "modified": 30.0,
            "is_dir": False,
        },
        {
            "parent": "results/data",
            "name": "ser_vs_nm_hybrid.csv",
            "size_bytes": 7,
            "modified": 20.0,
            "is_dir": False,
        },
    ]

    groups = workspace.summarize_workspace_groups(records, group_by="parent")

    assert groups[0]["label"] == "results/cache/hybrid/ser_vs_nm"
    assert groups[0]["count"] == 2
    assert groups[0]["size_bytes"] == 8
    assert groups[0]["size_label"] == "8.0 B"
    assert groups[0]["modified"] == 30.0
    assert groups[0]["modified_label"] == time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(30.0))


def test_filter_workspace_groups_supports_suffix_and_directory_groups() -> None:
    records = [
        {
            "parent": "results/cache/hybrid",
            "name": "seed_1.json",
            "size_bytes": 3,
            "modified": 10.0,
            "is_dir": False,
        },
        {
            "parent": "results/data",
            "name": "ser_vs_nm_hybrid.csv",
            "size_bytes": 5,
            "modified": 20.0,
            "is_dir": False,
        },
        {
            "parent": "results/cache/hybrid/ser_vs_nm",
            "name": "100",
            "size_bytes": 0,
            "modified": 5.0,
            "is_dir": True,
        },
    ]

    suffix_filtered = workspace.filter_workspace_groups(records, group_by="suffix", selected_groups=[".json"])
    directory_filtered = workspace.filter_workspace_groups(records, group_by="suffix", selected_groups=["Directory"])

    assert [item["name"] for item in suffix_filtered] == ["seed_1.json"]
    assert [item["name"] for item in directory_filtered] == ["100"]


def test_filter_workspace_group_summaries_matches_group_label_and_sample_path() -> None:
    groups = [
        {
            "label": "results/cache/hybrid/ser_vs_nm",
            "sample_path": "results/cache/hybrid/ser_vs_nm/100/seed_1.json",
        },
        {
            "label": "results/cache/hybrid/lod_state",
            "sample_path": "results/cache/hybrid/lod_state/wctrl/d25um_state.json",
        },
    ]

    filtered = workspace.filter_workspace_group_summaries(groups, query="lod_state d25um")

    assert [item["label"] for item in filtered] == ["results/cache/hybrid/lod_state"]


def test_resolve_workspace_group_scope_uses_visible_groups_when_group_query_is_present() -> None:
    records = [
        {
            "parent": "results/cache/hybrid/ser_vs_nm",
            "name": "seed_1.json",
            "relative_path": "results/cache/hybrid/ser_vs_nm/100/seed_1.json",
            "description": "SER cache seed",
            "stage_title": "Unclassified",
            "category": "cache",
            "category_label": "Cache",
            "size_bytes": 3,
            "modified": 10.0,
            "is_dir": False,
        },
        {
            "parent": "results/cache/hybrid/lod_state",
            "name": "d25um_state.json",
            "relative_path": "results/cache/hybrid/lod_state/wctrl/d25um_state.json",
            "description": "LoD cache state",
            "stage_title": "Unclassified",
            "category": "cache",
            "category_label": "Cache",
            "size_bytes": 5,
            "modified": 20.0,
            "is_dir": False,
        },
    ]

    groups = workspace.filter_workspace_group_summaries(
        workspace.summarize_workspace_groups(records, group_by="parent"),
        query="lod_state",
    )
    scoped = workspace.resolve_workspace_group_scope(
        records,
        group_by="parent",
        available_group_labels=[group["label"] for group in groups],
        selected_groups=[],
        fallback_to_available_groups=True,
    )

    assert [item["relative_path"] for item in scoped] == ["results/cache/hybrid/lod_state/wctrl/d25um_state.json"]


def test_filter_workspace_groups_parent_match_is_exact_not_prefix() -> None:
    records = [
        {
            "parent": "results/cache/hybrid/ser_vs_nm",
            "name": "seed_1.json",
            "size_bytes": 3,
            "modified": 10.0,
            "is_dir": False,
        },
        {
            "parent": "results/cache/hybrid/ser_vs_nm_extra",
            "name": "seed_2.json",
            "size_bytes": 5,
            "modified": 20.0,
            "is_dir": False,
        },
    ]

    filtered = workspace.filter_workspace_groups(
        records,
        group_by="parent",
        selected_groups=["results/cache/hybrid/ser_vs_nm"],
    )

    assert [item["name"] for item in filtered] == ["seed_1.json"]


def test_preview_workspace_targets_marks_directories_as_recursive(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    cache_dir = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl"
    nested = cache_dir / "100"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "seed_1.json").write_text("{}", encoding="utf-8")

    preview = workspace.preview_workspace_targets([cache_dir], include_related=True)

    assert len(preview) == 1
    assert "results/cache/hybrid/ser_vs_nm_wctrl" in preview[0]
    assert "[directory: 1 file(s)," in preview[0]


def test_preview_all_results_contents_includes_unknown_top_level_children(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    extra_dir = workspace.RESULTS_DIR / "custom_exports"
    extra_dir.mkdir(parents=True, exist_ok=True)
    (extra_dir / "notes.txt").write_text("hello", encoding="utf-8")

    preview = workspace.preview_all_results_contents()

    assert "results/custom_exports" in {workspace.repo_relative(path) for path in preview}


def test_clear_results_category_supports_other_bucket(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    extra_dir = workspace.RESULTS_DIR / "custom_exports"
    extra_dir.mkdir(parents=True, exist_ok=True)
    (extra_dir / "notes.txt").write_text("hello", encoding="utf-8")

    result = workspace.clear_results_category("other")

    assert result["removed_count"] == 1
    assert not extra_dir.exists()


@pytest.mark.parametrize("category", ("dashboard", "quarantine"))
def test_clear_results_category_refuses_preserved_buckets(tmp_path, monkeypatch, category: str) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    root = workspace.RESULTS_ROOTS[category]
    target = root / "state.json"
    target.write_text("{}", encoding="utf-8")

    result = workspace.clear_results_category(category)

    assert result["removed_count"] == 0
    assert result["errors"]
    assert "explicit advanced maintenance action" in result["errors"][0]
    assert target.exists()


def test_clear_results_category_refuses_explicit_targets_outside_category(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    dashboard_file = workspace.DASHBOARD_DIR / "state.json"
    data_file = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    dashboard_file.write_text("{}", encoding="utf-8")
    data_file.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")

    result = workspace.clear_results_category("data", targets=[dashboard_file])

    assert result["removed_count"] == 0
    assert result["errors"]
    assert "outside Datasets" in result["errors"][0]
    assert dashboard_file.exists()
    assert data_file.exists()


def test_clear_results_category_other_refuses_known_roots(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    quarantine_file = workspace.QUARANTINE_DIR / "bad.csv"
    quarantine_file.write_text("broken", encoding="utf-8")

    result = workspace.clear_results_category("other", targets=[quarantine_file])

    assert result["removed_count"] == 0
    assert result["errors"]
    assert "known workspace category" in result["errors"][0]
    assert quarantine_file.exists()


def test_clear_all_results_contents_preserves_dashboard_state_and_quarantine(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    data_file = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    data_file.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    dashboard_file = workspace.DASHBOARD_DIR / "state.json"
    dashboard_file.write_text("{}", encoding="utf-8")
    quarantine_file = workspace.QUARANTINE_DIR / "bad.csv"
    quarantine_file.write_text("broken", encoding="utf-8")

    result = workspace.clear_all_results_contents()

    assert result["removed_count"] >= 1
    assert not data_file.exists()
    assert dashboard_file.exists()
    assert quarantine_file.exists()
    assert workspace.DATA_DIR.exists()
    assert workspace.DASHBOARD_DIR.exists()
    assert workspace.QUARANTINE_DIR.exists()


def test_reset_dashboard_state_clears_dashboard_contents_only(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    dashboard_file = workspace.DASHBOARD_DIR / "state" / "active_run.json"
    dashboard_file.parent.mkdir(parents=True, exist_ok=True)
    dashboard_file.write_text("{}", encoding="utf-8")
    data_file = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    data_file.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    quarantine_file = workspace.QUARANTINE_DIR / "bad.csv"
    quarantine_file.write_text("broken", encoding="utf-8")

    result = workspace.reset_dashboard_state()

    assert result["removed_count"] == 1
    assert not dashboard_file.exists()
    assert data_file.exists()
    assert quarantine_file.exists()
    assert workspace.DASHBOARD_DIR.exists()


def test_reset_dashboard_state_honors_state_dir_env_outside_results(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    isolated_state_dir = tmp_path / "isolated-dashboard-state"
    state_file = isolated_state_dir / "active_run.json"
    real_dashboard_file = workspace.DASHBOARD_DIR / "state" / "active_run.json"
    state_file.parent.mkdir(parents=True)
    real_dashboard_file.parent.mkdir(parents=True)
    state_file.write_text("{}", encoding="utf-8")
    real_dashboard_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv(DASHBOARD_STATE_DIR_ENV, str(isolated_state_dir))

    result = workspace.reset_dashboard_state()

    assert result["removed_count"] == 1
    assert not state_file.exists()
    assert real_dashboard_file.exists()
    assert isolated_state_dir.exists()


def test_clear_quarantine_clears_quarantine_contents_only(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    quarantine_file = workspace.QUARANTINE_DIR / "manual" / "bad.csv"
    quarantine_file.parent.mkdir(parents=True, exist_ok=True)
    quarantine_file.write_text("broken", encoding="utf-8")
    dashboard_file = workspace.DASHBOARD_DIR / "state.json"
    dashboard_file.write_text("{}", encoding="utf-8")

    result = workspace.clear_quarantine()

    assert result["removed_count"] == 1
    assert not quarantine_file.exists()
    assert dashboard_file.exists()
    assert workspace.QUARANTINE_DIR.exists()


def test_explicit_preserved_clears_refuse_outside_targets(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    outside_file = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    outside_file.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")

    dashboard_result = workspace.reset_dashboard_state(targets=[outside_file])
    quarantine_result = workspace.clear_quarantine(targets=[outside_file])

    assert dashboard_result["removed_count"] == 0
    assert quarantine_result["removed_count"] == 0
    assert "outside dashboard state" in dashboard_result["errors"][0]
    assert "outside quarantine" in quarantine_result["errors"][0]
    assert outside_file.exists()


def test_workspace_items_and_records_include_unknown_results_children(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    extra_dir = workspace.RESULTS_DIR / "custom_exports"
    extra_dir.mkdir(parents=True)
    (extra_dir / "notes.txt").write_text("hello", encoding="utf-8")

    records = workspace.discover_workspace_items()
    extra_record = next(record for record in records if record["relative_path"] == "results/custom_exports")
    nested_record = workspace.workspace_record_for_path(extra_dir / "notes.txt")

    assert extra_record["category"] == "other"
    assert nested_record["category"] == "other"
    assert nested_record["category_label"] == "Other results"


def test_workspace_items_treat_unregistered_result_families_as_other(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    custom_dir = workspace.RESULTS_DIR / "custom_family"
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / "reports").mkdir()
    (custom_dir / "reports" / "summary.md").write_text("# bundle\n", encoding="utf-8")
    custom_verify_dir = workspace.RESULTS_DIR / "custom_family_verify"
    custom_verify_dir.mkdir()
    (custom_verify_dir / "notes.txt").write_text("verify\n", encoding="utf-8")

    records = workspace.discover_workspace_items()
    custom_record = next(record for record in records if record["relative_path"] == "results/custom_family")
    verify_record = next(record for record in records if record["relative_path"] == "results/custom_family_verify")
    report_record = workspace.workspace_record_for_path(custom_dir / "reports" / "summary.md")
    verify_nested_record = workspace.workspace_record_for_path(custom_verify_dir / "notes.txt")

    assert custom_record["category"] == "other"
    assert custom_record["category_label"] == "Other results"
    assert verify_record["category"] == "other"
    assert report_record["category"] == "other"
    assert report_record["category_label"] == "Other results"
    assert verify_nested_record["category"] == "other"

    preview = workspace.preview_results_category("other")
    assert custom_dir in preview
    assert custom_verify_dir in preview

    result = workspace.clear_results_category("other", targets=[custom_dir / "reports" / "summary.md"])
    assert result["errors"] == []
    assert result["removed_count"] == 1
    assert not (custom_dir / "reports" / "summary.md").exists()


def test_collect_workspace_snapshot_derives_recent_artifacts_from_collected_records(monkeypatch) -> None:
    calls = {
        "datasets": 0,
        "figures": 0,
        "logs": 0,
        "cache": 0,
        "tables": 0,
        "quarantine": 0,
    }

    def record(relative_path: str, modified: float, size_bytes: int, category: str) -> dict[str, object]:
        return {
            "path": Path(relative_path),
            "relative_path": relative_path,
            "name": Path(relative_path).name,
            "size_bytes": size_bytes,
            "modified": modified,
            "category": category,
        }

    datasets = [record("results/data/a.csv", 10.0, 1, "data")]
    raster_figures = [record("results/figures/a.png", 20.0, 2, "figures")]
    vector_figures = [record("results/figures/a.pdf", 40.0, 4, "figures")]
    logs = [record("results/logs/a.log", 30.0, 3, "logs")]
    cache_entries = [record("results/cache/a.json", 50.0, 5, "cache")]
    tables = [record("results/tables/a.tex", 60.0, 6, "tables")]
    quarantine_items = [record("results/quarantine/a.csv", 70.0, 7, "quarantine")]

    def discover_datasets() -> list[dict[str, object]]:
        calls["datasets"] += 1
        return datasets

    def discover_figures() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        calls["figures"] += 1
        return raster_figures, vector_figures

    def discover_logs() -> list[dict[str, object]]:
        calls["logs"] += 1
        return logs

    def discover_cache_entries() -> list[dict[str, object]]:
        calls["cache"] += 1
        return cache_entries

    def discover_tables() -> list[dict[str, object]]:
        calls["tables"] += 1
        return tables

    def discover_quarantine_items() -> list[dict[str, object]]:
        calls["quarantine"] += 1
        return quarantine_items

    monkeypatch.setattr(workspace, "discover_datasets", discover_datasets)
    monkeypatch.setattr(workspace, "discover_figures", discover_figures)
    monkeypatch.setattr(workspace, "discover_logs", discover_logs)
    monkeypatch.setattr(workspace, "discover_cache_entries", discover_cache_entries)
    monkeypatch.setattr(workspace, "discover_tables", discover_tables)
    monkeypatch.setattr(workspace, "discover_quarantine_items", discover_quarantine_items)
    monkeypatch.setattr(
        workspace,
        "recent_artifacts",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("recent_artifacts should not rescan")),
    )
    monkeypatch.setattr(workspace, "list_service_modules", lambda: [])
    monkeypatch.setattr(workspace, "list_physics_modules", lambda: [])
    monkeypatch.setattr(workspace, "load_default_config", lambda: {})
    monkeypatch.setattr(workspace, "count_tests", lambda: 0)

    snapshot = workspace.collect_workspace_snapshot()

    assert calls == {
        "datasets": 1,
        "figures": 1,
        "logs": 1,
        "cache": 1,
        "tables": 1,
        "quarantine": 1,
    }
    assert [item["relative_path"] for item in snapshot["recent_artifacts"]] == [
        "results/cache/a.json",
        "results/figures/a.pdf",
        "results/logs/a.log",
        "results/figures/a.png",
        "results/data/a.csv",
    ]
    assert snapshot["counts"]["results_size"] == "28.0 B"


def test_active_results_locks_discovers_lock_files(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    lock_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv.lock"
    lock_path.write_text("lock", encoding="utf-8")
    dashboard_lock = workspace.DASHBOARD_DIR / "state" / "active_run.lock"
    dashboard_lock.parent.mkdir(parents=True, exist_ok=True)
    dashboard_lock.write_text("dashboard lock", encoding="utf-8")

    locks = workspace.active_results_locks()

    assert [workspace.repo_relative(path) for path in locks] == ["results/data/ser_vs_nm_hybrid.csv.lock"]


def test_recent_results_skips_paths_that_disappear_during_scan(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    results_root = repo_root / "results"
    data_dir = results_root / "data"
    figures_dir = results_root / "figures"
    tables_dir = results_root / "tables"
    logs_dir = results_root / "logs"
    for root in (data_dir, figures_dir, tables_dir, logs_dir):
        root.mkdir(parents=True)

    keep_path = data_dir / "keep.csv"
    keep_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    disappears_on_is_file = data_dir / "disappears.csv"
    disappears_on_is_file.write_text("Nm,ser\n100,0.2\n", encoding="utf-8")
    disappears_on_stat = figures_dir / "inaccessible.png"
    disappears_on_stat.write_text("png", encoding="utf-8")

    monkeypatch.setattr(progress_view, "DATA_DIR", data_dir)
    monkeypatch.setattr(progress_view, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(progress_view, "TABLES_DIR", tables_dir)
    monkeypatch.setattr(progress_view, "LOGS_DIR", logs_dir)

    original_is_file = Path.is_file
    original_stat = Path.stat

    def flaky_is_file(path: Path) -> bool:
        if path == disappears_on_is_file:
            raise FileNotFoundError(path)
        return original_is_file(path)

    def flaky_stat(path: Path, *args, **kwargs):
        if path == disappears_on_stat:
            raise PermissionError(path)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", flaky_is_file)
    monkeypatch.setattr(Path, "stat", flaky_stat)

    results = progress_view.recent_results(started_at=0.0)

    data_paths = {item["path"] for item in results["Data"]}
    figure_paths = {item["path"] for item in results["Figures"]}
    assert any(path.endswith("keep.csv") for path in data_paths)
    assert not any(path.endswith("disappears.csv") for path in data_paths)
    assert not any(path.endswith("inaccessible.png") for path in figure_paths)


def test_lock_summaries_skip_locks_that_disappear_mid_refresh(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    existing_lock = workspace.DATA_DIR / "orphan.csv.lock"
    existing_lock.write_text("lock", encoding="utf-8")
    missing_lock = workspace.DATA_DIR / "missing.csv.lock"

    now = time.time()
    old_timestamp = now - (2 * 60 * 60)
    os.utime(existing_lock, (old_timestamp, old_timestamp))
    monkeypatch.setattr(workspace, "active_results_locks", lambda limit=50: [missing_lock, existing_lock])

    stale_locks = workspace.stale_results_locks(stale_after_minutes=30.0)
    active_summaries = workspace.summarize_active_results_locks()

    assert [item["relative_path"] for item in stale_locks] == ["results/data/orphan.csv.lock"]
    assert [item["relative_path"] for item in active_summaries] == ["results/data/orphan.csv.lock"]


def test_stale_results_locks_filters_by_age_and_target_activity(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    stale_csv = workspace.DATA_DIR / "old.csv"
    stale_csv.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    stale_lock = stale_csv.with_suffix(".csv.lock")
    stale_lock.write_text("lock", encoding="utf-8")

    fresh_csv = workspace.DATA_DIR / "fresh.csv"
    fresh_csv.write_text("Nm,ser\n100,0.2\n", encoding="utf-8")
    fresh_lock = fresh_csv.with_suffix(".csv.lock")
    fresh_lock.write_text("lock", encoding="utf-8")

    orphan_lock = workspace.DATA_DIR / "orphan.csv.lock"
    orphan_lock.write_text("lock", encoding="utf-8")

    now = time.time()
    old_timestamp = now - (2 * 60 * 60)
    fresh_timestamp = now - (2 * 60)
    os.utime(stale_csv, (old_timestamp, old_timestamp))
    os.utime(stale_lock, (old_timestamp, old_timestamp))
    os.utime(fresh_csv, (fresh_timestamp, fresh_timestamp))
    os.utime(fresh_lock, (fresh_timestamp, fresh_timestamp))
    os.utime(orphan_lock, (old_timestamp, old_timestamp))

    stale_locks = workspace.stale_results_locks(stale_after_minutes=30.0)
    stale_paths = {item["relative_path"] for item in stale_locks}

    assert "results/data/orphan.csv.lock" in stale_paths
    assert "results/data/old.csv.lock" not in stale_paths
    assert "results/data/fresh.csv.lock" not in stale_paths


def test_clear_stale_results_locks_removes_only_matching_locks(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    fresh_csv = workspace.DATA_DIR / "fresh.csv"
    fresh_csv.write_text("Nm,ser\n100,0.2\n", encoding="utf-8")
    fresh_lock = fresh_csv.with_suffix(".csv.lock")
    fresh_lock.write_text("lock", encoding="utf-8")

    orphan_lock = workspace.DATA_DIR / "orphan.csv.lock"
    orphan_lock.write_text("lock", encoding="utf-8")

    now = time.time()
    old_timestamp = now - (2 * 60 * 60)
    fresh_timestamp = now - (2 * 60)
    os.utime(fresh_csv, (fresh_timestamp, fresh_timestamp))
    os.utime(fresh_lock, (fresh_timestamp, fresh_timestamp))
    os.utime(orphan_lock, (old_timestamp, old_timestamp))

    result = workspace.clear_stale_results_locks(stale_after_minutes=30.0)

    assert result["removed_count"] == 1
    assert not orphan_lock.exists()
    assert fresh_lock.exists()


def test_force_clear_results_locks_removes_selected_lock_files_only(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    first_lock = workspace.DATA_DIR / "a.csv.lock"
    second_lock = workspace.DATA_DIR / "b.csv.lock"
    first_lock.write_text("lock", encoding="utf-8")
    second_lock.write_text("lock", encoding="utf-8")

    result = workspace.force_clear_results_locks([first_lock])

    assert result["removed_count"] == 1
    assert not first_lock.exists()
    assert second_lock.exists()


def test_force_clear_results_locks_refuses_non_lock_targets(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    file_path = workspace.DATA_DIR / "ser_vs_nm.csv"
    file_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")

    result = workspace.force_clear_results_locks([file_path])

    assert result["removed_count"] == 0
    assert result["errors"]
    assert file_path.exists()


def test_workspace_breadcrumbs_include_results_root_and_nested_folder(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    nested = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl"
    nested.mkdir(parents=True, exist_ok=True)

    crumbs = workspace.workspace_breadcrumbs(nested)

    assert [workspace.repo_relative(path) for path in crumbs] == [
        "results",
        "results/cache",
        "results/cache/hybrid",
        "results/cache/hybrid/ser_vs_nm_wctrl",
    ]


def test_discover_workspace_children_lists_immediate_entries_only(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    nested_dir = workspace.DATA_DIR / "nested"
    nested_dir.mkdir(parents=True, exist_ok=True)
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    deep_csv = nested_dir / "lod_vs_distance.csv"
    deep_csv.write_text("distance_um,lod_nm\n25,1000\n", encoding="utf-8")

    children = workspace.discover_workspace_children(workspace.DATA_DIR, recursive=False)
    records = {item["relative_path"]: item for item in children}

    assert "results/data/ser_vs_nm_hybrid.csv" in records
    assert "results/data/nested" in records
    assert "results/data/nested/lod_vs_distance.csv" not in records
    assert records["results/data/nested"]["is_dir"] is True


def test_recursive_workspace_children_can_skip_directory_subtree_stats(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    nested_dir = workspace.CACHE_DIR / "hybrid" / "ser_vs_nm_wctrl" / "100"
    nested_dir.mkdir(parents=True, exist_ok=True)
    deep_file = nested_dir / "seed_1.json"
    deep_file.write_text("{}", encoding="utf-8")

    def fail_rewalk(path: Path) -> tuple[int, int]:
        raise AssertionError(f"unexpected recursive directory stat for {path}")

    monkeypatch.setattr(workspace, "_directory_stats", fail_rewalk)

    children = workspace.discover_workspace_children(
        workspace.CACHE_DIR,
        recursive=True,
        include_dir_stats=False,
    )
    records = {item["relative_path"]: item for item in children}

    assert "results/cache/hybrid/ser_vs_nm_wctrl/100" in records
    assert "results/cache/hybrid/ser_vs_nm_wctrl/100/seed_1.json" in records
    assert records["results/cache/hybrid/ser_vs_nm_wctrl/100"]["is_dir"] is True
    assert records["results/cache/hybrid/ser_vs_nm_wctrl/100"]["file_count"] is None
    assert records["results/cache/hybrid/ser_vs_nm_wctrl/100"]["size_bytes"] == 0


def test_preview_stage_reset_stage_eleven_excludes_stage_nine_figures(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)

    benchmark_fig = workspace.FIGURES_DIR / "fig_hybrid_multidim_benchmarks.png"
    stage9_fig = workspace.FIGURES_DIR / "fig_snr_vs_ts_demo.png"
    benchmark_fig.write_text("png", encoding="utf-8")
    stage9_fig.write_text("png", encoding="utf-8")

    preview = workspace.preview_stage_reset([11])

    preview_paths = {workspace.repo_relative(path) for path in preview}
    assert "results/figures/fig_hybrid_multidim_benchmarks.png" in preview_paths
    assert "results/figures/fig_snr_vs_ts_demo.png" not in preview_paths
