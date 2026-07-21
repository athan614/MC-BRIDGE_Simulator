"""Tests for scoped maintenance operations and destructive-action safeguards."""

from analysis.common.maintenance_suite import MaintenanceContext, nuke_results, reset_stage


def test_maintenance_context_refuses_to_delete_outside_results(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    results_root = repo_root / "results"
    results_root.mkdir(parents=True)
    outside_file = repo_root / "keep.txt"
    outside_file.write_text("keep", encoding="utf-8")

    ctx = MaintenanceContext(project_root=repo_root, log_path=None)

    removed = ctx.delete_path(outside_file, verbose=False)

    assert removed is False
    assert outside_file.exists()


def test_nuke_results_only_clears_results_tree_and_recreates_root(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "results" / "data"
    logs_dir = repo_root / "results" / "logs"
    data_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    (data_dir / "ser_vs_nm_csk.csv").write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    outside_file = repo_root / "README.txt"
    outside_file.write_text("still here", encoding="utf-8")

    ctx = MaintenanceContext(project_root=repo_root, log_path=logs_dir / "maintenance.log")

    nuke_results(repo_root, ctx, verbose=False)
    ctx.close()

    assert (repo_root / "results").exists()
    assert not any((repo_root / "results").iterdir())
    assert outside_file.exists()


def test_reset_stage_eleven_preserves_stage_nine_figures(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    figures_dir = repo_root / "results" / "figures"
    figures_dir.mkdir(parents=True)
    benchmark_fig = figures_dir / "fig_hybrid_multidim_benchmarks.png"
    stage9_fig = figures_dir / "fig_snr_vs_ts_demo.png"
    benchmark_fig.write_text("png", encoding="utf-8")
    stage9_fig.write_text("png", encoding="utf-8")

    ctx = MaintenanceContext(project_root=repo_root, log_path=None)

    removed = reset_stage(repo_root, ["11"], ctx, verbose=False)

    assert removed == 1
    assert not benchmark_fig.exists()
    assert stage9_fig.exists()


def test_reset_stages_three_and_four_remove_their_derived_figures(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    figures_dir = repo_root / "results" / "figures"
    figures_dir.mkdir(parents=True)
    stage3_fig = figures_dir / "fig_device_fom.png"
    stage4_guard_fig = figures_dir / "fig_guard_frontier.png"
    stage4_isi_fig = figures_dir / "fig_isi_tradeoff.png"
    unrelated_fig = figures_dir / "fig_snr_vs_ts_demo.png"
    for path in (stage3_fig, stage4_guard_fig, stage4_isi_fig, unrelated_fig):
        path.write_text("png", encoding="utf-8")

    ctx = MaintenanceContext(project_root=repo_root, log_path=None)

    removed = reset_stage(repo_root, ["3", "4"], ctx, verbose=False)

    assert removed == 3
    assert not stage3_fig.exists()
    assert not stage4_guard_fig.exists()
    assert not stage4_isi_fig.exists()
    assert unrelated_fig.exists()


def test_reset_stage_twelve_removes_hds_grid_and_sidecars(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "results" / "data"
    data_dir.mkdir(parents=True)
    hds_csv = data_dir / "hybrid_hds_grid.csv"
    hds_meta = data_dir / "hybrid_hds_grid.csv.meta.json"
    hds_lock = data_dir / "hybrid_hds_grid.csv.lock"
    hds_csv.write_text("distance_um,pipeline_Nm_per_symbol,ser\n25,1000,0.1\n", encoding="utf-8")
    hds_meta.write_text('{"rows": 1}', encoding="utf-8")
    hds_lock.write_text("lock", encoding="utf-8")

    ctx = MaintenanceContext(project_root=repo_root, log_path=None)

    removed = reset_stage(repo_root, ["12"], ctx, verbose=False)

    assert removed == 3
    assert not hds_csv.exists()
    assert not hds_meta.exists()
    assert not hds_lock.exists()
