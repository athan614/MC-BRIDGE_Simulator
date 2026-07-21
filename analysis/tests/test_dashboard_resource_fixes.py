"""Tests for dashboard resource recommendations and corrective actions."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from analysis.dashboard import workspace
from analysis.dashboard.process import LaunchSpec, build_command


def _load_app_module():
    return importlib.import_module("analysis.dashboard.app")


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


def test_provenance_bundle_checks_aggregate_size_before_reading_candidates(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)
    csv_path = workspace.DATA_DIR / "oversized.csv"
    csv_path.write_bytes(b"123456")
    csv_path.with_suffix(".csv.meta.json").write_bytes(b"abcdef")
    read_attempts: list[Path] = []
    original_read_bytes = Path.read_bytes

    def fake_read_bytes(self: Path) -> bytes:
        read_attempts.append(self)
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)

    payload, error = app._read_provenance_bundle_bytes(csv_path, max_bytes=8)

    assert payload is None
    assert error is not None
    assert "inline download limit" in error
    assert read_attempts == []


def test_matplotlib_lab_manifest_skips_large_source_hash_during_render(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    source_path = tmp_path / "large.csv"
    source_path.write_bytes(b"123456789")
    captured_manifest: dict[str, object] = {}
    downloads: list[dict[str, object]] = []

    class FakeStreamlit:
        session_state: dict[str, object] = {}

        def selectbox(self, _label, options, index=0, **_kwargs):
            return list(options)[index]

        def caption(self, *_args, **_kwargs) -> None:
            return None

        def info(self, *_args, **_kwargs) -> None:
            raise AssertionError("numeric source should render a plot")

        def pyplot(self, *_args, **_kwargs) -> None:
            return None

        def download_button(self, *args, **kwargs) -> None:
            downloads.append({"args": args, **kwargs})

    def fail_hash(_path: Path) -> str:
        raise AssertionError("large CSV should not be hashed during render")

    def fake_plot_bundle(_fig, manifest, *, image_name: str) -> bytes:
        captured_manifest.update(manifest)
        return b"bundle"

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "PLOT_SOURCE_HASH_LIMIT_BYTES", 8)
    monkeypatch.setattr(app, "_file_sha256", fail_hash)
    monkeypatch.setattr(app, "_plot_bundle_bytes", fake_plot_bundle)

    app._render_matplotlib_lab(
        pd.DataFrame({"x": [1], "y": [2]}),
        x_axis="x",
        y_axis="y",
        color_axis=None,
        key_prefix="resource_fix",
        source_path=source_path,
    )

    assert downloads
    assert downloads[0]["data"] == b"bundle"
    assert captured_manifest["source_sha256"] is None
    assert captured_manifest["source_size_bytes"] == 9
    assert isinstance(captured_manifest["source_mtime_ns"], int)
    assert captured_manifest["source_hash_status"] == "skipped_size_limit"
    assert captured_manifest["source_hash_limit_bytes"] == 8


def test_dashboard_progress_gates_gui_while_cli_command_preserves_it(monkeypatch) -> None:
    app = _load_app_module()

    assert "gui" not in app.DASHBOARD_PROGRESS_OPTIONS
    assert app._sanitize_persisted_ui_state({"launch_progress": "gui"})["launch_progress"] == app.DASHBOARD_DEFAULT_PROGRESS

    fake_st = SimpleNamespace(session_state={"launch_progress": "gui"})
    monkeypatch.setattr(app, "st", fake_st)

    assert app._coerce_dashboard_launch_progress_state() == app.DASHBOARD_DEFAULT_PROGRESS
    assert fake_st.session_state["launch_progress"] == app.DASHBOARD_DEFAULT_PROGRESS

    command = build_command(
        LaunchSpec(
            stage_ids=(1,),
            modes=("Hybrid",),
            ablation="on",
            progress="gui",
            resume=False,
            max_workers=1,
        )
    )

    assert command[command.index("--progress") + 1] == "gui"
