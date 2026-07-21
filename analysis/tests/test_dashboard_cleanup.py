"""Tests for dashboard launch cleanup and stale-state handling."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from analysis.common import dashboard_cleanup
from analysis.dashboard.state_paths import DASHBOARD_STATE_DIR_ENV


def _configure_manifest_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    session_dir = tmp_path / "results" / "dashboard" / "state" / "sessions"
    session_dir.mkdir(parents=True)
    monkeypatch.setattr(dashboard_cleanup, "DASHBOARD_CLEANUP_MANIFEST_DIR", session_dir)
    return session_dir


def test_apply_dashboard_launch_cleanup_rejects_manifest_outside_session_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _configure_manifest_dir(monkeypatch, tmp_path)
    outside_manifest = tmp_path / "outside" / "cleanup.json"
    outside_manifest.parent.mkdir()
    outside_manifest.write_text(json.dumps({"paths": []}), encoding="utf-8")
    monkeypatch.setenv(dashboard_cleanup.CLEANUP_MANIFEST_ENV, str(outside_manifest))

    with pytest.raises(ValueError, match="outside dashboard session state"):
        dashboard_cleanup.apply_dashboard_launch_cleanup_from_env()

    assert dashboard_cleanup.CLEANUP_MANIFEST_ENV not in os.environ
    assert "result" not in json.loads(outside_manifest.read_text(encoding="utf-8"))


def test_apply_dashboard_launch_cleanup_rejects_manifest_path_traversal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session_dir = _configure_manifest_dir(monkeypatch, tmp_path)
    traversed_manifest = session_dir.parent / "cleanup.json"
    traversed_manifest.write_text(json.dumps({"paths": []}), encoding="utf-8")
    monkeypatch.setenv(
        dashboard_cleanup.CLEANUP_MANIFEST_ENV,
        str(session_dir / ".." / "cleanup.json"),
    )

    with pytest.raises(ValueError, match="outside dashboard session state"):
        dashboard_cleanup.apply_dashboard_launch_cleanup_from_env()

    assert "result" not in json.loads(traversed_manifest.read_text(encoding="utf-8"))


def test_apply_dashboard_launch_cleanup_writes_result_through_atomic_helper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session_dir = _configure_manifest_dir(monkeypatch, tmp_path)
    manifest_path = session_dir / "cleanup_launch.json"
    manifest_path.write_text(
        json.dumps({"paths": ["results/data/lod_vs_distance_hybrid.csv"], "include_related": True}),
        encoding="utf-8",
    )
    monkeypatch.setenv(dashboard_cleanup.CLEANUP_MANIFEST_ENV, str(manifest_path))

    deleted: list[Path] = []

    from analysis.dashboard import workspace

    def fake_delete_workspace_paths(paths, *, include_related: bool) -> dict[str, object]:
        deleted.extend(paths)
        assert include_related is True
        return {"removed_count": len(deleted), "errors": []}

    atomic_writes: list[tuple[Path, dict[str, object]]] = []

    def fake_atomic_write_json(path: Path, payload: dict[str, object]) -> None:
        atomic_writes.append((path, json.loads(json.dumps(payload))))

    monkeypatch.setattr(workspace, "delete_workspace_paths", fake_delete_workspace_paths)
    monkeypatch.setattr(workspace, "active_results_locks", lambda limit=50: [])
    monkeypatch.setattr(dashboard_cleanup, "_atomic_write_json", fake_atomic_write_json)

    dashboard_cleanup.apply_dashboard_launch_cleanup_from_env()

    assert deleted == [Path("results/data/lod_vs_distance_hybrid.csv")]
    assert len(atomic_writes) == 1
    written_path, written_payload = atomic_writes[0]
    assert written_path == manifest_path.resolve(strict=False)
    assert written_payload["result"] == {"removed_count": 1, "errors": []}
    assert isinstance(written_payload["applied_at"], str)


def test_apply_dashboard_launch_cleanup_honors_state_dir_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    default_session_dir = _configure_manifest_dir(monkeypatch, tmp_path)
    isolated_state_dir = tmp_path / "isolated-dashboard-state"
    session_dir = isolated_state_dir / "sessions"
    session_dir.mkdir(parents=True)
    manifest_path = session_dir / "cleanup_launch.json"
    manifest_path.write_text(json.dumps({"paths": [], "include_related": False}), encoding="utf-8")
    monkeypatch.setenv(DASHBOARD_STATE_DIR_ENV, str(isolated_state_dir))
    monkeypatch.setenv(dashboard_cleanup.CLEANUP_MANIFEST_ENV, str(manifest_path))

    dashboard_cleanup.apply_dashboard_launch_cleanup_from_env()

    assert json.loads(manifest_path.read_text(encoding="utf-8"))["result"]["removed_count"] == 0
    assert not (default_session_dir / ".cleanup.lock").exists()


def test_apply_dashboard_launch_cleanup_aborts_when_any_result_lock_appears(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session_dir = _configure_manifest_dir(monkeypatch, tmp_path)
    manifest_path = session_dir / "cleanup_launch.json"
    target = Path("results/data/lod_vs_distance_hybrid.csv")
    manifest_path.write_text(
        json.dumps({"paths": [str(target)], "include_related": True}),
        encoding="utf-8",
    )
    monkeypatch.setenv(dashboard_cleanup.CLEANUP_MANIFEST_ENV, str(manifest_path))

    from analysis.dashboard import workspace

    monkeypatch.setattr(
        workspace,
        "active_results_locks",
        lambda limit=50: [Path("results/data/unrelated_writer.csv.lock")],
    )
    monkeypatch.setattr(
        workspace,
        "delete_workspace_paths",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cleanup should abort before delete")),
    )

    with pytest.raises(RuntimeError, match="active result locks"):
        dashboard_cleanup.apply_dashboard_launch_cleanup_from_env()

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["result"]["removed_count"] == 0
    assert "unrelated_writer.csv.lock" in payload["result"]["errors"][0]


def test_atomic_write_json_replaces_destination_from_temp_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "cleanup.json"
    manifest_path.write_text("old payload", encoding="utf-8")
    replace_calls: list[tuple[Path, Path]] = []
    original_replace = Path.replace

    def spy_replace(self: Path, target: Path) -> Path:
        replace_calls.append((self, Path(target)))
        assert self.parent == manifest_path.parent
        assert self.name.startswith(f".{manifest_path.name}.")
        assert self.name.endswith(".tmp")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", spy_replace)

    dashboard_cleanup._atomic_write_json(
        manifest_path,
        {"result": {"removed_count": 0, "errors": []}},
    )

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {
        "result": {"removed_count": 0, "errors": []}
    }
    assert replace_calls
    assert replace_calls[-1][1] == manifest_path
    assert list(tmp_path.glob(".cleanup.json.*.tmp")) == []
