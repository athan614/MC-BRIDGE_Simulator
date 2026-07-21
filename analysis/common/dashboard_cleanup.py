"""Apply one-shot cleanup manifests for dashboard-launched child processes.

Cleanup is deferred to the child so the same process that will produce results
owns the transition. Manifest confinement and the workspace lock prevent stale or
concurrent dashboard sessions from deleting unrelated files.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

from analysis.dashboard.state_paths import dashboard_state_child

CLEANUP_MANIFEST_ENV = "MCVD_DASHBOARD_CLEANUP_MANIFEST"
DASHBOARD_CLEANUP_MANIFEST_DIR = (
    Path(__file__).resolve().parents[2] / "results" / "dashboard" / "state" / "sessions"
)
DASHBOARD_CLEANUP_LOCK_TIMEOUT_SECONDS = 10.0
DASHBOARD_CLEANUP_LOCK_POLL_SECONDS = 0.05

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _path_within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _resolve_manifest_path(manifest_value: str) -> Path:
    manifest_path = Path(manifest_value).expanduser()
    resolved_manifest = manifest_path.resolve(strict=False)
    allowed_dir = dashboard_state_child("sessions", DASHBOARD_CLEANUP_MANIFEST_DIR).resolve(strict=False)
    if resolved_manifest == allowed_dir or not _path_within(allowed_dir, resolved_manifest):
        raise ValueError(
            "Refused dashboard cleanup manifest outside dashboard session state: "
            f"{manifest_path} (allowed root: {allowed_dir})"
        )
    return resolved_manifest


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass


def _write_manifest_result(manifest_path: Path, payload: dict[str, Any], result: dict[str, Any]) -> None:
    payload["applied_at"] = datetime.now().isoformat()
    payload["result"] = result
    _atomic_write_json(manifest_path, payload)


def _lock_file(handle) -> None:
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle) -> None:
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _cleanup_workspace_guard(timeout: float = DASHBOARD_CLEANUP_LOCK_TIMEOUT_SECONDS):
    """Serialize destructive cleanup across independent dashboard processes."""
    lock_path = dashboard_state_child("sessions", DASHBOARD_CLEANUP_MANIFEST_DIR) / ".cleanup.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        deadline = time.monotonic() + max(0.0, float(timeout))
        locked = False
        while not locked:
            try:
                _lock_file(handle)
                locked = True
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for dashboard cleanup workspace lock.")
                time.sleep(DASHBOARD_CLEANUP_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            _unlock_file(handle)


def _active_lock_labels() -> list[str]:
    from analysis.dashboard.workspace import active_results_locks, repo_relative

    return sorted(dict.fromkeys(repo_relative(path) for path in active_results_locks(limit=10_000)))


def apply_dashboard_launch_cleanup_from_env() -> None:
    """Consume and apply the launch manifest after the child process has started."""
    manifest_value = os.environ.pop(CLEANUP_MANIFEST_ENV, "").strip()
    if not manifest_value:
        return

    manifest_path = _resolve_manifest_path(manifest_value)
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload: dict[str, Any] = json.load(handle)

    paths = [Path(path_str) for path_str in payload.get("paths", []) if str(path_str).strip()]
    include_related = bool(payload.get("include_related", False))
    if not paths:
        _write_manifest_result(manifest_path, payload, {"removed_count": 0, "errors": []})
        return

    from analysis.dashboard.workspace import delete_workspace_paths

    with _cleanup_workspace_guard():
        conflicts = _active_lock_labels()
        if conflicts:
            result = {
                "removed_count": 0,
                "errors": [
                    "Dashboard clean-launch cleanup refused to delete targets with active result locks: "
                    + ", ".join(conflicts)
                ],
            }
            _write_manifest_result(manifest_path, payload, result)
            raise RuntimeError(result["errors"][0])

        result = delete_workspace_paths(paths, include_related=include_related)
    _write_manifest_result(manifest_path, payload, result)
    errors = [str(error) for error in result.get("errors", [])]
    if errors:
        raise RuntimeError("Dashboard clean-launch cleanup failed: " + "; ".join(errors))
