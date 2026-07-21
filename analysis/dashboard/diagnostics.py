"""Reconstruct dashboard run diagnostics from persisted logs and event bundles.

Readers are deliberately bounded and path-confined because diagnostics may inspect
an interrupted run while writers are still active. Keep parsing tolerant of partial
JSONL records and older manifests when the transcript schema evolves.
"""

from __future__ import annotations

from datetime import datetime
import json
import re
from pathlib import Path
from typing import Any

from analysis.dashboard.process import LOGS_DIR
from analysis.dashboard.progress_view import (
    ProgressState,
    _apply_progress_event_safely,
    _decode_progress_events,
    stage_statuses,
)
from analysis.dashboard.state_paths import dashboard_state_child
from analysis.dashboard.stage_details import stage_ids_from_metadata
from analysis.stages.catalog import stage_display_code
from analysis.dashboard.workspace import RESULTS_DIR, _is_reparse_or_symlink, format_timestamp

_TIMESTAMP_RE = re.compile(r"(\d{8}-\d{6}(?:-[0-9a-f]{8})?)")
_TIMESTAMP_TOKEN_RE = re.compile(r"^\d{8}-\d{6}$")
_STAGE_RE = re.compile(r"--run-stages\s+([0-9,]+)")
_ERROR_MARKERS = (
    "[error]",
    "traceback (most recent call last):",
    "runtimeerror",
    "valueerror",
    "keyerror",
    "assertionerror",
    "exception:",
)
DIAGNOSTICS_LOG_HEAD_BYTES = 64 * 1024
DIAGNOSTICS_LOG_TAIL_BYTES = 64 * 1024
DIAGNOSTICS_PROGRESS_REPLAY_LIMIT_BYTES = 128 * 1024


def _session_timestamp(path: Path) -> str:
    match = _TIMESTAMP_RE.search(path.name)
    return match.group(1) if match else path.name


def _dashboard_session_dir() -> Path:
    return dashboard_state_child("sessions", RESULTS_DIR / "dashboard" / "state" / "sessions")


def _results_root() -> Path:
    return RESULTS_DIR.resolve(strict=False)


def _results_relative_path(candidate: Path) -> Path | None:
    results_root = _results_root()
    raw_candidate = Path(candidate).expanduser()
    if raw_candidate.is_absolute():
        resolved_candidates = [raw_candidate.resolve(strict=False)]
    else:
        search_roots = [Path.cwd().resolve(strict=False)]
        project_root = results_root.parent.resolve(strict=False)
        if project_root not in search_roots:
            search_roots.append(project_root)
        if results_root not in search_roots:
            search_roots.append(results_root)
        resolved_candidates = [(root / raw_candidate).resolve(strict=False) for root in search_roots]
    for resolved in resolved_candidates:
        try:
            resolved.relative_to(results_root)
        except ValueError:
            continue
        return resolved
    return None


def _coerce_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    return _results_relative_path(Path(str(value)))


def _safe_results_file(path: Path) -> Path | None:
    try:
        candidate = Path(path).expanduser()
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(_results_root())
        if _is_reparse_or_symlink(candidate) or _is_reparse_or_symlink(resolved):
            return None
        if not resolved.is_file():
            return None
        return resolved
    except (OSError, ValueError):
        return None


def _session_sort_token(payload: dict[str, Any]) -> str:
    session_id = str(payload.get("session_id") or "").strip()
    match = _TIMESTAMP_RE.search(session_id)
    if match:
        token = match.group(1)[:15]
        if _TIMESTAMP_TOKEN_RE.fullmatch(token):
            return token
    for field in ("started_at", "_updated_at"):
        stamp = float(payload.get(field) or 0.0)
        if stamp <= 0:
            continue
        try:
            return datetime.fromtimestamp(stamp).strftime("%Y%m%d-%H%M%S")
        except (OverflowError, OSError, ValueError):
            continue
    return ""


def _session_sort_key(payload: dict[str, Any]) -> tuple[str, float, float, str]:
    session_token = _session_sort_token(payload)
    started_at = float(payload.get("started_at") or 0.0)
    updated_at = float(payload.get("_updated_at") or 0.0)
    return (session_token, updated_at, started_at, str(payload.get("session_id") or ""))


def _load_session_records() -> dict[str, dict[str, Any]]:
    session_dir = _dashboard_session_dir()
    sessions: dict[str, dict[str, Any]] = {}
    if not session_dir.exists():
        return sessions
    for record_path in sorted(session_dir.glob("dashboard_session_*.json")):
        payload = _read_json_payload(record_path)
        if payload is None:
            continue
        if not isinstance(payload, dict):
            continue
        session_id = str(payload.get("session_id") or _session_timestamp(record_path)).strip()
        if not session_id:
            continue
        payload = dict(payload)
        payload["session_id"] = session_id
        payload["record_path"] = record_path
        payload["_updated_at"] = float(payload.get("started_at") or record_path.stat().st_mtime)
        sessions[session_id] = payload
    return sessions


def _collect_dashboard_sessions() -> dict[str, dict[str, Any]]:
    log_dir = LOGS_DIR / "dashboard"
    progress_dir = RESULTS_DIR / "dashboard" / "progress"
    sessions = _load_session_records()

    for log_path in sorted(log_dir.glob("dashboard_run_*.log")) if log_dir.exists() else []:
        session_id = _session_timestamp(log_path)
        payload = sessions.setdefault(session_id, {})
        payload.setdefault("session_id", session_id)
        payload["log_path"] = log_path
        payload["_updated_at"] = max(float(payload.get("_updated_at") or 0.0), log_path.stat().st_mtime)
    for progress_path in sorted(progress_dir.glob("dashboard_progress_*.jsonl")) if progress_dir.exists() else []:
        session_id = _session_timestamp(progress_path)
        payload = sessions.setdefault(session_id, {})
        payload.setdefault("session_id", session_id)
        payload["progress_path"] = progress_path
        payload["_updated_at"] = max(float(payload.get("_updated_at") or 0.0), progress_path.stat().st_mtime)

    return sessions


def list_dashboard_sessions() -> list[dict[str, Any]]:
    """List normalized sessions newest first, including partially recorded runs."""
    sessions = _collect_dashboard_sessions()
    payloads: list[dict[str, Any]] = []
    ordered_sessions = sorted(sessions.values(), key=_session_sort_key, reverse=True)
    for session in ordered_sessions:
        payload = dict(session)
        session_id = str(payload.get("session_id") or "—")
        payload["session_id"] = session_id
        log_path = _coerce_path(payload.get("log_path"))
        progress_path = _coerce_path(payload.get("progress_path"))
        updated = None
        if log_path is not None and log_path.exists():
            updated = format_timestamp(log_path.stat().st_mtime)
        elif progress_path is not None and progress_path.exists():
            updated = format_timestamp(progress_path.stat().st_mtime)
        elif float(payload.get("_updated_at") or 0.0) > 0:
            updated = format_timestamp(float(payload["_updated_at"]))
        payload["updated_label"] = updated or "—"
        payloads.append(payload)
    return payloads


def dashboard_session_files(session_id: str | None = None) -> dict[str, Any]:
    """Resolve persisted files for a selected session or the latest session."""
    sessions = _collect_dashboard_sessions()
    if not sessions:
        return {}

    ordered_sessions = sorted(sessions.values(), key=_session_sort_key, reverse=True)
    if isinstance(session_id, str) and session_id.strip():
        if session_id not in sessions:
            return {}
        payload = dict(sessions[session_id])
    else:
        payload = dict(ordered_sessions[0])
    chosen_session = str(payload.get("session_id") or "")
    payload["session_id"] = chosen_session
    return payload


def transcript_bundles_for_session(
    session_id: str | None = None,
    *,
    transcript_dir: str | Path | None = None,
    transcript_session_id: str | None = None,
    transcript_enabled: bool = True,
) -> list[dict[str, Any]]:
    """Discover transcript bundles associated with one dashboard session."""
    if not transcript_enabled:
        return []
    bundle_dir = _coerce_path(transcript_dir) if transcript_dir is not None else LOGS_DIR / "transcripts"
    if bundle_dir is None or not bundle_dir.exists():
        return []
    bundles: list[dict[str, Any]] = []
    session_filter = str(transcript_session_id or session_id or "").strip()
    for manifest_path in bundle_dir.glob("*.manifest.json"):
        payload = _read_json_payload(manifest_path)
        if payload is None:
            continue
        if not isinstance(payload, dict):
            continue
        if session_filter and str(payload.get("session_id") or "") != session_filter:
            continue
        transcript_path = _coerce_path(payload.get("transcript_path"))
        raw_path = _coerce_path(payload.get("raw_path"))
        events_path = _coerce_path(payload.get("events_path"))
        started_at = float(payload.get("started_at") or 0.0)
        bundles.append(
            {
                "run_id": str(payload.get("run_id") or manifest_path.stem),
                "session_id": str(payload.get("session_id") or ""),
                "parent_run_id": payload.get("parent_run_id"),
                "role": str(payload.get("role") or "run"),
                "pid": payload.get("pid"),
                "started_at": started_at,
                "started_label": format_timestamp(started_at) if started_at else "—",
                "updated_label": format_timestamp(manifest_path.stat().st_mtime),
                "manifest_path": manifest_path,
                "transcript_path": transcript_path,
                "raw_path": raw_path,
                "events_path": events_path,
                "transcript_dir": bundle_dir,
                "stats": payload.get("stats") if isinstance(payload.get("stats"), dict) else {},
                "metadata": payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
            }
        )
    bundles.sort(key=lambda item: float(item.get("started_at") or 0.0), reverse=True)
    return bundles


def latest_dashboard_session_files() -> dict[str, Path | str]:
    """Return the latest session's file references for compatibility callers."""
    return dashboard_session_files()


def parse_stage_ids_from_command(log_text: str) -> tuple[int, ...]:
    """Recover stage IDs from a persisted command header when metadata is absent."""
    match = _STAGE_RE.search(log_text)
    if not match:
        return ()
    try:
        return tuple(int(token) for token in match.group(1).split(",") if token.strip())
    except ValueError:
        return ()


def _stage_ids_from_progress(progress: ProgressState) -> tuple[int, ...]:
    candidates: list[Any] = [progress.session_meta]
    candidates.extend(task.stage_ids for task in progress.tasks.values())
    return stage_ids_from_metadata(*candidates)


def last_error_excerpt(log_text: str, *, context_lines: int = 18) -> str | None:
    """Return a bounded tail around the most recent error-like log line."""
    lines = log_text.splitlines()
    if not lines:
        return None
    for idx in range(len(lines) - 1, -1, -1):
        lowered = lines[idx].lower()
        if any(marker in lowered for marker in _ERROR_MARKERS):
            end = min(len(lines), idx + context_lines)
            return "\n".join(lines[idx:end]).strip() or None
    return None


def _read_text_prefix(path: Path, *, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    safe_path = _safe_results_file(path)
    if safe_path is None:
        return ""
    try:
        with safe_path.open("rb") as handle:
            data = handle.read(max_bytes)
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def _read_json_payload(path: Path) -> Any | None:
    safe_path = _safe_results_file(path)
    if safe_path is None:
        return None
    try:
        with safe_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _tail_text(path: Path, *, max_lines: int, max_bytes: int | None = None) -> str:
    if max_lines <= 0:
        return ""
    newline_budget = max_lines + 1
    chunk_size = 8192
    buffer = bytearray()
    safe_path = _safe_results_file(path)
    if safe_path is None:
        return ""
    try:
        with safe_path.open("rb") as handle:
            handle.seek(0, 2)
            position = handle.tell()
            byte_budget = max(0, int(max_bytes)) if max_bytes is not None else None
            while position > 0 and buffer.count(b"\n") <= newline_budget:
                if byte_budget is not None:
                    remaining = byte_budget - len(buffer)
                    if remaining <= 0:
                        break
                    read_size = min(chunk_size, position, remaining)
                else:
                    read_size = min(chunk_size, position)
                position -= read_size
                handle.seek(position)
                buffer[:0] = handle.read(read_size)
    except OSError:
        return ""
    text = buffer.decode("utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    return "".join(f"{line.rstrip(chr(13) + chr(10))}\n" for line in lines[-max_lines:])


def _load_progress_state_for_diagnostics(progress_path: Path | None) -> tuple[ProgressState, bool]:
    if not isinstance(progress_path, Path):
        return ProgressState(), False
    safe_path = _safe_results_file(progress_path)
    if safe_path is None:
        return ProgressState(), False
    try:
        file_size = safe_path.stat().st_size
        replay_skipped = file_size > DIAGNOSTICS_PROGRESS_REPLAY_LIMIT_BYTES
        offset = max(0, file_size - DIAGNOSTICS_PROGRESS_REPLAY_LIMIT_BYTES) if replay_skipped else 0
        with safe_path.open("rb") as handle:
            if offset:
                handle.seek(offset)
            chunk = handle.read(DIAGNOSTICS_PROGRESS_REPLAY_LIMIT_BYTES)
        state = ProgressState()
        events, _pending = _decode_progress_events(chunk)
        for event in events:
            _apply_progress_event_safely(state, event)
        return state, replay_skipped
    except OSError:
        return ProgressState(), False


def summarize_dashboard_run(session_id: str | None = None) -> dict[str, Any]:
    """Combine bounded log, progress, and transcript evidence for one run."""
    session = dashboard_session_files(session_id=session_id)
    if not session:
        return {}

    log_path = _coerce_path(session.get("log_path"))
    progress_path = _coerce_path(session.get("progress_path"))
    transcript_dir = _coerce_path(session.get("transcript_dir"))
    transcript_session_id = str(session.get("transcript_session_id") or session.get("session_id") or "").strip()
    transcript_enabled = bool(session.get("transcript_enabled", True))
    log_head_text = ""
    log_tail_text = ""
    if log_path is not None and log_path.exists():
        log_head_text = _read_text_prefix(log_path, max_bytes=DIAGNOSTICS_LOG_HEAD_BYTES)
        log_tail_text = _tail_text(log_path, max_lines=120, max_bytes=DIAGNOSTICS_LOG_TAIL_BYTES)
    transcript_bundles = transcript_bundles_for_session(
        str(session.get("session_id") or ""),
        transcript_dir=transcript_dir,
        transcript_session_id=transcript_session_id or None,
        transcript_enabled=transcript_enabled,
    )
    latest_bundle = transcript_bundles[0] if transcript_bundles else None

    progress, progress_replay_skipped = _load_progress_state_for_diagnostics(
        progress_path if isinstance(progress_path, Path) else None
    )
    log_diagnostic_text = "\n".join(part for part in (log_head_text, log_tail_text) if part)
    stage_ids = parse_stage_ids_from_command(log_diagnostic_text) or _stage_ids_from_progress(progress)
    stage_rows = []
    if stage_ids:
        for stage in stage_statuses(progress, stage_ids, running=False):
            stage_rows.append(
                {
                    "Stage": f"{stage_display_code(stage.stage_id)} {stage.title}",
                    "Status": stage.status,
                    "Progress": int(round(stage.progress * 100.0)),
                    "Detail": stage.subtitle,
                }
            )

    updated = None
    if log_path is not None and log_path.exists():
        updated = format_timestamp(log_path.stat().st_mtime)
    elif progress_path is not None and progress_path.exists():
        updated = format_timestamp(progress_path.stat().st_mtime)
    elif float(session.get("_updated_at") or 0.0) > 0:
        updated = format_timestamp(float(session["_updated_at"]))

    return {
        "session_id": session.get("session_id"),
        "log_path": log_path,
        "progress_path": progress_path,
        "transcript_dir": transcript_dir,
        "transcript_session_id": transcript_session_id or None,
        "transcript_enabled": transcript_enabled,
        "updated_label": updated or "—",
        "stage_ids": stage_ids,
        "status_mode": progress.status_mode,
        "status_sweep": progress.status_sweep,
        "event_count": progress.event_count,
        "last_error": last_error_excerpt(log_tail_text),
        "log_tail": log_tail_text if isinstance(log_path, Path) else "",
        "progress_replay_skipped": progress_replay_skipped,
        "stage_rows": stage_rows,
        "transcript_count": len(transcript_bundles),
        "transcript_bundles": transcript_bundles,
        "latest_transcript_tail": (
            _tail_text(latest_bundle["transcript_path"], max_lines=120, max_bytes=DIAGNOSTICS_LOG_TAIL_BYTES)
            if latest_bundle and isinstance(latest_bundle.get("transcript_path"), Path)
            else ""
        ),
        "latest_events_tail": (
            _tail_text(latest_bundle["events_path"], max_lines=80, max_bytes=DIAGNOSTICS_LOG_TAIL_BYTES)
            if latest_bundle and isinstance(latest_bundle.get("events_path"), Path)
            else ""
        ),
    }


def summarize_latest_dashboard_run() -> dict[str, Any]:
    """Summarize the latest persisted dashboard session."""
    return summarize_dashboard_run()
