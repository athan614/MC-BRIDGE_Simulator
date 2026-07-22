"""Record durable, machine-readable diagnostics for simulator runs.

Each run bundle keeps raw stream data, normalized transcript lines, structured
events, and a manifest under one stem. Writers tolerate concurrent progress and
logging callbacks, so consumers may replay a bundle while a run is active.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import atexit
import errno
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, Optional

from analysis.common.stage_metadata import current_stage_ids, stage_metadata_payload

TRANSCRIPT_SESSION_ENV = "MCVD_TRANSCRIPT_SESSION_ID"
TRANSCRIPT_PARENT_RUN_ENV = "MCVD_TRANSCRIPT_PARENT_RUN_ID"
TRANSCRIPT_RUN_ENV = "MCVD_TRANSCRIPT_RUN_ID"

_MANIFEST_REPLACE_RETRY_DELAYS_S = (0.05, 0.1, 0.25, 0.5, 1.0)
_WINDOWS_TRANSIENT_REPLACE_WINERRORS = {5, 32}  # Access denied, sharing violation.

_ACTIVE_LOCK = threading.RLock()
_ACTIVE_RECORDER: Optional["RunTranscriptRecorder"] = None
_SCOPED_RECORDER: ContextVar[Optional["RunTranscriptRecorder"]] = ContextVar("mcvd_scoped_transcript_recorder", default=None)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return repr(value)


def _key_id(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, ensure_ascii=False)


def _metadata_stage_payload(metadata: Optional[Dict[str, Any]]) -> Dict[str, object]:
    if not metadata:
        return {}
    return stage_metadata_payload(
        stage_id=metadata.get("stage_id"),
        stage_ids=metadata.get("stage_ids", metadata.get("stages")),
    )


def _resolve_stage_payload(
    *,
    stage_id: int | None = None,
    stage_ids: Any = None,
    fallback: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, object]:
    explicit = stage_metadata_payload(stage_id=stage_id, stage_ids=stage_ids)
    if explicit:
        return explicit
    if fallback:
        persisted = stage_metadata_payload(
            stage_id=fallback.get("stage_id"),
            stage_ids=fallback.get("stage_ids"),
        )
        if persisted:
            return persisted
    meta_payload = _metadata_stage_payload(metadata)
    if meta_payload:
        return meta_payload
    return stage_metadata_payload()


def _is_transient_replace_error(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    if winerror in _WINDOWS_TRANSIENT_REPLACE_WINERRORS:
        return True
    if isinstance(exc, PermissionError):
        return True
    return getattr(exc, "errno", None) in {errno.EACCES, errno.EPERM}


def _manifest_tmp_path(path: Path) -> Path:
    token = f"{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.{uuid.uuid4().hex}"
    return path.with_name(f"{path.name}.{token}.tmp")


def _atomic_write_json(
    path: Path,
    payload: Dict[str, Any],
    *,
    retry_delays: tuple[float, ...] | None = None,
) -> None:
    """Replace a manifest atomically, retrying transient Windows sharing errors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _manifest_tmp_path(path)
    delays = _MANIFEST_REPLACE_RETRY_DELAYS_S if retry_delays is None else retry_delays
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        for delay_s in (*delays, None):
            try:
                tmp.replace(path)
                return
            except OSError as exc:
                if delay_s is None or not _is_transient_replace_error(exc):
                    raise
                time.sleep(max(0.0, float(delay_s)))
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@dataclass(frozen=True)
class TranscriptBundlePaths:
    """Paths that form one diagnostic bundle and should be retained together."""
    transcript_path: Path
    raw_path: Path
    events_path: Path
    manifest_path: Path


def _sanitize_stem_token(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value))
    cleaned = cleaned.strip("_")
    return cleaned or "run"


def _bundle_paths(bundle_dir: Path, stem: str) -> TranscriptBundlePaths:
    return TranscriptBundlePaths(
        transcript_path=bundle_dir / f"{stem}.transcript.log",
        raw_path=bundle_dir / f"{stem}.raw.log",
        events_path=bundle_dir / f"{stem}.events.jsonl",
        manifest_path=bundle_dir / f"{stem}.manifest.json",
    )


class RunTranscriptRecorder:
    """Thread-safe recorder for stream, task, event, and manifest state."""
    def __init__(
        self,
        *,
        paths: TranscriptBundlePaths,
        run_id: str,
        session_id: str,
        parent_run_id: str | None,
        role: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.paths = paths
        self.run_id = run_id
        self.session_id = session_id
        self.parent_run_id = parent_run_id
        self.role = role
        self.metadata = dict(metadata or {})
        if (
            current_stage_ids()
            and "stage_ids" not in self.metadata
            and "stage_id" not in self.metadata
            and "stages" not in self.metadata
        ):
            self.metadata.update(stage_metadata_payload())
        self._session_stage_payload = _metadata_stage_payload(self.metadata)
        self.started_at = time.time()
        self.stopped_at: float | None = None
        self._lock = threading.RLock()
        self._transcript_lock = threading.RLock()
        self._manifest_lock = threading.RLock()
        self._raw_handle = paths.raw_path.open("a", encoding="utf-8", buffering=1, newline="")
        self._events_handle = paths.events_path.open("a", encoding="utf-8", buffering=1)
        self._transcript_handle = paths.transcript_path.open("a", encoding="utf-8", buffering=1)
        self._line_buffers: Dict[str, str] = {"stdout": "", "stderr": ""}
        self._last_separator: Dict[str, str] = {"stdout": "", "stderr": ""}
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._completion_summary: Dict[str, Any] | None = None
        self._last_manifest_sync = 0.0
        self._stats: Dict[str, Any] = {
            "event_count": 0,
            "raw_chars": 0,
            "transcript_lines": 0,
        }
        self._manifest_failures = 0
        self._last_manifest_error: str | None = None
        self._last_manifest_error_at: float | None = None
        self._write_manifest()
        self.record_event("session_start", metadata=self.metadata)

    def _write_manifest(self) -> bool:
        stats = _json_safe(self._stats)
        if isinstance(stats, dict) and self._manifest_failures:
            stats["manifest_write_failures"] = self._manifest_failures
            stats["last_manifest_error"] = self._last_manifest_error
            stats["last_manifest_error_at"] = self._last_manifest_error_at
        payload = {
            "schema_version": "mc_bridge_transcript_bundle.v1",
            "run_id": self.run_id,
            "session_id": self.session_id,
            "parent_run_id": self.parent_run_id,
            "role": self.role,
            **self._session_stage_payload,
            "pid": os.getpid(),
            "cwd": os.getcwd(),
            "argv": list(os.sys.argv),
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "transcript_path": str(self.paths.transcript_path),
            "raw_path": str(self.paths.raw_path),
            "events_path": str(self.paths.events_path),
            "metadata": _json_safe(self.metadata),
            "completion_summary": _json_safe(self._completion_summary),
            "stats": stats,
        }
        with self._manifest_lock:
            try:
                _atomic_write_json(self.paths.manifest_path, payload)
            except OSError as exc:
                self._manifest_failures += 1
                self._last_manifest_error = repr(exc)
                self._last_manifest_error_at = time.time()
                self._last_manifest_sync = self._last_manifest_error_at
                return False
            self._last_manifest_sync = time.time()
            return True

    def _maybe_sync_manifest(self, *, force: bool = False) -> None:
        now = time.time()
        if force or (now - self._last_manifest_sync) >= 1.0:
            self._write_manifest()

    def _append_transcript_line(self, text: str, *, source: str, payload: Optional[Dict[str, Any]] = None) -> None:
        clean = text.rstrip("\r\n")
        if not clean:
            return
        with self._transcript_lock:
            self._transcript_handle.write(clean + "\n")
            self._transcript_handle.flush()
        self._stats["transcript_lines"] = int(self._stats.get("transcript_lines", 0)) + 1
        event_payload = dict(payload or {})
        event_payload.setdefault("source", source)
        event_payload.setdefault("text", clean)
        self.record_event("transcript_line", **event_payload)
        self._maybe_sync_manifest()

    def record_event(self, event_type: str, **payload: Any) -> None:
        stage_payload = _resolve_stage_payload(
            stage_id=payload.pop("stage_id", None) if "stage_id" in payload else None,
            stage_ids=payload.pop("stage_ids", None) if "stage_ids" in payload else None,
            metadata=self.metadata,
        )
        event = {
            "type": event_type,
            "timestamp": time.time(),
            "pid": os.getpid(),
            "run_id": self.run_id,
            "session_id": self.session_id,
            "parent_run_id": self.parent_run_id,
            **stage_payload,
            **_json_safe(payload),
        }
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            self._events_handle.write(line + "\n")
            self._events_handle.flush()
        self._stats["event_count"] = int(self._stats.get("event_count", 0)) + 1
        self._maybe_sync_manifest()

    def record_stream_chunk(self, stream_name: str, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._raw_handle.write(text)
            self._raw_handle.flush()
        self._stats["raw_chars"] = int(self._stats.get("raw_chars", 0)) + len(text)
        self._maybe_sync_manifest()

    def record_transcript_fragment(self, stream_name: str, text: str, *, flush: bool = False) -> None:
        if stream_name not in self._line_buffers:
            self._line_buffers[stream_name] = ""
            self._last_separator[stream_name] = ""
        buffer = self._line_buffers.get(stream_name, "") + text
        current: list[str] = []
        idx = 0
        while idx < len(buffer):
            char = buffer[idx]
            if char == "\r":
                if current:
                    self._append_transcript_line(
                        "".join(current),
                        source="stream",
                        payload={"stream": stream_name, "separator": "carriage_return"},
                    )
                    current.clear()
                self._last_separator[stream_name] = "\r"
                idx += 1
                continue
            if char == "\n":
                if self._last_separator.get(stream_name) == "\r":
                    self._last_separator[stream_name] = "\n"
                    idx += 1
                    continue
                if current:
                    self._append_transcript_line(
                        "".join(current),
                        source="stream",
                        payload={"stream": stream_name, "separator": "newline"},
                    )
                    current.clear()
                self._last_separator[stream_name] = "\n"
                idx += 1
                continue
            self._last_separator[stream_name] = ""
            current.append(char)
            idx += 1
        if flush and current:
            self._append_transcript_line(
                "".join(current),
                source="stream",
                payload={"stream": stream_name, "separator": "flush"},
            )
            current.clear()
        self._line_buffers[stream_name] = "".join(current)

    def create_task(
        self,
        key: Any,
        total: int,
        label: str,
        kind: Optional[str],
        parent: Any = None,
        *,
        stage_id: int | None = None,
        stage_ids: Any = None,
    ) -> None:
        key_id = _key_id(key)
        existing = self._tasks.get(key_id)
        stage_payload = _resolve_stage_payload(
            stage_id=stage_id,
            stage_ids=stage_ids,
            fallback=existing,
            metadata=self.metadata,
        )
        state = existing or {
            "key": _json_safe(key),
            "key_id": key_id,
            "completed": 0,
            "last_percent": None,
            "last_label": "",
        }
        state["label"] = label or str(key)
        state["kind"] = kind or "task"
        state["total"] = max(int(total), 0)
        state["parent"] = _json_safe(parent)
        if stage_payload:
            state.update(stage_payload)
        state["created_at"] = state.get("created_at", time.time())
        self._tasks[key_id] = state
        self.record_event(
            "create_task",
            key=_json_safe(key),
            key_id=key_id,
            total=int(total),
            label=label,
            kind=kind,
            parent=_json_safe(parent),
            **stage_payload,
        )
        if existing is None:
            self._emit_task_snapshot(state, status="start", force=True)
        else:
            self._emit_task_snapshot(state, status="progress", force=True)

    def update_task(
        self,
        key: Any,
        inc: int = 1,
        label: Optional[str] = None,
        *,
        stage_id: int | None = None,
        stage_ids: Any = None,
    ) -> None:
        key_id = _key_id(key)
        state = self._tasks.setdefault(
            key_id,
            {
                "key": _json_safe(key),
                "key_id": key_id,
                "label": label or str(key),
                "kind": "task",
                "total": 0,
                "completed": 0,
                "last_percent": None,
                "last_label": "",
            },
        )
        stage_payload = _resolve_stage_payload(
            stage_id=stage_id,
            stage_ids=stage_ids,
            fallback=state,
            metadata=self.metadata,
        )
        if stage_payload:
            state.update(stage_payload)
        state["completed"] = max(0, int(state.get("completed", 0)) + int(inc))
        if label:
            state["label"] = label
        total = int(state.get("total", 0))
        if total > 0:
            state["completed"] = min(state["completed"], total)
        self.record_event(
            "update_task",
            key=_json_safe(key),
            key_id=key_id,
            inc=int(inc),
            completed=int(state["completed"]),
            total=int(total),
            label=label,
            **stage_payload,
        )
        self._emit_task_snapshot(state)

    def close_task(
        self,
        key: Any,
        *,
        stage_id: int | None = None,
        stage_ids: Any = None,
    ) -> None:
        key_id = _key_id(key)
        state = self._tasks.get(key_id)
        stage_payload = _resolve_stage_payload(
            stage_id=stage_id,
            stage_ids=stage_ids,
            fallback=state,
            metadata=self.metadata,
        )
        self.record_event("close_task", key=_json_safe(key), key_id=key_id, **stage_payload)
        if state is not None:
            if stage_payload:
                state.update(stage_payload)
            self._emit_task_snapshot(state, status="done", force=True)

    def set_status(self, mode: Optional[str] = None, sweep: Optional[str] = None) -> None:
        self.record_event("set_status", mode=mode, sweep=sweep)
        parts = []
        if mode:
            parts.append(f"mode={mode}")
        if sweep:
            parts.append(f"sweep={sweep}")
        if parts:
            self._append_transcript_line("[status] " + " | ".join(parts), source="status")

    def worker_update(
        self,
        worker_id: int,
        label: str,
        worker_key: Any = None,
        worker_display: Optional[str] = None,
    ) -> None:
        self.record_event(
            "worker_update",
            worker_id=int(worker_id),
            label=label,
            worker_key=_json_safe(worker_key),
            worker_display=worker_display,
        )
        display = worker_display or f"worker {int(worker_id):02d}"
        self._append_transcript_line(
            f"[worker] {display}: {label}",
            source="worker",
            payload={"worker_id": int(worker_id)},
        )

    def note(self, category: str, message: str, **payload: Any) -> None:
        self._append_transcript_line(
            f"[{category}] {message}",
            source=category,
            payload=payload,
        )

    def record_completion_summary(
        self,
        *,
        status: str,
        completed: Any = None,
        failed: Any = None,
        skipped: Any = None,
        finalized: Any = None,
        outputs: Any = None,
        message: str | None = None,
        **payload: Any,
    ) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "status": str(status or "unknown"),
            "completed": _json_safe(completed or []),
            "failed": _json_safe(failed or []),
            "skipped": _json_safe(skipped or []),
            "finalized": _json_safe(finalized or []),
            "outputs": _json_safe(outputs or []),
            "message": message,
            "updated_at": time.time(),
            **_json_safe(payload),
        }
        self._completion_summary = summary
        self.record_event("run_completion_summary", summary=summary)

        counts = {
            "completed": len(summary["completed"]) if isinstance(summary["completed"], list) else 0,
            "failed": len(summary["failed"]) if isinstance(summary["failed"], list) else 0,
            "skipped": len(summary["skipped"]) if isinstance(summary["skipped"], list) else 0,
            "finalized": len(summary["finalized"]) if isinstance(summary["finalized"], list) else 0,
            "outputs": len(summary["outputs"]) if isinstance(summary["outputs"], list) else 0,
        }
        line = (
            f"status={summary['status']} | completed={counts['completed']} | "
            f"failed={counts['failed']} | skipped={counts['skipped']} | "
            f"finalized={counts['finalized']} | outputs={counts['outputs']}"
        )
        if message:
            line = f"{line} | {message}"
        self._append_transcript_line(f"[summary] {line}", source="summary", payload={"summary": summary})
        self._write_manifest()
        return summary

    def _emit_task_snapshot(self, state: Dict[str, Any], *, status: str = "progress", force: bool = False) -> None:
        total = int(state.get("total", 0))
        completed = int(state.get("completed", 0))
        label = str(state.get("label") or state.get("key_id"))
        kind = str(state.get("kind") or "task")
        if total > 0:
            percent = int((completed * 100) / max(total, 1))
        else:
            percent = None
        label_changed = label != str(state.get("last_label", ""))
        should_emit = force or label_changed
        if total <= 0:
            should_emit = should_emit or status != "progress"
        elif total <= 100:
            should_emit = True
        else:
            should_emit = should_emit or percent != state.get("last_percent")
        if not should_emit:
            return
        state["last_percent"] = percent
        state["last_label"] = label
        if total > 0:
            line = f"[progress][{kind}] {label}: {completed}/{total} ({completed / max(total, 1):.1%})"
        else:
            line = f"[progress][{kind}] {label}: {completed}"
        if status == "start":
            line = f"[progress][{kind}] started {label}: 0/{total}" if total > 0 else f"[progress][{kind}] started {label}"
        elif status == "done":
            if total > 0:
                line = f"[progress][{kind}] completed {label}: {completed}/{total} ({completed / max(total, 1):.1%})"
            else:
                line = f"[progress][{kind}] completed {label}: {completed}"
        self._append_transcript_line(
            line,
            source="progress",
            payload={
                "kind": kind,
                "key_id": state.get("key_id"),
                "completed": completed,
                "total": total,
                "status": status,
                **{
                    key: state.get(key)
                    for key in ("stage_id", "stage_ids")
                    if state.get(key) not in (None, [], ())
                },
            },
        )

    def stop(self) -> None:
        if self.stopped_at is not None:
            return
        for stream_name, pending in tuple(self._line_buffers.items()):
            if pending:
                self.record_transcript_fragment(stream_name, "", flush=True)
        self.record_event("session_stop")
        self.stopped_at = time.time()
        self._write_manifest()
        try:
            self._raw_handle.close()
        except Exception:
            pass
        try:
            self._events_handle.close()
        except Exception:
            pass
        try:
            self._transcript_handle.close()
        except Exception:
            pass


def get_active_recorders() -> list[RunTranscriptRecorder]:
    """Return global and context-scoped recorders without duplicates."""
    scoped = _SCOPED_RECORDER.get()
    with _ACTIVE_LOCK:
        default = _ACTIVE_RECORDER
    recorders: list[RunTranscriptRecorder] = []
    if default is not None and default.stopped_at is None:
        recorders.append(default)
    if scoped is not None and scoped.stopped_at is None and scoped is not default:
        recorders.append(scoped)
    return recorders


def get_active_recorder() -> RunTranscriptRecorder | None:
    """Return the nearest active recorder for the current execution context."""
    recorders = get_active_recorders()
    return recorders[-1] if recorders else None


def close_active_recorder() -> None:
    """Detach and close the process-wide recorder exactly once."""
    global _ACTIVE_RECORDER
    with _ACTIVE_LOCK:
        recorder = _ACTIVE_RECORDER
        _ACTIVE_RECORDER = None
    if recorder is not None:
        recorder.stop()


def start_recorder(
    log_path: Path,
    *,
    transcript_dir: Path | None = None,
    role: str = "run",
    metadata: Optional[Dict[str, Any]] = None,
    enabled: bool = True,
) -> RunTranscriptRecorder | None:
    """Replace the process-wide recorder and create a fresh transcript bundle."""
    global _ACTIVE_RECORDER
    close_active_recorder()
    if not enabled:
        return None
    bundle_dir = transcript_dir or (log_path.parent / "transcripts")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    stem = log_path.stem
    run_id = stem
    session_id = os.environ.get(TRANSCRIPT_SESSION_ENV, "").strip() or run_id
    parent_run_id = os.environ.get(TRANSCRIPT_PARENT_RUN_ENV, "").strip() or None
    recorder = RunTranscriptRecorder(
        paths=_bundle_paths(bundle_dir, stem),
        run_id=run_id,
        session_id=session_id,
        parent_run_id=parent_run_id,
        role=role,
        metadata=metadata,
    )
    with _ACTIVE_LOCK:
        _ACTIVE_RECORDER = recorder
    os.environ[TRANSCRIPT_RUN_ENV] = run_id
    os.environ[TRANSCRIPT_SESSION_ENV] = session_id
    return recorder


def create_scoped_recorder(
    stem: str,
    *,
    transcript_dir: Path | None = None,
    role: str = "run",
    metadata: Optional[Dict[str, Any]] = None,
    session_id: str | None = None,
    parent_run_id: str | None = None,
) -> RunTranscriptRecorder:
    """Create a recorder for nested work without replacing the global recorder."""
    with _ACTIVE_LOCK:
        default = _ACTIVE_RECORDER
    bundle_dir = transcript_dir or (
        default.paths.transcript_path.parent
        if default is not None
        else (Path.cwd() / "results" / "logs" / "transcripts")
    )
    bundle_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = _sanitize_stem_token(stem)
    run_id = safe_stem
    resolved_session = session_id or (default.session_id if default is not None else None) or safe_stem
    resolved_parent = parent_run_id if parent_run_id is not None else (default.run_id if default is not None else None)
    recorder = RunTranscriptRecorder(
        paths=_bundle_paths(bundle_dir, safe_stem),
        run_id=run_id,
        session_id=resolved_session,
        parent_run_id=resolved_parent,
        role=role,
        metadata=metadata,
    )
    return recorder


@contextmanager
def scoped_recorder(recorder: RunTranscriptRecorder):
    """Expose a nested recorder only within the current execution context."""
    token = _SCOPED_RECORDER.set(recorder)
    try:
        yield recorder
    finally:
        _SCOPED_RECORDER.reset(token)


@contextmanager
def scoped_child_recorder(
    stem: str,
    *,
    transcript_dir: Path | None = None,
    role: str = "run",
    metadata: Optional[Dict[str, Any]] = None,
    session_id: str | None = None,
    parent_run_id: str | None = None,
):
    """Create, scope, and reliably close a nested run recorder."""
    recorder = create_scoped_recorder(
        stem,
        transcript_dir=transcript_dir,
        role=role,
        metadata=metadata,
        session_id=session_id,
        parent_run_id=parent_run_id,
    )
    with scoped_recorder(recorder):
        try:
            yield recorder
        finally:
            recorder.stop()


def atexit_close() -> None:
    """Flush the process-wide transcript during interpreter shutdown."""
    close_active_recorder()


atexit.register(atexit_close)
