"""Replay progress events into stable dashboard task and stage models.

The JSONL reader accepts files that are growing, truncated, or replaced between
Streamlit reruns. Rendering helpers consume snapshots only; keep file-replay and
schema-compatibility logic here when progress events are extended.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from html import escape
import json
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Sequence

from analysis.dashboard.stage_details import matches_stage_pattern, stage_ids_from_metadata
from analysis.stages.catalog import STAGE_BY_ID, sort_stage_ids, stage_display_code, stage_ui_sort_key
from analysis.dashboard.workspace import DATA_DIR, FIGURES_DIR, LOGS_DIR, TABLES_DIR, format_timestamp, repo_relative


PIPELINE_STAGE_STEP_KEYS: dict[int, tuple[str, ...]] = {
    8: ("study_sensitivity",),
    9: ("snr_ts", "snr_panels"),
    10: ("study_capacity",),
    11: ("hybrid",),
}

STAGE_TASK_PATTERNS: dict[int, tuple[str, ...]] = {
    1: ("ser vs nm", "ser refine", "ser calibration", "noise"),
    2: ("lod vs distance", "lod @", "ser/snr vs distance"),
    3: ("device fom",),
    4: ("isi trade-off", "guard frontier", "isi grid"),
    8: ("t sweep", "d sweep", "binding sweep", "device sweep", "corr sweep", "ctrl regime sweep"),
    9: ("stage 09 ts sweeps", "stage 09 summary panels", "ts sweep", "summary panels"),
    10: ("information-retention modes", "information-retention analysis", "stage 10 information retention"),
    11: ("hybrid multi-dimensional benchmarks", "stage 11 hybrid benchmarks", "hybrid benchmarks"),
    12: ("hybrid hds grid", "hds grid", "hybridhds"),
}

FLOW_LIBRARY: dict[int, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    1: (
        ("setup", "Configure", ()),
        ("ser", "SER Sweep", ("ser vs nm",)),
        ("refine", "SER Refine", ("ser refine",)),
        ("noise", "Noise Baseline", ("noise",)),
        ("persist", "Persist", ()),
    ),
    2: (
        ("anchor", "Anchor Distances", ()),
        ("lod", "LoD Search", ("lod vs distance", "lod @")),
        ("metrics", "Distance Metrics", ("ser/snr vs distance",)),
        ("persist", "Persist", ()),
    ),
    3: (
        ("anchor", "Anchor Point", ()),
        ("gm", "gm Sweep", ("device fom", "device sweep")),
        ("ctot", "Ctot Sweep", ("device fom", "device sweep")),
        ("summary", "FoM Summary", ()),
    ),
    4: (
        ("guard", "Guard Set", ()),
        ("isi", "ISI Trade-off", ("isi trade-off",)),
        ("frontier", "Guard Frontier", ("guard frontier",)),
        ("grid", "Hybrid Grid", ("isi grid",)),
        ("persist", "Persist", ()),
    ),
    8: (
        ("baseline", "Baseline Freeze", ()),
        ("transport", "T + D Sweeps", ("t sweep", "d sweep")),
        ("binding", "Binding Sweep", ("binding sweep",)),
        ("device", "Device + Corr", ("device sweep", "corr sweep")),
        ("ctrl", "CTRL Regime", ("ctrl regime sweep",)),
    ),
    9: (
        ("anchor", "Anchor Nm", ()),
        ("jobs", "Ts Jobs", ("ts sweep", "snr_ts")),
        ("merge", "Merge Curves", ("snr_ts",)),
        ("panels", "Summary Panels", ("snr_panels",)),
    ),
    10: (
        ("calibration", "Calibration Stats", ("capacity",)),
        ("mi", "Soft-MI Proxy", ("capacity",)),
        ("modes", "Mode Sweep", ("information-retention modes",)),
        ("export", "Figures + Table", ("capacity",)),
    ),
    11: (
        ("hds", "HDS", ("hybrid",)),
        ("qnsi", "QNSI", ("hybrid",)),
        ("irt", "IRT", ("hybrid",)),
        ("figure", "Benchmark Figure", ("hybrid",)),
    ),
    12: (
        ("anchors", "Load LoD Anchors", ()),
        ("nm", "Nm Candidates", ("hybrid hds grid", "hds grid", "hybridhds")),
        ("dist", "Distance Surfaces", ("hybrid hds grid", "hds grid", "hybridhds")),
        ("persist", "Persist Grid", ()),
    ),
}

AGGREGATE_TASK_KINDS = {"mode", "overall", "worker"}
TASK_BREAKDOWN_STATUS_ORDER = {
    "running": 0,
    "incomplete": 1,
    "queued": 2,
    "pending": 3,
    "idle": 4,
    "completed": 5,
}


@dataclass
class TaskSnapshot:
    """Latest known state for one logical progress task."""
    key_id: str
    label: str
    total: int = 0
    completed: int = 0
    stage_ids: tuple[int, ...] = ()
    kind: str | None = None
    parent_id: str | None = None
    key: Any = None
    parent: Any = None
    created_at: float = 0.0
    updated_at: float = 0.0
    closed: bool = False
    peak_progress: float = 0.0

    @property
    def status(self) -> str:
        if self.closed or (self.total > 0 and self.completed >= self.total):
            return "completed"
        if self.completed > 0 or self.updated_at > self.created_at:
            return "running"
        return "queued"

    @property
    def progress(self) -> float:
        current = 1.0 if self.closed else 0.0
        if self.total > 0:
            current = float(self.completed) / float(self.total)
        return max(0.0, min(1.0, max(current, self.peak_progress)))

    @property
    def key_text(self) -> str:
        fragments: list[str] = []

        def _walk(value: Any) -> None:
            if value is None:
                return
            if isinstance(value, str):
                fragments.append(value.lower())
                return
            if isinstance(value, list):
                for item in value:
                    _walk(item)
                return
            if isinstance(value, dict):
                for item in value.values():
                    _walk(item)

        _walk(self.key)
        return " ".join(fragments)


@dataclass
class ProgressState:
    """Replay state reconstructed from a progress event stream."""
    tasks: dict[str, TaskSnapshot] = field(default_factory=dict)
    workers: dict[str, tuple[str, str]] = field(default_factory=dict)
    status_mode: str | None = None
    status_sweep: str | None = None
    session_meta: dict[str, Any] = field(default_factory=dict)
    completion_summary: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    started_at: float | None = None
    stopped_at: float | None = None
    event_count: int = 0
    last_timestamp: float | None = None


PROGRESS_FILE_CACHE_SAMPLE_BYTES = 512
PROGRESS_FILE_CACHE_MAX_ENTRIES = 16
PROGRESS_FILE_CACHE_TTL_SECONDS = 1800.0
PROGRESS_FILE_READ_CHUNK_BYTES = 65536
PROGRESS_FILE_REPLAY_MAX_BYTES = 8 * 1024 * 1024
PROGRESS_FILE_APPEND_MAX_BYTES = 2 * 1024 * 1024
PROGRESS_FILE_PENDING_MAX_BYTES = 1024 * 1024


@dataclass
class _ProgressFileCache:
    state: ProgressState
    offset: int
    size_bytes: int
    modified_ns: int
    file_token: tuple[int, int] | None = None
    prefix_sample: bytes = b""
    tail_sample: bytes = b""
    pending_bytes: bytes = b""
    last_accessed: float = field(default_factory=time.monotonic)


_PROGRESS_FILE_CACHE: dict[str, _ProgressFileCache] = {}
_PROGRESS_FILE_CACHE_LOCK = threading.Lock()


@dataclass
class StageStatus:
    """Stage-level progress derived from tasks, workers, and emitted results."""
    stage_id: int
    title: str
    status: str
    progress: float
    subtitle: str
    tasks: list[TaskSnapshot]


@dataclass(frozen=True)
class RunProgressSummary:
    """Compact aggregate for live-run status cards."""
    status: str
    progress: float
    completed_stages: int
    running_stages: int
    waiting_stages: int
    incomplete_stages: int
    total_stages: int
    focus_stage_id: int | None
    focus_stage_title: str | None
    detail: str


def clear_progress_state_cache() -> None:
    """Discard incremental replay state after workspace or run transitions."""
    with _PROGRESS_FILE_CACHE_LOCK:
        _PROGRESS_FILE_CACHE.clear()


def _progress_file_token(stat: Any) -> tuple[int, int] | None:
    dev = int(getattr(stat, "st_dev", 0) or 0)
    ino = int(getattr(stat, "st_ino", 0) or 0)
    if dev == 0 and ino == 0:
        return None
    return (dev, ino)


def _record_progress_warning(state: ProgressState, message: str) -> None:
    state.warnings.append(message)


def _read_progress_samples(candidate: Path, upto_offset: int) -> tuple[bytes, bytes]:
    sample_len = max(0, min(PROGRESS_FILE_CACHE_SAMPLE_BYTES, int(upto_offset)))
    if sample_len == 0:
        return b"", b""
    with candidate.open("rb") as handle:
        prefix = handle.read(sample_len)
        tail_start = max(0, int(upto_offset) - sample_len)
        handle.seek(tail_start)
        tail = handle.read(sample_len)
    return prefix, tail


def _prune_progress_file_cache(now: float | None = None) -> None:
    current_time = time.monotonic() if now is None else float(now)
    stale_keys = [
        key
        for key, cache in _PROGRESS_FILE_CACHE.items()
        if current_time - float(cache.last_accessed) > PROGRESS_FILE_CACHE_TTL_SECONDS
    ]
    for key in stale_keys:
        _PROGRESS_FILE_CACHE.pop(key, None)
    if len(_PROGRESS_FILE_CACHE) <= PROGRESS_FILE_CACHE_MAX_ENTRIES:
        return
    ordered = sorted(_PROGRESS_FILE_CACHE.items(), key=lambda item: float(item[1].last_accessed))
    while len(_PROGRESS_FILE_CACHE) > PROGRESS_FILE_CACHE_MAX_ENTRIES and ordered:
        key, _ = ordered.pop(0)
        _PROGRESS_FILE_CACHE.pop(key, None)


def _apply_progress_event_safely(state: ProgressState, event: dict[str, Any]) -> None:
    try:
        _apply_progress_event(state, event)
    except (TypeError, ValueError, OverflowError) as exc:
        event_type = str(event.get("type", "<unknown>"))
        _record_progress_warning(state, f"Skipped malformed progress event {event_type!r}: {exc}")


def _mark_progress_event_applied(state: ProgressState, timestamp: float) -> None:
    state.event_count += 1
    state.last_timestamp = max(state.last_timestamp or 0.0, timestamp)


def _update_task_peak_progress(task: TaskSnapshot) -> None:
    current = 1.0 if task.closed else 0.0
    if task.total > 0:
        current = float(task.completed) / float(task.total)
    task.peak_progress = max(float(getattr(task, "peak_progress", 0.0) or 0.0), max(0.0, min(1.0, current)))


def _apply_progress_event(state: ProgressState, event: dict[str, Any]) -> None:
    timestamp = float(event.get("timestamp", 0.0) or 0.0)
    event_type = str(event.get("type", ""))

    if event_type == "session_start":
        session_meta = dict(event.get("session_meta", {}) or {})
        _mark_progress_event_applied(state, timestamp)
        if state.started_at is None:
            state.started_at = timestamp
        elif timestamp:
            state.started_at = min(state.started_at, timestamp)
        if not state.session_meta:
            state.session_meta = session_meta
        return
    if event_type == "session_stop":
        _mark_progress_event_applied(state, timestamp)
        state.stopped_at = timestamp
        return
    if event_type == "run_completion_summary":
        _mark_progress_event_applied(state, timestamp)
        summary = event.get("summary")
        state.completion_summary = dict(summary) if isinstance(summary, dict) else {"raw": summary}
        return
    if event_type == "set_status":
        _mark_progress_event_applied(state, timestamp)
        state.status_mode = event.get("mode")
        state.status_sweep = event.get("sweep")
        return
    if event_type == "worker_update":
        worker_id = int(event.get("worker_id", -1))
        worker_key_id = str(event.get("worker_key_id") or f"worker:{worker_id}")
        worker_display = event.get("worker_display")
        if not isinstance(worker_display, str) or not worker_display.strip():
            worker_display = f"Worker {worker_id:02d}" if worker_id >= 0 else "Worker"
        _mark_progress_event_applied(state, timestamp)
        state.workers[worker_key_id] = (str(worker_display), str(event.get("label", "")))
        return
    if event_type == "create_task":
        key_id = str(event.get("key_id"))
        event_stage_ids = _event_stage_ids(event)
        total = int(event.get("total", 0) or 0)
        _mark_progress_event_applied(state, timestamp)
        task = state.tasks.get(key_id)
        if task is None:
            task = TaskSnapshot(key_id=key_id, label=str(event.get("label", "")))
            state.tasks[key_id] = task
            task.created_at = timestamp
            task.updated_at = timestamp
        task.label = str(event.get("label", task.label))
        task.total = total
        task.stage_ids = stage_ids_from_metadata(task.stage_ids, event_stage_ids)
        task.kind = event.get("kind")
        task.parent_id = event.get("parent_id")
        task.key = event.get("key")
        task.parent = event.get("parent")
        _update_task_peak_progress(task)
        return
    if event_type == "update_task":
        key_id = str(event.get("key_id"))
        event_stage_ids = _event_stage_ids(event)
        inc = int(event.get("inc", 0) or 0)
        _mark_progress_event_applied(state, timestamp)
        task = state.tasks.get(key_id)
        if task is None:
            task = TaskSnapshot(key_id=key_id, label=str(event.get("label", "")))
            state.tasks[key_id] = task
        task.completed += inc
        task.stage_ids = stage_ids_from_metadata(task.stage_ids, event_stage_ids)
        if event.get("label"):
            task.label = str(event.get("label"))
        task.updated_at = max(task.updated_at, timestamp)
        _update_task_peak_progress(task)
        return
    if event_type == "close_task":
        key_id = str(event.get("key_id"))
        event_stage_ids = _event_stage_ids(event)
        _mark_progress_event_applied(state, timestamp)
        task = state.tasks.get(key_id)
        if task is None:
            task = TaskSnapshot(key_id=key_id, label=str(event.get("key", "")))
            state.tasks[key_id] = task
        task.stage_ids = stage_ids_from_metadata(task.stage_ids, event_stage_ids)
        task.closed = True
        task.updated_at = max(task.updated_at, timestamp)
        if task.total > 0:
            task.completed = max(task.completed, task.total)
        _update_task_peak_progress(task)
        return

    _mark_progress_event_applied(state, timestamp)


def _decode_progress_events(chunk: bytes, *, pending: bytes = b"") -> tuple[list[dict[str, Any]], bytes]:
    payload = pending + chunk
    if not payload:
        return [], b""
    raw_lines = payload.splitlines(keepends=True)
    trailing = b""
    if raw_lines and not raw_lines[-1].endswith((b"\n", b"\r")):
        trailing = raw_lines.pop()

    events: list[dict[str, Any]] = []
    for raw_line in raw_lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    if len(trailing) > PROGRESS_FILE_PENDING_MAX_BYTES:
        trailing = trailing[-PROGRESS_FILE_PENDING_MAX_BYTES:]
    return events, trailing


def _bounded_progress_replay_start(handle: Any, *, size_bytes: int) -> tuple[int, bool]:
    start = max(0, int(size_bytes) - int(PROGRESS_FILE_REPLAY_MAX_BYTES))
    if start <= 0:
        handle.seek(0)
        return 0, False

    handle.seek(start)
    sample = handle.read(PROGRESS_FILE_READ_CHUNK_BYTES)
    newline_positions = [pos for pos in (sample.find(b"\n"), sample.find(b"\r")) if pos >= 0]
    if newline_positions:
        start += min(newline_positions) + 1
    else:
        start += len(sample)
    handle.seek(start)
    return start, True


def _replay_progress_file(candidate: Path, *, stat: Any) -> _ProgressFileCache:
    state = ProgressState()
    pending = b""
    file_size = int(stat.st_size)
    replay_truncated = False
    replay_start = 0
    with candidate.open("rb") as handle:
        replay_start, replay_truncated = _bounded_progress_replay_start(handle, size_bytes=file_size)
        remaining_bytes = max(0, file_size - replay_start)
        while remaining_bytes > 0:
            chunk = handle.read(min(PROGRESS_FILE_READ_CHUNK_BYTES, remaining_bytes))
            if not chunk:
                break
            remaining_bytes -= len(chunk)
            events, pending = _decode_progress_events(chunk, pending=pending)
            for event in events:
                _apply_progress_event_safely(state, event)
        offset = handle.tell()
    if replay_truncated:
        state.session_meta["_dashboard_progress_truncated"] = True
        state.session_meta["_dashboard_progress_replay_start"] = replay_start
        state.session_meta["_dashboard_progress_file_size"] = file_size
    prefix_sample, tail_sample = _read_progress_samples(candidate, offset)
    return _ProgressFileCache(
        state=state,
        offset=offset,
        size_bytes=int(stat.st_size),
        modified_ns=int(stat.st_mtime_ns),
        file_token=_progress_file_token(stat),
        prefix_sample=prefix_sample,
        tail_sample=tail_sample,
        pending_bytes=pending,
    )


def _progress_file_looks_appended(candidate: Path, cache: _ProgressFileCache, *, stat: Any) -> bool:
    current_token = _progress_file_token(stat)
    if cache.file_token is not None and current_token is not None and current_token != cache.file_token:
        return False
    with candidate.open("rb") as handle:
        if cache.prefix_sample:
            prefix = handle.read(len(cache.prefix_sample))
            if prefix != cache.prefix_sample:
                return False
        if cache.tail_sample:
            tail_start = max(0, cache.offset - len(cache.tail_sample))
            handle.seek(tail_start)
            tail = handle.read(len(cache.tail_sample))
            if tail != cache.tail_sample:
                return False
    return True


def _incremental_progress_update(candidate: Path, cache: _ProgressFileCache, *, stat: Any) -> _ProgressFileCache:
    if int(stat.st_size) < cache.offset:
        return _replay_progress_file(candidate, stat=stat)
    if int(stat.st_size) == cache.size_bytes and int(stat.st_mtime_ns) == cache.modified_ns:
        cache.last_accessed = time.monotonic()
        return cache
    if int(stat.st_size) <= cache.size_bytes or int(stat.st_mtime_ns) < cache.modified_ns:
        return _replay_progress_file(candidate, stat=stat)
    if not _progress_file_looks_appended(candidate, cache, stat=stat):
        return _replay_progress_file(candidate, stat=stat)
    delta_bytes = int(stat.st_size) - int(cache.offset)
    if delta_bytes > PROGRESS_FILE_APPEND_MAX_BYTES:
        return _replay_progress_file(candidate, stat=stat)

    with candidate.open("rb") as handle:
        handle.seek(cache.offset)
        chunk = handle.read(delta_bytes)
        offset = handle.tell()

    events, pending = _decode_progress_events(chunk, pending=cache.pending_bytes)
    for event in events:
        _apply_progress_event_safely(cache.state, event)
    cache.offset = offset
    cache.size_bytes = int(stat.st_size)
    cache.modified_ns = int(stat.st_mtime_ns)
    cache.file_token = _progress_file_token(stat)
    cache.prefix_sample, cache.tail_sample = _read_progress_samples(candidate, cache.offset)
    cache.pending_bytes = pending
    cache.last_accessed = time.monotonic()
    return cache


def load_progress_state(path: str | Path | None) -> ProgressState:
    """Replay new JSONL bytes and return an isolated snapshot for rendering."""
    state = ProgressState()
    if path is None:
        return state
    candidate = Path(path)
    try:
        if not candidate.exists():
            return state
        cache_key = str(candidate.resolve(strict=False))
        stat = candidate.stat()
    except OSError:
        return state
    with _PROGRESS_FILE_CACHE_LOCK:
        try:
            _prune_progress_file_cache()
            cache = _PROGRESS_FILE_CACHE.get(cache_key)
            if cache is None:
                cache = _replay_progress_file(candidate, stat=stat)
                cache.last_accessed = time.monotonic()
                _PROGRESS_FILE_CACHE[cache_key] = cache
            else:
                cache = _incremental_progress_update(candidate, cache, stat=stat)
                _PROGRESS_FILE_CACHE[cache_key] = cache
            _prune_progress_file_cache()
            return deepcopy(cache.state)
        except OSError:
            cache = _PROGRESS_FILE_CACHE.get(cache_key)
            if cache is not None:
                cache.last_accessed = time.monotonic()
                return deepcopy(cache.state)
            return state


def _task_matches(task: TaskSnapshot, stage_id: int) -> bool:
    explicit_stage_ids = stage_ids_from_metadata(getattr(task, "stage_ids", ()))
    if explicit_stage_ids:
        return int(stage_id) in explicit_stage_ids
    step_key = _task_step_key(task)
    if step_key is not None:
        return step_key in PIPELINE_STAGE_STEP_KEYS.get(stage_id, ())
    patterns = STAGE_TASK_PATTERNS.get(stage_id, ())
    return _task_matches_patterns(task, patterns)


def _task_kind(task: Any) -> str:
    return str(getattr(task, "kind", "") or "").strip().lower()


def _is_stage_work_task(task: Any) -> bool:
    return _task_kind(task) not in AGGREGATE_TASK_KINDS


def _stage_progress_tasks(tasks: Sequence[TaskSnapshot]) -> list[TaskSnapshot]:
    task_ids = {str(getattr(task, "key_id", "") or "") for task in tasks}
    parent_ids: set[str] = set()
    for task in tasks:
        parent_id = getattr(task, "parent_id", None)
        if parent_id is None:
            continue
        parent_text = str(parent_id)
        if parent_text in task_ids:
            parent_ids.add(parent_text)
    leaves = [task for task in tasks if str(getattr(task, "key_id", "") or "") not in parent_ids]
    return leaves or list(tasks)


def _event_stage_ids(event: dict[str, Any]) -> tuple[int, ...]:
    return stage_ids_from_metadata(event.get("stage_ids"), event.get("stage_id"))


def _task_step_key(task: TaskSnapshot) -> str | None:
    if isinstance(task.key, list) and len(task.key) >= 2 and str(task.key[0]).lower() == "step":
        return str(task.key[1]).strip().lower()
    return None


def _task_matches_patterns(task: TaskSnapshot, patterns: Sequence[str]) -> bool:
    step_key = _task_step_key(task)
    if step_key is not None and any(step_key == str(pattern).strip().lower() for pattern in patterns):
        return True
    return any(
        matches_stage_pattern(task.label, pattern) or matches_stage_pattern(task.key_text, pattern)
        for pattern in patterns
    )


def _worker_label_is_active(label: str) -> bool:
    normalized = str(label or "").strip().lower()
    return bool(normalized) and normalized not in {"idle", "queued", "pending", "waiting", "complete", "completed", "done"}


def _worker_label_matches_stage(label: str, stage_id: int) -> bool:
    if not _worker_label_is_active(label):
        return False
    label_text = str(label or "")
    label_lower = label_text.lower()
    numeric_tokens = {
        f"stage {int(stage_id)}",
        f"stage {int(stage_id):02d}",
        f"stage{int(stage_id)}",
        f"stage{int(stage_id):02d}",
    }
    if any(token in label_lower for token in numeric_tokens):
        return True
    if matches_stage_pattern(label_text, STAGE_BY_ID[stage_id].title):
        return True
    return any(matches_stage_pattern(label_text, pattern) for pattern in STAGE_TASK_PATTERNS.get(stage_id, ()))


def _has_active_worker_for_stage(progress: ProgressState, stage_id: int) -> bool:
    workers = getattr(progress, "workers", {}) or {}
    return any(_worker_label_matches_stage(label, stage_id) for _, label in workers.values())


def stage_statuses(progress: ProgressState, stage_ids: Sequence[int], *, running: bool) -> list[StageStatus]:
    """Derive ordered stage states from replayed tasks and active workers."""
    stage_models: list[StageStatus] = []
    prior_complete = True
    seen_stage_activity = False
    for stage_id in sort_stage_ids(stage_ids):
        entry = STAGE_BY_ID[stage_id]
        matched = [
            task
            for task in progress.tasks.values()
            if _task_matches(task, stage_id) and _is_stage_work_task(task)
        ]
        progress_tasks = _stage_progress_tasks(matched)
        stage_has_running_task = any(task.status == "running" for task in matched)
        stage_has_active_worker = _has_active_worker_for_stage(progress, stage_id)
        progress_value = 0.0
        if progress_tasks:
            totals = sum(max(task.total, 0) for task in progress_tasks)
            if totals > 0:
                weighted_progress = min(
                    1.0,
                    sum(min(task.completed, max(task.total, 0)) for task in progress_tasks) / float(totals),
                )
                peak_progress = min(
                    1.0,
                    sum(task.progress * max(task.total, 0) for task in progress_tasks) / float(totals),
                )
                progress_value = max(weighted_progress, peak_progress)
            else:
                progress_value = sum(task.progress for task in progress_tasks) / float(len(progress_tasks))

        if progress_tasks and all(task.status == "completed" for task in progress_tasks):
            status = "completed"
            progress_value = max(progress_value, 1.0)
        elif running and (stage_has_running_task or stage_has_active_worker):
            status = "running"
        elif progress_tasks and not running:
            status = "incomplete"
        elif not running and prior_complete and not seen_stage_activity:
            status = "incomplete"
        elif running:
            status = "queued" if prior_complete else "pending"
        elif seen_stage_activity and prior_complete:
            status = "incomplete"
        else:
            status = "idle"

        if status == "completed":
            prior_complete = True
        elif status == "running":
            prior_complete = False
        elif status == "incomplete":
            prior_complete = False
        elif status in {"queued", "pending"} and prior_complete:
            prior_complete = False
        if matched or stage_has_active_worker or status in {"completed", "running", "incomplete"}:
            seen_stage_activity = True

        if matched:
            subtitle = f"{len(matched)} task{'s' if len(matched) != 1 else ''}"
        elif stage_has_active_worker:
            subtitle = "Active worker"
        else:
            subtitle = entry.description

        stage_models.append(
            StageStatus(
                stage_id=stage_id,
                title=entry.title,
                status=status,
                progress=progress_value,
                subtitle=subtitle,
                tasks=matched,
            )
        )
    return stage_models


def stage_task_breakdown(stage: StageStatus, *, limit: int | None = None) -> list[TaskSnapshot]:
    tasks = list(getattr(stage, "tasks", ()) or ())
    tasks.sort(
        key=lambda item: (
            TASK_BREAKDOWN_STATUS_ORDER.get(str(getattr(item, "status", "queued") or "queued"), 99),
            -float(getattr(item, "updated_at", 0.0) or 0.0),
            str(getattr(item, "label", "") or "").lower(),
        )
    )
    return tasks if limit is None else tasks[:limit]


def current_stage(stage_models: Sequence[StageStatus]) -> StageStatus | None:
    def _stage_activity_timestamp(stage: Any) -> float:
        return max(
            (
                max(
                    float(getattr(task, "updated_at", 0.0) or 0.0),
                    float(getattr(task, "created_at", 0.0) or 0.0),
                )
                for task in getattr(stage, "tasks", ())
            ),
            default=0.0,
        )

    def _stage_progress_value(stage: Any) -> float:
        return float(getattr(stage, "progress", 0.0) or 0.0)

    def _stage_sort_value(stage: Any) -> int:
        return stage_ui_sort_key(int(getattr(stage, "stage_id", 0) or 0))

    running = [stage for stage in stage_models if getattr(stage, "status", "idle") == "running"]
    if running:
        return max(
            running,
            key=lambda stage: (
                _stage_activity_timestamp(stage),
                _stage_progress_value(stage),
                _stage_sort_value(stage),
            ),
        )
    incomplete = [stage for stage in stage_models if getattr(stage, "status", "idle") == "incomplete"]
    if incomplete:
        return max(
            incomplete,
            key=lambda stage: (
                _stage_activity_timestamp(stage),
                _stage_progress_value(stage),
                _stage_sort_value(stage),
            ),
        )
    queued = [stage for stage in stage_models if getattr(stage, "status", "idle") in {"queued", "pending"}]
    if queued:
        return min(queued, key=_stage_sort_value)
    return stage_models[-1] if stage_models else None


def run_progress_summary(
    stage_models: Sequence[StageStatus],
    *,
    running: bool,
    session_stopped: bool = False,
) -> RunProgressSummary:
    """Aggregate stage states into a single run-level status model."""
    stages = list(stage_models)
    total_stages = len(stages)
    if total_stages == 0:
        return RunProgressSummary(
            status="idle",
            progress=0.0,
            completed_stages=0,
            running_stages=0,
            waiting_stages=0,
            incomplete_stages=0,
            total_stages=0,
            focus_stage_id=None,
            focus_stage_title=None,
            detail="No stages are selected for this run.",
        )

    statuses = [str(getattr(stage, "status", "idle")).strip().lower() or "idle" for stage in stages]
    completed_stages = statuses.count("completed")
    running_stages = statuses.count("running")
    waiting_stages = sum(status in {"queued", "pending"} for status in statuses)
    incomplete_stages = statuses.count("incomplete")
    progress_values = [
        max(0.0, min(1.0, float(getattr(stage, "progress", 0.0) or 0.0)))
        for stage in stages
    ]
    progress_value = sum(progress_values) / float(total_stages)
    focus = current_stage(stages)
    focus_stage_id = int(focus.stage_id) if focus is not None else None
    focus_stage_title = str(focus.title) if focus is not None else None

    if completed_stages == total_stages and running and not session_stopped:
        status = "finalizing"
        detail = "All selected stages completed; finalizing outputs and closing the run."
        progress_value = 1.0
    elif completed_stages == total_stages:
        status = "completed"
        detail = "All selected stages have completed."
        progress_value = 1.0
    elif running_stages:
        status = "running"
        if focus is not None:
            detail = f"{stage_display_code(int(focus.stage_id))} {focus.title} is running."
        else:
            detail = "At least one stage is running."
    elif running and completed_stages == 0 and waiting_stages == total_stages:
        status = "queued"
        if focus is not None:
            detail = f"{stage_display_code(int(focus.stage_id))} {focus.title} is queued to start."
        else:
            detail = "Waiting for the first stage task to start."
    elif running:
        status = "pending"
        if focus is not None:
            detail = f"{stage_display_code(int(focus.stage_id))} {focus.title} is pending."
        else:
            detail = "Waiting for the next stage task to start."
    elif incomplete_stages:
        status = "incomplete"
        if focus is not None:
            detail = f"{stage_display_code(int(focus.stage_id))} {focus.title} stopped before completion."
        else:
            detail = "The run stopped before all selected stages completed."
    else:
        status = "idle"
        detail = "No active stage progress is available."

    return RunProgressSummary(
        status=status,
        progress=progress_value,
        completed_stages=completed_stages,
        running_stages=running_stages,
        waiting_stages=waiting_stages,
        incomplete_stages=incomplete_stages,
        total_stages=total_stages,
        focus_stage_id=focus_stage_id,
        focus_stage_title=focus_stage_title,
        detail=detail,
    )


def stage_rail_html(stage_models: Sequence[StageStatus]) -> str:
    cards: list[str] = []
    for stage in stage_models:
        pct = int(round(stage.progress * 100.0))
        cards.append(
            (
                f'<article class="mcvd-cockpit-stage is-{escape(stage.status)}">'
                f'<div class="mcvd-cockpit-stage-top"><span class="mcvd-stage-id">{escape(stage_display_code(stage.stage_id))}</span>'
                f'<span class="mcvd-stage-state">{escape(stage.status)}</span></div>'
                f"<h4>{escape(stage.title)}</h4>"
                f"<p>{escape(stage.subtitle)}</p>"
                f'<div class="mcvd-stage-meter"><span style="width:{pct}%"></span></div>'
                f"<small>{pct}%</small>"
                "</article>"
            )
        )
    return f'<section class="mcvd-cockpit-rail">{"".join(cards)}</section>'


def _node_status(stage: StageStatus, index: int, patterns: tuple[str, ...], explicit_statuses: list[str | None]) -> str:
    explicit = explicit_statuses[index]
    if explicit:
        return explicit
    if stage.status == "completed":
        return "completed"
    if stage.status == "running":
        active_idx = next((idx for idx, value in enumerate(explicit_statuses) if value == "running"), None)
        if active_idx is None:
            active_idx = next((idx for idx, value in enumerate(explicit_statuses) if value != "completed"), 0)
        if index < active_idx:
            return "completed"
        if index == active_idx:
            return "running"
        return "queued"
    if stage.status == "incomplete":
        incomplete_idx = next((idx for idx, value in enumerate(explicit_statuses) if value == "incomplete"), None)
        if incomplete_idx is None:
            return "incomplete"
        if index < incomplete_idx:
            return "completed"
        if index == incomplete_idx:
            return "incomplete"
        return "idle"
    if stage.status in {"queued", "pending"}:
        return "queued"
    return "idle"


def flowchart_html(stage: StageStatus) -> str:
    flow = FLOW_LIBRARY.get(stage.stage_id, ())
    if not flow:
        return ""
    explicit_statuses: list[str | None] = []
    for _, _, patterns in flow:
        matched = [
            task
            for task in stage.tasks
            if _task_matches_patterns(task, patterns)
        ] if patterns else []
        if matched and stage.status == "running" and any(task.status == "running" for task in matched):
            explicit_statuses.append("running")
        elif matched and all(task.status == "completed" for task in matched):
            explicit_statuses.append("completed")
        elif matched and stage.status == "incomplete":
            explicit_statuses.append("incomplete")
        else:
            explicit_statuses.append(None)

    nodes: list[str] = []
    for index, (_, label, patterns) in enumerate(flow):
        status = _node_status(stage, index, patterns, explicit_statuses)
        nodes.append(
            (
                f'<div class="mcvd-flow-node is-{escape(status)}">'
                f'<span class="mcvd-flow-step">{index + 1:02d}</span>'
                f"<strong>{escape(label)}</strong>"
                f"<small>{escape(status)}</small>"
                "</div>"
            )
        )
    connectors = "".join('<div class="mcvd-flow-connector"></div>' for _ in range(max(len(nodes) - 1, 0)))
    merged: list[str] = []
    for idx, node in enumerate(nodes):
        merged.append(node)
        if idx < len(nodes) - 1:
            merged.append(connectors.split("</div>", len(nodes) - 1)[idx] + "</div>")
    # simpler deterministic join
    final_parts: list[str] = []
    for idx, node in enumerate(nodes):
        final_parts.append(node)
        if idx < len(nodes) - 1:
            final_parts.append('<div class="mcvd-flow-connector"></div>')
    return f'<section class="mcvd-flow-grid">{"".join(final_parts)}</section>'


def active_tasks(progress: ProgressState, limit: int = 10) -> list[TaskSnapshot]:
    """Return the most recently updated unfinished tasks."""
    tasks = [
        task
        for task in progress.tasks.values()
        if task.status == "running" and _is_stage_work_task(task) and (task.completed > 0 or task.total == 0)
    ]
    tasks.sort(key=lambda item: item.updated_at, reverse=True)
    return tasks[:limit]


def recent_results(started_at: float | None, limit: int = 18) -> dict[str, list[dict[str, Any]]]:
    """Discover output artefacts created or updated during the current run."""
    roots = {
        "Data": DATA_DIR,
        "Figures": FIGURES_DIR,
        "Tables": TABLES_DIR,
        "Logs": LOGS_DIR,
    }
    output: dict[str, list[dict[str, Any]]] = {}
    threshold = float(started_at or 0.0)
    now = time.time()
    for label, root in roots.items():
        items: list[dict[str, Any]] = []
        try:
            root_exists = root.exists()
        except (FileNotFoundError, OSError, PermissionError):
            root_exists = False
        if root_exists:
            try:
                paths = root.rglob("*")
                for path in paths:
                    try:
                        if not path.is_file():
                            continue
                        stat = path.stat()
                    except (FileNotFoundError, OSError, PermissionError):
                        continue
                    if root == LOGS_DIR:
                        try:
                            relative_parts = path.relative_to(LOGS_DIR).parts
                        except ValueError:
                            relative_parts = ()
                        if relative_parts and relative_parts[0] == "transcripts":
                            continue
                    if stat.st_mtime < threshold:
                        continue
                    items.append(
                        {
                            "path": repo_relative(path),
                            "modified": format_timestamp(stat.st_mtime),
                            "modified_ts": float(stat.st_mtime),
                            "fresh": bool(stat.st_mtime >= max(threshold, now - 120.0)),
                        }
                    )
            except (FileNotFoundError, OSError, PermissionError):
                pass
        items.sort(key=lambda item: float(item["modified_ts"]), reverse=True)
        output[label] = items[:limit]
    return output
