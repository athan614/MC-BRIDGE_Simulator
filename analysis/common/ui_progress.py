"""Present one progress API through GUI, Rich, tqdm, and headless backends.

Progress events are recorded independently of presentation so the dashboard can
reconstruct task state from JSONL after a restart. New backends should preserve
the task lifecycle and stage metadata emitted by ``ProgressManager``.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union, TYPE_CHECKING, Callable
import json
import os
from pathlib import Path
import time
import math
import threading
import queue
import platform

from analysis.common.run_transcript import get_active_recorders
from analysis.common.stage_metadata import current_stage_ids, stage_metadata_payload

# Optional GUI imports are isolated so headless analysis environments remain supported.
if TYPE_CHECKING:
    import tkinter as tk
    from tkinter import ttk
    TkWidget = Union[tk.Widget, ttk.Widget]
else:
    TkWidget = Any

# Backend-neutral helpers

class _NoopBar:
    def update(self, n: int = 1, **_): 
        self._completed = getattr(self, '_completed', 0) + n
    def set_description(self, *_args, **_kw): pass
    def close(self): pass
    @property
    def completed(self) -> int:
        return getattr(self, '_completed', 0)


def _json_safe_key(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, tuple):
        return [_json_safe_key(item) for item in value]
    if isinstance(value, list):
        return [_json_safe_key(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe_key(item) for key, item in value.items()}
    return repr(value)


def _key_id(value: Any) -> str:
    return json.dumps(_json_safe_key(value), sort_keys=True, ensure_ascii=False)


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


class _ProgressEventRecorder:
    def __init__(self, path: str | Path, session_meta: Optional[Dict[str, Any]] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.session_meta = session_meta or {}
        self.completion_summary: Dict[str, Any] | None = None
        if (
            current_stage_ids()
            and "stage_ids" not in self.session_meta
            and "stage_id" not in self.session_meta
            and "stages" not in self.session_meta
        ):
            self.session_meta.update(stage_metadata_payload())
        self._session_stage_payload = _metadata_stage_payload(self.session_meta)
        self._task_stage_payloads: Dict[str, Dict[str, Any]] = {}
        self.record("session_start", session_meta=self.session_meta)

    def record(self, event_type: str, **payload: Any) -> None:
        stage_payload = _resolve_stage_payload(
            stage_id=payload.pop("stage_id", None) if "stage_id" in payload else None,
            stage_ids=payload.pop("stage_ids", None) if "stage_ids" in payload else None,
            metadata=self.session_meta,
        )
        event = {
            "type": event_type,
            "timestamp": time.time(),
            "pid": os.getpid(),
            **stage_payload,
            **payload,
        }
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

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
        stage_payload = _resolve_stage_payload(
            stage_id=stage_id,
            stage_ids=stage_ids,
            fallback=self._task_stage_payloads.get(key_id),
            metadata=self.session_meta,
        )
        if stage_payload:
            self._task_stage_payloads[key_id] = dict(stage_payload)
        self.record(
            "create_task",
            key=_json_safe_key(key),
            key_id=key_id,
            total=int(total),
            label=label,
            kind=kind,
            parent=_json_safe_key(parent),
            parent_id=_key_id(parent) if parent is not None else None,
            **stage_payload,
        )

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
        stage_payload = _resolve_stage_payload(
            stage_id=stage_id,
            stage_ids=stage_ids,
            fallback=self._task_stage_payloads.get(key_id),
            metadata=self.session_meta,
        )
        if stage_payload:
            self._task_stage_payloads[key_id] = dict(stage_payload)
        self.record(
            "update_task",
            key=_json_safe_key(key),
            key_id=key_id,
            inc=int(inc),
            label=label,
            **stage_payload,
        )

    def close_task(
        self,
        key: Any,
        *,
        stage_id: int | None = None,
        stage_ids: Any = None,
    ) -> None:
        key_id = _key_id(key)
        stage_payload = _resolve_stage_payload(
            stage_id=stage_id,
            stage_ids=stage_ids,
            fallback=self._task_stage_payloads.get(key_id),
            metadata=self.session_meta,
        )
        self.record("close_task", key=_json_safe_key(key), key_id=key_id, **stage_payload)

    def set_status(self, mode: Optional[str] = None, sweep: Optional[str] = None) -> None:
        self.record("set_status", mode=mode, sweep=sweep)

    def worker_update(
        self,
        worker_id: int,
        label: str,
        worker_key: Any = None,
        worker_display: Optional[str] = None,
    ) -> None:
        self.record(
            "worker_update",
            worker_id=int(worker_id),
            label=label,
            worker_key=_json_safe_key(worker_key),
            worker_key_id=_key_id(worker_key) if worker_key is not None else None,
            worker_display=worker_display,
        )

    def record_completion_summary(self, summary: Dict[str, Any]) -> None:
        self.completion_summary = dict(summary)
        self.record("run_completion_summary", summary=_json_safe_key(summary))

    def stop(self) -> None:
        self.record("session_stop")


def progress_events_enabled() -> bool:
    """Return whether the current process should emit dashboard progress JSONL."""
    return bool(os.environ.get("MCVD_PROGRESS_PATH"))


def record_progress_completion_summary(summary: Dict[str, Any]) -> None:
    """Append a run-completion summary to the active progress event stream."""
    progress_path = os.environ.get("MCVD_PROGRESS_PATH")
    if not progress_path:
        return
    path = Path(progress_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "type": "run_completion_summary",
        "timestamp": time.time(),
        "pid": os.getpid(),
        "summary": _json_safe_key(summary),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")

def _now() -> float:
    return time.perf_counter()

def _fmt_hms(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds <= 0:
        return "—"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h: return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"

# Tkinter backend

@dataclass
class _GuiRow:
    total: int
    completed: int = 0
    start: float = field(default_factory=_now)
    label: str = ""
    parent: Optional[Any] = None  # Changed from Tuple to Any for parent key
    widget: Any = None  # (frame, label, bar, eta_label)
    last_eta: str = "—"
    _smoothed_rate: Optional[float] = None  # Stabilizes ETA across uneven task updates.

class _GuiBackend:
    """
    Tkinter UI running in its own thread; receives dict events via Queue.
    """
    def __init__(self, session_meta: Optional[Dict[str, Any]] = None):
        self.session_meta = session_meta or {}
        self.events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.rows: Dict[Any, _GuiRow] = {}
        self.workers: Dict[int, str] = {}
        self._last_worker_labels: Dict[int, str] = {}
        self.root: Optional[Any] = None
        self.frames: Dict[str, Any] = {}
        self.status_var: Optional[Any] = None
        # The stop callback crosses the Tk event thread and the runner thread.
        self.stop_button: Optional[Any] = None
        self.stop_callback: Optional[Callable[[], None]] = None
        self.stop_pressed: bool = False

    # Runner-facing lifecycle
    def start(self) -> None:
        self.thread.start()

    def post(self, evt: Dict[str, Any]) -> None:
        self.events.put(evt)

    def stop(self) -> None:
        self.events.put({"type": "stop"})
        # Allow the Tk thread to release widgets before the caller exits.
        for _ in range(100):
            if not self.thread.is_alive(): break
            time.sleep(0.01)

    def set_stop_callback(self, callback: Callable[[], None]) -> None:
        """Set the callback function to call when stop button is pressed."""
        self.stop_callback = callback

    # Tk event thread
    def _run(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        self.root = root
        root.title("Tri‑Channel OECT Simulator — Progress")
        resume_str = "RESUME" if self.session_meta.get("resume") else "FRESH"
        root.title(f"Tri‑Channel OECT Simulator — {resume_str}")
        root.protocol("WM_DELETE_WINDOW", lambda: self.post({"type":"stop"}))
        root.minsize(720, 420)

        header = ttk.Frame(root, padding=8); header.pack(side="top", fill="x")
        title = ttk.Label(header, text="Tri‑Channel OECT Simulator", font=("TkDefaultFont", 12, "bold"))
        title.pack(side="left")

        # The stop control shares the header but invokes the runner callback asynchronously.
        stop_frame = ttk.Frame(header)
        stop_frame.pack(side="right")
        
        self.stop_button = ttk.Button(
            stop_frame, 
            text="🛑 STOP", 
            command=self._on_stop_clicked,
            width=10
        )
        self.stop_button.pack(side="right", padx=(0, 10))

        self.status_var = tk.StringVar(value="Status: preparing…")
        status = ttk.Label(header, textvariable=self.status_var)
        status.pack(side="right")

        flags = self._meta_summary()
        flags_lbl = ttk.Label(root, text=flags, padding=6, relief="groove", justify="left")
        flags_lbl.pack(side="top", fill="x")

        overall_frame = ttk.LabelFrame(root, text="Overall", padding=6); overall_frame.pack(fill="x", padx=8, pady=6)
        modes_frame   = ttk.LabelFrame(root, text="Modes", padding=6); modes_frame.pack(fill="x", padx=8, pady=6)
        sweeps_frame  = ttk.LabelFrame(root, text="Sweeps & Distances", padding=6); sweeps_frame.pack(fill="both", expand=True, padx=8, pady=6)
        workers_frame = ttk.LabelFrame(root, text="Workers (optional)", padding=6); workers_frame.pack(fill="x", padx=8, pady=6)

        self.frames = {
            "overall": overall_frame,
            "mode": modes_frame,
            "sweep": sweeps_frame,
            "dist": sweeps_frame,   # share container
            "worker": workers_frame,
        }

        def pump():
            # Process a bounded number of events per tick to stay responsive
            processed = 0
            max_per_tick = 250
            try:
                while processed < max_per_tick:
                    evt = self.events.get_nowait()
                    if evt["type"] == "stop":
                        root.quit()
                        return
                    self._handle_event(evt)
                    processed += 1
            except queue.Empty:
                pass
            self._refresh_etas()
            root.after(200, pump)

        root.after(100, pump)
        try:
            root.mainloop()
        except Exception as e:
            # GUI failure is isolated from the simulation, including after sleep/wake cycles.
            print(f"⚠️  GUI crashed: {e}. Simulation continues in background.")
            pass

    def _on_stop_clicked(self) -> None:
        """Handle stop button click - trigger graceful shutdown."""
        if self.stop_pressed:
            return  # Prevent double-clicks
        
        self.stop_pressed = True
        
        # Disable repeat requests before cancellation crosses into the runner thread.
        if self.stop_button:
            self.stop_button.configure(text="🛑 STOPPING...", state="disabled")

        if self.status_var:
            self.status_var.set("Status: Stopping simulation...")

        if self.stop_callback:
            try:
                self.stop_callback()
            except Exception as e:
                print(f"⚠️  Stop callback error: {e}")

        # Queue the visual transition so Tk mutations remain on the GUI thread.
        self.post({"type": "user_stop"})

    def _meta_summary(self) -> str:
        parts = []
        m = self.session_meta
        if m.get("modes"):
            parts.append(f"Modes: {', '.join(m['modes'])}")
        if "progress" in m:
            parts.append(f"Progress backend: {m['progress']}")
        if "resume" in m:
            parts.append("Session: RESUME" if m["resume"] else "Session: FRESH")
        if "with_ctrl" in m and m["with_ctrl"] is None:
            parts.append("CTRL: BOTH")
        elif "with_ctrl" in m:
            parts.append(f"CTRL: {'ON' if m['with_ctrl'] else 'OFF'}")
        if "isi" in m:
            parts.append(f"ISI: {'ON' if m['isi'] else 'OFF'}")
        if "flags" in m and m["flags"]:
            parts.append("Flags: " + " ".join(m["flags"]))
        return "  •  ".join(parts) if parts else "—"

    def _ensure_row(self, key: Any, total: int, label: str, kind: str | None, parent_key: Any | None = None) -> None:
        from tkinter import ttk
        if key in self.rows:
            row = self.rows[key]
            row.total = max(int(total), 0)
            row.label = label
            row.parent = parent_key
            if row.widget:
                _, lbl, bar, _ = row.widget
                # Widgets may disappear between queue dispatch and repaint.
                try:
                    if lbl.winfo_exists():
                        lbl.configure(text=self._label_with_stats(key))
                except Exception:  # Covers TclError and others
                    pass
                # Apply a changed total before computing the next visible fraction.
                try:
                    if bar.winfo_exists():
                        bar.configure(maximum=max(int(row.total), 1))
                except Exception:
                    pass
            return

        frame = self.frames.get(kind or "sweep", self.frames["sweep"])
        row_frame = ttk.Frame(frame); row_frame.pack(fill="x", pady=2)
        lbl = ttk.Label(row_frame, text=label, width=36, anchor="w"); lbl.pack(side="left")
        bar = ttk.Progressbar(row_frame, mode="determinate", length=320, maximum=max(int(total),1))
        bar.pack(side="left", padx=8)
        eta_lbl = ttk.Label(row_frame, text="elapsed: —  •  eta: —"); eta_lbl.pack(side="left")
        self.rows[key] = _GuiRow(total=total, label=label, parent=parent_key,
                                widget=(row_frame, lbl, bar, eta_lbl))

    def _label_with_stats(self, key: Any) -> str:
        row = self.rows[key]
        done = row.completed
        total = max(row.total, 0)
        pct = (100.0*done/total) if total else 0.0
        return f"{row.label}  [{done}/{total} • {pct:4.1f}%]"

    def _handle_event(self, evt: Dict[str, Any]) -> None:
        t = evt.get("type")
        
        if t == "user_stop":
            # The runner owns cancellation and cleanup; this event changes display state only.
            if self.status_var:
                self.status_var.set("Status: Shutdown requested...")
            return
            
        if t == "set_status":
            mode = evt.get("mode"); sweep = evt.get("sweep")
            txt = "Status: "
            if mode:  txt += f"{mode} "
            if sweep: txt += f"— {sweep}"
            if self.status_var:
                self.status_var.set(txt.strip())
            return

        if t == "create_task":
            key   = evt["key"]
            total = int(evt.get("total", 0))
            label = evt.get("label", str(key))
            kind  = evt.get("kind")   # "overall" | "mode" | "sweep" | "dist"
            parent_key = evt.get("parent", None)
            self._ensure_row(key, total, label, kind, parent_key)
            return

        if t == "update_task":
            key = evt["key"]
            inc = int(evt.get("inc", 1))
            label = evt.get("label")
            if key not in self.rows:
                # Update events can precede creation after cross-thread queueing.
                self._ensure_row(key, max(inc,1), label or str(key), None, None)
            row = self.rows[key]
            # Clamp to total (prevents >100%)
            row.completed = max(0, min(row.completed + inc, row.total))
            if label: row.label = label
            if row.widget:
                _, lbl, bar, eta_lbl = row.widget
                # Widgets may disappear between queue dispatch and repaint.
                try:
                    if lbl.winfo_exists():
                        lbl.configure(text=self._label_with_stats(key))
                except Exception:  # Covers TclError and others
                    pass
                try:
                    if bar.winfo_exists():
                        bar.configure(value=row.completed, maximum=max(int(row.total),1))
                except Exception:
                    pass
            # Parent counters aggregate completed child work.
            self._bump_parent(row.parent, inc)
            return

        if t == "close_task":
            key = evt["key"]
            if key in self.rows and self.rows[key].widget:
                frame, *_ = self.rows[key].widget
                try: frame.destroy()
                except Exception: pass
                del self.rows[key]
            return

        if t == "worker_update":
            wid = int(evt.get("worker_id", -1))
            label = evt.get("label", "")
            # De-duplicate to avoid unnecessary redraws
            if self._last_worker_labels.get(wid) != label:
                self.workers[wid] = label
                self._last_worker_labels[wid] = label
                self._refresh_workers()
            return

    def _bump_parent(self, parent_key: Any | None, inc: int) -> None:
        if parent_key is None: 
            return
        if parent_key not in self.rows:
            return
        prow = self.rows[parent_key]
        prow.completed = max(0, min(prow.completed + inc, prow.total))
        if prow.widget:
            _, lbl, bar, eta_lbl = prow.widget
            # Widgets may disappear between queue dispatch and repaint.
            try:
                if lbl.winfo_exists():
                    lbl.configure(text=self._label_with_stats(parent_key))
            except Exception:  # Covers TclError and others
                pass
            try:
                if bar.winfo_exists():
                    bar.configure(value=prow.completed, maximum=max(int(prow.total),1))
            except Exception:
                pass
        # Recurse upward if there is a grandparent
        self._bump_parent(prow.parent, inc)

    def _refresh_workers(self) -> None:
        import tkinter as tk
        from tkinter import ttk
        frame = self.frames["worker"]
        for child in list(frame.winfo_children()):
            child.destroy()
        if not self.workers:
            ttk.Label(frame, text="(not used)").pack(anchor="w")
            return
        grid = ttk.Frame(frame); grid.pack(fill="x")
        for wid in sorted(self.workers):
            row = ttk.Frame(grid); row.pack(fill="x")
            ttk.Label(row, text=f"Worker {wid:02d}:", width=12).pack(side="left")
            ttk.Label(row, text=self.workers[wid], width=64, anchor="w").pack(side="left")

    def _refresh_etas(self) -> None:
        # Rate smoothing prevents ETA jumps during uneven simulation batches.
        for key, row in list(self.rows.items()):
            if not row.widget: continue
            elapsed = _now() - row.start
            rem = "—"
            if row.total > 0 and row.completed > 0:
                current_rate = row.completed / max(elapsed, 1e-6)
                
                if row._smoothed_rate is None:
                    row._smoothed_rate = current_rate
                else:
                    row._smoothed_rate = 0.3 * current_rate + 0.7 * row._smoothed_rate
                
                remaining = (row.total - row.completed) / max(row._smoothed_rate, 1e-9)
                rem = _fmt_hms(remaining)
            
            lbl_txt = self._label_with_stats(key)
            frame, lbl, bar, eta_lbl = row.widget
            
            # Repaint can race widget teardown after sleep/wake cycles.
            try:
                if lbl.winfo_exists():
                    lbl.configure(text=lbl_txt)
            except Exception:  # Covers TclError and others
                pass
            
            try:
                if eta_lbl.winfo_exists():
                    eta_lbl.configure(text=f"elapsed: {_fmt_hms(elapsed)}  •  eta: {rem}")
            except Exception:
                pass

# Public backend facade

class ProgressManager:
    """Coordinate task updates across the selected UI and diagnostic recorders."""
    def __init__(self, mode: str = "tqdm", gui_session_meta: Optional[Dict[str, Any]] = None):
        self.mode = (mode or "tqdm").lower()
        self._backend = None
        self._gui: Optional[_GuiBackend] = None
        progress_path = os.environ.get("MCVD_PROGRESS_PATH")
        self._recorder: Optional[_ProgressEventRecorder] = (
            _ProgressEventRecorder(progress_path, gui_session_meta or {}) if progress_path else None
        )
        self._tqdm = None
        self._rich = None
        self._rich_tasks: Dict[Any, Any] = {}   # key -> task_id
        self._tqdm_bars: Dict[Any, Any] = {}    # key -> tqdm bar

        if self.mode == "gui":
            try:
                # Import lazily so headless environments can fall back without startup failure.
                import tkinter as tk  # noqa: F401
                import platform
                if platform.system() == "Darwin" and threading.current_thread() is not threading.main_thread():
                    # Tk on macOS must run on the main thread; fall back gracefully
                    print("⚠️  GUI not supported on macOS (must run in main thread). Falling back to 'rich'.")
                    print("    → This is expected behavior on macOS when running in background threads.")
                    self.mode = "rich"
                else:
                    self._gui = _GuiBackend(gui_session_meta or {})
                    self._gui.start()
            except Exception as e:
                # A missing GUI backend must not abort the underlying analysis run.
                print(f"⚠️  GUI unavailable ({e}); falling back to 'rich' progress.")
                self.mode = "rich"
        elif self.mode == "rich":
            try:
                from rich.progress import Progress, BarColumn, TimeElapsedColumn, TimeRemainingColumn, TextColumn
                self._rich = Progress(
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(),
                    "[progress.percentage]{task.percentage:>3.0f}%",
                    "•", TimeElapsedColumn(), "•", TimeRemainingColumn()
                )
                self._rich.start()
            except Exception:
                self.mode = "tqdm"
        if self.mode == "tqdm":
            try:
                import tqdm  # noqa
                self._tqdm = __import__("tqdm").tqdm
            except Exception:
                self.mode = "none"

    def set_stop_callback(self, callback: Callable[[], None]) -> None:
        """Set callback to be called when GUI stop button is pressed."""
        if self._gui is not None:
            self._gui.set_stop_callback(callback)

    # --- session header ticker ---
    def set_status(self, mode: Optional[str] = None, sweep: Optional[str] = None) -> None:
        if self._recorder is not None:
            self._recorder.set_status(mode=mode, sweep=sweep)
        for transcript in get_active_recorders():
            transcript.set_status(mode=mode, sweep=sweep)
        if self._gui is not None:
            self._gui.post({"type": "set_status", "mode": mode, "sweep": sweep})

    # --- tasks ---
    def task(
        self,
        total: int,
        description: str,
        parent: Any = None,
        key: Any = None,
        kind: Optional[str] = None,
        *,
        stage_id: int | None = None,
        stage_ids: Any = None,
    ):
        key = key if key is not None else (description, id(self))
        total = int(total) if total is not None else 0
        stage_payload = stage_metadata_payload(stage_id=stage_id, stage_ids=stage_ids)
        if self._recorder is not None:
            self._recorder.create_task(key, total, description, kind, parent, **stage_payload)
        for transcript in get_active_recorders():
            transcript.create_task(key, total, description, kind, parent, **stage_payload)

        if self._gui is not None:
            self._gui.post({"type":"create_task","key":key,"total":total,
                            "label":description,"kind":kind,"parent":parent})
            # The proxy preserves the backend-neutral task interface.
            mgr = self
            class _GuiProxy:
                def __init__(self):
                    self._completed = 0
                def update(self, n: int = 1, description: Optional[str] = None):
                    self._completed += n
                    if mgr._recorder is not None:
                        mgr._recorder.update_task(key, n, description, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.update_task(key, n, description, **stage_payload)
                    if mgr._gui is not None:
                        mgr._gui.post({"type":"update_task","key":key,"inc":n,"label":description})
                def set_description(self, text: str):
                    if mgr._recorder is not None:
                        mgr._recorder.update_task(key, 0, text, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.update_task(key, 0, text, **stage_payload)
                    if mgr._gui is not None:
                        mgr._gui.post({"type":"update_task","key":key,"inc":0,"label":text})
                def close(self):
                    if mgr._recorder is not None:
                        mgr._recorder.close_task(key, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.close_task(key, **stage_payload)
                    if mgr._gui is not None:
                        mgr._gui.post({"type":"close_task","key":key})
                @property
                def completed(self) -> int:
                    return self._completed
            return _GuiProxy()

        if self._rich:
            task_id = self._rich.add_task(description, total=total)
            progress = self._rich
            mgr = self
            class _RichProxy:
                def __init__(self):
                    self._completed = 0
                def update(self, n: int = 1, description: Optional[str] = None):
                    self._completed += n
                    if mgr._recorder is not None:
                        mgr._recorder.update_task(key, n, description, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.update_task(key, n, description, **stage_payload)
                    progress.update(task_id, advance=n)
                    if description:
                        progress.update(task_id, description=description)
                def set_description(self, text: str):
                    if mgr._recorder is not None:
                        mgr._recorder.update_task(key, 0, text, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.update_task(key, 0, text, **stage_payload)
                    progress.update(task_id, description=text)
                def close(self):
                    if mgr._recorder is not None:
                        mgr._recorder.close_task(key, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.close_task(key, **stage_payload)
                    progress.remove_task(task_id)
                @property
                def completed(self) -> int:
                    return self._completed

            # Retain the backend task ID so later total updates address the same Rich task.
            self._rich_tasks[key] = task_id
            return _RichProxy()

        if self._tqdm:
            bar = self._tqdm(total=total, desc=description, leave=True)
            mgr = self
            class _TqdmProxy:
                def __init__(self):
                    self._completed = 0
                def update(self, n: int = 1, description: Optional[str] = None):
                    self._completed += n
                    if mgr._recorder is not None:
                        mgr._recorder.update_task(key, n, description, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.update_task(key, n, description, **stage_payload)
                    bar.update(n)
                    if description:
                        bar.set_description(description)
                def set_description(self, text: str):
                    if mgr._recorder is not None:
                        mgr._recorder.update_task(key, 0, text, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.update_task(key, 0, text, **stage_payload)
                    bar.set_description(text)
                def close(self):
                    if mgr._recorder is not None:
                        mgr._recorder.close_task(key, **stage_payload)
                    for transcript in get_active_recorders():
                        transcript.close_task(key, **stage_payload)
                    bar.close()
                    if key in mgr._tqdm_bars:
                        del mgr._tqdm_bars[key]
                @property
                def completed(self) -> int:
                    return self._completed

            self._tqdm_bars[key] = bar
            return _TqdmProxy()

        mgr = self
        class _EventProxy:
            def __init__(self):
                self._completed = 0
            def update(self, n: int = 1, description: Optional[str] = None):
                self._completed += n
                if mgr._recorder is not None:
                    mgr._recorder.update_task(key, n, description, **stage_payload)
                for transcript in get_active_recorders():
                    transcript.update_task(key, n, description, **stage_payload)
            def set_description(self, text: str):
                if mgr._recorder is not None:
                    mgr._recorder.update_task(key, 0, text, **stage_payload)
                for transcript in get_active_recorders():
                    transcript.update_task(key, 0, text, **stage_payload)
            def close(self):
                if mgr._recorder is not None:
                    mgr._recorder.close_task(key, **stage_payload)
                for transcript in get_active_recorders():
                    transcript.close_task(key, **stage_payload)
            @property
            def completed(self) -> int:
                return self._completed

        return _EventProxy()

    # --- worker pane ---
    def worker_update(
        self,
        worker_id: int,
        label: str,
        worker_key: Any = None,
        worker_display: Optional[str] = None,
    ) -> None:
        if self._recorder is not None:
            self._recorder.worker_update(
                worker_id,
                label,
                worker_key=worker_key,
                worker_display=worker_display,
            )
        for transcript in get_active_recorders():
            transcript.worker_update(
                worker_id,
                label,
                worker_key=worker_key,
                worker_display=worker_display,
            )
        if self._gui is not None:
            self._gui.post({"type":"worker_update","worker_id":worker_id,"label":label})

    def record_completion_summary(self, summary: Dict[str, Any]) -> None:
        if self._recorder is not None:
            self._recorder.record_completion_summary(summary)

    def worker_task(self, worker_id: int, total: int, label: str = "", parent: Any = None):
        """Create a worker progress bar like any task."""
        key = ("worker", worker_id)
        description = label or f"Worker {worker_id:02d}"
        return self.task(total=total, description=description, key=key, kind="worker", parent=parent)

    def update_total(
        self,
        key: Any,
        total: int,
        label: Optional[str] = None,
        kind: Optional[str] = None,
        parent: Any = None,
        *,
        stage_id: int | None = None,
        stage_ids: Any = None,
    ) -> None:
        """
        Update the total for an existing task or create a new task with the specified total.
        This is a public API for updating task parameters without accessing private attributes.
        """
        stage_payload = stage_metadata_payload(stage_id=stage_id, stage_ids=stage_ids)
        if self._gui is not None:
            if self._recorder is not None:
                self._recorder.create_task(key, int(total), label or "", kind, parent, **stage_payload)
            for transcript in get_active_recorders():
                transcript.create_task(key, int(total), label or "", kind, parent, **stage_payload)
            self._gui.post({"type":"create_task","key":key,"total":int(total),
                            "label":label or "", "kind":kind, "parent":parent})
        elif self._rich and key in self._rich_tasks:
            try:
                if self._recorder is not None:
                    self._recorder.create_task(key, int(total), label or "", kind, parent, **stage_payload)
                for transcript in get_active_recorders():
                    transcript.create_task(key, int(total), label or "", kind, parent, **stage_payload)
                self._rich.update(self._rich_tasks[key], total=int(total))
                if label:
                    self._rich.update(self._rich_tasks[key], description=label)
            except Exception:
                pass
        elif self._tqdm and key in self._tqdm_bars:
            try:
                if self._recorder is not None:
                    self._recorder.create_task(key, int(total), label or "", kind, parent, **stage_payload)
                for transcript in get_active_recorders():
                    transcript.create_task(key, int(total), label or "", kind, parent, **stage_payload)
                bar = self._tqdm_bars[key]
                bar.total = int(total)
                if label:
                    bar.set_description(label)
                bar.refresh()
            except Exception:
                pass
        elif self._recorder is not None:
            self._recorder.create_task(key, int(total), label or "", kind, parent, **stage_payload)
            for transcript in get_active_recorders():
                transcript.create_task(key, int(total), label or "", kind, parent, **stage_payload)
        else:
            for transcript in get_active_recorders():
                transcript.create_task(key, int(total), label or "", kind, parent, **stage_payload)

    def stop(self) -> None:
        try:
            if self._gui:
                self._gui.stop()
        except Exception as e:
            # The GUI may already be unavailable; recorder shutdown must still complete.
            print(f"⚠️  GUI stop warning: {e}")
        finally:
            try:
                if self._rich:
                    self._rich.stop()
            except Exception:
                pass
            try:
                if self._recorder is not None:
                    self._recorder.stop()
            except Exception:
                pass
