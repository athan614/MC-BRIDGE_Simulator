"""Configure Unicode-safe tee logging and structured run transcripts.

The tee preserves console behavior while mirroring complete lines to a log and
active transcript recorders. Context-local prefixes keep concurrent stage output
attributable without requiring each caller to rewrite its messages.
"""

from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from datetime import datetime
import sys, os, io, threading
from typing import Any, Iterator, Optional

from analysis.common.run_transcript import (
    close_active_recorder,
    get_active_recorders,
    start_recorder,
)

_UNICODE_OUTPUT_CONFIGURED = False
_LOG_LINE_PREFIX: ContextVar[str] = ContextVar("mcvd_log_line_prefix", default="")
_TEE_EMIT_LOCK = threading.RLock()


def utf8_child_env(base: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Return a child-process environment that is safe for redirected Unicode logs."""
    env = dict(os.environ if base is None else base)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def configure_unicode_output(encoding: str = "utf-8") -> None:
    """Use UTF-8 for CLI stdout/stderr so redirected Windows logs can carry Unicode safely."""
    global _UNICODE_OUTPUT_CONFIGURED
    if _UNICODE_OUTPUT_CONFIGURED:
        return

    os.environ.setdefault("PYTHONIOENCODING", encoding)
    for name in ("stdout", "stderr", "__stdout__", "__stderr__"):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding=encoding, errors="replace")
        except (AttributeError, OSError, ValueError):
            continue
    _UNICODE_OUTPUT_CONFIGURED = True

class _Tee(io.TextIOBase):
    """Line-aware stream proxy shared by stdout and stderr."""
    def __init__(self, stream: Any, f: Any, stream_name: str):  # Accept Any to handle sys.stdout/stderr
        self.stream, self.f = stream, f
        self.stream_name = stream_name
        self._pending_rendered: ContextVar[str] = ContextVar(f"mcvd_tee_pending_{id(self)}", default="")
        self._at_line_start: ContextVar[bool] = ContextVar(f"mcvd_tee_line_start_{id(self)}", default=True)

    def write(self, s: str) -> int:
        if not s:
            return 0
        rendered, at_line_start = _apply_line_prefix(
            s,
            _current_line_prefix(),
            self._at_line_start.get(True),
        )
        recorders = get_active_recorders()
        for recorder in recorders:
            recorder.record_stream_chunk(self.stream_name, rendered)
        pending = self._pending_rendered.get("") + rendered
        complete, remainder = _split_complete_output(pending)
        self._pending_rendered.set(remainder)
        self._at_line_start.set(at_line_start)
        if complete:
            for recorder in recorders:
                recorder.record_transcript_fragment(self.stream_name, complete)
            self._emit(complete)
        return len(s)

    def _emit(self, rendered: str) -> None:
        if not rendered:
            return
        with _TEE_EMIT_LOCK:
            try:
                self.stream.write(rendered)
            except UnicodeEncodeError:
                target_encoding = getattr(self.stream, "encoding", None) or "utf-8"
                safe = rendered.encode(target_encoding, errors="replace").decode(target_encoding, errors="replace")
                self.stream.write(safe)
            self.stream.flush()
            self.f.write(rendered)
            self.f.flush()

    def flush(self) -> None:
        pending = self._pending_rendered.get("")
        if pending:
            for recorder in get_active_recorders():
                recorder.record_transcript_fragment(self.stream_name, pending, flush=True)
            self._emit(pending)
            self._pending_rendered.set("")
            self._at_line_start.set(False)
        with _TEE_EMIT_LOCK:
            self.stream.flush()
            self.f.flush()

# A process owns one tee file; reconfiguration replaces it instead of nesting wrappers.
_ACTIVE_LOG_FILE: Optional[io.TextIOBase] = None
_ACTIVE_LOG_PATH: Optional[Path] = None


def _current_line_prefix() -> str:
    scoped = _LOG_LINE_PREFIX.get("")
    if scoped:
        return scoped
    return str(os.environ.get("MCVD_LOG_LINE_PREFIX", "") or "")


def _apply_line_prefix(text: str, prefix: str, at_line_start: bool) -> tuple[str, bool]:
    if not text:
        return text, at_line_start
    if not prefix:
        return text, text.endswith(("\n", "\r"))

    parts: list[str] = []
    for char in text:
        if at_line_start and char not in ("\n", "\r"):
            parts.append(prefix)
            at_line_start = False
        parts.append(char)
        if char in ("\n", "\r"):
            at_line_start = True
    return "".join(parts), at_line_start


def _split_complete_output(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    last_break = max(text.rfind("\n"), text.rfind("\r"))
    if last_break < 0:
        return "", text
    return text[: last_break + 1], text[last_break + 1 :]


@contextmanager
def scoped_log_prefix(prefix: str | None) -> Iterator[None]:
    """Apply a line prefix within the current execution context."""
    token = _LOG_LINE_PREFIX.set(prefix or "")
    try:
        yield
    finally:
        _LOG_LINE_PREFIX.reset(token)


def _unwrap_stream(stream: Any) -> Any:
    """Return the deepest non-tee stream to avoid recursive wrapping."""
    seen = set()
    cur = stream
    while isinstance(cur, _Tee) and getattr(cur, "stream", None) not in seen:
        seen.add(cur)
        cur = cur.stream
    return cur


def tee_logging_active() -> bool:
    """Return True when stdout/stderr are already wrapped by the tee helper."""
    return isinstance(sys.stdout, _Tee) or isinstance(sys.stderr, _Tee)


def setup_tee_logging(
    log_dir: Path,
    prefix: str = "run",
    fsync: bool = False,
    *,
    transcript_dir: Path | None = None,
    enable_transcript: bool = True,
    transcript_role: str = "run",
    transcript_metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Mirror stdout/stderr to a timestamped log and optional transcript bundle."""
    configure_unicode_output()
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = log_dir / f"{prefix}_{ts}.log"
    # Reconfiguration is common in tests and nested runners, so release old handles first.
    global _ACTIVE_LOG_FILE, _ACTIVE_LOG_PATH
    try:
        if _ACTIVE_LOG_FILE and not _ACTIVE_LOG_FILE.closed:
            _ACTIVE_LOG_FILE.close()
    except Exception:
        pass
    close_active_recorder()

    f = open(path, "a", encoding="utf-8", buffering=1)  # line-buffered
    recorder = start_recorder(
        path,
        transcript_dir=transcript_dir,
        role=transcript_role,
        metadata=transcript_metadata,
        enabled=enable_transcript,
    )

    # Preserve the original console stream; recursive tee chains duplicate output and recorder events.
    base_stdout = _unwrap_stream(sys.stdout)
    base_stderr = _unwrap_stream(sys.stderr)
    # Wrap with a tee so console output is mirrored to the file in real time
    sys.stdout = _Tee(base_stdout, f, "stdout")      # type: ignore[assignment,arg-type]
    sys.stderr = _Tee(base_stderr, f, "stderr")      # type: ignore[assignment,arg-type]
    _ACTIVE_LOG_FILE = f
    _ACTIVE_LOG_PATH = path
    # Optional: force OS flush on each write (slower; useful on fragile systems)
    if fsync:
        old_write = f.write
        def _write_and_fsync(s: str) -> int:
            n = old_write(s); f.flush()
            try: os.fsync(f.fileno())
            except Exception: pass
            return n
        f.write = _write_and_fsync  # type: ignore[assignment]
    print(f"[log] Streaming log to: {path}")
    if recorder is not None:
        print(f"[log] Diagnostic transcript: {recorder.paths.transcript_path}")
        print(f"[log] Raw stream capture: {recorder.paths.raw_path}")
    return path
