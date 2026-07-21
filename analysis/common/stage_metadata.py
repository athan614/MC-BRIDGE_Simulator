"""Normalize and propagate stage identity across threads and child processes.

Context-local state serves in-process tasks, while the environment variable carries
the same identity into subprocesses. New orchestration layers should use this API
rather than inferring stage ownership from filenames or log text.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import threading
from typing import Any, Iterator

STAGE_IDS_ENV = "MCVD_STAGE_IDS"

_CURRENT_STAGE_IDS: ContextVar[tuple[int, ...]] = ContextVar("mcvd_current_stage_ids", default=())
_STAGE_ENV_LOCK = threading.RLock()


def _append_stage_id(values: list[int], value: Any) -> None:
    if value is None or isinstance(value, bool):
        return
    try:
        stage_id = int(value)
    except (TypeError, ValueError):
        return
    if stage_id > 0:
        values.append(stage_id)


def _extend_stage_ids(values: list[int], value: Any) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        _extend_stage_ids_from_text(values, value)
        return
    if isinstance(value, dict):
        _extend_stage_ids(values, value.get("stage_ids"))
        _extend_stage_ids(values, value.get("stage_id"))
        return
    try:
        iterator = iter(value)
    except TypeError:
        _append_stage_id(values, value)
        return
    for item in iterator:
        _extend_stage_ids(values, item)


def _extend_stage_ids_from_text(values: list[int], raw: str) -> None:
    text = raw.strip()
    if not text:
        return
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            _extend_stage_ids(values, parsed)
            return
        text = text[1:-1]
    for token in text.split(","):
        _append_stage_id(values, token.strip())


def normalize_stage_ids(
    stage_id: int | None = None,
    stage_ids: Any = None,
) -> tuple[int, ...]:
    """Return sorted, unique positive stage identifiers from flexible inputs."""
    values: list[int] = []
    if stage_ids is not None:
        _extend_stage_ids(values, stage_ids)
    _append_stage_id(values, stage_id)
    return tuple(sorted(set(values)))


def _parse_stage_ids_env(raw: str | None) -> tuple[int, ...]:
    if raw is None:
        return ()
    return normalize_stage_ids(stage_ids=raw)


def current_stage_ids() -> tuple[int, ...]:
    """Return context-local stage identifiers, falling back to child-process metadata."""
    scoped = _CURRENT_STAGE_IDS.get()
    if scoped:
        return scoped
    return _parse_stage_ids_env(os.environ.get(STAGE_IDS_ENV))


def stage_metadata_payload(
    stage_id: int | None = None,
    stage_ids: Any = None,
) -> dict[str, object]:
    """Build the canonical stage fields used in events and artefact sidecars."""
    resolved = normalize_stage_ids(stage_id=stage_id, stage_ids=stage_ids) or current_stage_ids()
    if not resolved:
        return {}
    payload: dict[str, object] = {"stage_ids": list(resolved)}
    if len(resolved) == 1:
        payload["stage_id"] = resolved[0]
    return payload


@contextmanager
def scoped_stage_ids(
    stage_id: int | None = None,
    stage_ids: Any = None,
) -> Iterator[tuple[int, ...]]:
    """Temporarily publish stage identity to both local and subprocess contexts."""
    with _STAGE_ENV_LOCK:
        resolved = normalize_stage_ids(stage_id=stage_id, stage_ids=stage_ids)
        token = _CURRENT_STAGE_IDS.set(resolved)
        previous_present = STAGE_IDS_ENV in os.environ
        previous_env = os.environ.get(STAGE_IDS_ENV)
        if resolved:
            os.environ[STAGE_IDS_ENV] = ",".join(str(value) for value in resolved)
        else:
            os.environ.pop(STAGE_IDS_ENV, None)
        try:
            yield resolved
        finally:
            _CURRENT_STAGE_IDS.reset(token)
            if previous_present:
                os.environ[STAGE_IDS_ENV] = previous_env or ""
            else:
                os.environ.pop(STAGE_IDS_ENV, None)
