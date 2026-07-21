"""Resolve the root for dashboard-owned persistent state.

All state consumers use these helpers so tests and deployments can relocate
dashboard metadata without moving scientific results or changing module constants.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

DASHBOARD_STATE_DIR_ENV = "MCVD_DASHBOARD_STATE_DIR"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DASHBOARD_STATE_DIR = PROJECT_ROOT / "results" / "dashboard" / "state"


def _state_dir_env(env: Mapping[str, str] | None = None) -> str:
    return str((env or os.environ).get(DASHBOARD_STATE_DIR_ENV, "")).strip()


def dashboard_state_dir_is_overridden(env: Mapping[str, str] | None = None) -> bool:
    """Return whether the caller supplied an explicit state root."""
    return bool(_state_dir_env(env))


def dashboard_state_dir(
    default: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the configured state root without creating it."""
    raw_override = _state_dir_env(env)
    if raw_override:
        candidate = Path(raw_override).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve(strict=False)
    return Path(default or DEFAULT_DASHBOARD_STATE_DIR).expanduser().resolve(strict=False)


def dashboard_state_child(
    name: str,
    default: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a child path while preserving legacy per-child defaults."""
    if dashboard_state_dir_is_overridden(env):
        return dashboard_state_dir(env=env) / name
    if default is not None:
        return Path(default).expanduser().resolve(strict=False)
    return dashboard_state_dir(env=env) / name
