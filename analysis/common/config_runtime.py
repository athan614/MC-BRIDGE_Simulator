"""Resolve and load simulator configuration at process boundaries.

Path resolution is separate from validation and preprocessing so runners, tests,
and future front-ends can share the same configuration contract.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, TypeVar

import yaml

CONFIG_ENV_VAR = "MCVD_CONFIG_PATH"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

_T = TypeVar("_T")


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    """Resolve explicit, environment, and default paths in that priority order."""
    candidate = config_path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH
    path = Path(candidate).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def load_raw_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration without applying simulator preprocessing."""
    path = resolve_config_path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return payload


def load_processed_config(
    preprocess: Callable[[dict[str, Any]], _T],
    config_path: str | Path | None = None,
) -> _T:
    """Load YAML configuration and pass it through a preprocessing function."""
    return preprocess(load_raw_config(config_path))
