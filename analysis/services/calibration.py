"""Apply calibrated detector thresholds through a stable service boundary.

Threshold payloads also carry diagnostics and provenance. Only runtime detector
keys cross into simulation configuration, allowing calibration internals to evolve
without coupling every stage to the cache schema.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Optional

import numpy as np

DIAGNOSTIC_THRESHOLD_KEYS = {
    "q_values",
    "raw_stats",
    "zscore_stats",
    "whitened_stats",
    "aux_q",
    "channel_integrals",
    "_calibration_trace",
}


def should_apply_threshold_key(key: Any) -> bool:
    """Return True when a threshold entry should be copied into the runtime pipeline."""
    if not isinstance(key, str):
        return True
    if key.startswith("__"):
        return False
    return key not in DIAGNOSTIC_THRESHOLD_KEYS


def _safe_float(value: Any) -> Optional[float]:
    if isinstance(value, (float, int, np.floating, np.integer)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def apply_thresholds_into_cfg(
    cfg: Dict[str, Any],
    thresholds: Dict[str, Any],
    *,
    enforce_min_window: Callable[[Dict[str, Any], float], float],
) -> None:
    """
    Copy calibration thresholds into cfg in a routing-safe way.

    `enforce_min_window` is injected so this service can stay decoupled from the
    main backend implementation while still honoring the same window policy.
    """
    pipe = cfg.setdefault("pipeline", {})
    noise = cfg.setdefault("noise", {})
    for key, value in thresholds.items():
        if isinstance(key, str) and key.startswith("noise."):
            noise[key.split(".", 1)[1]] = value
        elif should_apply_threshold_key(key):
            pipe[key] = value

    detection = cfg.setdefault("detection", {})
    dw_used: Optional[float] = None

    meta = thresholds.get("__meta__")
    if isinstance(meta, dict):
        raw_dw = meta.get("decision_window_used", meta.get("decision_window_s"))
        dw_used = _safe_float(raw_dw)

    if dw_used is None:
        dw_used = _safe_float(thresholds.get("decision_window_used"))

    if dw_used is None or not (math.isfinite(dw_used) and dw_used > 0.0):
        ts_val = _safe_float(pipe.get("symbol_period_s"))
        if ts_val is not None and math.isfinite(ts_val) and ts_val > 0.0:
            try:
                dw_used = enforce_min_window(cfg, ts_val)
            except Exception:
                dw_used = None

    if dw_used is not None and math.isfinite(dw_used) and dw_used > 0.0:
        detection["decision_window_s"] = float(dw_used)
        pipe["time_window_s"] = max(float(pipe.get("time_window_s", 0.0)), float(dw_used))


def infer_csk_threshold_orientation(thresholds: Iterable[Any], default_qeff: float) -> bool:
    """
    Infer the monotonic orientation of CSK decision thresholds.
    Falls back to the effective charge sign when thresholds are unavailable.
    """
    sequence = []
    for value in thresholds or []:
        try:
            sequence.append(float(value))
        except (TypeError, ValueError):
            continue
    if len(sequence) >= 2:
        return bool(sequence[-1] >= sequence[0])
    return bool(default_qeff >= 0.0)
