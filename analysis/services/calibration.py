"""Apply calibrated detector thresholds through a stable service boundary.

Threshold payloads also carry diagnostics and provenance. Only runtime detector
keys cross into simulation configuration, allowing calibration internals to evolve
without coupling every stage to the cache schema.
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional

import numpy as np

from analysis.services.lod_qualification import derive_disjoint_holdout_seeds

logger = logging.getLogger(__name__)

# Fixed base of the calibration seed derivation ("CAL"), shared by all callers
# so that equal evaluation seed sets give equal calibration seeds.
CALIBRATION_SEED_BASE = 0x43414C
# Part of the result identities of callers that use disjoint_calibration_seeds,
# so that results fitted on overlapping seed IDs are not reused. Version 2:
# the LoD searches also calibrate on IDs disjoint from their evaluation seeds.
CALIBRATION_SEED_SCHEME = "disjoint_v2"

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


def disjoint_calibration_seeds(evaluation_seeds: Iterable[Any], count: int) -> List[int]:
    """Return ``count`` calibration seed IDs that share no ID with the evaluation seeds.

    The engine derives every random stream of a run from its seed ID, so a
    calibration record and an evaluation record with the same ID share their
    noise. The IDs follow the same deterministic derivation as the held-out
    LoD path and do not depend on the order of ``evaluation_seeds``.
    """
    evaluation = sorted({int(seed) for seed in evaluation_seeds})
    seeds = [
        int(seed)
        for seed in derive_disjoint_holdout_seeds(
            base_seed=CALIBRATION_SEED_BASE,
            search_seed_ids=evaluation,
            count=count,
        )
    ]
    overlap = set(seeds).intersection(evaluation)
    if overlap:
        raise ValueError(f"calibration and evaluation seed IDs overlap: {sorted(overlap)}")
    return seeds


def calibration_seeds_for_evaluation(evaluation_seeds: Iterable[Any], count: int) -> List[int]:
    """Return ``count`` calibration seed IDs for records evaluated on ``evaluation_seeds``.

    The IDs 0 .. count-1 are kept when no evaluation seed uses one of them;
    otherwise the IDs come from disjoint_calibration_seeds. The result never
    shares an ID with the evaluation seeds.
    """
    evaluation = {int(seed) for seed in evaluation_seeds}
    seeds = list(range(int(count)))
    if evaluation.intersection(seeds):
        seeds = disjoint_calibration_seeds(evaluation, count)
    overlap = evaluation.intersection(seeds)
    if overlap:
        raise ValueError(f"calibration and evaluation seed IDs overlap: {sorted(overlap)}")
    return seeds


def calibration_point(cfg: Any) -> str:
    """Describe the operating point of a configuration for messages."""
    pipeline = cfg.get("pipeline") if isinstance(cfg, Mapping) else None
    if not isinstance(pipeline, Mapping):
        return "unknown point"
    fields = (
        ("modulation", "modulation"),
        ("Nm", "Nm_per_symbol"),
        ("distance_um", "distance_um"),
        ("symbol_period_s", "symbol_period_s"),
    )
    parts = [f"{label}={pipeline[key]}" for label, key in fields if pipeline.get(key) is not None]
    return ", ".join(parts) if parts else "unknown point"


def warn_calibration_failure(where: str, cfg: Any, exc: BaseException) -> None:
    """Log a calibration error that the caller handles and continues after."""
    logger.warning(
        "%s: calibration failed at %s: %s: %s",
        where,
        calibration_point(cfg),
        type(exc).__name__,
        exc,
    )


@contextmanager
def reporting_calibration_failure(where: str, cfg: Any) -> Iterator[None]:
    """Log a calibration error with its operating point, then re-raise it."""
    try:
        yield
    except Exception as exc:
        warn_calibration_failure(where, cfg, exc)
        raise
