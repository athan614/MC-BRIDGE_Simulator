"""Resolve receiver operating modes at the configuration boundary.

Centralizing these rules prevents the stochastic, deterministic, and analytical
receiver paths from interpreting the same OECT setting differently.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

OECT_ZERO_CURRENT_MODE = "zero_current_ablation"
OECT_FLOOR_CURRENT_MODE = "numerical_floor_override"
OECT_CURRENT_FLOOR_A = 1e-6
OECT_ZERO_CURRENT_MODE_ALIASES = frozenset(
    {
        OECT_ZERO_CURRENT_MODE,
        "zero_current",
        "zero-current",
        "zero",
        "device_off",
        "device-off",
        "off",
        "ablation",
        "noise_ablation",
        "noise-ablation",
    }
)
OECT_FLOOR_CURRENT_MODE_ALIASES = frozenset(
    {
        OECT_FLOOR_CURRENT_MODE,
        "numerical_floor",
        "numerical-floor",
        "floor",
        "floor_override",
        "floor-override",
        "near_zero_floor",
        "near-zero-floor",
    }
)


@dataclass(frozen=True)
class ResolvedOECTCurrent:
    """Auditable result of resolving the DC operating current."""

    user_A: float | None
    resolved_A: float
    mode: str
    source: str
    floor_A: float
    floor_applied: bool
    V_g_bias_V: float


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "yes", "on"}:
            return True
        if token in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def deterministic_mode_enabled(cfg: Mapping[str, Any]) -> bool:
    """Read deterministic mode from the documented sim section with legacy fallback."""
    sim_cfg = cfg.get("sim")
    if isinstance(sim_cfg, Mapping) and "deterministic_mode" in sim_cfg:
        return _coerce_bool(sim_cfg.get("deterministic_mode"))
    return _coerce_bool(cfg.get("deterministic_mode", False))


def normalize_oect_current_mode(value: Any) -> str:
    """Normalize supported aliases while leaving unknown modes diagnosable."""

    token = str(value or "").strip().lower()
    if not token or token == "auto":
        return "auto"
    if token in OECT_ZERO_CURRENT_MODE_ALIASES:
        return OECT_ZERO_CURRENT_MODE
    if token in OECT_FLOOR_CURRENT_MODE_ALIASES:
        return OECT_FLOOR_CURRENT_MODE
    return token


def _finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return number


def _explicit_config_value(mapping: Mapping[str, Any], key: str) -> tuple[bool, Any]:
    if key not in mapping:
        return False, None
    value = mapping.get(key)
    if value is None:
        return False, None
    if isinstance(value, str) and not value.strip():
        return False, None
    return True, value


def resolve_oect_dc_current(
    oect_cfg: Mapping[str, Any] | None,
    *,
    gm_S: float | None = None,
    default_v_g_bias_V: float = -0.2,
    default_floor_A: float = OECT_CURRENT_FLOOR_A,
) -> ResolvedOECTCurrent:
    """Resolve the OECT DC current without silently converting explicit zero.

    Missing ``I_dc_A`` keeps the historical bias-derived fallback. An explicit
    zero, however, must declare whether the run is a zero-current ablation or a
    numerical floor override.
    """

    oect = oect_cfg if isinstance(oect_cfg, Mapping) else {}
    gm = _finite_float(gm_S if gm_S is not None else oect.get("gm_S", 0.005), "oect.gm_S")
    V_g_bias = _finite_float(oect.get("V_g_bias_V", default_v_g_bias_V), "oect.V_g_bias_V")
    floor_A = _positive_float(oect.get("I_dc_floor_A", default_floor_A), "oect.I_dc_floor_A")
    mode = normalize_oect_current_mode(oect.get("current_mode", oect.get("I_dc_mode", "auto")))

    explicit, raw_current = _explicit_config_value(oect, "I_dc_A")
    user_current: float | None = None
    if explicit:
        user_current = _finite_float(raw_current, "oect.I_dc_A")
        if user_current < 0.0:
            raise ValueError("oect.I_dc_A must be non-negative.")
        if user_current > 0.0:
            return ResolvedOECTCurrent(
                user_A=user_current,
                resolved_A=user_current,
                mode="explicit_positive",
                source="explicit",
                floor_A=floor_A,
                floor_applied=False,
                V_g_bias_V=V_g_bias,
            )
        source = "explicit_zero"
    else:
        derived = gm * abs(V_g_bias)
        if not math.isfinite(derived) or derived < 0.0:
            raise ValueError("Derived OECT DC current must be finite and non-negative.")
        if derived > 0.0:
            return ResolvedOECTCurrent(
                user_A=None,
                resolved_A=derived,
                mode="derived_from_bias",
                source="derived_from_bias",
                floor_A=floor_A,
                floor_applied=False,
                V_g_bias_V=V_g_bias,
            )
        source = "derived_zero"

    if mode == OECT_ZERO_CURRENT_MODE:
        return ResolvedOECTCurrent(
            user_A=user_current,
            resolved_A=0.0,
            mode=OECT_ZERO_CURRENT_MODE,
            source=source,
            floor_A=floor_A,
            floor_applied=False,
            V_g_bias_V=V_g_bias,
        )
    if mode == OECT_FLOOR_CURRENT_MODE:
        return ResolvedOECTCurrent(
            user_A=user_current,
            resolved_A=floor_A,
            mode=OECT_FLOOR_CURRENT_MODE,
            source=source,
            floor_A=floor_A,
            floor_applied=True,
            V_g_bias_V=V_g_bias,
        )

    raise ValueError(
        "oect.I_dc_A resolves to zero. Choose oect.current_mode="
        f"{OECT_ZERO_CURRENT_MODE!r} for a zero-current ablation or "
        f"{OECT_FLOOR_CURRENT_MODE!r} to apply oect.I_dc_floor_A."
    )
