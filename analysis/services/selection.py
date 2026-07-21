"""Normalize user selections into canonical modes, stages, and sweep grids.

CLI aliases and numeric grammar terminate here. Downstream stages receive typed,
deduplicated values and can focus on scientific execution rather than front-end
compatibility rules.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

MODE_NAME_ALIASES: Dict[str, str] = {
    "MOSK": "MoSK",
    "CSK": "CSK",
    "HYBRID": "Hybrid",
    "ALL": "ALL",
    "*": "ALL",
}

RELEASE_STAGE_ALIAS_MAP: Dict[str, int] = {
    "ser": 1,
    "ser_vs_nm": 1,
    "nm": 1,
    "lod": 2,
    "lod_vs_distance": 2,
    "distance": 2,
    "dist": 2,
    "ser_snr_vs_distance": 2,
    "device": 3,
    "device_fom": 3,
    "devicefom": 3,
    "guard": 4,
    "isi": 4,
    "guard_frontier": 4,
    "isi_tradeoff": 4,
    "sensitivity": 8,
    "sensitivity_sweeps": 8,
    "ts": 9,
    "snr_vs_ts": 9,
    "capacity": 10,
    "capacity_analysis": 10,
    "hybrid": 11,
    "hybrid_benchmarks": 11,
    "hybrid_multidim": 11,
    "hybrid_multidim_benchmarks": 11,
}

CORE_STAGE_ALIAS_MAP: Dict[str, int] = {
    key: value for key, value in RELEASE_STAGE_ALIAS_MAP.items() if value in {1, 2, 3, 4}
}

DEFAULT_MODE_DISTANCES: Dict[str, List[int]] = {
    "MoSK": [25, 30, 35, 40, 45, 60, 75, 90, 110, 130],
    "CSK": [25, 30, 35, 40, 45, 60, 75, 90, 110, 130],
    "Hybrid": [25, 30, 35, 40, 45, 60, 75, 90, 110, 130],
}

DEFAULT_NM_RANGES: Dict[str, List[int]] = {
    "MoSK": [200, 330, 530, 870, 1400, 2300, 3800, 6200, 9000, 11000],
    "Hybrid": [500, 1200, 2850, 6800, 10400, 14000, 15500, 16500, 17500, 18500],
    "CSK": [1000, 1600, 2500, 4000, 6400, 8000, 10000, 13000, 16000, 17500],
}

_DISTANCE_OVERRIDE_MODES = set(DEFAULT_MODE_DISTANCES) | {"ALL"}
_DISTANCE_OVERRIDE_MODES_UPPER = {mode.upper() for mode in _DISTANCE_OVERRIDE_MODES}


def format_cli_number(value: Any) -> str:
    """Format a numeric value for CLI round-tripping."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if num.is_integer():
        return str(int(num))
    return str(num)


def format_distance_suffix(distance_um: float) -> str:
    """Build a normalized distance suffix token such as d25um or d37p5um."""
    token = format_cli_number(distance_um).replace(".", "p")
    return f"d{token}um"


def canonical_mode_name(mode: str, aliases: Optional[Dict[str, str]] = None) -> str:
    """Normalize user-facing mode labels into canonical simulator mode names."""
    alias_map = aliases or MODE_NAME_ALIASES
    if not mode:
        return "MoSK"
    token = str(mode).strip()
    return alias_map.get(token.upper(), alias_map.get(token.lower(), alias_map.get(token, token)))


def normalize_nm_values(values: Iterable[Any]) -> List[int]:
    """Normalize an iterable of Nm values into a unique ordered positive-int list."""
    result: List[int] = []
    seen: Set[int] = set()
    for value in values:
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Nm value '{value}'") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"Nm value must be finite, got '{value}'")
        if numeric <= 0:
            raise ValueError(f"Nm value must be positive, got {value}")
        if not numeric.is_integer():
            raise ValueError(f"Nm value must be an integer, got {value}")
        nm = int(numeric)
        if nm not in seen:
            seen.add(nm)
            result.append(nm)
    if not result:
        raise ValueError("No Nm values supplied")
    return result


def parse_nm_grid_spec(spec: str) -> List[int]:
    """Parse a comma/semicolon separated Nm grid specification."""
    cleaned = (spec or "").strip()
    if not cleaned:
        raise ValueError("Empty Nm grid specification")
    tokens = [token.strip() for token in cleaned.replace(";", ",").split(",") if token.strip()]
    return normalize_nm_values(tokens)


def get_cfg_nm_grid(cfg_nm: Any, mode: str) -> Optional[List[int]]:
    """Return Nm grid for the given mode from config, handling dict or legacy list."""
    if cfg_nm is None:
        return None
    canonical = canonical_mode_name(mode)
    if isinstance(cfg_nm, dict):
        for key, values in cfg_nm.items():
            if canonical_mode_name(str(key)) == canonical:
                try:
                    return normalize_nm_values(values)
                except ValueError:
                    return None
        return None
    if isinstance(cfg_nm, (list, tuple)):
        try:
            return normalize_nm_values(cfg_nm)
        except ValueError:
            return None
    return None


def _tokenize_numeric_spec(spec: str) -> List[str]:
    cleaned = str(spec or "").strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    tokens: List[str] = []
    for chunk in cleaned.replace(";", ",").split(","):
        for part in chunk.split():
            token = part.strip()
            if token:
                tokens.append(token.strip("[]"))
    return tokens


def parse_int_distance_list(spec: str, *, label: str = "distance") -> List[int]:
    """Parse a list specification into unique ordered integers."""
    seen: Set[int] = set()
    result: List[int] = []
    for token in _tokenize_numeric_spec(spec):
        try:
            numeric = float(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {label} '{token}'") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"{label.title()} must be finite, got '{token}'")
        if numeric <= 0:
            raise ValueError(f"{label.title()} must be positive, got {token}")
        if not numeric.is_integer():
            raise ValueError(f"{label.title()} must be an integer micrometre value, got {token}")
        value = int(numeric)
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def parse_float_list(spec: str, *, label: str = "float") -> List[float]:
    """Parse a list specification into unique ordered floats."""
    seen: Set[float] = set()
    result: List[float] = []
    for token in _tokenize_numeric_spec(spec):
        try:
            value = float(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {label} '{token}'") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label.title()} must be finite, got '{token}'")
        key = round(value, 6)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def coerce_distance_sequence(values: Any) -> List[int]:
    """Coerce a mixed value/list/string input into a unique ordered integer list."""
    if isinstance(values, str):
        return parse_int_distance_list(values)
    result: List[int] = []
    seen: Set[int] = set()
    if isinstance(values, (list, tuple)):
        for item in values:
            try:
                numeric = float(item)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric) or numeric <= 0 or not numeric.is_integer():
                continue
            value = int(numeric)
            if value not in seen:
                seen.add(value)
                result.append(value)
    return result


def coerce_float_sequence(values: Any) -> List[float]:
    """Coerce a mixed value/list/string input into a unique ordered float list."""
    if isinstance(values, str):
        return parse_float_list(values)
    result: List[float] = []
    seen: Set[float] = set()
    if isinstance(values, (list, tuple, np.ndarray)):
        iterable = values
    elif values is None:
        iterable = []
    else:
        iterable = [values]
    for item in iterable:
        try:
            value = float(item)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        key = round(value, 6)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def parse_distance_overrides(
    specs: Optional[Sequence[str]],
    *,
    aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, List[int]]:
    """Parse per-mode integer distance override specs such as MoSK=25,35."""
    overrides: Dict[str, List[int]] = {}
    if not specs:
        return overrides
    for raw in specs:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        if "=" in text:
            mode_part, values_part = text.split("=", 1)
        elif ":" in text:
            mode_part, values_part = text.split(":", 1)
        else:
            mode_part, values_part = "ALL", text
        mode_key = canonical_mode_name(mode_part, aliases)
        if mode_key not in _DISTANCE_OVERRIDE_MODES:
            raise ValueError(f"Unsupported mode '{mode_part.strip()}' in --distances")
        distances = parse_int_distance_list(values_part, label="distance")
        if not distances:
            raise ValueError(f"--distances entry '{raw}' did not provide any numeric distances")
        overrides[mode_key] = distances
    return overrides


def parse_distance_overrides_float(
    specs: Optional[Sequence[str]],
    *,
    aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, List[float]]:
    """Parse per-mode float distance override specs."""
    overrides: Dict[str, List[float]] = {}
    if not specs:
        return overrides
    for raw in specs:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        if "=" in text:
            mode_part, values_part = text.split("=", 1)
            mode_label = mode_part.strip()
        else:
            mode_label = "ALL"
            values_part = text
        canonical_key = canonical_mode_name(mode_label, aliases).upper()
        if canonical_key not in _DISTANCE_OVERRIDE_MODES_UPPER:
            raise ValueError(f"Unsupported mode '{mode_label}' in --distances")
        values = parse_float_list(values_part, label="distance")
        if not values:
            raise ValueError(f"--distances entry '{raw}' did not provide any numeric distances")
        invalid = [value for value in values if value <= 0.0]
        if invalid:
            raise ValueError(f"Distance must be positive, got {invalid[0]}")
        overrides[canonical_key] = values
    return overrides


def resolve_ts_distances(mode: str, distance_specs: Sequence[str]) -> List[float]:
    """Resolve Stage-9 float distance overrides for the provided mode."""
    if not distance_specs:
        return []
    overrides = parse_distance_overrides_float(distance_specs)
    mode_key = canonical_mode_name(mode).upper()
    if mode_key in overrides:
        return overrides[mode_key]
    if "ALL" in overrides:
        return overrides["ALL"]
    return []


def parse_stage_selection(
    spec: str,
    *,
    alias_map: Dict[str, int],
    all_stages: Iterable[int],
) -> Set[int]:
    """Parse stage selection tokens into a set of stage ids."""
    tokens = [token.strip() for token in str(spec or "").replace(";", ",").split(",") if token.strip()]
    all_stage_set = set(int(stage) for stage in all_stages)
    if not tokens:
        return all_stage_set
    stages: Set[int] = set()
    for token in tokens:
        lower = token.lower()
        if lower in ("all", "*"):
            return all_stage_set
        if lower in alias_map:
            stages.add(alias_map[lower])
            continue
        try:
            stages.add(int(float(token)))
        except ValueError as exc:
            raise ValueError(f"Unrecognized stage token '{token}'") from exc
    return stages


def parse_modes_list(
    raw: Optional[Union[str, Sequence[str]]],
    *,
    allowed_modes: Tuple[str, ...] = ("MoSK", "CSK", "Hybrid"),
    aliases: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Normalize --modes input into a unique, ordered list."""
    if raw is None:
        return []
    modes_flat: List[str] = []
    sequence = raw if isinstance(raw, (list, tuple)) else [str(raw)]
    for token in sequence:
        for part in str(token).replace(";", ",").split(","):
            part = part.strip()
            if part:
                modes_flat.append(part)
    if not modes_flat:
        return []
    if any(mode.lower() in ("all", "*") for mode in modes_flat):
        return list(allowed_modes)
    normalized: List[str] = []
    for mode in modes_flat:
        canonical = canonical_mode_name(mode, aliases)
        if canonical not in allowed_modes:
            raise ValueError(f"Unsupported mode '{mode}' in --modes")
        normalized.append(canonical)
    seen = set()
    ordered: List[str] = []
    for mode in normalized:
        if mode not in seen:
            seen.add(mode)
            ordered.append(mode)
    return ordered


def resolve_mode_distance_grid(
    mode: str,
    cfg: Dict[str, Any],
    overrides: Dict[str, List[int]],
    *,
    default_mode_distances: Optional[Dict[str, List[int]]] = None,
) -> List[int]:
    """Resolve the canonical Stage-2 distance grid for a mode."""
    defaults = default_mode_distances or DEFAULT_MODE_DISTANCES
    canonical_mode = canonical_mode_name(mode)
    if canonical_mode in overrides:
        return list(overrides[canonical_mode])
    if "ALL" in overrides:
        return list(overrides["ALL"])

    config_map: Dict[str, List[int]] = {}
    cfg_lod = cfg.get("lod_distances_um")
    if isinstance(cfg_lod, dict):
        for key, seq in cfg_lod.items():
            distances = coerce_distance_sequence(seq)
            if distances:
                config_map[canonical_mode_name(str(key))] = distances
    elif cfg_lod is not None:
        distances = coerce_distance_sequence(cfg_lod)
        if distances:
            config_map["ALL"] = distances

    legacy = cfg.get("distances_um")
    if isinstance(legacy, dict):
        for key, seq in legacy.items():
            distances = coerce_distance_sequence(seq)
            if distances:
                config_map.setdefault(canonical_mode_name(str(key)), distances)
    elif legacy is not None:
        distances = coerce_distance_sequence(legacy)
        if distances:
            config_map.setdefault("ALL", distances)

    if canonical_mode in config_map:
        return list(config_map[canonical_mode])
    if "ALL" in config_map:
        return list(config_map["ALL"])
    return list(defaults.get(canonical_mode, defaults["MoSK"]))
