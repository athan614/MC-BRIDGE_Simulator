"""Operating-point and calibration anchors for Stage 9 symbol-period sweeps.

Anchors bind a Ts sweep to one Nm operating point, CTRL state, correlation
policy, and configuration hash. Cache records are reusable only when that full
identity matches; this prevents a convenient operating point from becoming an
undocumented scientific assumption.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.run_final_analysis import calculate_dynamic_symbol_period, find_lod_for_ser
from analysis.services import stage_results
from analysis.services.calibration import CALIBRATION_SEED_SCHEME
from analysis.stages.shared import project_root
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import _resolve_decision_window
from src.pipeline import RNG_STREAM_SCHEMA_VERSION

DATA_DIR = project_root / "results" / "data"


def _anchor_config_fingerprint(cfg: Dict[str, Any]) -> str:
    """Fingerprint the numerical configuration that determines an anchor."""

    cfg_hash = copy.deepcopy(cfg)
    cfg_hash.pop("_resume_active", None)
    pipeline_cfg = cfg_hash.get("pipeline", {})
    if isinstance(pipeline_cfg, dict):
        pipeline_cfg.pop("random_seed", None)
    payload = {
        "schema": "stage09_anchor_v2_continuous_sequence_noise",
        "cfg": cfg_hash,
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
        # The LoD search behind an anchor calibrates on seeds disjoint from its evaluation seeds.
        "calibration_seed_scheme": CALIBRATION_SEED_SCHEME,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def resolve_anchor_distance(cfg: Dict[str, Any], mode: str) -> Tuple[float, float]:
    """Use config defaults, falling back to the dominant Stage-1 distance when available."""
    base_distance = float(cfg["pipeline"].get("distance_um", 50.0))
    base_nm = float(cfg["pipeline"].get("Nm_per_symbol", 2000.0))
    analysis_cfg = cfg.get("analysis", {})
    if isinstance(analysis_cfg, dict):
        for key in ("stage09_anchor_distance_um", "anchor_distance_um"):
            if key not in analysis_cfg:
                continue
            try:
                candidate = float(analysis_cfg.get(key))
            except (TypeError, ValueError):
                candidate = float("nan")
            if math.isfinite(candidate) and candidate > 0:
                return candidate, base_nm
    data_path = DATA_DIR / f"ser_vs_nm_{mode.lower()}.csv"
    if data_path.exists():
        df = stage_results.read_current_transport_csv(data_path)
        if "distance_um" in df.columns and df["distance_um"].notna().any():
            majority = df["distance_um"].dropna().astype(float)
            if not majority.empty:
                base_distance = float(majority.mode().iloc[0])
    return base_distance, base_nm


def _cfg_correlation_mode(cfg: Dict[str, Any]) -> str:
    return str(cfg.get("_correlation_mode", cfg.get("pipeline", {}).get("_correlation_mode", "legacy"))).strip().lower()


def _distance_cache_token(distance_um: float) -> str:
    try:
        distance = float(distance_um)
    except (TypeError, ValueError):
        return sanitize_cache_tag(f"d{distance_um}um")
    if not math.isfinite(distance):
        return sanitize_cache_tag(f"d{distance_um}um")
    numeric = str(int(distance)) if distance.is_integer() else f"{distance:.10g}"
    return f"d{numeric.replace('.', 'p')}um"


def lookup_lod_anchor_nm(
    mode: str,
    distance_um: float,
    use_ctrl: bool,
    correlation_mode: Optional[str] = None,
) -> Optional[float]:
    """Reuse the ISI-off Stage-2 LoD point as the default Stage-9 anchor when present."""
    mode_token = str(mode).lower()
    candidates = [
        project_root / "results" / "data" / f"lod_vs_distance_{mode_token}.csv",
        project_root / "results" / f"lod_vs_distance_{mode_token}.csv",
    ]
    lod_path = next((path for path in candidates if path.exists()), None)
    if lod_path is None:
        return None
    try:
        df = stage_results.read_current_transport_csv(lod_path)
    except Exception:
        return None
    if df.empty:
        return None

    if "mode" in df.columns:
        df = df[df["mode"].astype(str).str.lower() == str(mode).lower()]
    if "isi_enabled" in df.columns:
        df = df[df["isi_enabled"].astype(str).str.lower().isin(["false", "0", "no"])]
    if "use_ctrl" in df.columns:
        truthy = ["true", "1", "yes"]
        falsy = ["false", "0", "no"]
        df = df[df["use_ctrl"].astype(str).str.lower().isin(truthy if use_ctrl else falsy)]
    if "skipped_reason" in df.columns:
        df = df[(df["skipped_reason"].isna()) | (df["skipped_reason"].astype(str).str.strip() == "")]
    if "distance_um" in df.columns:
        dist_vals = pd.to_numeric(df["distance_um"], errors="coerce")
        df = df[np.isfinite(dist_vals) & np.isclose(dist_vals, float(distance_um), atol=1e-6)]
    corr_mode = str(correlation_mode or "").strip().lower()
    if corr_mode:
        df = stage_results.filter_dataframe_by_correlation_mode(df, corr_mode)

    if df.empty or "lod_nm" not in df.columns:
        return None
    nm_vals = pd.to_numeric(df["lod_nm"], errors="coerce")
    nm_vals = nm_vals[np.isfinite(nm_vals) & (nm_vals > 0)]
    if nm_vals.empty:
        return None
    return float(nm_vals.iloc[0])


def build_anchor_cache_path(
    mode: str,
    distance_um: float,
    target_ser: float,
    enable_isi: bool,
    anchor_ctrl: bool,
    correlation_mode: Optional[str] = None,
) -> Path:
    """Return the on-disk cache path for the Stage-9 anchor calibration."""
    cache_dir = project_root / "results" / "cache"
    dist_token = _distance_cache_token(distance_um)
    ctrl_token = "ctrl" if anchor_ctrl else "noctrl"
    corr_token = sanitize_cache_tag(str(correlation_mode or "legacy").strip().lower() or "legacy")
    transport_token = sanitize_cache_tag(TRANSPORT_MODEL_VERSION)
    return cache_dir / (
        f"stage09_anchor_{mode.lower()}_{dist_token}_ser{target_ser:g}_"
        f"isi{1 if enable_isi else 0}_{ctrl_token}_corr{corr_token}_{transport_token}.json"
    )


def sanitize_cache_tag(tag: str) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in str(tag))
    safe = safe.strip("._")
    return safe or "default"


def build_stage09_cache_tag(cfg: Dict[str, Any], anchor_distance: float, nm_value: float) -> str:
    """Compose a cache tag that captures the Stage-9 runtime configuration."""
    pipeline_cfg = cfg.get("pipeline", {})
    detection_cfg = cfg.get("detection", {})
    mode = str(pipeline_cfg.get("modulation", ""))
    corr_mode = _cfg_correlation_mode(cfg) or "legacy"
    use_ctrl = bool(pipeline_cfg.get("use_control_channel", True))
    channel_profile = str(pipeline_cfg.get("channel_profile", "tri"))
    det_mode = str(pipeline_cfg.get("detector_mode", ""))
    det_policy = str(detection_cfg.get("decision_window_policy", ""))
    det_frac = detection_cfg.get(
        "decision_window_fraction",
        detection_cfg.get("decision_window_frac", float("nan")),
    )
    try:
        det_frac = float(det_frac) if det_frac is not None else float("nan")
    except (TypeError, ValueError):
        det_frac = float("nan")
    det_frac_tag = f"{det_frac:.3g}" if math.isfinite(det_frac) else "na"
    isi_flag = 1 if bool(pipeline_cfg.get("enable_isi", False)) else 0
    sym_policy = str(pipeline_cfg.get("symbol_period_policy", ""))
    dist_tag = _distance_cache_token(anchor_distance)
    if math.isfinite(float(nm_value)):
        nm_tag = int(round(float(nm_value)))
    else:
        nm_tag = int(nm_value) if nm_value else 0
    ctrl_tag = "ctrl" if use_ctrl else "noctrl"
    model_tag = _anchor_config_fingerprint(cfg)[:12]
    raw = (
        f"stage09_ts_{mode}_corr{corr_mode}_{dist_tag}_nm{nm_tag}_isi{isi_flag}_"
        f"{ctrl_tag}_{channel_profile}_det{det_mode}_win{det_policy}_f{det_frac_tag}_"
        f"pol{sym_policy}_transport{TRANSPORT_MODEL_VERSION}_model{model_tag}"
    )
    return sanitize_cache_tag(raw)


build_stage10_cache_tag = build_stage09_cache_tag


def _cache_float_eq(a: Any, b: Any, tol: float = 1e-9) -> bool:
    try:
        fa = float(a)
        fb = float(b)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= tol


def load_anchor_cache(
    cache_path: Path,
    *,
    target_ser: float,
    detector_mode: Optional[str],
    correlation_mode: Optional[str],
    anchor_ctrl: bool,
    decision_policy: str,
    decision_fraction: float,
    anchor_seeds: int,
    anchor_seq_len: Optional[int],
    config_fingerprint: Optional[str] = None,
) -> Optional[float]:
    """Validate and load a cached Stage-9 anchor Nm."""
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    nm_val = payload.get("nm_anchor")
    if nm_val is None:
        return None
    if not _cache_float_eq(payload.get("target_ser"), target_ser):
        return None
    if str(payload.get("transport_model_version", "")).strip() != TRANSPORT_MODEL_VERSION:
        return None
    if str(payload.get("electrical_noise_model_version", "")).strip() != ELECTRICAL_NOISE_MODEL_VERSION:
        return None
    if str(payload.get("rng_stream_schema_version", "")).strip() != RNG_STREAM_SCHEMA_VERSION:
        return None
    if config_fingerprint is not None and str(payload.get("config_fingerprint", "")) != config_fingerprint:
        return None
    if detector_mode is not None and str(payload.get("detector_mode", "")) != str(detector_mode):
        return None
    corr_mode = str(correlation_mode or "").strip().lower()
    if corr_mode and str(payload.get("correlation_mode", "")).strip().lower() != corr_mode:
        return None
    if bool(payload.get("anchor_ctrl", False)) != bool(anchor_ctrl):
        return None
    if str(payload.get("decision_window_policy", "")) != str(decision_policy):
        return None
    if math.isfinite(decision_fraction):
        if not _cache_float_eq(payload.get("decision_window_fraction"), decision_fraction):
            return None
    if int(payload.get("anchor_seeds", 0)) != int(anchor_seeds):
        return None
    if anchor_seq_len is None:
        if payload.get("anchor_seq_len") is not None:
            return None
    elif int(payload.get("anchor_seq_len", 0)) != int(anchor_seq_len):
        return None

    try:
        nm_anchor = float(nm_val)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(nm_anchor) and nm_anchor > 0):
        return None
    return nm_anchor


def save_anchor_cache(cache_path: Path, payload: Dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    except Exception:
        return


def calibrate_anchor_nm(
    cfg: Dict[str, Any],
    anchor_distance: float,
    target_ser: float,
    anchor_seeds: Sequence[int],
    detector_mode: Optional[str],
    enable_isi: bool,
    anchor_seq_len: Optional[int],
) -> Tuple[float, str]:
    """Run or load the Stage-9 LoD-based anchor calibration."""
    base_nm = float(cfg.get("pipeline", {}).get("Nm_per_symbol", 2000.0))
    detection_cfg = cfg.get("detection", {})
    corr_mode = _cfg_correlation_mode(cfg)
    decision_policy = str(detection_cfg.get("decision_window_policy", ""))
    try:
        decision_fraction = float(
            detection_cfg.get(
                "decision_window_fraction",
                detection_cfg.get("decision_window_frac", float("nan")),
            )
        )
    except Exception:
        decision_fraction = float("nan")
    anchor_ctrl = bool(cfg.get("pipeline", {}).get("use_control_channel", True))
    config_fingerprint = _anchor_config_fingerprint(cfg)
    cache_path = build_anchor_cache_path(
        str(cfg.get("pipeline", {}).get("modulation", "mosk")),
        anchor_distance,
        target_ser,
        enable_isi,
        anchor_ctrl,
        corr_mode,
    )
    cached_nm = load_anchor_cache(
        cache_path,
        target_ser=target_ser,
        detector_mode=detector_mode,
        correlation_mode=corr_mode,
        anchor_ctrl=anchor_ctrl,
        decision_policy=decision_policy,
        decision_fraction=decision_fraction,
        anchor_seeds=len(anchor_seeds),
        anchor_seq_len=anchor_seq_len,
        config_fingerprint=config_fingerprint,
    )
    if cached_nm is not None:
        print(f"[anchor] Using cached Stage-9 anchor Nm={cached_nm:.3g} from {cache_path.name}")
        return cached_nm, "cache"

    cfg_anchor = copy.deepcopy(cfg)
    cfg_anchor.setdefault("pipeline", {})
    cfg_anchor.setdefault("detection", {})
    cfg_anchor.setdefault("sim", {})
    cfg_anchor["pipeline"]["distance_um"] = float(anchor_distance)
    cfg_anchor["pipeline"]["use_control_channel"] = bool(anchor_ctrl)
    if detector_mode:
        cfg_anchor["pipeline"]["detector_mode"] = detector_mode
    cfg_anchor["_cal_use_policy_window"] = True
    cfg_anchor["_sweep_use_policy_window"] = True
    if anchor_seq_len is not None and anchor_seq_len > 0:
        cfg_anchor["pipeline"]["sequence_length"] = int(anchor_seq_len)

    symbol_period = calculate_dynamic_symbol_period(anchor_distance, cfg_anchor)
    cfg_anchor["pipeline"]["symbol_period_s"] = symbol_period
    dt = float(cfg_anchor["sim"]["dt_s"])
    detection_win = _resolve_decision_window(cfg_anchor, symbol_period, dt)
    cfg_anchor["detection"]["decision_window_s"] = detection_win
    cfg_anchor["pipeline"]["time_window_s"] = max(
        cfg_anchor["pipeline"].get("time_window_s", 0.0),
        detection_win,
    )
    cfg_anchor["sim"]["time_window_s"] = max(cfg_anchor["sim"].get("time_window_s", symbol_period), symbol_period)

    nm_hint = float(cfg_anchor["pipeline"].get("Nm_per_symbol", float("nan")))
    if math.isfinite(nm_hint) and nm_hint > 0:
        cfg_anchor["_warm_lod_guess"] = int(nm_hint)

    dist_token = _distance_cache_token(anchor_distance)
    corr_token = sanitize_cache_tag(corr_mode or "legacy")
    transport_token = sanitize_cache_tag(TRANSPORT_MODEL_VERSION)
    cache_tag = (
        f"stage09_anchor_{cfg_anchor['pipeline'].get('modulation', 'mosk').lower()}"
        f"_{dist_token}_ser{target_ser:g}_isi{1 if enable_isi else 0}_corr{corr_token}_{transport_token}"
    )
    lod_nm, ser_at_lod, _, _ = find_lod_for_ser(
        cfg_anchor,
        list(anchor_seeds),
        target_ser=target_ser,
        resume=True,
        cache_tag=cache_tag,
    )
    if math.isfinite(lod_nm) and float(lod_nm) > 0:
        payload = {
            "nm_anchor": float(lod_nm),
            "ser_at_lod": float(ser_at_lod),
            "distance_um": float(anchor_distance),
            "target_ser": float(target_ser),
            "mode": str(cfg_anchor["pipeline"].get("modulation", "")),
            "transport_model_version": TRANSPORT_MODEL_VERSION,
            "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
            "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
            "config_fingerprint": config_fingerprint,
            "correlation_mode": corr_mode,
            "enable_isi": bool(enable_isi),
            "anchor_ctrl": bool(anchor_ctrl),
            "detector_mode": detector_mode,
            "decision_window_policy": decision_policy,
            "decision_window_fraction": float(decision_fraction) if math.isfinite(decision_fraction) else None,
            "anchor_seeds": int(len(anchor_seeds)),
            "anchor_seq_len": int(anchor_seq_len) if anchor_seq_len is not None else None,
        }
        save_anchor_cache(cache_path, payload)
        print(
            f"[anchor] Calibrated Stage-9 Nm={float(lod_nm):.3g} "
            f"(SER<= {target_ser:g}, seeds={len(anchor_seeds)})"
        )
        return float(lod_nm), "calibrated"

    print("[anchor] Calibration failed; falling back to config Nm.")
    return base_nm, "config"
