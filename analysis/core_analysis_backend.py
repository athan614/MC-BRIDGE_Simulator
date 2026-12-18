"""Numerical backend for the registered core analysis stages.

This module owns detector calibration, Monte Carlo sweeps, LoD searches,
artifact persistence, and crash-safe resume for Stages 1--4 and 12.  Stage
modules should orchestrate these functions rather than duplicate numerical
kernels.  Distances entering the public sweep API are in micrometres, time
quantities are in seconds, and ``Nm`` denotes released molecules per symbol.

Cache identity includes the physical configuration, detector policy, ISI
history, noise/correlation policy, and transport-model version.  New scientific
options that can alter a result must therefore be added to the corresponding
cache token before cached artifacts may be reused.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import sys
import json
import argparse
import math
from datetime import datetime
from pathlib import Path
import typing as t
import numpy as np
import os
import matplotlib as mpl
if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")
import matplotlib.pyplot as plt
import yaml
from copy import deepcopy
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, TimeoutError, Future
import multiprocessing as mp
import psutil
from typing import Dict, List, Any, Tuple, Optional, Union, TypedDict, cast, Callable, Set, Iterable, Sequence, Mapping
import gc
import os
import stat
import platform
import time
import typing
import hashlib
import threading
import queue as pyqueue
import signal
import subprocess
import logging
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from statistics import NormalDist

from mc_bridge import __version__
from src.correlation_modes import CORRELATION_MODE_CHOICES, correlation_mode_arg, normalize_correlation_mode
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_channel.timing import worst_active_channel_tail_s
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import RNG_STREAM_SCHEMA_VERSION

logger = logging.getLogger(__name__)
_SYNTHETIC_NOISE_WARNING_SHOWN = False

# Opt-in LoD traces are isolated from normal result artifacts.
LOD_DEBUG_ENV_KEY = "MCVD_LOD_DEBUG"
def _env_lod_debug_enabled() -> bool:
    raw = os.environ.get(LOD_DEBUG_ENV_KEY, "")
    return raw.lower() in ("1", "true", "yes", "on")

LOD_DEBUG_ENABLED: bool = _env_lod_debug_enabled()
_LOD_DEBUG_PATH: Optional[Path] = None
_LOD_DEBUG_LOCK = threading.Lock()
_RUN_FINAL_STAGE_IDS: Set[int] = {1, 2, 3, 4, 12}
THRESHOLD_SCHEMA_TAG = "v8_engine_inputs"
TRANSPORT_CACHE_SEGMENT = f"transport_{TRANSPORT_MODEL_VERSION}"
NUMERICAL_MODEL_VERSION_COLUMNS: Dict[str, str] = {
    "transport_model_version": TRANSPORT_MODEL_VERSION,
    "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
    "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
}

# Shared-Nm anchor cache (process-local) so CTRL ablation branches in the same
# run use the same anchor by default.
_SHARED_NM_ANCHOR_CACHE: Dict[Tuple[str, str, str, str], float] = {}
_SHARED_NM_ANCHOR_LOCK = threading.Lock()

# Stage aliases (subset of maintenance_suite; only core stages are runnable here)
_STAGE_ALIAS_MAP: Dict[str, int] = {
    "ser": 1,
    "ser_vs_nm": 1,
    "nm": 1,
    "lod": 2,
    "2a": 2,
    "lod_vs_distance": 2,
    "device": 3,
    "device_fom": 3,
    "guard": 4,
    "guard_frontier": 4,
    "isi": 4,
    "isi_tradeoff": 4,
    "hds": 12,
    "2b": 12,
    "hybrid_hds": 12,
    "hybrid_hds_grid": 12,
    "hds_grid": 12,
}


def _warn_synthetic_noise(reason: str) -> None:
    """Emit a one-time warning that analytic (synthetic) noise is being used."""
    global _SYNTHETIC_NOISE_WARNING_SHOWN
    if _SYNTHETIC_NOISE_WARNING_SHOWN:
        return
    _SYNTHETIC_NOISE_WARNING_SHOWN = True
    print(f"⚠️  Synthetic noise model in effect: {reason}")


def _quarantine_runtime_artifact(path: Path, reason: str, exc: Exception | None = None) -> None:
    if not path.exists():
        return
    details: Dict[str, Any] = {}
    if exc is not None:
        details["error"] = f"{type(exc).__name__}: {exc}"
    try:
        quarantined = quarantine_artifact(
            path,
            project_root=project_root,
            reason=reason,
            details=details or None,
        )
    except Exception:
        return
    if quarantined is not None:
        try:
            rel = quarantined.relative_to(project_root)
        except ValueError:
            rel = quarantined
        print(f"⚠️  Quarantined invalid artefact: {rel}")


# Disable BLAS/OpenMP oversubscription for optimal process-level parallelism
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1") 
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Run by path: this checkout goes first on the import path.
project_root = Path(__file__).resolve().parents[1] if (Path(__file__).parent.name == "analysis") else Path(__file__).parent
if not __package__ and sys.path[:1] != [str(project_root)]:
    sys.path.insert(0, str(project_root))

# Local modules
try:
    from src.mc_detection.algorithms import calculate_ml_threshold
except ImportError:
    from src.detection import calculate_ml_threshold
from src.pipeline import run_sequence, calculate_proper_noise_sigma, _resolve_decision_window
from src.mc_channel.isi_analytic import tail_threshold_isi_memory_symbols
from src.mc_receiver.binding import _binding_mode, _resolve_site_count
from src.mc_receiver.config_utils import deterministic_mode_enabled
from src.constants import convert_to_numeric, get_nt_params, q_eff_tortuosity_policy
from src.config_utils import preprocess_config

# Progress UI
from analysis.common.ui_progress import ProgressManager, progress_events_enabled
from analysis.common.artifact_health import quarantine_artifact
from analysis.common.log_utils import configure_unicode_output, setup_tee_logging, tee_logging_active
from analysis.common.config_runtime import load_processed_config
from analysis.common.config_validation import (
    reject_engine_warmup_symbols,
    validate_launch_config_schema,
    validate_physical_config,
)
from analysis.common.maintenance_suite import (
    execute_maintenance_flags,
    AVAILABLE_LIST_CATEGORIES,
    STAGE_REGISTRY,
)
from analysis.dashboard.cpu_detection import CPUProfile as DashboardCPUProfile, detect_cpu_profile, recommended_workers
from analysis.services import calibration as calibration_service
from analysis.services import lod as lod_service
from analysis.services import lod_search as lod_search_service
from analysis.services import device as device_service
from analysis.services import guard_isi as guard_service
from analysis.services import selection
from analysis.services import stage_results as stage_results_service
from analysis.services import sweeps as sweep_service
from analysis.stages.runtime import AnalysisStageContext, close_progress
from analysis.stages import (
    stage01_ser_vs_nm,
    stage02_lod_vs_distance,
    stage03_device_fom,
    stage04_guard_frontier,
    stage12_hybrid_hds,
)

configure_unicode_output()


# Keep diagnostic writes behind the environment flag so release runs remain quiet.
def _lod_debug_log(event: Dict[str, Any]) -> None:
    global _LOD_DEBUG_PATH
    if not LOD_DEBUG_ENABLED:
        return
    try:
        # Lazily initialize per-process debug sink
        if _LOD_DEBUG_PATH is None:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            debug_dir = project_root / "results" / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            _LOD_DEBUG_PATH = debug_dir / f"lod_debug_{timestamp}_pid{os.getpid()}.jsonl"
        payload = dict(event)
        payload.setdefault("timestamp", time.time())
        payload.setdefault("pid", os.getpid())
        payload_line = json.dumps(_json_safe(payload))
        with _LOD_DEBUG_LOCK:
            with open(_LOD_DEBUG_PATH, "a", encoding="utf-8") as fh:
                fh.write(payload_line + "\n")
            try:
                print(f"[LOD-DEBUG] {payload_line}", flush=True)
            except Exception:
                pass
    except Exception:
        pass

MODE_NAME_ALIASES: Dict[str, str] = {
    "MOSK": "MoSK",
    "CSK": "CSK",
    "HYBRID": "Hybrid",
    "ALL": "ALL",
    "*": "ALL",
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

def _normalize_nm_values(values: Iterable[Any]) -> List[int]:
    return selection.normalize_nm_values(values)


def _parse_nm_grid_spec(spec: str) -> List[int]:
    return selection.parse_nm_grid_spec(spec)


def _get_cfg_nm_grid(cfg_nm: Any, mode: str) -> Optional[List[int]]:
    return selection.get_cfg_nm_grid(cfg_nm, mode)

DEFAULT_GUARD_SAMPLES_CAP: float = 4.0e7  # per-seed limit on total time samples (sequence_length * Ts/dt)

DIAGNOSTIC_THRESHOLD_KEYS: Set[str] = {
    "q_values",
    "raw_stats",
    "zscore_stats",
    "whitened_stats",
    "aux_q",
    "channel_integrals",
    "_calibration_trace",
}


def _should_apply_threshold_key(key: Any) -> bool:
    return calibration_service.should_apply_threshold_key(key)


def _apply_thresholds_into_cfg(cfg: Dict[str, Any], thresholds: Dict[str, Any]) -> None:
    calibration_service.apply_thresholds_into_cfg(
        cfg,
        thresholds,
        enforce_min_window=_enforce_min_window,
    )


def _sanitize_frozen_noise_payload(
    payload: Any,
    *,
    keep_window: bool = True,
    keep_components: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Return a copy of the frozen-noise payload with sigma/ρ overrides removed.

    LoD searches rely on live signal+noise statistics. This helper strips the
    keys that would otherwise clamp the detector to the Nm=0 snapshot while
    optionally preserving deterministic windowing metadata.
    """
    if not isinstance(payload, dict):
        return None

    sanitized = deepcopy(payload)
    for key in (
        'sigma_da',
        'sigma_sero',
        'sigma_diff',
        'sigma_diff_mosk',
        'rho_for_diff',
        'rho_cc',
    ):
        sanitized.pop(key, None)

    if not keep_window:
        sanitized.pop('detection_window_s', None)
    if not keep_components:
        sanitized.pop('noise_components', None)
    else:
        components = sanitized.get('noise_components')
        if isinstance(components, dict):
            sanitized['noise_components'] = dict(components)

    return sanitized if sanitized else None


def _infer_csk_threshold_orientation(thresholds: Iterable[Any], default_qeff: float) -> bool:
    return calibration_service.infer_csk_threshold_orientation(thresholds, default_qeff)


def _canonical_mode_name(mode: str) -> str:
    return selection.canonical_mode_name(mode, aliases=MODE_NAME_ALIASES)


# ============= CORRELATION POLICY HELPERS =============
def _get_correlation_mode(cfg: Dict[str, Any]) -> str:
    """Return configured correlation policy ('legacy' or 'measured')."""
    return normalize_correlation_mode(cfg.get('_correlation_mode', cfg.get('pipeline', {}).get('_correlation_mode', 'legacy')))


def _fixed_rho_values(cfg: Dict[str, Any]) -> Tuple[float, float]:
    """Return fixed/scenario rho values used for fixed-config baseline runs."""
    noise = cfg.get('noise', {}) if isinstance(cfg.get('noise', {}), dict) else {}

    def _float_or_default(value: Any, default: float) -> float:
        try:
            out = float(value)
            return out if math.isfinite(out) else float(default)
        except (TypeError, ValueError):
            return float(default)

    rho_signal = _float_or_default(
        noise.get(
            'rho_signal_ctrl',
            noise.get('effective_correlation', noise.get('rho_correlated', noise.get('rho_corr', 0.9))),
        ),
        0.9,
    )
    rho_post = _float_or_default(noise.get('rho_between_channels_after_ctrl', 0.5), 0.5)
    return rho_signal, rho_post


def _apply_correlation_policy(cfg: Dict[str, Any], mode: str) -> None:
    """
    Apply correlation policy to cfg.
    - 'legacy': keep fixed YAML/config rho values for the fixed-config baseline
      signal-CTRL cancellation and post-CTRL channel covariance.
    - 'measured': let calibration/noise runs provide rho_signal_ctrl_measured
      and rho_cc_measured when available. This can raise residual CTRL-subtracted
      flicker/drift noise when measured common-mode correlation is below the
      optimistic fixed YAML rho.
    """
    pipe = cfg.setdefault('pipeline', {})
    noise = cfg.setdefault('noise', {})
    mode = normalize_correlation_mode(mode)
    cfg['_correlation_mode'] = mode
    pipe['_correlation_mode'] = mode

    if mode == 'legacy':
        rho_signal, rho_post = _fixed_rho_values(cfg)
        noise['rho_signal_ctrl'] = rho_signal
        noise['rho_between_channels_after_ctrl'] = rho_post
        pipe['rho_signal_ctrl'] = rho_signal
        pipe['rho_signal_ctrl_used'] = rho_signal
        pipe['rho_between_channels_after_ctrl_used'] = rho_post
        pipe['rho_cc_measured'] = rho_post  # backward-compatible alias
        pipe['_use_measured_rho'] = False
    else:  # measured/default
        pipe.pop('rho_cc_measured', None)
        pipe.pop('rho_signal_ctrl', None)
        pipe.pop('rho_signal_ctrl_used', None)
        pipe.pop('rho_between_channels_after_ctrl_used', None)
        pipe['_use_measured_rho'] = True

def _parse_distance_list(spec: str) -> List[int]:
    return selection.parse_int_distance_list(spec, label="distance")

def _parse_float_list(spec: str) -> List[float]:
    return selection.parse_float_list(spec)

def _coerce_distance_sequence(values: Any) -> List[int]:
    return selection.coerce_distance_sequence(values)

def _coerce_float_sequence(values: Any) -> List[float]:
    return selection.coerce_float_sequence(values)

def parse_distance_overrides(specs: Optional[List[str]]) -> Dict[str, List[int]]:
    return selection.parse_distance_overrides(specs, aliases=MODE_NAME_ALIASES)

def resolve_mode_distance_grid(mode: str, cfg: Dict[str, Any], overrides: Dict[str, List[int]]) -> List[int]:
    return selection.resolve_mode_distance_grid(
        mode,
        cfg,
        overrides,
        default_mode_distances=DEFAULT_MODE_DISTANCES,
    )

def resolve_stage4_distance_grid(cfg: Dict[str, Any],
                                 lod_distance_grid: Sequence[Union[int, float]],
                                 df_lod: Optional[pd.DataFrame]) -> List[float]:
    """
    Resolve a consistent distance grid for Stage-4 outputs.
    Preference order:
      1) analysis.stage4_distances_um override
      2) lod_distance_grid (CLI/config distance grid)
      3) distances present in LoD CSV
      4) current pipeline distance
    """
    analysis_cfg = cfg.get('analysis', {})
    override = analysis_cfg.get('stage4_distances_um')
    policy = str(analysis_cfg.get('stage4_distance_policy', 'lod_grid')).strip().lower()
    distances: List[float] = []
    if override is not None:
        distances = [float(d) for d in _coerce_distance_sequence(override)]
    if not distances:
        def _default_stage4_distances() -> List[float]:
            mode_label = _canonical_mode_name(str(cfg.get('pipeline', {}).get('modulation', '')))
            defaults = cfg.get('_lod_distances_default', {})
            if isinstance(defaults, dict):
                if mode_label in defaults and defaults[mode_label]:
                    return [float(v) for v in defaults[mode_label]]
                if 'ALL' in defaults and defaults['ALL']:
                    return [float(v) for v in defaults['ALL']]
            return list(DEFAULT_MODE_DISTANCES.get(mode_label, DEFAULT_MODE_DISTANCES['MoSK']))

        lod_vals = [float(d) for d in lod_distance_grid if d is not None]
        if policy in ('config', 'config_grid', 'prefer_config'):
            distances = _default_stage4_distances()
        elif policy in ('auto', 'prefer_config_if_short'):
            if len(lod_vals) < 3:
                distances = _default_stage4_distances()
            else:
                distances = lod_vals
        else:
            distances = lod_vals
    if not distances and df_lod is not None and not df_lod.empty and 'distance_um' in df_lod.columns:
        dist_vals = pd.to_numeric(df_lod['distance_um'], errors='coerce').dropna()
        distances = [float(v) for v in dist_vals.tolist()]
    if not distances:
        try:
            distances = [float(cfg['pipeline'].get('distance_um', 50.0))]
        except Exception:
            distances = [50.0]
    seen: Set[float] = set()
    ordered: List[float] = []
    for val in distances:
        key = round(float(val), 6)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(float(val))
    return ordered


def _filter_stage4_guard_values(values: Sequence[float], allow_negative: bool) -> List[float]:
    """Filter guard-factor candidates for Stage-4 (optionally remove negatives)."""
    vals = [float(v) for v in values if v is not None]
    if allow_negative:
        return vals
    return [v for v in vals if v >= 0.0]

def _downsample_guard_values(values: Sequence[float], target_count: int) -> List[float]:
    vals = [float(v) for v in values]
    if target_count <= 0 or target_count >= len(vals):
        return vals
    idxs = np.linspace(0, max(len(vals) - 1, 0), target_count)
    chosen: List[float] = []
    seen: Set[float] = set()
    for idx in idxs:
        val = float(vals[int(round(idx))])
        key = round(val, 6)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(val)
    return chosen


def _resolve_anchor_distance(
    cfg: Dict[str, Any],
    df_lod: Optional[pd.DataFrame],
    fallback_distances: Optional[Sequence[Union[int, float]]] = None,
    use_ctrl: Optional[bool] = None,
    override_keys: Sequence[str] = (),
) -> float:
    """
    Resolve a single anchor distance for stage sweeps.

    Preference order:
      1) analysis overrides (override_keys)
      2) median of LoD distances (CTRL-matched when available)
      3) median of fallback_distances (if provided)
      4) pipeline.distance_um (or 50 um)
    """
    analysis_cfg = cfg.get('analysis', {})
    for key in override_keys:
        if key not in analysis_cfg:
            continue
        try:
            candidate = float(analysis_cfg.get(key))
        except (TypeError, ValueError):
            candidate = float('nan')
        if math.isfinite(candidate):
            return candidate

    if df_lod is not None and not df_lod.empty and 'distance_um' in df_lod.columns:
        df_ref = df_lod
        if use_ctrl is not None and 'use_ctrl' in df_ref.columns:
            df_ref = df_ref[df_ref['use_ctrl'] == bool(use_ctrl)]
        dist_vals = pd.to_numeric(df_ref['distance_um'], errors='coerce').dropna()
        if not dist_vals.empty:
            return float(np.median(dist_vals.to_numpy(dtype=float)))

    if fallback_distances:
        dist_list = [float(d) for d in fallback_distances if d is not None]
        if dist_list:
            dist_list.sort()
            return float(dist_list[len(dist_list) // 2])

    try:
        return float(cfg.get('pipeline', {}).get('distance_um', 50.0))
    except Exception:
        return 50.0

# ============= TYPE DEFINITIONS =============
class CPUConfig(TypedDict):
    """Legacy view of detected performance- and efficiency-core topology."""
    p_cores_physical: List[int]
    p_cores_logical: List[int]
    e_cores_logical: List[int]
    p_core_count: int
    total_p_threads: int
    
class SleepInhibitor:
    """Cross-platform sleep inhibition for long-running simulations."""
    def __init__(self):
        self._proc = None
    def __enter__(self):
        try:
            sysname = platform.system()
            if sysname == "Windows":
                import ctypes
                ES_CONTINUOUS=0x80000000; ES_SYSTEM_REQUIRED=0x00000001; ES_AWAYMODE_REQUIRED=0x00000040; ES_DISPLAY_REQUIRED=0x00000002
                
                # Try with away mode first (preferred for background work)
                flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
                if getattr(self, '_keep_display_on', False):
                    flags |= ES_DISPLAY_REQUIRED
                
                result = ctypes.windll.kernel32.SetThreadExecutionState(flags)
                if result == 0:
                    print("⚠️  Away mode failed, trying fallback without ES_AWAYMODE_REQUIRED...")
                    # Fallback: remove away mode requirement
                    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                    if getattr(self, '_keep_display_on', False):
                        flags |= ES_DISPLAY_REQUIRED
                    result = ctypes.windll.kernel32.SetThreadExecutionState(flags)
                    
                    if result == 0:
                        print("⚠️  Sleep inhibition failed even with fallback flags")
                    else:
                        print("🛡️  Sleep inhibited (Windows fallback mode - no away mode).")
                else:
                    print("🛡️  Sleep inhibited (Windows with away mode).")
                    
            elif sysname == "Darwin":
                self._proc = subprocess.Popen(
                    ["/usr/bin/caffeinate", "-dimsu", "-w", str(os.getpid())])
                print("🛡️  Sleep inhibited via caffeinate (macOS).")
            else:
                # systemd-inhibit blocks sleep while this child lives
                self._proc = subprocess.Popen(
                    ["systemd-inhibit", "--what=idle:sleep", "--why=MC-BRIDGE run",
                     "sleep", "infinity"])
                print("🛡️  Sleep inhibited via systemd-inhibit (Linux).")
        except Exception as e:
            print(f"⚠️  Could not inhibit sleep: {e}")
        return self
        
    def __exit__(self, *exc):
        try:
            if platform.system() == "Windows":
                import ctypes
                result = ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # ES_CONTINUOUS
                if result == 0:
                    print("⚠️  Could not restore Windows power state")
        except Exception:
            pass
        try:
            if self._proc:
                self._proc.terminate()
        except Exception:
            pass

# ============= CPU DETECTION & OPTIMIZATION =============
CPU_COUNT = mp.cpu_count()
PHYSICAL_CORES = psutil.cpu_count(logical=False) or 1
# Timeout governance for hung seeds (configurable via run_master CLI)
DEFAULT_SEED_TIMEOUT_RETRIES = 2
DEFAULT_SEED_RESTART_LIMIT = 2
DEFAULT_NONLOD_WATCHDOG_SECS = 4 * 3600  # Align with run_master default (4h buffer)

CPU_BANNER_ENV = "MCVD_CPU_BANNER_SHOWN"

def _backend_cpu_profile() -> DashboardCPUProfile:
    return detect_cpu_profile()


def _intel_hybrid_p_core_profile() -> Optional[DashboardCPUProfile]:
    profile = _backend_cpu_profile()
    if "INTEL" not in profile.model_name.upper():
        return None
    if profile.p_core_threads is None:
        return None
    if not profile.p_core_cpu_ids:
        return None
    return profile


def _legacy_cpu_config() -> Optional[CPUConfig]:
    profile = _intel_hybrid_p_core_profile()
    if profile is None:
        return None

    p_core_threads = int(profile.p_core_threads or 0)
    logical_ids = list(int(cpu_id) for cpu_id in profile.p_core_cpu_ids)
    p_core_count = max(1, p_core_threads // 2) if p_core_threads > 1 else p_core_threads
    available_ids = set(range(int(profile.available_threads)))
    p_id_set = set(logical_ids)
    e_core_ids = sorted(int(cpu_id) for cpu_id in (available_ids - p_id_set))

    return CPUConfig(
        p_cores_physical=list(range(p_core_count)),
        p_cores_logical=logical_ids,
        e_cores_logical=e_core_ids,
        p_core_count=p_core_count,
        total_p_threads=p_core_threads,
    )


CPU_CONFIG: Optional[CPUConfig] = _legacy_cpu_config()


def get_optimal_workers(mode: str = "optimal") -> int:
    """Return the policy-selected outer process count for this host."""
    mode_key = "normal" if mode == "optimal" else mode
    return recommended_workers(_backend_cpu_profile(), mode_key)

def _maybe_print_cpu_banner(extreme_enabled: bool) -> None:
    """
    Emit the CPU/P-core optimization banner at most once per top-level run.
    Guarded by an env var so multiple child processes don't spam the console.
    """
    profile = _intel_hybrid_p_core_profile()
    if not extreme_enabled or profile is None:
        return
    if os.environ.get(CPU_BANNER_ENV):
        return
    cpu_name = profile.policy_display_name or profile.model_name
    print(f"🔥 {cpu_name} detected — using P-core optimized worker allocation.")
    print(f"   • P-core threads: {profile.p_core_threads}, affinity IDs: {list(profile.p_core_cpu_ids)}")
    os.environ[CPU_BANNER_ENV] = "1"

# Public name MC_BRIDGE_KEEP_CPU_AFFINITY; analysis/__init__.py mirrors it to this key.
KEEP_CPU_AFFINITY_ENV = "MCVD_KEEP_CPU_AFFINITY"


def _keep_worker_cpu_affinity(process: Any) -> bool:
    """Return True when a worker must keep the CPU affinity it started with.

    That is the case when the opt-out variable is set, or when the process was
    started on a strict subset of the logical CPUs (a job scheduler, taskset or a
    launcher wrapper chose them); P-core pinning applies only to unrestricted runs.
    """
    opt_out = os.environ.get(KEEP_CPU_AFFINITY_ENV, "").strip().lower()
    if opt_out not in ("", "0", "false", "no", "off"):
        print(f"🎯 Worker {os.getpid()}: keeping CPU affinity (MC_BRIDGE_KEEP_CPU_AFFINITY is set)")
        return True
    inherited = sorted(set(process.cpu_affinity()))
    logical_cpus = psutil.cpu_count(logical=True) or 0
    if inherited and logical_cpus and len(inherited) < logical_cpus:
        print(f"🎯 Worker {os.getpid()}: keeping inherited CPU affinity {inherited}")
        return True
    return False


def worker_init():
    """Initialize a simulation worker's debug state and optional CPU affinity."""
    global LOD_DEBUG_ENABLED
    try:
        if _env_lod_debug_enabled():
            LOD_DEBUG_ENABLED = True
    except Exception:
        pass
    profile = _intel_hybrid_p_core_profile()
    if profile is not None and os.name == "nt":
        try:
            process = psutil.Process()
            p_cores = list(profile.p_core_cpu_ids)
            
            if hasattr(process, 'cpu_affinity'):
                if _keep_worker_cpu_affinity(process):
                    return
                process.cpu_affinity(p_cores)
                pinned_cores = process.cpu_affinity()
                print(f"🎯 Worker {os.getpid()}: P-core affinity set to {pinned_cores}")
            else:
                print(f"⚠️  Worker {os.getpid()}: CPU affinity not supported on this platform")
                
        except Exception as e:
            # Graceful degradation - worker continues without affinity
            print(f"⚠️  Worker {os.getpid()}: P-core affinity failed ({e}), continuing without optimization")

# ============= PERSISTENT PROCESS POOL =============
class GlobalProcessPool:
    """Process-wide owner for reusable Monte Carlo worker pools.

    Reusing one pool avoids repeated spawn cost on Windows. A changed worker
    count replaces the pool; shutdown owns all detached child cleanup.
    """
    _instance: Optional["GlobalProcessPool"] = None
    _pool: Optional[ProcessPoolExecutor] = None
    _max_workers: Optional[int] = None
    _detached_processes: List[Any] = []
    _lock = threading.RLock()
    _shutdown_timeout_s = 60.0

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_pool(self, max_workers: Optional[int] = None, mode: str = "optimal") -> ProcessPoolExecutor:
        with self._lock:
            # If a pool already exists and caller did not request a change, keep it as-is.
            if self._pool is not None and max_workers is None:
                return t.cast(ProcessPoolExecutor, self._pool)
            if self._pool is None and self._detached_processes:
                self.shutdown(reason="new pool requested")
            # Otherwise resolve desired size; prefer the current size if present.
            resolved_workers = max_workers or (self._max_workers or get_optimal_workers(mode))
            if self._pool is None or self._max_workers != resolved_workers:
                if self._pool:
                    self.shutdown(reason="worker count changed")
                self._max_workers = resolved_workers
                self._pool = ProcessPoolExecutor(
                    max_workers=self._max_workers,
                    initializer=worker_init
                )
                print(f"🚀 Global process pool initialized with {self._max_workers} workers")
            return t.cast(ProcessPoolExecutor, self._pool)
    
    def cancel_pending(self):
        """Cancel futures that haven't started running yet."""
        with self._lock:
            pool = self._pool
            if not pool:
                return
            processes = self._pool_processes(pool)
            self._pool = None
            self._max_workers = None
            self._remember_detached_processes_locked(processes)
        try:
            # Python 3.9+: cancel queued futures
            pool.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            # Compatibility path when the platform lacks a native inhibitor API.
            pool.shutdown(wait=False)
        print("🛑 Pending futures cancelled")
            
    def force_kill(self):
        """Terminate running worker processes (last resort)."""
        with self._lock:
            pool = self._pool
            procs = self._take_detached_processes_locked()
            if pool:
                procs.extend(self._pool_processes(pool))
            if not procs:
                return
            self._pool = None
            self._max_workers = None
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        print("💥 Worker processes terminated")

    @staticmethod
    def _pool_processes(pool: Any) -> List[Any]:
        processes = getattr(pool, "_processes", None)
        if isinstance(processes, dict):
            return list(processes.values())
        if processes is None:
            return []
        try:
            return list(processes)
        except TypeError:
            return []

    def _remember_detached_processes_locked(self, processes: Sequence[Any]) -> None:
        known = {id(process) for process in self._detached_processes}
        for process in processes:
            if id(process) not in known:
                self._detached_processes.append(process)
                known.add(id(process))

    def _take_detached_processes_locked(self) -> List[Any]:
        processes = list(self._detached_processes)
        self._detached_processes.clear()
        return processes

    @staticmethod
    def _process_is_alive(process: Any) -> bool:
        is_alive = getattr(process, "is_alive", None)
        if callable(is_alive):
            try:
                return bool(is_alive())
            except Exception:
                return False
        poll = getattr(process, "poll", None)
        if callable(poll):
            try:
                return poll() is None
            except Exception:
                return False
        return False

    @staticmethod
    def _join_process(process: Any, timeout_s: float) -> None:
        timeout_s = max(0.0, float(timeout_s))
        join = getattr(process, "join", None)
        if callable(join):
            try:
                join(timeout_s)
                return
            except TypeError:
                join()
                return
            except Exception:
                return
        wait = getattr(process, "wait", None)
        if callable(wait):
            try:
                wait(timeout=timeout_s)
            except TypeError:
                try:
                    wait(timeout_s)
                except Exception:
                    pass
            except Exception:
                pass

    def _wait_for_processes(self, processes: Sequence[Any], timeout_s: float) -> List[Any]:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        alive: List[Any] = []
        for process in processes:
            remaining = max(0.0, deadline - time.monotonic())
            self._join_process(process, remaining)
            if self._process_is_alive(process):
                alive.append(process)
        return alive

    def shutdown(
        self,
        timeout_s: Optional[float] = None,
        *,
        force: bool = True,
        reason: Optional[str] = None,
    ) -> None:
        """Bounded shutdown so completed analyses cannot hang forever on pool cleanup."""
        with self._lock:
            pool = self._pool
            detached_processes = self._take_detached_processes_locked()
            if not pool and not detached_processes:
                return
            processes = detached_processes
            if pool:
                processes.extend(self._pool_processes(pool))
            self._pool = None
            self._max_workers = None

        timeout = self._shutdown_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        if pool:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)
            except Exception as exc:
                print(f"⚠️  Process pool shutdown raised {exc!r}; continuing with worker cleanup")

        alive = self._wait_for_processes(processes, timeout)
        if alive and force:
            detail = f" after {reason}" if reason else ""
            print(f"⚠️  Forcing shutdown of {len(alive)} lingering worker process(es){detail}")
            for process in alive:
                try:
                    process.terminate()
                except Exception:
                    pass
            alive = self._wait_for_processes(alive, 5.0)
            if alive:
                for process in alive:
                    kill = getattr(process, "kill", None)
                    if callable(kill):
                        try:
                            kill()
                        except Exception:
                            pass
                alive = self._wait_for_processes(alive, 2.0)

        if alive:
            print(f"⚠️  {len(alive)} worker process(es) still alive after bounded shutdown")
        print("✅ Global process pool shut down")

global_pool = GlobalProcessPool()

# ---- Cancellation: first ^C = graceful, second ^C = hard kill
CANCEL = threading.Event()

def _install_signal_handlers():
    state = {"count": 0}
    def _on_sig(_signum, _frame):
        state["count"] += 1
        if state["count"] == 1:
            print("\n^C — cancelling pending work (press Ctrl+C again to abort immediately).", flush=True)
            CANCEL.set()
            try:
                global_pool.cancel_pending()
            except Exception:
                pass
        else:
            print("\n^C again — force terminating workers.", flush=True)
            try:
                global_pool.force_kill()
            finally:
                os._exit(130)
    
    for sig in (getattr(signal, "SIGINT", None),
                getattr(signal, "SIGTERM", None),
                getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            try:
                signal.signal(sig, _on_sig)
            except Exception:
                pass

# ============= CALIBRATION CACHE =============
# Maximum calibration cache entries before cleanup (prevent memory bloat)
MAX_CACHE_SIZE = 50

calibration_cache: Dict[str, Dict[str, Union[float, List[float], str]]] = {}

_CACHE_STRIP_TOPLEVEL_KEYS: Set[str] = {
    'disable_progress',
    'progress',
    'verbose',
    '_resume_active',
    '_lod_eval_trace',
    'lod_trace',
    'actual_progress',
    'skipped_reason',
    'full_seeds',
    '_warm_lod_guess',
    '_warm_bracket_min',
    '_warm_bracket_max',
    '_sanitized_distance_freeze_cache',
    '_sanitized_freeze_cache',
}

_CACHE_STRIP_PIPELINE_KEYS: Set[str] = {
    'random_seed',
    'show_progress',
    'progress_label',
    'lod_trace',
    '_warm_lod_guess',
    '_warm_bracket_min',
    '_warm_bracket_max',
    '_lod_eval_trace',
    '_sanitized_distance_freeze_cache',
    '_sanitized_freeze_cache',
}

_CACHE_STRIP_DETECTION_KEYS: Set[str] = {
    'decision_window_policy_runtime',
    'decision_window_runtime_s',
}


def _stable_cache_token(value: Any) -> str:
    """Return a deterministic string token for cache hashing."""
    if isinstance(value, dict):
        items = (f"{k}:{_stable_cache_token(value[k])}" for k in sorted(value))
        return "{" + ",".join(items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_cache_token(v) for v in value) + "]"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Inf" if value > 0 else "-Inf"
        return f"{value:.12g}"
    if isinstance(value, (int, bool)):
        return str(int(value)) if isinstance(value, bool) else str(value)
    if value is None:
        return "None"
    return str(value)


def _noise_cache_token(cfg: Dict[str, Any]) -> str:
    """Return a deterministic token for noise/correlation cache identity."""
    noise_cfg = cfg.get('noise', {})
    payload: Dict[str, Any] = {}
    if isinstance(noise_cfg, dict):
        payload.update(noise_cfg)
    else:
        payload['noise_raw'] = noise_cfg

    pipeline_cfg = cfg.get('pipeline', {})
    if isinstance(pipeline_cfg, dict):
        rho_signal = pipeline_cfg.get('rho_signal_ctrl', pipeline_cfg.get('rho_cc_measured'))
        if rho_signal is not None:
            payload.setdefault('rho_signal_ctrl', rho_signal)
        payload['ctrl_reference_gain'] = pipeline_cfg.get('ctrl_reference_gain', 1.0)

    det_bw = cfg.get('detection_bandwidth_Hz')
    if det_bw is not None:
        payload.setdefault('detection_bandwidth_Hz', det_bw)

    sim_cfg = cfg.get('sim', {})
    if isinstance(sim_cfg, dict) and 'temperature_K' in sim_cfg:
        payload['temperature_K'] = sim_cfg.get('temperature_K')

    payload['electrical_noise_model_version'] = ELECTRICAL_NOISE_MODEL_VERSION
    payload['rng_stream_schema_version'] = RNG_STREAM_SCHEMA_VERSION

    return _stable_cache_token(payload)


def _transport_cache_token(cfg: Dict[str, Any]) -> str:
    """Return the transport, observer, release, and time-grid cache identity."""

    pipeline_cfg = cfg.get('pipeline', {})
    if not isinstance(pipeline_cfg, dict):
        pipeline_cfg = {}
    sim_cfg = cfg.get('sim', {})
    if not isinstance(sim_cfg, dict):
        sim_cfg = {}
    payload: Dict[str, Any] = {
        'transport_model_version': TRANSPORT_MODEL_VERSION,
        'transport': cfg.get('transport', {}),
        'alpha': cfg.get('alpha'),
        'clearance_rate': cfg.get('clearance_rate'),
        'burst_shape': pipeline_cfg.get('burst_shape', cfg.get('burst_shape', 'rect')),
        'T_release_ms': pipeline_cfg.get('T_release_ms', cfg.get('T_release_ms')),
        'gamma_shape_k': pipeline_cfg.get('gamma_shape_k', cfg.get('gamma_shape_k')),
        'channel_distances': pipeline_cfg.get('channel_distances', cfg.get('channel_distances')),
        'dt_s': sim_cfg.get('dt_s'),
    }
    # The engine reads the gamma scale only for the gamma profile (pipeline
    # value first, then the top level); other profiles keep their token.
    from src.mc_channel.transport import _resolve_burst_parameter, _resolve_burst_shape
    try:
        if _resolve_burst_shape(cfg) == 'gamma':
            payload['gamma_scale_theta'] = float(_resolve_burst_parameter(cfg, 'gamma_scale_theta'))
    except Exception as exc:
        payload['gamma_scale_theta'] = f"unresolved:{type(exc).__name__}"
    return _stable_cache_token(payload)


def _q_eff_policy_cache_token(cfg: Dict[str, Any]) -> str:
    return q_eff_tortuosity_policy(cfg)


def _resolved_q_eff_e(cfg: Dict[str, Any], nt_name: str, default: float = 0.0) -> float:
    return float(get_nt_params(cfg, nt_name).get("q_eff_e", default))


def _prepare_cfg_for_threshold_cache(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Strip run-only flags so logically equivalent configs share cache keys."""
    for key in list(_CACHE_STRIP_TOPLEVEL_KEYS):
        cfg.pop(key, None)

    pipeline = cfg.get('pipeline')
    if isinstance(pipeline, dict):
        for key in list(_CACHE_STRIP_PIPELINE_KEYS):
            pipeline.pop(key, None)

    detection = cfg.get('detection')
    if isinstance(detection, dict):
        for key in list(_CACHE_STRIP_DETECTION_KEYS):
            detection.pop(key, None)

    return cfg


def _resolve_calibration_enable_isi(cfg: Dict[str, Any]) -> bool:
    """Return the ISI state that threshold calibration should actually use."""
    if '_cal_enable_isi' in cfg:
        return bool(cfg.get('_cal_enable_isi'))
    return bool(cfg.get('pipeline', {}).get('enable_isi', False))


def _positive_integer_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    if isinstance(value, int):
        count = int(value)
    else:
        text = str(value).strip().replace("_", "")
        try:
            number = Decimal(text)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{name} must be a positive integer.") from exc
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"{name} must be a positive integer.")
        count = int(number)
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return count


def _resolve_calibration_isi_memory_meta(
    cfg: Dict[str, Any],
    cal_isi: Optional[bool] = None,
    decision_window_s: Optional[float] = None,
) -> Tuple[str, Optional[int]]:
    """Return a stable cache token and effective ISI history depth for calibration."""
    cal_isi = _resolve_calibration_enable_isi(cfg) if cal_isi is None else bool(cal_isi)
    if not cal_isi:
        return "off", None

    pipeline_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    auto_signature = pipeline_cfg.get('_isi_memory_auto_signature')
    auto_value = pipeline_cfg.get('_isi_memory_auto_value')
    raw_memory = pipeline_cfg.get('isi_memory_symbols')
    # As in the engine, a depth that differs from the recorded automatic value
    # counts as configured even when an automatic signature is present.
    if raw_memory is not None and (
        auto_signature is None
        or (
            auto_value is not None
            and _positive_integer_count(raw_memory, "pipeline.isi_memory_symbols")
            != _positive_integer_count(auto_value, "pipeline._isi_memory_auto_value")
        )
    ):
        memory = _positive_integer_count(raw_memory, "pipeline.isi_memory_symbols")
        return f"configured:{memory}", int(memory)

    analysis_cfg = cfg.get('analysis', {}) if isinstance(cfg.get('analysis', {}), dict) else {}
    raw_cap = pipeline_cfg.get('isi_memory_cap_symbols', analysis_cfg.get('isi_memory_cap_symbols', 60))
    cap = _positive_integer_count(raw_cap, "pipeline.isi_memory_cap_symbols")
    try:
        Ts = float(pipeline_cfg.get('symbol_period_s'))
        W = float(
            decision_window_s
            if decision_window_s is not None
            else cfg.get('detection', {}).get('decision_window_s', Ts)
        )
        distance_um = float(pipeline_cfg.get('distance_um'))
        eps = float(pipeline_cfg.get('isi_tail_eps', analysis_cfg.get('isi_tail_eps', 1e-3)))
        if not (math.isfinite(Ts) and Ts > 0 and math.isfinite(W) and W > 0 and math.isfinite(distance_um)):
            raise ValueError("non-finite ISI timing inputs")
        tail_start_k = tail_threshold_isi_memory_symbols(
            cfg,
            float(distance_um),
            float(Ts),
            float(W),
            eps=float(eps),
            max_symbols=int(cap),
        )
        memory = max(1, int(tail_start_k) - 1)
        return f"auto:{memory}:eps{eps:.3g}:cap{cap}", int(memory)
    except Exception:
        try:
            eps_token = float(pipeline_cfg.get('isi_tail_eps', analysis_cfg.get('isi_tail_eps', 1e-3)))
        except (TypeError, ValueError):
            eps_token = float('nan')
        return f"unresolved:eps{eps_token:.3g}:cap{cap}", None


def _resolve_calibration_sequence_policy(cfg: Dict[str, Any]) -> str:
    analysis_cfg = cfg.get('analysis', {}) if isinstance(cfg.get('analysis', {}), dict) else {}
    raw = analysis_cfg.get('calibration_sequence_policy', cfg.get('_cal_sequence_policy', 'auto'))
    policy = str(raw).strip().lower()
    if policy in ('block', 'const', 'constant'):
        policy = 'constant'
    if policy not in ('auto', 'mixed', 'constant'):
        policy = 'auto'
    if policy == 'auto':
        cal_isi = _resolve_calibration_enable_isi(cfg)
        binding_stateful = bool(
            cfg.get('binding', {}).get('stateful', cfg.get('pipeline', {}).get('binding_stateful', True))
        ) and cal_isi
        return 'mixed' if (cal_isi and binding_stateful) else 'constant'
    return policy

def _resolve_calibration_warmup_symbols(cfg: Dict[str, Any], symbols_per_seed: int, policy: str) -> int:
    analysis_cfg = cfg.get('analysis', {}) if isinstance(cfg.get('analysis', {}), dict) else {}
    raw = analysis_cfg.get('calibration_warmup_symbols', cfg.get('_cal_warmup_symbols', None))
    if raw is None:
        if policy != 'mixed':
            return 0
        warmup = int(round(max(0.0, 0.1 * float(symbols_per_seed))))
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 0.0
        if val < 0:
            val = 0.0
        if 0.0 < val < 1.0:
            warmup = int(round(val * float(symbols_per_seed)))
        else:
            warmup = int(round(val))
    if policy != 'mixed' and warmup > 0:
        return 0
    max_warmup = max(int(symbols_per_seed) - 1, 0)
    return min(max(warmup, 0), max_warmup)


def _calibration_window_identity(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the window that calibration runs integrate over, as the engine does."""
    probe = dict(cfg)
    for section in ('pipeline', 'detection'):  # the sections the resolution writes to
        if isinstance(cfg.get(section), dict):
            probe[section] = deepcopy(cfg[section])
    Ts = float(probe['pipeline']['symbol_period_s'])
    dt = float(probe['sim']['dt_s'])
    window_s = _resolve_calibration_window(probe, Ts)
    probe.setdefault('detection', {})['decision_window_s'] = float(window_s)
    _resolve_decision_window(probe, Ts, dt)
    detection = probe['detection']
    anchor = str(detection.get('decision_window_anchor', 'start')).strip().lower()
    if anchor == 'end':
        anchor = 'tail'
    identity: Dict[str, Any] = {
        'samples': int(detection['decision_window_samples']),
        'anchor': anchor,
    }
    if anchor == 'offset':
        identity['start_samples'] = int(detection['decision_window_start_samples'])
    return identity


_CALIBRATION_EARLY_STOP_KEYS: Tuple[str, ...] = (
    '_cal_eps_rel',
    '_cal_patience',
    '_cal_min_seeds',
    '_cal_max_seeds',
    '_cal_min_samples_per_class',
    '_cal_enable_es_mosk',
    '_cal_enable_es_hybrid',
)


def _calibration_early_stop_identity(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the early-stop settings exactly as calibrate_thresholds reads them."""
    return {
        'eps_rel': float(cfg.get('_cal_eps_rel', 0.01)),
        'patience': int(cfg.get('_cal_patience', 2)),
        'min_seeds': int(cfg.get('_cal_min_seeds', 4)),
        'max_seeds': int(cfg.get('_cal_max_seeds', 0)),
        'min_samples_per_class': int(cfg.get('_cal_min_samples_per_class', 50)),
        'enable_es_mosk': bool(cfg.get('_cal_enable_es_mosk', True)),
        'enable_es_hybrid': bool(cfg.get('_cal_enable_es_hybrid', True)),
    }


def _calibration_seed_ids(cfg: Dict[str, Any], seeds: Sequence[Any]) -> List[int]:
    """Return the seed IDs of ``seeds`` that threshold calibration can read.

    The class statistics use the first ``_cal_max_seeds`` IDs (all of them when
    it is 0) and the CSK correlation probe uses the first three.
    """
    seed_list = list(seeds)
    max_seeds = int(cfg.get('_cal_max_seeds', 0)) or len(seed_list)
    return [int(seed) for seed in seed_list[:max(max_seeds, 3)]]


_NT_IDENTITY_DEFAULTS: Dict[str, Any] = {
    'D_m2_s': None,
    'lambda': 1.0,
    'k_on_M_s': None,
    'k_off_s': None,
    'q_eff_e': None,
    'damkohler': 0.0,
}


def _calibration_engine_inputs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve, as the engine reads them, the further inputs that change calibrated statistics.

    Covered: the detector statistic (``pipeline.detector_mode``), the CSK
    receiver (``csk_dual_channel``, the combiner in use, which is
    ``csk_selected_combiner`` when set, its leakage, ``csk_tail_fraction``),
    the optional ISI equalizer, the exact operating point (symbol period,
    distance, molecules per symbol) and channel distances, the transport
    physics (``alpha`` and ``clearance_rate``, top level or ``sim``), the
    parameters of every neurotransmitter including CTRL, the OECT gain, channel
    resistance and resolved DC current, and the settings that change what the
    threshold file stores besides the thresholds (``_ctrl_auto`` and its
    limits, ``_rho_cc_floor``, ``pipeline._use_measured_rho``).
    """
    from src.constants import resolve_transport_physics
    from src.mc_receiver.config_utils import resolve_oect_dc_current
    from src.pipeline import _resolve_channel_distances_m

    def _resolved(resolve: Callable[[], Any], raw: Any) -> Any:
        try:
            return resolve()
        except Exception as exc:
            return f"unresolved:{type(exc).__name__}:{_stable_cache_token(raw)}"

    pipeline_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    oect_cfg = cfg.get('oect', {}) if isinstance(cfg.get('oect', {}), dict) else {}
    nts = cfg.get('neurotransmitters', {}) if isinstance(cfg.get('neurotransmitters', {}), dict) else {}

    def _detector_mode() -> str:
        mode = str(pipeline_cfg.get('detector_mode', 'zscore')).lower()
        return mode if mode in ('zscore', 'raw', 'whitened') else 'zscore'

    def _combiner() -> Dict[str, Any]:
        combiner = str(pipeline_cfg.get('csk_selected_combiner', pipeline_cfg.get('csk_combiner', 'zscore')))
        entry: Dict[str, Any] = {'combiner': combiner}
        if combiner == 'leakage':
            entry['leakage_frac'] = float(pipeline_cfg.get('csk_leakage_frac', 0.0))
        return entry

    def _equalizer() -> Any:
        if not pipeline_cfg.get('enable_isi_equalizer', False):
            return False
        return {
            'taps': pipeline_cfg.get('isi_equalizer_taps', 3),
            'alpha': pipeline_cfg.get('isi_equalizer_alpha', 0.1),
        }

    def _neurotransmitter(name: Any) -> Dict[str, Any]:
        params = get_nt_params(cfg, name)
        return {field: params.get(field, default) for field, default in _NT_IDENTITY_DEFAULTS.items()}

    def _oect() -> Dict[str, Any]:
        gm = float(oect_cfg.get('gm_S', 0.005))
        current = resolve_oect_dc_current(
            oect_cfg,
            gm_S=gm,
            default_v_g_bias_V=float(oect_cfg.get('V_g_bias_V', -0.2)),
        )
        return {
            'gm_S': gm,
            'C_tot_F': float(oect_cfg.get('C_tot_F', 5e-8)),
            'R_ch_Ohm': float(oect_cfg.get('R_ch_Ohm', 100.0)),
            'I_dc_A': float(current.resolved_A),
            'I_dc_mode': str(current.mode),
        }

    def _ctrl_auto() -> Any:
        if not bool(cfg.get('_ctrl_auto', False)):
            return False
        return {
            'rho_min_abs': float(cfg.get('_ctrl_auto_rho_min_abs', 0.10)),
            'min_gain_db': float(cfg.get('_ctrl_auto_min_gain_db', 0.0)),
        }

    return {
        'detector_mode': _resolved(_detector_mode, pipeline_cfg.get('detector_mode')),
        'csk_dual_channel': bool(pipeline_cfg.get('csk_dual_channel', True)),
        'csk_combiner': _resolved(_combiner, {
            key: pipeline_cfg.get(key) for key in ('csk_selected_combiner', 'csk_combiner', 'csk_leakage_frac')
        }),
        'csk_tail_fraction': _resolved(
            lambda: min(max(float(pipeline_cfg.get('csk_tail_fraction', 1.0)), 0.1), 1.0),
            pipeline_cfg.get('csk_tail_fraction'),
        ),
        'isi_equalizer': _equalizer(),
        'operating_point': {
            key: _resolved(lambda key=key: float(convert_to_numeric(pipeline_cfg.get(key))), pipeline_cfg.get(key))
            for key in ('symbol_period_s', 'distance_um', 'Nm_per_symbol')
        },
        'channel_distances_m': _resolved(lambda: _resolve_channel_distances_m(cfg), {
            'pipeline': pipeline_cfg.get('channel_distances'), 'top': cfg.get('channel_distances'),
        }),
        'transport_physics': _resolved(lambda: resolve_transport_physics(cfg), {
            'alpha': cfg.get('alpha'), 'clearance_rate': cfg.get('clearance_rate'), 'sim': cfg.get('sim'),
        }),
        'neurotransmitters': {
            str(name): _resolved(lambda name=name: _neurotransmitter(name), nts.get(name))
            for name in sorted(nts, key=str)
        },
        'oect': _resolved(_oect, oect_cfg),
        'ctrl_auto': _resolved(_ctrl_auto, {
            key: cfg.get(key) for key in ('_ctrl_auto', '_ctrl_auto_rho_min_abs', '_ctrl_auto_min_gain_db')
        }),
        'rho_cc_floor': _resolved(lambda: float(cfg.get('_rho_cc_floor', 0.2)), cfg.get('_rho_cc_floor')),
        'use_measured_rho': bool(pipeline_cfg.get('_use_measured_rho', True)),
    }


def _calibration_identity_token(cfg: Dict[str, Any], seeds: Optional[Sequence[Any]] = None) -> str:
    """Return a short hash of the resolved inputs that change calibrated statistics.

    The token covers the per-channel site counts, the binding mode, the
    Damkohler factors, the molecular-noise and deterministic flags, the engine
    warm-up, the decision window used by calibration runs, the early-stop
    settings of calibration (``_cal_eps_rel``, ``_cal_patience``,
    ``_cal_min_seeds``, ``_cal_max_seeds``, ``_cal_min_samples_per_class``,
    ``_cal_enable_es_mosk``, ``_cal_enable_es_hybrid``), the inputs resolved by
    ``_calibration_engine_inputs``, and, when ``seeds`` is given, the
    calibration seed IDs that calibration reads from it.
    Site counts and the window are resolved with the engine's own functions,
    so equivalent spellings of one configuration share a token. A value that
    cannot be resolved enters the token through its raw configuration text.
    """
    def _resolved(resolve: Callable[[], Any], raw: Any) -> Any:
        try:
            return resolve()
        except Exception as exc:
            return f"unresolved:{type(exc).__name__}:{_stable_cache_token(raw)}"

    def _count(value: Any) -> int:
        number = Decimal(str(value).strip().replace('_', ''))
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError("not an integer")
        return int(number)

    pipeline_cfg = cfg.get('pipeline', {}) if isinstance(cfg.get('pipeline', {}), dict) else {}
    binding_cfg = cfg.get('binding', {}) if isinstance(cfg.get('binding', {}), dict) else {}
    nts = cfg.get('neurotransmitters', {}) if isinstance(cfg.get('neurotransmitters', {}), dict) else {}
    site_raw = {'N_apt': cfg.get('N_apt'), 'binding': binding_cfg}
    # The engine gives the CTRL channel sites only through binding.N_sites_ctrl.
    ctrl_cfg = dict(cfg)
    ctrl_cfg['N_apt'] = 0
    warmup_raw = pipeline_cfg.get('warmup_symbols')
    payload: Dict[str, Any] = {
        'sites': {
            'DA': _resolved(lambda: _resolve_site_count(cfg, 'DA'), site_raw),
            'SERO': _resolved(lambda: _resolve_site_count(cfg, 'SERO'), site_raw),
            'CTRL': _resolved(lambda: _resolve_site_count(ctrl_cfg, 'CTRL'), site_raw),
        },
        'binding_mode': _resolved(lambda: _binding_mode(cfg), binding_cfg.get('mode')),
        'damkohler': {
            str(name): _resolved(
                lambda params=params: float(convert_to_numeric(params.get('damkohler', 0.0))),
                params.get('damkohler'),
            )
            for name, params in sorted(nts.items(), key=lambda item: str(item[0]))
            if isinstance(params, dict)
        },
        'enable_molecular_noise': bool(pipeline_cfg.get('enable_molecular_noise', True)),
        'deterministic_mode': deterministic_mode_enabled(cfg),
        'warmup_symbols': 0 if warmup_raw is None else _resolved(lambda: _count(warmup_raw), warmup_raw),
        'window': _resolved(lambda: _calibration_window_identity(cfg), cfg.get('detection')),
        # Early-stop settings decide how many seeds enter the class statistics.
        'early_stop': _resolved(lambda: _calibration_early_stop_identity(cfg), {
            key: cfg.get(key) for key in _CALIBRATION_EARLY_STOP_KEYS
        }),
        'engine_inputs': _calibration_engine_inputs(cfg),
    }
    if seeds is not None:
        payload['calibration_seeds'] = _calibration_seed_ids(cfg, seeds)
    return hashlib.sha1(_stable_cache_token(payload).encode('utf-8')).hexdigest()[:10]


def get_cache_key(cfg: Dict[str, Any], seeds: Optional[Sequence[Any]] = None) -> str:
    """Build the detector-calibration cache identity for a resolved config.

    Add every option that changes class statistics, threshold ordering, or noise
    policy here before exposing it as a scientific configuration parameter.
    """
    def _nt_pair_fp(cfg: Dict[str, Any]) -> str:
        # compact hash of the DA/SERO parameter tuples so cache respects pair identity
        def pick(name: str):
            nt = cfg['neurotransmitters'][name]
            return (
                float(nt.get('k_on_M_s', 0.0)),
                float(nt.get('k_off_s', 0.0)),
                _resolved_q_eff_e(cfg, name),
                float(nt.get('D_m2_s', 0.0)),
                float(nt.get('lambda', 1.0)),
            )
        raw = repr((_q_eff_policy_cache_token(cfg), pick('DA'), pick('SERO'))).encode()
        return hashlib.sha1(raw).hexdigest()[:8]

    def _qeff_signs(cfg: Dict[str, Any]) -> str:
        q_da = _resolved_q_eff_e(cfg, 'DA')
        q_se = _resolved_q_eff_e(cfg, 'SERO')
        s_da = 1 if q_da > 0 else -1 if q_da < 0 else 0
        s_se = 1 if q_se > 0 else -1 if q_se < 0 else 0
        return f"{s_da}:{s_se}"

    # Decision window intended for calibration (will be Ts in calibration)
    dw = None
    try:
        dw = float(cfg.get('detection', {}).get('decision_window_s',
                   cfg['pipeline'].get('symbol_period_s', float('nan'))))
    except Exception:
        dw = cfg['pipeline'].get('symbol_period_s', None)

    oect_token = _stable_cache_token(cfg.get('oect', {}))
    corr_mode = _get_correlation_mode(cfg)
    noise_token = _noise_cache_token(cfg)
    transport_token = _transport_cache_token(cfg)

    cal_isi = _resolve_calibration_enable_isi(cfg)
    binding_stateful = bool(
        cfg.get('binding', {}).get('stateful', cfg.get('pipeline', {}).get('binding_stateful', True))
    ) and cal_isi
    cal_isi_memory_token, _cal_isi_memory_symbols = _resolve_calibration_isi_memory_meta(cfg, cal_isi, dw)
    cal_seq_policy = _resolve_calibration_sequence_policy(cfg)
    cal_symbols = int(cfg.get('_cal_symbols_per_seed', 100))
    cal_warmup = _resolve_calibration_warmup_symbols(cfg, cal_symbols, cal_seq_policy)
    key_params = [
        cfg['pipeline'].get('modulation'),
        cfg['pipeline'].get('Nm_per_symbol'),
        cfg['pipeline'].get('distance_um'),
        cfg['pipeline'].get('symbol_period_s'),
        dw,  # The integration window changes the calibrated statistic.
        cal_isi,  # distinguish ISI-aware vs ISI-off calibration caches
        binding_stateful,  # binding state carryover alters calibration stats
        cal_isi_memory_token,
        cal_seq_policy,
        cal_symbols,
        cal_warmup,
        cfg['pipeline'].get('csk_levels'),
        cfg['pipeline'].get('csk_target_channel'),
        cfg['pipeline'].get('csk_level_scheme', 'uniform'),
        cfg['pipeline'].get('guard_factor', 0.0),
        bool(cfg['pipeline'].get('use_control_channel', True)),
        cfg['pipeline'].get('channel_profile', 'tri'),
        _q_eff_policy_cache_token(cfg),
        _nt_pair_fp(cfg),
        _qeff_signs(cfg),  # Charge polarity changes the decision ordering.
        cfg['pipeline'].get('csk_combiner', 'zscore'),
        cfg['pipeline'].get('csk_leakage_frac', 0.0),
        oect_token,  # ensure device parameters are part of the cache identity
        corr_mode,
        noise_token,
        transport_token,
        _calibration_identity_token(cfg, seeds),
        THRESHOLD_SCHEMA_TAG,
    ]
    token = "::".join(_stable_cache_token(p) for p in key_params)
    return hashlib.sha1(token.encode('utf-8')).hexdigest()

def _threshold_identity_digest(identity: str) -> str:
    return hashlib.sha1(identity.encode('utf-8')).hexdigest()[:16]


def _thresholds_filename(cfg: Dict[str, Any], seeds: Optional[Sequence[Any]] = None) -> Path:
    """
    Build a short threshold file name: modulation, Nm, distance, symbol period
    and transport model version for reading, then a hash of the complete file
    identity, which the file also stores and which is compared on load.
    """
    pipeline_cfg = cfg['pipeline']
    mode = str(pipeline_cfg.get('modulation', 'unknown')).lower()
    nm = pipeline_cfg.get('Nm_per_symbol', None)
    dist = pipeline_cfg.get('distance_um', None)
    Ts = pipeline_cfg.get('symbol_period_s', None)
    parts = [f"thresholds_{mode}"]
    if nm is not None:   parts.append(f"Nm{float(nm):.0f}")
    if dist is not None: parts.append(f"d{float(dist):.0f}um")
    if Ts is not None:   parts.append(f"Ts{float(Ts):.3g}")
    parts.append(TRANSPORT_MODEL_VERSION)
    parts.append(_threshold_identity_digest(_threshold_file_identity(cfg, seeds)))
    return project_root / "results" / "data" / ("_".join(parts) + ".json")


def _threshold_file_identity(cfg: Dict[str, Any], seeds: Optional[Sequence[Any]] = None) -> str:
    """
    Return the complete identity that keeps thresholds of incompatible sweeps apart.
    """
    def _nt_pair_fingerprint(cfg):
        def pick(nt):
            name = 'DA' if nt is g else 'SERO'
            return (
                float(nt.get('k_on_M_s', 0.0)),
                float(nt.get('k_off_s', 0.0)),
                _resolved_q_eff_e(cfg, name),
                float(nt.get('D_m2_s', 0.0)),
                float(nt.get('lambda', 1.0)),
            )
        g = cfg['neurotransmitters']['DA']
        b = cfg['neurotransmitters']['SERO']
        raw = repr((_q_eff_policy_cache_token(cfg), pick(g), pick(b))).encode()
        return hashlib.sha1(raw).hexdigest()[:8]
    
    def _nt_pair_label(cfg):
        g = cfg['neurotransmitters']['DA']; b = cfg['neurotransmitters']['SERO']
        name_g = str(g.get('name', 'DA')); name_b = str(b.get('name', 'SERO'))
        base = f"{name_g}-{name_b}".lower().replace(' ', '')
        return base

    mode = str(cfg['pipeline'].get('modulation', 'unknown')).lower()
    Ts = cfg['pipeline'].get('symbol_period_s', None)
    dist = cfg['pipeline'].get('distance_um', None)
    nm = cfg['pipeline'].get('Nm_per_symbol', None)
    oect_cfg = cfg.get('oect', {})
    lvl = cfg['pipeline'].get('csk_level_scheme', 'uniform')
    profile = cfg['pipeline'].get('channel_profile', 'tri')
    tgt = cfg['pipeline'].get('csk_target_channel', '')
    M   = cfg['pipeline'].get('csk_levels', None)
    gf  = cfg['pipeline'].get('guard_factor', None)
    corr_mode = _get_correlation_mode(cfg)
    # Decision window intended for calibration
    win = cfg.get('detection', {}).get('decision_window_s', Ts)

    def _fmt_oect(val: Any) -> Optional[str]:
        try:
            return f"{float(val):.3g}"
        except (TypeError, ValueError):
            return None

    cal_isi = _resolve_calibration_enable_isi(cfg)
    binding_stateful = bool(
        cfg.get('binding', {}).get('stateful', cfg.get('pipeline', {}).get('binding_stateful', True))
    ) and cal_isi
    cal_isi_memory_token, _cal_isi_memory_symbols = _resolve_calibration_isi_memory_meta(cfg, cal_isi, win)
    cal_seq_policy = _resolve_calibration_sequence_policy(cfg)
    cal_symbols = int(cfg.get('_cal_symbols_per_seed', 100))
    cal_warmup = _resolve_calibration_warmup_symbols(cfg, cal_symbols, cal_seq_policy)
    parts = [f"thresholds_{mode}", _nt_pair_label(cfg)]
    parts.append(f"qpol{_q_eff_policy_cache_token(cfg)}")
    parts.append(f"pair{_nt_pair_fingerprint(cfg)}")
    parts.append(THRESHOLD_SCHEMA_TAG)
    parts.append(TRANSPORT_MODEL_VERSION)
    transport_hash = hashlib.sha1(_transport_cache_token(cfg).encode("utf-8")).hexdigest()[:8]
    parts.append(f"transport{transport_hash}")
    parts.append(f"id{_calibration_identity_token(cfg, seeds)}")
    if Ts is not None:   parts.append(f"Ts{float(Ts):.3g}")
    if win is not None:  parts.append(f"win{float(win):.3g}")
    parts.append(f"calisi{int(cal_isi)}")
    parts.append(f"bst{int(binding_stateful)}")
    parts.append(f"isiK{_stable_cache_token(cal_isi_memory_token).replace(':', '-')}")
    parts.append(f"calpol{cal_seq_policy}")
    parts.append(f"caln{int(cal_symbols)}")
    parts.append(f"calwu{int(cal_warmup)}")
    if dist is not None: parts.append(f"d{float(dist):.0f}um")
    if nm is not None:   parts.append(f"Nm{float(nm):.0f}")
    if tgt:              parts.append(f"tgt{tgt}")
    if lvl:              parts.append(f"lvl{lvl}")
    if mode.startswith("csk") and M is not None:
        parts.append(f"M{int(M)}")
    if gf is not None:   parts.append(f"gf{float(gf):.3g}")
    cmb = cfg['pipeline'].get('csk_combiner', 'zscore')
    parts.append(f"cmb{cmb}")
    lf = cfg['pipeline'].get('csk_leakage_frac', None)
    if cmb == 'leakage' and lf is not None:
        parts.append(f"leak{float(lf):.3g}")
    parts.append(f"corr{corr_mode}")
    noise_token = _noise_cache_token(cfg)
    noise_hash = hashlib.sha1(noise_token.encode("utf-8")).hexdigest()[:8]
    parts.append(f"noise{noise_hash}")
    gm_tok = _fmt_oect(oect_cfg.get('gm_S'))
    if gm_tok:
        parts.append(f"gm{gm_tok}")
    c_tot_tok = _fmt_oect(oect_cfg.get('C_tot_F'))
    if c_tot_tok:
        parts.append(f"C{c_tot_tok}F")
    r_ch_tok = _fmt_oect(oect_cfg.get('R_ch_Ohm'))
    if r_ch_tok:
        parts.append(f"Rch{r_ch_tok}")
    i_dc_tok = _fmt_oect(oect_cfg.get('I_dc_A'))
    if i_dc_tok:
        parts.append(f"Idc{i_dc_tok}")
    v_g_tok = _fmt_oect(oect_cfg.get('V_g_bias_V'))
    if v_g_tok:
        parts.append(f"Vg{v_g_tok}")
    ctrl = 'wctrl' if bool(cfg['pipeline'].get('use_control_channel', True)) else 'noctrl'
    parts.append(f"profile{profile}")
    parts.append(ctrl)
    return "_".join(parts)

def run_sequence_wrapper(cfg: Dict[str, Any], seed: int, attach_isi_meta: bool = False) -> Optional[Dict[str, Any]]:
    """
    Wrapper around run_sequence to handle configuration validation and threshold management.
    """
    from src.pipeline import run_sequence
    
    if cfg['pipeline']['modulation'].startswith('CSK'):
        current_M = int(cfg['pipeline'].get('csk_levels', 4))
        current_target = cfg['pipeline'].get('csk_target_channel', 'DA')
        current_combiner = cfg['pipeline'].get('csk_combiner', 'zscore')
        should_preserve = False

        if '_resume_active' in cfg and cfg['_resume_active']:
            threshold_key = f'csk_thresholds_{current_target.lower()}'
            cached_thresholds = cfg['pipeline'].get(threshold_key, [])
            if (isinstance(cached_thresholds, list) and 
                len(cached_thresholds) == (current_M - 1)):
                cache_meta = cfg.get('_threshold_cache_meta', {})
                if (cache_meta.get('M') == current_M and
                    cache_meta.get('target_channel') == current_target and
                    cache_meta.get('combiner') == current_combiner):
                    should_preserve = True

        if not should_preserve:
            keys_to_clear = [k for k in cfg['pipeline'].keys() if k.startswith('csk_thresholds_')]
            for key in keys_to_clear:
                if key in cfg['pipeline']:
                    del cfg['pipeline'][key]
                    print(f"🧹 Cleared stale threshold key: {key}")
            if 'csk_thresholds_increasing' in cfg['pipeline']:
                del cfg['pipeline']['csk_thresholds_increasing']
            if '_threshold_cache_meta' in cfg:
                del cfg['_threshold_cache_meta']

    if attach_isi_meta:
        cfg['collect_isi_metrics'] = True
    
    reject_engine_warmup_symbols(cfg)
    return run_sequence(cfg)

def _persist_threshold_payload(threshold_file: Path,
                               thresholds: Dict[str, Any],
                               meta_payload: Dict[str, Any],
                               verbose: bool = False) -> None:
    """
    Atomically write threshold payload to disk (JSON-safe, keeps __meta__).
    """
    try:
        threshold_file.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {}
        for k, v in thresholds.items():
            if isinstance(v, np.ndarray):
                payload[k] = v.tolist()
            elif isinstance(v, (np.integer, np.floating)):
                payload[k] = float(v)
            elif isinstance(v, list):
                payload[k] = [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in v]
            else:
                payload[k] = v
        payload["__meta__"] = meta_payload
        tmp_file = threshold_file.with_suffix('.tmp')
        with open(tmp_file, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_file, threshold_file)
        if verbose:
            print(f"💾 Saved thresholds to {threshold_file}")
    except Exception as e:
        logger.warning(
            "Threshold cache file not saved: %s (%s: %s); the thresholds are kept in the memory cache only.",
            threshold_file,
            type(e).__name__,
            e,
        )


def calibrate_thresholds(cfg: Dict[str, Any], seeds: List[int], recalibrate: bool = False,
                         save_to_file: bool = True, verbose: bool = False) -> Dict[str, Union[float, List[float], str]]:
    """
    Calibrate detector thresholds for the selected runtime ISI state.

    Set top-level _cal_enable_isi explicitly only for expert ablations that need
    to decouple the calibration channel from the simulated receiver channel.
    Returns thresholds dict. Incorporates robust cache compatibility, finite filtering, and optional
    early-stop for MoSK/Hybrid.
    """
    cfg = deepcopy(cfg)
    pipeline_clean = cfg.setdefault('pipeline', {})
    pipeline_clean.pop('_frozen_noise', None)
    cfg.pop('_prefer_distance_freeze', None)

    mode = cfg['pipeline']['modulation']
    detector_mode = str(cfg['pipeline'].get('detector_mode', 'zscore')).lower()
    if detector_mode not in ('zscore', 'raw', 'whitened'):
        detector_mode = 'zscore'
    threshold_file = _thresholds_filename(cfg, seeds)
    threshold_identity = _threshold_file_identity(cfg, seeds)

    # ---------- small helpers ----------
    def _fingerprint_nt_pair(c: Dict[str, Any]) -> str:
        def pick(name: str):
            nt = c['neurotransmitters'][name]
            return (
                float(nt.get('k_on_M_s', 0.0)),
                float(nt.get('k_off_s', 0.0)),
                _resolved_q_eff_e(c, name),
                float(nt.get('D_m2_s', 0.0)),
                float(nt.get('lambda', 1.0)),
            )
        raw = repr((_q_eff_policy_cache_token(c), pick('DA'), pick('SERO'))).encode()
        return hashlib.sha1(raw).hexdigest()[:8]

    def _qeff_signs(c: Dict[str, Any]) -> Tuple[int, int]:
        q_da = _resolved_q_eff_e(c, 'DA')
        q_se = _resolved_q_eff_e(c, 'SERO')
        s_da = 1 if q_da > 0 else -1 if q_da < 0 else 0
        s_se = 1 if q_se > 0 else -1 if q_se < 0 else 0
        return s_da, s_se

    def _clean(vals: List[float]) -> List[float]:
        out: List[float] = []
        for x in vals:
            try:
                xf = float(x)
            except Exception:
                continue
            if np.isfinite(xf):
                out.append(xf)
        return out

    collect_trace = bool(cfg.get('analysis', {}).get('store_calibration_stats', False))
    calibration_trace: Dict[str, Dict[str, Any]] = {} if collect_trace else {}
    cal_symbols_per_seed = int(cfg.get('_cal_symbols_per_seed', 100))
    cal_seq_policy = _resolve_calibration_sequence_policy(cfg)
    cal_warmup_symbols = _resolve_calibration_warmup_symbols(cfg, cal_symbols_per_seed, cal_seq_policy)
    use_mixed_cal = cal_seq_policy == 'mixed'
    quick_rho_cc_measured = np.nan
    calibration_failures: List[BaseException] = []

    def _raise_no_samples(class_labels: List[str]) -> None:
        message = (
            f"{mode} threshold calibration collected no finite samples for "
            + ", ".join(class_labels)
            + f" (calibration seeds: {list(seeds[:max_seeds])}); no threshold is returned."
        )
        if calibration_failures:
            last = calibration_failures[-1]
            raise RuntimeError(
                f"{message} {len(calibration_failures)} calibration run(s) failed; "
                f"last error: {type(last).__name__}: {last}"
            ) from last
        raise RuntimeError(message)

    def _accumulate_trace(mode_key: str, symbol_key: Union[int, str], result: Optional[Dict[str, Any]]) -> None:
        if not collect_trace or not result:
            return
        symbol_map = calibration_trace.setdefault(mode_key, {})
        entry = symbol_map.setdefault(str(symbol_key), {})
        detector_mode_local = str(result.get('detector_mode', cfg['pipeline'].get('detector_mode', 'zscore'))).lower()
        entry.setdefault('detector_mode', detector_mode_local)

        def _extend_entry(key: str, values: Iterable[Any]) -> None:
            existing = entry.setdefault(key, [])
            for val in values:
                try:
                    fv = float(val)
                except Exception:
                    continue
                if np.isfinite(fv):
                    existing.append(fv)

        for key in ('q_values', 'raw_stats', 'whitened_stats', 'zscore_stats'):
            if key in result:
                _extend_entry(key, result[key])

        if 'aux_q' in result:
            aux_list = entry.setdefault('aux_q', [])
            aux_list.extend([[float(a), float(b)] for a, b in result['aux_q']])

        if 'channel_integrals' in result:
            ci_dest = entry.setdefault('channel_integrals', {})
            channel_integrals = result['channel_integrals']
            for ci_key, pairs in channel_integrals.items():
                dest = ci_dest.setdefault(ci_key, [])
                dest.extend([[float(a), float(b)] for a, b in pairs])

    def _run_mixed_calibration(cal_cfg_seed: Dict[str, Any],
                               mode_key: str,
                               symbols: Sequence[int],
                               seed_val: int) -> Optional[Dict[str, Any]]:
        total_len = int(cal_symbols_per_seed + cal_warmup_symbols)
        if total_len <= 0:
            return None
        rng_seq = np.random.default_rng(int(seed_val) + 1337)
        seq = _balanced_symbol_sequence(symbols, total_len, rng_seq)
        if not seq:
            return None
        cal_cfg_local = deepcopy(cal_cfg_seed)
        cal_cfg_local['pipeline']['random_seed'] = int(seed_val)
        return run_calibration_symbols(
            cal_cfg_local,
            int(seq[0]),
            mode=mode_key,
            num_symbols=total_len,
            tx_symbols=seq,
            warmup_symbols=cal_warmup_symbols,
            return_by_symbol=True,
            failures=calibration_failures,
        )

    # ---------- try cache unless recalibrate ----------
    if threshold_file.exists() and not recalibrate and save_to_file:
        try:
            try:
                with open(threshold_file, 'r', encoding='utf-8') as f:
                    cached = json.load(f)
            except Exception as exc:
                _quarantine_runtime_artifact(threshold_file, "corrupt_threshold_cache", exc)
                raise
            meta = cached.get("__meta__", cached.get("_metadata", {})) or {}
            if verbose:
                print(f"📁 Loaded cached thresholds from {threshold_file}")

            # Compatibility checks (invalidate on any mismatch)
            if str(meta.get('version', '')) != THRESHOLD_SCHEMA_TAG:
                if verbose: print("  ↪︎ cache invalid: threshold schema mismatch")
                raise RuntimeError("cache: threshold schema mismatch")
            if str(meta.get('calibration_identity_token', '')) != _calibration_identity_token(cfg, seeds):
                if verbose: print("  ↪︎ cache invalid: calibration identity mismatch")
                raise RuntimeError("cache: calibration_identity_token mismatch")
            if str(meta.get('threshold_file_identity', '')) != threshold_identity:
                if verbose: print("  ↪︎ cache invalid: threshold file identity mismatch")
                raise RuntimeError("cache: threshold_file_identity mismatch")
            want_use_ctrl = bool(cfg['pipeline'].get('use_control_channel', True))
            have_use_ctrl = bool(meta.get('use_ctrl', want_use_ctrl))
            if have_use_ctrl != want_use_ctrl:
                if verbose: print("  ↪︎ cache invalid: CTRL mismatch")
                raise RuntimeError("cache: use_ctrl mismatch")

            cached_mode = str(meta.get('detector_mode', 'zscore')).lower()
            if cached_mode not in ('zscore', 'raw', 'whitened'):
                cached_mode = 'zscore'
            if cached_mode != detector_mode:
                if verbose: print("  ↪︎ cache invalid: detector mode mismatch")
                raise RuntimeError("cache: detector_mode mismatch")
            if str(meta.get('transport_model_version', '')) != TRANSPORT_MODEL_VERSION:
                if verbose: print("  ↪︎ cache invalid: transport model mismatch")
                raise RuntimeError("cache: transport_model_version mismatch")
            if str(meta.get('transport_cache_token', '')) != _transport_cache_token(cfg):
                if verbose: print("  ↪︎ cache invalid: transport configuration mismatch")
                raise RuntimeError("cache: transport_cache_token mismatch")
            if str(meta.get('electrical_noise_model_version', '')) != ELECTRICAL_NOISE_MODEL_VERSION:
                if verbose: print("  ↪︎ cache invalid: electrical-noise model mismatch")
                raise RuntimeError("cache: electrical_noise_model_version mismatch")
            if str(meta.get('rng_stream_schema_version', '')) != RNG_STREAM_SCHEMA_VERSION:
                if verbose: print("  ↪︎ cache invalid: RNG stream schema mismatch")
                raise RuntimeError("cache: rng_stream_schema_version mismatch")
            if str(meta.get('noise_cache_token', '')) != _noise_cache_token(cfg):
                if verbose: print("  ↪︎ cache invalid: noise configuration mismatch")
                raise RuntimeError("cache: noise_cache_token mismatch")
            want_cal_isi = _resolve_calibration_enable_isi(cfg)
            have_cal_isi = bool(meta.get('calibration_enable_isi', want_cal_isi))
            if have_cal_isi != want_cal_isi:
                if verbose: print("  ↪︎ cache invalid: calibration ISI mismatch")
                raise RuntimeError("cache: calibration ISI mismatch")

            # NT pair + q_eff signs
            if meta.get('nt_pair_fp') != _fingerprint_nt_pair(cfg):
                if verbose: print("  ↪︎ cache invalid: NT pair fingerprint mismatch")
                raise RuntimeError("cache: nt_pair_fp mismatch")
            s_da, s_se = _qeff_signs(cfg)
            if tuple(meta.get('q_eff_signs', (s_da, s_se))) != (s_da, s_se):
                if verbose: print("  ↪︎ cache invalid: q_eff sign mismatch")
                raise RuntimeError("cache: q_eff_signs mismatch")
            cached_policy = str(meta.get('calibration_sequence_policy', '')).strip().lower()
            if cached_policy:
                if cached_policy != cal_seq_policy:
                    if verbose: print("  ↪︎ cache invalid: calibration sequence policy mismatch")
                    raise RuntimeError("cache: calibration_sequence_policy mismatch")
            elif cal_seq_policy != 'constant':
                if verbose: print("  ↪︎ cache invalid: calibration policy missing")
                raise RuntimeError("cache: calibration_sequence_policy missing")
            cached_warmup = meta.get('calibration_warmup_symbols', None)
            if cached_warmup is not None:
                try:
                    cached_warmup_int = int(cached_warmup)
                except Exception:
                    cached_warmup_int = -1
                if cached_warmup_int != cal_warmup_symbols:
                    if verbose: print("  ↪︎ cache invalid: calibration warmup mismatch")
                    raise RuntimeError("cache: calibration_warmup_symbols mismatch")
            elif cal_warmup_symbols > 0:
                if verbose: print("  ↪︎ cache invalid: calibration warmup missing")
                raise RuntimeError("cache: calibration_warmup_symbols missing")

            # Mode-specific checks
            tgt: str = ""
            if mode.startswith("CSK"):
                M = int(cfg['pipeline'].get('csk_levels', 4))
                tgt = str(cfg['pipeline'].get('csk_target_channel', 'DA')).upper()
                comb = str(cfg['pipeline'].get('csk_combiner', 'zscore'))
                leak = float(cfg['pipeline'].get('csk_leakage_frac', 0.0))
                if meta.get('M') != M or meta.get('target') != tgt:
                    if verbose: print("  ↪︎ cache invalid: CSK M/target mismatch")
                    raise RuntimeError("cache: M/target mismatch")
                if meta.get('combiner') != comb or abs(float(meta.get('leakage_frac', 0.0)) - leak) > 1e-12:
                    if verbose: print("  ↪︎ cache invalid: CSK combiner/leakage mismatch")
                    raise RuntimeError("cache: combiner/leakage mismatch")
                # enforce M−1 thresholds length
                key = f"csk_thresholds_{tgt.lower()}"
                tau = cached.get(key, [])
                if not isinstance(tau, list) or len(tau) != (M - 1):
                    if verbose: print("  ↪︎ cache invalid: CSK threshold length mismatch")
                    raise RuntimeError("cache: csk threshold length mismatch")

            # Window guard
            Ts_now = float(cfg['pipeline'].get('symbol_period_s', float('nan')))
            try:
                expected_win = _resolve_calibration_window(cfg, Ts_now)
            except Exception:
                expected_win = Ts_now
            if not np.isfinite(expected_win) or expected_win <= 0:
                expected_win = Ts_now
            win_used = float(meta.get('decision_window_used', expected_win))
            if not np.isfinite(win_used) or abs(win_used - expected_win) > 1e-9:
                if verbose: print("  ↪︎ cache invalid: decision window mismatch")
                raise RuntimeError("cache: decision window mismatch")
            expected_isi_token, _expected_isi_memory = _resolve_calibration_isi_memory_meta(
                cfg,
                want_cal_isi,
                expected_win,
            )
            cached_isi_token = str(meta.get('calibration_isi_memory_token', expected_isi_token if not want_cal_isi else ''))
            if cached_isi_token != expected_isi_token:
                if verbose: print("  ↪︎ cache invalid: calibration ISI memory mismatch")
                raise RuntimeError("cache: calibration ISI memory mismatch")

            # All identity checks passed; strip persistence metadata before use.
            if verbose:
                for k, v in cached.items():
                    if k == "__meta__": 
                        continue
                    print(f"   {k}: {v if not isinstance(v, list) else f'list[{len(v)}]'}")
            result = {k: v for k, v in cached.items() if k not in ("_metadata", "__meta__")}
            if meta:
                result['__meta__'] = meta
            if mode.startswith("CSK") and tgt:
                key = f"csk_thresholds_{tgt.lower()}"
                thresh_vals = result.get(key)
                if isinstance(thresh_vals, list) and 'csk_thresholds_increasing' not in result:
                    qeff = _resolved_q_eff_e(cfg, tgt)
                    result['csk_thresholds_increasing'] = _infer_csk_threshold_orientation(thresh_vals, qeff)
            return result
        except Exception:
            # fall through to re-calculate
            if verbose:
                print("⚠️  Threshold cache invalid or incompatible — recalibrating…")

    # ---------- clean calibration environment ----------
    cal_cfg = deepcopy(cfg)
    cal_cfg['pipeline']['sequence_length'] = int(cal_symbols_per_seed)
    cal_enable_isi = _resolve_calibration_enable_isi(cfg)
    cal_cfg['pipeline']['enable_isi'] = bool(cal_enable_isi)

    # Set calibration window (policy-aware when enabled); keep time_window >= window
    Ts = float(cal_cfg['pipeline']['symbol_period_s'])
    min_win = _resolve_calibration_window(cal_cfg, Ts)
    cal_cfg.setdefault('detection', {})['decision_window_s'] = float(min_win)
    cal_cfg['pipeline']['time_window_s'] = max(float(cal_cfg['pipeline'].get('time_window_s', 0.0)), float(min_win))
    cal_isi_memory_token, cal_isi_memory_symbols = _resolve_calibration_isi_memory_meta(
        cal_cfg,
        cal_enable_isi,
        min_win,
    )

    thresholds: Dict[str, Any] = {}

    # ----- shared ES knobs -----
    eps          = float(cfg.get('_cal_eps_rel', 0.01))
    patience     = int(cfg.get('_cal_patience', 2))
    min_seeds    = int(cfg.get('_cal_min_seeds', 4))
    max_seeds    = int(cfg.get('_cal_max_seeds', 0)) or len(seeds)
    min_per_cls  = int(cfg.get('_cal_min_samples_per_class', 50))
    es_mosk      = bool(cfg.get('_cal_enable_es_mosk', True))
    es_hybrid    = bool(cfg.get('_cal_enable_es_hybrid', True))

    def _rel_delta(prev, curr):
        if prev is None: return float('inf')
        if isinstance(curr, (list, tuple)):
            a = np.asarray(prev, dtype=float)
            b = np.asarray(curr, dtype=float)
            denom = np.maximum(np.abs(a), 1e-12)
            return float(np.max(np.abs(b - a) / denom))
        denom = max(abs(prev), 1e-12)
        return float(abs(curr - prev) / denom)

    # ---------- MoSK threshold (also used by Hybrid molecule bit) ----------
    if mode in ("MoSK", "Hybrid"):
        mosk_stats: Dict[str, List[float]] = {'da': [], 'sero': []}
        prev_tau: Optional[float] = None
        streak = 0

        # Charge polarity supplies a prior on comparator orientation; the
        # empirical class ordering below remains authoritative.
        s_da, s_se = _qeff_signs(cfg)
        mosk_dir_hint = ">" if s_da >= s_se else "<"  # heuristic; also provide empirical below

        used = 0
        # Calibrate the Hybrid molecule bit with the MoSK generator. Hybrid
        # symbols 0/1 otherwise encode two DA concentration levels, not the
        # required DA-only and SERO-only classes.
        for seed in seeds[:max_seeds]:
            used += 1
            cal_cfg_mosk = deepcopy(cal_cfg)
            cal_cfg_mosk['pipeline']['modulation'] = 'MoSK'
            cal_cfg_mosk['pipeline']['random_seed'] = seed
            r_da = None
            r_se = None
            if use_mixed_cal:
                r_mix = _run_mixed_calibration(cal_cfg_mosk, 'MoSK', [0, 1], seed)
                if r_mix and 'per_symbol' in r_mix:
                    per_symbol = r_mix.get('per_symbol', {})
                    r_da = per_symbol.get(0)
                    r_se = per_symbol.get(1)
            else:
                r_da = run_calibration_symbols(cal_cfg_mosk, 0, mode='MoSK', failures=calibration_failures)  # DA class
                r_se = run_calibration_symbols(cal_cfg_mosk, 1, mode='MoSK', failures=calibration_failures)  # SERO class
            if r_da and 'q_values' in r_da:
                mosk_stats['da'].extend(_clean(r_da['q_values']))
                _accumulate_trace('MoSK', 0, r_da)
            if r_se and 'q_values' in r_se:
                mosk_stats['sero'].extend(_clean(r_se['q_values']))
                _accumulate_trace('MoSK', 1, r_se)

            # Early-stop only when enough data per class
            if es_mosk and used >= min_seeds and \
               len(mosk_stats['da']) >= min_per_cls and len(mosk_stats['sero']) >= min_per_cls:
                m0, s0 = float(np.mean(mosk_stats['da'])), max(float(np.std(mosk_stats['da'])), 1e-15)
                m1, s1 = float(np.mean(mosk_stats['sero'])), max(float(np.std(mosk_stats['sero'])), 1e-15)
                tau = float(calculate_ml_threshold(m0, m1, s0, s1))
                if _rel_delta(prev_tau, tau) <= eps:
                    streak += 1
                    if streak >= patience:
                        if verbose:
                            print(f"🎯 MoSK calibration converged after {used} seeds (delta≤{eps:.3g})")
                        prev_tau = tau
                        break
                else:
                    streak = 0
                prev_tau = tau

        # Final threshold (either converged or all data)
        if prev_tau is None:
            if mosk_stats['da'] and mosk_stats['sero']:
                m0, s0 = float(np.mean(mosk_stats['da'])), max(float(np.std(mosk_stats['da'])), 1e-15)
                m1, s1 = float(np.mean(mosk_stats['sero'])), max(float(np.std(mosk_stats['sero'])), 1e-15)
                prev_tau = float(calculate_ml_threshold(m0, m1, s0, s1))
            else:
                _raise_no_samples(
                    [label for label, key in (("molecule class DA (MoSK symbol 0)", 'da'),
                                              ("molecule class SERO (MoSK symbol 1)", 'sero'))
                     if not mosk_stats[key]]
                )

        thresholds['mosk_threshold'] = float(prev_tau)

        # Persist MoSK detector metadata so decoding matches calibration
        if detector_mode == 'raw':
            mosk_statistic_label = 'sign_aware_diff_raw'
            mosk_stat_units = 'raw_charge'
            mosk_normalization = 'none'
        elif detector_mode == 'whitened':
            mosk_statistic_label = 'sign_aware_diff_whitened'
            mosk_stat_units = 'whitened_sigma_diff'
            mosk_normalization = 'sigma_diff'
        else:
            mosk_statistic_label = 'sign_aware_diff'
            mosk_stat_units = 'normalized_sigma_diff'
            mosk_normalization = 'sigma_diff'

        thresholds['mosk_statistic'] = mosk_statistic_label
        thresholds['mosk_stat_units'] = mosk_stat_units
        # Calculate empirical direction from collected data
        emp_dir = None
        if mosk_stats['da'] and mosk_stats['sero']:
            if float(np.mean(mosk_stats['da'])) > float(np.mean(mosk_stats['sero'])):
                emp_dir = ">"
            else:
                emp_dir = "<"

        # Use empirical direction from data; fall back to sign hint
        chosen_dir = emp_dir if emp_dir else mosk_dir_hint
        thresholds['mosk_direction'] = chosen_dir     # DA wins when stat > threshold

        # Comparator direction hint:
        thresholds['mosk_comparator'] = chosen_dir

        # Persist q_eff signs for sanity/debug
        try:
            q_da = _resolved_q_eff_e(cfg, 'DA')
            q_se = _resolved_q_eff_e(cfg, 'SERO')
        except Exception:
            q_da, q_se = 0.0, 0.0
        thresholds['mosk_decision_meta'] = json.dumps({
            'qeff_signs': {'DA': (q_da >= 0.0), 'SERO': (q_se >= 0.0)},
            'normalization': mosk_normalization
        })

        thresholds['mosk_direction_hint'] = mosk_dir_hint
        thresholds['mosk_direction_empirical'] = emp_dir if emp_dir else mosk_dir_hint

    # ---------- CSK thresholds (adjacent ML; sign‑aware ordering) ----------
    if mode.startswith("CSK"):
        M = int(cfg['pipeline'].get('csk_levels', 4))
        target_channel = str(cfg['pipeline'].get('csk_target_channel', 'DA')).upper()
        level_stats: Dict[int, List[float]] = {i: [] for i in range(M)}
        prev_tau_list: Optional[List[float]] = None
        streak = 0
        used = 0

        # Calibration must use the correlation measured from this noise record.
        use_ctrl = bool(cal_cfg['pipeline'].get('use_control_channel', True))
        use_measured_corr = bool(cal_cfg['pipeline'].get('_use_measured_rho', True)) and _get_correlation_mode(cal_cfg) != 'legacy'
        if use_ctrl and mode.startswith('CSK') and use_measured_corr:
            # Quick measurement with first few seeds
            for test_seed in seeds[:min(3, len(seeds))]:
                cal_cfg_test = deepcopy(cal_cfg)
                cal_cfg_test['pipeline']['random_seed'] = test_seed
                test_result = run_calibration_symbols(cal_cfg_test, 0, mode='CSK', num_symbols=20)
                if test_result and 'rho_cc_measured' in test_result:
                    rho_cc_measured = float(test_result['rho_cc_measured'])
                    if np.isfinite(rho_cc_measured):
                        quick_rho_cc_measured = float(rho_cc_measured)
                        break

        for seed in seeds[:max_seeds]:
            used += 1
            if use_mixed_cal:
                r_mix = _run_mixed_calibration(cal_cfg, 'CSK', list(range(M)), seed)
                if r_mix and 'per_symbol' in r_mix:
                    per_symbol = r_mix.get('per_symbol', {})
                    for level in range(M):
                        r_level = per_symbol.get(level)
                        if r_level and 'q_values' in r_level:
                            level_stats[level].extend(_clean(r_level['q_values']))
                            _accumulate_trace('CSK', level, r_level)
            else:
                cal_cfg['pipeline']['random_seed'] = seed
                for level in range(M):
                    r = run_calibration_symbols(cal_cfg, level, mode='CSK', num_symbols=cal_symbols_per_seed,
                                                failures=calibration_failures)
                    if r and 'q_values' in r:
                        level_stats[level].extend(_clean(r['q_values']))
                        _accumulate_trace('CSK', level, r)

            # Only check stability when each class has enough samples
            if used >= min_seeds and all(len(level_stats[i]) >= min_per_cls for i in range(M)):
                tau_list: List[float] = []
                for i in range(M - 1):
                    a = level_stats[i]; b = level_stats[i + 1]
                    m0, s0 = float(np.mean(a)), max(float(np.std(a)), 1e-15)
                    m1, s1 = float(np.mean(b)), max(float(np.std(b)), 1e-15)
                    tau_list.append(float(calculate_ml_threshold(m0, m1, s0, s1)))

                # Sign‑aware ordering for target channel
                qeff = _resolved_q_eff_e(cfg, target_channel)
                tau_list.sort(reverse=(qeff < 0))

                if _rel_delta(prev_tau_list, tau_list) <= eps:
                    streak += 1
                    if streak >= patience:
                        if verbose:
                            print(f"🎯 CSK calibration converged after {used} seeds (delta≤{eps:.3g})")
                        prev_tau_list = tau_list
                        break
                else:
                    streak = 0
                prev_tau_list = tau_list

        # Use the converged thresholds, or derive one set from all available samples.
        final_tau = prev_tau_list
        if final_tau is None:
            # A level without samples has no ML boundary; refuse rather than
            # presenting an incomplete boundary set as calibrated.
            empty_levels = [level for level in range(M) if not level_stats[level]]
            if empty_levels:
                _raise_no_samples([f"CSK level {level}" for level in empty_levels])
            tau_list = []
            for i in range(M - 1):
                a = level_stats[i]; b = level_stats[i + 1]
                m0, s0 = float(np.mean(a)), max(float(np.std(a)), 1e-15)
                m1, s1 = float(np.mean(b)), max(float(np.std(b)), 1e-15)
                tau_list.append(float(calculate_ml_threshold(m0, m1, s0, s1)))
            qeff = _resolved_q_eff_e(cfg, target_channel)
            tau_list.sort(reverse=(qeff < 0))
            final_tau = tau_list

        thresholds[f'csk_thresholds_{target_channel.lower()}'] = final_tau
        qeff_target = _resolved_q_eff_e(cfg, target_channel)
        thresholds['csk_thresholds_increasing'] = _infer_csk_threshold_orientation(final_tau or [], qeff_target)

        # provenance for resume
        cfg['_threshold_cache_meta'] = {
            'M': M,
            'target_channel': target_channel,
            'combiner': str(cfg['pipeline'].get('csk_combiner', 'zscore'))
        }

    if mode == "Hybrid":
        stats: Dict[str, List[float]] = {'da_low': [], 'da_high': [], 'sero_low': [], 'sero_high': []}
        prev_da_tau: Optional[float] = None
        prev_se_tau: Optional[float] = None
        streak_da = 0
        streak_se = 0
        used = 0

        for seed in seeds[:max_seeds]:
            used += 1
            if use_mixed_cal:
                r_mix = _run_mixed_calibration(cal_cfg, 'Hybrid', [0, 1, 2, 3], seed)
                if r_mix and 'per_symbol' in r_mix:
                    per_symbol = r_mix.get('per_symbol', {})
                    for sym in range(4):
                        r_sym = per_symbol.get(sym)
                        if r_sym and 'q_values' in r_sym:
                            vals = _clean(r_sym['q_values'])
                            if sym == 0:   stats['da_low'].extend(vals)
                            elif sym == 1: stats['da_high'].extend(vals)
                            elif sym == 2: stats['sero_low'].extend(vals)
                            elif sym == 3: stats['sero_high'].extend(vals)
                            _accumulate_trace('Hybrid', sym, r_sym)
            else:
                cal_cfg['pipeline']['random_seed'] = seed
                for sym in range(4):
                    r = run_calibration_symbols(cal_cfg, sym, mode='Hybrid', failures=calibration_failures)
                    if r and 'q_values' in r:
                        vals = _clean(r['q_values'])
                        if sym == 0:   stats['da_low'].extend(vals)
                        elif sym == 1: stats['da_high'].extend(vals)
                        elif sym == 2: stats['sero_low'].extend(vals)
                        elif sym == 3: stats['sero_high'].extend(vals)
                        _accumulate_trace('Hybrid', sym, r)

            if es_hybrid and used >= min_seeds and \
               min(len(stats['da_low']), len(stats['da_high'])) >= min_per_cls and \
               min(len(stats['sero_low']), len(stats['sero_high'])) >= min_per_cls:
                # DA amplitude threshold
                m_gl, s_gl = float(np.mean(stats['da_low'])),  max(float(np.std(stats['da_low'])), 1e-15)
                m_gh, s_gh = float(np.mean(stats['da_high'])), max(float(np.std(stats['da_high'])), 1e-15)
                tau_da = float(calculate_ml_threshold(m_gl, m_gh, s_gl, s_gh))
                if _rel_delta(prev_da_tau, tau_da) <= eps:
                    streak_da += 1
                else:
                    streak_da = 0
                prev_da_tau = tau_da

                # SERO amplitude threshold
                m_sl, s_sl = float(np.mean(stats['sero_low'])),  max(float(np.std(stats['sero_low'])), 1e-15)
                m_sh, s_sh = float(np.mean(stats['sero_high'])), max(float(np.std(stats['sero_high'])), 1e-15)
                tau_se = float(calculate_ml_threshold(m_sl, m_sh, s_sl, s_sh))
                if _rel_delta(prev_se_tau, tau_se) <= eps:
                    streak_se += 1
                else:
                    streak_se = 0
                prev_se_tau = tau_se

                if streak_da >= patience and streak_se >= patience:
                    if verbose:
                        print(f"🎯 Hybrid amplitude thresholds converged after {used} seeds")
                    break

        # Final thresholds (compute if ES didn't fill them)
        if prev_da_tau is None or prev_se_tau is None:
            if all(stats[k] for k in stats):
                m_gl, s_gl = float(np.mean(stats['da_low'])),  max(float(np.std(stats['da_low'])), 1e-15)
                m_gh, s_gh = float(np.mean(stats['da_high'])), max(float(np.std(stats['da_high'])), 1e-15)
                m_sl, s_sl = float(np.mean(stats['sero_low'])),  max(float(np.std(stats['sero_low'])), 1e-15)
                m_sh, s_sh = float(np.mean(stats['sero_high'])), max(float(np.std(stats['sero_high'])), 1e-15)
                prev_da_tau = float(calculate_ml_threshold(m_gl, m_gh, s_gl, s_gh))
                prev_se_tau = float(calculate_ml_threshold(m_sl, m_sh, s_sl, s_sh))
            else:
                _raise_no_samples(
                    [f"Hybrid amplitude class {label} (symbol {sym})"
                     for sym, (key, label) in enumerate((('da_low', 'DA low'), ('da_high', 'DA high'),
                                                         ('sero_low', 'SERO low'), ('sero_high', 'SERO high')))
                     if not stats[key]]
                )

        thresholds['hybrid_threshold_da'] = float(prev_da_tau)
        thresholds['hybrid_threshold_sero'] = float(prev_se_tau)

        # Persist the learned orientation (on Q_amp it may be "increasing" even if q_eff < 0)
        thresholds['hybrid_threshold_da_increasing']   = bool(np.mean(stats['da_high']) > np.mean(stats['da_low']))
        thresholds['hybrid_threshold_sero_increasing'] = bool(np.mean(stats['sero_high']) > np.mean(stats['sero_low']))

        # Keep existing hints for logging
        s_da, s_se = _qeff_signs(cfg)
        thresholds['hybrid_direction_da_hint']   = ">" if s_da > 0 else "<" if s_da < 0 else "="
        thresholds['hybrid_direction_sero_hint'] = ">" if s_se > 0 else "<" if s_se < 0 else "="

    thresholds['detector_mode'] = detector_mode

    # Record calibration metadata for downstream consumers
    try:
        qeff_signs = _qeff_signs(cfg)
    except Exception:
        qeff_signs = (0, 0)
    meta_payload: Dict[str, Any] = {
        "mode": str(cfg['pipeline'].get('modulation')),
        "M": int(cfg['pipeline'].get('csk_levels', 0)),
        "target": str(cfg['pipeline'].get('csk_target_channel', 'DA')).upper(),
        "combiner": str(cfg['pipeline'].get('csk_combiner', 'zscore')),
        "leakage_frac": float(cfg['pipeline'].get('csk_leakage_frac', 0.0)),
        "Nm": float(cfg['pipeline'].get('Nm_per_symbol', 0.0)),
        "distance_um": float(cfg['pipeline'].get('distance_um', 0.0)),
        "Ts": float(Ts),
        "decision_window_used": float(min_win),
        "calibration_enable_isi": bool(cal_enable_isi),
        "runtime_enable_isi": bool(cfg.get('pipeline', {}).get('enable_isi', False)),
        "calibration_isi_override": bool('_cal_enable_isi' in cfg),
        "calibration_isi_memory_token": cal_isi_memory_token,
        "calibration_isi_memory_symbols": (
            int(cal_isi_memory_symbols) if cal_isi_memory_symbols is not None else None
        ),
        "calibration_sequence_policy": cal_seq_policy,
        "calibration_symbols_per_seed": int(cal_symbols_per_seed),
        "calibration_warmup_symbols": int(cal_warmup_symbols),
        "guard_factor": float(cfg['pipeline'].get('guard_factor', 0.0)),
        "use_ctrl": bool(cfg['pipeline'].get('use_control_channel', True)),
        "nt_pair_label": f"{cfg['neurotransmitters']['DA'].get('name','DA')}–{cfg['neurotransmitters']['SERO'].get('name','SERO')}"
                          if 'neurotransmitters' in cfg else "",
        "nt_pair_fp": _fingerprint_nt_pair(cfg),
        "q_eff_signs": qeff_signs,
        "version": THRESHOLD_SCHEMA_TAG,
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "transport_cache_token": _transport_cache_token(cfg),
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
        "noise_cache_token": _noise_cache_token(cfg),
        "calibration_identity_token": _calibration_identity_token(cfg, seeds),
        "calibration_seed_ids": _calibration_seed_ids(cfg, seeds),
        "threshold_file_identity": threshold_identity,
        "detector_mode": detector_mode,
        "timestamp": time.time()
    }
    thresholds['__meta__'] = meta_payload

    # Per-point combiner - propagate measured correlation to runtime
    if mode.startswith("CSK") or mode == "Hybrid":
        corr_mode = _get_correlation_mode(cfg)
        use_measured = bool(cfg['pipeline'].get('_use_measured_rho', True)) and corr_mode != 'legacy'

        # Extract pre-CTRL and post-CTRL correlations from calibration results (when allowed)
        rho_signal_ctrl_measured = np.nan
        rho_cc_measured = np.nan
        noise_cfg_cal = cal_cfg.get('noise', {})
        if use_measured:
            if mode.startswith("CSK"):
                # For CSK, get it from the last calibration run
                for level in range(cfg['pipeline'].get('csk_levels', 4)):
                    cal_result = run_calibration_symbols(cal_cfg, level, mode='CSK', num_symbols=cal_symbols_per_seed)
                    if cal_result:
                        measured_val = _coerce_float(cal_result.get('rho_signal_ctrl_measured'))
                        if np.isfinite(measured_val):
                            rho_signal_ctrl_measured = measured_val
                        measured_val = _coerce_float(cal_result.get('rho_cc_measured'))
                        if np.isfinite(measured_val):
                            rho_cc_measured = measured_val
                            break
                if not np.isfinite(rho_cc_measured) and np.isfinite(quick_rho_cc_measured):
                    rho_cc_measured = float(quick_rho_cc_measured)
            elif mode == "Hybrid":
                # For Hybrid, get it from any symbol run
                cal_result = run_calibration_symbols(cal_cfg, 0, mode='Hybrid', num_symbols=cal_symbols_per_seed)
                if cal_result:
                    measured_val = _coerce_float(cal_result.get('rho_cc_measured'))
                    if np.isfinite(measured_val):
                        rho_cc_measured = measured_val
                    measured_val = _coerce_float(cal_result.get('rho_signal_ctrl_measured'))
                    if np.isfinite(measured_val):
                        rho_signal_ctrl_measured = measured_val

        # Propagate correlations to runtime (split signal↔CTRL vs. post-CTRL)
        rho_signal_cfg = noise_cfg_cal.get(
            'rho_signal_ctrl',
            noise_cfg_cal.get(
                'rho_correlated',
                noise_cfg_cal.get('rho_corr', noise_cfg_cal.get('effective_correlation', 0.9))
            )
        )
        rho_post_cfg = noise_cfg_cal.get(
            'rho_between_channels_after_ctrl',
            noise_cfg_cal.get('effective_correlation', 0.5)
        )
        rho_signal_used = float(rho_signal_cfg)
        rho_signal_source = 'configured'
        rho_signal_fallback_reason = ''
        if use_measured and np.isfinite(rho_signal_ctrl_measured):
            rho_signal_used = float(rho_signal_ctrl_measured)
            rho_signal_source = 'measured'
        rho_post_used = float(rho_post_cfg)
        rho_post_source = 'configured'
        rho_post_fallback_reason = ''
        if use_measured and np.isfinite(rho_cc_measured):
            rho_post_used = float(rho_cc_measured)
            rho_post_source = 'measured'

        # Short calibration records can yield near-zero or non-finite correlation
        # estimates. Below the configured quality floor, retain the declared
        # common-mode model and record the fallback source in the artifact.
        rho_floor = float(cfg.get('_rho_cc_floor', 0.2))
        if (not np.isfinite(rho_signal_used)) or (abs(rho_signal_used) < rho_floor):
            if not np.isfinite(rho_signal_ctrl_measured):
                rho_signal_fallback_reason = 'measured_nonfinite'
            elif abs(float(rho_signal_ctrl_measured)) < rho_floor:
                rho_signal_fallback_reason = 'measured_below_floor'
            else:
                rho_signal_fallback_reason = 'used_nonfinite_or_below_floor'
            rho_signal_used = float(rho_signal_cfg)
            rho_signal_source = 'configured_fallback'
        if (not np.isfinite(rho_post_used)) or (abs(rho_post_used) < rho_floor):
            if not np.isfinite(rho_cc_measured):
                rho_post_fallback_reason = 'measured_nonfinite'
            elif abs(float(rho_cc_measured)) < rho_floor:
                rho_post_fallback_reason = 'measured_below_floor'
            else:
                rho_post_fallback_reason = 'used_nonfinite_or_below_floor'
            rho_post_used = float(rho_post_cfg)
            rho_post_source = 'configured_fallback'

        thresholds['noise.rho_signal_ctrl'] = float(rho_signal_used)
        thresholds['noise.rho_between_channels_after_ctrl'] = float(rho_post_used)
        thresholds['rho_signal_ctrl_used'] = float(rho_signal_used)
        thresholds['rho_between_channels_after_ctrl_used'] = float(rho_post_used)
        thresholds['rho_signal_ctrl_source'] = rho_signal_source
        thresholds['rho_between_channels_after_ctrl_source'] = rho_post_source
        thresholds['rho_signal_ctrl_fallback_reason'] = rho_signal_fallback_reason
        thresholds['rho_between_channels_after_ctrl_fallback_reason'] = rho_post_fallback_reason
        thresholds['rho_signal_ctrl_fallback_applied'] = bool(rho_signal_fallback_reason)
        thresholds['rho_between_channels_after_ctrl_fallback_applied'] = bool(rho_post_fallback_reason)
        thresholds['rho_cc_floor'] = float(rho_floor)
        thresholds['rho_cc_measured'] = float(rho_cc_measured) if np.isfinite(rho_cc_measured) else float('nan')
        thresholds['rho_signal_ctrl_measured'] = (
            float(rho_signal_ctrl_measured) if np.isfinite(rho_signal_ctrl_measured) else float('nan')
        )
        
        # Adaptive CTRL gating decision
        ctrl_use = bool(cfg['pipeline'].get('use_control_channel', True))
        if bool(cfg.get('_ctrl_auto', False)) and (mode.startswith('CSK') or mode == 'Hybrid'):
            rho_abs = abs(rho_cc_measured) if np.isfinite(rho_cc_measured) else 0.0
            # Simple correlation rule
            if rho_abs < float(cfg.get('_ctrl_auto_rho_min_abs', 0.10)):
                ctrl_use = False
                
            # Optional SNR gain rule (conservative approximation)
            if ctrl_use and bool(cfg.get('_ctrl_auto', False)):
                # For differential measurement: SNR gain ~ 1/(1-rho^2) vs single-ended
                if rho_abs > 0:
                    gain_linear = 1.0 / (1.0 - rho_abs**2)
                    gain_db = 10.0 * np.log10(gain_linear) if gain_linear > 1.0 else 0.0
                    min_gain_db = float(cfg.get('_ctrl_auto_min_gain_db', 0.0))
                    if gain_db < min_gain_db:
                        ctrl_use = False

        # Emit decisions into the thresholds override
        thresholds['use_control_channel'] = bool(ctrl_use)
        thresholds['ctrl_auto_applied'] = bool(cfg.get('_ctrl_auto', False))

    # ---------- persist to disk with rich __meta__ (atomic) ----------
    if save_to_file:
        _persist_threshold_payload(threshold_file, thresholds, meta_payload, verbose)

    if collect_trace and calibration_trace:
        thresholds['_calibration_trace'] = calibration_trace

    return thresholds

def calibrate_thresholds_cached(cfg: Dict[str, Any], seeds: List[int], recalibrate: bool = False) -> Dict[str, Union[float, List[float], str]]:
    """
    Memory + disk cached calibration. Persist JSON so multiple processes/runs reuse it.
    """
    def _backfill_rho_thresholds(thresholds: Dict[str, Any],
                                 cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        """
        Ensure cached thresholds carry pre-CTRL and post-CTRL correlation values.
        Returns (updated_thresholds, changed_flag).
        """
        try:
            pipe = cfg.get('pipeline', {})
            mode = str(pipe.get('modulation', ''))
            use_ctrl = bool(pipe.get('use_control_channel', True))
            if not use_ctrl or mode not in ('CSK', 'Hybrid'):
                return thresholds, False

            updated = dict(thresholds)
            changed = False

            rho_post_cached = thresholds.get('rho_cc_measured', float('nan'))
            if not math.isfinite(rho_post_cached):
                legacy_rho = thresholds.get('noise.rho_between_channels_after_ctrl')
                if isinstance(legacy_rho, (int, float)) and math.isfinite(float(legacy_rho)):
                    rho_post_cached = float(legacy_rho)

            rho_signal_cached = thresholds.get('rho_signal_ctrl_measured', float('nan'))
            if not math.isfinite(rho_signal_cached):
                rho_signal_val = thresholds.get('noise.rho_signal_ctrl')
                if isinstance(rho_signal_val, (int, float)) and math.isfinite(float(rho_signal_val)):
                    rho_signal_cached = float(rho_signal_val)

            if math.isfinite(rho_signal_cached):
                if not math.isfinite(float(thresholds.get('noise.rho_signal_ctrl', float('nan')))):
                    updated['noise.rho_signal_ctrl'] = float(rho_signal_cached)
                    changed = True
                if not math.isfinite(float(thresholds.get('rho_signal_ctrl_measured', float('nan')))):
                    updated['rho_signal_ctrl_measured'] = float(rho_signal_cached)
                    changed = True
                if not math.isfinite(float(thresholds.get('rho_signal_ctrl_used', float('nan')))):
                    updated['rho_signal_ctrl_used'] = float(thresholds.get('noise.rho_signal_ctrl', rho_signal_cached))
                    updated.setdefault('rho_signal_ctrl_source', 'cache_backfill')
                    updated.setdefault('rho_signal_ctrl_fallback_reason', 'legacy_cache_no_fallback_metadata')
                    updated.setdefault('rho_signal_ctrl_fallback_applied', False)
                    changed = True

            if math.isfinite(rho_post_cached):
                if not math.isfinite(float(thresholds.get('noise.rho_between_channels_after_ctrl', float('nan')))):
                    updated['noise.rho_between_channels_after_ctrl'] = float(rho_post_cached)
                    changed = True
                if not math.isfinite(float(thresholds.get('rho_cc_measured', float('nan')))):
                    updated['rho_cc_measured'] = float(rho_post_cached)
                    changed = True
                if not math.isfinite(float(thresholds.get('rho_between_channels_after_ctrl_used', float('nan')))):
                    updated['rho_between_channels_after_ctrl_used'] = float(
                        thresholds.get('noise.rho_between_channels_after_ctrl', rho_post_cached)
                    )
                    updated.setdefault('rho_between_channels_after_ctrl_source', 'cache_backfill')
                    updated.setdefault(
                        'rho_between_channels_after_ctrl_fallback_reason',
                        'legacy_cache_no_fallback_metadata',
                    )
                    updated.setdefault('rho_between_channels_after_ctrl_fallback_applied', False)
                    changed = True

            if changed:
                return updated, True

            if not math.isfinite(rho_signal_cached):
                quick_cfg = deepcopy(cfg)
                quick_cfg['pipeline']['random_seed'] = 0
                quick_cfg['pipeline']['Nm_per_symbol'] = max(
                    1,
                    int(round(float(quick_cfg['pipeline'].get('Nm_per_symbol', 1)))),
                )
                rho_quick = _measure_rho_for_seed(quick_cfg, mode)
                if np.isfinite(rho_quick):
                    updated['rho_signal_ctrl_measured'] = float(rho_quick)
                    updated['noise.rho_signal_ctrl'] = float(rho_quick)
                    updated['rho_signal_ctrl_used'] = float(rho_quick)
                    updated['rho_signal_ctrl_source'] = 'quick_measurement_backfill'
                    updated['rho_signal_ctrl_fallback_reason'] = ''
                    updated['rho_signal_ctrl_fallback_applied'] = False
                    return updated, True
        except Exception as exc:
            # The thresholds themselves stay valid; only the correlation backfill is skipped.
            calibration_service.warn_calibration_failure("threshold cache correlation backfill", cfg, exc)
        return thresholds, False

    cfg_clean = deepcopy(cfg)
    pipeline_clean = cfg_clean.setdefault('pipeline', {})
    pipeline_clean.pop('_frozen_noise', None)
    cfg_clean.pop('_prefer_distance_freeze', None)
    cfg_clean = _prepare_cfg_for_threshold_cache(cfg_clean)
    if cfg_clean.get('_cal_use_policy_window', False):
        try:
            Ts = float(cfg_clean['pipeline'].get('symbol_period_s', float('nan')))
            if math.isfinite(Ts):
                min_win = _resolve_calibration_window(cfg_clean, Ts)
                cfg_clean.setdefault('detection', {})['decision_window_s'] = float(min_win)
        except Exception:
            pass
    cfg = cfg_clean
    corr_mode = _get_correlation_mode(cfg)

    cache_key = get_cache_key(cfg, seeds)
    threshold_file = _thresholds_filename(cfg, seeds)
    
    # If recalibrating, clear both memory and disk cache
    if recalibrate:
        if cache_key in calibration_cache:
            del calibration_cache[cache_key]
        if threshold_file.exists():
            try:
                threshold_file.unlink()
                print(f"🗑️  Cleared threshold cache: {threshold_file.name}")
            except Exception:
                pass  # Best effort
    
    # Check memory cache first
    if cache_key in calibration_cache:
        cached_result = calibration_cache[cache_key]
        if '__meta__' not in cached_result:
            threshold_file = _thresholds_filename(cfg, seeds)
            if threshold_file.exists():
                try:
                    with open(threshold_file, 'r', encoding='utf-8') as fh:
                        cached_payload = json.load(fh)
                    meta_disk = cached_payload.get('__meta__')
                    if meta_disk:
                        cached_copy = dict(cached_result)
                        cached_copy['__meta__'] = meta_disk
                        calibration_cache[cache_key] = cached_copy
                        cached_result = cached_copy
                except Exception as exc:
                    _quarantine_runtime_artifact(threshold_file, "corrupt_threshold_cache_meta", exc)
                    pass
        if cfg['pipeline']['modulation'].startswith('CSK') and \
           'csk_thresholds_increasing' not in cached_result:
            cached_copy = dict(cached_result)
            target_channel = str(cfg['pipeline'].get('csk_target_channel', 'DA')).upper()
            key = f'csk_thresholds_{target_channel.lower()}'
            qeff_target = _resolved_q_eff_e(cfg, target_channel)
            thresh_vals = cached_copy.get(key)
            if not isinstance(thresh_vals, list):
                thresh_vals = []
            cached_copy['csk_thresholds_increasing'] = _infer_csk_threshold_orientation(
                thresh_vals,
                qeff_target,
            )
            calibration_cache[cache_key] = cached_copy
            cached_result = cached_copy
        if corr_mode != 'legacy':
            cached_result, changed = _backfill_rho_thresholds(cached_result, cfg)
            if changed:
                meta_payload_raw = cached_result.get('__meta__')
                meta_payload: Dict[str, Any] = meta_payload_raw if isinstance(meta_payload_raw, dict) else {}
                _persist_threshold_payload(threshold_file, cached_result, meta_payload)
                calibration_cache[cache_key] = cached_result
        else:
            # Force legacy rho into cached thresholds to avoid mixing policies
            rho_signal_legacy, rho_post_legacy = _fixed_rho_values(cfg)
            cached_result = dict(cached_result)
            cached_result['rho_cc_measured'] = float('nan')
            cached_result['rho_signal_ctrl_measured'] = float('nan')
            cached_result['noise.rho_signal_ctrl'] = rho_signal_legacy
            cached_result['noise.rho_between_channels_after_ctrl'] = rho_post_legacy
            cached_result['rho_signal_ctrl_used'] = rho_signal_legacy
            cached_result['rho_between_channels_after_ctrl_used'] = rho_post_legacy
            cached_result['rho_signal_ctrl_source'] = 'legacy_correlation_mode'
            cached_result['rho_between_channels_after_ctrl_source'] = 'legacy_correlation_mode'
            cached_result['rho_signal_ctrl_fallback_reason'] = ''
            cached_result['rho_between_channels_after_ctrl_fallback_reason'] = ''
            cached_result['rho_signal_ctrl_fallback_applied'] = False
            cached_result['rho_between_channels_after_ctrl_fallback_applied'] = False
            calibration_cache[cache_key] = cached_result
        return cached_result
    
    # Compute thresholds (respecting the recalibrate flag)
    result = calibrate_thresholds(cfg, seeds, recalibrate=recalibrate, save_to_file=True, verbose=False)
    if corr_mode != 'legacy':
        result, changed = _backfill_rho_thresholds(result, cfg)
        if changed:
            meta_payload_raw_2 = result.get('__meta__')
            meta_payload2: Dict[str, Any] = meta_payload_raw_2 if isinstance(meta_payload_raw_2, dict) else {}
            _persist_threshold_payload(threshold_file, result, meta_payload2)
    else:
        rho_signal_legacy, rho_post_legacy = _fixed_rho_values(cfg)
        result['rho_cc_measured'] = float('nan')
        result['rho_signal_ctrl_measured'] = float('nan')
        result['noise.rho_signal_ctrl'] = rho_signal_legacy
        result['noise.rho_between_channels_after_ctrl'] = rho_post_legacy
        result['rho_signal_ctrl_used'] = rho_signal_legacy
        result['rho_between_channels_after_ctrl_used'] = rho_post_legacy
        result['rho_signal_ctrl_source'] = 'legacy_correlation_mode'
        result['rho_between_channels_after_ctrl_source'] = 'legacy_correlation_mode'
        result['rho_signal_ctrl_fallback_reason'] = ''
        result['rho_between_channels_after_ctrl_fallback_reason'] = ''
        result['rho_signal_ctrl_fallback_applied'] = False
        result['rho_between_channels_after_ctrl_fallback_applied'] = False
    
    # Bound cache size to prevent memory bloat
    if len(calibration_cache) >= MAX_CACHE_SIZE:
        oldest_keys = list(calibration_cache.keys())[:len(calibration_cache) - MAX_CACHE_SIZE + 1]
        for old_key in oldest_keys:
            del calibration_cache[old_key]
    
    calibration_cache[cache_key] = result
    return result

# ============= HELPERS =============
def check_memory_usage():
    """Return process/host memory in GiB and collect on severe pressure."""
    process = psutil.Process()
    mem_info = process.memory_info()
    mem_gb = mem_info.rss / (1024**3)
    virtual_mem = psutil.virtual_memory()
    total_gb = virtual_mem.total / (1024**3)
    available_gb = virtual_mem.available / (1024**3)
    if mem_gb > 0.8 * total_gb:
        print(f"⚠️  High memory usage: {mem_gb:.1f}GB / {total_gb:.1f}GB")
        gc.collect()
    return mem_gb, total_gb, available_gb

def preprocess_config_full(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate, normalize, and complete a launch configuration.

    This is the single preprocessing boundary for core stages. Defaults are
    applied before grids and cache keys are derived, so callers should not mutate
    scientific settings after this function without recomputing those identities.
    """
    validate_launch_config_schema(config, source="configuration")
    cfg = preprocess_config(config)
    
    # Add missing defaults for optional OECT parameters to prevent KeyError
    if 'oect' not in cfg:
        cfg['oect'] = {
            'gm_S': cfg.get('gm_S', 0.002),
            'C_tot_F': cfg.get('C_tot_F', 2.4e-7),
            'R_ch_Ohm': cfg.get('R_ch_Ohm', 200)
        }
    if 'noise' not in cfg:
        cfg['noise'] = {
            'alpha_H': cfg.get('alpha_H', 3.0e-3),
            'N_c': cfg.get('N_c', 6.0e12),
            'K_d_Hz': cfg.get('K_d_Hz', 1.3e-4),
            'rho_correlated': cfg.get('rho_correlated', 0.9)
        }
    if 'sim' not in cfg:
        cfg['sim'] = {
            'dt_s': cfg.get('dt_s', 0.01),
            'temperature_K': cfg.get('temperature_K', 310.0)
        }
    # Add binding
    cfg['binding'] = cfg.get('binding', {})
    
    # ---- Calibration knobs (back‑compatible defaults) ----
    cfg['_cal_symbols_per_seed']       = int(cfg.get('_cal_symbols_per_seed', 100))
    cfg['_cal_min_samples_per_class']  = int(cfg.get('_cal_min_samples_per_class', 50))
    cfg['_cal_min_seeds']              = int(cfg.get('_cal_min_seeds', 4))
    # Zero defers the calibration cap to the runtime seed schedule.
    cfg['_cal_max_seeds']              = int(cfg.get('_cal_max_seeds', 0))
    cfg['_cal_eps_rel']                = float(cfg.get('_cal_eps_rel', 0.01))
    cfg['_cal_patience']               = int(cfg.get('_cal_patience', 2))
    cfg['_cal_enable_es_mosk']         = bool(cfg.get('_cal_enable_es_mosk', True))
    cfg['_cal_enable_es_hybrid']       = bool(cfg.get('_cal_enable_es_hybrid', True))
    cfg['_cal_use_policy_window']      = True
    cfg['_sweep_use_policy_window']    = True

    # Default to a tail-anchored fraction-of-Ts decision window without
    # overriding an explicit YAML/CLI policy selected by the user.
    detection = cfg.setdefault('detection', {})
    detection.setdefault('decision_window_policy', 'fraction_of_ts')
    detection.setdefault('decision_window_fraction', 0.6)
    detection.setdefault('decision_window_anchor', 'tail')

    # Window guard tuning (existing)
    cfg['_min_decision_points'] = int(cfg.get('_min_decision_points', 4))

    # Dual-channel CSK defaults preserve the physical DA/SERO receiver path.
    cfg['pipeline']['csk_dual_channel'] = cfg['pipeline'].get('csk_dual_channel', True)
    cfg['pipeline']['csk_combiner'] = cfg['pipeline'].get('csk_combiner', 'zscore')
    cfg['pipeline']['csk_leakage_frac'] = cfg['pipeline'].get(
        'csk_leakage_frac', cfg['pipeline'].get('non_specific_binding_factor', 0.0)
    )
    cfg['pipeline']['csk_store_combiner_meta'] = cfg['pipeline'].get('csk_store_combiner_meta', True)

    guard_factor = cfg.get('pipeline', {}).get('guard_factor', None)
    if guard_factor is not None:
        try:
            guard_factor = float(guard_factor)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"pipeline.guard_factor must be numeric, got {guard_factor!r}") from exc
        if not (math.isfinite(guard_factor) and guard_factor > -1.0):
            raise ValueError(f"pipeline.guard_factor must be > -1.0 (Ts=(1+g)*t95), got {guard_factor}")
        cfg['pipeline']['guard_factor'] = guard_factor

    lod_cfg = cfg.get('lod_distances_um')
    normalized: Dict[str, List[int]] = {}
    if isinstance(lod_cfg, dict):
        for key, seq in lod_cfg.items():
            distances = _coerce_distance_sequence(seq)
            if distances:
                normalized[_canonical_mode_name(str(key))] = distances
    elif lod_cfg is not None:
        distances = _coerce_distance_sequence(lod_cfg)
        if distances:
            normalized['ALL'] = distances
    final_map: Dict[str, List[int]] = {mode: list(vals) for mode, vals in DEFAULT_MODE_DISTANCES.items()}
    if 'ALL' in normalized:
        final_map = {mode: list(normalized['ALL']) for mode in final_map}
    for mode_key, distances in normalized.items():
        if mode_key == 'ALL':
            continue
        final_map[mode_key] = list(distances)
    cfg['lod_distances_um'] = final_map

    validate_physical_config(cfg, source="configuration")
    return cfg

def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Apply CLI argument overrides to configuration."""
    
    # Decision window overrides
    if args.decision_window_policy is not None:
        cfg.setdefault('detection', {})['decision_window_policy'] = args.decision_window_policy
    
    if args.decision_window_frac is not None:
        cfg.setdefault('detection', {})['decision_window_fraction'] = float(args.decision_window_frac)
        # Validate range
        if not (0.1 <= args.decision_window_frac <= 1.0):
            raise ValueError(f"--decision-window-frac must be between 0.1 and 1.0, got {args.decision_window_frac}")

    if getattr(args, 'store_calibration_stats', False):
        cfg.setdefault('analysis', {})['store_calibration_stats'] = True
    
    # Analysis overrides
    if getattr(args, 'allow_ts_exceed', None) is not None:
        cfg.setdefault('analysis', {})['allow_ts_exceed'] = bool(args.allow_ts_exceed)
    
    if args.ts_cap_s is not None:
        cfg.setdefault('analysis', {})['ts_cap_s'] = float(args.ts_cap_s)
    
    # Pipeline overrides
    if args.isi_memory_cap is not None:
        cfg.setdefault('pipeline', {})['isi_memory_cap_symbols'] = int(args.isi_memory_cap)
    
    if args.guard_factor is not None:
        guard_val = float(args.guard_factor)
        cfg.setdefault('pipeline', {})['guard_factor'] = guard_val
        if not (math.isfinite(guard_val) and guard_val > -1.0):
            raise ValueError(f"--guard-factor must be > -1.0 (Ts=(1+g)*t95), got {args.guard_factor}")
    
    if getattr(args, 'guard_samples_cap', None) is not None:
        cfg.setdefault('analysis', {})['guard_samples_cap'] = float(args.guard_samples_cap)
    
    if getattr(args, 'csk_target', None) is not None:
        cfg.setdefault('pipeline', {})['csk_target_channel'] = str(args.csk_target)

    if getattr(args, 'csk_dual', None) is not None:
        cfg.setdefault('pipeline', {})['csk_dual_channel'] = (args.csk_dual == 'on')

    if getattr(args, 'detector_mode', None) is not None:
        cfg.setdefault('pipeline', {})['detector_mode'] = str(args.detector_mode).lower()

    if getattr(args, 'freeze_calibration', False):
        cfg.setdefault('analysis', {})['freeze_calibration'] = True

    _resolve_channel_profile(cfg, args)
    _resolve_csk_level_scheme(cfg, args)

    # A run-specific ceiling bounds the LoD bracketing search. Without --lod-max-nm
    # the configuration's pipeline.lod_nm_max applies; the resolved value is kept on
    # args because the LoD stage reads it from there.
    if hasattr(args, 'lod_max_nm'):
        args.lod_max_nm = lod_search_service.resolve_lod_nm_max(cfg, args.lod_max_nm)
        cfg.setdefault('pipeline', {})['lod_nm_max'] = int(args.lod_max_nm)
    
    return cfg


def _resolve_channel_profile(cfg: Dict[str, Any], args: argparse.Namespace) -> str:
    """Resolve channel profile with precedence CLI > YAML > tri fallback."""
    pipeline_cfg = cfg.setdefault('pipeline', {})
    cli_profile = getattr(args, 'channel_profile', None)
    raw_profile = cli_profile if cli_profile is not None else pipeline_cfg.get('channel_profile', 'tri')
    profile = str(raw_profile or 'tri').lower()
    pipeline_cfg['channel_profile'] = profile
    if profile in ('single', 'dual'):
        pipeline_cfg['use_control_channel'] = False
    return profile


def _validate_channel_profile_mode_compatibility(profile: str, mode: str) -> None:
    """Reject DA-only profiles for two-species modulation formats."""
    profile_norm = str(profile or 'tri').strip().lower()
    mode_norm = _canonical_mode_name(str(mode or '').strip())
    if profile_norm == 'single' and mode_norm in {'MoSK', 'Hybrid'}:
        raise ValueError(
            f"{mode_norm} requires DA+SERO selective axes; channel_profile=single is DA-only. "
            f"Use --channel-profile dual for {mode_norm} without CTRL, or --channel-profile tri with CTRL."
        )


def _resolve_csk_level_scheme(cfg: Dict[str, Any], args: argparse.Namespace) -> str:
    """Resolve CSK level scheme with precedence CLI > YAML > uniform fallback."""
    pipeline_cfg = cfg.setdefault('pipeline', {})
    cli_scheme = getattr(args, 'csk_level_scheme', None)
    raw_scheme = cli_scheme if cli_scheme is not None else pipeline_cfg.get('csk_level_scheme', 'uniform')
    scheme = str(raw_scheme or 'uniform').strip().lower().replace('-', '_')
    pipeline_cfg['csk_level_scheme'] = scheme
    return scheme


def _resolve_use_control_channel(
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    profile: Optional[str] = None,
) -> bool:
    """Resolve CTRL subtraction with precedence channel profile > CLI > YAML > on fallback."""
    pipeline_cfg = cfg.setdefault('pipeline', {})
    resolved_profile = str(profile or pipeline_cfg.get('channel_profile', 'tri')).lower()
    if resolved_profile in ('single', 'dual'):
        pipeline_cfg['use_control_channel'] = False
        return False

    cli_use_ctrl = getattr(args, 'use_ctrl', None)
    if cli_use_ctrl is not None:
        use_ctrl = bool(cli_use_ctrl)
    else:
        use_ctrl = bool(pipeline_cfg.get('use_control_channel', True))
    pipeline_cfg['use_control_channel'] = use_ctrl
    return use_ctrl


def _require_symbol_grid_multiple(period_s: float, dt_s: float, name: str) -> None:
    samples = period_s / dt_s
    if not math.isfinite(samples) or samples < 1.0:
        raise ValueError(f"{name} / sim.dt_s must produce at least one finite sample.")
    rounded = int(round(samples))
    tolerance = max(1e-9, 1e-12 * max(abs(samples), 1.0))
    if abs(samples - rounded) > tolerance:
        raise ValueError(
            f"{name} must be an integer multiple of sim.dt_s to preserve the published "
            f"dynamic symbol-period formula (got {samples:.12g} samples)."
        )


def calculate_dynamic_symbol_period(distance_um: float, cfg: Dict[str, Any]) -> float:
    """Return a sample-aligned symbol period in seconds for ``distance_um``.

    The diffusion policy uses the slowest active transport tail; binding-aware
    policies also include receptor memory. Guard factor scales that time base,
    and the result is rounded upward to the simulation sample grid.
    """
    policy = str(cfg.get('pipeline', {}).get('symbol_period_policy', 'diffusion')).strip().lower()
    binding_aware = policy in (
        'binding', 'binding_aware', 'diffusion_binding',
        'diffusion+binding', 'max', 'max_diffusion_binding'
    )
    time_base = worst_active_channel_tail_s(
        cfg,
        fallback_distance_um=float(distance_um),
        include_binding=binding_aware,
    )
    if not math.isfinite(time_base) or time_base <= 0.0:
        raise ValueError(
            "Dynamic symbol-period calculation requires a finite positive transport/binding tail; "
            "irreversible_capture with k_off_s=0 has absorbing receptor memory and must use an "
            "explicit fixed or diffusion-only timing interpretation."
        )

    guard_factor = cfg['pipeline'].get('guard_factor', 0.1)
    guard_time = guard_factor * time_base
    dt = float(cfg['sim']['dt_s'])
    raw = float(time_base + guard_time)
    if binding_aware and raw < time_base:
        raw = float(time_base)
    # The lower bound prevents decision windows from collapsing at short Ts.
    min_Ts = float(cfg['pipeline'].get('min_symbol_period_s', 5.0))
    _require_symbol_grid_multiple(min_Ts, dt, 'pipeline.min_symbol_period_s')
    symbol_period = max(min_Ts, math.ceil(raw / dt) * dt)
    return symbol_period

def calculate_snr_from_stats(stats_a: List[float], stats_b: List[float]) -> float:
    """Return squared class separation over the sum of class variances."""
    if not stats_a or not stats_b:
        return 0.0
    mu_a = np.mean(stats_a)
    mu_b = np.mean(stats_b)
    var_a = np.var(stats_a)
    var_b = np.var(stats_b)
    denom = (var_a + var_b)
    if denom <= 0:
        return float('inf')
    return float((mu_a - mu_b)**2 / denom)

def estimate_isi_overlap_ratio(cfg: Dict[str, Any]) -> float:
    """Estimate the fraction of the transport tail extending beyond one symbol."""
    if not cfg['pipeline'].get('enable_isi', False):
        return 0.0
    d_um = float(cfg['pipeline']['distance_um'])
    Ts = float(cfg['pipeline'].get('symbol_period_s', 1.0))
    time_95 = worst_active_channel_tail_s(cfg, fallback_distance_um=d_um, include_binding=False)
    if time_95 <= 0:
        return 0.0
    tail = max(0.0, time_95 - Ts)
    return float(min(1.0, tail / time_95))


def compute_isi_memory_symbols(
    cfg: Dict[str, Any],
    distance_um: float,
    Ts: float,
    W: float,
    eps: float = 1e-3,
    max_symbols: int = 60,
) -> int:
    """
    Return the history length implied by the relative tail-mass rule.

    The rule chooses the smallest K >= 2 such that
    ``sum(h_k, k >= K) <= eps * h_0``. Runtime generates k=0 separately, so
    the number of previous symbols that must be superposed is K - 1.
    """
    tail_start_k = tail_threshold_isi_memory_symbols(
        cfg,
        float(distance_um),
        float(Ts),
        float(W),
        eps=float(eps),
        max_symbols=_positive_integer_count(max_symbols, "max_symbols"),
    )
    return max(1, int(tail_start_k) - 1)


def _resolve_isi_overlap_warn_threshold(cfg: Dict[str, Any]) -> float:
    pipeline_cfg = cfg.get('pipeline', {})
    if isinstance(pipeline_cfg, dict):
        val = pipeline_cfg.get('isi_overlap_warn_threshold')
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    analysis_cfg = cfg.get('analysis')
    if isinstance(analysis_cfg, dict):
        val = analysis_cfg.get('isi_overlap_warn_threshold')
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return 0.2


def _maybe_warn_isi_overlap(cfg: Dict[str, Any], ratio: float, context: str = "") -> None:
    if not np.isfinite(ratio):
        return
    threshold = _resolve_isi_overlap_warn_threshold(cfg)
    if threshold <= 0:
        return
    if ratio >= threshold:
        suffix = f" ({context})" if context else ""
        print(f"??  ISI overlap {ratio:.1%} exceeds {threshold:.0%} threshold{suffix}")


def _coerce_float(value: Any, default: float = float('nan')) -> float:
    """Best-effort float coercion that is type-checker friendly."""
    if isinstance(value, (float, int, np.floating, np.integer)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return default
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default

def _enforce_min_window(cfg: Dict[str, Any], Ts: float) -> float:
    """
    Centralized minimum decision window enforcement.
    
    Args:
        cfg: Configuration dictionary
        Ts: Symbol period in seconds
        
    Returns:
        Minimum window satisfying all constraints
    """
    dt = float(cfg['sim']['dt_s'])
    min_pts = int(cfg.get('_min_decision_points', 4))
    # Prefer root-level override when set, else pipeline key, else 0
    min_win_cfg = float(cfg.get('_min_decision_window_s',
                          cfg['pipeline'].get('min_decision_window_s', 0.0)))
    if bool(cfg.get('_sweep_use_policy_window', False)):
        win = _resolve_decision_window(cfg, Ts, dt)
        return max(float(win), float(min_pts) * dt, float(min_win_cfg))
    return max(Ts, min_pts * dt, min_win_cfg)


def _resolve_calibration_window(cfg: Dict[str, Any], Ts: float) -> float:
    use_policy = bool(cfg.get('_cal_use_policy_window', False))
    if not use_policy:
        return _enforce_min_window(cfg, Ts)
    dt = float(cfg['sim']['dt_s'])
    win = _resolve_decision_window(cfg, Ts, dt)
    min_pts = int(cfg.get('_min_decision_points', 4))
    min_win_cfg = float(cfg.get('_min_decision_window_s', cfg.get('pipeline', {}).get('min_decision_window_s', 0.0)))
    return max(float(win), float(min_pts) * dt, float(min_win_cfg))


def _calculate_guard_sampling_load(
    cfg: Dict[str, Any],
    guard_pairs: List[Tuple[float, float]]
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], float]:
    """
    Evaluate total time-sample load for guard-factor candidates.

    Returns
    -------
    keep : list of tuples (guard_factor, Ts, total_samples)
        Combinations that satisfy the configured sample cap.
    skipped : list of tuples (guard_factor, Ts, total_samples)
        Combinations rejected because they exceed the cap.
    cap : float
        Active sample cap (<=0 means unlimited).
    """
    dt = float(cfg['sim']['dt_s'])
    seq_len = int(cfg['pipeline'].get('sequence_length', 1000))
    samples_cap = float(cfg.get('_guard_total_samples_cap', 0.0))

    keep: List[Tuple[float, float, float]] = []
    skipped: List[Tuple[float, float, float]] = []

    for guard, Ts in guard_pairs:
        n_samples = max(1, math.ceil(Ts / dt))
        total_samples = float(n_samples * seq_len)
        if samples_cap > 0 and total_samples > samples_cap:
            skipped.append((guard, Ts, total_samples))
        else:
            keep.append((guard, Ts, total_samples))

    return keep, skipped, samples_cap

# ============= CSV PERSIST HELPERS (atomic-ish) =============
def _atomic_write_csv(csv_path: Path, df: pd.DataFrame, stage_ids: Any = None) -> None:
    """
    Atomic CSV write using temp file pattern (like _atomic_write_json).
    Also emits a JSON sidecar with summary metadata for reproducibility.
    """
    _with_file_lock(csv_path, lambda: _write_csv_unlocked(csv_path, df, stage_ids=stage_ids))


def _write_prepared_csv_unlocked(csv_path: Path, prepared_df: pd.DataFrame, resolved_stage_ids: Sequence[int]) -> None:
    """Write a prepared CSV while the caller already owns the CSV lock."""
    unique_tag = f".tmp.{os.getpid()}_{threading.get_ident()}_{int(time.time()*1e9)}"
    tmp = csv_path.with_suffix(csv_path.suffix + unique_tag)
    prepared_df.to_csv(tmp, index=False)
    try:
        os.replace(tmp, csv_path)
        metadata = _extract_csv_metadata(prepared_df, csv_path=csv_path, explicit_stage_ids=resolved_stage_ids)
        _write_csv_metadata(csv_path, metadata)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def _write_csv_unlocked(csv_path: Path, df: pd.DataFrame, stage_ids: Any = None) -> None:
    """Resolve stage metadata and write CSV while the caller already owns the CSV lock."""
    resolved_stage_ids = _resolve_stage_ids(csv_path, explicit_stage_ids=stage_ids, df=df)
    prepared_df = _ensure_stage_columns(df, resolved_stage_ids)
    _write_prepared_csv_unlocked(csv_path, prepared_df, resolved_stage_ids)

def _robust_read_csv(path: Path, wait_lock_s: float = 1.0, **kwargs) -> pd.DataFrame:
    """
    Safely read CSVs that may be mid-write: briefly wait on a lock, prefer the
    Python engine, and skip malformed lines instead of crashing.
    """
    if path is None:
        return pd.DataFrame()
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()

    lock = path.with_suffix(path.suffix + ".lock")
    t0 = time.time()
    while lock.exists() and (time.time() - t0) < wait_lock_s:
        time.sleep(0.05)

    read_kwargs: Dict[str, t.Any] = {"encoding_errors": "ignore"}
    read_kwargs.update(kwargs)
    bad_count = [0]

    if "on_bad_lines" not in read_kwargs:
        def _capture_bad_line(bad_line: t.List[str]) -> t.Optional[t.List[str]]:
            bad_count[0] += 1
            return None  # skip the malformed line
        read_kwargs["on_bad_lines"] = _capture_bad_line
        read_kwargs.setdefault("engine", "python")
    elif callable(read_kwargs.get("on_bad_lines")) and "engine" not in read_kwargs:
        read_kwargs["engine"] = "python"

    try:
        df = pd.read_csv(str(path), **read_kwargs)
        if bad_count[0] > 0:
            print(f"⚠️  Skipped {bad_count[0]} malformed row(s) in {path.name}; re-running affected values will regenerate them.")
        return df
    except Exception:
        try:
            return pd.read_csv(str(path), **read_kwargs)
        except Exception:
            return pd.DataFrame()


_STAGE_CSV_BASENAMES = {
    "ser": "ser_vs_nm_{mode}",
    "lod": "lod_vs_distance_{mode}",
    "dist": "ser_snr_vs_distance_{mode}",
    "isi": "isi_tradeoff_{mode}",
    "device": "device_fom_{mode}",
    "guard": "guard_tradeoff_{mode}",
    "guard_frontier": "guard_frontier_{mode}",
}

_STAGE_IDS_BY_KEY = {
    "ser": (1,),
    "lod": (2,),
    "dist": (2,),
    "device": (3,),
    "isi": (4,),
    "guard": (4,),
    "guard_frontier": (4,),
    "hds": (12,),
    "noise_only": (1,),
}

_ARTIFACT_STAGE_HINTS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("ser_snr_vs_distance_", (2,)),
    ("lod_vs_distance_", (2,)),
    ("guard_frontier_", (4,)),
    ("guard_tradeoff_", (4,)),
    ("isi_tradeoff_", (4,)),
    ("device_fom_", (3,)),
    ("hybrid_hds_grid", (12,)),
    ("noise_only_", (1,)),
    ("ser_vs_nm_", (1,)),
)


def _ablation_token(use_ctrl: bool) -> str:
    return "ctrl" if use_ctrl else "noctrl"


def _coerce_stage_ids(value: Any) -> Tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        if text.startswith("[") and text.endswith("]"):
            try:
                return _coerce_stage_ids(json.loads(text))
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        items: Iterable[Any] = [token.strip() for token in text.split(",")]
    elif isinstance(value, (list, tuple, set)):
        items = value
    else:
        items = [value]

    resolved: List[int] = []
    for item in items:
        if item is None:
            continue
        try:
            if pd.isna(item):
                continue
        except TypeError:
            pass
        try:
            resolved.append(int(item))
        except (TypeError, ValueError):
            continue
    return tuple(sorted(dict.fromkeys(resolved)))


def _artifact_stage_ids_from_path(path: Path) -> Tuple[int, ...]:
    candidate = path.name.lower()
    for suffix in (".csv.meta.json", ".meta.json", ".csv"):
        if candidate.endswith(suffix):
            candidate = candidate[: -len(suffix)]
            break
    for token, stage_ids in _ARTIFACT_STAGE_HINTS:
        if token in candidate:
            return stage_ids
    return ()


def _dataframe_stage_ids(df: Optional[pd.DataFrame]) -> Tuple[int, ...]:
    if df is None or df.empty:
        return ()
    resolved: List[int] = []
    if 'stage_ids' in df.columns:
        for value in df['stage_ids'].dropna().tolist():
            resolved.extend(_coerce_stage_ids(value))
    if 'stage_id' in df.columns:
        for value in df['stage_id'].dropna().tolist():
            resolved.extend(_coerce_stage_ids(value))
    return tuple(sorted(dict.fromkeys(resolved)))


def _metadata_stage_ids(metadata: Optional[Dict[str, Any]]) -> Tuple[int, ...]:
    if not isinstance(metadata, dict):
        return ()
    resolved = _coerce_stage_ids(metadata.get("stage_ids"))
    if resolved:
        return resolved
    return _coerce_stage_ids(metadata.get("stage_id"))


def _resolve_stage_ids(artifact_path: Path,
                       *,
                       explicit_stage_ids: Any = None,
                       metadata: Optional[Dict[str, Any]] = None,
                       df: Optional[pd.DataFrame] = None) -> Tuple[int, ...]:
    for candidate in (
        _coerce_stage_ids(explicit_stage_ids),
        _metadata_stage_ids(metadata),
        _artifact_stage_ids_from_path(artifact_path),
        _dataframe_stage_ids(df),
    ):
        if candidate:
            return candidate
    return ()


def _stage_metadata_fields(stage_ids: Sequence[int]) -> Dict[str, Any]:
    resolved = tuple(sorted({int(stage_id) for stage_id in stage_ids}))
    if not resolved:
        return {}
    payload: Dict[str, Any] = {"stage_ids": list(resolved)}
    if len(resolved) == 1:
        payload["stage_id"] = resolved[0]
    return payload


def _ensure_stage_columns(df: pd.DataFrame, stage_ids: Sequence[int]) -> pd.DataFrame:
    resolved = tuple(sorted({int(stage_id) for stage_id in stage_ids}))
    enriched = df.copy()
    for column, current_version in NUMERICAL_MODEL_VERSION_COLUMNS.items():
        if column not in enriched.columns:
            enriched[column] = current_version
            continue
        version_text = enriched[column].astype('string').str.strip()
        missing_version = enriched[column].isna() | (version_text == '')
        if missing_version.any():
            enriched.loc[missing_version, column] = current_version
    if df.empty or not resolved:
        return enriched

    stage_blob = json.dumps(list(resolved), separators=(",", ":"))
    if len(resolved) == 1:
        stage_id = resolved[0]
        enriched['stage_id'] = stage_id
        if 'stage_ids' in enriched.columns:
            enriched['stage_ids'] = stage_blob
        return enriched

    enriched['stage_ids'] = stage_blob
    if 'stage_id' in enriched.columns:
        enriched['stage_id'] = pd.NA
    return enriched


def _filter_transport_model_dataframe(
    df: pd.DataFrame,
    transport_model_version: Optional[str] = TRANSPORT_MODEL_VERSION,
    electrical_noise_model_version: Optional[str] = ELECTRICAL_NOISE_MODEL_VERSION,
    rng_stream_schema_version: Optional[str] = RNG_STREAM_SCHEMA_VERSION,
) -> pd.DataFrame:
    """Keep only rows matching the complete active numerical-model identity."""
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
    required_versions = {
        'transport_model_version': transport_model_version,
        'electrical_noise_model_version': electrical_noise_model_version,
        'rng_stream_schema_version': rng_stream_schema_version,
    }
    compatible = pd.Series(True, index=df.index, dtype=bool)
    for column, expected in required_versions.items():
        if not expected:
            continue
        if column not in df.columns:
            return pd.DataFrame(columns=df.columns)
        compatible &= df[column].astype(str).str.strip() == str(expected)
    return df[compatible].copy()


def _stage_csv_paths(stage: str,
                     data_dir: Path,
                     mode: str,
                     suffix: str,
                     use_ctrl: bool) -> Tuple[Path, Path, Path]:
    template = _STAGE_CSV_BASENAMES[stage]
    base = template.format(mode=mode.lower())
    canonical = data_dir / f"{base}{suffix}.csv"
    token = _ablation_token(use_ctrl)
    branch = data_dir / f"{base}__{token}{suffix}.csv"
    other_token = "noctrl" if token == "ctrl" else "ctrl"
    other_branch = data_dir / f"{base}__{other_token}{suffix}.csv"
    return canonical, branch, other_branch


def _dedupe_ser_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    nm_key = None
    for cand in ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol"):
        if cand in df.columns:
            nm_key = cand
            break
    if nm_key is None:
        return df
    subset = [nm_key]
    if 'use_ctrl' in df.columns:
        subset.append('use_ctrl')
    return df.drop_duplicates(subset=subset, keep='last').sort_values(subset)


def _dedupe_lod_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or 'distance_um' not in df.columns:
        return df
    df = df.copy()
    keys = ['distance_um']
    if 'use_ctrl' in df.columns:
        keys.append('use_ctrl')
    if 'lod_nm' in df.columns:
        df['__is_valid__'] = pd.to_numeric(df['lod_nm'], errors='coerce').gt(0) & np.isfinite(pd.to_numeric(df['lod_nm'], errors='coerce'))
        ordered = df.sort_index()
        latest = ordered.groupby(keys, as_index=False, group_keys=False).tail(1)
        valid = ordered[ordered['__is_valid__']].groupby(keys, as_index=False, group_keys=False).tail(1)
        result = pd.concat([latest, valid]).drop_duplicates(subset=keys, keep='last').drop(columns=['__is_valid__'])
    else:
        result = df.drop_duplicates(subset=keys, keep='last')
    return result.sort_values(keys)


def _dedupe_distance_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or 'distance_um' not in df.columns:
        return df
    keys = ['distance_um']
    if 'use_ctrl' in df.columns:
        keys.append('use_ctrl')
    return df.drop_duplicates(subset=keys, keep='last').sort_values(keys)


def _dedupe_isi_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys: List[str] = []
    if 'distance_um' in df.columns:
        keys.append('distance_um')
    if 'pipeline.guard_factor' in df.columns:
        keys.append('pipeline.guard_factor')
    elif 'guard_factor' in df.columns:
        keys.append('guard_factor')
    if 'use_ctrl' in df.columns:
        keys.append('use_ctrl')
    if not keys:
        return df
    return df.drop_duplicates(subset=keys, keep='last').sort_values(keys)


def _dedupe_device_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """De-duplicate device FoM sweeps on (param_type, param_value, use_ctrl)."""
    if df.empty:
        return df
    df = df.copy()
    if 'param_value' in df.columns:
        df['param_value'] = pd.to_numeric(df['param_value'], errors='coerce')
    keys: List[str] = []
    if 'param_type' in df.columns:
        keys.append('param_type')
    if 'param_value' in df.columns:
        keys.append('param_value')
    if 'use_ctrl' in df.columns:
        keys.append('use_ctrl')
    if not keys:
        return df
    return df.drop_duplicates(subset=keys, keep='last').sort_values(keys)


def _dedupe_guard_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """De-duplicate guard trade-off sweeps on (distance_um, guard_factor, use_ctrl)."""
    if df.empty:
        return df
    guard_col = 'guard_factor' if 'guard_factor' in df.columns else 'pipeline.guard_factor' if 'pipeline.guard_factor' in df.columns else None
    if guard_col is None:
        return df
    df = df.copy()
    df['distance_um'] = pd.to_numeric(df.get('distance_um', pd.Series(dtype=float)), errors='coerce')
    df[guard_col] = pd.to_numeric(df[guard_col], errors='coerce')
    if 'use_ctrl' in df.columns:
        df['use_ctrl'] = df['use_ctrl'].astype(bool)
    keys = ['distance_um', guard_col]
    if 'use_ctrl' in df.columns:
        keys.append('use_ctrl')
    return df.dropna(subset=keys).drop_duplicates(subset=keys, keep='last').sort_values(keys)


def _dedupe_guard_frontier_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """De-duplicate guard frontier rows on (distance_um, use_ctrl)."""
    if df.empty:
        return df
    df = df.copy()
    df['distance_um'] = pd.to_numeric(df.get('distance_um', pd.Series(dtype=float)), errors='coerce')
    if 'use_ctrl' in df.columns:
        df['use_ctrl'] = df['use_ctrl'].astype(bool)
    keys = ['distance_um']
    if 'use_ctrl' in df.columns:
        keys.append('use_ctrl')
    return df.dropna(subset=keys).drop_duplicates(subset=keys, keep='last').sort_values(keys)


def _row_use_ctrl(row: Dict[str, Any], default: Optional[bool] = None) -> Optional[bool]:
    if 'use_ctrl' in row:
        val = row['use_ctrl']
        if pd.isna(val):
            return default
        if isinstance(val, bool):
            return val
        txt = str(val).strip().lower()
        if txt in {"true", "1", "t", "yes"}:
            return True
        if txt in {"false", "0", "f", "no"}:
            return False
        try:
            return bool(int(float(txt)))
        except (TypeError, ValueError):
            return default
    return default


def _lod_row_is_valid(row: Dict[str, Any]) -> bool:
    value = row.get('lod_nm')
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    try:
        val = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val) and val > 0.0


def _extract_numeric(row: Dict[str, Any], *candidates: str) -> Optional[float]:
    for key in candidates:
        if key in row:
            val = row[key]
            if pd.isna(val):
                continue
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return None


class _StageBranchAccumulator:
    """Streaming accumulator for per-ablation branch CSV updates."""

    def __init__(self,
                 stage: str,
                 default_use_ctrl: Optional[bool] = None,
                 filter_use_ctrl: Optional[bool] = None) -> None:
        self.stage = stage
        self.default_use_ctrl = default_use_ctrl
        self.filter_use_ctrl = filter_use_ctrl
        self._records: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._seq = 0

    def add_dataframe(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        for row in df.to_dict(orient="records"):
            row_dict = {str(k): v for k, v in row.items()}
            self.add_row(row_dict)

    def add_row(self, row: Dict[str, Any]) -> None:
        local = dict(row)
        use_ctrl = _row_use_ctrl(local, self.default_use_ctrl)
        if self.filter_use_ctrl is not None and use_ctrl is not None and use_ctrl != self.filter_use_ctrl:
            return
        if use_ctrl is None and self.default_use_ctrl is not None:
            use_ctrl = self.default_use_ctrl
        if use_ctrl is not None:
            local['use_ctrl'] = bool(use_ctrl)
        key = self._make_key(local, use_ctrl)
        if key is None:
            self._seq += 1
            return
        status = self._status(local)
        existing = self._records.get(key)
        if existing is None or self._should_replace(existing['__status__'], status):
            local['__status__'] = status
            self._records[key] = local
        self._seq += 1

    def finalize(self, dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame()
        rows = []
        for record in self._records.values():
            rec = dict(record)
            rec.pop('__status__', None)
            rows.append(rec)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return dedupe_fn(df)

    def _make_key(self, row: Dict[str, Any], use_ctrl: Optional[bool]) -> Optional[Tuple[Any, ...]]:
        if self.stage == "ser":
            nm_val = _extract_numeric(row, "pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol")
            if nm_val is None:
                return None
            return (canonical_value_key(nm_val), use_ctrl)
        if self.stage == "lod":
            dist_val = _extract_numeric(row, "distance_um")
            if dist_val is None:
                return None
            return (int(round(dist_val)), use_ctrl)
        if self.stage == "isi":
            gf_val = _extract_numeric(row, "pipeline.guard_factor", "guard_factor")
            if gf_val is None:
                return None
            dist_val = _extract_numeric(row, "distance_um")
            dist_key = canonical_value_key(dist_val) if dist_val is not None else None
            return (dist_key, canonical_value_key(gf_val), use_ctrl)
        if self.stage == "device":
            ptype = row.get("param_type")
            pv = _extract_numeric(row, "param_value")
            if pv is None:
                raw = row.get("param_value")
                if raw is None:
                    return None
                try:
                    pv = float(raw)
                except (TypeError, ValueError):
                    return None
            return (str(ptype), canonical_value_key(pv), use_ctrl)
        if self.stage == "guard":
            dist_val = _extract_numeric(row, "distance_um")
            gf_val = _extract_numeric(row, "pipeline.guard_factor", "guard_factor")
            if dist_val is None or gf_val is None:
                return None
            return (canonical_value_key(dist_val), canonical_value_key(gf_val), use_ctrl)
        if self.stage == "guard_frontier":
            dist_val = _extract_numeric(row, "distance_um")
            if dist_val is None:
                return None
            return (canonical_value_key(dist_val), use_ctrl)
        return None

    def _status(self, row: Dict[str, Any]) -> Tuple[int, int]:
        if self.stage == "lod":
            priority = 1 if _lod_row_is_valid(row) else 0
        else:
            priority = 0
        return (priority, self._seq)

    @staticmethod
    def _should_replace(existing: Tuple[int, int], new: Tuple[int, int]) -> bool:
        if new[0] > existing[0]:
            return True
        if new[0] == existing[0] and new[1] >= existing[1]:
            return True
        return False


def _load_stage_csv(stage: str,
                    csv_path: Path,
                    dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame],
                    use_ctrl: Optional[bool] = None,
                    filter_use_ctrl: Optional[bool] = None) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    acc = _StageBranchAccumulator(stage, default_use_ctrl=use_ctrl, filter_use_ctrl=filter_use_ctrl)
    try:
        for chunk in pd.read_csv(csv_path, chunksize=50_000):
            chunk = _filter_transport_model_dataframe(chunk)
            if chunk.empty:
                continue
            acc.add_dataframe(chunk)
    except Exception:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return pd.DataFrame()
        df = _filter_transport_model_dataframe(df)
        acc.add_dataframe(df)
    return acc.finalize(dedupe_fn)


def _load_existing_lod_dataframe(data_dir: Path,
                                 mode: str,
                                 suffix: str,
                                 use_ctrl: bool) -> Tuple[pd.DataFrame, Optional[Path]]:
    """
    Load the best available LoD dataframe for the active CTRL branch.

    Preference order mirrors the stage workflow:
    1) per-CTRL branch CSV
    2) canonical CSV filtered to the active CTRL state
    """
    lod_csv, lod_csv_branch, _ = _stage_csv_paths("lod", data_dir, mode, suffix, use_ctrl)
    branch_df = _load_stage_csv(
        "lod",
        lod_csv_branch,
        _dedupe_lod_dataframe,
        use_ctrl=use_ctrl,
        filter_use_ctrl=use_ctrl,
    )
    if not branch_df.empty:
        return branch_df, lod_csv_branch

    canonical_df = _load_stage_csv(
        "lod",
        lod_csv,
        _dedupe_lod_dataframe,
        use_ctrl=use_ctrl,
        filter_use_ctrl=use_ctrl,
    )
    if not canonical_df.empty:
        return canonical_df, lod_csv

    return pd.DataFrame(), None


def _filter_dataframe_by_correlation_mode(df: Optional[pd.DataFrame],
                                          correlation_mode: Optional[str]) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    if df.empty:
        return df
    corr_mode = str(correlation_mode or "").strip().lower()
    if not corr_mode:
        return df.copy()
    if "correlation_mode" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    corr_series = df["correlation_mode"].astype(str).str.strip().str.lower()
    return df[corr_series == corr_mode].copy()


def _clear_csv_with_metadata(csv_path: Path) -> None:
    meta_path = csv_path.with_suffix(csv_path.suffix + ".meta.json")
    for path in (csv_path, meta_path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


def _csv_has_data_rows(csv_path: Path) -> bool:
    """True when the table exists and holds at least one row below its header."""
    try:
        return csv_path.is_file() and not pd.read_csv(csv_path, nrows=1).empty
    except (OSError, ValueError):
        return False


def _update_branch_csv(stage: str,
                       branch_csv: Path,
                       new_frames: Iterable[pd.DataFrame],
                       use_ctrl: bool,
                       dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame],
                       existing_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    flush_staged_rows(branch_csv)
    acc = _StageBranchAccumulator(stage, default_use_ctrl=use_ctrl)
    if existing_df is not None and not existing_df.empty:
        acc.add_dataframe(existing_df)
    elif branch_csv.exists():
        existing_df = _load_stage_csv(stage, branch_csv, dedupe_fn, use_ctrl=use_ctrl)
        if not existing_df.empty:
            acc.add_dataframe(existing_df)
    for frame in new_frames:
        if frame is not None and not frame.empty:
            acc.add_dataframe(frame)
    combined = acc.finalize(dedupe_fn)
    if not combined.empty:
        _atomic_write_csv(branch_csv, combined, stage_ids=_STAGE_IDS_BY_KEY.get(stage))
    return combined


def _discover_stage_suffixes(stage: str, mode: str, data_dir: Path) -> Set[str]:
    template = _STAGE_CSV_BASENAMES.get(stage)
    if template is None:
        return {""}
    stem = template.format(mode=mode.lower())
    suffixes: Set[str] = set()
    for path in data_dir.glob(f"{stem}*.csv"):
        if not path.is_file():
            continue
        stem_full = path.stem
        base_stem = stem_full.split("__", 1)[0]
        if not base_stem.startswith(stem):
            continue
        suffix = base_stem[len(stem):]
        suffixes.add(suffix)
    return suffixes or {""}


def merge_ablation_csvs_for_modes(modes: Sequence[str],
                                  stages: Optional[Sequence[str]] = None,
                                  data_dir: Optional[Path] = None) -> None:
    target_dir = data_dir or (project_root / "results" / "data")
    if not target_dir.exists():
        print(f"⚠️  Results data directory missing: {target_dir}")
        return
    dedupe_map: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
        "ser": _dedupe_ser_dataframe,
        "lod": _dedupe_lod_dataframe,
        "dist": _dedupe_distance_dataframe,
        "isi": _dedupe_isi_dataframe,
        "device": _dedupe_device_dataframe,
        "guard": _dedupe_guard_dataframe,
        "guard_frontier": _dedupe_guard_frontier_dataframe,
    }
    selected_stages = list(stages) if stages else list(dedupe_map.keys())
    for stage in selected_stages:
        if stage not in dedupe_map:
            print(f"⚠️  Unknown stage '{stage}' requested; skipping.")
            continue
        dedupe_fn = dedupe_map[stage]
        for mode in modes:
            if not mode:
                continue
            suffixes = _discover_stage_suffixes(stage, mode, target_dir)
            for suffix in sorted(suffixes):
                canonical, branch_ctrl, branch_other = _stage_csv_paths(stage, target_dir, mode, suffix, True)
                _, branch_noctrl, _ = _stage_csv_paths(stage, target_dir, mode, suffix, False)
                _ensure_ablation_branch(stage, canonical, branch_ctrl, True, True, dedupe_fn)
                _ensure_ablation_branch(stage, canonical, branch_noctrl, False, True, dedupe_fn)
                _merge_branch_csv(canonical, [branch_ctrl, branch_noctrl], dedupe_fn)
                merged = _load_stage_csv(stage, canonical, dedupe_fn) if canonical.exists() else pd.DataFrame()
                suffix_label = suffix if suffix else ""
                if not merged.empty:
                    print(f"   ↪︎ Merged {stage.upper()} ({mode}{suffix_label}) — {len(merged)} rows")
                else:
                    print(f"   ↪︎ No rows to merge for {stage.upper()} ({mode}{suffix_label})")


def _ensure_ablation_branch(stage: str,
                            canonical_csv: Path,
                            branch_csv: Path,
                            use_ctrl: bool,
                            resume: bool,
                            dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
    """
    Guarantee the per-ablation branch file exists when resuming, seeding it from the
    canonical CSV if necessary. Returns the current branch dataframe (deduped).
    """
    if branch_csv.exists():
        branch_df = _load_stage_csv(stage, branch_csv, dedupe_fn, use_ctrl=use_ctrl)
        if not branch_df.empty:
            return branch_df
    if resume and canonical_csv.exists():
        branch_df = _load_stage_csv(stage, canonical_csv, dedupe_fn,
                                    use_ctrl=use_ctrl, filter_use_ctrl=use_ctrl)
        if not branch_df.empty:
            _atomic_write_csv(branch_csv, branch_df, stage_ids=_STAGE_IDS_BY_KEY.get(stage))
            return branch_df
    return pd.DataFrame()


def _merge_branch_csv(canonical_csv: Path,
                      branch_paths: List[Path],
                      dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    for path in branch_paths + [canonical_csv]:
        flush_staged_rows(path)
    canonical_frame = pd.DataFrame()
    branch_frames: List[pd.DataFrame] = []
    # Canonical must be read first so newer branch rows win during keep='last' de-dupe.
    for path in [canonical_csv] + branch_paths:
        if path.exists():
            try:
                frame = _filter_transport_model_dataframe(pd.read_csv(path))
                if not frame.empty:
                    if path == canonical_csv:
                        canonical_frame = frame
                    else:
                        branch_frames.append(frame)
            except Exception as exc:
                print(f"⚠️  Warning: could not read {path.name} during merge ({exc})")
    # Single-configuration tables keep, per CTRL state, the configuration of their branches;
    # the other canonical rows are first moved to the table's archive with this module's writer.
    if (not canonical_frame.empty
            and stage_results_service.stage_for_csv(canonical_csv) in stage_results_service.SINGLE_CONFIGURATION_STAGES):
        canonical_frame = stage_results_service.drop_canonical_rows_of_other_configurations(
            canonical_frame,
            branch_frames,
            table_csv=canonical_csv,
            with_lock=_with_file_lock,
            write_unlocked=_write_prepared_csv_unlocked,
        )
    frames = [frame for frame in [canonical_frame] + branch_frames if not frame.empty]
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    combined = dedupe_fn(combined)
    _atomic_write_csv(canonical_csv, combined)


def _atomic_write_json(json_path: Path, payload: Dict[str, Any]) -> None:
    tmp = json_path.with_suffix(json_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    for attempt in range(1, 4):
        try:
            os.replace(tmp, json_path)
            break
        except PermissionError:
            if attempt == 3:
                try:
                    tmp.unlink(missing_ok=True)  # type: ignore[arg-type]
                except Exception:
                    pass
                raise
            try:
                if json_path.exists():
                    os.chmod(json_path, stat.S_IWRITE | stat.S_IREAD)
            except Exception:
                pass
            time.sleep(0.1 * attempt)


def _noise_fingerprint(mode: str,
                       suffix: str,
                       nm_values: Sequence[Union[int, float]],
                       lod_distance_grid: Sequence[Union[int, float]],
                       noise_seeds: Sequence[int],
                       noise_seq_len: int,
                       cfg: Dict[str, Any]) -> str:
    pipeline_cfg = cfg.get('pipeline', {})
    detection_cfg = cfg.get('detection', {})
    nt_cfg = cfg.get('neurotransmitters', {})
    da_cfg = nt_cfg.get('DA', {}) if isinstance(nt_cfg, dict) else {}
    payload = {
        "version": "v3_continuous_sequence_noise",
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "transport_cache_token": _transport_cache_token(cfg),
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
        "mode": mode,
        "suffix": suffix,
        "modulation": pipeline_cfg.get('modulation', mode),
        "detector_mode": pipeline_cfg.get('detector_mode', 'zscore'),
        "enable_isi": bool(pipeline_cfg.get('enable_isi', False)),
        "use_ctrl": bool(pipeline_cfg.get('use_control_channel', True)),
        "channel_profile": pipeline_cfg.get('channel_profile', 'tri'),
        "correlation_mode": _get_correlation_mode(cfg),
        "noise_token": _noise_cache_token(cfg),
        "oect_token": _stable_cache_token(cfg.get('oect', {})),
        "detection_token": _stable_cache_token(detection_cfg),
        "neurotransmitter_token": _stable_cache_token(nt_cfg),
        "decision_window_policy": detection_cfg.get('decision_window_policy', 'fraction_of_ts'),
        "decision_window_fraction": detection_cfg.get('decision_window_fraction'),
        "decision_window_anchor": detection_cfg.get('decision_window_anchor'),
        "min_decision_samples": detection_cfg.get('min_decision_samples'),
        "sweep_use_policy_window": bool(cfg.get('_sweep_use_policy_window', False)),
        "min_decision_window_s": float(cfg.get('_min_decision_window_s',
                                               pipeline_cfg.get('min_decision_window_s', 0.0))),
        "guard_factor": pipeline_cfg.get('guard_factor', 0.1),
        "min_symbol_period_s": pipeline_cfg.get('min_symbol_period_s', 5.0),
        "da_D_m2_s": float(da_cfg.get('D_m2_s', float('nan'))) if isinstance(da_cfg, dict) else float('nan'),
        "da_lambda": float(da_cfg.get('lambda', float('nan'))) if isinstance(da_cfg, dict) else float('nan'),
        "nm_values": [float(v) for v in nm_values],
        "distance_grid": [float(v) for v in lod_distance_grid],
        "noise_seq_len": int(noise_seq_len),
        "noise_seed_count": len(noise_seeds),
        "noise_seed_hash": hashlib.sha256(
            ",".join(str(int(s)) for s in noise_seeds).encode('utf-8')
        ).hexdigest(),
        "dt_s": float(cfg.get("sim", {}).get("dt_s", 0.01)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()


def _load_noise_meta(meta_path: Path) -> Optional[Dict[str, Any]]:
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _quarantine_runtime_artifact(meta_path, "corrupt_noise_metadata", exc)
        return None


def _extract_csv_metadata(df: pd.DataFrame,
                          *,
                          csv_path: Optional[Path] = None,
                          explicit_stage_ids: Any = None) -> Dict[str, Any]:
    """
    Build a reproducibility-friendly metadata summary for a results DataFrame.
    """
    meta: Dict[str, Any] = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        **NUMERICAL_MODEL_VERSION_COLUMNS,
    }

    if csv_path is not None:
        meta.update(_stage_metadata_fields(_resolve_stage_ids(csv_path, explicit_stage_ids=explicit_stage_ids, df=df)))

    numeric_candidates = [
        "symbol_period_s",
        "decision_window_s",
        "guard_factor",
        "Nm_per_symbol",
        "distance_um",
        "T_release_ms",
        "noise_sigma_single",
        "noise_sigma_I_diff",
        "noise_sigma_diff_charge",
        "I_dc_used_A",
        "gm_S",
        "C_tot_F",
        "rho_pre_ctrl",
        "rho_cc",
    ]

    medians: Dict[str, float] = {}
    for col in numeric_candidates:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan).dropna()
            if not series.empty:
                medians[col] = float(series.median())
    if medians:
        meta["medians"] = medians

    categorical_candidates = [
        "mode",
        "correlation_mode",
        "detector_mode",
        "burst_shape",
        "use_ctrl",
    ]
    categories: Dict[str, List[str]] = {}
    for col in categorical_candidates:
        if col in df.columns:
            unique_vals = df[col].dropna().unique().tolist()
            if unique_vals:
                categories[col] = [str(v) for v in unique_vals]
    if categories:
        meta["categories"] = categories

    return meta


def _write_csv_metadata(csv_path: Path, metadata: Dict[str, Any]) -> None:
    """
    Persist metadata JSON next to the CSV (same basename + `.meta.json`).
    """
    meta_path = csv_path.with_suffix(csv_path.suffix + ".meta.json")
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    metadata = dict(metadata)
    metadata.update(_stage_metadata_fields(_resolve_stage_ids(csv_path, metadata=metadata)))
    for key, current_version in NUMERICAL_MODEL_VERSION_COLUMNS.items():
        metadata[key] = current_version
    metadata["generated_at"] = time.time()
    metadata.setdefault("source_csv", str(csv_path))
    if os.environ.get("MCVD_RUN_FINGERPRINT"):
        metadata["run_master_fingerprint"] = os.environ["MCVD_RUN_FINGERPRINT"]
    if os.environ.get("MCVD_RUN_CONFIG_SHA256"):
        metadata["run_master_config_sha256"] = os.environ["MCVD_RUN_CONFIG_SHA256"]
    if os.environ.get("MCVD_RUN_PRESET"):
        metadata["run_master_preset"] = os.environ["MCVD_RUN_PRESET"]
    with open(tmp_meta, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_meta, meta_path)

def _with_file_lock(path: Path, fn: Callable[[], None], timeout_s: float = 60.0) -> None:
    """Very small cross-platform lock via .lock sentinel file."""
    lock = path.with_suffix(path.suffix + ".lock")
    t0 = time.time()
    while True:
        try:
            # O_CREAT|O_EXCL -> exclusive create
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            try:
                fn()
            finally:
                try:
                    lock.unlink(missing_ok=True)
                except Exception:
                    pass
            return
        except FileExistsError:
            if (time.time() - t0) > timeout_s:
                raise RuntimeError(
                    f"CSV lock timeout ({timeout_s}s) for {path}; existing lock {lock} was not acquired. "
                    "Refusing to write without lock protection."
                )
            time.sleep(0.1)

def _staging_dir_for(csv_path: Path) -> Path:
    staging = csv_path.parent / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    return staging

def _shard_path(csv_path: Path) -> Path:
    pid = os.getpid()
    tid = threading.get_ident()
    staging = _staging_dir_for(csv_path)
    return staging / f"{csv_path.stem}__{pid}_{tid}.csv"

def flush_staged_rows(csv_path: Path) -> None:
    staging = csv_path.parent / ".staging"
    if not staging.exists():
        return
    pattern = f"{csv_path.stem}__*.csv"
    for shard in staging.glob(pattern):
        try:
            shard_df = _robust_read_csv(shard)
        except Exception:
            shard.unlink(missing_ok=True)
            continue
        if shard_df.empty:
            shard.unlink(missing_ok=True)
            continue
        shard_df = _filter_transport_model_dataframe(shard_df)
        if shard_df.empty:
            shard.unlink(missing_ok=True)
            continue

        def _append_shard() -> None:
            if csv_path.exists():
                try:
                    existing = _filter_transport_model_dataframe(_robust_read_csv(csv_path))
                    combined = pd.concat([existing, shard_df], ignore_index=True)
                except Exception:
                    combined = shard_df
            else:
                combined = shard_df
            _write_csv_unlocked(csv_path, combined)

        _with_file_lock(csv_path, _append_shard)
        shard.unlink(missing_ok=True)

def append_row_atomic(csv_path: Path,
                      row: Dict[str, Any],
                      columns: Optional[List[str]] = None,
                      stage_ids: Any = None) -> None:
    """
    Stage rows to per-worker shard files; use ``flush_staged_rows`` to merge them later.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if row.get('mode', '').startswith('CSK') and row.get('csk_store_combiner_meta', True):
        if 'combiner' not in row:
            row['combiner'] = row.get('csk_selected_combiner', row.get('csk_combiner', 'zscore'))
        if 'sigma_da' not in row:
            row['sigma_da'] = row.get('noise_sigma_da', np.nan)
        if 'sigma_sero' not in row:
            row['sigma_sero'] = row.get('noise_sigma_sero', np.nan)
        if 'rho_cc' not in row:
            row['rho_cc'] = row.get('rho_cc', 0.0)
        if 'leakage_frac' not in row:
            combiner = row.get('combiner', 'zscore')
            row['leakage_frac'] = row.get('csk_leakage_frac', 0.0) if combiner == 'leakage' else np.nan
        row.setdefault('csk_levels', row.get('M', 4))
        row.setdefault('csk_target_channel', 'DA')

    resolved_stage_ids = _resolve_stage_ids(csv_path, explicit_stage_ids=stage_ids)
    staged_row = dict(row)
    for column, current_version in NUMERICAL_MODEL_VERSION_COLUMNS.items():
        staged_row.setdefault(column, current_version)
    stage_fields = _stage_metadata_fields(resolved_stage_ids)
    if 'stage_id' in stage_fields:
        staged_row.setdefault('stage_id', stage_fields['stage_id'])
    if 'stage_ids' in stage_fields and len(resolved_stage_ids) > 1:
        staged_row.setdefault('stage_ids', json.dumps(stage_fields['stage_ids'], separators=(",", ":")))

    new_row = pd.DataFrame([staged_row])
    if columns is not None:
        ordered_columns = list(columns)
        for extra in (*NUMERICAL_MODEL_VERSION_COLUMNS, 'stage_id', 'stage_ids'):
            if extra in new_row.columns and extra not in ordered_columns:
                ordered_columns.append(extra)
        new_row = new_row.reindex(columns=ordered_columns)

    shard = _shard_path(csv_path)
    header = not shard.exists()
    new_row.to_csv(shard, mode='a', header=header, index=False)

def load_completed_values(csv_path: Path,
                          key: str,
                          use_ctrl: Optional[bool] = None,
                          correlation_mode: Optional[str] = None,
                          transport_model_version: Optional[str] = TRANSPORT_MODEL_VERSION,
                          resume_hash_by_value: Optional[Mapping[str, str]] = None,
                          resume_hash_column: str = "sweep_config_hash") -> set:
    """Return the set of completed sweep values for resume, optionally filtered by CTRL state."""
    if not csv_path.exists():
        return set()
    try:
        df = _robust_read_csv(csv_path)
        if df.empty:
            return set()

        df = _filter_transport_model_dataframe(
            df,
            transport_model_version,
            ELECTRICAL_NOISE_MODEL_VERSION,
            RNG_STREAM_SCHEMA_VERSION,
        )
        if df.empty:
            return set()
        
        # Filter by CTRL state if specified
        if use_ctrl is not None and 'use_ctrl' in df.columns:
            df = df[df['use_ctrl'] == use_ctrl]

        corr_mode = str(correlation_mode or "").strip().lower()
        if corr_mode:
            if 'correlation_mode' not in df.columns:
                return set()
            corr_series = df['correlation_mode'].astype(str).str.strip().str.lower()
            df = df[corr_series == corr_mode]
            if df.empty:
                return set()

        for cand in (key, 'pipeline_Nm_per_symbol', 'pipeline.Nm_per_symbol'):
            if cand in df.columns:
                numeric_vals = pd.to_numeric(df[cand], errors='coerce')
                if resume_hash_by_value:
                    if resume_hash_column not in df.columns:
                        return set()
                    completed: set[str] = set()
                    for idx, val in numeric_vals.dropna().items():
                        key_val = _value_key(val)
                        expected_hash = resume_hash_by_value.get(key_val)
                        if not expected_hash:
                            continue
                        row_hash = df.at[idx, resume_hash_column]
                        if pd.isna(row_hash):
                            continue
                        if str(row_hash) == str(expected_hash):
                            completed.add(key_val)
                    return completed
                vals = numeric_vals.dropna().tolist()
                # Normalize to canonical string keys (avoids float equality pitfalls)
                return set(_value_key(v) for v in vals)
    except Exception:
        pass
    return set()

def canonical_value_key(v):
    """Convert a numeric parameter value to a standard string key for CSV/cache lookups."""
    if isinstance(v, (int, float)):
        return f"{float(v):.10g}"
    return str(v)


def _value_key(v):
    """
    Backward-compatibility shim forwarding to the canonical value key helper.
    """
    return canonical_value_key(v)


# Settings that change neither the model nor the detector of a sweep: run control,
# sample size (seed count, sequence length), the grids of the stages, and noise
# payloads measured from the configuration itself.
_SWEEP_BASE_HASH_IGNORED_TOPLEVEL_KEYS: Set[str] = _CACHE_STRIP_TOPLEVEL_KEYS | {
    '_watchdog_secs',
    '_nonlod_watchdog_secs',
    '_seed_timeout_retry_budget',
    '_seed_restart_limit',
    '_stage13_target_ci',
    '_stage13_min_ci_seeds',
    '_last_lod_validation_seeds',
    '_last_lod_validation_symbols',
    '_last_lod_validation_errors',
    '_lod_seed_cache_hash',
    'Nm_range',
    'lod_distances_um',
    '_lod_distances_default',
    '_noise_freeze_map',
    '_noise_freeze_distance_map',
}
_SWEEP_BASE_HASH_IGNORED_PIPELINE_KEYS: Set[str] = _CACHE_STRIP_PIPELINE_KEYS | {
    'sequence_length',
    'distances_um',
}


def _sweep_base_config_hash(cfg: Dict[str, Any], sweep_param: str) -> str:
    """Return one hash for the configuration of a whole sweep.

    Unlike ``sweep_config_hash`` (one value per point, including the point's
    thresholds), it leaves out the swept value, the seeds and the settings listed
    above, so every row of one curve shares it and a run that only extends the
    sweep grid with the same configuration reproduces it.
    """
    cfg_hash = {key: value for key, value in cfg.items() if key not in _SWEEP_BASE_HASH_IGNORED_TOPLEVEL_KEYS}
    cfg_hash = deepcopy(cfg_hash)
    pipeline_cfg = cfg_hash.get('pipeline')
    if isinstance(pipeline_cfg, dict):
        for key in _SWEEP_BASE_HASH_IGNORED_PIPELINE_KEYS:
            pipeline_cfg.pop(key, None)
    section_path, _, field = str(sweep_param).rpartition('.')
    target: Any = cfg_hash
    for key in (section_path.split('.') if section_path else []):
        target = target.get(key) if isinstance(target, dict) else None
    if isinstance(target, dict):
        target.pop(field, None)
    payload = {
        'base_hash_schema': 'sweep_base_v1',
        'sweep_param': str(sweep_param),
        'cfg': _json_safe(cfg_hash),
        'transport_model_version': TRANSPORT_MODEL_VERSION,
        'electrical_noise_model_version': ELECTRICAL_NOISE_MODEL_VERSION,
        'rng_stream_schema_version': RNG_STREAM_SCHEMA_VERSION,
    }
    try:
        blob = json.dumps(payload, sort_keys=True, default=str)
    except TypeError:
        blob = json.dumps(str(payload), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode('utf-8')).hexdigest()[:16]


def _uniform_result_value(results: Sequence[Mapping[str, Any]], key: str, default: Any) -> Any:
    """Return the value that the seed results of one point report for ``key``."""
    values = []
    for record in results:
        value = record.get(key)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        if value not in values:
            values.append(value)
    if not values:
        return default
    if len(values) == 1:
        return values[0]
    return "|".join(str(value) for value in values)


def _cached_sanitized_freeze_payload(cfg_root: Dict[str, Any],
                                     param_name: str,
                                     param_value: Union[float, int],
                                     payload: Optional[Dict[str, Any]],
                                     *,
                                     keep_window: bool = True,
                                     keep_components: bool = True) -> Optional[Dict[str, Any]]:
    """Return a cached sanitized noise payload for the given parameter value."""
    if not isinstance(payload, dict) or not payload:
        return None
    cache_root = cfg_root.setdefault('_sanitized_freeze_cache', {})
    param_cache = cache_root.setdefault(param_name, {})
    key = f"{_value_key(param_value)}|w{int(keep_window)}|c{int(keep_components)}"
    if key in param_cache:
        cached = param_cache[key]
        return deepcopy(cached) if cached is not None else None
    sanitized = _sanitize_frozen_noise_payload(
        payload,
        keep_window=keep_window,
        keep_components=keep_components
    )
    param_cache[key] = deepcopy(sanitized) if sanitized else None
    return deepcopy(sanitized) if sanitized else None


def _get_distance_freeze_payload(cfg_root: Dict[str, Any],
                                 distance_um: float,
                                 *,
                                 keep_window: bool = True) -> Optional[Dict[str, Any]]:
    """Fetch a sanitized distance-based freeze payload with caching."""
    noise_distance_map = cfg_root.get('_noise_freeze_distance_map', {})
    if not isinstance(noise_distance_map, dict):
        return None
    payload = noise_distance_map.get(_value_key(float(distance_um)))
    return _cached_sanitized_freeze_payload(
        cfg_root,
        "pipeline.distance_um",
        float(distance_um),
        payload,
        keep_window=keep_window
    )


def _sanitize_thresholds_for_resume(th: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key, value in th.items():
        if key in ('_calibration_trace', '__meta__'):
            continue
        clean[key] = value
    return clean


def _float_close(a: float, b: float, rel: float = 1e-8, abs_tol: float = 1e-12) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b), 1.0))


def _derive_hds_nm_values(lod_entry: Optional[Dict[str, Any]],
                          lod_state: Optional[Dict[str, Any]],
                          default_nm_values: Sequence[Union[int, float]],
                          nm_min_default: int,
                          nm_max_default: int) -> List[int]:
    candidates: Set[int] = {max(50, int(float(v))) for v in default_nm_values if float(v) > 0}
    nm_min = nm_min_default
    nm_max = nm_max_default

    if lod_state:
        try:
            nm_min_state = int(float(lod_state.get("nm_min", nm_min_default)))
            nm_min = max(nm_min, nm_min_state)
        except Exception:
            pass
        try:
            nm_max_state = int(float(lod_state.get("nm_max", nm_max_default)))
            nm_max = min(nm_max, nm_max_state)
        except Exception:
            pass
        tested = lod_state.get("tested", {})
        if isinstance(tested, dict):
            for key in tested.keys():
                try:
                    candidates.add(max(50, int(float(key))))
                except Exception:
                    continue

    lod_nm_val = None
    if lod_entry and math.isfinite(float(lod_entry.get("lod_nm", float("nan")))):
        lod_nm_val = max(50, int(float(lod_entry["lod_nm"])))
        rel_steps = [0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0]
        for ratio in rel_steps:
            nm = int(max(50, round(lod_nm_val * ratio)))
            candidates.add(nm)

    filtered = [nm for nm in candidates if nm_min <= nm <= nm_max]
    if not filtered:
        filtered = [nm for nm in candidates if nm_min_default <= nm <= nm_max_default]
    filtered_sorted = sorted(set(filtered))

    return filtered_sorted


def _replay_hds_from_lod_cache(dist_um: float,
                               cfg_base: Dict[str, Any],
                               nm_values: Sequence[int],
                               seeds: Sequence[int],
                               cache_tag: Optional[str],
                               expected_lod_seed_hash: Optional[str] = None,
                               correlation_mode: str = "") -> Optional[pd.DataFrame]:
    if not nm_values or not seeds:
        return None

    mode = cfg_base.get('pipeline', {}).get('modulation', '')
    if mode != 'Hybrid':
        return None
    if not cache_tag:
        return None

    use_ctrl = bool(cfg_base.get('pipeline', {}).get('use_control_channel', True))
    Ts_expected = float(cfg_base.get('pipeline', {}).get('symbol_period_s', float('nan')))
    window_expected = float(cfg_base.get('detection', {}).get('decision_window_s', float('nan')))
    baseline_expected = str(cfg_base.get('pipeline', {}).get('calibration_baseline_id', '') or '')
    seq_len_expected = int(cfg_base.get('pipeline', {}).get('sequence_length', 0))
    corr_expected = str(correlation_mode or "").strip().lower()

    cache_candidates: List[Optional[str]] = []
    base_tag = cache_tag[:-4] if cache_tag.endswith('_hds') else cache_tag
    cache_candidates.append(base_tag)
    if base_tag != cache_tag:
        cache_candidates.append(cache_tag)

    rows: List[Dict[str, Any]] = []

    for nm in nm_values:
        seed_payloads: Optional[List[Dict[str, Any]]] = None
        for tag in cache_candidates:
            candidate_payloads: List[Dict[str, Any]] = []
            for seed in seeds:
                payload = read_seed_cache(mode, "lod_search", nm, seed, use_ctrl, cache_tag=tag)
                if payload is None:
                    candidate_payloads = []
                    break
                if expected_lod_seed_hash and str(payload.get("__lod_seed_cache_hash", "")) != str(expected_lod_seed_hash):
                    candidate_payloads = []
                    break
                if corr_expected:
                    payload_corr = str(
                        payload.get("correlation_mode", payload.get("_correlation_mode", ""))
                        or ""
                    ).strip().lower()
                    if payload_corr and payload_corr != corr_expected:
                        candidate_payloads = []
                        break

                Ts_cache = payload.get('symbol_period_s')
                if math.isfinite(Ts_expected) and Ts_cache is not None and math.isfinite(float(Ts_cache)):
                    if not _float_close(float(Ts_cache), Ts_expected):
                        candidate_payloads = []
                        break

                window_cache = payload.get('decision_window_s')
                if math.isfinite(window_expected) and window_cache is not None and math.isfinite(float(window_cache)):
                    if not _float_close(float(window_cache), window_expected):
                        candidate_payloads = []
                        break

                baseline_cache = payload.get('calibration_baseline_id')
                if baseline_expected:
                    if str(baseline_cache or '') != baseline_expected:
                        candidate_payloads = []
                        break

                candidate_payloads.append(payload)

            if candidate_payloads:
                seed_payloads = candidate_payloads
                break

        if seed_payloads is None:
            return None

        seq_lengths = [int(p.get('sequence_length', 0)) for p in seed_payloads]
        total_symbols = sum(seq_lengths)
        expected_seq_len = seq_len_expected or (seq_lengths[0] if seq_lengths else 0)
        min_symbols_required = max(expected_seq_len * len(seeds), len(seeds) * 100)
        if total_symbols < max(min_symbols_required, expected_seq_len):
            return None

        total_errors = sum(int(p.get('errors', 0)) for p in seed_payloads)
        ser = total_errors / total_symbols if total_symbols > 0 else float('nan')

        mosk_errors = sum(int(p.get('subsymbol_errors', {}).get('mosk', 0)) for p in seed_payloads)
        csk_errors = sum(int(p.get('subsymbol_errors', {}).get('csk', 0)) for p in seed_payloads)
        mosk_ser = mosk_errors / total_symbols if total_symbols > 0 else float('nan')
        csk_ser = csk_errors / total_symbols if total_symbols > 0 else float('nan')

        mosk_correct_total = sum(int(p.get('n_mosk_correct', 0)) for p in seed_payloads)
        if mosk_correct_total <= 0 and total_symbols > 0:
            mosk_correct_total = max(total_symbols - mosk_errors, 0)

        conditional_csk_ser = csk_errors / mosk_correct_total if mosk_correct_total > 0 else 0.0
        mosk_exposure_frac = mosk_correct_total / total_symbols if total_symbols > 0 else 0.0

        mosk_error_pct = (mosk_errors / total_symbols * 100.0) if total_symbols > 0 else float('nan')
        csk_error_pct = (csk_errors / total_symbols * 100.0) if total_symbols > 0 else float('nan')
        hybrid_error_pct = ((mosk_errors + csk_errors) / total_symbols * 100.0) if total_symbols > 0 else float('nan')

        bits_per_symbol_csk_branch = 1.0
        if total_symbols > 0:
            bits_mosk_realized = (total_symbols - mosk_errors) / total_symbols
            bits_csk_realized = ((mosk_correct_total - csk_errors) / total_symbols) * bits_per_symbol_csk_branch
        else:
            bits_mosk_realized = float('nan')
            bits_csk_realized = float('nan')
        bits_total = bits_mosk_realized + bits_csk_realized if (math.isfinite(bits_mosk_realized) and math.isfinite(bits_csk_realized)) else float('nan')

        ci_low, ci_high = _wilson_interval(total_errors, total_symbols, z=1.96) if total_symbols > 0 else (float('nan'), float('nan'))

        detector_mode = str(next((p.get('detector_mode') for p in seed_payloads if p.get('detector_mode')), cfg_base.get('pipeline', {}).get('detector_mode', 'zscore'))).lower()
        baseline_ids = {str(p.get('calibration_baseline_id', '')).strip() for p in seed_payloads if p.get('calibration_baseline_id')}
        if baseline_expected:
            baseline_ids.add(baseline_expected)

        first_payload = seed_payloads[0]
        ctrl_auto = bool(first_payload.get('ctrl_auto_applied', cfg_base.get('_ctrl_auto', False)))
        rho_cc_measured = first_payload.get('rho_cc_measured')
        burst_shape = first_payload.get(
            'burst_shape',
            cfg_base.get('pipeline', {}).get('burst_shape', cfg_base.get('burst_shape', '')),
        )
        t_release_ms = first_payload.get('T_release_ms', float('nan'))
        burst_shape_source = first_payload.get('burst_shape_source', '')
        t_release_source = first_payload.get('T_release_ms_source', '')

        def _payload_float(payload: Dict[str, Any], key: str, default: float = float('nan')) -> float:
            try:
                val = payload.get(key, default)
                return float(val)
            except (TypeError, ValueError):
                return float('nan')

        snr_db = _payload_float(first_payload, 'snr_db')
        snr_db_csk_min = _payload_float(first_payload, 'snr_db_csk_min')
        snr_db_mosk = _payload_float(first_payload, 'snr_db_mosk')
        snr_db_amp = _payload_float(first_payload, 'snr_db_amp')
        snr_semantics = first_payload.get('snr_semantics')
        if not isinstance(snr_semantics, str) or not snr_semantics.strip():
            if mode in ("MoSK", "Hybrid"):
                snr_semantics = "MoSK contrast statistic (sign-aware DA vs SERO)"
            else:
                snr_semantics = "CSK Q-statistic (dual-channel combiner)"

        row: Dict[str, Any] = {
            'pipeline.Nm_per_symbol': float(nm),
            'Nm_per_symbol': float(nm),
            'ser': float(ser),
            'ser_ci_low': float(ci_low),
            'ser_ci_high': float(ci_high),
            'num_runs': len(seed_payloads),
            'symbols_evaluated': int(total_symbols),
            'sequence_length': int(expected_seq_len or (seq_lengths[0] if seq_lengths else 0)),
            'distance_um': float(dist_um),
            'use_ctrl': use_ctrl,
            'mode': mode,
            'detector_mode': detector_mode,
            'snr_db': float(snr_db),
            'snr_db_csk_min': float(snr_db_csk_min),
            'snr_db_mosk': float(snr_db_mosk),
            'snr_db_amp': float(snr_db_amp),
            'snr_semantics': snr_semantics,
            'symbol_period_s': float(Ts_expected),
            'decision_window_s': float(window_expected),
            'mosk_ser': float(mosk_ser),
            'csk_ser': float(csk_ser),
            'csk_ser_cond': float(conditional_csk_ser),
            'conditional_csk_ser': float(conditional_csk_ser),
            'csk_ser_eff': float(conditional_csk_ser * mosk_exposure_frac),
            'mosk_exposure_frac': float(mosk_exposure_frac),
            'mosk_correct_total': int(mosk_correct_total),
            'csk_exposure_rate': float(mosk_exposure_frac),
            'conditional_csk_error_given_exposure': float(conditional_csk_ser),
            'mosk_error_pct': float(mosk_error_pct),
            'csk_error_pct': float(csk_error_pct),
            'hybrid_total_error_pct': float(hybrid_error_pct),
            'hybrid_bits_per_symbol_mosk': float(bits_mosk_realized),
            'hybrid_bits_per_symbol_csk': float(bits_csk_realized),
            'hybrid_bits_per_symbol_total': float(bits_total),
            'rho_cc': float(cfg_base.get('noise', {}).get('rho_between_channels_after_ctrl', cfg_base.get('pipeline', {}).get('rho_cc', 0.0))),
            'rho_cc_measured': float(rho_cc_measured) if rho_cc_measured is not None else float('nan'),
            'ctrl_auto_applied': ctrl_auto,
            'calibration_frozen': any(bool(p.get('calibration_frozen', False)) for p in seed_payloads),
            'calibration_baseline_id': next(iter(baseline_ids)) if baseline_ids else '',
            'calibration_baseline_param': '',
            'calibration_baseline_value': float('nan'),
            'burst_shape': burst_shape,
            'T_release_ms': float(t_release_ms) if t_release_ms is not None else float('nan'),
            'burst_shape_source': str(burst_shape_source),
            'T_release_ms_source': str(t_release_source),
            'source': 'lod_cache_replay',
            'data_source': 'lod_cache_replay',
        }
        rows.append(row)

    return pd.DataFrame(rows) if rows else None


def _compute_hds_distance(dist_um: float,
                          cfg_base: Dict[str, Any],
                          nm_values: Sequence[int],
                          seeds: Sequence[int],
                          progress_mode: str,
                          resume: bool,
                          debug_calibration: bool,
                          cache_tag: str,
                          lod_anchor_nm: float = float('nan'),
                          correlation_mode: str = "") -> Optional[pd.DataFrame]:
    cfg_d = deepcopy(cfg_base)
    cfg_d['pipeline']['distance_um'] = float(dist_um)

    try:
        Ts = calculate_dynamic_symbol_period(float(dist_um), cfg_d)
        cfg_d['pipeline']['symbol_period_s'] = Ts
        min_win = _enforce_min_window(cfg_d, Ts)
        cfg_d['pipeline']['time_window_s'] = max(cfg_d['pipeline'].get('time_window_s', 0.0), min_win)
        cfg_d.setdefault('detection', {})
        cfg_d['detection']['decision_window_s'] = min_win
    except Exception:
        pass

    freeze_payload = _get_distance_freeze_payload(cfg_base, float(dist_um), keep_window=False)
    if freeze_payload:
        cfg_d['pipeline']['_frozen_noise'] = deepcopy(freeze_payload)
        cfg_d['_prefer_distance_freeze'] = True
    else:
        cfg_d['pipeline'].pop('_frozen_noise', None)
        cfg_d.pop('_prefer_distance_freeze', None)

    if not nm_values:
        return None

    # Attempt cache replay from LoD seed results first
    expected_lod_cache_hash: Optional[str] = None
    try:
        expected_lod_cache_hash = _lod_config_hash(cfg_d, 0.01, list(seeds))
    except Exception:
        expected_lod_cache_hash = None
    replay_df = _replay_hds_from_lod_cache(
        dist_um,
        cfg_d,
        nm_values,
        seeds,
        cache_tag,
        expected_lod_seed_hash=expected_lod_cache_hash,
        correlation_mode=correlation_mode,
    )
    if replay_df is not None:
        replay_df = replay_df.copy()
        replay_df['lod_anchor_nm'] = float(lod_anchor_nm)
        replay_df['correlation_mode'] = str(correlation_mode or "")
        return replay_df

    df_d = run_sweep(
        cfg_d,
        list(seeds),
        'pipeline.Nm_per_symbol',
        [float(n) for n in nm_values],
        f"HDS grid Hybrid (d={int(dist_um)} um)",
        progress_mode=progress_mode,
        persist_csv=None,
        resume=resume,
        debug_calibration=debug_calibration,
        cache_tag=cache_tag,
    )

    if df_d.empty:
        return None

    df_d = df_d.copy()
    df_d['distance_um'] = float(dist_um)
    df_d['lod_anchor_nm'] = float(lod_anchor_nm)
    df_d['correlation_mode'] = str(correlation_mode or "")
    return df_d

def _auto_refine_nm_points_from_df(df: pd.DataFrame,
                                   target: float = 0.01,
                                   extra_points: int = 2,
                                   nm_min: int = 50,
                                   nm_max: int = 500_000) -> List[int]:
    """
    Given a SER vs Nm dataframe, find the first (lo, hi) pair that brackets `target`
    (SER decreases with Nm), and return up to `extra_points` **log-spaced** Nm's
    between them. Already-existing Nm's are filtered out by the caller.

    Expects columns: one Nm column ('pipeline_Nm_per_symbol' or 'pipeline.Nm_per_symbol')
    and 'ser'.
    """
    if df is None or df.empty:
        return []

    # Resolve Nm column
    nm_col = None
    for c in ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol"):
        if c in df.columns:
            nm_col = c
            break
    if nm_col is None or 'ser' not in df.columns:
        return []

    # Clean + sort + drop duplicate Nm's (keep last)
    d = df[[nm_col, 'ser']].copy()
    d[nm_col] = pd.to_numeric(d[nm_col], errors='coerce')
    d['ser'] = pd.to_numeric(d['ser'], errors='coerce')
    d = d.dropna().drop_duplicates(subset=[nm_col], keep='last').sort_values(nm_col)

    if d.empty:
        return []

    # Refine the first target crossing in ascending Nm order.
    nms = d[nm_col].to_numpy(dtype=float)
    sers = d['ser'].to_numpy(dtype=float)

    lo, hi = None, None
    for i in range(1, len(d)):
        prev, curr = float(sers[i-1]), float(sers[i])
        if (prev > target) and (curr <= target):
            lo = int(round(nms[i-1]))
            hi = int(round(nms[i]))
            break

    if lo is None or hi is None:
        # Do not extrapolate beyond the audited coarse grid.
        return []

    # Clip refinement to the configured molecule-count domain.
    if lo > hi:
        lo, hi = hi, lo
    lo = max(nm_min, lo)
    hi = min(nm_max, hi)
    if hi - lo <= 1:
        return []

    # Molecule sweeps span orders of magnitude, so split in log space:
    #   extra_points=1 -> one midpoint (geom. mean)
    #   extra_points=2 -> thirds in log space, etc.
    k = max(1, int(extra_points))
    mids: List[int] = []
    for j in range(1, k + 1):
        alpha = j / (k + 1)  # 1/(k+1), 2/(k+1), ...
        mid = int(round((lo ** (1.0 - alpha)) * (hi ** alpha)))
        # Keep strictly inside the bracket
        mid = min(max(mid, lo + 1), hi - 1)
        mids.append(mid)

    # Unique, sorted
    mids = sorted({m for m in mids if lo < m < hi})
    return mids


def _shared_nm_anchor_key(stage: str,
                          mode: str,
                          suffix: str,
                          scope: str = "") -> Tuple[str, str, str, str]:
    return (
        str(stage).strip().lower(),
        str(mode).strip().lower(),
        str(suffix or ""),
        str(scope or ""),
    )


def _sanitize_anchor_token(token: str, *, fallback: str) -> str:
    raw = str(token or "").strip().lower()
    if not raw:
        return fallback
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in raw).strip("_")
    return cleaned or fallback


def _shared_nm_anchor_file(data_dir: Optional[Path],
                           stage: str,
                           mode: str,
                           suffix: str,
                           scope: str = "") -> Optional[Path]:
    if data_dir is None:
        return None
    stage_tok = _sanitize_anchor_token(stage, fallback="stage")
    mode_tok = _sanitize_anchor_token(mode, fallback="mode")
    suffix_tok = _sanitize_anchor_token(suffix, fallback="default")
    scope_tok = _sanitize_anchor_token(scope, fallback="default")
    return data_dir / f"shared_nm_anchor_{stage_tok}_{mode_tok}_{suffix_tok}_{scope_tok}.json"


def _load_persisted_nm_anchor(data_dir: Optional[Path],
                              stage: str,
                              mode: str,
                              suffix: str,
                              scope: str = "") -> Optional[float]:
    path = _shared_nm_anchor_file(data_dir, stage, mode, suffix, scope)
    if path is None or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _quarantine_runtime_artifact(path, "corrupt_shared_nm_anchor", exc)
        return None
    if not isinstance(payload, Mapping):
        return None
    try:
        nm_anchor = float(payload.get("nm_anchor", float("nan")))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(nm_anchor) or nm_anchor <= 0:
        return None
    return float(nm_anchor)


def _claim_persisted_nm_anchor(data_dir: Optional[Path],
                               stage: str,
                               mode: str,
                               suffix: str,
                               nm_anchor: float,
                               scope: str = "") -> float:
    if not (math.isfinite(nm_anchor) and nm_anchor > 0):
        return float(nm_anchor)
    path = _shared_nm_anchor_file(data_dir, stage, mode, suffix, scope)
    if path is None:
        return float(nm_anchor)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        return float(nm_anchor)

    existing = _load_persisted_nm_anchor(data_dir, stage, mode, suffix, scope)
    if existing is not None:
        return float(existing)

    payload = {
        "stage": str(stage).strip().lower(),
        "mode": str(mode).strip().lower(),
        "suffix": str(suffix or ""),
        "nm_anchor": float(nm_anchor),
        "timestamp": float(time.time()),
        "pid": int(os.getpid()),
    }
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return float(nm_anchor)
    except FileExistsError:
        existing_after = _load_persisted_nm_anchor(data_dir, stage, mode, suffix, scope)
        if existing_after is not None:
            return float(existing_after)
    except Exception:
        pass

    try:
        _atomic_write_json(path, payload)
    except Exception:
        return float(nm_anchor)
    return float(nm_anchor)


def _lod_nm_median(
    df_lod: Optional[pd.DataFrame],
    *,
    use_ctrl: Optional[bool] = None,
) -> Optional[float]:
    if df_lod is None or df_lod.empty or 'lod_nm' not in df_lod.columns:
        return None
    df = df_lod.copy()
    if use_ctrl is not None and 'use_ctrl' in df.columns:
        df = df[df['use_ctrl'] == bool(use_ctrl)]
    if df.empty:
        return None
    nm_series = pd.to_numeric(df['lod_nm'], errors='coerce')
    nm_series = nm_series[np.isfinite(nm_series) & (nm_series > 0)]
    if nm_series.empty:
        return None
    nm_anchor = float(np.nanmedian(nm_series))
    if not math.isfinite(nm_anchor) or nm_anchor <= 0:
        return None
    return nm_anchor


def _select_distance_nm_anchor(cfg: Dict[str, Any],
                               df_lod: Optional[pd.DataFrame],
                               mode: str,
                               suffix: str,
                               use_ctrl: bool,
                               *,
                               data_dir: Optional[Path] = None,
                               override_nm: Optional[float] = None,
                               per_ctrl_anchor: bool = False) -> float:
    """
    Resolve the Nm value used for the SER/SNR vs distance sweep.

    Default behavior uses a shared anchor (same Nm for both CTRL states within
    one process run). The legacy behavior can be re-enabled via
    `per_ctrl_anchor=True`.
    """
    if override_nm is not None and math.isfinite(override_nm) and override_nm > 0:
        return float(override_nm)

    baseline_nm = float(cfg.get('pipeline', {}).get('Nm_per_symbol', 2000.0))
    if not math.isfinite(baseline_nm) or baseline_nm <= 0:
        baseline_nm = 2000.0

    if per_ctrl_anchor:
        nm_anchor = _lod_nm_median(df_lod, use_ctrl=use_ctrl)
        return nm_anchor if nm_anchor is not None else baseline_nm

    corr_scope = f"corr_{_get_correlation_mode(cfg)}"
    cache_key = _shared_nm_anchor_key("dist", mode, suffix, corr_scope)
    with _SHARED_NM_ANCHOR_LOCK:
        cached_anchor = _SHARED_NM_ANCHOR_CACHE.get(cache_key)
    if cached_anchor is not None and math.isfinite(cached_anchor) and cached_anchor > 0:
        return float(cached_anchor)

    persisted_anchor = _load_persisted_nm_anchor(data_dir, "dist", mode, suffix, corr_scope)
    if persisted_anchor is not None:
        with _SHARED_NM_ANCHOR_LOCK:
            _SHARED_NM_ANCHOR_CACHE[cache_key] = float(persisted_anchor)
        return float(persisted_anchor)

    nm_anchor = _lod_nm_median(df_lod, use_ctrl=None)
    if nm_anchor is None:
        nm_anchor = baseline_nm

    canonical_anchor = _claim_persisted_nm_anchor(
        data_dir,
        "dist",
        mode,
        suffix,
        float(nm_anchor),
        corr_scope,
    )
    if not (math.isfinite(canonical_anchor) and canonical_anchor > 0):
        canonical_anchor = float(nm_anchor)

    with _SHARED_NM_ANCHOR_LOCK:
        existing = _SHARED_NM_ANCHOR_CACHE.get(cache_key)
        if existing is not None and math.isfinite(existing) and existing > 0:
            return float(existing)
        _SHARED_NM_ANCHOR_CACHE[cache_key] = float(canonical_anchor)
    return float(canonical_anchor)


def _run_distance_metric_sweep(cfg: Dict[str, Any],
                               seeds: Sequence[int],
                               mode: str,
                               distances: Sequence[Union[float, int]],
                               data_dir: Path,
                               suffix: str,
                               df_lod: Optional[pd.DataFrame],
                               args: argparse.Namespace,
                               pm: ProgressManager,
                               use_ctrl: bool,
                               hierarchy_supported: bool,
                               mode_key: Optional[Tuple[str, str]],
                               dist_key: Optional[Tuple[str, str, str]]) -> pd.DataFrame:
    """
    Execute a distance sweep at a fixed Nm to capture both SER and SNR metrics.
    """
    distance_values = [float(d) for d in distances]
    if not distance_values:
        print("?? Distance sweep skipped: no distances available.")
        return pd.DataFrame()

    pm.set_status(mode=mode, sweep="SER/SNR vs distance")

    dist_csv, dist_csv_branch, dist_csv_other = _stage_csv_paths("dist", data_dir, mode, suffix, use_ctrl)
    corr_mode = _get_correlation_mode(cfg)
    existing_dist_branch_raw = _ensure_ablation_branch(
        "dist",
        dist_csv,
        dist_csv_branch,
        use_ctrl,
        bool(args.resume),
        _dedupe_distance_dataframe,
    )
    existing_dist_branch = _filter_dataframe_by_correlation_mode(existing_dist_branch_raw, corr_mode)
    if not existing_dist_branch_raw.empty and existing_dist_branch.empty:
        print(f"↻  Distance-sweep resume cache ignored for correlation_mode={corr_mode}; rebuilding branch CSV.")
        _clear_csv_with_metadata(dist_csv_branch)

    use_ctrl_nm_anchor = bool(getattr(args, "distance_sweep_nm_per_ctrl", False))
    nm_anchor = _select_distance_nm_anchor(
        cfg,
        df_lod,
        mode,
        suffix,
        use_ctrl,
        data_dir=data_dir,
        override_nm=getattr(args, "distance_sweep_nm", None),
        per_ctrl_anchor=use_ctrl_nm_anchor,
    )
    if not math.isfinite(nm_anchor) or nm_anchor <= 0:
        nm_anchor = 2000.0
    nm_anchor = max(50.0, float(nm_anchor))
    nm_anchor_int = int(round(nm_anchor))

    print(f"\n2.5. Running SER/SNR vs distance sweep (Nm={nm_anchor_int:,d})")

    cfg_distance = deepcopy(cfg)
    cfg_distance['pipeline']['Nm_per_symbol'] = nm_anchor_int
    # Keep calibration and runtime decode in the same ISI regime for this sweep.
    cfg_distance['_cal_enable_isi'] = bool(cfg_distance.get('pipeline', {}).get('enable_isi', False))

    df_distance = run_sweep(
        cfg_distance,
        list(seeds),
        'pipeline.distance_um',
        distance_values,
        f"SER/SNR vs distance ({mode})",
        progress_mode=args.progress,
        persist_csv=dist_csv_branch,
        resume=args.resume,
        cache_tag=f"dist{suffix}" if suffix else "dist",
        debug_calibration=args.debug_calibration,
        pm=pm,
        sweep_key=dist_key if hierarchy_supported else None,
        parent_key=mode_key if hierarchy_supported else None,
        recalibrate=args.recalibrate,
    )

    dist_branch_frames = [df_distance] if df_distance is not None and not df_distance.empty else []
    dist_branch_combined = _update_branch_csv(
        "dist",
        dist_csv_branch,
        dist_branch_frames,
        use_ctrl,
        _dedupe_distance_dataframe,
        existing_dist_branch,
    )

    if not args.ablation_parallel:
        _merge_branch_csv(dist_csv, [dist_csv_branch, dist_csv_other], _dedupe_distance_dataframe)

    results_path = dist_csv_branch if args.ablation_parallel else dist_csv
    # The table itself decides the message. The combined frame above is no sign of it: the branch
    # accumulator keeps no rows of the distance stage, so that frame is empty after every sweep.
    if not _csv_has_data_rows(results_path):
        # Every point was skipped (the warnings above say why): no table to announce.
        print(f"Distance sweep: no row was written to {results_path}")
    elif args.ablation_parallel:
        print(f"? Distance sweep results saved to {results_path} (branch; canonical merge deferred)")
    else:
        print(f"? Distance sweep results saved to {results_path}")

    if dist_branch_combined is not None and not dist_branch_combined.empty:
        cols_to_show = [c for c in ['distance_um', 'ser', 'snr_db', 'use_ctrl'] if c in dist_branch_combined.columns]
        if cols_to_show:
            print(f"\nSER/SNR vs Distance (head) for {mode}:")
            print(dist_branch_combined[cols_to_show].head().to_string(index=False))

    return dist_branch_combined if dist_branch_combined is not None else (df_distance if df_distance is not None else pd.DataFrame())

# --- Stage 13 helpers: confidence intervals / screening ---
def _wilson_halfwidth(k: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return float("inf")
    p = k / n
    den = 1.0 + (z*z)/n
    center = (p + (z*z)/(2*n)) / den
    half = z * math.sqrt((p*(1.0 - p)/n) + (z*z)/(4*n*n)) / den
    return half

def _hoeffding_bounds(k: int, n: int, delta: float = 1e-4) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    eps = math.sqrt((math.log(1.0/delta)) / (2.0 * n))
    return max(0.0, p - eps), min(1.0, p + eps)

def _deterministic_screen(k: int, n_done: int, n_total_planned: int, target: float) -> tuple[bool, bool]:
    """
    Deterministic early-screen: even if all remaining are correct (best-case) or all wrong (worst-case),
    determine whether the final estimate can still cross the target.
      return (decide_below, decide_above)
    """
    if n_total_planned <= 0:
        return (False, False)
    # Best-case final SER if all remaining are correct
    p_best = k / n_total_planned
    # Worst-case final SER if all remaining are wrong
    p_worst = (k + (n_total_planned - n_done)) / n_total_planned
    return (p_worst < target, p_best > target)


def _wilson_interval(k: int, n: int, z: float) -> Tuple[float, float]:
    """Wilson score interval for Bernoulli proportion with normal quantile z."""
    if n <= 0:
        return (0.0, 1.0)
    p_hat = k / n
    z2_over_n = (z * z) / n
    denom = 1.0 + z2_over_n
    center = (p_hat + z2_over_n / 2.0) / denom
    rad = z * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2_over_n / (4.0 * n))) / denom
    return (max(0.0, center - rad), min(1.0, center + rad))

def seed_cache_path(mode: str, sweep: str, value: Union[float, int], seed: int, 
                    use_ctrl: Optional[bool] = None, cache_tag: Optional[str] = None) -> Path:
    vk = _value_key(value)
    ctrl_seg = "wctrl" if use_ctrl else "noctrl" if use_ctrl is not None else "ctrl_unspecified"
    base = project_root / "results" / "cache" / mode.lower() / TRANSPORT_CACHE_SEGMENT
    if cache_tag:
        base = base / cache_tag
    return base / f"{sweep}_{ctrl_seg}" / vk / f"seed_{seed}.json"

def read_seed_cache(mode: str, sweep: str, value: Union[float, int], seed: int,
                    use_ctrl: Optional[bool] = None, cache_tag: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = seed_cache_path(mode, sweep, value, seed, use_ctrl, cache_tag)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            expected_versions = {
                "__transport_model_version": TRANSPORT_MODEL_VERSION,
                "__electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
                "__rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
            }
            if any(str(data.get(key, "")) != expected for key, expected in expected_versions.items()):
                _quarantine_runtime_artifact(p, "stale_seed_cache_numerical_model")
                return None
            # Ensure the seed tag is present even for older cache files
            data.setdefault("__seed", int(seed))
            data.setdefault("__value_key", canonical_value_key(value))
            return data
        except Exception as exc:
            _quarantine_runtime_artifact(p, "corrupt_seed_cache", exc)
            return None
    return None

def write_seed_cache(mode: str, sweep: str, value: Union[float, int], seed: int, payload: Dict[str, Any],
                     use_ctrl: Optional[bool] = None, cache_tag: Optional[str] = None) -> None:
    cache_path = seed_cache_path(mode, sweep, value, seed, use_ctrl, cache_tag)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    # Tag the payload with its seed for later de-duplication in aggregations
    payload = dict(payload)
    payload.setdefault("__seed", int(seed))
    payload.setdefault("__value_key", canonical_value_key(value))
    payload["__transport_model_version"] = TRANSPORT_MODEL_VERSION
    payload["__electrical_noise_model_version"] = ELECTRICAL_NOISE_MODEL_VERSION
    payload["__rng_stream_schema_version"] = RNG_STREAM_SCHEMA_VERSION
    with open(tmp, "w", encoding='utf-8') as f:
        json.dump(_json_safe(payload), f, indent=2)
    os.replace(tmp, cache_path)

def _sanitize_cache_tag(cache_tag: str) -> str:
    """Return a filesystem-safe cache tag segment."""
    safe = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in str(cache_tag))
    safe = safe.strip("._")
    return safe or "default"


def _compose_correlation_cache_tag(cache_tag: Optional[str], correlation_mode: Optional[str]) -> Optional[str]:
    corr_seg = f"corr_{_sanitize_cache_tag(str(correlation_mode or 'legacy'))}"
    if cache_tag:
        base = _sanitize_cache_tag(cache_tag)
        return f"{base}__{corr_seg}"
    return corr_seg


def _lod_state_path(mode: str, dist_um: float, use_ctrl: bool, cache_tag: Optional[str] = None) -> Path:
    if cache_tag is None:
        ctrl_seg = "wctrl" if use_ctrl else "noctrl"
        base = project_root / "results" / "cache" / mode.lower() / TRANSPORT_CACHE_SEGMENT / "lod_state" / ctrl_seg
    else:
        ctrl_seg = "ctrl" if use_ctrl else "noctrl"
        base = project_root / "results" / "cache" / mode.lower() / TRANSPORT_CACHE_SEGMENT / _sanitize_cache_tag(cache_tag) / "lod_state" / ctrl_seg
    base.mkdir(parents=True, exist_ok=True)
    return base / f"d{int(dist_um)}um_state.json"

def _lod_state_load(mode: str, dist_um: float, use_ctrl: bool, cache_tag: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = _lod_state_path(mode, dist_um, use_ctrl, cache_tag)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            _quarantine_runtime_artifact(p, "corrupt_lod_state", exc)
            return None
    return None

def _lod_state_save(mode: str, dist_um: float, use_ctrl: bool, state: Dict[str, Any], cache_tag: Optional[str] = None) -> None:
    p = _lod_state_path(mode, dist_um, use_ctrl, cache_tag)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _lod_config_hash(cfg: Dict[str, Any], target_ser: float, seeds: Sequence[int]) -> str:
    """Stable hash for resume/skip markers; includes cfg, target SER, and seed set."""
    cfg_for_hash = deepcopy(cfg)
    for volatile_key in (
        "_warm_lod_guess",
        "_warm_bracket_min",
        "_warm_bracket_max",
        "_analytic_lod_bracket",
        "_lod_eval_trace",
        "_sanitized_distance_freeze_cache",
        "_sanitized_freeze_cache",
    ):
        cfg_for_hash.pop(volatile_key, None)
    payload = {
        "resume_hash_schema": "lod_resume_v2_continuous_sequence_noise",
        "cfg": _json_safe(cfg_for_hash),
        "target_ser": float(target_ser),
        "seeds": [int(s) for s in seeds],
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
        "transport_cache_token": _transport_cache_token(cfg_for_hash),
        "noise_cache_token": _noise_cache_token(cfg_for_hash),
    }
    try:
        blob = json.dumps(payload, sort_keys=True, default=str)
    except Exception:
        blob = json.dumps(str(payload), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _parse_stage_selection(spec: str) -> Set[int]:
    """Parse stage selection tokens into a set of stage ids (supports aliases and all/*)."""
    return selection.parse_stage_selection(
        spec,
        alias_map=_STAGE_ALIAS_MAP,
        all_stages=_RUN_FINAL_STAGE_IDS,
    )

# ============= ARGUMENTS =============
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MC-BRIDGE receiver analysis (crash-safe with resume)", allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"MC-BRIDGE {__version__}")
    # Accept the singular direct-run form and the plural orchestrator form.
    parser.add_argument("--mode", choices=["MoSK", "CSK", "Hybrid", "ALL"], default=None)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["MoSK", "CSK", "Hybrid", "all", "ALL"],
        default=None,
        help="Run multiple modes in one command (e.g., --modes CSK Hybrid). Use 'all' for every mode.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to the YAML configuration to use instead of config/default.yaml.",
    )
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument(
        "--seed-base",
        type=int,
        default=2026,
        help="Base seed for deterministic Monte Carlo seed generation (default: 2026).",
    )
    parser.add_argument("--sequence-length", type=int, default=1000)
    parser.add_argument(
        "--run-stages",
        type=str,
        default="all",
        help="Comma/semicolon list of core stages/aliases to run (1=SER/Nm+noise, 2/2A=LoD+distance, 12/2B=Hybrid HDS grid, 3=Device FoM, 4=ISI/guard). Use 'all' or '*' for every core stage.",
    )
    parser.add_argument(
        "--merge-ablation-csvs",
        action="store_true",
        help="Merge per-ablation CSV branches into canonical outputs and exit.")
    parser.add_argument(
        "--merge-stages",
        nargs="+",
        choices=list(_STAGE_CSV_BASENAMES.keys()),
        default=None,
        help="Limit --merge-ablation-csvs to specific stages (ser,lod,dist,isi,device).")
    parser.add_argument(
        "--merge-data-dir",
        type=str,
        default=None,
        help="Override the data directory for --merge-ablation-csvs (expects results/data path).")
    parser.add_argument(
        "--ablation-parallel",
        action="store_true",
        help="Hint from orchestrator: defer canonical CSV merges while both ablations run in parallel.",
    )
    parser.add_argument("--skip-noise-sweep", action="store_true",
                        help="Skip zero-signal noise-only sweeps (use analytic noise instead).")
    parser.add_argument("--noise-only-seeds", type=int, default=8,
                        help="Number of seeds for noise-only sweeps (default: 8).")
    parser.add_argument("--noise-only-seq-len", type=int, default=200,
                        help="Sequence length for each noise-only run (default: 200).")
    parser.add_argument("--force-noise-resample", action="store_true",
                        help="Force rerunning zero-signal noise sweeps even if resume cache matches.")
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--beast-mode", action="store_true")
    parser.add_argument("--extreme-mode", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    isi_runtime_group = parser.add_mutually_exclusive_group()
    isi_runtime_group.add_argument("--enable-isi", action="store_true", help="Enable ISI for baseline runtime sweeps.")
    isi_runtime_group.add_argument("--disable-isi", action="store_true", help="Disable ISI for baseline runtime sweeps.")
    parser.add_argument("--isi-sweep", choices=["auto", "always", "never"],
                        default="always",
                        help="Run ISI trade-off sweep: always (default), auto (only when ISI enabled), or never.")
    parser.add_argument("--debug-calibration", action="store_true", help="Print detailed calibration information")
    parser.add_argument("--lod-debug", action="store_true",
                        help="Enable verbose diagnostics for LoD sweeps (writes results/debug/*.jsonl)")
    parser.add_argument("--channel-profile", choices=["tri", "dual", "single"], default=None,
                        help="Physical channel setup: tri (DA+SERO+CTRL), dual (DA+SERO), single (DA only).")
    parser.add_argument("--csk-level-scheme", choices=["uniform", "zero-based"], default=None,
                       help="CSK level mapping scheme")
    parser.add_argument("--resume", action="store_true", help="Resume: skip finished values and append results as we go")
    parser.add_argument("--ablation", choices=["both", "on", "off"], default=None,
                        help="Run CTRL ablations directly from run_final_analysis: both (default for master), on, or off.")
    parser.add_argument("--with-ctrl", dest="use_ctrl", action="store_true", help="Use CTRL differential subtraction")
    parser.add_argument("--no-ctrl", dest="use_ctrl", action="store_false", help="Disable CTRL subtraction (ablation)")
    parser.add_argument("--progress", choices=["tqdm", "rich", "gui", "none", "inline"], default="tqdm",
                    help="Progress UI backend (inline prints one-line per sweep value; good for concurrent runs)")
    parser.add_argument("--detector-mode", choices=["zscore", "raw", "whitened"], default="zscore",
                        help="Detector statistic normalisation (default: zscore).")
    parser.add_argument("--freeze-calibration", action="store_true",
                        help="Reuse baseline thresholds/sigmas during parameter sweeps.")
    parser.add_argument("--store-calibration-stats", action="store_true",
                        help="Persist per-symbol calibration statistics (raw/zscore/whitened, integrals) into the threshold cache.")
    parser.add_argument("--nt-pairs", type=str, default="", help="CSV nt-pairs for CSK sweeps")

    # --- Baseline / variant helpers ---
    parser.add_argument(
        "--variant", type=str, default="",
        help="Suffix appended to CSV basenames (e.g., _single_DA, _dual)."
    )
    parser.add_argument(
        "--csk-target", choices=["DA", "SERO"], default=None,
        help="Override CSK target channel (single-channel baselines)."
    )
    parser.add_argument(
        "--csk-dual", choices=["on", "off"], default=None,
        help="Force dual-channel CSK combiner on/off for this run."
    )
    parser.add_argument("--watchdog-secs", type=int, default=1800,
                        help="Soft timeout for seed completion before retry hint (default: 1800s/30min)")
    parser.add_argument("--nonlod-watchdog-secs", type=int, default=DEFAULT_NONLOD_WATCHDOG_SECS,
                        help="Timeout for non-LoD sweeps (guard/frontier, SER vs Nm, etc.; default: 14400s/4h). <=0 disables.")
    parser.add_argument("--seed-timeout-retries", type=int, default=DEFAULT_SEED_TIMEOUT_RETRIES,
                        help="Watchdog expirations for a single seed before restarting the worker pool.")
    parser.add_argument("--seed-timeout-restarts", type=int, default=DEFAULT_SEED_RESTART_LIMIT,
                        help="Maximum pool restarts triggered by one seed before aborting the sweep.")
    parser.add_argument("--guard-max-ts", type=float, default=0.0,
                        help="Cap guard-factor sweeps when symbol period exceeds this many seconds (0 disables).")
    parser.add_argument("--target-ci", type=float, default=0.004,
                        help="If >0, stop adding seeds once Wilson 95%% CI half-width <= target. 0 disables.")
    parser.add_argument("--min-ci-seeds", type=int, default=8,
                        help="Minimum seeds required before adaptive CI stopping can trigger.")
    parser.add_argument("--lod-screen-delta", type=float, default=1e-4,
                        help="Hoeffding screening significance (delta) for early-stop LoD tests.")
    parser.add_argument(
        "--distances",
        action="append",
        default=None,
        metavar="MODE=LIST",
        help=("Override LoD distance grid per mode. Example: --distances MoSK=25,35,45 --distances CSK=15,25. Use 'ALL=' to apply to all modes."),
    )
    parser.add_argument("--lod-num-seeds",
                        type=str,
                        default="<=100:6,<=150:8,>150:10",
                        help=(
                            "LoD seed schedule. Options:\n"
                            "  N                 -> use fixed N seeds for LoD search\n"
                            "  min,max           -> linearly scale from min at 25µm to max at 200µm\n"
                            "  rules             -> e.g. '<=100:6,<=150:8,>150:10'\n"
                            "Final LoD validation always uses the full seed set."
                        ))
    parser.add_argument("--lod-seq-len",
                        type=int,
                        default=250,
                        help="If set, temporarily override sequence_length during LoD search only.")
    parser.add_argument("--lod-validate-seq-len", 
                        type=int, 
                        default=None,
                        help="If set, override sequence_length during final LoD validation only (not search).")
    parser.add_argument("--parallel-modes", type=int, default=1,
                        help=">1 to run MoSK/CSK/Hybrid concurrently (e.g., 3).")
    parser.add_argument("--logdir", default=str((project_root / "results" / "logs")),
                        help="Directory for log files")
    parser.add_argument("--no-log", action="store_true", 
                        help="Disable file logging")
    parser.add_argument("--fsync-logs", action="store_true", 
                        help="Force fsync on each write")
    parser.add_argument(
        "--transcript-dir",
        default=None,
        help="Directory for diagnostic transcript sidecars (default: <logdir>/transcripts).",
    )
    parser.add_argument(
        "--no-transcript",
        action="store_true",
        help="Disable diagnostic transcript/raw/event sidecars.",
    )
    parser.add_argument("--inhibit-sleep", action="store_true",
                        help="Prevent the OS from sleeping while the pipeline runs")
    parser.add_argument("--keep-display-on", action="store_true",
                        help="Also keep the display awake (Windows/macOS)")

    # Maintenance & cache management (mirror run_master so standalone use can clean up)
    stage_help = ", ".join(f"{sid}:{info.name}" for sid, info in STAGE_REGISTRY.items())
    list_help = ", ".join(AVAILABLE_LIST_CATEGORIES)
    parser.add_argument(
        "--maintenance-dry-run",
        action="store_true",
        help="Preview maintenance actions without deleting files.",
    )
    parser.add_argument(
        "--maintenance-log",
        type=str,
        default=None,
        help="Path for maintenance log output (default: results/logs/maintenance.log). Use 'none' or '-' to disable logging.",
    )
    parser.add_argument(
        "--list-maintenance",
        nargs="+",
        choices=AVAILABLE_LIST_CATEGORIES,
        metavar="CATEGORY",
        help=f"List maintenance resources (choices: {list_help}).",
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="Show maintenance stage numbering and descriptions.",
    )
    parser.add_argument(
        "--maintenance-only",
        action="store_true",
        help="Run maintenance actions then exit without executing analysis.",
    )
    parser.add_argument(
        "--clear-threshold-cache",
        nargs="*",
        metavar="MODE",
        default=None,
        help="Clear cached threshold JSON files (optionally filtered by MODE).",
    )
    parser.add_argument(
        "--clear-lod-state",
        nargs="*",
        metavar="SPEC",
        default=None,
        help="Clear LoD caches/state. SPEC formats: 'all', 'mode', 'mode:distance', 'distance'.",
    )
    parser.add_argument(
        "--clear-seed-cache",
        nargs="*",
        metavar="SWEEP",
        default=None,
        help="Clear cached seed payloads (e.g., 'lod_search', 'ser_vs_nm'). Use without values to clear all sweeps.",
    )
    parser.add_argument(
        "--clear-distance",
        nargs="+",
        type=float,
        metavar="DIST",
        help="Remove LoD results for the given distance(s) in micrometres.",
    )
    parser.add_argument(
        "--clear-nm",
        nargs="+",
        type=float,
        metavar="NM",
        help="Remove SER vs Nm data for the specified molecule counts.",
    )
    parser.add_argument(
        "--reset-stage",
        nargs="+",
        metavar="STAGE",
        help=f"Reset entire stages/sweeps by number or alias ({stage_help}).",
    )
    parser.add_argument(
        "--nuke-results",
        action="store_true",
        help="Delete the entire results/ directory before running analysis.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompts for destructive maintenance actions.",
    )
    parser.add_argument("--max-ts-for-lod", type=float, default=None,
                        help="If set, skip LoD at distances whose dynamic Ts exceeds this (seconds).")
    parser.add_argument("--max-lod-validation-seeds", type=int, default=12,
                        help="Cap the number of seeds used for LoD validation (default: use all seeds).")
    parser.add_argument("--max-symbol-duration-s", type=float, default=None,
                        help="Skip LoD search at distances where symbol period exceeds this limit (seconds).")
    parser.add_argument("--lod-analytic-noise", action="store_true",
                        help="Force analytic noise during LoD sweeps (ignore cached/frozen noise).")
    parser.add_argument("--analytic-noise-all", action="store_true",
                        help="Force analytic noise for both zero-signal and LoD stages (skip zero-signal measurements).")
    parser.add_argument("--analytic-lod-bracket", action="store_true",
                    help="Use Gaussian SER approximation for tighter LoD bracketing (experimental).")
    parser.set_defaults(use_ctrl=None, analytic_lod_bracket=True)
    # Adaptive calibration tuning (Issue 1 optimization)
    parser.add_argument("--cal-eps-rel", type=float, default=0.01,
                        help="Adaptive calibration convergence threshold (relative change, default: 0.01)")
    parser.add_argument("--cal-patience", type=int, default=2,
                        help="Wait N iterations before stopping convergence (default: 2)")
    parser.add_argument("--cal-min-seeds", type=int, default=4,
                        help="Minimum seeds before early stopping can trigger (default: 4)")
    parser.add_argument("--cal-min-samples", type=int, default=50,
                        help="Minimum samples per class for stable thresholds (default: 50)")
    parser.add_argument("--nm-grid", type=str, default="",
                        help="Comma-separated Nm values for SER sweeps (e.g., 200,500,1000,2000). "
                             "If not provided, uses cfg['Nm_range'] from YAML.")
    parser.add_argument("--nm-grid-mosk", type=str, default="",
                        help="Comma-separated Nm values for MoSK SER sweeps only.")
    parser.add_argument("--nm-grid-csk", type=str, default="",
                        help="Comma-separated Nm values for CSK SER sweeps only.")
    parser.add_argument("--nm-grid-hybrid", type=str, default="",
                        help="Comma-separated Nm values for Hybrid SER sweeps only.")
    # Detector-window and ISI policy are forwarded as one calibration contract.
    parser.add_argument("--decision-window-policy", choices=["fixed", "fraction_of_Ts", "full_Ts"], default=None,
                   help="Override decision window policy")
    parser.add_argument("--decision-window-frac", type=float, default=None,
                   help="Decision window fraction for fraction_of_Ts policy")
    parser.add_argument("--allow-ts-exceed", dest="allow_ts_exceed", action="store_true", default=None,
                   help="Allow Ts to exceed limits during LoD sweeps")
    parser.add_argument("--no-allow-ts-exceed", dest="allow_ts_exceed", action="store_false",
                   help="Disallow Ts from exceeding limits during LoD sweeps, overriding YAML.")
    parser.add_argument("--ts-cap-s", type=float, default=None,
                   help="Symbol period cap in seconds")
    parser.add_argument("--isi-memory-cap", type=int, default=None,
                   help="ISI memory cap in symbols")
    parser.add_argument("--guard-factor", type=float, default=None,
                   help="Override guard factor g in Ts=(1+g)*t95 (g > -1).")
    parser.add_argument("--guard-samples-cap", type=float, default=None,
                   help="Per-seed sample cap for guard-factor sweeps (0 disables cap)")
    parser.add_argument("--distance-sweep", choices=["always", "auto", "never"], default="always",
                    help="Generate SER/SNR vs distance sweep: always (default), auto (only when distances available), or never.")
    parser.add_argument("--distance-sweep-nm", type=float, default=None,
                    help="Override Nm_per_symbol used when sweeping distance.")
    parser.add_argument(
        "--distance-sweep-nm-per-ctrl",
        action="store_true",
        help="Legacy behavior: choose distance-sweep Nm from CTRL-matched LoD rows (default uses shared Nm across CTRL states).",
    )
    parser.add_argument(
        "--device-fom-nm-per-ctrl",
        action="store_true",
        help="Legacy behavior: choose Device FoM anchor Nm from CTRL-matched LoD rows (default uses shared Nm across CTRL states).",
    )
    parser.add_argument("--lod-distance-timeout-s", type=float, default=7200.0,
                        help="Per-distance time budget during LoD analysis. <=0 disables timeout.")
    parser.add_argument("--lod-distance-concurrency", type=int, default=8,
                        help="How many distances to run concurrently in LoD sweep (default: 8).")
    parser.add_argument("--lod-distance-warmup-count", type=int, default=0,
                        help="Run the first N LoD distances serially to seed history warm-starts (default: 0).")
    parser.add_argument("--lod-max-nm", type=int, default=None,
                        help="Upper bound for Nm during LoD search (default: pipeline.lod_nm_max of the "
                             "configuration, else 1000000).")
    parser.add_argument(
        "--ts-warn-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Issue warnings for long Ts instead of skipping (overrides all Ts limits)",
    )
    parser.add_argument("--lod-skip-retry", action="store_true",
                        help="On resume, do not retry distances whose previous LoD attempt failed (keep NaN).")
    
    # ------ SER auto-refine near target SER ------
    parser.add_argument("--ser-refine", action="store_true",
                   help="After coarse SER vs Nm sweep, auto-run a few Nm points that bracket the target SER.")
    parser.add_argument("--ser-target", type=float, default=0.01,
                   help="Target SER for auto-refine (default: 0.01).")
    parser.add_argument("--ser-refine-points", type=int, default=4,
                   help="How many log-spaced Nm points to add between the bracketing Nm pair (default: 4).")

    # Window guard tuning (Issue 2 optimization)
    parser.add_argument("--min-decision-points", type=int, default=4,
                        help="Minimum time points for window guard (default: 4)")
    
    # Adaptive CTRL control
    parser.add_argument("--ctrl-auto", action="store_true",
                       help="Enable adaptive CTRL on/off based on measured correlation")
    parser.add_argument("--ctrl-rho-min-abs", type=float, default=0.10,
                       help="Minimum absolute correlation threshold for CTRL (default: 0.10)")
    parser.add_argument("--ctrl-snr-min-gain-db", type=float, default=0.0,
                       help="Minimum SNR gain in dB to keep CTRL enabled (default: 0.0)")
    parser.add_argument("--correlation-mode", type=correlation_mode_arg,
                        choices=CORRELATION_MODE_CHOICES, default="legacy",
                        help=(
                            "Correlation policy for CTRL noise cancellation and post-CTRL covariance. "
                            "'fixed-rho'/'legacy' is the fixed-config baseline and keeps YAML/config rho values "
                            "such as noise.rho_signal_ctrl and rho_between_channels_after_ctrl. "
                            "'calibration-rho'/'measured' is an explicit robustness mode that records raw measured rho "
                            "values but uses calibration-applied/fallback rho values for runtime noise calculations."
                        ))
    
    return parser


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if int(getattr(args, "seed_base", 2026)) < 0:
        parser.error("--seed-base must be a non-negative integer.")
    args.correlation_mode = normalize_correlation_mode(getattr(args, "correlation_mode", "legacy"))
    args.guard_max_ts_explicit = any(
        arg == "--guard-max-ts" or arg.startswith("--guard-max-ts=")
        for arg in (sys.argv[1:] if argv is None else argv)
    )

    cli_nm_overrides: Dict[str, List[int]] = {}
    if getattr(args, "nm_grid", "").strip():
        try:
            cli_nm_overrides["__global__"] = _parse_nm_grid_spec(args.nm_grid)
        except ValueError as exc:
            parser.error(f"Invalid --nm-grid format: {args.nm_grid}. Error: {exc}")
    for attr, mode_name in (("nm_grid_mosk", "MoSK"),
                            ("nm_grid_csk", "CSK"),
                            ("nm_grid_hybrid", "Hybrid")):
        spec = getattr(args, attr, "")
        if spec and spec.strip():
            try:
                cli_nm_overrides[_canonical_mode_name(mode_name)] = _parse_nm_grid_spec(spec)
            except ValueError as exc:
                flag_name = attr.replace("_", "-")
                parser.error(f"Invalid --{flag_name} format: {spec}. Error: {exc}")
    args.cli_nm_overrides = cli_nm_overrides
    
    raw_distance_specs = args.distances or []
    if raw_distance_specs is None:
        raw_distance_specs = []
    try:
        args.distances_by_mode = parse_distance_overrides(raw_distance_specs)
    except ValueError as exc:
        parser.error(str(exc))
    args.distances = list(raw_distance_specs)
    
    # Auto-enable sleep inhibition when GUI is requested
    if args.progress == "gui":
        args.inhibit_sleep = True
        
    # Normalize: prefer --modes if provided
    try:
        modes_list = selection.parse_modes_list(args.modes, aliases=MODE_NAME_ALIASES)
    except ValueError as exc:
        parser.error(str(exc))
    args._modes_list = modes_list
    if modes_list:
        args.mode = None
    elif args.mode is None:
        args.mode = "MoSK"

    # Stage selection (only core stages are runnable here)
    try:
        stage_selection = _parse_stage_selection(getattr(args, "run_stages", "all"))
    except ValueError as exc:
        parser.error(str(exc))
    supported_stages = {stage for stage in stage_selection if stage in _RUN_FINAL_STAGE_IDS}
    ignored_stages = sorted(stage_selection - supported_stages)
    if ignored_stages:
        print(f"⚠️  Ignoring unsupported stage(s) {', '.join(str(s) for s in ignored_stages)} in run_final_analysis (core stages only).")
    if not supported_stages:
        print("⚠️  No stages selected (--run-stages). Nothing to do.")
    args._run_stage_set = supported_stages
    args.run_stages = ",".join(str(stage) for stage in sorted(stage_selection)) or "all"
    return args

# ============= CALIBRATION SAMPLES (helper) =============
def _pava_monotone_means(mu: List[float], w: Optional[List[float]] = None) -> List[float]:
    """Pool-adjacent-violators for nondecreasing means. Returns adjusted means."""
    import numpy as np
    
    if not mu:
        return []
    
    # Convert to numpy for computation but ensure proper types
    x_array = np.array(mu, dtype=float)
    if w is None:
        w_array = np.ones_like(x_array, dtype=float)
    else:
        w_array = np.array(w, dtype=float)
    
    # Make working copies to avoid assignment type issues
    x = x_array.copy()
    w_weights = w_array.copy()
    
    # Nondecreasing PAVA
    i = 0
    while i < len(x) - 1:
        if x[i] <= x[i+1] + 1e-15:
            i += 1
            continue
        # merge pools
        total_w = w_weights[i] + w_weights[i+1]
        if total_w > 0:
            merged = (w_weights[i]*x[i] + w_weights[i+1]*x[i+1]) / total_w
            # Assign to both positions
            x[i] = merged
            x[i+1] = merged
            w_weights[i] = total_w
            w_weights[i+1] = total_w
        
        j = i
        while j > 0 and x[j-1] > x[j] + 1e-15:
            total_w = w_weights[j-1] + w_weights[j]
            if total_w > 0:
                merged = (w_weights[j-1]*x[j-1] + w_weights[j]*x[j]) / total_w
                x[j-1] = merged
                x[j] = merged
                w_weights[j-1] = total_w
                w_weights[j] = total_w
            j -= 1
        i = max(j, 0)
    
    # Convert back to list of floats to match return type
    return [float(val) for val in x.tolist()]

def _adjacent_threshold_ml(mu0: float, mu1: float, s0: float, s1: float) -> float:
    try:
        from src.mc_detection.algorithms import calculate_ml_threshold
    except ImportError:
        from src.detection import calculate_ml_threshold
    return float(calculate_ml_threshold(float(mu0), float(mu1), max(float(s0),1e-15), max(float(s1),1e-15)))

def _adjacent_threshold_map(mu0: float, mu1: float, s0: float, s1: float, p0: float, p1: float) -> float:
    import numpy as np
    # ML threshold shifted by log-prior ratio (Gaussian log-likelihoods differ by log p)
    # Solve t* for unequal variance via numeric adjust around ML; fallback to midpoint.
    t_ml = _adjacent_threshold_ml(mu0, mu1, s0, s1)
    # Approximate shift for priors in equal-variance case
    if abs(s0 - s1) / max(s0, s1) < 1e-3:
        # equal variance: shift by Δ = (s^2)*log(p1/p0)/(mu1-mu0)
        if abs(mu1 - mu0) > 1e-15:
            return float(t_ml + (s0**2) * (np.log(p1/p0)) / (mu1 - mu0))
    return float(t_ml)

def _balanced_symbol_sequence(symbols: Sequence[int], length: int, rng: np.random.Generator) -> List[int]:
    if length <= 0:
        return []
    unique: List[int] = []
    seen: Set[int] = set()
    for sym in symbols:
        s = int(sym)
        if s in seen:
            continue
        seen.add(s)
        unique.append(s)
    if not unique:
        return []
    if len(unique) == 1:
        return [unique[0]] * length
    reps = length // len(unique)
    seq: List[int] = []
    for _ in range(reps):
        seq.extend(unique)
    remainder = length - len(seq)
    if remainder > 0:
        seq.extend([int(x) for x in rng.choice(unique, size=remainder, replace=True)])
    rng.shuffle(seq)
    return [int(x) for x in seq]

def run_calibration_symbols(cfg: Dict[str, Any],
                            symbol: int,
                            mode: str,
                            num_symbols: int = 100,
                            tx_symbols: Optional[Sequence[int]] = None,
                            warmup_symbols: int = 0,
                            return_by_symbol: bool = False,
                            failures: Optional[List[BaseException]] = None) -> Optional[Dict[str, Any]]:
    """Return calibration statistics from one authoritative sequence run.

    A failed run returns None; when ``failures`` is given, the exception is
    appended to it so that the caller can report why no data was collected.
    """
    reject_engine_warmup_symbols(cfg)
    try:
        cal_cfg = deepcopy(cfg)
        cal_cfg['disable_progress'] = True
        pipeline = cal_cfg.setdefault('pipeline', {})
        mode_key = str(mode)
        runtime_mode = 'CSK' if mode_key.startswith('CSK') else mode_key
        if runtime_mode not in ('MoSK', 'CSK', 'Hybrid'):
            raise ValueError(f"Unsupported calibration mode {mode!r}.")
        pipeline['modulation'] = runtime_mode
        if runtime_mode == 'MoSK':
            pipeline['use_control_channel'] = False
        detector_mode = str(
            pipeline.get('detector_mode', cfg.get('pipeline', {}).get('detector_mode', 'zscore'))
        ).lower()
        if detector_mode not in ('zscore', 'raw', 'whitened'):
            detector_mode = 'zscore'
        pipeline['detector_mode'] = detector_mode
        pipeline['_suppress_threshold_warnings'] = True

        warmup = max(int(warmup_symbols), 0)
        if tx_symbols is None:
            prescribed = [int(symbol)] * int(num_symbols)
        else:
            prescribed = [int(value) for value in tx_symbols]
        if not prescribed:
            raise ValueError("Calibration requires at least one prescribed symbol.")
        if warmup >= len(prescribed):
            warmup = max(len(prescribed) - 1, 0)
        pipeline['sequence_length'] = len(prescribed)
        pipeline['_tx_symbols_override'] = list(prescribed)
        calibration_seed = int(pipeline.get('random_seed', 0))

        sequence_result = run_sequence(cal_cfg)
        observed_tx = [int(value) for value in sequence_result.get('symbols_tx', [])]
        if observed_tx != prescribed:
            raise RuntimeError("Calibration sequence did not honor pipeline._tx_symbols_override.")
        retained_tx = prescribed[warmup:]
        retained_symbols = sorted(set(retained_tx))

        def _finite_values(values: Any) -> List[float]:
            output: List[float] = []
            if values is None:
                return output
            for value in values:
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(numeric):
                    output.append(numeric)
            return output

        constellation = sequence_result.get('constellation_points', [])
        if not isinstance(constellation, Sequence) or len(constellation) != len(prescribed):
            raise RuntimeError("Calibration sequence omitted per-symbol constellation charges.")
        aux_by_symbol: Dict[int, List[Tuple[float, float]]] = {
            sym: [] for sym in retained_symbols
        }
        for index in range(warmup, len(prescribed)):
            point = constellation[index]
            if not isinstance(point, Mapping):
                raise RuntimeError("Calibration constellation entry is not a mapping.")
            sym = int(prescribed[index])
            q_da = float(point.get('q_da', float('nan')))
            q_sero = float(point.get('q_sero', float('nan')))
            if not (np.isfinite(q_da) and np.isfinite(q_sero)):
                raise RuntimeError("Calibration constellation contains non-finite charge values.")
            aux_by_symbol.setdefault(sym, []).append((q_da, q_sero))

        selected_by_symbol: Dict[int, List[float]] = {sym: [] for sym in retained_symbols}
        raw_by_symbol: Dict[int, List[float]] = {sym: [] for sym in retained_symbols}
        zscore_by_symbol: Dict[int, List[float]] = {sym: [] for sym in retained_symbols}
        whitened_by_symbol: Dict[int, List[float]] = {sym: [] for sym in retained_symbols}
        hybrid_identity_by_symbol: Dict[int, List[float]] = {sym: [] for sym in retained_symbols}
        fallback_seeds: Dict[int, int] = {}

        def _group_sequence_values(values: Any) -> Dict[int, List[float]]:
            finite = _finite_values(values)
            if len(finite) != len(prescribed):
                raise RuntimeError("Calibration statistic length does not match the prescribed sequence.")
            grouped = {sym: [] for sym in retained_symbols}
            for index in range(warmup, len(prescribed)):
                grouped.setdefault(int(prescribed[index]), []).append(float(finite[index]))
            return grouped

        def _slice_grouped_class_values(values: Any, sym: int) -> List[float]:
            finite = _finite_values(values)
            warmup_count = sum(1 for value in prescribed[:warmup] if int(value) == int(sym))
            return finite[warmup_count:]

        if runtime_mode == 'MoSK':
            raw_by_symbol = _group_sequence_values(sequence_result.get('mosk_stats_raw', []))
            zscore_by_symbol = _group_sequence_values(sequence_result.get('mosk_stats_zscore', []))
            whitened_by_symbol = _group_sequence_values(
                sequence_result.get('mosk_stats_whitened', [])
            )
            selected_source = {
                'raw': raw_by_symbol,
                'zscore': zscore_by_symbol,
                'whitened': whitened_by_symbol,
            }[detector_mode]
            selected_by_symbol = {sym: list(selected_source.get(sym, [])) for sym in retained_symbols}
        elif runtime_mode == 'CSK':
            level_values = sequence_result.get('stats_csk_levels', [])
            if not isinstance(level_values, Sequence):
                raise RuntimeError("CSK calibration omitted class-grouped statistics.")
            for sym in retained_symbols:
                if sym < 0 or sym >= len(level_values):
                    raise RuntimeError(f"CSK calibration omitted level {sym}.")
                selected_by_symbol[sym] = _slice_grouped_class_values(level_values[sym], sym)
                target_da = str(pipeline.get('csk_target_channel', 'DA')).upper() == 'DA'
                raw_by_symbol[sym] = [pair[0] if target_da else pair[1] for pair in aux_by_symbol[sym]]
            if detector_mode == 'raw':
                raw_by_symbol = {sym: list(selected_by_symbol[sym]) for sym in retained_symbols}
            elif detector_mode == 'zscore':
                zscore_by_symbol = {sym: list(selected_by_symbol[sym]) for sym in retained_symbols}
            else:
                whitened_by_symbol = {sym: list(selected_by_symbol[sym]) for sym in retained_symbols}
        else:
            amplitude_raw = sequence_result.get('hybrid_amplitude_stats_raw_by_class', {})
            identity_raw = sequence_result.get('hybrid_identity_stats_raw_by_class', {})

            def _hybrid_label(sym: int) -> str:
                return f"{'DA' if (int(sym) >> 1) == 0 else 'SERO'}_{int(sym) & 1}"

            if isinstance(identity_raw, Mapping):
                for sym in retained_symbols:
                    hybrid_identity_by_symbol[sym] = _slice_grouped_class_values(
                        identity_raw.get(_hybrid_label(sym), []), sym
                    )
            if isinstance(amplitude_raw, Mapping):
                for sym in retained_symbols:
                    selected_by_symbol[sym] = _slice_grouped_class_values(
                        amplitude_raw.get(_hybrid_label(sym), []), sym
                    )

            missing_classes = [sym for sym in retained_symbols if not selected_by_symbol.get(sym)]
            if missing_classes:
                for sym in missing_classes:
                    retained_count = sum(1 for value in retained_tx if int(value) == int(sym))
                    fallback_length = warmup + retained_count
                    fallback_cfg = deepcopy(cal_cfg)
                    fallback_pipeline = fallback_cfg.setdefault('pipeline', {})
                    fallback_seed = calibration_seed + 100_003 + 1009 * int(sym)
                    fallback_seeds[int(sym)] = int(fallback_seed)
                    fallback_pipeline['random_seed'] = int(fallback_seed)
                    fallback_pipeline['sequence_length'] = int(fallback_length)
                    fallback_pipeline['_tx_symbols_override'] = [int(sym)] * int(fallback_length)
                    fallback_result = run_sequence(fallback_cfg)
                    fallback_tx = [int(value) for value in fallback_result.get('symbols_tx', [])]
                    if fallback_tx != [int(sym)] * int(fallback_length):
                        raise RuntimeError(
                            f"Hybrid fallback calibration did not honor the override for class {sym}."
                        )
                    raw_mapping = fallback_result.get(
                        'hybrid_amplitude_stats_raw_by_class', {}
                    )
                    values: Any = []
                    if isinstance(raw_mapping, Mapping):
                        values = raw_mapping.get(_hybrid_label(sym), [])
                    finite = _finite_values(values)
                    if not finite:
                        legacy = fallback_result.get('stats_hybrid_amp', [])
                        amp_bit = int(sym) & 1
                        if isinstance(legacy, Sequence) and amp_bit < len(legacy):
                            finite = _finite_values(legacy[amp_bit])
                    selected_by_symbol[sym] = finite[warmup:]

            for sym in retained_symbols:
                mol_da = (int(sym) >> 1) == 0
                raw_by_symbol[sym] = [pair[0] if mol_da else pair[1] for pair in aux_by_symbol[sym]]
            if detector_mode == 'raw':
                raw_by_symbol = {sym: list(selected_by_symbol[sym]) for sym in retained_symbols}
            elif detector_mode == 'zscore':
                zscore_by_symbol = {sym: list(selected_by_symbol[sym]) for sym in retained_symbols}
            else:
                whitened_by_symbol = {sym: list(selected_by_symbol[sym]) for sym in retained_symbols}

        use_ctrl = bool(pipeline.get('use_control_channel', True)) and runtime_mode != 'MoSK'

        def _payload(sym: int) -> Dict[str, Any]:
            pairs = list(aux_by_symbol.get(int(sym), []))
            if use_ctrl:
                single_pairs: List[Tuple[float, float]] = []
                diff_pairs = list(pairs)
            else:
                single_pairs = list(pairs)
                diff_pairs = list(pairs)
            return {
                'q_values': list(selected_by_symbol.get(int(sym), [])),
                'zscore_stats': list(zscore_by_symbol.get(int(sym), [])),
                'raw_stats': list(raw_by_symbol.get(int(sym), [])),
                'whitened_stats': list(whitened_by_symbol.get(int(sym), [])),
                'aux_q': pairs,
                'detector_mode': detector_mode,
                'channel_integrals': {
                    'runtime_detector': list(pairs),
                    'tail_single': list(single_pairs),
                    'tail_diff': list(diff_pairs),
                    'full_single': list(single_pairs),
                    'full_diff': list(diff_pairs),
                },
                'hybrid_identity_stats': list(hybrid_identity_by_symbol.get(int(sym), [])),
            }

        result: Dict[str, Any] = _payload(int(symbol))
        if return_by_symbol:
            result['per_symbol'] = {int(sym): _payload(int(sym)) for sym in retained_symbols}
        result['warmup_symbols'] = int(warmup)
        result['sequence_length'] = int(len(prescribed))
        result['retained_sequence_length'] = int(len(retained_tx))
        result['tx_symbols'] = list(retained_tx)
        result['calibration_seed'] = int(calibration_seed)
        result['tx_symbols_overridden'] = bool(sequence_result.get('tx_symbols_overridden', True))
        result['tx_symbols_source'] = str(
            sequence_result.get('tx_symbols_source', 'pipeline._tx_symbols_override')
        )
        result['calibration_engine'] = 'src.pipeline.run_sequence'
        result['channel_integrals_source'] = (
            'run_sequence.constellation_points configured detector window'
        )
        result['hybrid_fallback_calibration_seeds'] = dict(fallback_seeds)
        result['ctrl_reference_gain'] = float(
            sequence_result.get('ctrl_reference_gain', pipeline.get('ctrl_reference_gain', 1.0))
        )

        rho_cc = float(sequence_result.get('rho_cc', sequence_result.get('rho_cc_used', np.nan)))
        rho_cc_measured = float(sequence_result.get('rho_cc_measured', np.nan))
        rho_signal_measured = float(sequence_result.get('rho_signal_ctrl_measured', np.nan))
        result['correlation_metadata'] = {
            key: sequence_result.get(key)
            for key in (
                'rho_cc',
                'rho_cc_used',
                'rho_cc_measured',
                'rho_signal_ctrl_measured',
                'rho_da_ctrl_measured',
                'rho_sero_ctrl_measured',
                'rho_between_channels_after_ctrl_used',
                'ctrl_reference_gain',
            )
            if key in sequence_result
        }
        if runtime_mode == 'CSK' and pipeline.get('csk_store_combiner_meta', True):
            combiner = pipeline.get('csk_selected_combiner', pipeline.get('csk_combiner', 'zscore'))
            leakage = float(pipeline.get('csk_leakage_frac', 0.0))
            result.update({
                'combiner': combiner,
                'rho_cc': rho_cc,
                'rho_cc_measured': rho_cc_measured,
                'rho_signal_ctrl_measured': rho_signal_measured,
                'leakage_frac': leakage if combiner == 'leakage' else np.nan,
            })
        if runtime_mode == 'Hybrid':
            result['rho_cc'] = rho_cc
            result['rho_cc_measured'] = rho_cc_measured
            result['rho_signal_ctrl_measured'] = rho_signal_measured
        return result
    except Exception as exc:
        if failures is not None:
            failures.append(exc)
        return None


def _measure_rho_for_seed(cfg: Dict[str, Any], mode: str) -> float:
    """Measure signal-to-CTRL correlation from one continuous noise-only record."""
    if not cfg['pipeline'].get('use_control_channel', True):
        return float('nan')
    if mode not in ('CSK', 'Hybrid'):
        return float('nan')
    reject_engine_warmup_symbols(cfg)
    try:
        cal = deepcopy(cfg)
        pipeline = cal.setdefault('pipeline', {})
        record_length = max(3, int(pipeline.get('_rho_measurement_symbols', 20)))
        pipeline['modulation'] = 'CSK' if mode == 'CSK' else 'Hybrid'
        pipeline['sequence_length'] = int(record_length)
        pipeline['_tx_symbols_override'] = [0] * int(record_length)
        pipeline['Nm_per_symbol'] = 0
        pipeline['_noise_only_run'] = True
        pipeline['enable_isi'] = False
        pipeline['isi_memory_symbols'] = 0
        pipeline['_suppress_threshold_warnings'] = True
        if mode == 'CSK':
            level_count = max(2, int(pipeline.get('csk_levels', 4)))
            target = str(pipeline.get('csk_target_channel', 'DA')).lower()
            pipeline.setdefault(f'csk_thresholds_{target}', [0.0] * (level_count - 1))
            pipeline.setdefault('csk_thresholds_increasing', True)
        else:
            pipeline.setdefault('mosk_threshold', 0.0)
            pipeline.setdefault('mosk_comparator', '>')
            pipeline.setdefault('hybrid_threshold_da', 0.0)
            pipeline.setdefault('hybrid_threshold_sero', 0.0)
            pipeline.setdefault('hybrid_threshold_da_increasing', True)
            pipeline.setdefault('hybrid_threshold_sero_increasing', True)
        cal['disable_progress'] = True
        measured = run_sequence(cal)
    except Exception:
        return float('nan')
    direct = _coerce_float(measured.get('rho_signal_ctrl_measured'))
    if np.isfinite(direct):
        return float(direct)
    component_values = [
        _coerce_float(measured.get('rho_da_ctrl_measured')),
        _coerce_float(measured.get('rho_sero_ctrl_measured')),
    ]
    finite = [value for value in component_values if np.isfinite(value)]
    if finite:
        return float(np.mean(finite))
    return float('nan')

# ============= RUNTIME WORKERS =============
def run_single_instance(config: Dict[str, Any], seed: int, attach_isi_meta: bool = True) -> Optional[Dict[str, Any]]:
    return sweep_service.run_single_instance(sys.modules[__name__], config, seed, attach_isi_meta)

def _apply_sweep_param(cfg_obj: Dict[str, Any], param_name: str, param_value: Union[float, int]) -> None:
    sweep_service.apply_sweep_param(sys.modules[__name__], cfg_obj, param_name, param_value)


def _get_param_value(cfg_obj: Dict[str, Any], param_name: str) -> Any:
    if '.' in param_name:
        keys = param_name.split('.')
        target = cfg_obj
        for key in keys[:-1]:
            target = target.get(key, {})
        return target.get(keys[-1])
    return cfg_obj.get(param_name)


def _build_freeze_snapshot(cfg_base: Dict[str, Any],
                           param_name: str,
                           baseline_value: Union[float, int, None],
                           cal_seeds: List[int],
                           recalibrate: bool) -> Optional[Dict[str, Any]]:
    if baseline_value is None:
        return None

    cfg_snap = deepcopy(cfg_base)
    _apply_sweep_param(cfg_snap, param_name, baseline_value)

    detector_mode = str(cfg_snap['pipeline'].get('detector_mode', 'zscore')).lower()

    thresholds: Dict[str, Union[float, List[float], str]] = {}
    if cal_seeds:
        thresholds = calibrate_thresholds_cached(cfg_snap, cal_seeds, recalibrate)

    Ts = float(cfg_snap['pipeline']['symbol_period_s'])
    dt = float(cfg_snap['sim']['dt_s'])
    detection_window_s = _resolve_decision_window(cfg_snap, Ts, dt)
    noise_components: Dict[str, float] = {}
    sigma_da, sigma_sero = calculate_proper_noise_sigma(cfg_snap, detection_window_s, components_out=noise_components)

    noise_cfg = cfg_snap.get('noise', {})
    use_ctrl = bool(cfg_snap['pipeline'].get('use_control_channel', True))
    mod = cfg_snap['pipeline']['modulation']

    # Use the correlations of the PSD-integrated covariance, as run_sequence and
    # threshold calibration do; the configured scalars are fallbacks only.
    rho_pre_cfg = float(noise_cfg.get('rho_corr', noise_cfg.get('rho_correlated', 0.9)))
    rho_post_default = float(noise_cfg.get('effective_correlation', 0.0))
    rho_post_cfg = float(noise_cfg.get('rho_between_channels_after_ctrl', rho_post_default))
    rho_pre = float(noise_components.get(
        'rho_pre_ctrl_total_covariance', noise_components.get('rho_pre_ctrl', rho_pre_cfg)
    ))
    rho_post = float(noise_components.get(
        'rho_post_ctrl_total_covariance', noise_components.get('rho_post_ctrl', rho_post_cfg)
    ))

    if mod == 'MoSK':
        rho_for_diff = rho_pre
    else:
        rho_for_diff = rho_post if use_ctrl else rho_pre
    rho_for_diff = max(-1.0, min(1.0, rho_for_diff))

    sigma_diff = float(noise_components.get('sigma_diff_charge', float('nan')))
    if not (math.isfinite(sigma_diff) and sigma_diff > 0.0):
        sigma_diff = math.sqrt(max(
            sigma_da * sigma_da + sigma_sero * sigma_sero - 2.0 * rho_for_diff * sigma_da * sigma_sero,
            0.0
        ))

    cfg_mosk = deepcopy(cfg_snap)
    cfg_mosk['pipeline']['modulation'] = 'MoSK'
    noise_components_mosk: Dict[str, float] = {}
    sigma_da_mosk, sigma_sero_mosk = calculate_proper_noise_sigma(
        cfg_mosk, detection_window_s, components_out=noise_components_mosk
    )
    sigma_diff_mosk = float(noise_components_mosk.get('sigma_diff_charge', float('nan')))
    if not (math.isfinite(sigma_diff_mosk) and sigma_diff_mosk > 0.0):
        sigma_diff_mosk = math.sqrt(max(
            sigma_da_mosk * sigma_da_mosk + sigma_sero_mosk * sigma_sero_mosk - 2.0 * rho_pre * sigma_da_mosk * sigma_sero_mosk,
            0.0
        ))

    noise_payload = {
        'sigma_da': float(sigma_da),
        'sigma_sero': float(sigma_sero),
        'sigma_diff': float(sigma_diff),
        'sigma_diff_mosk': float(sigma_diff_mosk),
        'rho_for_diff': float(rho_for_diff),
        'rho_cc': float(rho_post if use_ctrl else rho_pre),
        'detection_window_s': float(detection_window_s),
        'noise_components': dict(noise_components),
        'detector_mode': detector_mode,
    }

    # The id names what decides: the threshold entries the engine applies and the
    # calibrated decision window, not the time stamp and provenance of the fit.
    fingerprint = json.dumps({
        "thresholds": _json_safe(sweep_service._threshold_resume_identity(thresholds)),
        "noise": _json_safe(noise_payload),
        "detector_mode": detector_mode,
        "param": param_name,
    }, sort_keys=True, allow_nan=True, default=str)
    baseline_id = hashlib.sha1(fingerprint.encode('utf-8')).hexdigest()[:12]

    snapshot = {
        'thresholds': thresholds,
        'noise': noise_payload,
        'freeze_noise': True,
        'detector_mode': detector_mode,
        'baseline_id': baseline_id,
        'sweep_param': param_name,
        'baseline_value': baseline_value,
    }
    return snapshot


def _median_nan(values: Iterable[Any]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return float('nan')
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float('nan')
    return float(np.median(finite))


def _aggregate_csk_symbol_debug(results: Sequence[Mapping[str, Any]], level_count: int) -> Dict[str, Any]:
    levels = max(int(level_count), 2)
    confusion = np.zeros((levels, levels), dtype=np.int64)
    total_symbols = 0
    invalid_pred = 0
    invalid_true = 0
    seeds_with_symbols = 0

    for record in results:
        tx_raw = record.get("symbols_tx")
        rx_raw = record.get("symbols_rx")
        if not isinstance(tx_raw, Sequence) or isinstance(tx_raw, (str, bytes)):
            continue
        if not isinstance(rx_raw, Sequence) or isinstance(rx_raw, (str, bytes)):
            continue
        pair_count = min(len(tx_raw), len(rx_raw))
        if pair_count <= 0:
            continue
        seeds_with_symbols += 1
        for idx in range(pair_count):
            try:
                true_level = int(tx_raw[idx])
                pred_level = int(rx_raw[idx])
            except (TypeError, ValueError):
                continue
            if 0 <= true_level < levels:
                total_symbols += 1
                if 0 <= pred_level < levels:
                    confusion[true_level, pred_level] += 1
                else:
                    invalid_pred += 1
            else:
                invalid_true += 1

    if total_symbols <= 0:
        return {
            "csk_debug_symbols_from_confusion": 0,
            "csk_debug_seeds_with_symbols": 0,
            "csk_debug_invalid_pred_rate": float("nan"),
            "csk_debug_invalid_true_count": 0,
            "csk_debug_ser_from_confusion": float("nan"),
            "csk_debug_pair_swap_01_rate": float("nan"),
            "csk_debug_pair_swap_23_rate": float("nan"),
            "csk_debug_top_swap_pair": "",
            "csk_debug_top_swap_rate": float("nan"),
            "csk_debug_confusion_matrix": "[]",
            "csk_debug_level_accuracy": "[]",
        }

    diag_correct = int(np.trace(confusion))
    total_errors = int(max(total_symbols - diag_correct, 0) + invalid_pred)
    ser_from_confusion = float(total_errors / total_symbols)
    invalid_pred_rate = float(invalid_pred / total_symbols)

    def _pair_swap_rate(i: int, j: int) -> float:
        if i < 0 or j < 0 or i >= levels or j >= levels:
            return float("nan")
        return float((confusion[i, j] + confusion[j, i]) / total_symbols)

    pair_swap_01 = _pair_swap_rate(0, 1)
    pair_swap_23 = _pair_swap_rate(2, 3)
    top_pair = ""
    top_rate = float("nan")
    for i in range(levels):
        for j in range(i + 1, levels):
            rate = _pair_swap_rate(i, j)
            if not math.isfinite(rate):
                continue
            if not math.isfinite(top_rate) or rate > top_rate:
                top_rate = rate
                top_pair = f"{i}-{j}"

    level_accuracy: List[float] = []
    for idx in range(levels):
        row_total = int(np.sum(confusion[idx, :]))
        if row_total <= 0:
            level_accuracy.append(float("nan"))
        else:
            level_accuracy.append(float(confusion[idx, idx] / row_total))

    return {
        "csk_debug_symbols_from_confusion": int(total_symbols),
        "csk_debug_seeds_with_symbols": int(seeds_with_symbols),
        "csk_debug_invalid_pred_rate": float(invalid_pred_rate),
        "csk_debug_invalid_true_count": int(invalid_true),
        "csk_debug_ser_from_confusion": float(ser_from_confusion),
        "csk_debug_pair_swap_01_rate": float(pair_swap_01),
        "csk_debug_pair_swap_23_rate": float(pair_swap_23),
        "csk_debug_top_swap_pair": top_pair,
        "csk_debug_top_swap_rate": float(top_rate) if math.isfinite(top_rate) else float("nan"),
        "csk_debug_confusion_matrix": json.dumps(confusion.astype(int).tolist(), separators=(",", ":")),
        "csk_debug_level_accuracy": json.dumps(level_accuracy, separators=(",", ":")),
    }


def _measure_noise_snapshot(cfg_base: Dict[str, Any],
                            param_name: str,
                            param_value: Union[float, int],
                            seeds: List[int],
                            noise_seq_len: int) -> Optional[Dict[str, Any]]:
    cfg_noise = deepcopy(cfg_base)
    _apply_sweep_param(cfg_noise, param_name, param_value)

    pipeline_cfg = cfg_noise.setdefault('pipeline', {})
    pipeline_cfg['Nm_per_symbol'] = 0
    pipeline_cfg['_noise_only_run'] = True
    pipeline_cfg['_collect_noise_components'] = True
    pipeline_cfg['sequence_length'] = max(int(noise_seq_len), 8)
    cfg_noise['disable_progress'] = True
    cfg_noise['verbose'] = False

    results: List[Dict[str, Any]] = []
    for seed in seeds:
        pipeline_cfg['random_seed'] = int(seed)
        res = run_single_instance(cfg_noise, seed, attach_isi_meta=False)
        if res is not None:
            results.append(res)

    if not results:
        return None

    pipeline_cfg.pop('_collect_noise_components', None)

    def _collect(field: str) -> List[float]:
        collected: List[float] = []
        for r in results:
            try:
                collected.append(float(r.get(field, float('nan'))))
            except (TypeError, ValueError):
                collected.append(float('nan'))
        return collected

    med_sigma_da = _median_nan(_collect('noise_sigma_da'))
    med_sigma_sero = _median_nan(_collect('noise_sigma_sero'))
    med_sigma_diff = _median_nan(_collect('noise_sigma_I_diff'))
    med_sigma_diff_charge = _median_nan(_collect('noise_sigma_diff_charge'))
    med_sigma_single = _median_nan(_collect('noise_sigma_single'))
    med_rho = _median_nan(_collect('noise_rho_measured'))
    med_sample_size = _median_nan(_collect('noise_sigma_sample_size'))
    med_window = _median_nan(_collect('detection_window_s'))
    med_sigma_diff_current = _median_nan(_collect('noise_sigma_diff_current_measured'))
    med_sigma_thermal = _median_nan(_collect('noise_sigma_thermal'))
    med_sigma_flicker = _median_nan(_collect('noise_sigma_flicker'))
    med_sigma_drift = _median_nan(_collect('noise_sigma_drift'))
    med_fraction_thermal = _median_nan(_collect('noise_thermal_fraction'))
    med_fraction_flicker = _median_nan(_collect('noise_flicker_fraction'))
    med_fraction_drift = _median_nan(_collect('noise_drift_fraction'))
    med_sigma_thermal_single = _median_nan(_collect('noise_sigma_thermal_single_measured'))
    med_sigma_flicker_single = _median_nan(_collect('noise_sigma_flicker_single_measured'))
    med_sigma_drift_single = _median_nan(_collect('noise_sigma_drift_single_measured'))
    med_ctrl_reduction = _median_nan(_collect('noise_ctrl_reduction_fraction_mean'))

    detection_window_s = float(med_window) if math.isfinite(med_window) else float('nan')
    if not math.isfinite(detection_window_s):
        try:
            detection_window_s = float(cfg_noise.get('detection', {}).get('decision_window_s', float('nan')))
        except (TypeError, ValueError):
            detection_window_s = float('nan')
    if not math.isfinite(detection_window_s):
        try:
            Ts = float(cfg_noise.get('pipeline', {}).get('symbol_period_s', float('nan')))
            dt = float(cfg_noise.get('sim', {}).get('dt_s', float('nan')))
            if math.isfinite(Ts) and math.isfinite(dt):
                detection_window_s = float(_resolve_decision_window(cfg_noise, Ts, dt))
        except Exception:
            detection_window_s = float('nan')

    noise_cfg = cfg_noise.get('noise', {})
    rho_pre = float(noise_cfg.get('rho_corr', noise_cfg.get('rho_correlated', 0.9)))
    rho_pre = max(-1.0, min(1.0, rho_pre))

    sigma_diff_mosk = med_sigma_diff
    if math.isfinite(detection_window_s):
        try:
            cfg_mosk = deepcopy(cfg_noise)
            pipeline_mosk = cfg_mosk.setdefault('pipeline', {})
            pipeline_mosk['modulation'] = 'MoSK'
            pipeline_mosk['use_control_channel'] = False
            pipeline_mosk.setdefault('channel_profile', 'dual')
            noise_components_mosk: Dict[str, float] = {}
            sigma_da_mosk, sigma_sero_mosk = calculate_proper_noise_sigma(
                cfg_mosk, detection_window_s, components_out=noise_components_mosk
            )
            sigma_diff_mosk_calc = float(noise_components_mosk.get('sigma_diff_charge', float('nan')))
            if not (math.isfinite(sigma_diff_mosk_calc) and sigma_diff_mosk_calc > 0.0):
                sigma_diff_mosk_calc = math.sqrt(max(
                    sigma_da_mosk * sigma_da_mosk + sigma_sero_mosk * sigma_sero_mosk - 2.0 * rho_pre * sigma_da_mosk * sigma_sero_mosk,
                    0.0
                ))
            if math.isfinite(sigma_diff_mosk_calc):
                sigma_diff_mosk = float(sigma_diff_mosk_calc)
        except Exception:
            sigma_diff_mosk = med_sigma_diff

    noise_payload = {
        'sigma_da': med_sigma_da,
        'sigma_sero': med_sigma_sero,
        'sigma_diff': med_sigma_diff,
        'sigma_diff_mosk': sigma_diff_mosk,
        'rho_for_diff': med_rho,
        'rho_cc': med_rho,
        'detection_window_s': med_window,
        'noise_components': {
            'sigma_diff_charge': med_sigma_diff_charge,
            'sigma_diff_mosk': sigma_diff_mosk,
            'single_ended_sigma': med_sigma_single,
            'thermal_sigma': med_sigma_thermal,
            'flicker_sigma': med_sigma_flicker,
            'drift_sigma': med_sigma_drift,
            'thermal_fraction': med_fraction_thermal,
            'flicker_fraction': med_fraction_flicker,
            'drift_fraction': med_fraction_drift,
            'thermal_sigma_single': med_sigma_thermal_single,
            'flicker_sigma_single': med_sigma_flicker_single,
            'drift_sigma_single': med_sigma_drift_single,
            'ctrl_reduction_fraction_mean': med_ctrl_reduction,
        },
        'detector_mode': str(pipeline_cfg.get('detector_mode', 'zscore')).lower(),
        'sample_size': med_sample_size,
        'source': 'noise_only_sweep',
        'ctrl_reduction_fraction_mean': med_ctrl_reduction,
    }

    median_map = {
        'noise_sigma_da': med_sigma_da,
        'noise_sigma_sero': med_sigma_sero,
        'noise_sigma_I_diff': med_sigma_diff,
        'noise_sigma_diff_charge': med_sigma_diff_charge,
        'noise_sigma_single': med_sigma_single,
        'noise_rho_measured': med_rho,
        'noise_sigma_sample_size': med_sample_size,
        'noise_sigma_diff_current_measured': med_sigma_diff_current,
        'detection_window_s': med_window,
        'noise_sigma_thermal': med_sigma_thermal,
        'noise_sigma_flicker': med_sigma_flicker,
        'noise_sigma_drift': med_sigma_drift,
        'noise_sigma_diff_mosk': sigma_diff_mosk,
        'noise_thermal_fraction': med_fraction_thermal,
        'noise_flicker_fraction': med_fraction_flicker,
        'noise_drift_fraction': med_fraction_drift,
        'noise_sigma_thermal_single_measured': med_sigma_thermal_single,
        'noise_sigma_flicker_single_measured': med_sigma_flicker_single,
        'noise_sigma_drift_single_measured': med_sigma_drift_single,
        'noise_ctrl_reduction_fraction_mean': med_ctrl_reduction,
    }

    return {
        'noise': noise_payload,
        'medians': median_map,
        'seed_count': len(results),
    }


def _build_noise_freeze_map(cfg_base: Dict[str, Any],
                            param_name: str,
                            values: Iterable[Union[float, int]],
                            seeds: List[int],
                            noise_seq_len: int,
                            pm: Optional[ProgressManager] = None,
                            progress_key: Optional[Any] = None,
                            description: str = "Noise-only sweep") -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    values_list = list(values)
    noise_map: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []

    if not values_list or not seeds:
        return noise_map, rows

    task = None
    if pm is not None:
        try:
            task = pm.task(total=len(values_list), description=description,
                           parent=progress_key, kind='sweep')
        except Exception:
            task = None

    for value in values_list:
        snapshot = _measure_noise_snapshot(cfg_base, param_name, value, seeds, noise_seq_len)
        key = _value_key(value)
        if snapshot:
            noise_map[key] = snapshot['noise']
            med = snapshot['medians']
            det_cfg = cfg_base.get('detection', {}) if isinstance(cfg_base.get('detection', {}), dict) else {}
            use_ctrl = bool(cfg_base.get('pipeline', {}).get('use_control_channel', True))
            snr_db = float('nan')
            snr_db_csk_min = float('nan')
            snr_db_mosk = float('nan')
            snr_db_amp = float('nan')
            snr_semantics = "Noise-only measurement"
            snr_csk_method = ''
            snr_csk_boundary = ''
            snr_amp_method = ''
            snr_amp_worst = ''
            csk_summary_export: Dict[int, Dict[str, float]] = {}
            hybrid_amp_summary_export: Dict[str, Dict[str, float]] = {}
            hybrid_amp_detail: Dict[str, float] = {}
            row: Dict[str, Any] = {
                'sweep_param': param_name,
                'value': float(value),
                'value_key': key,
                'use_ctrl': use_ctrl,
                'noise_sigma_da': med.get('noise_sigma_da', float('nan')),
                'noise_sigma_sero': med.get('noise_sigma_sero', float('nan')),
                'noise_sigma_I_diff': med.get('noise_sigma_I_diff', float('nan')),
                'noise_sigma_diff_charge': med.get('noise_sigma_diff_charge', float('nan')),
                'noise_sigma_single': med.get('noise_sigma_single', float('nan')),
                'noise_rho_measured': med.get('noise_rho_measured', float('nan')),
                'noise_sigma_sample_size': med.get('noise_sigma_sample_size', float('nan')),
                'noise_sigma_diff_current_measured': med.get('noise_sigma_diff_current_measured', float('nan')),
                'detection_window_s': med.get('detection_window_s', float('nan')),
                'decision_window_policy': det_cfg.get('decision_window_policy', 'unknown'),
                'decision_window_fraction': det_cfg.get('decision_window_fraction'),
                'decision_window_anchor': det_cfg.get('decision_window_anchor'),
                'noise_sigma_thermal': med.get('noise_sigma_thermal', float('nan')),
                'noise_sigma_flicker': med.get('noise_sigma_flicker', float('nan')),
                'noise_sigma_drift': med.get('noise_sigma_drift', float('nan')),
                'noise_thermal_fraction': med.get('noise_thermal_fraction', float('nan')),
                'noise_flicker_fraction': med.get('noise_flicker_fraction', float('nan')),
                'noise_drift_fraction': med.get('noise_drift_fraction', float('nan')),
                'noise_sigma_thermal_single_measured': med.get('noise_sigma_thermal_single_measured', float('nan')),
                'noise_sigma_flicker_single_measured': med.get('noise_sigma_flicker_single_measured', float('nan')),
                'noise_sigma_drift_single_measured': med.get('noise_sigma_drift_single_measured', float('nan')),
                'noise_ctrl_reduction_fraction_mean': med.get('noise_ctrl_reduction_fraction_mean', float('nan')),
                'seed_count': snapshot.get('seed_count', len(seeds)),
            }
            row['snr_db'] = snr_db
            row['snr_db_csk_min'] = snr_db_csk_min
            row['snr_db_mosk'] = snr_db_mosk
            row['snr_db_amp'] = snr_db_amp
            row['snr_semantics'] = snr_semantics
            row['snr_csk_method'] = snr_csk_method
            row['snr_csk_boundary_min'] = snr_csk_boundary
            row['snr_amp_method'] = snr_amp_method
            row['snr_amp_worst_molecule'] = snr_amp_worst
            row['csk_level_stats_summary'] = csk_summary_export
            row['hybrid_amp_stats_summary'] = hybrid_amp_summary_export
            row['hybrid_amp_detail_db'] = hybrid_amp_detail
            rows.append(row)
        if task:
            task.update(1)

    if task:
        task.close()

    return noise_map, rows


def run_zero_signal_noise_analysis(
    cfg: Dict[str, Any],
    mode: str,
    args: argparse.Namespace,
    nm_values: Sequence[Union[int, float]],
    lod_distance_grid: Sequence[Union[int, float]],
    seeds: Sequence[int],
    data_dir: Path,
    suffix: str,
    pm: ProgressManager,
    hierarchy_supported: bool,
    mode_key: Optional[Any],
) -> None:
    if getattr(args, "skip_noise_sweep", False):
        _warn_synthetic_noise("zero-signal noise sweep was skipped (--skip-noise-sweep).")
        return

    noise_seed_count = min(int(max(args.noise_only_seeds, 1)), len(seeds))
    if noise_seed_count <= 0:
        print("??  Skipping zero-signal noise sweep (no seeds available).")
        _warn_synthetic_noise("zero-signal noise sweep could not run (no seeds available).")
        return

    noise_seeds = [int(s) for s in seeds[:noise_seed_count]]
    noise_seq_len = int(max(args.noise_only_seq_len, 8))
    cfg.setdefault('_noise_freeze_map', {})

    noise_csv = data_dir / f"noise_only_{mode.lower()}{suffix}.csv"
    noise_meta_path = data_dir / f"noise_only_{mode.lower()}{suffix}.meta.json"
    fingerprint = _noise_fingerprint(
        mode=mode,
        suffix=suffix,
        nm_values=nm_values,
        lod_distance_grid=lod_distance_grid,
        noise_seeds=noise_seeds,
        noise_seq_len=noise_seq_len,
        cfg=cfg,
    )

    if (getattr(args, "resume", False)
            and not getattr(args, "recalibrate", False)
            and not getattr(args, "force_noise_resample", False)):
        cached_meta = _load_noise_meta(noise_meta_path)
        if cached_meta and cached_meta.get("fingerprint") == fingerprint:
            saved_map = cached_meta.get("freeze_map")
            if isinstance(saved_map, dict) and saved_map:
                cfg['_noise_freeze_map'].update(deepcopy(saved_map))
                saved_dist_map = cached_meta.get("freeze_distance_map")
                if isinstance(saved_dist_map, dict) and saved_dist_map:
                    cfg['_noise_freeze_distance_map'] = deepcopy(saved_dist_map)
                print(f"↩️  Resume: zero-signal noise sweep already complete ({mode}).")
                return

    print("? Measuring zero-signal noise floor...")

    cfg_noise_ready = deepcopy(cfg)
    cfg_noise_ready.setdefault('pipeline', {})['_suppress_threshold_warnings'] = True
    try:
        warm_seeds = list(range(max(1, min(len(noise_seeds), 6))))
        warm_thresholds = calibrate_thresholds(
            cfg_noise_ready,
            warm_seeds,
            recalibrate=args.recalibrate,
            save_to_file=False,
            verbose=False,
        )
        for key, value in warm_thresholds.items():
            if isinstance(key, str) and key.startswith("noise."):
                cfg_noise_ready.setdefault("noise", {})[key.split(".", 1)[1]] = value
            elif _should_apply_threshold_key(key):
                cfg_noise_ready.setdefault('pipeline', {})[key] = value
    except Exception as exc:
        # The zero-signal records below measure noise only; they do not use thresholds.
        calibration_service.warn_calibration_failure("zero-signal noise sweep (pre-noise calibration)", cfg_noise_ready, exc)

    noise_rows: List[Dict[str, Any]] = []

    noise_map_nm, rows_nm = _build_noise_freeze_map(
        cfg_noise_ready,
        "pipeline.Nm_per_symbol",
        nm_values,
        noise_seeds,
        noise_seq_len=noise_seq_len,
        pm=pm if hierarchy_supported else None,
        progress_key=mode_key if hierarchy_supported else None,
        description="Noise-only (Nm)"
    )
    if noise_map_nm:
        cfg['_noise_freeze_map'].setdefault("pipeline.Nm_per_symbol", {}).update(noise_map_nm)
        noise_rows.extend([{**row, 'mode': mode, 'stage': 'Nm'} for row in rows_nm])
    else:
        _warn_synthetic_noise("noise-only sweep for Nm failed to produce measurements.")

    noise_map_dist, rows_dist = _build_noise_freeze_map(
        cfg_noise_ready,
        "pipeline.distance_um",
        lod_distance_grid,
        noise_seeds,
        noise_seq_len=noise_seq_len,
        pm=pm if hierarchy_supported else None,
        progress_key=mode_key if hierarchy_supported else None,
        description="Noise-only (distance)"
    )
    if noise_map_dist:
        cfg['_noise_freeze_map'].setdefault("pipeline.distance_um", {}).update(noise_map_dist)
        cfg['_noise_freeze_distance_map'] = noise_map_dist
        noise_rows.extend([{**row, 'mode': mode, 'stage': 'distance'} for row in rows_dist])
    else:
        _warn_synthetic_noise("noise-only sweep for distance failed to produce measurements.")

    if not noise_rows:
        return

    noise_df = pd.DataFrame(noise_rows)
    if noise_csv.exists():
        try:
            existing_noise = _filter_transport_model_dataframe(pd.read_csv(noise_csv))
            combined_noise = pd.concat([existing_noise, noise_df], ignore_index=True)
        except Exception as exc:
            print(f"??  Could not read existing noise CSV ({exc}); overwriting.")
            combined_noise = noise_df
    else:
        combined_noise = noise_df
    noise_subset_cols = [col for col in ['mode', 'stage', 'sweep_param', 'value_key'] if col in combined_noise.columns]
    if noise_subset_cols:
        combined_noise = combined_noise.drop_duplicates(subset=noise_subset_cols, keep='last')
    _atomic_write_csv(noise_csv, combined_noise)
    print(f"? Noise-only sweep results saved to {noise_csv}")

    meta_payload = {
        "version": "v3_continuous_sequence_noise",
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
        "transport_cache_token": _transport_cache_token(cfg),
        "noise_cache_token": _noise_cache_token(cfg),
        "fingerprint": fingerprint,
        "noise_seed_count": len(noise_seeds),
        "noise_seq_len": noise_seq_len,
        "noise_seeds": noise_seeds,
        "freeze_map": deepcopy(cfg.get('_noise_freeze_map', {})),
        "freeze_distance_map": deepcopy(cfg.get('_noise_freeze_distance_map', {})),
        "timestamp": time.time(),
    }
    meta_payload.update(_stage_metadata_fields(_resolve_stage_ids(noise_meta_path, explicit_stage_ids=_STAGE_IDS_BY_KEY["noise_only"])))
    _atomic_write_json(noise_meta_path, meta_payload)

def run_param_seed_combo(cfg_base: Dict[str, Any], param_name: str,
                         param_value: Union[float, int], seed: int,
                         debug_calibration: bool = False,
                         thresholds_override: Optional[Dict[str, Union[float, List[float], str]]] = None,
                         sweep_name: str = "ser_vs_nm", cache_tag: Optional[str] = None,
                         recalibrate: bool = False,
                         freeze_snapshot: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    return sweep_service.run_param_seed_combo(
        sys.modules[__name__],
        cfg_base,
        param_name,
        param_value,
        seed,
        debug_calibration=debug_calibration,
        thresholds_override=thresholds_override,
        sweep_name=sweep_name,
        cache_tag=cache_tag,
        recalibrate=recalibrate,
        freeze_snapshot=freeze_snapshot,
    )

# ============= SWEEPS (generic) =============
def _warn_sweep(message: str) -> None:
    """Log a sweep warning and make sure it reaches the console."""
    logger.warning(message)
    if logger.hasHandlers():
        # Without handlers the logging module itself writes the warning to stderr.
        print(f"WARNING: {message}")


def _finish_sweep_skips(sweep_name: str,
                        sweep_param: str,
                        skipped_points: List[str],
                        last_reason: str,
                        *,
                        rows_written: int,
                        seeds_requested: bool,
                        cancelled: bool,
                        all_refused_by_budget: bool) -> None:
    """Summarise the skipped points of a sweep; raise when the sweep wrote no row at all.

    A sweep whose every point the engine refuses for a sample budget is reported
    with a warning instead: the configuration has nothing to compute there.
    """
    if not skipped_points:
        return
    points = f"{sweep_param} = {', '.join(skipped_points)}"
    _warn_sweep(f"{sweep_name}: {len(skipped_points)} point(s) skipped without a row ({points})")
    if rows_written > 0 or not seeds_requested or cancelled:
        return
    if all_refused_by_budget:
        _warn_sweep(
            f"{sweep_name}: no row was written: the engine refuses the record of every point "
            f"for a sample budget ({points}); last error: {last_reason}"
        )
        return
    # A stage must not report a table that this sweep never wrote.
    raise RuntimeError(
        f"{sweep_name}: no row was written; no seed returned a result at any of the "
        f"{len(skipped_points)} point(s) ({points}); last error: {last_reason}"
    )


def run_sweep(cfg: Dict[str, Any],
              seeds: List[int],
              sweep_param: str,
              sweep_values: List[Union[float, int]],
              sweep_name: str,
              progress_mode: str,
              persist_csv: Optional[Path],
              resume: bool,
              debug_calibration: bool = False, 
              cache_tag: Optional[str] = None,
              pm: Optional[ProgressManager] = None,
              sweep_key: Optional[Any] = None,
              parent_key: Optional[Any] = None,
              recalibrate: bool = False) -> pd.DataFrame:
    """Run a parallel parameter sweep with resume-aware threshold handling.

    Completed values are persisted immediately when ``persist_csv`` is set.
    """
    # Threshold reuse must know whether this point belongs to a resumed sweep.
    if resume:
        cfg['_resume_active'] = True

    if persist_csv is not None:
        flush_staged_rows(persist_csv)

    pool = global_pool.get_pool()
    inline_mode = (progress_mode == "inline")
    # Direct study calls may not provide the pipeline progress manager.
    local_pm = pm or ProgressManager("none" if inline_mode else progress_mode)
    # An injected progress manager already owns its session metadata.
    if not pm and not inline_mode:
        session_meta = {"progress": progress_mode, "resume": False}
        local_pm = ProgressManager(progress_mode, gui_session_meta=session_meta)

    prep = sweep_service.prepare_sweep_execution(
        sys.modules[__name__],
        cfg,
        seeds,
        sweep_param,
        sweep_values,
        persist_csv,
        resume,
        cache_tag,
        recalibrate,
    )
    values_to_run = prep.values_to_run
    completed_values = prep.completed_values
    thresholds_map = prep.thresholds_map
    freeze_snapshot = prep.freeze_snapshot
    effective_cache_tag = prep.effective_cache_tag
    desired_ctrl = prep.desired_ctrl
    resume_hashes = prep.resume_hashes
    use_ctrl_by_value = prep.use_ctrl_by_value
    base_config_hash = _sweep_base_config_hash(cfg, sweep_param)

    job_bar: Optional[Any] = None
    inline_total_jobs = 0
    inline_done = 0
    inline_total_jobs = len(sweep_values) * len(seeds)
    inline_done = 0
    try:
        # Determine how many seed-jobs remain (for progress accounting)
        sweep_folder = sweep_service.resolve_sweep_folder(sweep_param)
    
        mode_name = cfg['pipeline']['modulation']
        corr_mode = _get_correlation_mode(cfg)
        use_ctrl = bool(cfg['pipeline'].get('use_control_channel', True))
    
        # Prefill progress from validated rows when a sweep resumes.
        planned_total_jobs = len(sweep_values) * len(seeds)
        done_jobs = 0
        if resume:
            done_jobs = sweep_service.count_done_seed_jobs(
                sys.modules[__name__],
                sweep_values=sweep_values,
                seeds=seeds,
                completed_values=completed_values,
                mode_name=mode_name,
                sweep_folder=sweep_folder,
                use_ctrl=use_ctrl,
                effective_cache_tag=effective_cache_tag,
                resume_hashes=resume_hashes,
                use_ctrl_by_value=use_ctrl_by_value,
            )

        # Scheduling uses remaining work; the progress bar uses the full sweep.
        total_jobs_remaining = planned_total_jobs - done_jobs
    
        # Bind to the full sweep total before advancing completed seed jobs.
        display_name = f"{cfg['pipeline']['modulation']} | {sweep_name} ({'CTRL' if use_ctrl else 'NoCtrl'})"
        inline_total_jobs = planned_total_jobs
        if sweep_key and pm and not inline_mode:
            # Reuse the keyed row created by the parent stage.
            job_bar = pm.task(total=planned_total_jobs, description=display_name,
                            key=sweep_key, parent=parent_key, kind="sweep")
        else:
            job_bar = local_pm.task(total=planned_total_jobs, description=display_name)

        if done_jobs > 0:
            # Reflect validated resume work without rerunning it.
            job_bar.update(done_jobs)
            inline_done = done_jobs
            inline_done = done_jobs
    
        # Collect rows
        aggregated_rows: List[Dict[str, Any]] = []
        is_lod_sweep = (sweep_param == 'pipeline.distance_um')
        if is_lod_sweep:
            timeout_s = int(cfg.get('_watchdog_secs', 600))
        else:
            timeout_s = int(cfg.get('_nonlod_watchdog_secs', cfg.get('_watchdog_secs', 600)))
        timeout_wait = timeout_s if timeout_s and timeout_s > 0 else None
        skipped_points: List[str] = []
        last_skip_reason = ""
        budget_refused_points = 0
        sweep_cancelled = False

        for v in values_to_run:
            thresholds_override = dict(thresholds_map.get(v, {}))
            exec_outcome = sweep_service.execute_value_seed_jobs(
                sys.modules[__name__],
                cfg=cfg,
                seeds=seeds,
                value=v,
                sweep_param=sweep_param,
                sweep_name=sweep_name,
                resume=resume,
                debug_calibration=debug_calibration,
                recalibrate=recalibrate,
                thresholds_override=thresholds_override,
                freeze_snapshot=freeze_snapshot,
                effective_cache_tag=effective_cache_tag,
                sweep_folder=sweep_folder,
                mode_name=mode_name,
                pm=pm,
                job_bar=job_bar,
                inline_done=inline_done,
                resume_hash=resume_hashes.get(_value_key(v)),
            )
            inline_done = exec_outcome.inline_done
            if exec_outcome.cancelled:
                sweep_cancelled = True
                break

            results = exec_outcome.results
            if not results:
                if seeds:
                    # The point gets no row; say so, with the engine's reason.
                    reason = exec_outcome.last_error or "no seed returned a result (the error of each seed is printed above)"
                    skipped_points.append(_value_key(v))
                    last_skip_reason = reason
                    if 0 < exec_outcome.failed_seeds == exec_outcome.budget_refused_seeds:
                        budget_refused_points += 1
                    _warn_sweep(
                        f"{sweep_name}: point {sweep_param}={_value_key(v)} skipped, no row written: "
                        f"none of {len(seeds)} seed(s) returned a result; last error: {reason}"
                    )
                continue

            # Aggregate across seeds for this value
            total_symbols = len(results) * cfg['pipeline']['sequence_length']
            total_errors = sum(cast(int, r['errors']) for r in results)
            ser = total_errors / total_symbols if total_symbols > 0 else 1.0
            if total_symbols > 0:
                z = 1.96
                p_hat = total_errors / total_symbols
                den = 1.0 + (z * z) / total_symbols
                center = (p_hat + (z * z) / (2 * total_symbols)) / den
                half = z * math.sqrt((p_hat * (1.0 - p_hat) / total_symbols) + (z * z) / (4 * total_symbols * total_symbols)) / den
                ci_low = max(0.0, center - half)
                ci_high = min(1.0, center + half)
            else:
                ci_low = float('nan')
                ci_high = float('nan')
    
            # pooled decision stats for SNR proxy
            def _coerce_finite(values: Iterable[Any]) -> List[float]:
                clean: List[float] = []
                for val in values:
                    try:
                        f = float(val)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(f):
                        clean.append(f)
                return clean

            def _merge_stat_summary(
                dest: Dict[Any, Dict[str, float]],
                key: Any,
                payload: Mapping[str, Any],
            ) -> None:
                try:
                    count = float(payload.get("count", 0.0))
                    mean = float(payload.get("mean", float("nan")))
                    var = float(payload.get("var", float("nan")))
                except (TypeError, ValueError):
                    return
                if not (math.isfinite(count) and count > 0):
                    return
                if not math.isfinite(mean):
                    return
                if not math.isfinite(var) or var < 0:
                    var = 0.0
                m2 = var * max(count - 1.0, 0.0)
                entry = dest.get(key)
                if entry is None:
                    dest[key] = {"count": count, "mean": mean, "m2": m2}
                    return
                prev_count = entry.get("count", 0.0)
                prev_mean = entry.get("mean", 0.0)
                prev_m2 = entry.get("m2", 0.0)
                total = prev_count + count
                if total <= 0:
                    return
                delta = mean - prev_mean
                entry["m2"] = prev_m2 + m2 + delta * delta * prev_count * count / total
                entry["mean"] = (prev_mean * prev_count + mean * count) / total
                entry["count"] = total

            def _summary_variance(entry: Mapping[str, Any]) -> float:
                count = float(entry.get("count", 0.0))
                if count <= 1:
                    return 0.0
                if "m2" in entry:
                    m2 = float(entry.get("m2", 0.0))
                    if not math.isfinite(m2) or m2 < 0:
                        return 0.0
                    return m2 / (count - 1.0)
                var = float(entry.get("var", 0.0))
                if not math.isfinite(var) or var < 0:
                    return 0.0
                return var

            def _export_summary(entry: Mapping[str, Any]) -> Dict[str, float]:
                return {
                    "count": float(entry.get("count", 0.0)),
                    "mean": float(entry.get("mean", float("nan"))),
                    "var": _summary_variance(entry),
                }

            def _paired_snr_db(samples_a: Sequence[float], samples_b: Sequence[float]) -> float:
                if not samples_a or not samples_b:
                    return float('nan')
                arr_a = np.asarray(samples_a, dtype=float)
                arr_b = np.asarray(samples_b, dtype=float)
                if arr_a.size < 2 or arr_b.size < 2:
                    return float('nan')
                mean_a = float(np.mean(arr_a))
                mean_b = float(np.mean(arr_b))
                diff = abs(mean_b - mean_a)
                var_a = float(np.var(arr_a, ddof=1))
                var_b = float(np.var(arr_b, ddof=1))
                denom = (arr_a.size + arr_b.size - 2)
                if denom > 0 and (var_a > 0 or var_b > 0):
                    pooled_var = (((arr_a.size - 1) * var_a) + ((arr_b.size - 1) * var_b)) / denom
                else:
                    pooled_var = (var_a + var_b) / 2.0
                if pooled_var <= 0 or not math.isfinite(pooled_var):
                    return float('nan')
                if diff == 0:
                    return float('-inf')
                snr_linear = (diff / math.sqrt(pooled_var)) ** 2
                if snr_linear <= 0 or not math.isfinite(snr_linear):
                    return float('nan')
                return 10.0 * math.log10(snr_linear)

            def _paired_snr_db_summary(stat_a: Mapping[str, Any], stat_b: Mapping[str, Any]) -> float:
                count_a = float(stat_a.get("count", 0.0))
                count_b = float(stat_b.get("count", 0.0))
                if count_a <= 0 or count_b <= 0:
                    return float('nan')
                mean_a = float(stat_a.get("mean", float('nan')))
                mean_b = float(stat_b.get("mean", float('nan')))
                if not (math.isfinite(mean_a) and math.isfinite(mean_b)):
                    return float('nan')
                diff = abs(mean_b - mean_a)
                if diff == 0:
                    return float('-inf')
                var_a = _summary_variance(stat_a)
                var_b = _summary_variance(stat_b)
                pooled_num = 0.0
                pooled_den = 0.0
                if count_a > 1 and math.isfinite(var_a):
                    pooled_num += (count_a - 1.0) * var_a
                    pooled_den += count_a - 1.0
                if count_b > 1 and math.isfinite(var_b):
                    pooled_num += (count_b - 1.0) * var_b
                    pooled_den += count_b - 1.0
                if pooled_den > 0:
                    pooled_var = pooled_num / pooled_den
                else:
                    finite_terms = [v for v in (var_a, var_b) if math.isfinite(v) and v >= 0.0]
                    if not finite_terms:
                        return float('nan')
                    pooled_var = float(np.mean(finite_terms))
                if pooled_var <= 0:
                    return float('nan')
                snr_linear = (diff ** 2) / pooled_var
                if snr_linear <= 0 or not math.isfinite(snr_linear):
                    return float('nan')
                return 10.0 * math.log10(snr_linear)

            def _dprime_from_snr_db(snr_db_val: float) -> float:
                if snr_db_val == float('-inf'):
                    return 0.0
                if not math.isfinite(snr_db_val):
                    return float('nan')
                return 10.0 ** (snr_db_val / 20.0)

            def _min_adjacent_snr(level_map: Dict[int, List[float]]) -> Tuple[float, Optional[Tuple[int, int]]]:
                if not level_map:
                    return float('nan'), None
                keys = sorted(level_map.keys())
                best = float('nan')
                best_pair: Optional[Tuple[int, int]] = None
                for idx_level in range(len(keys) - 1):
                    a_key = keys[idx_level]
                    b_key = keys[idx_level + 1]
                    snr_val = _paired_snr_db(level_map.get(a_key, []), level_map.get(b_key, []))
                    if math.isnan(snr_val):
                        continue
                    if math.isnan(best) or snr_val < best:
                        best = snr_val
                        best_pair = (a_key, b_key)
                return best, best_pair

            def _min_adjacent_snr_summary(summary_map: Dict[int, Dict[str, float]]) -> Tuple[float, Optional[Tuple[int, int]]]:
                if not summary_map:
                    return float('nan'), None
                keys = sorted(summary_map.keys())
                best = float('nan')
                best_pair: Optional[Tuple[int, int]] = None
                for idx_level in range(len(keys) - 1):
                    a_key = keys[idx_level]
                    b_key = keys[idx_level + 1]
                    snr_val = _paired_snr_db_summary(summary_map[a_key], summary_map[b_key])
                    if math.isnan(snr_val):
                        continue
                    if math.isnan(best) or snr_val < best:
                        best = snr_val
                        best_pair = (a_key, b_key)
                return best, best_pair

            all_a: List[float] = []
            all_b: List[float] = []
            charge_da_all: List[float] = []
            charge_sero_all: List[float] = []
            current_da_all: List[float] = []
            current_sero_all: List[float] = []
            csk_level_samples: Dict[int, List[float]] = {}
            csk_level_summary: Dict[int, Dict[str, float]] = {}
            hybrid_amp_samples: Dict[int, List[float]] = {}
            hybrid_amp_summary: Dict[Tuple[str, int], Dict[str, float]] = {}
            hybrid_mosk_summary: Dict[Tuple[str, int], Dict[str, float]] = {}
            for r in results:
                all_a.extend(cast(List[float], r.get('stats_da', [])))
                all_b.extend(cast(List[float], r.get('stats_sero', [])))
                charge_da_all.extend(cast(List[float], r.get('stats_charge_da', [])))
                charge_sero_all.extend(cast(List[float], r.get('stats_charge_sero', [])))
                current_da_all.extend(cast(List[float], r.get('stats_current_da', [])))
                current_sero_all.extend(cast(List[float], r.get('stats_current_sero', [])))

                level_summary = r.get('csk_level_stats')
                if isinstance(level_summary, Mapping):
                    for key_raw, payload in level_summary.items():
                        if not isinstance(payload, Mapping):
                            continue
                        try:
                            level_idx = int(key_raw)
                        except (TypeError, ValueError):
                            continue
                        _merge_stat_summary(csk_level_summary, level_idx, payload)

                levels = r.get('stats_csk_levels', [])
                if isinstance(levels, list):
                    for idx_level, samples in enumerate(levels):
                        if not isinstance(samples, list):
                            continue
                        filtered = _coerce_finite(samples)
                        if filtered:
                            csk_level_samples.setdefault(idx_level, []).extend(filtered)

                amp_summary = r.get('hybrid_amp_stats')
                if isinstance(amp_summary, Mapping):
                    for key_raw, payload in amp_summary.items():
                        if not isinstance(payload, Mapping):
                            continue
                        try:
                            mol_label, amp_token = str(key_raw).split('_', 1)
                            amp_idx = int(amp_token)
                        except (ValueError, AttributeError):
                            continue
                        mol_norm = mol_label.upper()
                        _merge_stat_summary(hybrid_amp_summary, (mol_norm, amp_idx), payload)

                mosk_summary = r.get('hybrid_mosk_stats')
                if isinstance(mosk_summary, Mapping):
                    for key_raw, payload in mosk_summary.items():
                        if not isinstance(payload, Mapping):
                            continue
                        try:
                            mol_label, amp_token = str(key_raw).split('_', 1)
                            amp_idx = int(amp_token)
                        except (ValueError, AttributeError):
                            continue
                        mol_norm = mol_label.upper()
                        _merge_stat_summary(hybrid_mosk_summary, (mol_norm, amp_idx), payload)

                amp_stats = r.get('stats_hybrid_amp', [])
                if isinstance(amp_stats, list):
                    for bit_idx, samples in enumerate(amp_stats[:2]):
                        if not isinstance(samples, list):
                            continue
                        filtered = _coerce_finite(samples)
                        if filtered:
                            hybrid_amp_samples.setdefault(bit_idx, []).extend(filtered)

            snr_lin = calculate_snr_from_stats(all_a, all_b) if all_a and all_b else 0.0
            snr_legacy_db = (10.0 * float(np.log10(snr_lin))) if snr_lin > 0 else float('nan')
            snr_db = snr_legacy_db
            mode_upper = mode_name.upper()
            snr_db_csk_min = float('nan')
            snr_csk_method = ''
            snr_csk_boundary: str = ''
            csk_summary_export = {level: _export_summary(summary) for level, summary in csk_level_summary.items()}
            snr_db_mosk = snr_legacy_db if mode_upper in ("MOSK", "HYBRID") else float('nan')
            snr_db_amp = float('nan')
            snr_amp_db_pooled_legacy = float('nan')
            snr_amp_method = ''
            snr_amp_worst = ''
            hybrid_amp_detail: Dict[str, float] = {}
            mosk_amp_detail: Dict[str, float] = {}
            hybrid_amp_summary_export = {
                f"{mol}_{amp}": _export_summary(summary)
                for (mol, amp), summary in hybrid_amp_summary.items()
            }
            hybrid_mosk_summary_export = {
                f"{mol}_{amp}": _export_summary(summary)
                for (mol, amp), summary in hybrid_mosk_summary.items()
            }
            snr_db_mosk_amp0 = float('nan')
            snr_db_mosk_amp1 = float('nan')
            snr_db_mosk_amp_worst = float('nan')
            snr_db_mosk_amp_mean = float('nan')

            if csk_level_summary:
                snr_db_csk_min, boundary = _min_adjacent_snr_summary(csk_level_summary)
                if not math.isnan(snr_db_csk_min):
                    snr_csk_method = 'summary'
                    if boundary:
                        snr_csk_boundary = f"{boundary[0]}-{boundary[1]}"
            if math.isnan(snr_db_csk_min):
                fallback_csk, fallback_pair = _min_adjacent_snr(csk_level_samples)
                if not math.isnan(fallback_csk):
                    snr_db_csk_min = fallback_csk
                    snr_csk_method = 'samples' if snr_csk_method == '' else snr_csk_method
                    if not snr_csk_boundary and fallback_pair:
                        snr_csk_boundary = f"{fallback_pair[0]}-{fallback_pair[1]}"

            if hybrid_amp_summary:
                grouped: Dict[str, Dict[int, Dict[str, float]]] = {}
                for (mol, amp_idx), summary in hybrid_amp_summary.items():
                    grouped.setdefault(mol, {})[amp_idx] = summary
                worst_val = float('nan')
                worst_mol = ''
                for mol_label, entries in grouped.items():
                    if 0 in entries and 1 in entries:
                        snr_val = _paired_snr_db_summary(entries[0], entries[1])
                        if not math.isnan(snr_val):
                            hybrid_amp_detail[f"{mol_label}_0-1_db"] = snr_val
                            if math.isnan(worst_val) or snr_val < worst_val:
                                worst_val = snr_val
                                worst_mol = mol_label
                if not math.isnan(worst_val):
                    snr_db_amp = worst_val
                    snr_amp_method = 'summary'
                    snr_amp_worst = worst_mol
            if hybrid_mosk_summary:
                grouped_mosk: Dict[str, Dict[int, Dict[str, float]]] = {}
                for (mol, amp_idx), summary in hybrid_mosk_summary.items():
                    grouped_mosk.setdefault(mol, {})[amp_idx] = summary
                snr_vals: List[float] = []
                for amp_idx in (0, 1):
                    if 'DA' in grouped_mosk and 'SERO' in grouped_mosk:
                        if amp_idx in grouped_mosk['DA'] and amp_idx in grouped_mosk['SERO']:
                            snr_val = _paired_snr_db_summary(
                                grouped_mosk['DA'][amp_idx],
                                grouped_mosk['SERO'][amp_idx],
                            )
                            if not math.isnan(snr_val):
                                mosk_amp_detail[f"amp{amp_idx}_db"] = snr_val
                                snr_vals.append(snr_val)
                                if amp_idx == 0:
                                    snr_db_mosk_amp0 = snr_val
                                else:
                                    snr_db_mosk_amp1 = snr_val
                if snr_vals:
                    snr_db_mosk_amp_worst = min(snr_vals)
                    snr_db_mosk_amp_mean = float(np.mean(snr_vals))
            if math.isnan(snr_db_amp):
                bit0_samples = hybrid_amp_samples.get(0, [])
                bit1_samples = hybrid_amp_samples.get(1, [])
                if bit0_samples and bit1_samples:
                    snr_amp_db_pooled_legacy = _paired_snr_db(bit0_samples, bit1_samples)

            if mode_upper == "CSK":
                if not math.isnan(snr_db_csk_min):
                    snr_db = snr_db_csk_min
            elif mode_upper == "HYBRID":
                candidates = [val for val in (snr_db_mosk, snr_db_amp) if not math.isnan(val)]
                if candidates:
                    snr_db = min(candidates)
            mean_charge_da = float(np.nanmean(charge_da_all)) if charge_da_all else float('nan')
            mean_charge_sero = float(np.nanmean(charge_sero_all)) if charge_sero_all else float('nan')
            mean_current_da = float(np.nanmean(current_da_all)) if current_da_all else float('nan')
            mean_current_sero = float(np.nanmean(current_sero_all)) if current_sero_all else float('nan')
            delta_q_diff = float(mean_charge_da - mean_charge_sero) if (
                np.isfinite(mean_charge_da) and np.isfinite(mean_charge_sero)
            ) else float('nan')
            delta_i_diff_raw = float(mean_current_da - mean_current_sero) if (
                np.isfinite(mean_current_da) and np.isfinite(mean_current_sero)
            ) else float('nan')
    
            # ISI context
            isi_enabled = any(bool(r.get('isi_enabled', False)) for r in results)
            isi_memory_symbols = int(np.nanmedian([float(r.get('isi_memory_symbols', np.nan)) for r in results if r is not None])) if isi_enabled else 0
            symbol_period_s = float(np.nanmedian([float(r.get('symbol_period_s', np.nan)) for r in results]))
            decision_window_s = float(np.nanmedian([float(r.get('decision_window_s', np.nan)) for r in results]))
            isi_overlap_mean = float(np.nanmean([float(r.get('isi_overlap_ratio', 0.0)) for r in results]))
            isi_ratio_mean_vals = np.asarray([float(r.get('isi_ratio_mean', np.nan)) for r in results], dtype=float)
            isi_ratio_median_vals = np.asarray([float(r.get('isi_ratio_median', np.nan)) for r in results], dtype=float)
            med_isi_ratio_mean = float(np.nanmedian(isi_ratio_mean_vals)) if np.isfinite(isi_ratio_mean_vals).any() else float('nan')
            med_isi_ratio_median = float(np.nanmedian(isi_ratio_median_vals)) if np.isfinite(isi_ratio_median_vals).any() else float('nan')
    
            # Pool seed-level noise variances before deriving branch statistics.
            def _to_float(value: Any) -> float:
                if value is None:
                    return float('nan')
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return float('nan')

            def _prefer_measured(record: Dict[str, Any], base_key: str) -> float:
                measured_key = f"{base_key}_measured"
                val_f = _to_float(record.get(measured_key))
                if math.isfinite(val_f):
                    return val_f
                return _to_float(record.get(base_key))

            ns_da = [_prefer_measured(r, 'noise_sigma_da') for r in results]
            ns_sero = [_prefer_measured(r, 'noise_sigma_sero') for r in results]
            ns_diff = [_prefer_measured(r, 'noise_sigma_I_diff') for r in results]
            ns_diff_charge = [_prefer_measured(r, 'noise_sigma_diff_charge') for r in results]
            ns_thermal = [_prefer_measured(r, 'noise_sigma_thermal') for r in results]
            ns_flicker = [_prefer_measured(r, 'noise_sigma_flicker') for r in results]
            ns_drift = [_prefer_measured(r, 'noise_sigma_drift') for r in results]
            ns_single = [_prefer_measured(r, 'noise_sigma_single') for r in results]
            thermal_fracs = [_prefer_measured(r, 'noise_thermal_fraction') for r in results]
            flicker_fracs = [_prefer_measured(r, 'noise_flicker_fraction') for r in results]
            drift_fracs = [_prefer_measured(r, 'noise_drift_fraction') for r in results]
            ns_thermal_single = [_to_float(r.get('noise_sigma_thermal_single_measured')) for r in results]
            ns_flicker_single = [_to_float(r.get('noise_sigma_flicker_single_measured')) for r in results]
            ns_drift_single = [_to_float(r.get('noise_sigma_drift_single_measured')) for r in results]
            ctrl_reduction_vals = [_to_float(r.get('noise_ctrl_reduction_fraction_mean')) for r in results]
            rho_pre_vals = [float(r.get('rho_pre_ctrl', float('nan'))) for r in results]
            rho_post_vals = [float(r.get('rho_post_ctrl', float('nan'))) for r in results]
            rho_signal_used_vals = [float(r.get('rho_signal_ctrl_used', r.get('rho_signal_ctrl', float('nan')))) for r in results]
            rho_signal_measured_vals = [float(r.get('rho_signal_ctrl_measured', float('nan'))) for r in results]
            rho_cc_used_vals = [float(r.get('rho_cc_used', float('nan'))) for r in results]
            rho_cc_measured_vals = [float(r.get('rho_cc_measured', float('nan'))) for r in results]
            rho_noise_vals = [float(r.get('noise_rho_measured', float('nan'))) for r in results]
            sigma_sample_sizes = [_to_float(r.get('noise_sigma_sample_size')) for r in results]
            burst_shapes = [str(r.get('burst_shape', '')) for r in results if r.get('burst_shape') not in (None, '')]
            trelease_vals = [float(r.get('T_release_ms', float('nan'))) for r in results]
            arr_da = np.asarray(ns_da, dtype=float)
            arr_rho_pre = np.asarray(rho_pre_vals, dtype=float)
            arr_rho_post = np.asarray(rho_post_vals, dtype=float)
            arr_rho_signal_used = np.asarray(rho_signal_used_vals, dtype=float)
            arr_rho_signal_measured = np.asarray(rho_signal_measured_vals, dtype=float)
            arr_rho_cc_used = np.asarray(rho_cc_used_vals, dtype=float)
            arr_rho_cc_measured = np.asarray(rho_cc_measured_vals, dtype=float)
            arr_rho_noise = np.asarray(rho_noise_vals, dtype=float)
            arr_sero = np.asarray(ns_sero, dtype=float)
            arr_diff = np.asarray(ns_diff, dtype=float)
            arr_diff_charge = np.asarray(ns_diff_charge, dtype=float)
            arr_thermal = np.asarray(ns_thermal, dtype=float)
            arr_flicker = np.asarray(ns_flicker, dtype=float)
            arr_drift = np.asarray(ns_drift, dtype=float)
            arr_single = np.asarray(ns_single, dtype=float)
            arr_thermal_frac = np.asarray(thermal_fracs, dtype=float)
            arr_flicker_frac = np.asarray(flicker_fracs, dtype=float)
            arr_drift_frac = np.asarray(drift_fracs, dtype=float)
            arr_thermal_single = np.asarray(ns_thermal_single, dtype=float)
            arr_flicker_single = np.asarray(ns_flicker_single, dtype=float)
            arr_drift_single = np.asarray(ns_drift_single, dtype=float)
            arr_ctrl_reduction = np.asarray(ctrl_reduction_vals, dtype=float)
            arr_sigma_samples = np.asarray(sigma_sample_sizes, dtype=float)
            med_sigma_da = float(np.nanmedian(arr_da)) if np.isfinite(arr_da).any() else float('nan')
            med_sigma_sero = float(np.nanmedian(arr_sero)) if np.isfinite(arr_sero).any() else float('nan')
            med_sigma_diff = float(np.nanmedian(arr_diff)) if np.isfinite(arr_diff).any() else float('nan')
            med_sigma_diff_charge = float(np.nanmedian(arr_diff_charge)) if np.isfinite(arr_diff_charge).any() else float('nan')
            med_sigma_single = float(np.nanmedian(arr_single)) if np.isfinite(arr_single).any() else float('nan')
            med_sigma_thermal = float(np.nanmedian(arr_thermal)) if np.isfinite(arr_thermal).any() else float('nan')
            med_sigma_flicker = float(np.nanmedian(arr_flicker)) if np.isfinite(arr_flicker).any() else float('nan')
            med_sigma_drift = float(np.nanmedian(arr_drift)) if np.isfinite(arr_drift).any() else float('nan')
            med_thermal_frac = float(np.nanmedian(arr_thermal_frac)) if np.isfinite(arr_thermal_frac).any() else float('nan')
            med_flicker_frac = float(np.nanmedian(arr_flicker_frac)) if np.isfinite(arr_flicker_frac).any() else float('nan')
            med_drift_frac = float(np.nanmedian(arr_drift_frac)) if np.isfinite(arr_drift_frac).any() else float('nan')
            med_sigma_thermal_single = float(np.nanmedian(arr_thermal_single)) if np.isfinite(arr_thermal_single).any() else float('nan')
            med_sigma_flicker_single = float(np.nanmedian(arr_flicker_single)) if np.isfinite(arr_flicker_single).any() else float('nan')
            med_sigma_drift_single = float(np.nanmedian(arr_drift_single)) if np.isfinite(arr_drift_single).any() else float('nan')
            med_ctrl_reduction = float(np.nanmedian(arr_ctrl_reduction)) if np.isfinite(arr_ctrl_reduction).any() else float('nan')
            med_rho_pre = float(np.nanmedian(arr_rho_pre)) if np.isfinite(arr_rho_pre).any() else float('nan')
            med_rho_post = float(np.nanmedian(arr_rho_post)) if np.isfinite(arr_rho_post).any() else float('nan')
            med_rho_signal_used = float(np.nanmedian(arr_rho_signal_used)) if np.isfinite(arr_rho_signal_used).any() else float('nan')
            med_rho_signal_measured = float(np.nanmedian(arr_rho_signal_measured)) if np.isfinite(arr_rho_signal_measured).any() else float('nan')
            med_rho_cc_used = float(np.nanmedian(arr_rho_cc_used)) if np.isfinite(arr_rho_cc_used).any() else float('nan')
            med_rho_cc_measured = float(np.nanmedian(arr_rho_cc_measured)) if np.isfinite(arr_rho_cc_measured).any() else float('nan')
            med_rho_noise = float(np.nanmedian(arr_rho_noise)) if np.isfinite(arr_rho_noise).any() else float('nan')
            med_sigma_sample_size = float(np.nanmedian(arr_sigma_samples)) if np.isfinite(arr_sigma_samples).any() else float('nan')

            sigma_diff_current_vals: List[float] = []
            for sigma_charge_val, res in zip(ns_diff_charge, results):
                det_win = float(res.get('detection_window_s', decision_window_s))
                if det_win > 0 and math.isfinite(sigma_charge_val):
                    sigma_diff_current_vals.append(float(sigma_charge_val) / det_win)
                else:
                    sigma_diff_current_vals.append(float('nan'))
            arr_diff_current = np.asarray(sigma_diff_current_vals, dtype=float)
            med_sigma_diff_current = float(np.nanmedian(arr_diff_current)) if np.isfinite(arr_diff_current).any() else float('nan')
    
            delta_stat_values: List[float] = []
            for r in results:
                stats_da = np.asarray(r.get('stats_da', []), dtype=float)
                stats_sero = np.asarray(r.get('stats_sero', []), dtype=float)
                if stats_da.size == 0 or stats_sero.size == 0:
                    continue
                mean_da = float(np.nanmean(stats_da))
                mean_sero = float(np.nanmean(stats_sero))
                if not (np.isfinite(mean_da) and np.isfinite(mean_sero)):
                    continue
                delta_val = mean_da - mean_sero
                if np.isfinite(delta_val):
                    delta_stat_values.append(delta_val)
            med_delta_stat = float(np.nanmedian(np.asarray(delta_stat_values, dtype=float))) if delta_stat_values else float('nan')
            delta_Q_diff = float(delta_q_diff) if np.isfinite(delta_q_diff) else float('nan')
            delta_over_sigma_Q = float(delta_Q_diff / med_sigma_diff_charge) if (
                np.isfinite(delta_Q_diff) and np.isfinite(med_sigma_diff_charge) and med_sigma_diff_charge > 0
            ) else float('nan')
            delta_I_diff = float(delta_i_diff_raw) if np.isfinite(delta_i_diff_raw) else float('nan')
            delta_over_sigma_I = float(delta_I_diff / med_sigma_diff_current) if (
                np.isfinite(delta_I_diff) and np.isfinite(med_sigma_diff_current) and med_sigma_diff_current > 0
            ) else float('nan')

            delta_over_sigma_I_abs = abs(delta_over_sigma_I) if np.isfinite(delta_over_sigma_I) else float('nan')
            delta_over_sigma_Q_abs = abs(delta_over_sigma_Q) if np.isfinite(delta_over_sigma_Q) else float('nan')

            delta_over_sigma_mosk = _dprime_from_snr_db(snr_db_mosk)
            delta_over_sigma_amp = _dprime_from_snr_db(snr_db_amp)
            delta_over_sigma_csk_min = _dprime_from_snr_db(snr_db_csk_min)
            delta_over_sigma_min = _dprime_from_snr_db(snr_db)
            delta_over_sigma_mosk_amp0 = _dprime_from_snr_db(snr_db_mosk_amp0)
            delta_over_sigma_mosk_amp1 = _dprime_from_snr_db(snr_db_mosk_amp1)
            delta_over_sigma_mosk_amp_worst = _dprime_from_snr_db(snr_db_mosk_amp_worst)
            delta_over_sigma_mosk_amp_mean = _dprime_from_snr_db(snr_db_mosk_amp_mean)
    
            i_dc_vals = np.asarray([r.get('I_dc_used_A', float('nan')) for r in results], dtype=float)
            v_g_vals = np.asarray([r.get('V_g_bias_V_used', float('nan')) for r in results], dtype=float)
            gm_vals = np.asarray([r.get('gm_S', float('nan')) for r in results], dtype=float)
            c_tot_vals = np.asarray([r.get('C_tot_F', float('nan')) for r in results], dtype=float)
    
            def _finite_median(arr: np.ndarray) -> float:
                finite = arr[np.isfinite(arr)]
                return float(np.median(finite)) if finite.size else float('nan')
    
            med_I_dc = _finite_median(i_dc_vals)
            med_V_g_bias = _finite_median(v_g_vals)
            med_gm = _finite_median(gm_vals)
            med_c_tot = _finite_median(c_tot_vals)
            med_t_release = _finite_median(np.asarray(trelease_vals, dtype=float))
            burst_shape_val = burst_shapes[0] if burst_shapes else ''
    
            mode_name = cfg['pipeline']['modulation']
            mode_upper = mode_name.upper()
            mosk_stat_delta_mean = med_delta_stat if mode_upper in ("MOSK", "HYBRID") else float('nan')
            if mode_upper == "MOSK":
                snr_semantics = "MoSK contrast statistic (sign-aware DA vs SERO)"
            elif mode_upper == "CSK":
                if math.isnan(snr_db_csk_min):
                    snr_semantics = "CSK half-constellation SNR (insufficient boundary samples)"
                else:
                    method_label = snr_csk_method or "adjacent levels"
                    snr_semantics = f"CSK min-boundary SNR ({method_label})"
            elif mode_upper == "HYBRID":
                parts: List[str] = []
                if not math.isnan(snr_db_mosk):
                    parts.append("MoSK")
                if not math.isnan(snr_db_amp):
                    parts.append("amplitude")
                if parts:
                    parts_label = " & ".join(parts)
                    suffix_parts: List[str] = []
                    if snr_amp_method:
                        suffix_parts.append(f"amp={snr_amp_method}")
                    if snr_csk_method and not math.isnan(snr_db_csk_min):
                        suffix_parts.append(f"gate={snr_csk_method}")
                    suffix = f" [{', '.join(suffix_parts)}]" if suffix_parts else ""
                    snr_semantics = f"Hybrid min({parts_label}) SNR{suffix}"
                else:
                    snr_semantics = "Hybrid MoSK SNR (amplitude statistic unavailable)"
            else:
                snr_semantics = "SNR statistic (dual-channel combiner)"

            use_ctrl_effective = bool(thresholds_map.get(v, {}).get('use_control_channel',
                                cfg['pipeline'].get('use_control_channel', True)))
            # Correlation bookkeeping:
            # - rho_pre_ctrl/rho_post_ctrl are DA–SERO correlations pre/post CTRL (used in sigma_diff).
            # - rho_signal_ctrl_* are DA/SERO vs CTRL correlations for common-mode rejection.
            # - rho_cc_used matches the correlation used in the CSK/Hybrid combiner.
            rho_cc_used = med_rho_cc_used
            if not (math.isfinite(rho_cc_used)):
                if use_ctrl_effective:
                    rho_cc_used = med_rho_post
                else:
                    rho_cc_used = med_rho_pre
            if not (math.isfinite(rho_cc_used)):
                rho_cc_used = float(cfg.get('noise', {}).get('rho_between_channels_after_ctrl', float('nan')))
            rho_cc_measured_post = med_rho_cc_measured if math.isfinite(med_rho_cc_measured) else med_rho_noise

            current_distance = float(cfg['pipeline'].get('distance_um', float('nan')))
            current_nm = float(cfg['pipeline'].get('Nm_per_symbol', float('nan')))
            if sweep_param == 'pipeline.distance_um':
                current_distance = float(v)
            if sweep_param == 'pipeline.Nm_per_symbol':
                current_nm = float(v)
            detector_mode = str(cfg['pipeline'].get('detector_mode', 'zscore')).lower()
            for r in results:
                if r.get('detector_mode'):
                    detector_mode = str(r.get('detector_mode')).lower()
                    break

            mosk_stat_units = ''
            if mode_upper in ("MOSK", "HYBRID"):
                if detector_mode == 'raw':
                    mosk_stat_units = 'raw_charge'
                else:
                    mosk_stat_units = 'normalized_sigma_diff'
            delta_over_sigma = mosk_stat_delta_mean if mosk_stat_units == 'normalized_sigma_diff' else float('nan')

            bits_per_symbol = 1.0
            if mode_upper == "CSK":
                bits_per_symbol = math.log2(max(cfg['pipeline'].get('csk_levels', 4), 2))
            elif mode_upper == "HYBRID":
                bits_per_symbol = 2.0
            R_eff_bps = float(bits_per_symbol / symbol_period_s * (1.0 - ser)) if (
                symbol_period_s > 0 and math.isfinite(symbol_period_s) and math.isfinite(ser)
            ) else float('nan')
            csk_debug_row: Dict[str, Any] = {}
            if mode_upper == "CSK":
                csk_levels = int(cfg.get('pipeline', {}).get('csk_levels', 4))
                csk_debug_row = _aggregate_csk_symbol_debug(results, csk_levels)

            row: Dict[str, Any] = {
                sweep_param: v,
                'sweep_config_hash': resume_hashes.get(_value_key(v), ""),
                'sweep_base_config_hash': base_config_hash,
                'ser': ser,
                'R_eff_bps': R_eff_bps,
                'snr_db': snr_db,
                'snr_semantics': snr_semantics,
                'snr_db_csk_min': snr_db_csk_min,
                'snr_csk_method': snr_csk_method,
                'snr_csk_boundary_min': snr_csk_boundary,
                'snr_db_mosk': snr_db_mosk,
                'snr_db_mosk_pooled': snr_db_mosk,
                'snr_db_mosk_amp0': snr_db_mosk_amp0,
                'snr_db_mosk_amp1': snr_db_mosk_amp1,
                'snr_db_mosk_amp_worst': snr_db_mosk_amp_worst,
                'snr_db_mosk_amp_mean': snr_db_mosk_amp_mean,
                'snr_db_amp': snr_db_amp,
                'snr_amp_db_pooled_legacy': snr_amp_db_pooled_legacy,
                'snr_amp_method': snr_amp_method,
                'snr_amp_worst_molecule': snr_amp_worst,
                'csk_level_stats_summary': csk_summary_export,
                'hybrid_amp_stats_summary': hybrid_amp_summary_export,
                'hybrid_mosk_stats_summary': hybrid_mosk_summary_export,
                'hybrid_amp_detail_db': hybrid_amp_detail,
                'hybrid_mosk_detail_db': mosk_amp_detail,
                'num_runs': len(results),
                'symbols_evaluated': int(total_symbols),
                'sequence_length': int(cfg['pipeline']['sequence_length']),
                'isi_enabled': isi_enabled,
                'isi_memory_symbols': isi_memory_symbols,
                'symbol_period_s': symbol_period_s,
                'decision_window_s': decision_window_s,
                'isi_overlap_ratio': isi_overlap_mean,
                'isi_ratio_mean': med_isi_ratio_mean,
                'isi_ratio_median': med_isi_ratio_median,
                'noise_sigma_da': med_sigma_da,
                'noise_sigma_sero': med_sigma_sero,
                'noise_sigma_I_diff': med_sigma_diff,
                'noise_sigma_diff_charge': med_sigma_diff_charge,
                'noise_sigma_single': med_sigma_single,
                'noise_sigma_thermal': med_sigma_thermal,
                'noise_sigma_flicker': med_sigma_flicker,
                'noise_sigma_drift': med_sigma_drift,
                'noise_thermal_fraction': med_thermal_frac,
                'noise_flicker_fraction': med_flicker_frac,
                'noise_drift_fraction': med_drift_frac,
                'noise_sigma_thermal_single_measured': med_sigma_thermal_single,
                'noise_sigma_flicker_single_measured': med_sigma_flicker_single,
                'noise_sigma_drift_single_measured': med_sigma_drift_single,
                'noise_ctrl_reduction_fraction_mean': med_ctrl_reduction,
                'noise_rho_measured': med_rho_noise,
                'noise_sigma_sample_size': med_sigma_sample_size,
                'rho_pre_ctrl': med_rho_pre,
                'rho_post_ctrl': med_rho_post,
                'rho_signal_ctrl_used': med_rho_signal_used,
                'rho_signal_ctrl_measured': med_rho_signal_measured,
                'rho_cc_used': rho_cc_used if math.isfinite(rho_cc_used) else float('nan'),
                'I_dc_used_A': med_I_dc,
                'V_g_bias_V_used': med_V_g_bias,
                'gm_S': med_gm,
                'C_tot_F': med_c_tot,
                'delta_over_sigma': delta_over_sigma,
                'mosk_stat_delta_mean': mosk_stat_delta_mean,
                'mosk_stat_units': mosk_stat_units,
                'delta_over_sigma_mosk': delta_over_sigma_mosk,
                'delta_over_sigma_mosk_amp0': delta_over_sigma_mosk_amp0,
                'delta_over_sigma_mosk_amp1': delta_over_sigma_mosk_amp1,
                'delta_over_sigma_mosk_amp_worst': delta_over_sigma_mosk_amp_worst,
                'delta_over_sigma_mosk_amp_mean': delta_over_sigma_mosk_amp_mean,
                'delta_over_sigma_amp': delta_over_sigma_amp,
                'delta_over_sigma_csk_min': delta_over_sigma_csk_min,
                'delta_over_sigma_min': delta_over_sigma_min,
                'delta_Q_diff': delta_Q_diff,
                'delta_Q_diff_C': delta_Q_diff,
                'sigma_Q_diff': med_sigma_diff_charge,
                'sigma_Q_diff_C': med_sigma_diff_charge,
                'delta_over_sigma_Q': delta_over_sigma_Q,
                'delta_over_sigma_Q_abs': delta_over_sigma_Q_abs,
                'delta_I_diff': delta_I_diff,
                'delta_I_diff_A': delta_I_diff,
                'sigma_I_diff': med_sigma_diff_current,
                'sigma_I_diff_A': med_sigma_diff_current,
                'delta_over_sigma_I': delta_over_sigma_I,
                'delta_over_sigma_I_abs': delta_over_sigma_I_abs,
                'distance_um': current_distance,
                'Nm_per_symbol': current_nm,
                'rho_cc': rho_cc_used if math.isfinite(rho_cc_used) else float('nan'),
                'rho_cc_measured': rho_cc_measured_post if math.isfinite(rho_cc_measured_post) else float('nan'),
                'correlation_mode': corr_mode,
                'use_ctrl': use_ctrl_effective,
                'ctrl_auto_applied': bool(thresholds_map.get(v, {}).get('ctrl_auto_applied', False)),
                'mode': mode_name,
                'detector_mode': detector_mode,
                'ser_ci_low': float(ci_low),
                'ser_ci_high': float(ci_high),
                'burst_shape': burst_shape_val,
                'T_release_ms': med_t_release,
                # Engine options as the seed runs report them.
                'transport_boundary': _uniform_result_value(results, 'transport_boundary', ''),
                'decision_window_anchor': _uniform_result_value(results, 'detection_window_anchor', ''),
                'decision_window_start_s': _uniform_result_value(results, 'detection_window_start_s', float('nan')),
                'warmup_symbols': _uniform_result_value(results, 'warmup_symbols', float('nan')),
            }
            if csk_debug_row:
                row.update(csk_debug_row)
                ser_conf = float(csk_debug_row.get("csk_debug_ser_from_confusion", float("nan")))
                row["csk_debug_ser_gap"] = float(ser - ser_conf) if (
                    math.isfinite(ser) and math.isfinite(ser_conf)
                ) else float("nan")
            freeze_flags = [bool(r.get('calibration_frozen', False)) for r in results]
            baseline_ids = {str(r.get('calibration_baseline_id', '')).strip() for r in results if r.get('calibration_baseline_id')}
            if freeze_snapshot and freeze_snapshot.get('baseline_id'):
                baseline_ids.add(str(freeze_snapshot['baseline_id']))
            row['calibration_frozen'] = bool(freeze_snapshot) or any(freeze_flags)
            row['calibration_baseline_id'] = next(iter(baseline_ids)) if baseline_ids else ''
            if freeze_snapshot:
                row['calibration_baseline_param'] = freeze_snapshot.get('sweep_param', '')
                row['calibration_baseline_value'] = freeze_snapshot.get('baseline_value', float('nan'))
            else:
                row['calibration_baseline_param'] = ''
                row['calibration_baseline_value'] = float('nan')
            # Duplicate Nm column name for plotting compatibility
            if sweep_param == 'pipeline.Nm_per_symbol':
                row['pipeline_Nm_per_symbol'] = v
            # Duplicate guard factor to a simple key for easier plotting
            if sweep_param == 'pipeline.guard_factor':
                row['guard_factor'] = float(v)
    
            if cfg['pipeline']['modulation'] == 'Hybrid':
                mosk_errors = sum(cast(int, r.get('subsymbol_errors', {}).get('mosk', 0)) for r in results)
                csk_errors = sum(cast(int, r.get('subsymbol_errors', {}).get('csk', 0)) for r in results)
                row['mosk_ser'] = mosk_errors / total_symbols
                row['csk_ser'] = csk_errors / total_symbols
    
                if mode_name == 'Hybrid':
                    total_hybrid_errors = mosk_errors + csk_errors
                    
                    # A CSK decision is exposed only after a correct molecule-bit
                    # decision, so its conditional denominator is MoSK-correct symbols.
                    mosk_correct_total = sum(cast(int, r.get('n_mosk_correct', 0)) for r in results)
                    
                    row['conditional_csk_ser'] = csk_errors / mosk_correct_total if mosk_correct_total > 0 else 0.0
                    row['mosk_exposure_frac'] = mosk_correct_total / total_symbols if total_symbols > 0 else 0.0
                    
                    # Retain both the exposure count and normalized rate so later
                    # studies can choose their preferred denominator explicitly.
                    row['mosk_correct_total'] = mosk_correct_total
                    row['csk_exposure_rate'] = mosk_correct_total / total_symbols if total_symbols > 0 else 0.0
                    row['conditional_csk_error_given_exposure'] = csk_errors / mosk_correct_total if mosk_correct_total > 0 else 0.0
                    
                    # Component percentages share the transmitted-symbol denominator.
                    if total_symbols > 0:
                        row['mosk_error_pct'] = (mosk_errors / total_symbols) * 100.0
                        row['csk_error_pct'] = (csk_errors / total_symbols) * 100.0
                        row['hybrid_total_error_pct'] = ((mosk_errors + csk_errors) / total_symbols) * 100.0
                    bits_per_symbol_csk_branch = 1.0
                    if total_symbols > 0:
                        bits_mosk_realized = (total_symbols - mosk_errors) / total_symbols
                        bits_csk_realized = ((mosk_correct_total - csk_errors) / total_symbols) * bits_per_symbol_csk_branch
                    else:
                        bits_mosk_realized = float('nan')
                        bits_csk_realized = float('nan')
                    row['hybrid_bits_per_symbol_mosk'] = bits_mosk_realized
                    row['hybrid_bits_per_symbol_csk'] = bits_csk_realized
                    if math.isnan(bits_mosk_realized) or math.isnan(bits_csk_realized):
                        row['hybrid_bits_per_symbol_total'] = float('nan')
                    else:
                        row['hybrid_bits_per_symbol_total'] = bits_mosk_realized + bits_csk_realized
    
                    # Component counters may overlap, but a large excess over the
                    # end-to-end error count usually signals a bookkeeping defect.
                    if total_symbols > 0:
                        total_reported_errors = sum(cast(int, r['errors']) for r in results)
                        
                        # Ten percent tolerates overlap near sparse-error operating points.
                        if total_hybrid_errors > total_reported_errors * 1.1:  # 10% tolerance
                            print(f"Warning: Component errors ({total_hybrid_errors}) exceed total errors "
                                  f"({total_reported_errors}) by >10% at {sweep_param}={v}")
    
            aggregated_rows.append(row)
            if inline_mode:
                inline_done = min(inline_total_jobs, inline_done)
                print(f"[progress] {sweep_name}: {inline_done}/{inline_total_jobs} seed-jobs done (value={_value_key(v)})")
            
            # Append this value's aggregated row immediately (crash‑safe)
            if persist_csv is not None:
                append_row_atomic(persist_csv, row, list(row.keys()))

        _finish_sweep_skips(
            sweep_name,
            sweep_param,
            skipped_points,
            last_skip_reason,
            rows_written=len(aggregated_rows) + len(completed_values),
            seeds_requested=bool(seeds),
            cancelled=sweep_cancelled or CANCEL.is_set(),
            all_refused_by_budget=budget_refused_points == len(skipped_points),
        )

    finally:
        if job_bar is not None:
            try:
                job_bar.close()
            except Exception:
                pass
        if not pm:
            try:
                local_pm.stop()
            except Exception:
                pass
    if persist_csv is not None:
        flush_staged_rows(persist_csv)
    return pd.DataFrame(aggregated_rows)

# ============= LOD SEARCH =============
def _analytic_lod_bracket(cfg_base: Dict[str, Any], seeds: List[int], target_ser: float = 0.01, nm_ceiling: int = 1000000) -> Tuple[int, int]:
    return lod_service.analytic_lod_bracket(
        sys.modules[__name__], cfg_base, seeds, target_ser=target_ser, nm_ceiling=nm_ceiling
    )

def _validate_and_fix_bracket(cfg_base: Dict[str, Any], nm_min: int, nm_max: int, 
                              nm_ceiling: int, target_ser: float, seeds: List[int], 
                              cache_tag: Optional[str] = None) -> Tuple[int, int, Optional[str]]:
    return lod_service.validate_and_fix_bracket(
        sys.modules[__name__],
        cfg_base,
        nm_min,
        nm_max,
        nm_ceiling,
        target_ser,
        seeds,
        cache_tag=cache_tag,
    )


def _default_bracket_from_guess(guess_nm: float,
                                distance_um: float,
                                nm_min: int,
                                nm_max: int) -> Tuple[int, int]:
    return lod_service.default_bracket_from_guess(guess_nm, distance_um, nm_min, nm_max)


def _predict_lod_from_history(distance_um: float,
                              history_points: Sequence[Dict[str, Any]],
                              target_ser: float,
                              nm_min: int,
                              nm_max: int) -> Tuple[Optional[float], Optional[Tuple[int, int]]]:
    return lod_service.predict_lod_from_history(distance_um, history_points, target_ser, nm_min, nm_max)


def _extend_history_with_lod_rows(history: List[Dict[str, Any]],
                                  df: Optional[pd.DataFrame],
                                  target_ser: float = 0.01) -> None:
    lod_service.extend_history_with_lod_rows(history, df, target_ser=target_ser)


def _normalize_lod_trace_entries(distance_um: float,
                                 entries: Sequence[Dict[str, Any]],
                                 default_target: float = 0.01) -> List[Dict[str, Any]]:
    return lod_service.normalize_lod_trace_entries(distance_um, entries, default_target=default_target)


def _lod_history_cache_path(mode: str, use_ctrl: bool, suffix: str = "") -> Path:
    return lod_service.lod_history_cache_path(project_root, mode, use_ctrl, suffix)


def _load_lod_history_cache(mode: str, use_ctrl: bool, suffix: str = "") -> List[Dict[str, Any]]:
    return lod_service.load_lod_history_cache(project_root, mode, use_ctrl, suffix)


def _append_lod_history_cache(mode: str,
                              use_ctrl: bool,
                              suffix: str,
                              entries: Sequence[Dict[str, Any]]) -> None:
    lod_service.append_lod_history_cache(project_root, mode, use_ctrl, suffix, entries, json_safe_fn=_json_safe)
def find_lod_for_ser(cfg_base: Dict[str, Any], seeds: List[int],
                     target_ser: float = 0.01,
                     debug_calibration: bool = False,
                     progress_cb: Optional[Any] = None,
                     resume: bool = False,
                     cache_tag: Optional[str] = None,
                     use_seed_cache: bool = True) -> Tuple[Union[int, float], float, int, Dict[str, Any]]:
    return lod_search_service.find_lod_for_ser(
        sys.modules[__name__],
        cfg_base,
        seeds,
        target_ser=target_ser,
        debug_calibration=debug_calibration,
        progress_cb=progress_cb,
        resume=resume,
        cache_tag=cache_tag,
        use_seed_cache=use_seed_cache,
    )

def _validate_lod_point_with_full_seeds(cfg_base: Dict[str, Any],
                                        lod_nm: int,
                                        full_seeds: List[int],
                                        frozen_distance_payload: Optional[Dict[str, Any]] = None) -> Tuple[float, float, float, float]:
    return lod_search_service.validate_lod_point_with_full_seeds(
        sys.modules[__name__],
        cfg_base,
        lod_nm,
        full_seeds,
        frozen_distance_payload=frozen_distance_payload,
    )

def process_distance_for_lod(dist_um: float, cfg_base: Dict[str, Any],
                             seeds: List[int], target_ser: float = 0.01,
                             debug_calibration: bool = False,
                             progress_cb: Optional[Any] = None,
                             resume: bool = False, args: Optional[Any] = None,
                             warm_lod_guess: Optional[int] = None,
                             warm_bracket: Optional[Tuple[int, int]] = None,
                             force_analytic_bracket: Optional[bool] = None) -> Dict[str, Any]:
    return lod_search_service.process_distance_for_lod(
        sys.modules[__name__],
        dist_um,
        cfg_base,
        seeds,
        target_ser=target_ser,
        debug_calibration=debug_calibration,
        progress_cb=progress_cb,
        resume=resume,
        args=args,
        warm_lod_guess=warm_lod_guess,
        warm_bracket=warm_bracket,
        force_analytic_bracket=force_analytic_bracket,
    )

# ============= MAIN PLOTTING HELPERS (unchanged visuals) =============
def plot_ser_vs_nm(results_dict: Dict[str, pd.DataFrame], save_path: Path):
    plt.figure(figsize=(10, 6))
    colors = {'MoSK': 'blue', 'CSK': 'green', 'Hybrid': 'red'}
    markers = {'MoSK': 'o', 'CSK': 's', 'Hybrid': '^'}
    for mode, df in results_dict.items():
        nm_col = 'pipeline_Nm_per_symbol' if 'pipeline_Nm_per_symbol' in df.columns else (
            'pipeline.Nm_per_symbol' if 'pipeline.Nm_per_symbol' in df.columns else None
        )
        if nm_col and 'ser' in df.columns:
            ser_vals = pd.to_numeric(df['ser'], errors='coerce')
            if 'symbols_evaluated' in df.columns:
                counts = pd.to_numeric(df['symbols_evaluated'], errors='coerce')
            elif 'sequence_length' in df.columns and 'num_runs' in df.columns:
                counts = pd.to_numeric(df['sequence_length'], errors='coerce') * pd.to_numeric(df['num_runs'], errors='coerce')
            else:
                counts = pd.Series(np.nan, index=df.index, dtype=float)
            floor = 0.5 / counts
            valid = np.isfinite(floor) & (floor > 0)
            floor = floor.where(valid, other=1e-6)
            ser_plot = np.maximum(ser_vals, floor)
            plt.loglog(df[nm_col], ser_plot,
                       color=colors.get(mode, 'black'),
                       marker=markers.get(mode, 'o'),
                       markersize=8, label=mode, linewidth=2)
    plt.xlabel('Number of Molecules per Symbol (Nm)')
    plt.ylabel('Symbol Error Rate (SER)')
    plt.title('SER vs. Nm for All Modulation Schemes')
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.legend()
    plt.ylim(1e-4, 1)
    plt.xlim(1e2, 5e5)
    plt.axhline(y=0.01, color='k', linestyle=':', alpha=0.5, label='Target SER = 1%')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_lod_vs_distance(results_dict: Dict[str, pd.DataFrame], save_path: Path):
    plt.figure(figsize=(10, 6))
    colors = {'MoSK': 'blue', 'CSK': 'green', 'Hybrid': 'red'}
    markers = {'MoSK': 'o', 'CSK': 's', 'Hybrid': '^'}
    for mode, df in results_dict.items():
        if 'distance_um' in df.columns and 'lod_nm' in df.columns:
            df_valid = df.dropna(subset=['lod_nm'])
            plt.semilogy(df_valid['distance_um'], df_valid['lod_nm'],
                         color=colors.get(mode, 'black'),
                         marker=markers.get(mode, 'o'),
                         markersize=8, label=mode, linewidth=2)
    plt.xlabel('Distance (μm)')
    plt.ylabel('Limit of Detection (molecules)')
    plt.title('LoD vs. Distance')
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def _canonical_nt_key(cfg: Dict[str, Any], name: str) -> Optional[str]:
    """
    Find canonical neurotransmitter key supporting common aliases.
    
    Args:
        cfg: Configuration dict containing neurotransmitters
        name: NT name or alias (case-insensitive)
    
    Returns:
        Canonical key if found, None otherwise
        
    Examples:
        'da' -> 'DA', 'acetylcholine' -> 'ACh', 'DA' -> 'DA'
    """
    nts = cfg.get('neurotransmitters', {})
    
    # Prefer an exact canonical neurotransmitter key.
    for k in nts.keys():
        if k.lower() == name.lower():
            return k
    
    # Fall back to documented aliases for historical configurations.
    aliases = {
        'ach': 'ACh', 'acetylcholine': 'ACh',
        'da': 'DA', 'dopamine': 'DA', 'datamate': 'DA',
        'sero': 'SERO', 'serotonin': 'SERO',
        'norepinephrine': 'NE', 'ne': 'NE'
    }
    
    canonical = aliases.get(name.lower())
    return canonical if canonical and canonical in nts else None

def _apply_nt_pair(cfg: Dict[str, Any], first: str, second: str) -> Dict[str, Any]:
    """Swap underlying molecule dicts into DA/SERO slots so the tri-channel interface stays stable."""
    cfg_new = deepcopy(cfg)
    nts = cfg.get('neurotransmitters', {})
    k1 = _canonical_nt_key(cfg, first)
    k2 = _canonical_nt_key(cfg, second)
    if k1 is None or k2 is None:
        nts = cfg.get('neurotransmitters', {})
        available = list(nts.keys())
        aliases = ['ach', 'acetylcholine', 'da', 'dopamine', 'da', 'datamate', 'sero', 'serotonin', 'sero', 'norepinephrine', 'ne']
        raise ValueError(f"Unknown neurotransmitter key(s): {first}, {second}. "
                        f"Available: {available}. "
                        f"Supported aliases: {aliases}")

    cfg_new['neurotransmitters']['DA'] = dict(nts[k1])   # first
    cfg_new['neurotransmitters']['SERO'] = dict(nts[k2])  # second
    if cfg_new['pipeline'].get('modulation') == 'CSK':
        cfg_new['pipeline']['csk_target_channel'] = 'DA'  # measure 'first'
    return cfg_new

def run_csk_nt_pair_sweeps(args, cfg_base: Dict[str, Any], seeds: List[int], nm_values: List[Union[float, int]]) -> None:
    pairs_arg = (args.nt_pairs or "").strip()
    if not pairs_arg:
        return
    data_dir = project_root / "results" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pairs = [p.strip() for p in pairs_arg.split(",") if p.strip()]
    print(f"\n🔁 NT-pair sweeps ({len(pairs)}): {pairs}")
    for pair in pairs:
        if "-" not in pair:
            print(f"  • Skipping malformed pair '{pair}' (expected FIRST-SECOND)")
            continue
        first, second = [s.strip() for s in pair.split("-", 1)]
        try:
            cfg_pair = _apply_nt_pair(cfg_base, first, second)
        except ValueError as e:
            print(f"  • {e}; skipping")
            continue
        # Calibrate for this pair (short, cached), on IDs that no evaluation seed uses.
        cal_seeds = calibration_service.calibration_seeds_for_evaluation(seeds, 10)
        thresholds = calibrate_thresholds_cached(cfg_pair, cal_seeds, args.recalibrate)
        _apply_thresholds_into_cfg(cfg_pair, thresholds)
        out_csv = data_dir / f"ser_vs_nm_csk_{first.lower()}_{second.lower()}.csv"
        print(f"  • Running SER vs Nm for pair {first}-{second} → {out_csv.name}")
        
        # Pair-specific tags prevent detector thresholds crossing NT chemistries.
        pair_tag = f"pair_{first.lower()}_{second.lower()}"
        print(f"    Cache tag: {pair_tag}")
        
        df_pair = run_sweep(
            cfg_pair, seeds,
            'pipeline.Nm_per_symbol',
            nm_values,
            f"SER vs Nm (CSK {first}-{second})",
            progress_mode=args.progress,
            persist_csv=out_csv,
            resume=args.resume,
            debug_calibration=args.debug_calibration,
            cache_tag=pair_tag,
        )
        # De-dupe on resume
        if out_csv.exists() and not df_pair.empty:
            prev = _filter_transport_model_dataframe(pd.read_csv(out_csv))
            nm_key = 'pipeline_Nm_per_symbol' if 'pipeline_Nm_per_symbol' in prev.columns else 'pipeline.Nm_per_symbol'
            # Include use_ctrl in deduplication when both states are present
            combined = pd.concat([prev, df_pair], ignore_index=True)
            subset = [nm_key] + (['use_ctrl'] if 'use_ctrl' in combined.columns else [])
            combined = combined.drop_duplicates(subset=subset, keep='last')
            _atomic_write_csv(out_csv, combined)

            # --- Apply SER auto-refine to this NT-pair if enabled ---
        if args.ser_refine:
            try:
                # Read the final CSV back for this pair to get the most recent results
                df_pair_final = _filter_transport_model_dataframe(pd.read_csv(out_csv)) if out_csv.exists() else df_pair

                # Find refine candidates for this pair around the target SER
                refine_candidates = _auto_refine_nm_points_from_df(
                    df_pair_final,
                    target=float(args.ser_target),
                    extra_points=int(args.ser_refine_points)
                )

                # Filter out any Nm that are already present for this CTRL state
                if refine_candidates:
                    desired_ctrl = bool(cfg_pair['pipeline'].get('use_control_channel', True))
                    done_pair = load_completed_values(out_csv, 'pipeline_Nm_per_symbol', desired_ctrl)
                    refine_candidates = [n for n in refine_candidates if canonical_value_key(n) not in done_pair]

                if refine_candidates:
                    print(f"    🔎 SER auto-refine for {first}-{second} around {args.ser_target:.2%}: {refine_candidates}")

                    # Run the refine points for this specific NT pair
                    df_refined_pair = run_sweep(
                        cfg_pair, seeds,
                        'pipeline.Nm_per_symbol',
                        [float(n) for n in refine_candidates],
                        f"SER refine near {args.ser_target:.2%} (CSK {first}-{second})",
                        progress_mode=args.progress,
                        persist_csv=out_csv,
                        resume=args.resume,
                        debug_calibration=args.debug_calibration,
                        cache_tag=f"{pair_tag}_refine"  # Separate cache tag for refine
                    )

                    # Re-de-dupe the CSV again
                    if out_csv.exists():
                        existing_pair = _filter_transport_model_dataframe(pd.read_csv(out_csv))
                        nm_key = 'pipeline_Nm_per_symbol' if 'pipeline_Nm_per_symbol' in existing_pair.columns else 'pipeline.Nm_per_symbol'
                        combined_pair = existing_pair if df_refined_pair.empty else pd.concat([existing_pair, df_refined_pair], ignore_index=True)
                        if 'use_ctrl' in combined_pair.columns:
                            combined_pair = combined_pair.drop_duplicates(subset=[nm_key, 'use_ctrl'], keep='last').sort_values([nm_key, 'use_ctrl'])
                        else:
                            combined_pair = combined_pair.drop_duplicates(subset=[nm_key], keep='last').sort_values([nm_key])
                        _atomic_write_csv(out_csv, combined_pair)
                        print(f"    ✅ SER auto-refine for {first}-{second} completed; CSV updated")
                else:
                    print(f"    ℹ️  SER auto-refine for {first}-{second}: no bracket found or all refine Nm already present.")
            except Exception as e:
                print(f"    ⚠️  SER auto-refine for {first}-{second} failed: {e}")

    print("✓ NT-pair sweeps complete; comparative figure will be generated by generate_comparative_plots.py")

def _json_safe(obj):
    """Convert NumPy types to JSON-serializable types."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj

def _round_robin_partitions(values: Sequence[Union[float, int]], shard_count: int) -> List[List[Union[float, int]]]:
    if shard_count <= 1:
        return [list(values)] if values else []
    buckets: List[List[Union[float, int]]] = [[] for _ in range(max(1, shard_count))]
    for idx, value in enumerate(values):
        buckets[idx % len(buckets)].append(value)
    return [bucket for bucket in buckets if bucket]


def _device_value_shard_count(value_count: int, seed_count: int, pool_workers: int) -> int:
    """
    Size stage-3 shards so each shard can expose seed-level parallelism while
    the combined shards keep the global worker pool busy.
    """
    if value_count <= 1 or seed_count <= 0 or pool_workers <= 1:
        return 1
    target = int(math.ceil(float(pool_workers) / float(max(seed_count, 1))))
    target = max(1, target)
    return min(value_count, pool_workers, target)


def _run_device_param_sweep_parallel(
    cfg_template: Dict[str, Any],
    device_seeds: Sequence[int],
    sweep_param: str,
    sweep_values: Sequence[Union[float, int]],
    sweep_name: str,
    cache_tag: str,
    args: argparse.Namespace,
) -> pd.DataFrame:
    return device_service.run_device_param_sweep_parallel(
        sys.modules[__name__], cfg_template, device_seeds, sweep_param, sweep_values, sweep_name, cache_tag, args
    )

def _run_device_fom_sweeps(
    cfg_base: Dict[str, Any],
    seeds: List[int],
    mode: str,
    data_dir: Path,
    suffix: str,
    df_lod: Optional[pd.DataFrame],
    resume: bool,
    args: argparse.Namespace,
    pm: Optional[ProgressManager] = None,
    mode_key: Optional[Any] = None,
    device_key: Optional[Any] = None,
    device_bar: Optional[Any] = None,
) -> None:
    return device_service.run_device_fom_sweeps(
        sys.modules[__name__], cfg_base, seeds, mode, data_dir, suffix, df_lod, resume, args, pm=pm, mode_key=mode_key, device_key=device_key, device_bar=device_bar
    )

def _run_guard_frontier(
    cfg_base: Dict[str, Any],
    seeds: List[int],
    mode: str,
    data_dir: Path,
    suffix: str,
    df_lod: Optional[pd.DataFrame],
    distances: List[float],
    guard_values: List[float],
    args: argparse.Namespace,
    pm: Optional[ProgressManager] = None,
    mode_key: Optional[Any] = None,
) -> None:
    return guard_service.run_guard_frontier(
        sys.modules[__name__], cfg_base, seeds, mode, data_dir, suffix, df_lod, distances, guard_values, args, pm=pm, mode_key=mode_key
    )

def _write_hybrid_isi_distance_grid(
    cfg_base: Dict[str, Any],
    distances_um: List[float],
    guard_grid: List[float],
    out_csv: Path,
    seeds: List[int],
    pm: Optional[ProgressManager] = None,
    parent_key: Optional[Any] = None,
    ablation_parallel: bool = False,
    resume: bool = False,
) -> None:
    return guard_service.write_hybrid_isi_distance_grid(
        sys.modules[__name__], cfg_base, distances_um, guard_grid, out_csv, seeds, pm=pm, parent_key=parent_key, ablation_parallel=ablation_parallel, resume=resume
    )

# ============= MAIN =============
def run_one_mode(args: argparse.Namespace, mode: str) -> None:
    # Avoid double‑installing tee logging (it is already set in main())
    if not args.no_log:
        if tee_logging_active():
            print("[log] File logging already active; skipping tee re-install")
        else:
            setup_tee_logging(
                Path(args.logdir),
                prefix="run_final_analysis",
                fsync=args.fsync_logs,
                transcript_dir=Path(args.transcript_dir) if getattr(args, "transcript_dir", None) else None,
                enable_transcript=not getattr(args, "no_transcript", False),
                transcript_role="run_final_analysis",
                transcript_metadata={
                    "mode": mode,
                    "progress": getattr(args, "progress", None),
                    "stages": sorted(getattr(args, "_run_stage_set", set(_RUN_FINAL_STAGE_IDS)) or set()),
                    "use_ctrl": bool(getattr(args, "use_ctrl", False)),
                },
            )
    else:
        print("[log] File logging disabled by --no-log")
    cfg = load_processed_config(preprocess_config_full, getattr(args, "config", None))
    
    # Resolve CLI overrides before deriving grids or cache identities.
    cfg = apply_cli_overrides(cfg, args)

    runtime_enable_isi = bool(cfg.get('pipeline', {}).get('enable_isi', False))
    if getattr(args, 'enable_isi', False):
        runtime_enable_isi = True
    elif getattr(args, 'disable_isi', False):
        runtime_enable_isi = False

    # Repeat the launch checks on the configuration as the stages will run it, so
    # that a command-line value cannot bypass a check the configuration file passed.
    cfg_launch = deepcopy(cfg)
    cfg_launch['pipeline']['sequence_length'] = args.sequence_length
    cfg_launch['pipeline']['modulation'] = mode
    cfg_launch['pipeline']['enable_isi'] = runtime_enable_isi
    validate_launch_config_schema(cfg_launch, source="configuration after command-line overrides")

    baseline_detection = {
        'decision_window_policy': cfg.get('detection', {}).get('decision_window_policy'),
        'decision_window_fraction': cfg.get('detection', {}).get('decision_window_fraction'),
        'decision_window_anchor': cfg.get('detection', {}).get('decision_window_anchor'),
    }
    
    # Adaptive CTRL configuration
    cfg['_ctrl_auto'] = args.ctrl_auto
    cfg['_ctrl_auto_rho_min_abs'] = args.ctrl_rho_min_abs
    cfg['_ctrl_auto_min_gain_db'] = args.ctrl_snr_min_gain_db

    # Correlation policy (legacy vs measured)
    _apply_correlation_policy(cfg, args.correlation_mode)
    
    # Apply CTRL ablation control.
    profile = _resolve_channel_profile(cfg, args)
    _validate_channel_profile_mode_compatibility(profile, mode)
    use_ctrl = _resolve_use_control_channel(cfg, args, profile)
    # Build session metadata for GUI context
    session_meta = {
        "modes": [mode],
        "progress": args.progress,
        "resume": bool(args.resume),
        "with_ctrl": bool(use_ctrl),
        "isi": runtime_enable_isi,
        "stage_ids": sorted(getattr(args, "_run_stage_set", set(_RUN_FINAL_STAGE_IDS)) or set()),
        "max_workers": args.max_workers,
        "parallel_modes": args.parallel_modes,
        "shared_pool": bool(getattr(args, "shared_pool", False)),
        "share_ablation_workers": bool(getattr(args, "share_ablation_workers", False)),
        "ablation_total_worker_budget": bool(getattr(args, "ablation_total_worker_budget", False)),
        "flags": [f"--num-seeds={args.num_seeds}", f"--sequence-length={args.sequence_length}"] +
                ([f"--max-workers={args.max_workers}"] if args.max_workers is not None else []) +
                ([f"--parallel-modes={args.parallel_modes}"] if getattr(args, "parallel_modes", 1) and args.parallel_modes > 1 else []) +
                (["--shared-pool"] if getattr(args, "shared_pool", False) else []) +
                (["--share-ablation-workers"] if getattr(args, "share_ablation_workers", False) else []) +
                (["--ablation-total-worker-budget"] if getattr(args, "ablation_total_worker_budget", False) else []) +
                ([f"--nt-pairs={args.nt_pairs}"] if args.nt_pairs else []) +
                (["--recalibrate"] if args.recalibrate else [])
    }

    stage_set = getattr(args, "_run_stage_set", set(_RUN_FINAL_STAGE_IDS)) or set()
    run_stage_ser = 1 in stage_set
    run_stage_lod = 2 in stage_set
    run_stage_hds = 12 in stage_set
    run_stage_device = 3 in stage_set
    run_stage_guard = 4 in stage_set
    if not stage_set:
        print("⚠️  No stages selected for this mode; skipping.")
        return
    
    _install_signal_handlers()
    
    # Determine worker count
    maxw = args.max_workers
    if maxw is None:
        if args.extreme_mode:
            m = "extreme"
        elif args.beast_mode:
            m = "beast"
        else:
            m = "optimal"
        maxw = get_optimal_workers(m)
        print(f"🔥 Using {m.upper()} mode: {maxw} workers")

    print(f"\n{'='*60}\n🚀 ANALYSIS - {mode} Mode (ISI {'ON' if runtime_enable_isi else 'OFF'})\n{'='*60}")
    print(f"CPU: {CPU_COUNT} threads ({PHYSICAL_CORES} cores)")
    print(f"Workers: {maxw}")
    print(f"Seeds: {args.num_seeds}")
    print(f"Sequence length: {args.sequence_length}")
    print(f"Progress UI: {args.progress}")
    csk_level_scheme = _resolve_csk_level_scheme(cfg, args)
    if mode == "CSK":
        print(f"CSK Level Scheme: {csk_level_scheme}")

    check_memory_usage()
    global_pool.get_pool(max_workers=maxw)

    results_dir = project_root / "results"
    figures_dir = results_dir / "figures"
    data_dir = results_dir / "data"
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.variant}" if getattr(args, 'variant', '') else ''
    lod_results_path = data_dir / f"lod_vs_distance_{mode.lower()}{suffix}.csv"

    cfg['pipeline']['enable_isi'] = runtime_enable_isi
    cfg['pipeline']['modulation'] = mode
    cfg['pipeline']['sequence_length'] = args.sequence_length
    mode_label = _canonical_mode_name(mode)
    distance_overrides = getattr(args, 'distances_by_mode', {})
    lod_distance_grid = resolve_mode_distance_grid(mode, cfg, distance_overrides)
    if not lod_distance_grid:
        lod_distance_grid = list(DEFAULT_MODE_DISTANCES.get(mode_label, DEFAULT_MODE_DISTANCES['MoSK']))
    else:
        lod_distance_grid = list(lod_distance_grid)
    cfg['pipeline']['distances_um'] = list(lod_distance_grid)
    lod_cfg = cfg.setdefault('lod_distances_um', {})
    if isinstance(lod_cfg, dict):
        # Stage 4 may intentionally use its configured guard-frontier grid even
        # when a CLI override narrows the Stage 2 LoD sweep.
        defaults = cfg.setdefault('_lod_distances_default', {})
        if mode_label not in defaults:
            original = lod_cfg.get(mode_label)
            if original:
                defaults[mode_label] = list(original)
            else:
                defaults[mode_label] = list(DEFAULT_MODE_DISTANCES.get(mode_label, DEFAULT_MODE_DISTANCES['MoSK']))
        lod_cfg[mode_label] = list(lod_distance_grid)
    override_label: Optional[str] = None
    if distance_overrides:
        if mode_label in distance_overrides:
            override_label = mode_label
        elif 'ALL' in distance_overrides:
            override_label = 'ALL'
    if override_label:
        print(f"?? Using CLI distance grid for {mode} (source={override_label}): {lod_distance_grid}")
    else:
        print(f"?? Using distance grid for {mode}: {lod_distance_grid}")

    profile = _resolve_channel_profile(cfg, args)
    _validate_channel_profile_mode_compatibility(profile, mode)
    if profile == 'single':
        cfg['pipeline']['csk_dual_channel'] = False
    elif profile == 'dual':
        cfg['pipeline']['csk_dual_channel'] = cfg['pipeline'].get('csk_dual_channel', True)
    use_ctrl = _resolve_use_control_channel(cfg, args, profile)
    print(f"CTRL subtraction: {'ON' if cfg['pipeline']['use_control_channel'] else 'OFF'}")
    cfg['verbose'] = args.verbose
    # Store adaptive-confidence settings in cfg because worker processes receive
    # the serialized configuration, not the parent argument namespace.
    cfg['_stage13_target_ci'] = float(args.target_ci)
    cfg['_stage13_min_ci_seeds'] = int(args.min_ci_seeds)
    cfg['_stage13_lod_delta'] = float(args.lod_screen_delta)
    cfg['_watchdog_secs'] = int(args.watchdog_secs)
    cfg['_nonlod_watchdog_secs'] = int(args.nonlod_watchdog_secs)
    cfg['_seed_timeout_retry_budget'] = int(args.seed_timeout_retries)
    cfg['_seed_restart_limit'] = int(args.seed_timeout_restarts)
    cfg['_guard_max_ts_explicit'] = bool(getattr(args, 'guard_max_ts_explicit', False))
    if cfg['_guard_max_ts_explicit']:
        cfg['_guard_max_ts'] = float(args.guard_max_ts)
    guard_cap_cfg = (cfg.get('analysis', {}) or {}).get('guard_samples_cap', DEFAULT_GUARD_SAMPLES_CAP)
    try:
        guard_cap_val = float(guard_cap_cfg)
    except (TypeError, ValueError):
        guard_cap_val = float(DEFAULT_GUARD_SAMPLES_CAP)
    cfg['_guard_total_samples_cap'] = guard_cap_val
    cfg['_analytic_lod_bracket'] = getattr(args, 'analytic_lod_bracket', False)
    # Apply CLI optimization parameters to config
    cfg['_cal_eps_rel'] = args.cal_eps_rel
    cfg['_cal_patience'] = args.cal_patience  
    cfg['_cal_min_seeds'] = args.cal_min_seeds
    cfg['_cal_min_samples_per_class'] = args.cal_min_samples
    cfg['_min_decision_points'] = args.min_decision_points
    
    # Validation length is part of the LoD confidence policy.
    if getattr(args, 'lod_validate_seq_len', None) is not None:
        cfg['_lod_validate_seq_len'] = int(args.lod_validate_seq_len)
    # make LoD skip/limit flags visible to workers via cfg
    if getattr(args, "max_lod_validation_seeds", None) is not None:
        cfg["max_lod_validation_seeds"] = int(args.max_lod_validation_seeds)
    if getattr(args, "max_symbol_duration_s", None) is not None:
        cfg["max_symbol_duration_s"] = float(args.max_symbol_duration_s)
    if getattr(args, "max_ts_for_lod", None) is not None:
        cfg["max_ts_for_lod"] = float(args.max_ts_for_lod)
    # Map explicit --allow-ts-exceed/--no-allow-ts-exceed to config for consistency.
    if getattr(args, "allow_ts_exceed", None) is not None:
        cfg.setdefault("analysis", {})["allow_ts_exceed"] = bool(args.allow_ts_exceed)

    if mode.startswith("CSK"):
        cfg['pipeline']['csk_levels'] = 4
        cfg['pipeline'].setdefault('csk_target_channel', 'DA')
        csk_level_scheme = _resolve_csk_level_scheme(cfg, args)
        profile = cfg['pipeline'].get('channel_profile', 'tri')
        if profile == 'single':
            cfg['pipeline']['csk_dual_channel'] = False
            cfg['pipeline']['csk_target_channel'] = cfg['pipeline'].get('csk_target_channel', 'DA')
        elif profile == 'dual':
            cfg['pipeline']['csk_dual_channel'] = cfg['pipeline'].get('csk_dual_channel', True)
        print(f"CSK Configuration: {cfg['pipeline']['csk_levels']} levels, "
              f"{cfg['pipeline']['csk_target_channel']} channel, "
              f"{csk_level_scheme} scheme")

    if int(getattr(args, "seed_base", 2026)) < 0:
        raise ValueError("--seed-base must be a non-negative integer.")
    ss = np.random.SeedSequence(int(getattr(args, "seed_base", 2026)))
    seeds = [int(s) for s in ss.generate_state(args.num_seeds)]

    global_pool.get_pool(maxw)
    start_time = time.time()

    print(f"\n{'='*60}\nRunning Performance Sweeps\n{'='*60}")

    # Shared GUI for this mode
    pm = ProgressManager(args.progress, gui_session_meta=session_meta)
    pm.set_status(mode=mode, sweep="SER vs Nm")

    # Pre-compute job counts for consistent totals
    canonical_mode = _canonical_mode_name(mode)
    overrides: Dict[str, List[int]] = getattr(args, 'cli_nm_overrides', {})
    if canonical_mode in overrides:
        raw_nm_values = overrides[canonical_mode]
        print(f"CLI Nm grid for {canonical_mode}: {raw_nm_values}")
    elif "__global__" in overrides:
        raw_nm_values = overrides["__global__"]
        print(f"CLI Nm grid override (global): {raw_nm_values}")
    else:
        cfg_nm = _get_cfg_nm_grid(cfg.get('Nm_range'), canonical_mode)
        if cfg_nm is not None:
            raw_nm_values = cfg_nm
            print(f"CFG Nm_range[{canonical_mode}]: {raw_nm_values}")
        else:
            raw_nm_values = DEFAULT_NM_RANGES.get(canonical_mode, DEFAULT_NM_RANGES['MoSK'])
            print(f"CFG default Nm_range[{canonical_mode}]: {raw_nm_values}")
    nm_values: List[Union[float, int]] = [cast(Union[float, int], int(v)) for v in raw_nm_values]

    guard_values = [-0.75, -0.5, -0.33, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    ser_jobs = (len(nm_values) * args.num_seeds) if run_stage_ser else 0
    lod_seed_cap = 10
    # Workload planning uses a bounded estimate; the adaptive search may stop earlier.
    lod_jobs = (len(lod_distance_grid) * (lod_seed_cap * 8 + lod_seed_cap + 5)) if run_stage_lod else 0
    hds_jobs = 0
    if run_stage_hds:
        hds_jobs = len(lod_distance_grid) if canonical_mode == "Hybrid" and lod_distance_grid else 1

    distance_policy = getattr(args, "distance_sweep", "always")
    distances_available = bool(lod_distance_grid)
    do_distance_metrics = False
    if run_stage_lod:
        if distance_policy == "always":
            do_distance_metrics = distances_available
        elif distance_policy == "auto":
            do_distance_metrics = distances_available
        else:  # "never"
            do_distance_metrics = False
    dist_jobs = (len(lod_distance_grid) * args.num_seeds) if (do_distance_metrics and run_stage_lod) else 0

    do_isi = False
    if args.isi_sweep == "always":
        do_isi = True  # Force Stage 3 even when baseline ISI is disabled
    elif args.isi_sweep == "auto":
        do_isi = bool(cfg['pipeline'].get('enable_isi', False))
    else:
        do_isi = False
    if not run_stage_guard:
        do_isi = False
    isi_jobs = (len(guard_values) * args.num_seeds) if (do_isi and run_stage_guard) else 0

    # Device FoM progress estimate (stage 3)
    device_seed_cap = min(args.num_seeds, 6)
    device_sweep_values = 10 + 10  # gm grid + C_tot grid
    device_jobs = (device_seed_cap * device_sweep_values) if run_stage_device else 0

    manual_total = 0
    if run_stage_ser:
        manual_total += 1
    if run_stage_lod:
        manual_total += 1
    if run_stage_lod and do_distance_metrics:
        manual_total += 1
    if run_stage_hds:
        manual_total += 1
    if run_stage_device:
        manual_total += 1
    if run_stage_guard and do_isi:
        manual_total += 1

    # Hierarchy
    # Create overall progress bar first
    overall_key = ("overall", mode)
    # Create hierarchy only for GUI backend (avoids duplicate bars in rich/tqdm)
    hierarchy_supported = (args.progress == "gui" or progress_events_enabled())
    
    # Initialize variables to prevent unbound issues
    overall_manual = None
    mode_bar = None
    overall = None
    df_distance_metrics = pd.DataFrame()
    
    # Initialize variables with proper types
    mode_key: Optional[Tuple[str, str]] = None
    ser_key: Optional[Tuple[str, str, str]] = None
    lod_key: Optional[Tuple[str, str, str]] = None
    dist_key: Optional[Tuple[str, str, str]] = None
    hds_key: Optional[Tuple[str, str, str]] = None
    device_key: Optional[Tuple[str, str, str]] = None
    isi_key: Optional[Tuple[str, str, str]] = None
    
    if hierarchy_supported:
        overall_key = ("overall", mode)
        overall = pm.task(total=ser_jobs + lod_jobs + dist_jobs + hds_jobs + device_jobs + isi_jobs,
                         description=f"Overall ({mode})",
                         key=overall_key, kind="overall")
        
        mode_key = ("mode", mode)
        mode_bar = pm.task(total=ser_jobs + lod_jobs + dist_jobs + hds_jobs + device_jobs + isi_jobs,
                          description=f"{mode} Mode",
                          parent=overall_key, key=mode_key, kind="mode")

        ser_key = ("sweep", mode, "SER_vs_Nm")
        lod_key = ("sweep", mode, "LoD_vs_distance")
        dist_key = ("sweep", mode, "SER_SNR_vs_distance")
        hds_key = ("sweep", mode, "HybridHDS")
        device_key = ("sweep", mode, "DeviceFoM")
        isi_key = ("sweep", mode, "ISI_vs_guard")

    # Always create the ser_bar with appropriate parent

    if hierarchy_supported and run_stage_ser and ser_jobs > 0:
        ser_bar = pm.task(total=ser_jobs, description="SER vs Nm",
                          parent=mode_key, key=("sweep", mode, "SER_vs_Nm"), kind="sweep", stage_id=1)
    else:
        ser_bar = None

    if hierarchy_supported and do_distance_metrics:
        dist_bar = pm.task(total=dist_jobs, description="SER/SNR vs distance",
                           parent=mode_key, key=dist_key, kind="sweep", stage_id=2)
    else:
        dist_bar = None

    if hierarchy_supported and run_stage_hds and hds_jobs > 0:
        hds_bar = pm.task(total=hds_jobs, description="Hybrid HDS grid",
                          parent=mode_key, key=hds_key, kind="sweep", stage_id=12)
    else:
        hds_bar = None

    if hierarchy_supported and run_stage_device and device_jobs > 0:
        device_bar = pm.task(total=device_jobs, description="Device FoM sweeps",
                             parent=mode_key, key=device_key, kind="sweep", stage_id=3)
    else:
        device_bar = None

    use_ctrl_flag = bool(cfg['pipeline'].get('use_control_channel', True))
    context = AnalysisStageContext(
        args=args,
        mode=mode,
        canonical_mode=canonical_mode,
        cfg=cfg,
        seeds=seeds,
        max_workers=maxw,
        start_time=start_time,
        results_dir=results_dir,
        figures_dir=figures_dir,
        data_dir=data_dir,
        suffix=suffix,
        lod_results_path=lod_results_path,
        lod_distance_grid=[int(x) for x in lod_distance_grid],
        nm_values=nm_values,
        use_ctrl_flag=use_ctrl_flag,
        corr_mode=_get_correlation_mode(cfg),
        hierarchy_supported=hierarchy_supported,
        pm=pm,
        manual_total=manual_total,
        ser_jobs=ser_jobs,
        lod_jobs=lod_jobs,
        dist_jobs=dist_jobs,
        hds_jobs=hds_jobs,
        device_jobs=device_jobs,
        isi_jobs=isi_jobs,
        distance_policy=distance_policy,
        do_distance_metrics=do_distance_metrics,
        do_isi=do_isi,
        baseline_detection=baseline_detection,
        overall_key=overall_key,
        overall=overall,
        mode_key=mode_key,
        mode_bar=mode_bar,
        ser_key=ser_key,
        lod_key=lod_key,
        dist_key=dist_key,
        hds_key=hds_key,
        device_key=device_key,
        isi_key=isi_key,
        ser_bar=ser_bar,
        dist_bar=dist_bar,
        hds_bar=hds_bar,
        device_bar=device_bar,
        overall_manual=overall_manual,
        force_lod_analytic=args.lod_analytic_noise or args.analytic_noise_all,
    )

    backend = sys.modules[__name__]
    if not run_stage_ser:
        print("[stage] Stage 1 (SER vs Nm + zero-noise) disabled via --run-stages; skipping.")
    else:
        stage01_ser_vs_nm.STAGE.execute(context, backend)

    if not run_stage_lod:
        stage02_lod_vs_distance.load_existing(context, backend)
    else:
        stage02_lod_vs_distance.STAGE.execute(context, backend)

    if not run_stage_hds:
        print("[stage] Stage 12 (Hybrid HDS grid) disabled via --run-stages; skipping.")
    else:
        stage12_hybrid_hds.STAGE.execute(context, backend)

    if not run_stage_device:
        print("[stage] Stage 3 (Device FoM sweeps) disabled via --run-stages; skipping.")
    else:
        stage03_device_fom.STAGE.execute(context, backend)

    if not run_stage_guard:
        print("[stage] Stage 4 (ISI trade-off / guard frontier) disabled via --run-stages; skipping.")
    else:
        stage04_guard_frontier.STAGE.execute(context, backend)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}\n✅ ANALYSIS COMPLETE ({mode})")
    print(f"   Total time: {elapsed/60:.1f} minutes ({elapsed/3600:.2f} hours)")
    print(f"{'='*60}")

    if hierarchy_supported:
        close_progress(context.mode_bar)
        close_progress(context.overall)
    pm.stop()
    return

def main() -> None:
    # Install signal handlers for graceful cancellation
    _install_signal_handlers()
    
    args = parse_arguments()
    _maybe_print_cpu_banner(bool(args.extreme_mode or getattr(args, "beast_mode", False)))
    maintenance_performed = execute_maintenance_flags(args, project_root)
    if getattr(args, "maintenance_only", False):
        if not maintenance_performed:
            print("Maintenance-only flag provided but no maintenance actions were executed.")
        return
    if not getattr(args, "_run_stage_set", set(_RUN_FINAL_STAGE_IDS)):
        print("⚠️  No runnable stages selected; exiting.")
        return

    global LOD_DEBUG_ENABLED
    if getattr(args, "lod_debug", False):
        os.environ[LOD_DEBUG_ENV_KEY] = "1"
        LOD_DEBUG_ENABLED = True
        # Allocate a per-run debug trace only when explicitly requested.
        _lod_debug_log({"phase": "lod_debug_enabled"})
    else:
        os.environ.pop(LOD_DEBUG_ENV_KEY, None)
        LOD_DEBUG_ENABLED = False
    
    if args.merge_ablation_csvs:
        if getattr(args, "_modes_list", None):
            merge_modes = list(args._modes_list)
        elif args.mode and args.mode != "ALL":
            merge_modes = [args.mode]
        elif args.modes:
            merge_modes = ["MoSK", "CSK", "Hybrid"] if str(args.modes).lower() == "all" else [args.modes]
        else:
            merge_modes = ["MoSK", "CSK", "Hybrid"]
        print("🔗 Merging per-ablation CSV branches...")
        custom_dir = Path(args.merge_data_dir) if args.merge_data_dir else None
        merge_ablation_csvs_for_modes(merge_modes, args.merge_stages, custom_dir)
        return
    
    # Auto-enable sleep inhibition when GUI is requested
    if args.progress == "gui":
        args.inhibit_sleep = True
    
    # Guard: avoid multiple Tk windows when interleaving modes (macOS only)
    if platform.system() == "Darwin" and args.progress == "gui" and args.parallel_modes and args.parallel_modes > 1:
        print("⚠️  macOS Tkinter limitation → falling back to 'rich'.")
        args.progress = "rich"
    
    # Include mode and CTRL branch in log names because ablations may run concurrently.
    if not args.no_log:
        ctrl_tag = "cfgctrl" if args.use_ctrl is None else "wctrl" if args.use_ctrl else "noctrl"
        mode_tokens: List[str] = []
        if getattr(args, "_modes_list", None):
            mode_tokens = [_canonical_mode_name(m).lower() for m in args._modes_list]
        elif args.mode:
            if args.mode == "ALL":
                mode_tokens = ["all"]
            else:
                mode_tokens = [_canonical_mode_name(args.mode).lower()]
        stage_set = getattr(args, "_run_stage_set", set(_RUN_FINAL_STAGE_IDS)) or set(_RUN_FINAL_STAGE_IDS)
        stage_tag = ""
        if stage_set and stage_set != set(_RUN_FINAL_STAGE_IDS):
            stage_tag = "_s" + "-".join(str(s) for s in sorted(stage_set))
        mode_tag = "_" + "-".join(mode_tokens) if mode_tokens else ""
        log_prefix = f"run_final_analysis{mode_tag}_{ctrl_tag}{stage_tag}"
        setup_tee_logging(
            Path(args.logdir),
            prefix=log_prefix,
            fsync=args.fsync_logs,
            transcript_dir=Path(args.transcript_dir) if getattr(args, "transcript_dir", None) else None,
            enable_transcript=not getattr(args, "no_transcript", False),
            transcript_role="run_final_analysis",
            transcript_metadata={
                "mode_tokens": mode_tokens,
                "ctrl": ctrl_tag,
                "stage_ids": sorted(stage_set),
                "progress": getattr(args, "progress", None),
                "ablation_parallel": bool(getattr(args, "ablation_parallel", False)),
            },
        )
    
    # Determine which modes to run
    if getattr(args, "_modes_list", None):
        modes = list(args._modes_list)
    else:
        modes = (["MoSK", "CSK", "Hybrid"] if args.mode == "ALL" else [args.mode])
    
    # Initialize sleep inhibition context
    ctx = None
    
    try:
        ctx = SleepInhibitor() if args.inhibit_sleep else None
        if ctx and args.keep_display_on:
            setattr(ctx, "_keep_display_on", True)
        if ctx:
            ctx.__enter__()
        
        # Determine ablation plan for direct runs (master already orchestrates)
        def _ablation_runs_for_mode(mode_name: str) -> List[Optional[bool]]:
            canon = _canonical_mode_name(mode_name)
            # MoSK has no CTRL channel; always run without CTRL
            if canon == "MoSK":
                return [False]
            ablation_flag = getattr(args, "ablation", None)
            if ablation_flag == "both":
                return [False, True]
            if ablation_flag == "on":
                return [True]
            if ablation_flag == "off":
                return [False]
            # Default: honor --with-ctrl/--no-ctrl
            return [args.use_ctrl if args.use_ctrl is not None else None]

        # Existing parallel/sequential execution logic (per ablation)
        if args.parallel_modes > 1 and len(modes) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            n = min(args.parallel_modes, len(modes))
            print(f"🔀 Interleaving modes with {n} thread(s): {modes}")
            with ThreadPoolExecutor(max_workers=n) as tpool:
                futs = []
                for m in modes:
                    for use_ctrl in _ablation_runs_for_mode(m):
                        if args.ablation_parallel and len(_ablation_runs_for_mode(m)) > 1:
                            print("⚠️  --ablation-parallel is unsupported in run_final_analysis; running sequentially within this process.")
                        run_args = deepcopy(args)
                        run_args.use_ctrl = use_ctrl
                        run_args.with_ctrl = bool(use_ctrl) if use_ctrl is not None else None
                        run_args.no_ctrl = (not bool(use_ctrl)) if use_ctrl is not None else None
                        futs.append(tpool.submit(run_one_mode, run_args, m))
                for f in as_completed(futs):
                    f.result()
        else:
            for m in modes:
                ablations = _ablation_runs_for_mode(m)
                if args.ablation_parallel and len(ablations) > 1:
                    print("⚠️  --ablation-parallel is unsupported in run_final_analysis; running CTRL states sequentially.")
                for use_ctrl in ablations:
                    run_args = deepcopy(args)
                    run_args.use_ctrl = use_ctrl
                    run_args.with_ctrl = bool(use_ctrl) if use_ctrl is not None else None
                    run_args.no_ctrl = (not bool(use_ctrl)) if use_ctrl is not None else None
                    run_one_mode(run_args, m)
                
    except KeyboardInterrupt:
        print("\n🛑 Analysis interrupted")
        sys.exit(130)
    finally:
        try:
            if ctx is not None:
                ctx.__exit__(None, None, None)
        except Exception:
            pass
        global_pool.shutdown()
        
def integration_test_noise_correlation() -> None:
    """
    Step 5: Integration test for cross-channel noise correlation enhancement.

    This diagnostic validates that the simulator uses the correct correlation
    coefficient for each modulation/control configuration and that the reported
    differential noise matches the analytic expectation.
    """
    print("Running Cross-Channel Noise Correlation Diagnostics...")

    rho_cases: List[Dict[str, Union[float, str]]] = [
        {"rho": 0.0, "description": "Independent channels"},
        {"rho": 0.3, "description": "Moderate correlation"},
        {"rho": 0.7, "description": "Strong correlation"},
        {"rho_pre": 0.9, "rho_post": 0.5, "description": "Split pre/post (signal↔CTRL vs. post-CTRL)"},
    ]

    mode_scenarios: List[Dict[str, Any]] = [
        {"mode": "MoSK", "ctrl_options": [False]},
        {"mode": "CSK", "ctrl_options": [False, True]},
        {"mode": "Hybrid", "ctrl_options": [False, True]},
    ]

    with open(project_root / "config" / "default.yaml", encoding="utf-8") as fh:
        base_config = yaml.safe_load(fh)
    base_config = preprocess_config_full(base_config)

    tolerance = 5e-13
    failures: List[str] = []

    pipeline_logger = logging.getLogger('src.pipeline')
    previous_level = pipeline_logger.level
    level_changed = False
    if pipeline_logger.getEffectiveLevel() < logging.ERROR:
        pipeline_logger.setLevel(logging.ERROR)
        level_changed = True

    def _expected_sigma_diff_for(cfg: Dict[str, Any],
                                 sigma_da: float,
                                 sigma_sero: float,
                                 components: Dict[str, Any]) -> float:
        sigma_diff = float(components.get('sigma_diff_charge', float('nan')))
        if math.isfinite(sigma_diff) and sigma_diff > 0.0:
            return sigma_diff
        pipeline_cfg = cfg.get('pipeline', {})
        noise_cfg = cfg.get('noise', {})
        mod = str(pipeline_cfg.get('modulation', '')).upper()
        use_ctrl = bool(pipeline_cfg.get('use_control_channel', True))
        rho_pre = float(noise_cfg.get('rho_corr', noise_cfg.get('rho_correlated', 0.0)))
        rho_post = float(noise_cfg.get('rho_between_channels_after_ctrl',
                                       noise_cfg.get('effective_correlation', rho_pre)))
        if mod == 'MOSK' or not use_ctrl:
            rho_target = rho_pre
        else:
            rho_target = rho_post
        rho_target = max(-1.0, min(1.0, rho_target))
        var_diff = sigma_da * sigma_da + sigma_sero * sigma_sero - 2.0 * rho_target * sigma_da * sigma_sero
        return math.sqrt(max(var_diff, 0.0))

    try:
        for scenario in mode_scenarios:
            mode = str(scenario['mode'])
            ctrl_options = scenario['ctrl_options']
            for use_ctrl in ctrl_options:
                scenario_label = f"{mode} (CTRL {'on' if use_ctrl else 'off'})"
                print(f"  Scenario: {scenario_label}")
    
                for case in rho_cases:
                    rho_pre_val = float(case.get('rho_pre', case.get('rho', 0.0)))
                    rho_post_val = float(case.get('rho_post', rho_pre_val))
                    desc = str(case.get('description', '')).strip()
                    test_config = deepcopy(base_config)
                    pipeline_cfg = test_config.setdefault('pipeline', {})
                    pipeline_cfg.pop('rho_cc_measured', None)
                    pipeline_cfg.pop('rho_signal_ctrl', None)
                    pipeline_cfg['modulation'] = mode
                    pipeline_cfg['sequence_length'] = 10
                    pipeline_cfg['Nm_per_symbol'] = 1e4
                    pipeline_cfg['distance_um'] = 100
                    pipeline_cfg['use_control_channel'] = bool(use_ctrl) if mode != 'MoSK' else False
                    pipeline_cfg['channel_profile'] = 'tri' if pipeline_cfg['use_control_channel'] else 'dual'
                    pipeline_cfg['show_progress'] = False
                    pipeline_cfg['random_seed'] = pipeline_cfg.get('random_seed', 2025)
    
                    test_config['disable_progress'] = True
    
                    noise_cfg = test_config.setdefault('noise', {})
                    noise_cfg['rho_between_channels_after_ctrl'] = rho_post_val
                    noise_cfg['rho_corr'] = rho_pre_val
                    noise_cfg['rho_correlated'] = rho_pre_val
                    noise_cfg.setdefault('rho_signal_ctrl', rho_pre_val)
    
                    distance_um = float(pipeline_cfg['distance_um'])
                    Ts = calculate_dynamic_symbol_period(distance_um, test_config)
                    pipeline_cfg['symbol_period_s'] = Ts
                    pipeline_cfg['time_window_s'] = Ts
    
                    sim_cfg = test_config.setdefault('sim', {})
                    sim_cfg['time_window_s'] = Ts
    
                    det_cfg = test_config.setdefault('detection', {})
                    det_cfg.setdefault('decision_window_policy', 'fraction_of_ts')
                    det_cfg.setdefault('decision_window_fraction', 0.9)
    
                    dt = float(sim_cfg.get('dt_s', 0.01))
                    detection_window_s = _resolve_decision_window(test_config, Ts, dt)
    
                    noise_components: Dict[str, float] = {}
                    sigma_da, sigma_sero = calculate_proper_noise_sigma(
                        test_config, detection_window_s, components_out=noise_components
                    )
                    expected_sigma_diff = _expected_sigma_diff_for(
                        test_config, sigma_da, sigma_sero, noise_components
                    )
                    sigma_independent = math.sqrt(max(sigma_da * sigma_da + sigma_sero * sigma_sero, 0.0))
    
                    reject_engine_warmup_symbols(test_config)
                    result = run_sequence(deepcopy(test_config))
                    actual_sigma_diff = float(result.get('noise_sigma_I_diff', 0.0))
                    delta = abs(actual_sigma_diff - expected_sigma_diff)
    
                    if delta <= tolerance:
                        suffix = f" ({desc})" if desc else ""
                        print(f"    OK rho_pre={rho_pre_val:.1f}, rho_post={rho_post_val:.1f}{suffix}: sigma_diff={actual_sigma_diff:.2e} (analytic={expected_sigma_diff:.2e})")
                    else:
                        suffix = f" ({desc})" if desc else ""
                        print(f"    !! rho_pre={rho_pre_val:.1f}, rho_post={rho_post_val:.1f}{suffix}: sigma_diff={actual_sigma_diff:.2e} vs analytic {expected_sigma_diff:.2e} (delta={delta:.2e})")
                        failures.append(f"{scenario_label} rho_pre={rho_pre_val:.1f}, rho_post={rho_post_val:.1f}")
    
                    if rho_post_val > 0.0 and sigma_independent > 0.0:
                        noise_reduction = (sigma_independent - actual_sigma_diff) / sigma_independent * 100.0
                        print(f"       Noise reduction vs independent: {noise_reduction:.1f}%")
    
    finally:
        if level_changed:
            pipeline_logger.setLevel(previous_level)
    if failures:
        print("\nCross-Channel Noise Correlation Diagnostics found mismatches:")
        for item in failures:
            print(f"   - {item}")
    else:
        print("\nCross-Channel Noise Correlation Diagnostics completed successfully!\n")

# Public formatter shared by CSV and cache discovery code.
__all__ = ["canonical_value_key"]

if __name__ == "__main__":
    # Frozen Windows executables require explicit child-process initialization.
    if platform.system() == "Windows":
        mp.freeze_support()
    
    # Keep the diagnostic available without entering the full analysis parser.
    if len(sys.argv) > 1 and sys.argv[1] == "--test-noise-correlation":
        integration_test_noise_correlation()
    else:
        main()

