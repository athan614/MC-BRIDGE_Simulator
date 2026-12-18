"""Orchestrate the complete MC-BRIDGE analysis pipeline.

The master runner owns stage ordering, subprocess isolation, cancellation,
progress reporting, and persistent completion state. Scientific calculations
remain in stage or study modules; adding a stage should require a registry entry
and a narrow executor, not another orchestration branch.

Resume markers are accepted only when the launch fingerprint and prerequisite
artifacts match the current run. Each child receives the same resolved config
hash and preset metadata, preventing results from different configurations from
being silently combined.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import shlex
import signal
import stat
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Sequence, Union, no_type_check
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yaml

from mc_bridge import __version__
from src.correlation_modes import CORRELATION_MODE_CHOICES, correlation_mode_arg, normalize_correlation_mode

# Stage workers provide the outer parallelism; nested BLAS threads would
# oversubscribe CPUs and make run time less predictable.
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1") 
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
# Batch children must not create native GUI event loops.
os.environ.setdefault("MPLBACKEND", "Agg")

# Keep the CLI usable on minimal installations where Tk is unavailable.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tkinter import TclError
else:
    try:
        from tkinter import TclError
    except ImportError:
        # Fallback for environments without tkinter
        class TclError(Exception):
            """Fallback TclError for environments without tkinter"""
            pass

project_root = Path(__file__).resolve().parents[1]

from analysis.stages.shared import split_cli_tokens

CPU_BANNER_ENV = "MCVD_CPU_BANNER_SHOWN"
RUN_MASTER_STATE_SCHEMA = "run_master_state.v1"
RUN_MASTER_LAUNCH_SNAPSHOT_SCHEMA = "launch_snapshot.v1"
RUN_MASTER_HISTORY_LIMIT = 12
RUN_MASTER_FINGERPRINT_ENV = "MCVD_RUN_FINGERPRINT"
RUN_MASTER_CONFIG_SHA256_ENV = "MCVD_RUN_CONFIG_SHA256"
RUN_MASTER_PRESET_ENV = "MCVD_RUN_PRESET"
_SUBPROCESS_STREAM_LOCK = threading.Lock()

from analysis.common.ui_progress import ProgressManager
from analysis.common.child_process import child_env
from analysis.common.log_utils import configure_unicode_output, scoped_log_prefix, setup_tee_logging, tee_logging_active, utf8_child_env
from analysis.common.config_runtime import DEFAULT_CONFIG_PATH, load_raw_config, resolve_config_path
from analysis.common.config_validation import validate_launch_config_schema
from analysis.common.maintenance_suite import (
    AVAILABLE_LIST_CATEGORIES,
    STAGE_REGISTRY,
    execute_maintenance_flags,
)
from analysis.common.run_transcript import (
    TRANSCRIPT_PARENT_RUN_ENV,
    TRANSCRIPT_RUN_ENV,
    TRANSCRIPT_SESSION_ENV,
    get_active_recorder,
    scoped_child_recorder,
)
from analysis.dashboard.cpu_detection import detect_cpu_profile, recommended_stage9_ts_parallel
from analysis.services import selection
from analysis.stages import (
    stage08_sensitivity,
    stage09_ts_suite,
    stage10_capacity,
    stage11_hybrid_benchmarks,
)
from analysis.stages.catalog import STAGE_BY_ID, is_core_stage
from analysis.stages.pipeline_runtime import PipelineStageContext

configure_unicode_output()

# Maintenance stage numbering shared with run_final_analysis:
#   Stage 1  - SER vs Nm sweeps
#   Stage 2  - LoD vs distance search + SER/SNR sweep
#   Stage 3  - Device FoM parameter sweeps
#   Stage 4  - Guard-frontier / ISI trade-off
#   Stage IDs 5--7 are reserved and not part of the public runtime.
#   Stage 8  - Sensitivity sweeps
#   Stage 9  - Ts (symbol-period) sweeps
#   Stage 10 - Capacity analysis
#   Stage 11 - Hybrid multidimensional benchmarks
#   Stage 12 - Hybrid HDS grid

try:
    from argparse import BooleanOptionalAction  # type: ignore[attr-defined]
except (ImportError, AttributeError):  # pragma: no cover - fallback for Python < 3.9
    class BooleanOptionalAction(argparse.Action):  # type: ignore[no-redef]
        def __init__(self, option_strings, dest, default=None, **kwargs):
            if default is None:
                default = True
            super().__init__(option_strings=option_strings, dest=dest, nargs=0, default=default, **kwargs)
            self._negative = {opt for opt in option_strings if opt.startswith("--no-")}

        def __call__(self, parser, namespace, values, option_string=None):
            if option_string in self._negative:
                setattr(namespace, self.dest, False)
            else:
                setattr(namespace, self.dest, True)

OECT_FIG_RELATIVE = [
    Path("results/figures/notebook_replicas/oect_differential_psd.png"),
    Path("results/figures/notebook_replicas/oect_noise_breakdown.png"),
]


def _log_oect_figures(prefix: str = "[oect]") -> None:
    """Emit a short status line for each expected OECT PSD figure."""
    print(f"{prefix} Expected PSD figures:")
    for rel_path in OECT_FIG_RELATIVE:
        full_path = project_root / rel_path
        status = "available" if full_path.exists() else "missing"
        print(f"{prefix}   - {rel_path} ({status})")


def _extend_nm_grid_flags(cmd: List[str], args: argparse.Namespace) -> None:
    """Append Nm grid overrides to the child command if provided."""
    if getattr(args, "nm_grid", ""):
        cmd.extend(["--nm-grid", args.nm_grid])
    for attr, flag in (
        ("nm_grid_mosk", "--nm-grid-mosk"),
        ("nm_grid_csk", "--nm-grid-csk"),
        ("nm_grid_hybrid", "--nm-grid-hybrid"),
    ):
        value = getattr(args, attr, "")
        if value:
            cmd.extend([flag, value])


DEFAULT_NONLOD_WATCHDOG_SECS = 4 * 3600  # Hybrid sweeps routinely exceed one hour
DEFAULT_SEED_TIMEOUT_RETRIES = 2
DEFAULT_SEED_TIMEOUT_RESTARTS = 2


@lru_cache(maxsize=1)
def _load_default_config() -> Dict[str, Any]:
    with open(resolve_config_path(), encoding="utf-8") as cfg_file:
        return yaml.safe_load(cfg_file)


def _format_cli_number(value: Any) -> str:
    return selection.format_cli_number(value)


def _cli_flag_present(flag: str, argv: Sequence[str]) -> bool:
    """Return True if a CLI flag is explicitly present (supports --flag=VAL)."""
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in argv)


def _ts_parallel_arg(value: str) -> Union[int, str]:
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer or 'auto'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer or 'auto'")
    return parsed


def _distance_cli_specs_from_config() -> List[str]:
    cfg = _load_default_config()
    dist_cfg = cfg.get("lod_distances_um", {}) or {}
    mode_order = ("MoSK", "CSK", "Hybrid")
    specs: List[str] = []
    for mode in mode_order:
        values = dist_cfg.get(mode)
        if not values:
            continue
        formatted = ",".join(_format_cli_number(v) for v in values)
        if formatted:
            specs.append(f"{mode}={formatted}")
    return specs


def _parse_distance_list(spec: str) -> List[float]:
    return selection.parse_float_list(spec, label="distance")


def _parse_distance_overrides(specs: Sequence[str]) -> Dict[str, List[float]]:
    return selection.parse_distance_overrides_float(specs)


def _format_distance_suffix(distance_um: float) -> str:
    return selection.format_distance_suffix(distance_um)


def _resolve_ts_distances(mode: str, distance_specs: Sequence[str]) -> List[float]:
    return selection.resolve_ts_distances(mode, distance_specs)


_STAGE_ALIAS_MAP = {
    "ser": 1,
    "ser_vs_nm": 1,
    "nm": 1,
    "lod": 2,
    "2a": 2,
    "lod_vs_distance": 2,
    "distance": 2,
    "dist": 2,
    "ser_snr_vs_distance": 2,
    "hds": 12,
    "2b": 12,
    "hybrid_hds": 12,
    "hybrid_hds_grid": 12,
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

MODE_NAME_ALIASES: Dict[str, str] = {
    "mosk": "MoSK",
    "csk": "CSK",
    "hybrid": "Hybrid",
    "all": "ALL",
    "*": "ALL",
}

def _canonical_mode_name(mode: str) -> str:
    return selection.canonical_mode_name(mode, aliases=MODE_NAME_ALIASES)


def _parse_stage_selection(spec: str) -> Set[int]:
    return selection.parse_stage_selection(
        spec,
        alias_map=_STAGE_ALIAS_MAP,
        all_stages=STAGE_BY_ID,
    )

def _parse_modes_list(raw: Optional[Union[str, Sequence[str]]]) -> List[str]:
    return selection.parse_modes_list(raw, aliases=MODE_NAME_ALIASES)

STATE_FILE = project_root / "results" / "cache" / "run_master_state.json"
# Result schemas and SNR semantics travel with the generated artifact metadata;
# the master runner owns orchestration and directory placement only.
RESULTS_DIR = project_root / "results"
GUARD_FRONTIER_MODES = ["mosk", "csk", "hybrid"]

def _safe_close_progress(pm: ProgressManager, overall, sub_dict: Dict[str, Any], sub_key: Optional[str] = None) -> None:
    """Safely close progress managers with idempotent protection."""
    try:
        if sub_key and sub_key in sub_dict:
            sub_dict[sub_key].close()
    except Exception:
        pass
    try:
        overall.close()
    except Exception:
        pass
    try:
        pm.stop()
    except Exception:
        pass

def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(data), indent=2), encoding='utf-8')
    tmp.replace(path)


def _parse_guard_variant(mode: str, path: Path) -> Optional[str]:
    stem = path.stem
    prefix = f"guard_frontier_{mode}"
    if not stem.startswith(prefix):
        return None
    suffix = stem[len(prefix):]
    if suffix.startswith("_"):
        return suffix[1:]
    return "" if not suffix else suffix


def _discover_guard_frontier_variants() -> List[str]:
    data_dir = RESULTS_DIR / "data"
    if not data_dir.exists():
        return []
    variants: Set[str] = set()
    for mode in GUARD_FRONTIER_MODES:
        prefix = f"guard_frontier_{mode}"
        for path in data_dir.glob(f"{prefix}*.csv"):
            if not path.is_file() or path.stat().st_size == 0:
                continue
            variant = _parse_guard_variant(mode, path)
            if variant is not None:
                variants.add(variant)
    # Sort with default (empty) first, then alphabetically
    return sorted(variants, key=lambda v: (v != "", v))


def _guard_frontier_ctrl_states(variant: str) -> Set[bool]:
    data_dir = RESULTS_DIR / "data"
    states: Set[bool] = set()
    suffix = f"_{variant}" if variant else ""
    required_cols = {"best_guard_factor", "max_irt_bps"}
    for mode in GUARD_FRONTIER_MODES:
        path = data_dir / f"guard_frontier_{mode}{suffix}.csv"
        if not path.exists() or path.stat().st_size == 0:
            continue
        try:
            with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    continue
                header = {col.strip() for col in reader.fieldnames if col}
                if not required_cols.issubset(header):
                    continue
                if 'use_ctrl' not in header:
                    states.add(True)
                    continue
                for row in reader:
                    val = (row or {}).get('use_ctrl')
                    if val is None:
                        continue
                    token = str(val).strip().lower()
                    if token in ("true", "1", "t", "yes"):
                        states.add(True)
                    elif token in ("false", "0", "f", "no"):
                        states.add(False)
        except Exception:
            continue
    return states


def _build_guard_frontier_commands(plot_script: Path) -> List[List[str]]:
    commands: List[List[str]] = []
    if not plot_script.exists():
        return commands
    for variant in _discover_guard_frontier_variants():
        ctrl_states = _guard_frontier_ctrl_states(variant)
        if not ctrl_states:
            continue
        for ctrl_state in sorted(ctrl_states, reverse=True):
            cmd = [sys.executable, "-u", str(plot_script)]
            if variant:
                cmd.extend(["--variant", variant])
            cmd.extend(["--ctrl", "on" if ctrl_state else "off"])
            commands.append(cmd)
    return commands


def _fingerprint_excluded_keys() -> Set[str]:
    return {
        "yes",
        "reset",
        "progress",
        "logdir",
        "no_log",
        "fsync_logs",
        "transcript_dir",
        "no_transcript",
        "inhibit_sleep",
        "keep_display_on",
        "clear_seed_cache",
        "clear_lod_state",
        "clear_threshold_cache",
        "clear_distance",
        "clear_nm",
        "reset_stage",
        "nuke_results",
        "maintenance_only",
        "list_category",
    }


def _normalize_for_state(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _normalize_for_state(val) for key, val in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_state(item) for item in value]
    if isinstance(value, set):
        return sorted(_normalize_for_state(item) for item in value)
    return str(value)


def _build_fingerprint_payload(args: argparse.Namespace) -> Dict[str, Any]:
    excluded = _fingerprint_excluded_keys()
    return {
        key: _normalize_for_state(value)
        for key, value in sorted(vars(args).items())
        if key not in excluded
    }

_RUN_FINGERPRINT_EXCLUDED_FIELDS = {
    "yes",
    "resume",
    "reset",
    "progress",
    "logdir",
    "no_log",
    "fsync_logs",
    "transcript_dir",
    "no_transcript",
    "inhibit_sleep",
    "keep_display_on",
    "clear_seed_cache",
    "clear_lod_state",
    "clear_threshold_cache",
    "clear_distance",
    "clear_nm",
    "reset_stage",
    "nuke_results",
    "maintenance_only",
    "list_category",
    "_seed_base_explicit",
}


def _normalize_launch_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _normalize_launch_value(val) for key, val in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_launch_value(item) for item in value]
    if isinstance(value, set):
        return sorted(_normalize_launch_value(item) for item in value)
    return str(value)


def _build_run_fingerprint_payload(args: argparse.Namespace) -> Dict[str, Any]:
    payload_dict = {
        key: _normalize_launch_value(value)
        for key, value in sorted(vars(args).items())
        if key not in _RUN_FINGERPRINT_EXCLUDED_FIELDS
        and (key != "seed_base" or bool(getattr(args, "_seed_base_explicit", False)))
    }
    config_snapshot = _config_snapshot(getattr(args, "config", None))
    payload_dict["_config_resolved_path"] = config_snapshot.get("resolved_path")
    payload_dict["_config_sha256"] = config_snapshot.get("sha256")
    payload_dict["_fingerprint_schema"] = "v2.0"
    return payload_dict


def _build_run_snapshot_payload(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        key: _normalize_launch_value(value)
        for key, value in sorted(vars(args).items())
        if not key.startswith("_")
    }


def _config_snapshot(config_path: str | Path | None) -> Dict[str, Any]:
    resolved_path = resolve_config_path(config_path)
    snapshot: Dict[str, Any] = {
        "requested_path": str(config_path) if config_path is not None else None,
        "resolved_path": str(resolved_path),
        "exists": resolved_path.exists(),
    }
    if not resolved_path.exists():
        return snapshot

    try:
        raw_bytes = resolved_path.read_bytes()
        snapshot["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    except OSError as exc:
        snapshot["sha256_error"] = str(exc)
        return snapshot

    try:
        raw_config = yaml.safe_load(raw_bytes.decode("utf-8"))
        if isinstance(raw_config, dict):
            snapshot["raw_config"] = _normalize_launch_value(raw_config)
        else:
            snapshot["raw_config"] = raw_config
    except Exception as exc:
        snapshot["raw_config_error"] = str(exc)
    return snapshot


def build_launch_snapshot(args: argparse.Namespace, *, cli_argv: Sequence[str] | None = None) -> Dict[str, Any]:
    argv_list = list(cli_argv if cli_argv is not None else sys.argv[1:])
    entrypoint = Path(sys.argv[0]).name if sys.argv else "analysis/run_master.py"
    return {
        "schema_version": RUN_MASTER_LAUNCH_SNAPSHOT_SCHEMA,
        "captured_at": time.time(),
        "entrypoint": entrypoint,
        "raw_cli": argv_list,
        "raw_cli_display": shlex.join([entrypoint, *argv_list]),
        "resolved_args": _build_run_snapshot_payload(args),
        "fingerprint_payload": _build_run_fingerprint_payload(args),
        "config": _config_snapshot(getattr(args, "config", None)),
        "resolved_selection": {
            "stage_ids": sorted(int(stage) for stage in getattr(args, "_run_stage_set", set()) if int(stage) > 0),
            "modes": list(getattr(args, "_modes_list", [])),
            "ablation": getattr(args, "ablation", None),
            "baseline_isi": getattr(args, "baseline_isi", None),
            "enable_isi": bool(getattr(args, "enable_isi", False)),
            "isi_ablation": getattr(args, "isi_ablation", None),
        },
    }


def _build_master_transcript_metadata(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "modes": getattr(args, "_modes_list", None) or getattr(args, "modes", None),
        "ablation": getattr(args, "ablation", None),
        "progress": getattr(args, "progress", None),
        "preset": getattr(args, "preset", None),
        "stage_ids": sorted(int(stage) for stage in (getattr(args, "_run_stage_set", set()) or set()) if int(stage) > 0),
    }


def _build_run_state_header(args: argparse.Namespace, *, cli_argv: Sequence[str] | None = None) -> Dict[str, Any]:
    fingerprint_payload = _build_run_fingerprint_payload(args)
    payload = json.dumps(fingerprint_payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    return {
        "_state_schema": RUN_MASTER_STATE_SCHEMA,
        "_fingerprint": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "_fingerprint_schema": "v2.0",
        "_launch_snapshot": build_launch_snapshot(args, cli_argv=cli_argv),
    }


def _merge_snapshot_history(current_state: Dict[str, Any], previous_state: Dict[str, Any] | None = None) -> Dict[str, Any]:
    history: Dict[str, Any] = {}
    if isinstance(previous_state, dict):
        prev_history = previous_state.get("_snapshot_history")
        if isinstance(prev_history, dict):
            for key, value in prev_history.items():
                if isinstance(value, dict):
                    history[str(key)] = value
        prev_fp = previous_state.get("_fingerprint")
        prev_snapshot = previous_state.get("_launch_snapshot")
        if isinstance(prev_fp, str) and isinstance(prev_snapshot, dict):
            history.setdefault(prev_fp, prev_snapshot)
    current_fp = current_state.get("_fingerprint")
    current_snapshot = current_state.get("_launch_snapshot")
    if isinstance(current_fp, str) and isinstance(current_snapshot, dict):
        history[current_fp] = current_snapshot
    ordered = sorted(
        history.items(),
        key=lambda item: float(item[1].get("captured_at", 0.0)) if isinstance(item[1], dict) else 0.0,
        reverse=True,
    )
    current_state["_snapshot_history"] = {
        str(key): value
        for key, value in ordered[:RUN_MASTER_HISTORY_LIMIT]
    }
    return current_state


def _get_run_fingerprint(args: argparse.Namespace) -> str:
    """Generate a fingerprint for the current run configuration."""
    payload_dict = _build_run_fingerprint_payload(args)
    payload = json.dumps(payload_dict, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _load_state(args: argparse.Namespace, *, cli_argv: Sequence[str] | None = None) -> Dict[str, Any]:
    state_header = _build_run_state_header(args, cli_argv=cli_argv)
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text())
            # Check fingerprint compatibility
            current_fp = state_header["_fingerprint"]
            stored_fp = state.get('_fingerprint')
            if stored_fp != current_fp:
                print(f"⚠️  Configuration changed - invalidating resume state")
                print(f"   Previous: {stored_fp}")
                print(f"   Current:  {current_fp}")
                return _merge_snapshot_history(state_header, state)
            if isinstance(state, dict):
                state["_state_schema"] = state_header["_state_schema"]
                state["_fingerprint_schema"] = state_header["_fingerprint_schema"]
                state["_launch_snapshot"] = state_header["_launch_snapshot"]
                return _merge_snapshot_history(state, state)
            return _merge_snapshot_history(state_header, state)
        except Exception:
            return _merge_snapshot_history(state_header)
    return _merge_snapshot_history(state_header)

def _mark_done(state: Dict[str, Any], step: str) -> None:
    state[step] = {"done": True, "ts": time.time()}
    _atomic_write_json(STATE_FILE, state)


def _csv_output_snapshot(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    outputs: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for path in paths:
        try:
            resolved = path.resolve(strict=False)
            key = str(resolved)
            if key in seen or not path.exists() or not path.is_file():
                continue
            stat_result = path.stat()
            seen.add(key)
            outputs.append(
                {
                    "path": str(path),
                    "size_bytes": int(stat_result.st_size),
                    "mtime": float(stat_result.st_mtime),
                }
            )
            if path.suffix.lower() == ".csv":
                try:
                    header = pd.read_csv(path, nrows=0)
                    if "use_ctrl" in header.columns:
                        ctrl_values = pd.read_csv(path, usecols=["use_ctrl"])["use_ctrl"].dropna()
                        normalized_ctrl = sorted(
                            {
                                str(value).strip().lower()
                                for value in ctrl_values.tolist()
                                if str(value).strip()
                            }
                        )
                        outputs[-1]["use_ctrl_values"] = normalized_ctrl
                        outputs[-1]["has_ctrl_on"] = any(value in {"1", "true", "t", "yes", "y"} for value in normalized_ctrl)
                        outputs[-1]["has_ctrl_off"] = any(value in {"0", "false", "f", "no", "n"} for value in normalized_ctrl)
                except Exception:
                    pass
        except OSError:
            continue
    return outputs


def _mode_csv_outputs(mode: str, data_dir: Path) -> List[Dict[str, Any]]:
    token = mode.lower()
    candidates: List[Path] = []
    for pattern in (
        f"*_{token}.csv",
        f"*_{token}_*.csv",
        f"*{token}*.csv",
    ):
        candidates.extend(sorted(data_dir.glob(pattern)))
    return _csv_output_snapshot(candidates)[:40]


def _format_stream_label(mode: str, use_ctrl: bool, *, isi_enabled: Optional[bool] = None) -> str:
    parts = [_canonical_mode_name(mode), "CTRL-on" if use_ctrl else "CTRL-off"]
    if isi_enabled is not None:
        parts.append("ISI-on" if isi_enabled else "ISI-off")
    return " | ".join(parts)


def _emit_subprocess_line(line: str, label: Optional[str] = None) -> None:
    if not line:
        return
    rendered = line if not label else f"[{label}] {line}"
    with _SUBPROCESS_STREAM_LOCK:
        sys.stdout.write(rendered)
        sys.stdout.flush()


def _pump_subprocess_output(stream: Any, label: Optional[str] = None) -> None:
    try:
        for line in iter(stream.readline, ""):
            _emit_subprocess_line(line, label)
    finally:
        try:
            stream.close()
        except Exception:
            pass

def _tracked_child_env(args: argparse.Namespace) -> Dict[str, str]:
    """Environment of every stage, study and figure child of the master runner.

    UTF-8 output, the transcript links of the active run, and this checkout
    first on ``PYTHONPATH`` so that the child imports the same code.
    """
    env = child_env(utf8_child_env())
    active_transcript = get_active_recorder()
    if active_transcript is not None and not getattr(args, "no_transcript", False):
        env[TRANSCRIPT_SESSION_ENV] = active_transcript.session_id
        env[TRANSCRIPT_PARENT_RUN_ENV] = active_transcript.run_id
        env.pop(TRANSCRIPT_RUN_ENV, None)
    elif getattr(args, "no_transcript", False):
        env.pop(TRANSCRIPT_SESSION_ENV, None)
        env.pop(TRANSCRIPT_PARENT_RUN_ENV, None)
        env.pop(TRANSCRIPT_RUN_ENV, None)
    return env


def _run(cmd: List[str]) -> int:
    """Run a command streaming output; return return-code. Propagate Ctrl+C."""
    creationflags = 0
    preexec_fn = None
    if os.name == "nt":
        creationflags = 0x00000200  # CREATE_NEW_PROCESS_GROUP
    else:
        preexec_fn = getattr(os, 'setsid', None)
    proc = subprocess.Popen(cmd, cwd=project_root, env=child_env(),
                            creationflags=creationflags, preexec_fn=preexec_fn)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\n^C received — stopping child process...", flush=True)
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                killpg = getattr(os, 'killpg', None)
                if killpg:
                    killpg(proc.pid, signal.SIGINT)
                else:
                    proc.terminate()
        except Exception:
            proc.terminate()
        return proc.wait()

def _on_rm_error(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWUSR)
        func(path)
    except Exception:
        pass

def _safe_rmtree(path: Path) -> None:
    root = (project_root / "results").resolve()
    target = path.resolve()
    if not str(target).startswith(str(root)):
        raise RuntimeError(f"Refusing to delete outside results/: {target}")
    if target.exists():
        shutil.rmtree(target, onerror=_on_rm_error)

def _reset_state(mode: str = "all") -> None:
    mode = (mode or "all").lower()
    if mode not in ("all", "cache"):
        raise ValueError(f"Unknown --reset mode: {mode}")
    if mode == "all":
        _safe_rmtree(RESULTS_DIR)
    else:
        _safe_rmtree(RESULTS_DIR / "cache")
        try:
            STATE_FILE.unlink(missing_ok=True)
        except TypeError:
            if STATE_FILE.exists():
                STATE_FILE.unlink()
        for maybe_cached in ("simulations", "tmp", "intermediate"):
            _safe_rmtree(RESULTS_DIR / maybe_cached)
    (RESULTS_DIR / "cache").mkdir(parents=True, exist_ok=True)

def _build_run_final_cmd(
    args: argparse.Namespace,
    use_ctrl: bool,
    disable_isi: Optional[bool] = None,
) -> List[str]:
    """Assemble the run_final_analysis.py command line with pass-through flags."""
    # GUI limitation: only force fallback on macOS, where Tk must run in the main thread
    child_progress = args.progress
    if (args.progress == "gui" and platform.system() == "Darwin" and 
        ((args.parallel_modes and args.parallel_modes > 1) or args.ablation_parallel)):
        child_progress = "rich"
    modes_list = getattr(args, "_modes_list", []) or ["MoSK", "CSK", "Hybrid"]
    cmd = [
        sys.executable, "-u", "analysis/run_final_analysis.py",
        "--num-seeds", str(args.num_seeds),
        "--sequence-length", str(args.sequence_length),
        "--progress", child_progress,
        "--correlation-mode", str(getattr(args, "correlation_mode", "legacy")),
        "--target-ci", str(args.target_ci),
        "--min-ci-seeds", str(args.min_ci_seeds),
        "--lod-screen-delta", str(args.lod_screen_delta),
    ]
    if getattr(args, "_seed_base_explicit", False):
        cmd.extend(["--seed-base", str(args.seed_base)])
    if getattr(args, "config", None):
        cmd.extend(["--config", str(resolve_config_path(args.config))])
    if set(modes_list) == {"MoSK", "CSK", "Hybrid"} and len(modes_list) == 3:
        cmd.extend(["--mode", "ALL"])
    elif len(modes_list) == 1:
        cmd.extend(["--mode", modes_list[0]])
    else:
        cmd.extend(["--modes", *modes_list])
    # Ablation flag
    cmd.append("--with-ctrl" if use_ctrl else "--no-ctrl")
    if getattr(args, "ablation_parallel", False):
        cmd.append("--ablation-parallel")
    if getattr(args, 'channel_profile', 'tri') != 'tri':
        cmd.extend(['--channel-profile', args.channel_profile])
    if args.resume and not args.reset:
        cmd.append("--resume")
    if args.recalibrate:
        cmd.append("--recalibrate")
    if getattr(args, "freeze_calibration", False):
        cmd.append("--freeze-calibration")
    # ISI baseline control
    if disable_isi is None:
        disable_isi = args.baseline_isi == "off"
    if disable_isi:
        cmd.append("--disable-isi")
    else:
        cmd.append("--enable-isi")
    # Performance flags
    if args.max_workers is not None:
        cmd.extend(["--max-workers", str(args.max_workers)])
    if args.extreme_mode:
        cmd.append("--extreme-mode")
    elif args.beast_mode:
        cmd.append("--beast-mode")
    # NT-pairs (forward for CSK versatility)
    if args.nt_pairs:
        cmd.extend(["--nt-pairs", args.nt_pairs])
    # Nm grid override (forward sweep parameters)
    _extend_nm_grid_flags(cmd, args)
    stage_spec = getattr(args, "_run_stage_spec_data", "")
    if stage_spec:
        cmd.extend(["--run-stages", stage_spec])
    # These options affect numerical work and must reach every core child.
    if args.distances:
        for dist_spec in args.distances:
            cmd.extend(["--distances", dist_spec])
    if getattr(args, "distance_sweep_nm_per_ctrl", False):
        cmd.append("--distance-sweep-nm-per-ctrl")
    if getattr(args, "device_fom_nm_per_ctrl", False):
        cmd.append("--device-fom-nm-per-ctrl")
    if args.lod_num_seeds is not None:
        cmd.extend(["--lod-num-seeds", str(args.lod_num_seeds)])
    if args.lod_seq_len is not None:
        cmd.extend(["--lod-seq-len", str(args.lod_seq_len)])
    if getattr(args, 'lod_skip_retry', False):
        cmd.append("--lod-skip-retry")
    if getattr(args, 'force_noise_resample', False):
        cmd.append("--force-noise-resample")
    if getattr(args, 'lod_validate_seq_len', None) is not None:
        cmd.extend(["--lod-validate-seq-len", str(args.lod_validate_seq_len)])
    if getattr(args, 'analytic_lod_bracket', False):
        cmd.append("--analytic-lod-bracket")
    if getattr(args, 'lod_debug', False):
        cmd.append("--lod-debug")
    if getattr(args, "lod_analytic_noise", False):
        cmd.append("--lod-analytic-noise")
    if getattr(args, "analytic_noise_all", False):
        cmd.append("--analytic-noise-all")
    # pass through optional LoD skips/limits:
    if getattr(args, 'max_ts_for_lod', None) is not None:
        cmd.extend(["--max-ts-for-lod", str(args.max_ts_for_lod)])
    if getattr(args, 'max_lod_validation_seeds', None) is not None:
        cmd.extend(["--max-lod-validation-seeds", str(args.max_lod_validation_seeds)])
    if getattr(args, 'max_symbol_duration_s', None) is not None:
        cmd.extend(["--max-symbol-duration-s", str(args.max_symbol_duration_s)])
    # Forward optimization parameters if specified
    if hasattr(args, 'cal_eps_rel') and args.cal_eps_rel != 0.01:
        cmd.extend(["--cal-eps-rel", str(args.cal_eps_rel)])
    if hasattr(args, 'cal_patience') and args.cal_patience != 2:
        cmd.extend(["--cal-patience", str(args.cal_patience)])
    if hasattr(args, 'cal_min_seeds') and args.cal_min_seeds != 4:
        cmd.extend(["--cal-min-seeds", str(args.cal_min_seeds)])
    if hasattr(args, 'cal_min_samples') and args.cal_min_samples != 50:
        cmd.extend(["--cal-min-samples", str(args.cal_min_samples)])
    if hasattr(args, 'min_decision_points') and args.min_decision_points != 4:
        cmd.extend(["--min-decision-points", str(args.min_decision_points)])

    # Keep detector-window and ISI options identical across ablation branches.
    if args.decision_window_policy is not None:
        cmd.extend(["--decision-window-policy", args.decision_window_policy])
    if args.decision_window_frac is not None:
        cmd.extend(["--decision-window-frac", str(args.decision_window_frac)])
    allow_ts_exceed = getattr(args, "allow_ts_exceed", None)
    if allow_ts_exceed is True:
        cmd.append("--allow-ts-exceed")
    elif allow_ts_exceed is False:
        cmd.append("--no-allow-ts-exceed")
    if args.ts_cap_s is not None:
        cmd.extend(["--ts-cap-s", str(args.ts_cap_s)])
    if args.isi_memory_cap is not None:
        cmd.extend(["--isi-memory-cap", str(args.isi_memory_cap)])
    if args.guard_factor is not None:
        cmd.extend(["--guard-factor", str(args.guard_factor)])
    if getattr(args, 'guard_samples_cap', None) is not None:
        cmd.extend(["--guard-samples-cap", str(args.guard_samples_cap)])
    if getattr(args, 'lod_distance_timeout_s', None) is not None:
        cmd.extend(["--lod-distance-timeout-s", str(args.lod_distance_timeout_s)])
    ts_warn_only = getattr(args, "ts_warn_only", None)
    if ts_warn_only is True:
        cmd.append("--ts-warn-only")
    elif ts_warn_only is False:
        cmd.append("--no-ts-warn-only")
    if hasattr(args, 'watchdog_secs') and args.watchdog_secs != 1800:
        cmd.extend(["--watchdog-secs", str(args.watchdog_secs)])
    if hasattr(args, 'nonlod_watchdog_secs') and args.nonlod_watchdog_secs != DEFAULT_NONLOD_WATCHDOG_SECS:
        cmd.extend(["--nonlod-watchdog-secs", str(args.nonlod_watchdog_secs)])
    if hasattr(args, 'seed_timeout_retries') and args.seed_timeout_retries != DEFAULT_SEED_TIMEOUT_RETRIES:
        cmd.extend(["--seed-timeout-retries", str(args.seed_timeout_retries)])
    if hasattr(args, 'seed_timeout_restarts') and args.seed_timeout_restarts != DEFAULT_SEED_TIMEOUT_RESTARTS:
        cmd.extend(["--seed-timeout-restarts", str(args.seed_timeout_restarts)])
    if getattr(args, "guard_max_ts_explicit", False) or (hasattr(args, 'guard_max_ts') and args.guard_max_ts != 0.0):
        cmd.extend(["--guard-max-ts", str(args.guard_max_ts)])
    if getattr(args, 'lod_max_nm', None) is not None:
        cmd.extend(["--lod-max-nm", str(args.lod_max_nm)])
    if getattr(args, 'lod_distance_concurrency', None) is not None:
        cmd.extend(["--lod-distance-concurrency", str(args.lod_distance_concurrency)])
    if getattr(args, 'lod_distance_warmup_count', None) is not None:
        cmd.extend(["--lod-distance-warmup-count", str(args.lod_distance_warmup_count)])
    if getattr(args, 'force_noise_resample', False):
        cmd.append("--force-noise-resample")
    if getattr(args, 'lod_skip_retry', False):
        cmd.append("--lod-skip-retry")

    # Adaptive grid refinement belongs to the core sweep, not the orchestrator.
    if args.ser_refine:
        cmd.append("--ser-refine")
    if args.ser_target != 0.01:
        cmd.extend(["--ser-target", str(args.ser_target)])
    if args.ser_refine_points != 4:
        cmd.extend(["--ser-refine-points", str(args.ser_refine_points)])

    # Forward adaptive CTRL arguments
    if getattr(args, 'ctrl_auto', False):
        cmd.append("--ctrl-auto")
    if hasattr(args, 'ctrl_rho_min_abs') and args.ctrl_rho_min_abs != 0.10:
        cmd.extend(["--ctrl-rho-min-abs", str(args.ctrl_rho_min_abs)])
    if hasattr(args, 'ctrl_snr_min_gain_db') and args.ctrl_snr_min_gain_db != 0.0:
        cmd.extend(["--ctrl-snr-min-gain-db", str(args.ctrl_snr_min_gain_db)])

    if getattr(args, 'store_calibration_stats', False):
        cmd.append("--store-calibration-stats")

    # Pass logging controls through to child...
    _append_run_final_logging_flags(cmd, args)
    _append_extra_cli_args(cmd, getattr(args, "run_final_extra_args", ""))
    return cmd

def _build_run_final_cmd_for_mode(
    args: argparse.Namespace,
    mode: str,
    use_ctrl: bool,
    concurrent_modes: int = 1,
    disable_isi: Optional[bool] = None,
) -> List[str]:
    """Assemble the run_final_analysis.py command line for a single mode.
    
    Args:
        args: Master arguments
        mode: Mode to run (MoSK/CSK/Hybrid)
        use_ctrl: Whether to use CTRL
        concurrent_modes: Number of modes running concurrently (for worker allocation)
    """
    # GUI limitation: only force fallback on macOS, where Tk must run in the main thread
    child_progress = _resolve_child_progress_backend(args, concurrent_modes=concurrent_modes)
    if child_progress == "gui" and platform.system() == "Darwin" and args.ablation_parallel:
        child_progress = "rich"
        
    cmd = [
        sys.executable, "-u", "analysis/run_final_analysis.py",
        "--mode", mode,
        "--num-seeds", str(args.num_seeds),
        "--sequence-length", str(args.sequence_length),
        "--progress", child_progress,
        "--correlation-mode", str(getattr(args, "correlation_mode", "legacy")),
        "--target-ci", str(args.target_ci),
        "--min-ci-seeds", str(args.min_ci_seeds),
        "--lod-screen-delta", str(args.lod_screen_delta),
    ]
    if getattr(args, "_seed_base_explicit", False):
        cmd.extend(["--seed-base", str(args.seed_base)])
    if getattr(args, "config", None):
        cmd.extend(["--config", str(resolve_config_path(args.config))])
    # Ablation flag
    cmd.append("--with-ctrl" if use_ctrl else "--no-ctrl")
    if getattr(args, "ablation_parallel", False):
        cmd.append("--ablation-parallel")
    if getattr(args, 'channel_profile', 'tri') != 'tri':
        cmd.extend(['--channel-profile', args.channel_profile])
    # Resume / recalibrate
    if args.resume and not args.reset:
        cmd.append("--resume")
    if args.recalibrate:
        cmd.append("--recalibrate")
    # ISI baseline control
    if disable_isi is None:
        disable_isi = args.baseline_isi == "off"
    if disable_isi:
        cmd.append("--disable-isi")
    else:
        cmd.append("--enable-isi")
    # Performance flags with auto-splitting for concurrent modes
    child_workers = _child_max_workers(args, concurrent_modes)
    if child_workers is not None:
        cmd.extend(["--max-workers", str(child_workers)])
    if args.extreme_mode:
        cmd.append("--extreme-mode")
    elif args.beast_mode:
        cmd.append("--beast-mode")
    # NT-pairs (forward for CSK versatility)
    if args.nt_pairs:
        cmd.extend(["--nt-pairs", args.nt_pairs])
    # Nm grid override (forward sweep parameters)
    _extend_nm_grid_flags(cmd, args)
    stage_spec = getattr(args, "_run_stage_spec_data", "")
    if stage_spec:
        cmd.extend(["--run-stages", stage_spec])
    # These options affect numerical work and must reach every core child.
    if args.distances:
        for dist_spec in args.distances:
            cmd.extend(["--distances", dist_spec])
    if getattr(args, "distance_sweep_nm_per_ctrl", False):
        cmd.append("--distance-sweep-nm-per-ctrl")
    if getattr(args, "device_fom_nm_per_ctrl", False):
        cmd.append("--device-fom-nm-per-ctrl")
    if args.lod_num_seeds is not None:
        cmd.extend(["--lod-num-seeds", str(args.lod_num_seeds)])
    if args.lod_seq_len is not None:
        cmd.extend(["--lod-seq-len", str(args.lod_seq_len)])
    if getattr(args, 'lod_validate_seq_len', None) is not None:
        cmd.extend(["--lod-validate-seq-len", str(args.lod_validate_seq_len)])
    if getattr(args, 'analytic_lod_bracket', False):
        cmd.append("--analytic-lod-bracket")
    if getattr(args, 'lod_debug', False):
        cmd.append("--lod-debug")
    if getattr(args, "lod_analytic_noise", False):
        cmd.append("--lod-analytic-noise")
    if getattr(args, "analytic_noise_all", False):
        cmd.append("--analytic-noise-all")
    # pass through optional LoD skips/limits:
    if getattr(args, 'max_ts_for_lod', None) is not None:
        cmd.extend(["--max-ts-for-lod", str(args.max_ts_for_lod)])
    if getattr(args, 'max_lod_validation_seeds', None) is not None:
        cmd.extend(["--max-lod-validation-seeds", str(args.max_lod_validation_seeds)])
    if getattr(args, 'max_symbol_duration_s', None) is not None:
        cmd.extend(["--max-symbol-duration-s", str(args.max_symbol_duration_s)])
    # Forward optimization parameters if specified
    if hasattr(args, 'cal_eps_rel') and args.cal_eps_rel != 0.01:
        cmd.extend(["--cal-eps-rel", str(args.cal_eps_rel)])
    if hasattr(args, 'cal_patience') and args.cal_patience != 2:
        cmd.extend(["--cal-patience", str(args.cal_patience)])
    if hasattr(args, 'cal_min_seeds') and args.cal_min_seeds != 4:
        cmd.extend(["--cal-min-seeds", str(args.cal_min_seeds)])
    if hasattr(args, 'cal_min_samples') and args.cal_min_samples != 50:
        cmd.extend(["--cal-min-samples", str(args.cal_min_samples)])
    if hasattr(args, 'min_decision_points') and args.min_decision_points != 4:
        cmd.extend(["--min-decision-points", str(args.min_decision_points)])

    # Keep detector-window and ISI options identical across ablation branches.
    if args.decision_window_policy is not None:
        cmd.extend(["--decision-window-policy", args.decision_window_policy])
    if args.decision_window_frac is not None:
        cmd.extend(["--decision-window-frac", str(args.decision_window_frac)])
    allow_ts_exceed = getattr(args, "allow_ts_exceed", None)
    if allow_ts_exceed is True:
        cmd.append("--allow-ts-exceed")
    elif allow_ts_exceed is False:
        cmd.append("--no-allow-ts-exceed")
    if args.ts_cap_s is not None:
        cmd.extend(["--ts-cap-s", str(args.ts_cap_s)])
    if args.isi_memory_cap is not None:
        cmd.extend(["--isi-memory-cap", str(args.isi_memory_cap)])
    if args.guard_factor is not None:
        cmd.extend(["--guard-factor", str(args.guard_factor)])
    if getattr(args, 'guard_samples_cap', None) is not None:
        cmd.extend(["--guard-samples-cap", str(args.guard_samples_cap)])
    if getattr(args, 'lod_distance_timeout_s', None) is not None:
        cmd.extend(["--lod-distance-timeout-s", str(args.lod_distance_timeout_s)])
    ts_warn_only = getattr(args, "ts_warn_only", None)
    if ts_warn_only is True:
        cmd.append("--ts-warn-only")
    elif ts_warn_only is False:
        cmd.append("--no-ts-warn-only")
    if hasattr(args, 'watchdog_secs') and args.watchdog_secs != 1800:
        cmd.extend(["--watchdog-secs", str(args.watchdog_secs)])
    if hasattr(args, 'nonlod_watchdog_secs') and args.nonlod_watchdog_secs != DEFAULT_NONLOD_WATCHDOG_SECS:
        cmd.extend(["--nonlod-watchdog-secs", str(args.nonlod_watchdog_secs)])
    if hasattr(args, 'seed_timeout_retries') and args.seed_timeout_retries != DEFAULT_SEED_TIMEOUT_RETRIES:
        cmd.extend(["--seed-timeout-retries", str(args.seed_timeout_retries)])
    if hasattr(args, 'seed_timeout_restarts') and args.seed_timeout_restarts != DEFAULT_SEED_TIMEOUT_RESTARTS:
        cmd.extend(["--seed-timeout-restarts", str(args.seed_timeout_restarts)])
    if getattr(args, "guard_max_ts_explicit", False) or (hasattr(args, 'guard_max_ts') and args.guard_max_ts != 0.0):
        cmd.extend(["--guard-max-ts", str(args.guard_max_ts)])
    if getattr(args, 'lod_max_nm', None) is not None:
        cmd.extend(["--lod-max-nm", str(args.lod_max_nm)])
    if getattr(args, 'lod_distance_concurrency', None) is not None:
        cmd.extend(["--lod-distance-concurrency", str(args.lod_distance_concurrency)])
    if getattr(args, 'lod_distance_warmup_count', None) is not None:
        cmd.extend(["--lod-distance-warmup-count", str(args.lod_distance_warmup_count)])

    # Adaptive grid refinement belongs to the core sweep, not the orchestrator.
    if args.ser_refine:
        cmd.append("--ser-refine")
    if args.ser_target != 0.01:
        cmd.extend(["--ser-target", str(args.ser_target)])
    if args.ser_refine_points != 4:
        cmd.extend(["--ser-refine-points", str(args.ser_refine_points)])

    # Forward adaptive CTRL arguments
    if getattr(args, 'ctrl_auto', False):
        cmd.append("--ctrl-auto")
    if hasattr(args, 'ctrl_rho_min_abs') and args.ctrl_rho_min_abs != 0.10:
        cmd.extend(["--ctrl-rho-min-abs", str(args.ctrl_rho_min_abs)])
    if hasattr(args, 'ctrl_snr_min_gain_db') and args.ctrl_snr_min_gain_db != 0.0:
        cmd.extend(["--ctrl-snr-min-gain-db", str(args.ctrl_snr_min_gain_db)])

    # Pass logging controls through to child...
    _append_run_final_logging_flags(cmd, args)
    _append_extra_cli_args(cmd, getattr(args, "run_final_extra_args", ""))
    return cmd


def _channel_suite_specs_for_mode(mode: str) -> list[tuple[str, str, bool, list[str]]]:
    """Return physically supported channel-profile runs for a modulation mode."""
    mode_name = _canonical_mode_name(mode)
    if mode_name == "CSK":
        return [
            ("single", "single_physical", False, ["--csk-target", "DA", "--csk-dual", "off"]),
            ("dual", "dual_physical", False, ["--csk-dual", "on"]),
        ]
    if mode_name == "Hybrid":
        return [
            ("dual", "dual_physical", False, ["--csk-dual", "on"]),
        ]
    if mode_name == "MoSK":
        return [
            ("dual", "dual_physical", False, []),
        ]
    return []


def _build_channel_suite_commands(args: argparse.Namespace, modes: Sequence[str]) -> List[List[str]]:
    commands: List[List[str]] = []
    for mode in modes:
        for profile, variant, use_ctrl, extra_args in _channel_suite_specs_for_mode(mode):
            cmd = _build_run_final_cmd_for_mode(args, mode, use_ctrl, concurrent_modes=1)
            cmd.extend(["--channel-profile", profile, "--variant", variant])
            cmd.extend(extra_args)
            commands.append(cmd)
    return commands


def _clone_args_for_mode(
    args: argparse.Namespace,
    mode: str,
    use_ctrl: bool,
    shared_workers: Optional[int] = None,
    disable_isi: Optional[bool] = None,
) -> List[str]:
    """Create command line arguments for a specific mode with shared pool support."""
    child_progress = _resolve_child_progress_backend(
        args,
        concurrent_modes=1 if shared_workers is None else 2,
        inprocess_shared=bool(shared_workers is not None),
    )
    cmd = [
        sys.executable, "-u", "analysis/run_final_analysis.py",
        "--mode", mode,
        "--num-seeds", str(args.num_seeds),
        "--sequence-length", str(args.sequence_length),
        "--progress", child_progress,
        "--correlation-mode", str(getattr(args, "correlation_mode", "legacy")),
        "--target-ci", str(args.target_ci),
        "--min-ci-seeds", str(args.min_ci_seeds),
        "--lod-screen-delta", str(args.lod_screen_delta),
    ]
    if getattr(args, "_seed_base_explicit", False):
        cmd.extend(["--seed-base", str(args.seed_base)])
    if getattr(args, "config", None):
        cmd.extend(["--config", str(resolve_config_path(args.config))])
    
    # Ablation flag
    cmd.append("--with-ctrl" if use_ctrl else "--no-ctrl")
    if getattr(args, "ablation_parallel", False):
        cmd.append("--ablation-parallel")
    
    # Resume / recalibrate
    if args.resume and not args.reset:
        cmd.append("--resume")
    if args.recalibrate:
        cmd.append("--recalibrate")
    
    # ISI baseline control
    if disable_isi is None:
        disable_isi = args.baseline_isi == "off"
    if disable_isi:
        cmd.append("--disable-isi")
    else:
        cmd.append("--enable-isi")
    
    # Worker allocation (shared pool or individual)
    if shared_workers is not None:
        cmd.extend(["--max-workers", str(shared_workers)])
    elif args.max_workers is not None:
        cmd.extend(["--max-workers", str(args.max_workers)])
    
    # Performance flags
    if args.extreme_mode:
        cmd.append("--extreme-mode")
    elif args.beast_mode:
        cmd.append("--beast-mode")
    
    # Pass through all other relevant arguments...
    if args.nt_pairs:
        cmd.extend(["--nt-pairs", args.nt_pairs])
    _extend_nm_grid_flags(cmd, args)
    if args.distances:
        for dist_spec in args.distances:
            cmd.extend(["--distances", dist_spec])
    if getattr(args, "distance_sweep_nm_per_ctrl", False):
        cmd.append("--distance-sweep-nm-per-ctrl")
    if getattr(args, "device_fom_nm_per_ctrl", False):
        cmd.append("--device-fom-nm-per-ctrl")
    if args.lod_num_seeds is not None:
        cmd.extend(["--lod-num-seeds", str(args.lod_num_seeds)])
    if args.lod_seq_len is not None:
        cmd.extend(["--lod-seq-len", str(args.lod_seq_len)])
    if getattr(args, 'lod_debug', False):
        cmd.append("--lod-debug")
    if getattr(args, 'force_noise_resample', False):
        cmd.append("--force-noise-resample")
    if getattr(args, "lod_analytic_noise", False):
        cmd.append("--lod-analytic-noise")
    if getattr(args, "analytic_noise_all", False):
        cmd.append("--analytic-noise-all")
    
    # Forward adaptive CTRL arguments
    if getattr(args, 'ctrl_auto', False):
        cmd.append("--ctrl-auto")
    if hasattr(args, 'ctrl_rho_min_abs') and args.ctrl_rho_min_abs != 0.10:
        cmd.extend(["--ctrl-rho-min-abs", str(args.ctrl_rho_min_abs)])
    if hasattr(args, 'ctrl_snr_min_gain_db') and args.ctrl_snr_min_gain_db != 0.0:
        cmd.extend(["--ctrl-snr-min-gain-db", str(args.ctrl_snr_min_gain_db)])

    if getattr(args, 'store_calibration_stats', False):
        cmd.append("--store-calibration-stats")

    _append_run_final_logging_flags(cmd, args)
    _append_extra_cli_args(cmd, getattr(args, "run_final_extra_args", ""))
    return cmd

def _child_max_workers(args: argparse.Namespace, num_modes: int = 1) -> Optional[int]:
    """
    Calculate optimal worker allocation when running modes concurrently.
    Returns None to use default behavior, or specific worker count for load balancing.
    """
    num_modes = max(1, int(num_modes))
    ablation_factor = 1
    if getattr(args, "ablation_total_worker_budget", False):
        ablation_factor = max(1, int(getattr(args, "_concurrent_ablation_branches", 1) or 1))
    divisor = max(1, num_modes * ablation_factor)

    if divisor <= 1:
        return args.max_workers  # Single mode - pass through user's setting (None or specified)
    
    # For concurrent modes, calculate split
    if args.max_workers is not None:
        # User specified - split their value
        workers_per_mode = max(1, args.max_workers // divisor)
    else:
        # Auto-detect and split
        import psutil
        total = psutil.cpu_count(logical=True) or os.cpu_count() or 16
        workers_per_mode = max(1, (total - 2) // divisor)  # Reserve some for OS
    
    return workers_per_mode


def _merge_variant_label(base: str, suffix: str) -> str:
    base_clean = (base or "").strip()
    suffix_clean = (suffix or "").strip().lstrip("_")
    if not suffix_clean:
        return base_clean
    if not base_clean:
        return suffix_clean
    return f"{base_clean}_{suffix_clean}"


def _apply_variant_suffix(cmd: List[str], suffix: str) -> None:
    if not suffix:
        return
    token = suffix.strip().lstrip("_")
    if not token:
        return
    try:
        idx = cmd.index("--variant")
    except ValueError:
        cmd.extend(["--variant", token])
        return
    if idx + 1 >= len(cmd):
        cmd.append(token)
        return
    cmd[idx + 1] = _merge_variant_label(cmd[idx + 1], token)


def _append_extra_cli_args(cmd: List[str], raw_args: str | None) -> None:
    if not raw_args:
        return
    cmd.extend(split_cli_tokens(raw_args))


def _append_run_final_logging_flags(cmd: List[str], args: argparse.Namespace) -> None:
    if getattr(args, 'no_log', False):
        cmd.append("--no-log")
    else:
        cmd.extend(["--logdir", str(getattr(args, 'logdir', project_root / "results" / "logs"))])
        if getattr(args, 'fsync_logs', False):
            cmd.append("--fsync-logs")
        if getattr(args, "transcript_dir", None):
            cmd.extend(["--transcript-dir", str(getattr(args, "transcript_dir"))])
        if getattr(args, "no_transcript", False):
            cmd.append("--no-transcript")


def _resolve_child_progress_backend(
    args: argparse.Namespace,
    *,
    concurrent_modes: int = 1,
    inprocess_shared: bool = False,
) -> str:
    if inprocess_shared:
        return "none"
    if args.progress == "gui":
        return "gui"
    if getattr(args, "ablation_parallel", False) or (concurrent_modes and concurrent_modes > 1):
        return "inline"
    return args.progress


def _apply_run_final_extra_arg_overrides(
    namespace: argparse.Namespace,
    raw_args: str | None,
    parse_arguments_fn: Any,
) -> None:
    if not raw_args:
        return
    tokens = split_cli_tokens(raw_args)
    if not tokens:
        return
    defaults = parse_arguments_fn([])
    overrides = parse_arguments_fn(tokens)
    for attr, value in vars(overrides).items():
        if getattr(defaults, attr, None) != value:
            setattr(namespace, attr, value)


def _sync_run_final_derived_args(namespace: argparse.Namespace) -> None:
    """Rebuild derived run_final_analysis fields after cloning a master namespace."""
    raw_distance_specs = getattr(namespace, "distances", None) or []
    namespace.distances = [str(spec).strip() for spec in raw_distance_specs if str(spec).strip()]
    namespace.distances_by_mode = selection.parse_distance_overrides(namespace.distances)

    cli_nm_overrides: Dict[str, List[int]] = {}
    global_nm_spec = str(getattr(namespace, "nm_grid", "") or "").strip()
    if global_nm_spec:
        cli_nm_overrides["__global__"] = selection.parse_nm_grid_spec(global_nm_spec)
    for attr, mode_name in (
        ("nm_grid_mosk", "MoSK"),
        ("nm_grid_csk", "CSK"),
        ("nm_grid_hybrid", "Hybrid"),
    ):
        nm_spec = str(getattr(namespace, attr, "") or "").strip()
        if nm_spec:
            cli_nm_overrides[selection.canonical_mode_name(mode_name)] = selection.parse_nm_grid_spec(nm_spec)
    namespace.cli_nm_overrides = cli_nm_overrides


def _hydrate_run_final_namespace(
    namespace: argparse.Namespace,
    parse_arguments_fn: Any,
) -> None:
    """Fill child-parser defaults and derived fields for in-process shared-pool runs."""
    defaults = parse_arguments_fn([])
    for attr, value in vars(defaults).items():
        if not hasattr(namespace, attr):
            setattr(namespace, attr, value)
    _sync_run_final_derived_args(namespace)


def _apply_preset_config(args: argparse.Namespace, parser: argparse.ArgumentParser, cli_argv: Sequence[str]) -> None:
    if not args.preset:
        return

    explicit_modes = _cli_flag_present("--modes", cli_argv)
    explicit_ablation = _cli_flag_present("--ablation", cli_argv)
    explicit_parallel_modes = _cli_flag_present("--parallel-modes", cli_argv)
    explicit_lod_seq_len = _cli_flag_present("--lod-seq-len", cli_argv)
    explicit_lod_validate_seq_len = _cli_flag_present("--lod-validate-seq-len", cli_argv)
    explicit_lod_distance_concurrency = _cli_flag_present("--lod-distance-concurrency", cli_argv)

    def _set_if_default(field: str, value: Any) -> None:
        """Only override if the user left it at the parser default."""
        try:
            if getattr(args, field) == parser.get_default(field):
                setattr(args, field, value)
        except Exception:
            pass

    def _apply_ieee_base(lock_modes: bool = True) -> None:
        _set_if_default("num_seeds", 50)
        _set_if_default("sequence_length", 2000)
        _set_if_default("target_ci", 0.004)
        _set_if_default("lod_screen_delta", 1e-3)
        _set_if_default("nonlod_watchdog_secs", DEFAULT_NONLOD_WATCHDOG_SECS)
        _set_if_default("lod_num_seeds", "<=100:6,<=150:8,>150:10")
        _set_if_default("lod_seq_len", 250)
        _set_if_default("lod_validate_seq_len", None)
        _set_if_default("analytic_lod_bracket", True)
        _set_if_default("max_lod_validation_seeds", 12)
        _set_if_default("max_symbol_duration_s", 180.0)
        _set_if_default("min_ci_seeds", 8)

        if not args.distances:
            cfg_specs = _distance_cli_specs_from_config()
            if cfg_specs:
                args.distances = cfg_specs

        if lock_modes and not explicit_modes:
            args.modes = "all"
        if not explicit_ablation:
            args.ablation = "both"
        _set_if_default("channel_suite", True)
        modes_value = getattr(args, "modes", "") or ""
        if isinstance(modes_value, str) and modes_value.lower() in ("csk", "all"):
            _set_if_default("csk_baselines", True)
        _set_if_default("validate_theory", True)
        _set_if_default("baseline_isi", "off")
        _set_if_default("studies", "sensitivity,capacity")

        if args.max_workers is None and not args.extreme_mode and not args.beast_mode:
            args.extreme_mode = True

    if args.preset == "verify":
        _set_if_default("num_seeds", 4)
        _set_if_default("sequence_length", 200)
        _set_if_default("target_ci", 0.02)
        _set_if_default("min_ci_seeds", 4)
        _set_if_default("lod_screen_delta", 1e-3)
        if not explicit_parallel_modes and not explicit_modes:
            _set_if_default("parallel_modes", 3)
        if not explicit_ablation:
            args.ablation = "on"

        mode_desc = "All modes" if not explicit_modes else f"Modes: {args.modes}"
        ablation_desc = {
            "on": "CTRL only",
            "off": "No-CTRL only",
            "both": "Both CTRL branches",
        }.get(str(args.ablation), f"Ablation: {args.ablation}")
        print("🔧 Verify preset applied: fast sanity check configuration")
        print(f"   • Seeds: {args.num_seeds}, Sequences: {args.sequence_length}")
        print(f"   • Target CI: {args.target_ci}, Parallel modes: {args.parallel_modes}")
        print(f"   • {ablation_desc}, {mode_desc}, Aggressive screening")

    elif args.preset == "ieee":
        _apply_ieee_base(lock_modes=True)

        print("🏆 IEEE preset applied: high-confidence analysis configuration")
        print(f"   • Seeds: {args.num_seeds}, Sequences: {args.sequence_length}")
        lod_seeds_display = getattr(args, "lod_num_seeds", "8")
        if isinstance(lod_seeds_display, str) and ("," in lod_seeds_display or ":" in lod_seeds_display):
            lod_seeds_display = f"{lod_seeds_display} (rule)"
        print(f"   • LoD search: {lod_seeds_display} × {getattr(args, 'lod_seq_len', 250)} symbols")
        print(f"   • Target CI: {args.target_ci}, Modes: {args.modes or 'all'}, Ablation: {args.ablation}")
        print(f"   • Performance: {'extreme-mode' if args.extreme_mode else 'default'}")

    elif args.preset == "production":
        _apply_ieee_base(lock_modes=False)
        _set_if_default("progress", "rich")
        _set_if_default("allow_ts_exceed", True)
        _set_if_default("lod_distance_timeout_s", 0.0)
        _set_if_default("watchdog_secs", 0)
        _set_if_default("nonlod_watchdog_secs", DEFAULT_NONLOD_WATCHDOG_SECS)
        _set_if_default("ts_warn_only", True)
        if not explicit_lod_seq_len:
            args.lod_seq_len = 600
        if not explicit_lod_validate_seq_len:
            args.lod_validate_seq_len = 1000
        if not explicit_lod_distance_concurrency:
            args.lod_distance_concurrency = 16
        if not (getattr(args, "lod_analytic_noise", False) or getattr(args, "analytic_noise_all", False)):
            if getattr(args, "max_symbol_duration_s", None) in (None, 180.0):
                args.max_symbol_duration_s = 0.0
            args.store_calibration_stats = True

        search_len = getattr(args, "lod_seq_len", 250)
        validate_len = getattr(args, "lod_validate_seq_len", None)
        validate_display = validate_len if validate_len is not None else "full"
        print("🚀 Production preset applied: batch run configuration")
        print(f"   • Seeds: {args.num_seeds}, Sequences: {args.sequence_length}, Progress: {args.progress}")
        print(f"   • LoD search: {search_len} → validate {validate_display}, concurrency {args.lod_distance_concurrency}")
        print(f"   • Timeouts: per-distance {args.lod_distance_timeout_s}s, watchdog {args.watchdog_secs}s, non-LoD watchdog {args.nonlod_watchdog_secs}s, max Ts {args.max_symbol_duration_s}s")
        print(f"   • Flags: allow-ts-exceed={args.allow_ts_exceed}, ts-warn-only={args.ts_warn_only}, ser-refine={args.ser_refine}")


def _ts_parallel_performance_mode(args: argparse.Namespace) -> str:
    if getattr(args, "extreme_mode", False):
        return "extreme"
    if getattr(args, "beast_mode", False):
        return "beast"
    if getattr(args, "max_workers", None) is not None:
        return "custom"
    return "normal"


def _resolve_ts_parallel(args: argparse.Namespace, supported_stages: Set[int]) -> None:
    raw_value = getattr(args, "ts_parallel", 1)
    if "auto" != str(raw_value).strip().lower():
        args.ts_parallel = int(raw_value)
        return

    if 9 not in supported_stages:
        args.ts_parallel = 1
        return

    try:
        profile = detect_cpu_profile()
    except Exception:
        profile = None
    args.ts_parallel = recommended_stage9_ts_parallel(
        profile,
        _ts_parallel_performance_mode(args),
        custom_workers=getattr(args, "max_workers", None),
    )


def build_argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MC-BRIDGE receiver-analysis pipeline", allow_abbrev=False)
    p.add_argument("--version", action="version", version=f"MC-BRIDGE {__version__}")
    p.add_argument("--progress", choices=["gui", "rich", "tqdm", "none"], default="rich")
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to the YAML configuration to use instead of config/default.yaml.",
    )
    p.add_argument("--resume", action="store_true", help="Resume completed steps")
    p.add_argument("-preset", "--preset", choices=["ieee", "verify", "production"], help="Apply preset configurations (ieee: high-confidence analysis, verify: fast sanity, production: long-run batch)")
    p.add_argument("--num-seeds", type=int, default=20)
    p.add_argument(
        "--seed-base",
        type=int,
        default=2026,
        help="Base seed for deterministic Monte Carlo seed generation (default: 2026).",
    )
    p.add_argument("--sequence-length", type=int, default=1000)
    p.add_argument("--recalibrate", action="store_true", help="Force recalibration (ignore JSON cache)")
    p.add_argument("--freeze-calibration", action="store_true",
                   help="Reuse baseline detector thresholds/noise during sweeps (pass-through).")
    p.add_argument("--baseline-isi", choices=["off", "on"], default="off",
                help="ISI state for baseline SER/LoD sweeps; ISI trade-off always runs ON.")
    p.add_argument("--enable-isi", action="store_true",
                   help="Enable ISI for baseline sweeps (required for --isi-ablation on/both).")
    p.add_argument("--isi-ablation", choices=["off", "on", "both"], default=None,
                   help="Run ISI off/on or both across sweeps (default: off unless --enable-isi).")
    p.add_argument("--isi-parallel", action="store_true",
                   help="Run ISI on/off concurrently when --isi-ablation=both.")
    p.add_argument("--ts-parallel", type=_ts_parallel_arg, default="auto",
                   help="Parallelize Stage-9 Ts sweeps across variants; use 'auto' for CPU-aware sizing (default: auto).")
    p.add_argument("--shared-pool", action="store_true", dest="shared_pool",
                help="Run modes in shared process pool for maximum utilization")
    p.add_argument(
        "--share-ablation-workers",
        action="store_true",
        dest="share_ablation_workers",
        help="When CTRL-on/off branches run in parallel, execute them in-process so both branches share one worker pool.",
    )
    p.add_argument(
        "--ablation-total-worker-budget",
        action="store_true",
        dest="ablation_total_worker_budget",
        help="Treat --max-workers as a total budget across concurrent CTRL branches instead of per branch.",
    )
    # Modes
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["MoSK", "CSK", "Hybrid", "all", "ALL"],
        default=None,
        help="Run multiple modes (e.g., --modes CSK Hybrid); use all/* for every mode.",
    )
    p.add_argument("--parallel-modes", type=int, default=1,
                   help="Run modes concurrently within each ablation run (e.g., 3 for all three)")
    # Quick-stage execution (Stage references mirror maintenance_suite)
    #   Stage 1  - SER vs Nm
    #   Stage 2  - LoD vs distance + SER/SNR sweep
    #   Stage 3  - Device FoM sweeps
    #   Stage 4  - Guard frontier / ISI trade-off
    #   Stage IDs 5--7 are reserved and not part of the public runtime.
    #   Stage 8  - Sensitivity sweeps
    #   Stage 9  - Ts sweeps (SNR/SER vs Ts)
    #   Stage 10 - Information-retention analysis
    #   Stage 11 - Hybrid multidimensional benchmarks
    #   Stage 12 - Hybrid HDS grid
    p.add_argument(
        "--run-stages",
        type=str,
        default="all",
        help="Comma-separated registered stage list (or 'all'); stage IDs 5-7 are reserved.",
    )
    # CTRL ablation controller
    p.add_argument("--ablation", choices=["both", "on", "off"], default="both",
                   help="Run with CTRL (on), without CTRL (off), or both (default)")
    p.add_argument("--ablation-parallel", action="store_true",
                   help="Launch CTRL-on and CTRL-off runs concurrently (use with care)")
    # Device and analysis options
    p.add_argument("--realistic-onsi", action="store_true",
                   help="Use cached simulation noise for ONSI calculation in hybrid benchmarks")
    p.add_argument("--nt-pairs", type=str, default="",
                    help="Comma-separated NT pairs for CSK sweeps, e.g. DA-5HT,DA-DA")
    p.add_argument("--csk-baselines", action="store_true",
                   help="Generate CSK single/dual baseline sweeps and comparison plots.")
    p.add_argument("--channel-suite", action="store_true",
                   help="Run physical channel baselines (single-channel DA and dual-channel DA+SERO).")
    p.add_argument("--validate-theory", action="store_true",
                   help="Run analytic BER/SEP and diffusion validation figure scripts.")
    p.add_argument("--nm-grid", type=str, default="",
                   help="Global Nm values for SER sweeps (pass-through to run_final_analysis).")
    p.add_argument("--nm-grid-mosk", type=str, default="",
                   help="Nm grid override for MoSK only.")
    p.add_argument("--nm-grid-csk", type=str, default="",
                   help="Nm grid override for CSK only.")
    p.add_argument("--nm-grid-hybrid", type=str, default="",
                   help="Nm grid override for Hybrid only.")
    p.add_argument("--extreme-mode", action="store_true", help="Pass through to run_final_analysis (max P-core threads)")
    p.add_argument("--beast-mode", action="store_true", help="Pass through to run_final_analysis (P-cores minus margin)")
    p.add_argument("--max-workers", type=int, default=None, help="Override worker count in run_final_analysis")
    p.add_argument(
        "--point-workers",
        type=int,
        default=0,
        help="Stage 8 only: parallel point workers for sensitivity sweeps (pass-through).",
    )
    p.add_argument("--store-calibration-stats", action="store_true",
                   help="Forward to analysis runner to persist full calibration statistics.")
    p.add_argument(
        "--correlation-mode",
        type=correlation_mode_arg,
        choices=CORRELATION_MODE_CHOICES,
        default="legacy",
        help=(
            "Correlation policy passed to child runs. fixed-rho/legacy uses YAML/config rho values; "
            "calibration-rho/measured is an explicit robustness "
            "mode that records raw measured rho values but runs with calibration-applied/fallback rho values."
        ),
    )
    
    # Detector-window and ISI controls are passed through to core stages.
    p.add_argument("--decision-window-policy", choices=["fixed", "fraction_of_Ts", "full_Ts"], default=None,
                   help="Override decision window policy (default: use YAML config)")
    p.add_argument("--decision-window-frac", type=float, default=None,
                   help="Decision window fraction for fraction_of_Ts policy (0.1-1.0)")
    p.add_argument(
        "--allow-ts-exceed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override whether Ts may exceed limits during LoD sweeps.",
    )
    p.add_argument("--ts-cap-s", type=float, default=None,
                   help="Symbol period cap in seconds (0 = no cap)")
    p.add_argument("--isi-memory-cap", type=int, default=None,
                   help="ISI memory cap in symbols (0 = no cap)")
    p.add_argument("--guard-factor", type=float, default=None,
                   help="Override guard factor g in Ts=(1+g)*t95 (g > -1).")
    p.add_argument("--guard-samples-cap", type=float, default=None,
                   help="Per-seed sample cap for guard sweeps (0 disables cap)")
    p.add_argument("--lod-skip-retry", action="store_true",
                   help="On resume, do not retry LoD distances that previously failed (keep NaN).")
    p.add_argument("--force-noise-resample", action="store_true",
                   help="Force rerunning zero-signal noise sweeps even if resume cache exists.")
    p.add_argument(
        "--lod-analytic-noise",
        action="store_true",
        help="Force analytic noise during LoD sweeps (pass-through).",
    )
    p.add_argument(
        "--analytic-noise-all",
        action="store_true",
        help="Force analytic noise for zero-signal and LoD stages (pass-through).",
    )
    
    # ------ SER auto-refine near target SER ------
    p.add_argument("--ser-refine", action="store_true",
                   help="After coarse SER vs Nm sweep, auto-run a few Nm points that bracket the target SER.")
    p.add_argument("--ser-target", type=float, default=0.01,
                   help="Target SER for auto-refine (default: 0.01).")
    p.add_argument("--ser-refine-points", type=int, default=4,
                   help="How many log-spaced Nm points to add between the bracketing Nm pair (default: 4).")
    
    # Stage-13 tuning pass-through
    p.add_argument("--target-ci", type=float, default=0.0,
                   help="Stop adding seeds once Wilson 95%% CI half-width <= target; 0 disables (pass-through)")
    p.add_argument("--min-ci-seeds", type=int, default=6,
                   help="Minimum seeds before CI stopping can trigger (pass-through)")
    p.add_argument("--lod-screen-delta", type=float, default=1e-4,
                   help="Hoeffding screening significance for LoD binary search (pass-through)")
    p.add_argument(
        "--distances",
        action="append",
        default=None,
        metavar="MODE=LIST",
        help=("Comma-separated distance grid in um for LoD (pass-through). Example: --distances MoSK=25,35,45 --distances CSK=15,25"),
    )
    p.add_argument(
        "--distance-sweep-nm-per-ctrl",
        action="store_true",
        help="Use legacy per-CTRL LoD anchor Nm for SER/SNR vs distance (pass-through).",
    )
    p.add_argument(
        "--device-fom-nm-per-ctrl",
        action="store_true",
        help="Use legacy per-CTRL LoD anchor Nm for Device FoM sweeps (pass-through).",
    )
    p.add_argument("--lod-num-seeds", type=str, default=None,
                help=("LoD seed schedule. N | min,max | rules like "
                        "'<=100:6,<=150:8,>150:10' (pass-through)"))
    p.add_argument("--lod-seq-len", type=int, default=None,
                help="Override sequence_length during LoD search only (pass-through)")
    p.add_argument("--lod-validate-seq-len", type=int, default=None,
                help="Override sequence_length during final LoD validation only (pass-through)")
    p.add_argument("--analytic-lod-bracket", action="store_true",
                help="Use Gaussian SER approximation for tighter LoD bracketing (pass-through)")
    p.add_argument("--lod-debug", action="store_true",
                help="Enable verbose LoD diagnostics (writes debug logs)")
    p.add_argument("--max-lod-validation-seeds", type=int, default=None,
                help="Cap #seeds for final LoD validation (pass-through)")
    p.add_argument("--max-symbol-duration-s", type=float, default=None,
                help="Skip LoD when dynamic Ts exceeds this (seconds; pass-through)")
    p.add_argument("--max-ts-for-lod", type=float, default=None,
                help="Optional Ts cutoff to skip LoD at a distance (pass-through)")
    p.add_argument("--lod-distance-timeout-s", type=float, default=7200.0,
                help="Per-distance time budget during LoD analysis. <=0 disables timeout (pass-through)")
    p.add_argument(
        "--ts-warn-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override warning-only handling for long Ts instead of skipping (pass-through).",
    )
    p.add_argument("--watchdog-secs", type=int, default=1800,
                   help="Soft timeout for seed completion before retry hint (default: 1800s/30min; pass-through)")
    p.add_argument("--nonlod-watchdog-secs", type=int, default=DEFAULT_NONLOD_WATCHDOG_SECS,
                   help="Timeout for non-LoD sweeps (default: 14400s/4h; pass-through).")
    p.add_argument("--seed-timeout-retries", type=int, default=DEFAULT_SEED_TIMEOUT_RETRIES,
                   help="Watchdog expirations for a seed before restarting the worker pool (pass-through).")
    p.add_argument("--seed-timeout-restarts", type=int, default=DEFAULT_SEED_TIMEOUT_RESTARTS,
                   help="Maximum pool restarts triggered by a single seed before aborting (pass-through).")
    p.add_argument("--guard-max-ts", type=float, default=0.0,
                   help="Cap guard-factor sweeps when symbol period exceeds this many seconds (0 disables; pass-through).")
    p.add_argument("--lod-max-nm", type=int, default=None,
                help="Upper bound for Nm during LoD search (default: pipeline.lod_nm_max of the "
                     "configuration, else 1000000; pass-through)")
    # Optimization tuning (pass-through to run_final_analysis.py)
    p.add_argument("--cal-eps-rel", type=float, default=0.01,
                   help="Adaptive calibration convergence threshold (pass-through)")
    p.add_argument("--cal-patience", type=int, default=2,
                   help="Calibration patience before stopping (pass-through)")
    p.add_argument("--cal-min-seeds", type=int, default=4,
                   help="Minimum seeds before early stopping (pass-through)")
    p.add_argument("--cal-min-samples", type=int, default=50,
                   help="Minimum samples per class for stable thresholds (pass-through)")
    p.add_argument("--min-decision-points", type=int, default=4,
                   help="Minimum time points for window guard (pass-through)")
    p.add_argument("--studies", type=str, default="",
                   help="Comma list from {sensitivity,capacity}. Empty = none.")
    p.add_argument("--lod-distance-concurrency", type=int, default=8,
                help="How many distances to run concurrently in LoD sweep (default: 8).")
    p.add_argument("--lod-distance-warmup-count", type=int, default=0,
                help="Run the first N LoD distances serially to seed history warm-starts (default: 0).")
    # Reset
    p.add_argument(
        "--reset",
        nargs="?",
        choices=["cache", "all"],
        const="all",
        help="Reset simulator state. 'cache' removes caches/state only; 'all' (default) removes results/*"
    )
    # Logging
    p.add_argument("--logdir", default=str(project_root / "results" / "logs"),
                   help="Directory for log files")
    p.add_argument("--no-log", action="store_true",
                   help="Disable file logging")
    p.add_argument("--fsync-logs", action="store_true",
                   help="Force fsync on each write")
    p.add_argument(
        "--transcript-dir",
        default=None,
        help="Directory for diagnostic transcript sidecars (default: <logdir>/transcripts).",
    )
    p.add_argument(
        "--no-transcript",
        action="store_true",
        help="Disable diagnostic transcript/raw/event sidecars.",
    )
    p.add_argument("--inhibit-sleep", action="store_true",
                   help="Prevent the OS from sleeping while the pipeline runs")

    # Maintenance & cache management
    p.add_argument(
        "--maintenance-dry-run",
        action="store_true",
        help="Preview maintenance actions without deleting files.",
    )
    p.add_argument(
        "--maintenance-log",
        type=str,
        default=None,
        help="Path for maintenance log output (default: results/logs/maintenance.log). Use 'none' or '-' to disable logging.",
    )
    stage_help = ", ".join(f"{sid}:{info.name}" for sid, info in STAGE_REGISTRY.items())
    list_help = ", ".join(AVAILABLE_LIST_CATEGORIES)
    p.add_argument(
        "--list-maintenance",
        nargs="+",
        choices=AVAILABLE_LIST_CATEGORIES,
        metavar="CATEGORY",
        help=f"List maintenance resources (choices: {list_help}).",
    )
    p.add_argument(
        "--list-stages",
        action="store_true",
        help="Show maintenance stage numbering and descriptions.",
    )
    p.add_argument(
        "--maintenance-only",
        action="store_true",
        help="Run maintenance actions then exit without executing the master workflow.",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompts for destructive maintenance actions.",
    )
    p.add_argument(
        "--clear-threshold-cache",
        nargs="*",
        metavar="MODE",
        default=None,
        help="Clear cached threshold JSON files (optionally filtered by MODE).",
    )
    p.add_argument(
        "--clear-lod-state",
        nargs="*",
        metavar="SPEC",
        default=None,
        help="Clear LoD caches/state. SPEC formats: 'all', 'mode', 'mode:distance', 'distance'.",
    )
    p.add_argument(
        "--clear-seed-cache",
        nargs="*",
        metavar="SWEEP",
        default=None,
        help="Clear cached seed payloads (e.g., 'lod_search', 'ser_vs_nm'). Use without values to clear all sweeps.",
    )
    p.add_argument(
        "--clear-distance",
        nargs="+",
        type=float,
        metavar="DIST",
        help="Remove LoD results for the given distance(s) in micrometres.",
    )
    p.add_argument(
        "--clear-nm",
        nargs="+",
        type=float,
        metavar="NM",
        help="Remove SER vs Nm data for the specified molecule counts.",
    )
    p.add_argument(
        "--reset-stage",
        nargs="+",
        metavar="STAGE",
        help=f"Reset entire stages/sweeps by number or alias ({stage_help}).",
    )
    p.add_argument(
        "--clear-run-state",
        nargs="+",
        metavar="STEP",
        help="Remove selected step(s) from run_master_state.json (resume metadata).",
    )
    p.add_argument(
        "--nuke-results",
        action="store_true",
        help="Delete the entire results/ directory before running the master workflow.",
    )
    
    # Adaptive CTRL control (pass-through)
    p.add_argument("--ctrl-auto", action="store_true",
                   help="Enable adaptive CTRL on/off (pass-through)")
    p.add_argument("--ctrl-rho-min-abs", type=float, default=0.10,
                   help="Minimum correlation threshold for CTRL (pass-through)")
    p.add_argument("--ctrl-snr-min-gain-db", type=float, default=0.0,
                   help="Minimum SNR gain for CTRL (pass-through)")
    
    p.add_argument("--keep-display-on", action="store_true",
                   help="Also keep the display awake (Windows/macOS)")
    p.add_argument(
        "--run-final-extra-args",
        type=str,
        default="",
        help="Raw extra CLI arguments appended to each run_final_analysis.py invocation.",
    )
    for stage_id in sorted(stage_id for stage_id in STAGE_BY_ID if not is_core_stage(stage_id)):
        p.add_argument(
            f"--stage{stage_id}-extra-args",
            type=str,
            default="",
            help=f"Raw extra CLI arguments appended to the subprocesses launched by Stage {stage_id}.",
        )
    return p


def finalize_execution_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    cli_argv: Sequence[str],
) -> argparse.Namespace:
    """Normalize parsed master-runner arguments without execution side effects."""
    args._seed_base_explicit = _cli_flag_present("--seed-base", cli_argv)
    try:
        stage_selection = _parse_stage_selection(getattr(args, "run_stages", "all"))
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if int(getattr(args, "seed_base", 2026)) < 0:
        raise ValueError("--seed-base must be a non-negative integer.")
    args.correlation_mode = normalize_correlation_mode(getattr(args, "correlation_mode", "legacy"))

    supported_stages = {stage for stage in stage_selection if stage in STAGE_BY_ID}
    if not supported_stages:
        raise ValueError("No stages selected (--run-stages).")

    args._run_stage_set = supported_stages
    args.run_stages = ",".join(str(stage) for stage in sorted(stage_selection))
    data_stage_tokens = [str(stage) for stage in (1, 2, 12, 3, 4) if stage in supported_stages]
    args._run_stage_spec_data = ",".join(data_stage_tokens)

    if args.distances is None:
        args.distances = []
    else:
        args.distances = [spec for spec in args.distances if spec]

    if args.distances:
        try:
            if supported_stages & {1, 2, 3, 4, 12}:
                selection.parse_distance_overrides(args.distances)
            else:
                selection.parse_distance_overrides_float(args.distances)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    for attr, flag in (
        ("nm_grid", "--nm-grid"),
        ("nm_grid_mosk", "--nm-grid-mosk"),
        ("nm_grid_csk", "--nm-grid-csk"),
        ("nm_grid_hybrid", "--nm-grid-hybrid"),
    ):
        nm_spec = str(getattr(args, attr, "") or "").strip()
        if not nm_spec:
            continue
        try:
            selection.parse_nm_grid_spec(nm_spec)
        except ValueError as exc:
            raise ValueError(f"Invalid {flag} format: {exc}") from exc

    _apply_preset_config(args, parser, cli_argv)
    _resolve_ts_parallel(args, supported_stages)

    try:
        modes_list = _parse_modes_list(args.modes)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if not modes_list:
        legacy_mode = getattr(args, "mode", None)
        if legacy_mode:
            modes_list = ["MoSK", "CSK", "Hybrid"] if legacy_mode == "ALL" else [legacy_mode]
        else:
            modes_list = ["MoSK", "CSK", "Hybrid"]
    args._modes_list = modes_list
    if set(modes_list) == {"MoSK", "CSK", "Hybrid"} and len(modes_list) == 3:
        args.modes = "all"
    elif len(modes_list) == 1:
        args.modes = modes_list[0]
    else:
        args.modes = ",".join(modes_list)

    if args.baseline_isi == "on":
        args.enable_isi = True
    elif args.enable_isi:
        args.baseline_isi = "on"

    isi_ablation = args.isi_ablation
    if isi_ablation is None:
        isi_ablation = "on" if args.enable_isi else "off"
    if isi_ablation in ("on", "both") and not args.enable_isi:
        raise ValueError("--isi-ablation on/both requires --enable-isi.")
    args.isi_ablation = isi_ablation
    return args


def resolve_launch_state_from_cli_argv(cli_argv: Sequence[str]) -> Dict[str, Any]:
    """Resolve a run_master-style CLI into the exact resume-state header."""
    parser = build_argument_parser()
    args = parser.parse_args(list(cli_argv))
    finalize_execution_args(args, parser, list(cli_argv))
    return _build_run_state_header(args, cli_argv=cli_argv)


@no_type_check
def main() -> None:  # pyright: ignore[reportGeneralTypeIssues]
    p = build_argument_parser()

    args = p.parse_args()
    if getattr(args, "config", None):
        os.environ["MCVD_CONFIG_PATH"] = str(resolve_config_path(args.config))
        _load_default_config.cache_clear()
    args.guard_max_ts_explicit = _cli_flag_present("--guard-max-ts", sys.argv[1:])

    if getattr(args, "reset", None):
        if args.reset == "all":
            args.nuke_results = True
        elif args.reset == "cache":
            if args.clear_seed_cache is None:
                args.clear_seed_cache = []
            if args.clear_lod_state is None:
                args.clear_lod_state = []
            if args.clear_threshold_cache is None:
                args.clear_threshold_cache = []
            args.clear_seed_cache.append("all")
            args.clear_lod_state.append("all")
            args.clear_threshold_cache.append("all")
        args.reset = None

    clear_steps = getattr(args, "clear_run_state", None)
    if clear_steps:
        try:
            if STATE_FILE.exists():
                state = json.loads(STATE_FILE.read_text())
            else:
                state = {}
        except Exception as exc:
            print(f"⚠️  Could not read resume state ({exc}); skipping --clear-run-state.")
            clear_steps = None
        if clear_steps and getattr(args, "maintenance_dry_run", False):
            # A dry run reports the steps and leaves the resume state untouched.
            for step in clear_steps:
                if state.get(step) is not None:
                    print(f"  [dry-run] would clear resume step '{step}' from run_master_state.json")
                else:
                    print(f"  [dry-run] resume step '{step}' not found in run_master_state.json")
        elif clear_steps:
            for step in clear_steps:
                removed = state.pop(step, None)
                if removed is not None:
                    print(f"Cleared resume step '{step}' from run_master_state.json.")
                else:
                    print(f"Resume step '{step}' not found in run_master_state.json.")
            _atomic_write_json(STATE_FILE, state)

    maintenance_performed = execute_maintenance_flags(args, project_root)
    if getattr(args, "maintenance_only", False):
        if not maintenance_performed:
            print("Maintenance-only flag provided but no maintenance actions were executed.")
        return

    try:
        validate_launch_config_schema(
            load_raw_config(getattr(args, "config", None)),
            source=str(resolve_config_path(getattr(args, "config", None))),
        )
    except Exception as exc:
        print(f"[error] Invalid configuration: {exc}")
        sys.exit(2)

    # Suppress CPU banner in child processes (print once at master if applicable)
    if (args.extreme_mode or args.beast_mode) and not os.environ.get(CPU_BANNER_ENV):
        os.environ[CPU_BANNER_ENV] = "1"
        print("🔥 Extreme/beast mode enabled — P-core optimization banner suppressed in child runs.")

    try:
        stage_selection = _parse_stage_selection(getattr(args, "run_stages", "all"))
    except ValueError as exc:
        print(f"[error] {exc}")
        sys.exit(2)
    supported_stages = {stage for stage in stage_selection if stage in STAGE_BY_ID}
    ignored_stages = sorted(stage_selection - supported_stages)
    if ignored_stages:
        ignored_str = ", ".join(str(stage) for stage in ignored_stages)
        print(f"⚠️  Ignoring unsupported stage(s) {ignored_str} in run_master.")
    if not supported_stages:
        print("⚠️  No stages selected (--run-stages). Nothing to do.")
        return

    # Auto-enable sleep inhibition when GUI is requested
    if args.progress == "gui":
        args.inhibit_sleep = True

    try:
        finalize_execution_args(args, p, sys.argv[1:])
    except ValueError as exc:
        print(f"[error] {exc}")
        sys.exit(2)

    # Initialize master-level logging
    if not args.no_log:
        if tee_logging_active():
            print("[log] File logging already active; reusing existing tee")
        else:
            setup_tee_logging(
                Path(args.logdir),
                prefix="run_master",
                fsync=args.fsync_logs,
                transcript_dir=Path(args.transcript_dir) if getattr(args, "transcript_dir", None) else None,
                enable_transcript=not getattr(args, "no_transcript", False),
                transcript_role="run_master",
                transcript_metadata=_build_master_transcript_metadata(args),
            )

    # Handle reset before any state is read or steps run
    if args.reset:
        print(f"⚠  Reset requested: {args.reset}. Deleting saved data under {RESULTS_DIR} ...")
        _reset_state(args.reset)

    class SleepInhibitor:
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
                        print("⚠️  Warning: Failed to restore execution state (Windows).")
            except Exception:
                pass
            try:
                if self._proc:
                    self._proc.terminate()
            except Exception:
                pass

    studies_set = {s.strip().lower() for s in (args.studies or "").split(",") if s.strip()}

    # Resolve ablation plan
    if args.ablation == "on":
        ablation_runs = [True]   # CTRL ON only
    elif args.ablation == "off":
        ablation_runs = [False]  # CTRL OFF only
    else:
        ablation_runs = [True, False]  # BOTH (default)
    args._concurrent_ablation_branches = (
        2
        if (
            getattr(args, "ablation_parallel", False)
            and len(ablation_runs) == 2
            and not getattr(args, "share_ablation_workers", False)
        )
        else 1
    )
    if getattr(args, "share_ablation_workers", False) and not (
        getattr(args, "ablation_parallel", False) and len(ablation_runs) == 2
    ):
        print("ℹ️  --share-ablation-workers has no effect unless both CTRL branches are launched in parallel.")
    if getattr(args, "ablation_total_worker_budget", False) and len(ablation_runs) < 2:
        print("ℹ️  --ablation-total-worker-budget has no effect unless both CTRL branches are selected.")
    if getattr(args, "share_ablation_workers", False) and getattr(args, "ablation_total_worker_budget", False):
        print("ℹ️  Shared CTRL worker pools already use one total worker budget across both branches.")

    mode_list = list(getattr(args, "_modes_list", []) or ["MoSK", "CSK", "Hybrid"])

    # Record immutable launch context once so all progress views agree.
    flag_list: List[str] = [
        f"--num-seeds={args.num_seeds}",
        f"--sequence-length={args.sequence_length}",
        f"--ablation={args.ablation}",
        f"--parallel-modes={args.parallel_modes}",
        f"--target-ci={args.target_ci}",
        f"--min-ci-seeds={args.min_ci_seeds}",
        f"--lod-screen-delta={args.lod_screen_delta}",
    ]
    if args.preset:
        flag_list.append(f"--preset={args.preset}")
    if getattr(args, "_seed_base_explicit", False):
        flag_list.append(f"--seed-base={args.seed_base}")
    if args.nt_pairs:
        flag_list.append(f"--nt-pairs={args.nt_pairs}")
    if getattr(args, "correlation_mode", "legacy") != "legacy":
        flag_list.append(f"--correlation-mode={args.correlation_mode}")
    if args.nm_grid:
        flag_list.append(f"--nm-grid={args.nm_grid}")
    for attr, flag in (
        ("nm_grid_mosk", "--nm-grid-mosk"),
        ("nm_grid_csk", "--nm-grid-csk"),
        ("nm_grid_hybrid", "--nm-grid-hybrid"),
    ):
        value = getattr(args, attr, "")
        if value:
            flag_list.append(f"{flag}={value}")
    if args.csk_baselines:
        flag_list.append("--csk-baselines")
    if args.channel_suite:
        flag_list.append("--channel-suite")
    if args.validate_theory:
        flag_list.append("--validate-theory")
    if args.recalibrate:
        flag_list.append("--recalibrate")
    if args.extreme_mode:
        flag_list.append("--extreme-mode")
    elif args.beast_mode:
        flag_list.append("--beast-mode")
    if args.store_calibration_stats:
        flag_list.append("--store-calibration-stats")
    if getattr(args, "enable_isi", False):
        flag_list.append("--enable-isi")
    if getattr(args, "isi_ablation", None):
        flag_list.append(f"--isi-ablation={args.isi_ablation}")
    if getattr(args, "isi_parallel", False):
        flag_list.append("--isi-parallel")
    if getattr(args, "ts_parallel", 1) and int(args.ts_parallel) > 1:
        flag_list.append(f"--ts-parallel={int(args.ts_parallel)}")
    if args.max_workers is not None:
        flag_list.append(f"--max-workers={args.max_workers}")
    if getattr(args, "share_ablation_workers", False):
        flag_list.append("--share-ablation-workers")
    if getattr(args, "ablation_total_worker_budget", False):
        flag_list.append("--ablation-total-worker-budget")
    if args.point_workers is not None:
        flag_list.append(f"--point-workers={args.point_workers}")
    if args.studies:
        flag_list.append(f"--studies={args.studies}")
    isi_flag = f"--isi-ablation={args.isi_ablation}"
    if args.isi_ablation and isi_flag not in flag_list:
        flag_list.append(isi_flag)
    if args.enable_isi and "--enable-isi" not in flag_list:
        flag_list.append("--enable-isi")
    isi_states = [False]
    if args.isi_ablation == "on":
        isi_states = [True]
    elif args.isi_ablation == "both":
        isi_states = [True, False]
    use_isi_suffix = args.isi_ablation == "both"

    session_meta = {
        "modes": mode_list,
        "progress": args.progress,
        "resume": bool(args.resume and not args.reset),
        "with_ctrl": None if len(ablation_runs) == 2 else bool(ablation_runs[0]),
        "isi": args.isi_ablation in ("on", "both"),
        "flags": flag_list,
        "stage_ids": sorted(getattr(args, "_run_stage_set", set()) or set()),
        "max_workers": args.max_workers,
        "parallel_modes": args.parallel_modes,
        "shared_pool": bool(getattr(args, "shared_pool", False)),
        "share_ablation_workers": bool(getattr(args, "share_ablation_workers", False)),
        "ablation_total_worker_budget": bool(getattr(args, "ablation_total_worker_budget", False)),
    }

    # Dynamic step plan: split simulate into per-ablation steps
    stage_set_active = getattr(args, '_run_stage_set', set(STAGE_BY_ID))
    run_data_stages = bool(stage_set_active & {1, 2, 3, 4, 12})
    run_stage8 = 8 in stage_set_active
    run_stage9 = 9 in stage_set_active
    run_stage10 = 10 in stage_set_active
    run_stage11 = 11 in stage_set_active
    explicit_run_stages = _cli_flag_present("--run-stages", sys.argv[1:])

    if not run_data_stages:
        print("[stage] Core data stages disabled via --run-stages; skipping simulation/data sweeps.")
    if not run_stage8:
        print("[stage] Stage 8 disabled via --run-stages; sensitivity sweeps skipped.")
    if not run_stage9:
        print("[stage] Stage 9 disabled via --run-stages; Ts sweeps skipped.")
    if not run_stage10:
        print("[stage] Stage 10 disabled via --run-stages; information-retention analysis skipped.")
    if not run_stage11:
        print("[stage] Stage 11 disabled via --run-stages; hybrid multidimensional benchmarks skipped.")

    step_stage_ids = {
        "study_sensitivity": (8,),
        "snr_ts": (9,),
        "snr_panels": (9,),
        "study_capacity": (10,),
        "hybrid": (11,),
        "finalize_ablation_csvs": (1, 2, 3, 4, 12),
    }

    steps: List[str] = []
    if run_data_stages:
        steps.extend(['simulate_ctrl_on' if use else 'simulate_ctrl_off' for use in ablation_runs])
        if len(ablation_runs) == 2:
            steps.append("finalize_ablation_csvs")
        if args.csk_baselines:
            steps.append('csk_baselines')
        if args.channel_suite:
            steps.append('channel_suite')
        if args.validate_theory:
            steps.append('validate_theory')

    if run_stage8 and ('sensitivity' in studies_set or explicit_run_stages):
        steps.append('study_sensitivity')

    if run_stage9:
        steps += ['snr_ts', 'snr_panels']

    if run_stage10 and ('capacity' in studies_set or explicit_run_stages):
        steps.append('study_capacity')

    if run_stage11:
        steps.append('hybrid')

    pm = ProgressManager(mode=args.progress, gui_session_meta=session_meta)
    
    # Add global stop mechanism
    master_cancelled = threading.Event()
    # Track all children to support concurrent kills
    current_processes: "set[subprocess.Popen]" = set()
    process_lock = threading.Lock()
    
    def stop_callback():
        """Called when GUI stop button is pressed."""
        print("\n🛑 GUI Stop button pressed - initiating graceful shutdown...")
        master_cancelled.set()
        
        # Terminate *all* active subprocesses
        with process_lock:
            procs = list(current_processes)
        for proc in procs:
            try:
                print(f"   → Terminating subprocess pid={getattr(proc, 'pid', '?')}")
                if os.name == "nt":
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    killpg = getattr(os, 'killpg', None)
                    if killpg and hasattr(proc, 'pid'):
                        killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
            except Exception as e:
                print(f"   ⚠️  Error terminating subprocess: {e}")
    
    # Connect stop callback to progress manager
    if hasattr(pm, 'set_stop_callback'):
        pm.set_stop_callback(stop_callback)
    else:
        print("⚠️  Stop button not available in this ProgressManager version")
    
    step_labels = {
        "study_sensitivity": "Stage 08 Sensitivity",
        "snr_ts": "Stage 09 Ts Sweeps",
        "snr_panels": "Stage 09 Summary Panels",
        "study_capacity": "Stage 10 Information Retention",
        "hybrid": "Stage 11 Hybrid Benchmarks (Experimental)",
        "finalize_ablation_csvs": "Finalize Ablation CSV Merges",
    }
    overall = pm.task(total=len(steps), description="Master Pipeline", key="overall", kind="overall")
    sub = {
        s: pm.task(
            total=1,
            description=step_labels.get(s, s.replace("_", " ").title()),
            parent="overall",
            key=("step", s),
            kind="mode",
            stage_ids=step_stage_ids.get(s),
        )
        for s in steps
    }

    state: Dict[str, Any] = (
        _load_state(args, cli_argv=sys.argv[1:])
        if args.resume and not args.reset
        else _build_run_state_header(args, cli_argv=sys.argv[1:])
    )
    if not (args.resume and not args.reset):
        previous_state: Dict[str, Any] | None = None
        if STATE_FILE.exists():
            try:
                loaded_state = json.loads(STATE_FILE.read_text())
                previous_state = loaded_state if isinstance(loaded_state, dict) else None
            except Exception:
                previous_state = None
        state = _merge_snapshot_history(state, previous_state)
    _atomic_write_json(STATE_FILE, state)
    os.environ[RUN_MASTER_FINGERPRINT_ENV] = str(state.get("_fingerprint", ""))
    launch_snapshot = state.get("_launch_snapshot", {}) if isinstance(state, dict) else {}
    if isinstance(launch_snapshot, dict):
        config_snapshot = launch_snapshot.get("config", {})
        if isinstance(config_snapshot, dict):
            os.environ[RUN_MASTER_CONFIG_SHA256_ENV] = str(config_snapshot.get("sha256", ""))
    os.environ[RUN_MASTER_PRESET_ENV] = str(args.preset or "")
    t0 = time.time()
    run_finished_successfully = False
    completion_summary_recorded = False
    summary_lock = threading.Lock()
    completion_summary: Dict[str, List[Dict[str, Any]]] = {
        "completed": [],
        "failed": [],
        "skipped": [],
        "finalized": [],
        "outputs": [],
    }

    def _summary_add(bucket: str, name: str, **payload: Any) -> None:
        record = {"name": name, "ts": time.time(), **payload}
        with summary_lock:
            completion_summary.setdefault(bucket, []).append(record)

    def _record_transcript_note(category: str, message: str, **payload: Any) -> None:
        recorder = get_active_recorder()
        if recorder is not None:
            recorder.note(category, message, **payload)

    def _record_completion_summary(status: str, message: str | None = None) -> None:
        nonlocal completion_summary_recorded
        if completion_summary_recorded:
            return
        with summary_lock:
            snapshot = {
                key: list(value)
                for key, value in completion_summary.items()
            }
        summary_payload = {
            "status": status,
            "completed": snapshot.get("completed", []),
            "failed": snapshot.get("failed", []),
            "skipped": snapshot.get("skipped", []),
            "finalized": snapshot.get("finalized", []),
            "outputs": snapshot.get("outputs", []),
            "message": message,
            "elapsed_seconds": max(0.0, time.time() - t0),
        }
        recorder = get_active_recorder()
        if recorder is not None:
            recorder.record_completion_summary(**summary_payload)
        if hasattr(pm, "record_completion_summary"):
            try:
                pm.record_completion_summary(summary_payload)
            except Exception:
                pass
        completion_summary_recorded = True

    def _complete_step(step_key: str, **payload: Any) -> None:
        _summary_add("completed", step_key, **payload)

    def _fail_step(step_key: str, **payload: Any) -> None:
        _summary_add("failed", step_key, **payload)

    def _skip_step(step_key: str, **payload: Any) -> None:
        _summary_add("skipped", step_key, **payload)

    if not run_data_stages:
        _skip_step("core_data_stages", reason="disabled_by_run_stages", stage_ids=[1, 2, 3, 4, 12])
    for stage_enabled, stage_key, stage_id in (
        (run_stage8, "stage08", 8),
        (run_stage9, "stage09", 9),
        (run_stage10, "stage10", 10),
        (run_stage11, "stage11", 11),
    ):
        if not stage_enabled:
            _skip_step(stage_key, reason="disabled_by_run_stages", stage_ids=[stage_id])

    # Initialize ctx to prevent "possibly unbound" error
    ctx = None
    shared_backend_pool_used = False
    
    try:
        ctx = SleepInhibitor() if args.inhibit_sleep else None
        if ctx and args.keep_display_on:
            setattr(ctx, "_keep_display_on", True)
        if ctx:
            ctx.__enter__()
            
        # Publish the child handle before streaming output so cancellation can
        # terminate the active process without racing startup.
        def _run_tracked(cmd: List[str], stream_label: Optional[str] = None) -> int:
            """Run a command with process tracking for stop button."""
            if master_cancelled.is_set():
                print("🛑 Run cancelled before starting")
                return 130  # Standard cancellation exit code
            
            creationflags = 0
            preexec_fn = None
            if os.name == "nt":
                creationflags = 0x00000200  # CREATE_NEW_PROCESS_GROUP
            else:
                preexec_fn = getattr(os, 'setsid', None)
            
            popen_kwargs: Dict[str, Any] = {
                "cwd": project_root,
                "creationflags": creationflags,
                "preexec_fn": preexec_fn,
            }
            popen_kwargs["env"] = _tracked_child_env(args)
            if stream_label:
                popen_kwargs.update(
                    {
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.STDOUT,
                        "text": True,
                        "encoding": "utf-8",
                        "errors": "replace",
                        "bufsize": 1,
                    }
                )
            proc = subprocess.Popen(cmd, **popen_kwargs)
            reader_thread: Optional[threading.Thread] = None
            if stream_label and proc.stdout is not None:
                reader_thread = threading.Thread(
                    target=_pump_subprocess_output,
                    args=(proc.stdout, stream_label),
                    daemon=True,
                )
                reader_thread.start()
            with process_lock:
                current_processes.add(proc)
            
            try:
                # Poll for completion or cancellation
                while proc.poll() is None:
                    if master_cancelled.is_set():
                        print("🛑 Cancelling due to stop button...")
                        try:
                            if os.name == "nt":
                                proc.send_signal(signal.CTRL_BREAK_EVENT)
                            else:
                                killpg = getattr(os, 'killpg', None)
                                if killpg and hasattr(proc, 'pid'):
                                    killpg(proc.pid, signal.SIGTERM)
                                else:
                                    proc.terminate()
                        except Exception:
                            proc.terminate()
                        return 130
                    time.sleep(0.1)  # Check every 100ms
                
                rc = proc.returncode
                if rc not in (0, 130):
                    # Surface failing exit codes so the master driver doesn't appear to "vanish"
                    try:
                        joined = " ".join(cmd)
                    except Exception:
                        joined = str(cmd)
                    print(f"[error] Subprocess exited with code {rc}: {joined}")
                return rc
                
            except KeyboardInterrupt:
                print("\n^C received — stopping child process...", flush=True)
                try:
                    if os.name == "nt":
                        proc.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        killpg = getattr(os, 'killpg', None)
                        if killpg and hasattr(proc, 'pid'):
                            killpg(proc.pid, signal.SIGTERM)
                        else:
                            proc.terminate()
                except Exception:
                    proc.terminate()
                return proc.wait()
            finally:
                if reader_thread is not None:
                    reader_thread.join(timeout=2.0)
                with process_lock:
                    current_processes.discard(proc)

        # --- Simulations per ablation state ---
        def _do_one_ablation(use_ctrl: bool) -> int:
            nonlocal shared_backend_pool_used
            if master_cancelled.is_set():
                return 130
                
            skey = "simulate_ctrl_on" if use_ctrl else "simulate_ctrl_off"
            if args.resume and state.get(skey, {}).get("done"):
                print(f"↩️  Resume: skipping {skey} (already done)")
                _skip_step(skey, reason="resume_state_done", use_ctrl=bool(use_ctrl))
                return 0
            
            # Determine which modes to run
            modes = list(mode_list)
            if use_ctrl:
                modes = [m for m in modes if m.upper() != "MOSK"]
            if not modes:
                print(f"\n🧪 Simulate ({'CTRL' if use_ctrl else 'NoCTRL'}) — modes: [] (skipped)")
                _mark_done(state, skey)
                _skip_step(skey, reason="no_modes_for_ablation", use_ctrl=bool(use_ctrl))
                return 0
            print(f"\n🧪 Simulate ({'CTRL' if use_ctrl else 'NoCTRL'}) — modes: {modes}")


            def _run_modes_for_isi_state(isi_enabled: bool) -> int:
                if master_cancelled.is_set():
                    return 130

                disable_isi = not isi_enabled
                variant_suffix = ""
                if use_isi_suffix:
                    variant_suffix = "isi_on" if isi_enabled else "isi_off"
                    print(f"   -> ISI {'ON' if isi_enabled else 'OFF'}")

                # Run per-mode children concurrently (isolated process pools)
                maxp = min(args.parallel_modes or 1, len(modes))
                rcs: List[int] = []
                shared_terminal = bool(
                    (args.ablation_parallel and len(ablation_runs) == 2)
                    or (maxp > 1 and len(modes) > 1)
                    or (args.isi_ablation == "both" and args.isi_parallel)
                )
                actual_concurrent = min(maxp, len(modes))  # How many will actually run at once
                shared_ablation_pool = bool(
                    getattr(args, "share_ablation_workers", False)
                    and getattr(args, "ablation_parallel", False)
                    and len(ablation_runs) == 2
                )
                mode_shared_pool = bool(getattr(args, "shared_pool", False) and maxp > 1 and len(modes) > 1)

                if shared_ablation_pool or mode_shared_pool:
                    if shared_ablation_pool:
                        print("  ↪︎ Shared CTRL worker pool enabled: CTRL-on/OFF branches will reuse one in-process worker pool.")
                    if mode_shared_pool:
                        print(f"  ↪︎ Shared mode pool enabled: running {len(modes)} mode(s) in one shared pool...")
                    shared_backend_pool_used = True
                    import sys
                    sys.path.insert(0, str(project_root / "analysis"))
                    import run_final_analysis as rfa    # type: ignore[import-not-found]
                    from analysis.run_final_analysis import parse_arguments as rfa_parse_args

                    if args.extreme_mode:
                        shared_workers = None
                    elif args.beast_mode:
                        shared_workers = None
                    elif args.max_workers is not None:
                        shared_workers = args.max_workers
                    else:
                        import psutil
                        total = psutil.cpu_count(logical=True) or os.cpu_count() or 16
                        shared_workers = max(1, total - 2)

                    def _run_shared_mode_labeled(
                        mode_args: argparse.Namespace,
                        mode_name: str,
                        label: str,
                    ) -> None:
                        prefix = f"[{label}] " if shared_terminal else ""
                        transcript_dir = Path(mode_args.transcript_dir) if getattr(mode_args, "transcript_dir", None) else (Path(mode_args.logdir) / "transcripts")
                        stage_set_local = getattr(mode_args, "_run_stage_set", set()) or set()
                        stage_tag_local = "_s" + "-".join(str(s) for s in sorted(stage_set_local)) if stage_set_local else ""
                        variant_local = getattr(mode_args, "variant", "") or ""
                        variant_tag_local = f"_{variant_local}" if variant_local else ""
                        stem = (
                            f"run_final_analysis_{mode_name.lower()}_"
                            f"{'wctrl' if bool(getattr(mode_args, 'use_ctrl', False)) else 'noctrl'}"
                            f"{stage_tag_local}{variant_tag_local}_{time.time_ns()}"
                        )
                        transcript_context = (
                            scoped_child_recorder(
                                stem,
                                transcript_dir=transcript_dir,
                                role="run_final_analysis",
                                metadata={
                                    "mode": mode_name,
                                    "use_ctrl": bool(getattr(mode_args, "use_ctrl", False)),
                                    "stage_ids": sorted(stage_set_local),
                                    "variant": variant_local or None,
                                    "shared_pool": True,
                                    "ablation_parallel": bool(getattr(args, "ablation_parallel", False)),
                                },
                            )
                            if not getattr(mode_args, "no_transcript", False)
                            else nullcontext()
                        )
                        with transcript_context:
                            with scoped_log_prefix(prefix):
                                rfa.run_one_mode(mode_args, mode_name)

                    inprocess_mode_workers = len(modes) if mode_shared_pool else max(1, actual_concurrent if len(modes) > 1 else 1)
                    with ThreadPoolExecutor(max_workers=inprocess_mode_workers) as tpool:
                        futs = []
                        for m in modes:
                            mode_args = argparse.Namespace()

                            for key, value in vars(args).items():
                                setattr(mode_args, key, value)

                            mode_args.mode = m
                            mode_args.modes = None
                            mode_args.parallel_modes = 1
                            mode_args.progress = _resolve_child_progress_backend(
                                args,
                                concurrent_modes=actual_concurrent if len(modes) > 1 else 1,
                                inprocess_shared=True,
                            )
                            mode_args.use_ctrl = use_ctrl
                            if use_ctrl:
                                mode_args.with_ctrl = True
                                mode_args.no_ctrl = False
                            else:
                                mode_args.with_ctrl = False
                                mode_args.no_ctrl = True

                            mode_args.disable_isi = disable_isi

                            if shared_workers is not None:
                                mode_args.max_workers = shared_workers

                            required_attrs = {
                                'progress': _resolve_child_progress_backend(
                                    args,
                                    concurrent_modes=actual_concurrent if len(modes) > 1 else 1,
                                    inprocess_shared=True,
                                ),
                                'num_seeds': getattr(args, 'num_seeds', 20),
                                'seed_base': getattr(args, 'seed_base', 2026),
                                'sequence_length': getattr(args, 'sequence_length', 1000),
                                'recalibrate': getattr(args, 'recalibrate', False),
                                'beast_mode': getattr(args, 'beast_mode', False),
                                'extreme_mode': getattr(args, 'extreme_mode', False),
                                'resume': getattr(args, 'resume', False),
                                'watchdog_secs': getattr(args, 'watchdog_secs', 1800),
                                'nonlod_watchdog_secs': getattr(args, 'nonlod_watchdog_secs', DEFAULT_NONLOD_WATCHDOG_SECS),
                                'seed_timeout_retries': getattr(args, 'seed_timeout_retries', DEFAULT_SEED_TIMEOUT_RETRIES),
                                'seed_timeout_restarts': getattr(args, 'seed_timeout_restarts', DEFAULT_SEED_TIMEOUT_RESTARTS),
                                'guard_max_ts': getattr(args, 'guard_max_ts', 0.0),
                                'target_ci': getattr(args, 'target_ci', 0.004),
                                'min_ci_seeds': getattr(args, 'min_ci_seeds', 8),
                                'lod_screen_delta': getattr(args, 'lod_screen_delta', 1e-4),
                                'run_stages': getattr(args, 'run_stages', 'all'),
                                '_run_stage_set': getattr(args, '_run_stage_set', {1, 2, 3, 4, 12}),
                                '_run_stage_spec_data': getattr(args, '_run_stage_spec_data', ''),
                                'verbose': False,
                                'isi_sweep': 'always',
                                'debug_calibration': False,
                                'csk_level_scheme': 'uniform',
                                'min_decision_points': 4,
                                'channel_profile': getattr(args, 'channel_profile', 'tri'),
                                'disable_isi': disable_isi,
                                'variant': getattr(args, 'variant', ''),
                                'nt_pairs': getattr(args, 'nt_pairs', ''),
                                'distances': getattr(args, 'distances', None),
                                'lod_num_seeds': getattr(args, 'lod_num_seeds', None),
                                'lod_seq_len': getattr(args, 'lod_seq_len', None),
                                'lod_validate_seq_len': getattr(args, 'lod_validate_seq_len', None),
                                'logdir': getattr(args, 'logdir', str(project_root / "results" / "logs")),
                                'no_log': getattr(args, 'no_log', False),
                                'fsync_logs': getattr(args, 'fsync_logs', False),
                                'transcript_dir': getattr(args, 'transcript_dir', None),
                                'no_transcript': getattr(args, 'no_transcript', False),
                                'inhibit_sleep': getattr(args, 'inhibit_sleep', False),
                                'keep_display_on': getattr(args, 'keep_display_on', False),
                                'max_ts_for_lod': getattr(args, 'max_ts_for_lod', None),
                                'max_lod_validation_seeds': getattr(args, 'max_lod_validation_seeds', 12),
                                'max_symbol_duration_s': getattr(args, 'max_symbol_duration_s', None),
                                'analytic_lod_bracket': getattr(args, 'analytic_lod_bracket', True),
                                'cal_eps_rel': getattr(args, 'cal_eps_rel', 0.01),
                                'cal_patience': getattr(args, 'cal_patience', 2),
                                'cal_min_seeds': getattr(args, 'cal_min_seeds', 4),
                                'cal_min_samples': getattr(args, 'cal_min_samples', 50),
                                'nm_grid': getattr(args, 'nm_grid', ''),
                                'nm_grid_mosk': getattr(args, 'nm_grid_mosk', ''),
                                'nm_grid_csk': getattr(args, 'nm_grid_csk', ''),
                                'nm_grid_hybrid': getattr(args, 'nm_grid_hybrid', ''),
                                'decision_window_policy': getattr(args, 'decision_window_policy', None),
                                'decision_window_frac': getattr(args, 'decision_window_frac', None),
                                'allow_ts_exceed': getattr(args, 'allow_ts_exceed', False),
                                'ts_cap_s': getattr(args, 'ts_cap_s', None),
                                'force_noise_resample': getattr(args, 'force_noise_resample', False),
                                'isi_memory_cap': getattr(args, 'isi_memory_cap', None),
                                'guard_factor': getattr(args, 'guard_factor', None),
                                'lod_distance_timeout_s': getattr(args, 'lod_distance_timeout_s', 7200.0),
                                'lod_distance_concurrency': getattr(args, 'lod_distance_concurrency', 8),
                                'lod_distance_warmup_count': getattr(args, 'lod_distance_warmup_count', 0),
                                'lod_max_nm': getattr(args, 'lod_max_nm', 1000000),
                                'ts_warn_only': getattr(args, 'ts_warn_only', False),
                                'lod_analytic_noise': getattr(args, 'lod_analytic_noise', False),
                                'analytic_noise_all': getattr(args, 'analytic_noise_all', False),
                                'ser_refine': getattr(args, 'ser_refine', False),
                                'ser_target': getattr(args, 'ser_target', 0.01),
                                'ser_refine_points': getattr(args, 'ser_refine_points', 4),
                                'correlation_mode': getattr(args, 'correlation_mode', 'legacy'),
                                'share_ablation_workers': getattr(args, 'share_ablation_workers', False),
                                'ablation_total_worker_budget': getattr(args, 'ablation_total_worker_budget', False),
                                '_concurrent_ablation_branches': getattr(args, '_concurrent_ablation_branches', 1),
                            }

                            for attr, default_value in required_attrs.items():
                                if not hasattr(mode_args, attr):
                                    setattr(mode_args, attr, default_value)

                            if variant_suffix:
                                mode_args.variant = _merge_variant_label(
                                    getattr(mode_args, "variant", ""), variant_suffix
                                )

                            _apply_run_final_extra_arg_overrides(
                                mode_args,
                                getattr(args, "run_final_extra_args", ""),
                                rfa_parse_args,
                            )
                            _hydrate_run_final_namespace(mode_args, rfa_parse_args)
                            label = _format_stream_label(
                                m,
                                use_ctrl,
                                isi_enabled=isi_enabled if use_isi_suffix else None,
                            )
                            futs.append(tpool.submit(_run_shared_mode_labeled, mode_args, m, label))

                        for f in as_completed(futs):
                            if master_cancelled.is_set():
                                for remaining in futs:
                                    remaining.cancel()
                                return 130
                            try:
                                f.result()
                                rcs.append(0)
                            except Exception as e:
                                print(f"?? Shared pool mode execution failed: {e}")
                                rcs.append(1)
                        if any(rc != 0 for rc in rcs):
                            print(f"? One or more modes failed in shared pool mode: {skey}")
                            return 1
                elif maxp > 1 and len(modes) > 1:
                    # Partition workers across concurrently scheduled modes.
                    with ThreadPoolExecutor(max_workers=maxp) as tpool:
                        futs = []
                        for m in modes:
                            cmd = _build_run_final_cmd_for_mode(
                                args, m, use_ctrl, actual_concurrent, disable_isi=disable_isi
                            )
                            if variant_suffix:
                                _apply_variant_suffix(cmd, variant_suffix)
                            label = _format_stream_label(
                                m,
                                use_ctrl,
                                isi_enabled=isi_enabled if use_isi_suffix else None,
                            )
                            print(f"  $ [{label}] {' '.join(cmd)}")
                            futs.append(tpool.submit(_run_tracked, cmd, label if shared_terminal else None))

                        for f in as_completed(futs):
                            if master_cancelled.is_set():
                                return 130
                            rc = f.result()
                            rcs.append(rc)
                            if rc == 130:
                                _safe_close_progress(pm, overall, sub, skey)
                                import sys
                                print("?? Master pipeline stopped by user")
                                sys.exit(130)
                            elif rc != 0:
                                _safe_close_progress(pm, overall, sub, skey)
                                import sys
                                sys.exit(rc)
                else:
                    # Sequential mode execution (fallback)
                    for m in modes:
                        if master_cancelled.is_set():
                            return 130
                        cmd = _build_run_final_cmd_for_mode(
                            args, m, use_ctrl, disable_isi=disable_isi
                        )
                        if variant_suffix:
                            _apply_variant_suffix(cmd, variant_suffix)
                        label = _format_stream_label(
                            m,
                            use_ctrl,
                            isi_enabled=isi_enabled if use_isi_suffix else None,
                        )
                        print(f"  $ [{label}] {' '.join(cmd)}")
                        rc = _run_tracked(cmd, label if shared_terminal else None)
                        rcs.append(rc)
                        if rc == 130:
                            print(f"?? Mode cancelled: {skey}")
                            return 130
                        elif rc != 0:
                            print(f"? Mode failed with exit code {rc}: {skey}")
                            return rc

                # All modes completed successfully
                if all(rc == 0 for rc in rcs):
                    return 0
                return 130 if any(rc == 130 for rc in rcs) else 1

            if args.isi_ablation == "both" and args.isi_parallel and getattr(args, "shared_pool", False):
                print("??  ISI parallel requested with shared pool; running sequentially.")

            if args.isi_ablation == "both" and args.isi_parallel and not getattr(args, "shared_pool", False):
                with ThreadPoolExecutor(max_workers=2) as tpool:
                    futs = {tpool.submit(_run_modes_for_isi_state, state): state for state in isi_states}
                    for fut in as_completed(futs):
                        rc = fut.result()
                        if rc == 130:
                            return 130
                        elif rc != 0:
                            return rc
            else:
                for enable_isi in isi_states:
                    rc = _run_modes_for_isi_state(enable_isi)
                    if rc == 130:
                        return 130
                    elif rc != 0:
                        return rc

            _mark_done(state, skey)
            _complete_step(skey, modes=list(modes), use_ctrl=bool(use_ctrl))
            return 0
        if run_data_stages:
            # Run ablations (check cancellation between each)
            if args.ablation_parallel and len(ablation_runs) == 2:
                # Run CTRL ON/OFF concurrently and still honor stop
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = {pool.submit(_do_one_ablation, use): use for use in ablation_runs}
                    for fut in as_completed(futs):
                        if master_cancelled.is_set():
                            # Cancel remaining futures
                            for f in futs:
                                f.cancel()
                            break
                        use = futs[fut]
                        rc = fut.result()
                        key = "simulate_ctrl_on" if use else "simulate_ctrl_off"
                        if rc == 130:  # Cancellation
                            _fail_step(key, exit_code=rc, reason="cancelled")
                            _safe_close_progress(pm, overall, sub, key)
                            print("🛑 Master pipeline stopped by user")
                            sys.exit(130)
                        elif rc != 0:
                            _fail_step(key, exit_code=rc)
                            _safe_close_progress(pm, overall, sub, key)
                            sys.exit(rc)
                        sub[key].update(1); sub[key].close(); overall.update(1)
            else:
                for use in ablation_runs:
                    if master_cancelled.is_set():
                        break
                    rc = _do_one_ablation(use)
                    key = "simulate_ctrl_on" if use else "simulate_ctrl_off"
                    if rc == 130:  # Cancellation
                        _fail_step(key, exit_code=rc, reason="cancelled")
                        _safe_close_progress(pm, overall, sub, key)
                        print("🛑 Master pipeline stopped by user")
                        sys.exit(130)
                    elif rc != 0:
                        _fail_step(key, exit_code=rc)
                        _safe_close_progress(pm, overall, sub, key)
                        sys.exit(rc)
                    sub[key].update(1); sub[key].close(); overall.update(1)

            if len(ablation_runs) == 2 and not master_cancelled.is_set():
                if shared_backend_pool_used:
                    try:
                        import analysis.core_analysis_backend as cab
                        print("\n🧹 Data stages complete; shutting down worker pool before post-data steps...")
                        cab.global_pool.shutdown()
                        shared_backend_pool_used = False
                        print("➡️  Proceeding to CSV merges, production extras, and selected post-data stages.")
                    except Exception:
                        pass
                print("\n🔗 Finalizing per-ablation CSV merges…")
                _record_transcript_note(
                    "finalize",
                    "Starting per-ablation CSV merges",
                    modes=list(mode_list),
                    stage_ids=[1, 2, 3, 4, 12],
                )
                finalized_modes: List[str] = []
                for mode in mode_list:
                    if master_cancelled.is_set():
                        break
                    merge_cmd = [sys.executable, "-u", "analysis/run_final_analysis.py",
                                 "--merge-ablation-csvs", "--mode", mode,
                                 "--correlation-mode", str(getattr(args, "correlation_mode", "legacy"))]
                    if getattr(args, "config", None):
                        merge_cmd.extend(["--config", str(resolve_config_path(args.config))])
                    _append_run_final_logging_flags(merge_cmd, args)
                    print(f"  $ {' '.join(merge_cmd)}")
                    rc = _run_tracked(merge_cmd)
                    if rc == 130:
                        _fail_step("finalize_ablation_csvs", exit_code=rc, mode=mode, reason="cancelled")
                        _safe_close_progress(pm, overall, sub, "finalize_ablation_csvs")
                        print("🛑 Master pipeline stopped by user")
                        sys.exit(130)
                    elif rc != 0:
                        _fail_step("finalize_ablation_csvs", exit_code=rc, mode=mode)
                        _safe_close_progress(pm, overall, sub, "finalize_ablation_csvs")
                        sys.exit(rc)
                    outputs = _mode_csv_outputs(mode, RESULTS_DIR / "data")
                    finalized_modes.append(mode)
                    _summary_add("finalized", "ablation_csv_merge", mode=mode, outputs=len(outputs))
                    for output in outputs:
                        _summary_add("outputs", "csv", mode=mode, **output)
                    _record_transcript_note(
                        "finalize",
                        f"Merged ablation CSVs for {mode}: {len(outputs)} CSV output(s) visible",
                        mode=mode,
                        outputs=outputs,
                        stage_ids=[1, 2, 3, 4, 12],
                    )
                if master_cancelled.is_set():
                    _fail_step(
                        "finalize_ablation_csvs",
                        reason="cancelled",
                        finalized_modes=finalized_modes,
                    )
                    _safe_close_progress(pm, overall, sub, "finalize_ablation_csvs")
                    print("🛑 Master pipeline stopped by user")
                    sys.exit(130)
                if finalized_modes and len(finalized_modes) == len(mode_list):
                    _mark_done(state, "finalize_ablation_csvs")
                    _complete_step("finalize_ablation_csvs", modes=finalized_modes)
                    sub["finalize_ablation_csvs"].update(1)
                    sub["finalize_ablation_csvs"].close()
                    overall.update(1)

            if args.csk_baselines:
                has_csk_mode = any(m.upper() == "CSK" for m in mode_list)
                if not has_csk_mode:
                    print("\n?? CSK baseline sweeps skipped (CSK mode not requested).")
                    _mark_done(state, "csk_baselines")
                    _skip_step("csk_baselines", reason="csk_mode_not_requested")
                    sub["csk_baselines"].update(1); sub["csk_baselines"].close(); overall.update(1)
                else:
                    if master_cancelled.is_set():
                        _safe_close_progress(pm, overall, sub)
                        print("?? Master pipeline stopped by user")
                        sys.exit(130)

                    if not (args.resume and state.get("csk_baselines", {}).get("done")):
                        print("\n?? Running CSK baseline sweeps (single vs dual)...")

                        def _exec_baseline(cmd: List[str]) -> None:
                            print(f"  $ {' '.join(cmd)}")
                            rc = _run_tracked(cmd)
                            if rc == 130:
                                _fail_step("csk_baselines", exit_code=rc, reason="cancelled")
                                _safe_close_progress(pm, overall, sub, "csk_baselines")
                                print("?? Master pipeline stopped by user")
                                sys.exit(130)
                            elif rc != 0:
                                _fail_step("csk_baselines", exit_code=rc)
                                _safe_close_progress(pm, overall, sub, "csk_baselines")
                                sys.exit(rc)

                        ser_baselines = [
                            (False, ["--variant", "single_DA_noctrl", "--csk-target", "DA", "--csk-dual", "off"]),
                            (False, ["--variant", "single_SERO_noctrl", "--csk-target", "SERO", "--csk-dual", "off"]),
                            (False, ["--variant", "dual_noctrl", "--csk-dual", "on"]),
                        ]

                        lod_baselines = [
                            (True, ["--variant", "single_DA_ctrl", "--csk-target", "DA", "--csk-dual", "off"]),
                            (True, ["--variant", "single_SERO_ctrl", "--csk-target", "SERO", "--csk-dual", "off"]),
                            (True, ["--variant", "dual_ctrl", "--csk-dual", "on"]),
                        ]

                        for enable_isi in isi_states:
                            if use_isi_suffix:
                                print(f"   -> ISI {'ON' if enable_isi else 'OFF'}")
                            for use_ctrl, extra in ser_baselines:
                                cmd = _build_run_final_cmd_for_mode(
                                    args, "CSK", use_ctrl, concurrent_modes=1, disable_isi=not enable_isi
                                )
                                cmd.extend(extra)
                                if use_isi_suffix:
                                    _apply_variant_suffix(cmd, "isi_on" if enable_isi else "isi_off")
                                _exec_baseline(cmd)
                            for use_ctrl, extra in lod_baselines:
                                cmd = _build_run_final_cmd_for_mode(
                                    args, "CSK", use_ctrl, concurrent_modes=1, disable_isi=not enable_isi
                                )
                                cmd.extend(extra)
                                if use_isi_suffix:
                                    _apply_variant_suffix(cmd, "isi_on" if enable_isi else "isi_off")
                                _exec_baseline(cmd)

                        plot_script = project_root / "analysis" / "plots" / "plot_csk_single_dual.py"
                        if plot_script.exists():
                            _exec_baseline([sys.executable, "-u", str(plot_script)])
                        else:
                            print("??  CSK baseline plot script not found; skipping plot step")

                        _mark_done(state, "csk_baselines")
                        _complete_step("csk_baselines")
                    else:
                        _skip_step("csk_baselines", reason="resume_state_done")

                    sub["csk_baselines"].update(1); sub["csk_baselines"].close(); overall.update(1)
            if args.channel_suite:
                if master_cancelled.is_set():
                    _safe_close_progress(pm, overall, sub)
                    print("?? Master pipeline stopped by user")
                    sys.exit(130)

                key = "channel_suite"
                if not (args.resume and state.get(key, {}).get('done')):
                    print("\n?? Running physically supported channel-profile suite...")

                    def _exec_suite(cmd: List[str]) -> None:
                        print(f"  $ {' '.join(cmd)}")
                        rc = _run_tracked(cmd)
                        if rc == 130:
                            _fail_step(key, exit_code=rc, reason="cancelled")
                            _safe_close_progress(pm, overall, sub, key)
                            print("?? Master pipeline stopped by user")
                            sys.exit(130)
                        elif rc != 0:
                            _fail_step(key, exit_code=rc)
                            _safe_close_progress(pm, overall, sub, key)
                            sys.exit(rc)

                    modes = list(mode_list)
                    for cmd in _build_channel_suite_commands(args, modes):
                        mode_label = cmd[cmd.index("--mode") + 1] if "--mode" in cmd else "unknown"
                        profile_label = cmd[cmd.index("--channel-profile") + 1] if "--channel-profile" in cmd else "tri"
                        print(f"   -> {mode_label} {profile_label} profile")
                        _exec_suite(cmd)

                    plot_script = project_root / "analysis" / "plots" / "plot_channel_profiles.py"
                    if plot_script.exists():
                        _exec_suite([sys.executable, "-u", str(plot_script)])
                    else:
                        print("??  Channel profile plot script not found; skipping plot step")

                    _mark_done(state, key)
                    _complete_step(key)
                else:
                    _skip_step(key, reason="resume_state_done")

                sub["channel_suite"].update(1); sub["channel_suite"].close(); overall.update(1)

            if args.validate_theory:
                if master_cancelled.is_set():
                    _safe_close_progress(pm, overall, sub)
                    print("?? Master pipeline stopped by user")
                    sys.exit(130)

                key = "validate_theory"
                if not (args.resume and state.get(key, {}).get("done")):
                    scripts: List[Path] = [
                        project_root / "analysis" / "validation" / "validate_analytics.py",
                        project_root / "analysis" / "validation" / "validate_transport_against_fick.py",
                        project_root / "analysis" / "rebuilds" / "rebuild_oect_figs.py",
                        project_root / "analysis" / "rebuilds" / "rebuild_binding_figs.py",
                        project_root / "analysis" / "rebuilds" / "rebuild_transport_figs.py",
                        project_root / "analysis" / "rebuilds" / "rebuild_pipeline_figs.py",
                    ]
                    for script in scripts:
                        if not script.exists():
                            print(f"??  Script not found: {script.name}")
                            continue
                        cmd = [sys.executable, "-u", str(script)]
                        rc = _run_tracked(cmd)
                        if rc == 130:
                            _fail_step(key, exit_code=rc, reason="cancelled")
                            _safe_close_progress(pm, overall, sub, key)
                            print("?? Master pipeline stopped by user")
                            sys.exit(130)
                        elif rc != 0:
                            _fail_step(key, exit_code=rc)
                            _safe_close_progress(pm, overall, sub, key)
                            sys.exit(rc)
                    _mark_done(state, key)
                    _complete_step(key)
                else:
                    _skip_step(key, reason="resume_state_done")

                sub[key].update(1); sub[key].close(); overall.update(1)


        pipeline_context = PipelineStageContext(
            args=args,
            pm=pm,
            overall=overall,
            sub=sub,
            state=state,
            mode_list=list(mode_list),
            isi_states=list(isi_states),
            use_isi_suffix=use_isi_suffix,
            results_dir=RESULTS_DIR,
            project_root=project_root,
            master_cancelled=master_cancelled,
            run_tracked=_run_tracked,
            close_all_fn=lambda step_key=None: _safe_close_progress(pm, overall, sub, step_key),
            mark_done_fn=lambda step_key: _mark_done(state, step_key),
        )

        for stage_executor, stage_key, stage_id in (
            (stage08_sensitivity.STAGE, "stage08", 8),
            (stage09_ts_suite.STAGE, "stage09", 9),
            (stage10_capacity.STAGE, "stage10", 10),
            (stage11_hybrid_benchmarks.STAGE, "stage11", 11),
        ):
            try:
                stage_executor.execute(pipeline_context, sys.modules[__name__])
                if stage_id in stage_set_active:
                    _complete_step(stage_key, stage_ids=[stage_id])
            except BaseException as exc:
                _fail_step(stage_key, stage_ids=[stage_id], error=repr(exc))
                raise
        run_finished_successfully = True

    except KeyboardInterrupt:
        print("\n🛑 Master pipeline interrupted")
        _record_completion_summary("cancelled", "Interrupted by user")
        _safe_close_progress(pm, overall, sub)
        sys.exit(130)
    finally:
        if shared_backend_pool_used:
            try:
                import analysis.core_analysis_backend as cab
                cab.global_pool.shutdown()
            except Exception:
                pass
        if run_finished_successfully:
            _record_completion_summary("completed", "Master pipeline completed")
        elif master_cancelled.is_set():
            _record_completion_summary("cancelled", "Master pipeline cancelled")
        else:
            _record_completion_summary("failed", "Master pipeline stopped before completion")
        _safe_close_progress(pm, overall, sub)
        try:
            if ctx is not None:
                ctx.__exit__(None, None, None)
        except Exception:
            pass

    if master_cancelled.is_set():
        print("🛑 Master pipeline stopped by user")
        sys.exit(130)

    elapsed = (time.time() - t0) / 60.0
    print(f"\n✓ All steps completed in {elapsed:.1f} min")
    print(f"Results in: {project_root / 'results'}")
    _log_oect_figures(prefix="[oect-summary]")

if __name__ == "__main__":
    main()
