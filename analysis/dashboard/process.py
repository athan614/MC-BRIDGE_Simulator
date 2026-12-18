"""Build runner commands and manage dashboard-owned background processes.

The active-run manifest is the durable boundary between Streamlit reruns and the
worker process. Command construction, identity checks, and stop escalation remain
here so UI code never acts directly on an unverified PID.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import time
from typing import Any, Iterator, Literal, Mapping, Sequence, cast
import uuid

import psutil

from analysis.stages.catalog import STAGE_BY_ID, is_core_stage, sort_stage_ids
from analysis.services import selection

from analysis.dashboard.cpu_detection import (
    CPUProfile,
    PerformanceModeOption,
    detect_cpu_profile,
    performance_mode_options,
    recommended_workers,
)
from analysis.dashboard.state_paths import dashboard_state_child, dashboard_state_dir
from analysis.dashboard.workspace import (
    CACHE_DIR,
    DASHBOARD_DIR,
    DATA_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    PROJECT_ROOT,
    TABLES_DIR,
    plan_stage_reset_scope,
    summarize_artifact_collection,
)
from analysis.common.config_runtime import CONFIG_ENV_VAR, resolve_config_path
from analysis.common.dashboard_cleanup import CLEANUP_MANIFEST_ENV
from analysis.common.child_process import child_env
from analysis.common.log_utils import utf8_child_env
from analysis.common.run_transcript import TRANSCRIPT_PARENT_RUN_ENV, TRANSCRIPT_RUN_ENV, TRANSCRIPT_SESSION_ENV

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ALL_MODES: tuple[str, ...] = ("MoSK", "CSK", "Hybrid")
StopStatus = Literal["stopped", "not_found", "failed"]
PROGRESS_ENV_VAR = "MCVD_PROGRESS_PATH"
RUN_STATE_DIR = DASHBOARD_DIR / "state"
DASHBOARD_SESSION_DIR = RUN_STATE_DIR / "sessions"
LAUNCH_DETAIL_BLOB_DIR = RUN_STATE_DIR / "launch_blobs"
ACTIVE_RUN_MANIFEST = RUN_STATE_DIR / "active_run.json"
ACTIVE_RUN_LOCK = RUN_STATE_DIR / "active_run.lock"
ACTIVE_RUN_LOCK_TIMEOUT_SECONDS = 10.0
ACTIVE_RUN_LOCK_POLL_SECONDS = 0.05
STOP_GRACE_TIMEOUT_SECONDS = 1.0
STOP_TERMINATE_TIMEOUT_SECONDS = 1.0
STOP_KILL_TIMEOUT_SECONDS = 1.0
PROCESS_CREATE_TIME_CAPTURE_TIMEOUT_SECONDS = 1.0
PROCESS_CREATE_TIME_CAPTURE_POLL_SECONDS = 0.05
PROCESS_START_MATCH_TOLERANCE_SECONDS = 5.0
ACTIVE_RUN_INLINE_DETAIL_LIMIT_BYTES = 16_384
ACTIVE_RUN_COMMAND_PREVIEW_CHARS = 12_000
ACTIVE_RUN_SPEC_VALUE_PREVIEW_CHARS = 2_000
PIPELINE_STAGE_FLAGS: dict[int, str] = {}
PIPELINE_STAGE_STUDIES: dict[int, str] = {
    8: "sensitivity",
    10: "capacity",
}
MODE_TOKENS: tuple[str, ...] = ("mosk", "csk", "hybrid")
ACTIVE_RUN_RESULTS_PATH_FIELDS: tuple[str, ...] = (
    "log_path",
    "progress_path",
    "cleanup_manifest_path",
    "transcript_dir",
)


def _run_state_dir() -> Path:
    return dashboard_state_dir(RUN_STATE_DIR)


def _dashboard_session_dir() -> Path:
    return dashboard_state_child("sessions", DASHBOARD_SESSION_DIR)


def _launch_detail_blob_dir() -> Path:
    return dashboard_state_child("launch_blobs", LAUNCH_DETAIL_BLOB_DIR)


def _active_run_manifest_path() -> Path:
    return dashboard_state_child("active_run.json", ACTIVE_RUN_MANIFEST)


def _active_run_lock_path() -> Path:
    return dashboard_state_child("active_run.lock", ACTIVE_RUN_LOCK)


def _results_path_from_value(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    results_root = (PROJECT_ROOT / "results").resolve(strict=False)
    state_root = _run_state_dir().resolve(strict=False)
    allowed_roots = (results_root, state_root)
    raw_candidate = Path(str(value)).expanduser()
    if raw_candidate.is_absolute():
        candidates = [raw_candidate.resolve(strict=False)]
    else:
        candidates = [
            (PROJECT_ROOT / raw_candidate).resolve(strict=False),
            (results_root / raw_candidate).resolve(strict=False),
            (state_root / raw_candidate).resolve(strict=False),
        ]
    for candidate in candidates:
        for allowed_root in allowed_roots:
            try:
                candidate.relative_to(allowed_root)
            except ValueError:
                continue
            return candidate
    return None


def _sanitize_active_run_paths(active_run: Mapping[str, Any]) -> dict[str, Any]:
    sanitized = dict(active_run)
    for field in ACTIVE_RUN_RESULTS_PATH_FIELDS:
        value = sanitized.get(field)
        if value in (None, ""):
            continue
        resolved = _results_path_from_value(value)
        if resolved is None:
            sanitized.pop(field, None)
        else:
            sanitized[field] = str(resolved)
    return sanitized


@dataclass(frozen=True)
class LaunchSpec:
    """Normalized, UI-independent description of one simulator launch."""

    stage_ids: tuple[int, ...]
    modes: tuple[str, ...] = ALL_MODES
    ablation: str = "both"
    ablation_parallel: bool = False
    share_ablation_workers: bool = False
    ablation_total_worker_budget: bool = False
    progress: str = "rich"
    preset: str | None = None
    resume: bool = True
    recalibrate: bool = False
    freeze_calibration: bool = False
    enable_isi: bool = False
    isi_ablation: str | None = None
    isi_parallel: bool = False
    force_noise_resample: bool = False
    num_seeds: int = 6
    seed_base: int | None = None
    sequence_length: int = 400
    parallel_modes: int = 1
    ts_parallel: int = 1
    shared_pool: bool = False
    point_workers: int | None = None
    performance_mode: str = "normal"
    max_workers: int | None = None
    target_ci: float | None = None
    guard_factor: float | None = None
    nm_grid: str = ""
    distance_specs: tuple[str, ...] = ()
    lod_seq_len: int | None = None
    lod_validate_seq_len: int | None = None
    config_path: str | None = None
    runner_extra_args: tuple[str, ...] = ()
    run_final_extra_args: tuple[str, ...] = ()
    stage_extra_args: tuple[tuple[int, tuple[str, ...]], ...] = ()
    clean_paths: tuple[str, ...] = ()
    clean_include_related: bool = False

    def normalized_stage_ids(self) -> tuple[int, ...]:
        stage_ids = sort_stage_ids(self.stage_ids)
        if not stage_ids:
            raise ValueError("At least one stage must be selected.")
        for stage_id in stage_ids:
            if stage_id not in STAGE_BY_ID:
                raise ValueError(f"Unknown stage id: {stage_id}")
        return stage_ids

    def normalized_modes(self) -> tuple[str, ...]:
        modes = tuple(dict.fromkeys(mode for mode in self.modes if mode in ALL_MODES))
        if not modes:
            raise ValueError("At least one modulation mode must be selected.")
        return modes

    def uses_pipeline_runner(self) -> bool:
        return any(not is_core_stage(stage_id) for stage_id in self.normalized_stage_ids()) or self.ablation == "both"

    def runner_script(self) -> Path:
        script = "analysis/run_pipeline.py" if self.uses_pipeline_runner() else "analysis/run_core_stages.py"
        return PROJECT_ROOT / script


def _append_mode_args(command: list[str], modes: Sequence[str]) -> None:
    normalized_modes = tuple(dict.fromkeys(modes))
    if set(normalized_modes) == set(ALL_MODES):
        command.extend(["--modes", "all"])
    else:
        command.extend(["--modes", *normalized_modes])


def _encode_raw_tokens(tokens: Sequence[str]) -> str:
    normalized = [str(token) for token in tokens]
    if os.name == "nt":
        return subprocess.list2cmdline(normalized)
    return shlex.join(normalized)


def _path_matches_modes(path: Path, modes: Sequence[str]) -> bool:
    selected = {str(mode).lower() for mode in modes}
    name = path.name.lower()
    mentioned = [token for token in MODE_TOKENS if token in name]
    if not mentioned:
        return True
    return any(token in selected for token in mentioned)


def _coerce_stage_id_set(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, bool):
        return set()
    if isinstance(value, int):
        return {value} if value in STAGE_BY_ID else set()
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return set()
        stage_id = int(value)
        return {stage_id} if stage_id in STAGE_BY_ID else set()
    if isinstance(value, str):
        stages: set[int] = set()
        for token in str(value).replace("[", " ").replace("]", " ").replace(";", ",").split(","):
            token = token.strip().strip("'\"")
            if not token:
                continue
            try:
                stage_id = int(float(token))
            except ValueError:
                continue
            if stage_id in STAGE_BY_ID:
                stages.add(stage_id)
        return stages
    if isinstance(value, Mapping):
        stages: set[int] = set()
        for key in ("stage_ids", "run_stage_ids", "_run_stage_set", "run_stages", "_run_stage_spec_data"):
            stages.update(_coerce_stage_id_set(value.get(key)))
        return stages
    if isinstance(value, Sequence):
        stages: set[int] = set()
        for item in value:
            stages.update(_coerce_stage_id_set(item))
        return stages
    return set()


def _snapshot_stage_ids(snapshot: Mapping[str, Any]) -> set[int]:
    stages: set[int] = set()
    stages.update(_coerce_stage_id_set(snapshot.get("stage_ids")))
    stages.update(_coerce_stage_id_set(snapshot.get("run_stages")))
    resolved_selection = snapshot.get("resolved_selection")
    if isinstance(resolved_selection, Mapping):
        stages.update(_coerce_stage_id_set(resolved_selection.get("stage_ids")))
        stages.update(_coerce_stage_id_set(resolved_selection.get("run_stages")))
    resolved_args = snapshot.get("resolved_args")
    if isinstance(resolved_args, Mapping):
        stages.update(_coerce_stage_id_set(resolved_args.get("stage_ids")))
        stages.update(_coerce_stage_id_set(resolved_args.get("run_stages")))
    fingerprint_payload = snapshot.get("fingerprint_payload")
    if isinstance(fingerprint_payload, Mapping):
        stages.update(_coerce_stage_id_set(fingerprint_payload))
    return stages


def _pipeline_state_stage_ids(state_file: Path) -> set[int]:
    try:
        payload = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return set()
    if not isinstance(payload, Mapping):
        return set()

    stages: set[int] = set()
    snapshot = payload.get("_launch_snapshot")
    if isinstance(snapshot, Mapping):
        stages.update(_snapshot_stage_ids(snapshot))
    return stages


def _snapshot_matches_stage_ids(snapshot: Mapping[str, Any], stage_ids: Sequence[int]) -> bool:
    snapshot_stages = _snapshot_stage_ids(snapshot)
    if not snapshot_stages:
        return True
    return bool(set(int(stage_id) for stage_id in stage_ids) & snapshot_stages)


def _resume_detection_patterns() -> dict[int, tuple[tuple[Path, str], ...]]:
    return {
        1: ((DATA_DIR, "ser_vs_nm_*.csv"), (CACHE_DIR, "**/ser_vs_nm_*")),
        2: ((DATA_DIR, "lod_vs_distance_*.csv"), (CACHE_DIR, "**/lod_*")),
        3: ((DATA_DIR, "device_fom_*.csv"),),
        4: ((DATA_DIR, "guard_frontier_*.csv"), (DATA_DIR, "guard_tradeoff_*.csv"), (CACHE_DIR, "**/guard_frontier*"), (CACHE_DIR, "**/isi_grid*")),
        12: ((DATA_DIR, "hybrid_hds_grid*.csv"),),
        8: ((DATA_DIR, "sensitivity_*.csv"), (FIGURES_DIR, "fig_sensitivity_*.png")),
        9: ((DATA_DIR, "snr_vs_ts_*.csv"), (DATA_DIR, "snr_panels_summary*.csv"), (FIGURES_DIR, "fig_snr_vs_ts*.png")),
        10: ((DATA_DIR, "capacity_bounds*.csv"), (FIGURES_DIR, "fig_capacity_*.png"), (TABLES_DIR, "capacity_bounds_table.tex")),
    }


def detect_resume_candidate_paths(spec: LaunchSpec) -> list[Path]:
    """Discover existing artefacts that may satisfy part of a requested launch."""
    stage_ids = spec.normalized_stage_ids()
    modes = spec.normalized_modes()
    candidates: list[Path] = []
    seen: set[Path] = set()
    pipeline_state_file: Path | None = None

    if spec.uses_pipeline_runner():
        state_file = PROJECT_ROOT / "results" / "cache" / "run_master_state.json"
        if state_file.exists():
            pipeline_state_file = state_file

    scoped_plan = plan_stage_reset_scope((str(stage_id) for stage_id in stage_ids), modes=modes, ablation=spec.ablation)
    scoped_candidates = cast(list[Path], scoped_plan.get("selective_targets", [])) + cast(
        list[Path], scoped_plan.get("preserved_shared_outputs", [])
    )
    for path in scoped_candidates:
        if not path.exists() or path in seen:
            continue
        seen.add(path)
        candidates.append(path)

    if pipeline_state_file is not None:
        pipeline_state_stages = _pipeline_state_stage_ids(pipeline_state_file)
        has_relevant_pipeline_state = bool(set(stage_ids) & pipeline_state_stages)
        if candidates or has_relevant_pipeline_state:
            seen.add(pipeline_state_file)
            candidates.append(pipeline_state_file)

    candidates.sort(key=lambda path: str(path).lower())
    return candidates


def _script_cli_argv(command: Sequence[str]) -> list[str]:
    for idx, token in enumerate(command[1:], start=1):
        if str(token).endswith(".py"):
            return [str(part) for part in command[idx + 1 :]]
    return [str(part) for part in command]


def _stringify_summary_value(value: Any) -> str:
    if value in (None, "", []):
        return "—"
    if isinstance(value, (list, tuple)):
        return ", ".join(_stringify_summary_value(item) for item in value) if value else "—"
    return str(value)


def _target_ci_cli_arg(value: Any) -> str | None:
    if value is None:
        return None
    raw = value.strip() if isinstance(value, str) else value
    if raw == "":
        return None
    try:
        target_ci = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Target CI half-width must be finite and between 0 and 1; leave blank for no override or use 0 to disable adaptive stopping."
        ) from exc
    if not math.isfinite(target_ci) or target_ci < 0.0 or target_ci > 1.0:
        raise ValueError(
            "Target CI half-width must be finite and between 0 and 1; leave blank for no override or use 0 to disable adaptive stopping."
        )
    return str(raw) if isinstance(raw, str) else format(target_ci, ".17g")


def _resolved_target_ci_cli_arg(spec: LaunchSpec) -> str | None:
    return _target_ci_cli_arg(spec.target_ci)


def _ablation_budget_label(*, shared_workers: Any, total_budget: Any) -> str:
    if bool(shared_workers):
        return "implicit via shared pool"
    return "total" if bool(total_budget) else "per-branch"


def _launch_path_arg(command: Sequence[str], flag: str) -> Path | None:
    value: str | None = None
    for idx, token in enumerate(command):
        token_str = str(token)
        if token_str == flag and idx + 1 < len(command):
            value = str(command[idx + 1])
        elif token_str.startswith(f"{flag}="):
            value = token_str.split("=", 1)[1]
    if not value:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve(strict=False)


def _command_has_flag(command: Sequence[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(str(token) == flag or str(token).startswith(prefix) for token in command)


def _resolve_transcript_settings(command: Sequence[str]) -> tuple[bool, Path | None]:
    if _command_has_flag(command, "--no-transcript"):
        return False, None
    transcript_dir = _launch_path_arg(command, "--transcript-dir")
    if transcript_dir is not None:
        return True, transcript_dir
    log_dir = _launch_path_arg(command, "--logdir") or LOGS_DIR
    return True, (log_dir / "transcripts").resolve(strict=False)


def _new_dashboard_launch_id(now: datetime | None = None) -> str:
    current = now or datetime.now()
    return f"{current.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


def _write_dashboard_session_record(active_run: dict[str, Any]) -> None:
    session_dir = _dashboard_session_dir()
    session_dir.mkdir(parents=True, exist_ok=True)
    session_id = str(active_run.get("session_id") or "").strip()
    if not session_id:
        return
    payload = {"schema_version": 1, **active_run}
    record_path = session_dir / f"dashboard_session_{session_id}.json"
    record_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _json_payload_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(payload), indent=2, sort_keys=True, default=str).encode("utf-8")


def _truncate_text(value: str, *, limit: int) -> tuple[str, bool]:
    text = str(value)
    if len(text) <= limit:
        return text, False
    omitted = len(text) - limit
    return f"{text[:limit]}\n...[truncated {omitted} characters; full value is stored in launch_detail_path]", True


def _compact_manifest_value(value: Any, *, limit: int = ACTIVE_RUN_SPEC_VALUE_PREVIEW_CHARS) -> Any:
    if isinstance(value, str):
        compacted, truncated = _truncate_text(value, limit=limit)
        return {
            "preview": compacted,
            "truncated": True,
            "chars": len(value),
        } if truncated else value
    if isinstance(value, tuple):
        return _compact_manifest_value(list(value), limit=limit)
    if isinstance(value, list):
        return [_compact_manifest_value(item, limit=limit) for item in value]
    if isinstance(value, dict):
        return {str(key): _compact_manifest_value(item, limit=limit) for key, item in value.items()}
    return value


def _compact_launch_spec(spec: LaunchSpec) -> dict[str, Any]:
    compact = asdict(spec)
    for key in ("runner_extra_args", "run_final_extra_args", "stage_extra_args", "clean_paths"):
        if key in compact:
            compact[key] = _compact_manifest_value(compact[key])
    return compact


def _write_launch_detail_blob(launch_id: str, detail: Mapping[str, Any]) -> dict[str, Any]:
    payload_bytes = _json_payload_bytes(detail)
    digest = hashlib.sha256(payload_bytes).hexdigest()
    safe_launch_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in launch_id) or "launch"
    launch_detail_blob_dir = _launch_detail_blob_dir()
    launch_detail_blob_dir.mkdir(parents=True, exist_ok=True)
    path = launch_detail_blob_dir / f"launch_detail_{safe_launch_id}_{digest[:12]}.json"
    if not path.exists() or path.read_bytes() != payload_bytes:
        temp_path = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
        temp_path.write_bytes(payload_bytes)
        temp_path.replace(path)
    return {
        "launch_detail_path": str(path),
        "launch_detail_sha256": digest,
        "launch_detail_bytes": len(payload_bytes),
    }


def _active_run_detail_payload(command: Sequence[str], spec: LaunchSpec) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "command": [str(token) for token in command],
        "command_display": format_command(command),
        "spec": asdict(spec),
    }


def _compact_active_run_launch_detail(
    *,
    launch_id: str,
    command: Sequence[str],
    spec: LaunchSpec,
) -> dict[str, Any]:
    detail = _active_run_detail_payload(command, spec)
    detail_bytes = _json_payload_bytes(detail)
    command_display = str(detail["command_display"])
    command_preview, command_truncated = _truncate_text(
        command_display,
        limit=ACTIVE_RUN_COMMAND_PREVIEW_CHARS,
    )
    needs_sidecar = len(detail_bytes) > ACTIVE_RUN_INLINE_DETAIL_LIMIT_BYTES or command_truncated
    if not needs_sidecar:
        return {
            "command": detail["command"],
            "command_display": command_display,
            "spec": detail["spec"],
            "launch_detail_inline_bytes": len(detail_bytes),
        }

    sidecar = _write_launch_detail_blob(launch_id, detail)
    return {
        "command": ["<full command stored in launch_detail_path>"],
        "command_display": command_preview,
        "command_truncated": True,
        "spec": _compact_launch_spec(spec),
        **sidecar,
    }


def _active_run_identity(active_run: Mapping[str, Any] | None) -> tuple[int | None, float | None, str]:
    if not isinstance(active_run, Mapping):
        return (None, None, "")
    try:
        pid = int(active_run.get("pid"))
    except (TypeError, ValueError):
        pid = None
    try:
        process_create_time = float(active_run.get("process_create_time"))
    except (TypeError, ValueError):
        process_create_time = None
    launch_id = str(active_run.get("launch_id") or active_run.get("session_id") or "").strip()
    return (pid, process_create_time, launch_id)


def _same_active_run_identity(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> bool:
    left_pid, left_created, left_launch_id = _active_run_identity(left)
    right_pid, right_created, right_launch_id = _active_run_identity(right)
    if left_pid is not None and left_created is not None and right_pid is not None and right_created is not None:
        return left_pid == right_pid and abs(left_created - right_created) <= 1.0
    return bool(left_launch_id) and left_launch_id == right_launch_id


def _read_run_manifest_unlocked() -> dict[str, Any]:
    manifest_path = _active_run_manifest_path()
    if not manifest_path.exists():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _manifest_ui_state(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    ui_state = payload.get("ui_state")
    return dict(ui_state) if isinstance(ui_state, dict) else None


def _manifest_live_active_run(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    active_run = payload.get("active_run")
    if not isinstance(active_run, dict):
        return None
    sanitized = _sanitize_active_run_paths(active_run)
    return sanitized if active_run_is_running(sanitized) else None


def _manifest_payload(active_run: dict[str, Any] | None, ui_state: dict[str, Any] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "saved_at": time.time(),
    }
    if active_run is not None:
        payload["active_run"] = active_run
    if ui_state is not None:
        payload["ui_state"] = ui_state
    return payload


def _normalized_run_manifest_payload(current_payload: Mapping[str, Any]) -> dict[str, Any]:
    active_run = _manifest_live_active_run(current_payload)
    ui_state = _manifest_ui_state(current_payload)
    if active_run is None and ui_state is None:
        return {}
    payload: dict[str, Any] = {
        "schema_version": 1,
        "saved_at": float(current_payload.get("saved_at") or time.time()),
    }
    if active_run is not None:
        payload["active_run"] = active_run
    if ui_state is not None:
        payload["ui_state"] = ui_state
    return payload


def _merged_run_manifest_payload(
    current_payload: Mapping[str, Any],
    *,
    active_run: dict[str, Any] | None,
    ui_state: dict[str, Any] | None,
) -> dict[str, Any]:
    current_active_run = _manifest_live_active_run(current_payload)
    current_ui_state = _manifest_ui_state(current_payload)
    candidate_active_run = dict(active_run) if isinstance(active_run, dict) and active_run_is_running(active_run) else None
    if current_active_run is not None:
        persisted_active_run = (
            candidate_active_run if _same_active_run_identity(candidate_active_run, current_active_run) else current_active_run
        )
    else:
        persisted_active_run = candidate_active_run
    persisted_ui_state = dict(ui_state) if isinstance(ui_state, dict) else current_ui_state
    if persisted_active_run is None and persisted_ui_state is None:
        return {}
    return _manifest_payload(persisted_active_run, persisted_ui_state)


def _write_run_manifest_payload_unlocked(payload: Mapping[str, Any] | None) -> None:
    manifest_path = _active_run_manifest_path()
    if not payload:
        try:
            manifest_path.unlink()
        except FileNotFoundError:
            pass
        return

    _run_state_dir().mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_name(f"{manifest_path.name}.tmp")
    temp_path.write_text(json.dumps(dict(payload), indent=2), encoding="utf-8")
    temp_path.replace(manifest_path)


def _manifest_compare_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    comparable = dict(payload)
    comparable.pop("saved_at", None)
    return comparable


def _manifest_payload_equivalent(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> bool:
    return json.dumps(_manifest_compare_payload(left), sort_keys=True, default=str) == json.dumps(
        _manifest_compare_payload(right),
        sort_keys=True,
        default=str,
    )


def _lock_manifest_file(handle) -> None:
    handle.seek(0)
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_manifest_file(handle) -> None:
    handle.seek(0)
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _active_run_manifest_guard(*, timeout: float = ACTIVE_RUN_LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Serialize manifest updates across Streamlit sessions and launcher processes."""
    _run_state_dir().mkdir(parents=True, exist_ok=True)
    with _active_run_lock_path().open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            try:
                _lock_manifest_file(handle)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for the dashboard active-run manifest guard.") from exc
                time.sleep(ACTIVE_RUN_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            _unlock_manifest_file(handle)


def _snapshot_summary_map(snapshot: dict[str, Any]) -> dict[str, str]:
    resolved = snapshot.get("resolved_args", {}) if isinstance(snapshot, dict) else {}
    config = snapshot.get("config", {}) if isinstance(snapshot, dict) else {}
    return {
        "Stages": _stringify_summary_value(resolved.get("run_stages")),
        "Modes": _stringify_summary_value(resolved.get("modes")),
        "CTRL ablation": _stringify_summary_value(resolved.get("ablation")),
        "Ablation worker policy": _stringify_summary_value(
            "shared"
            if resolved.get("share_ablation_workers")
            else "isolated"
        ),
        "Ablation worker budget": _stringify_summary_value(
            _ablation_budget_label(
                shared_workers=resolved.get("share_ablation_workers"),
                total_budget=resolved.get("ablation_total_worker_budget"),
            )
        ),
        "Baseline ISI": _stringify_summary_value(resolved.get("baseline_isi")),
        "ISI ablation": _stringify_summary_value(resolved.get("isi_ablation")),
        "Preset": _stringify_summary_value(resolved.get("preset")),
        "Seeds / point": _stringify_summary_value(resolved.get("num_seeds")),
        "Seed base": _stringify_summary_value(resolved.get("seed_base")),
        "Sequence length": _stringify_summary_value(resolved.get("sequence_length")),
        "Parallel modes": _stringify_summary_value(resolved.get("parallel_modes")),
        "Worker cap": _stringify_summary_value(resolved.get("max_workers")),
        "Target CI": _stringify_summary_value(resolved.get("target_ci")),
        "Guard factor": _stringify_summary_value(resolved.get("guard_factor")),
        "Nm grid": _stringify_summary_value(resolved.get("nm_grid")),
        "Distances": _stringify_summary_value(resolved.get("distances")),
        "LoD seq len": _stringify_summary_value(resolved.get("lod_seq_len")),
        "LoD validate len": _stringify_summary_value(resolved.get("lod_validate_seq_len")),
        "Studies": _stringify_summary_value(resolved.get("studies")),
        "Config path": _stringify_summary_value(config.get("resolved_path")),
        "Config SHA256": _stringify_summary_value(config.get("sha256")),
    }


def _spec_summary_map(spec: LaunchSpec) -> dict[str, str]:
    return {
        "Stages": ",".join(str(stage_id) for stage_id in spec.normalized_stage_ids()),
        "Modes": ", ".join(spec.normalized_modes()),
        "CTRL ablation": _stringify_summary_value(spec.ablation),
        "Ablation worker policy": "shared" if spec.share_ablation_workers else "isolated",
        "Ablation worker budget": _ablation_budget_label(
            shared_workers=spec.share_ablation_workers,
            total_budget=spec.ablation_total_worker_budget,
        ),
        "Baseline ISI": "on" if spec.enable_isi else "off",
        "ISI ablation": _stringify_summary_value(spec.isi_ablation if spec.enable_isi else "off"),
        "Preset": _stringify_summary_value(spec.preset),
        "Seeds / point": "Preset-controlled" if spec.preset else str(int(spec.num_seeds)),
        "Seed base": _stringify_summary_value(spec.seed_base),
        "Sequence length": "Preset-controlled" if spec.preset else str(int(spec.sequence_length)),
        "Parallel modes": str(int(spec.parallel_modes)),
        "Worker cap": _stringify_summary_value(spec.max_workers),
        "Target CI": _stringify_summary_value(_resolved_target_ci_cli_arg(spec)),
        "Guard factor": _stringify_summary_value(spec.guard_factor),
        "Nm grid": _stringify_summary_value(spec.nm_grid.strip()),
        "Distances": _stringify_summary_value([item for item in spec.distance_specs if str(item).strip()]),
        "LoD seq len": _stringify_summary_value(spec.lod_seq_len),
        "LoD validate len": _stringify_summary_value(spec.lod_validate_seq_len),
        "Studies": _stringify_summary_value(
            [PIPELINE_STAGE_STUDIES[stage_id] for stage_id in spec.normalized_stage_ids() if stage_id in PIPELINE_STAGE_STUDIES]
        ),
        "Config path": _stringify_summary_value(resolve_config_path(spec.config_path) if spec.config_path else None),
        "Config SHA256": "—",
    }


def _summary_rows(summary_map: dict[str, str]) -> list[dict[str, str]]:
    return [{"Field": field, "Value": value} for field, value in summary_map.items()]


def _comparison_rows(current_map: dict[str, str], existing_map: dict[str, str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for field in current_map:
        current_value = current_map.get(field, "—")
        existing_value = existing_map.get(field, "—")
        rows.append(
            {
                "Field": field,
                "Current": current_value,
                "Existing": existing_value,
                "Status": "Match" if current_value == existing_value else "Different",
            }
        )
    return rows


def artifact_table_rows(summaries: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert artefact summaries into bounded, display-ready resume rows."""
    rows: list[dict[str, str]] = []
    for item in summaries:
        config_sha = str(item.get("config_sha256") or "")
        rows.append(
            {
                "Path": str(item.get("relative_path") or "—"),
                "Type": str(item.get("kind") or "artifact").replace("_", " "),
                "Provenance": str(item.get("provenance_label") or item.get("provenance") or "—"),
                "Stage": str(item.get("stage_title") or "Unclassified"),
                "Mode scope": str(item.get("mode_scope_label") or "Shared / mixed"),
                "CTRL scope": str(item.get("ablation_scope_label") or "Shared / mixed"),
                "Rows": _stringify_summary_value(item.get("rows")),
                "Generated": str(item.get("generated_label") or "—"),
                "Config SHA": config_sha[:12] if config_sha else "—",
            }
        )
    return rows


def _current_launch_context(spec: LaunchSpec) -> dict[str, Any]:
    if spec.uses_pipeline_runner():
        try:
            from analysis import run_master

            resolved_state = run_master.resolve_launch_state_from_cli_argv(_script_cli_argv(build_command(spec)))
            snapshot = resolved_state.get("_launch_snapshot")
            if isinstance(snapshot, dict):
                summary_map = _snapshot_summary_map(snapshot)
                return {
                    "quality": "exact",
                    "title": "Current launch (resolved pipeline config)",
                    "note": "Exact current pipeline resolution after preset/default normalization.",
                    "summary_map": summary_map,
                    "rows": _summary_rows(summary_map),
                    "fingerprint": resolved_state.get("_fingerprint"),
                    "snapshot": snapshot,
                }
        except Exception as exc:
            return {
                "quality": "best_effort",
                "title": "Current launch (dashboard spec)",
                "note": f"Pipeline snapshot resolution was unavailable; showing dashboard values only ({exc}).",
                "summary_map": _spec_summary_map(spec),
                "rows": _summary_rows(_spec_summary_map(spec)),
                "fingerprint": None,
                "snapshot": None,
            }

    summary_map = _spec_summary_map(spec)
    return {
        "quality": "best_effort",
        "title": "Current launch (dashboard spec)",
        "note": "Best-effort current launch summary from the control panel.",
        "summary_map": summary_map,
        "rows": _summary_rows(summary_map),
        "fingerprint": None,
        "snapshot": None,
    }


def build_resume_comparison_context(spec: LaunchSpec, candidate_paths: Sequence[Path]) -> dict[str, Any]:
    """Compare the effective launch with provenance from reusable artefacts."""
    summaries = summarize_artifact_collection(candidate_paths)
    existing_state = next((item for item in summaries if item.get("kind") == "pipeline_state"), None)
    artifact_summaries = [item for item in summaries if item.get("kind") != "pipeline_state"]
    current = _current_launch_context(spec)
    requested_stage_ids = spec.normalized_stage_ids()

    existing_context: dict[str, Any] | None = None
    comparison_rows: list[dict[str, str]] = []
    comparison_note = None
    exact_artifact_contexts: list[dict[str, Any]] = []
    latest_snapshot_relevant = False

    if existing_state is not None:
        snapshot = existing_state.get("exact_snapshot")
        if isinstance(snapshot, dict):
            latest_snapshot_relevant = _snapshot_matches_stage_ids(snapshot, requested_stage_ids)
            if latest_snapshot_relevant:
                summary_map = _snapshot_summary_map(snapshot)
                existing_context = {
                    "quality": "exact",
                    "title": "Existing pipeline state",
                    "note": "Exact previous pipeline launch snapshot from run_master_state.json.",
                    "summary_map": summary_map,
                    "rows": _summary_rows(summary_map),
                    "fingerprint": existing_state.get("fingerprint"),
                    "snapshot": snapshot,
                }
                comparison_rows = _comparison_rows(current["summary_map"], summary_map)
                current_fp = current.get("fingerprint")
                existing_fp = existing_state.get("fingerprint")
                if current_fp and existing_fp:
                    comparison_note = (
                        "Exact pipeline fingerprint match." if current_fp == existing_fp else "Pipeline fingerprint differs from the stored run state."
                    )
            else:
                comparison_note = (
                    "The latest run_master_state.json snapshot is for different stage(s); "
                    "only artefact-level provenance is shown for the selected launch scope."
                )
        else:
            existing_context = {
                "quality": "legacy_state",
                "title": "Existing pipeline state (legacy)",
                "note": "A legacy run_master_state.json exists, but it does not include an exact launch snapshot. Exact previous-run config details are unavailable from this state file.",
                "summary_map": {},
                "rows": [],
                "fingerprint": existing_state.get("fingerprint"),
                "snapshot": None,
            }

    snapshot_history = {}
    if existing_state is not None and isinstance(existing_state.get("exact_snapshot"), dict):
        pipeline_snapshot = cast(dict[str, Any], existing_state.get("exact_snapshot"))
        state_path = next((path for path in candidate_paths if path.name == "run_master_state.json"), None)
        if state_path is not None:
            try:
                payload = json.loads(state_path.read_text(encoding="utf-8"))
                history_payload = payload.get("_snapshot_history", {}) if isinstance(payload, dict) else {}
                if isinstance(history_payload, dict):
                    snapshot_history = {
                        str(key): value
                        for key, value in history_payload.items()
                        if isinstance(value, dict)
                }
            except (OSError, json.JSONDecodeError):
                snapshot_history = {}
        fingerprint = str(existing_state.get("fingerprint") or "")
        if latest_snapshot_relevant and fingerprint and fingerprint not in snapshot_history:
            snapshot_history[fingerprint] = pipeline_snapshot

    exact_groups: dict[str, list[dict[str, Any]]] = {}
    for item in artifact_summaries:
        fingerprint = str(item.get("fingerprint") or "").strip()
        if fingerprint and fingerprint in snapshot_history:
            exact_groups.setdefault(fingerprint, []).append(item)

    for fingerprint, items in exact_groups.items():
        snapshot = snapshot_history.get(fingerprint)
        if not isinstance(snapshot, dict):
            continue
        summary_map = _snapshot_summary_map(snapshot)
        exact_artifact_contexts.append(
            {
                "quality": "exact_artifact",
                "title": f"Exact snapshot for detected artefacts ({fingerprint[:12]})",
                "note": "Exact launch snapshot matched through artefact sidecar fingerprint.",
                "summary_map": summary_map,
                "rows": _summary_rows(summary_map),
                "fingerprint": fingerprint,
                "matched_paths": [str(item.get("relative_path") or "—") for item in items],
            }
        )

    return {
        "current": current,
        "existing_state": existing_context,
        "comparison_rows": comparison_rows,
        "comparison_note": comparison_note,
        "artifact_summaries": artifact_summaries,
        "artifact_rows": artifact_table_rows(artifact_summaries),
        "exact_artifact_contexts": exact_artifact_contexts,
    }


def build_command(spec: LaunchSpec) -> list[str]:
    """Translate a launch specification into an argument-safe runner command."""
    stage_ids = spec.normalized_stage_ids()
    modes = spec.normalized_modes()
    performance_mode = str(spec.performance_mode or "normal").lower()
    target_ci_arg = _resolved_target_ci_cli_arg(spec)
    guard_factor = None if spec.guard_factor is None else float(spec.guard_factor)
    if guard_factor is not None and (not math.isfinite(guard_factor) or guard_factor <= -1.0):
        raise ValueError("Guard factor override must be finite and greater than -1.0.")
    lod_seq_len = None if spec.lod_seq_len is None else int(spec.lod_seq_len)
    if lod_seq_len is not None and lod_seq_len <= 0:
        raise ValueError("LoD search sequence length must be a positive integer.")
    lod_validate_seq_len = None if spec.lod_validate_seq_len is None else int(spec.lod_validate_seq_len)
    if lod_validate_seq_len is not None and lod_validate_seq_len <= 0:
        raise ValueError("LoD validation sequence length must be a positive integer.")
    seed_base = None if spec.seed_base is None else int(spec.seed_base)
    if seed_base is not None and seed_base < 0:
        raise ValueError("Seed base must be a non-negative integer.")
    command = [
        sys.executable,
        "-u",
        str(spec.runner_script()),
        "--run-stages",
        ",".join(str(stage_id) for stage_id in stage_ids),
        "--progress",
        spec.progress,
    ]
    if not spec.preset:
        command.extend(
            [
                "--num-seeds",
                str(int(spec.num_seeds)),
                "--sequence-length",
                str(int(spec.sequence_length)),
            ]
        )
    if seed_base is not None:
        command.extend(["--seed-base", str(seed_base)])
    if spec.config_path:
        command.extend(["--config", str(resolve_config_path(spec.config_path))])
    _append_mode_args(command, modes)

    if spec.resume:
        command.append("--resume")
    if spec.recalibrate:
        command.append("--recalibrate")
    if spec.freeze_calibration:
        command.append("--freeze-calibration")
    if spec.force_noise_resample:
        command.append("--force-noise-resample")
    resolved_workers = spec.max_workers
    if performance_mode in {"normal", "beast", "extreme"} and resolved_workers is None:
        resolved_workers = recommended_workers(detect_cpu_profile(), performance_mode)
    if resolved_workers is not None and int(resolved_workers) > 0:
        command.extend(["--max-workers", str(int(resolved_workers))])
    if spec.parallel_modes > 1 and len(modes) > 1:
        command.extend(["--parallel-modes", str(int(spec.parallel_modes))])
    if target_ci_arg is not None:
        command.extend(["--target-ci", target_ci_arg])
    if guard_factor is not None:
        command.extend(["--guard-factor", str(guard_factor)])
    if spec.nm_grid.strip():
        try:
            selection.parse_nm_grid_spec(spec.nm_grid.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid Nm grid override: {exc}") from exc
        command.extend(["--nm-grid", spec.nm_grid.strip()])
    if lod_seq_len is not None:
        command.extend(["--lod-seq-len", str(lod_seq_len)])
    if lod_validate_seq_len is not None:
        command.extend(["--lod-validate-seq-len", str(lod_validate_seq_len)])
    if spec.distance_specs:
        try:
            if set(stage_ids) & {1, 2, 3, 4, 12}:
                selection.parse_distance_overrides(spec.distance_specs)
            else:
                selection.parse_distance_overrides_float(spec.distance_specs)
        except ValueError as exc:
            raise ValueError(f"Invalid distance override: {exc}") from exc
    for item in spec.distance_specs:
        if item.strip():
            command.extend(["--distances", item.strip()])

    if spec.uses_pipeline_runner():
        if spec.preset:
            command.extend(["--preset", spec.preset])
        command.extend(["--ablation", spec.ablation])
        if spec.ablation_parallel:
            command.append("--ablation-parallel")
        if spec.share_ablation_workers:
            command.append("--share-ablation-workers")
        if spec.ablation_total_worker_budget and not spec.share_ablation_workers:
            command.append("--ablation-total-worker-budget")
        command.extend(["--baseline-isi", "on" if spec.enable_isi else "off"])
        if spec.enable_isi and spec.isi_ablation:
            command.extend(["--isi-ablation", str(spec.isi_ablation)])
            if spec.isi_ablation == "both" and spec.isi_parallel:
                command.append("--isi-parallel")
        if spec.shared_pool:
            command.append("--shared-pool")
        if 9 in stage_ids and int(spec.ts_parallel or 1) > 1:
            command.extend(["--ts-parallel", str(int(spec.ts_parallel))])
        if 8 in stage_ids and spec.point_workers is not None:
            command.extend(["--point-workers", str(int(spec.point_workers))])

        studies = [PIPELINE_STAGE_STUDIES[stage_id] for stage_id in stage_ids if stage_id in PIPELINE_STAGE_STUDIES]
        if studies:
            command.extend(["--studies", ",".join(dict.fromkeys(studies))])
        for stage_id in stage_ids:
            flag = PIPELINE_STAGE_FLAGS.get(stage_id)
            if flag and flag not in command:
                command.append(flag)
        if spec.run_final_extra_args:
            command.extend(["--run-final-extra-args", _encode_raw_tokens(spec.run_final_extra_args)])
        for stage_id, tokens in spec.stage_extra_args:
            if tokens:
                command.extend([f"--stage{int(stage_id)}-extra-args", _encode_raw_tokens(tokens)])
    else:
        command.append("--with-ctrl" if spec.ablation == "on" else "--no-ctrl")
        if spec.ablation_parallel:
            command.append("--ablation-parallel")
        if spec.enable_isi:
            command.append("--enable-isi")
        else:
            command.append("--disable-isi")
    if spec.runner_extra_args:
        command.extend([str(token) for token in spec.runner_extra_args])

    return command


def format_command(command: Sequence[str]) -> str:
    """Render a command for diagnostics without changing its executable tokens."""
    if os.name == "nt":
        return subprocess.list2cmdline(list(command))
    return shlex.join(list(command))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _write_cleanup_manifest(launch_id: str, spec: LaunchSpec) -> Path | None:
    paths = [str(path) for path in spec.clean_paths if str(path).strip()]
    if not paths:
        return None
    manifest_path = _dashboard_session_dir() / f"cleanup_{launch_id}.json"
    _atomic_write_json(
        manifest_path,
        {
            "launch_id": launch_id,
            "created_at": datetime.now().isoformat(),
            "paths": paths,
            "include_related": bool(spec.clean_include_related),
        },
    )
    return manifest_path


def _spec_requests_cleanup(spec: LaunchSpec) -> bool:
    return any(str(path).strip() for path in spec.clean_paths)


def route_reason(spec: LaunchSpec) -> str:
    """Explain why the core or pipeline runner owns the launch."""
    stage_ids = spec.normalized_stage_ids()
    if any(not is_core_stage(stage_id) for stage_id in stage_ids):
        return "Pipeline runner selected because the stage set includes artefact-generation stages."
    if spec.ablation == "both":
        return "Pipeline runner selected because CTRL-on and CTRL-off ablations require master orchestration."
    return "Core runner selected because the stage set stays inside the core analysis stages with a single CTRL state."


def _write_run_manifest(*, active_run: dict[str, Any] | None = None, ui_state: dict[str, Any] | None = None) -> None:
    with _active_run_manifest_guard():
        current_payload = _read_run_manifest_unlocked()
        payload = _merged_run_manifest_payload(current_payload, active_run=active_run, ui_state=ui_state)
        if _manifest_payload_equivalent(current_payload, payload):
            return
        _write_run_manifest_payload_unlocked(payload)


def save_dashboard_run_state(active_run: dict[str, Any], *, ui_state: dict[str, Any] | None = None) -> None:
    """Persist active-run identity together with an optional UI snapshot."""
    _write_run_manifest(active_run=active_run, ui_state=ui_state)


def persist_dashboard_ui_state(ui_state: dict[str, Any], *, active_run: dict[str, Any] | None = None) -> None:
    """Update UI state without discarding a concurrently persisted active run."""
    _write_run_manifest(active_run=active_run if isinstance(active_run, dict) else None, ui_state=ui_state)


def clear_dashboard_active_run(
    *,
    ui_state: dict[str, Any] | None = None,
    active_run: Mapping[str, Any] | None = None,
) -> None:
    """Clear one matching active run without overwriting a concurrent replacement."""
    with _active_run_manifest_guard():
        current_payload = _read_run_manifest_unlocked()
        persisted_ui_state = dict(ui_state) if isinstance(ui_state, dict) else _manifest_ui_state(current_payload)
        current_active_run = _manifest_live_active_run(current_payload)
        target_active_run = dict(active_run) if isinstance(active_run, Mapping) else None
        persisted_active_run = (
            current_active_run
            if current_active_run is not None and not _same_active_run_identity(target_active_run, current_active_run)
            else None
        )
        if persisted_active_run is None and persisted_ui_state is None:
            payload = {}
        else:
            payload = _manifest_payload(persisted_active_run, persisted_ui_state)
        _write_run_manifest_payload_unlocked(payload)


def load_dashboard_run_state() -> dict[str, Any]:
    """Load a normalized manifest while holding the cross-process read lock."""
    with _active_run_manifest_guard():
        payload = _read_run_manifest_unlocked()
    return _normalized_run_manifest_payload(payload)


def _process_create_time(process: psutil.Process) -> float | None:
    try:
        return float(process.create_time())
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, OSError, ValueError):
        return None


def _process_is_live(process: psutil.Process) -> bool:
    try:
        if not process.is_running():
            return False
        return process.status() not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, OSError, ValueError):
        return False


def _capture_process_create_time(
    pid: int,
    *,
    timeout: float = PROCESS_CREATE_TIME_CAPTURE_TIMEOUT_SECONDS,
) -> float | None:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        try:
            process = psutil.Process(int(pid))
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, ValueError, TypeError):
            process = None
        if process is not None:
            created = _process_create_time(process)
            if created is not None:
                return created
            try:
                if not process.is_running() or process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                    return None
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                return None
            except (psutil.AccessDenied, OSError, ValueError):
                pass
        if time.monotonic() >= deadline:
            return None
        time.sleep(PROCESS_CREATE_TIME_CAPTURE_POLL_SECONDS)


def _launch_started_at(active_run: Mapping[str, Any]) -> float | None:
    try:
        return float(active_run.get("started_at"))
    except (TypeError, ValueError):
        return None


def _expected_runner_names(active_run: Mapping[str, Any]) -> tuple[str, ...]:
    runner_script = str(active_run.get("runner_script") or "").strip()
    if runner_script:
        return (Path(runner_script).name.lower(),)

    command = active_run.get("command")
    if isinstance(command, Sequence) and not isinstance(command, (str, bytes, bytearray)):
        names = tuple(
            Path(str(token)).name.lower()
            for token in command
            if str(token).strip().lower().endswith(".py")
        )
        if names:
            return names
    return ()


def _process_matches_active_run(
    process: psutil.Process,
    active_run: Mapping[str, Any],
    *,
    allow_weak_identity: bool = True,
) -> bool:
    actual_created = _process_create_time(process)
    if actual_created is None:
        return False
    expected_created = active_run.get("process_create_time")
    try:
        expected_created_value = float(expected_created)
    except (TypeError, ValueError):
        if not allow_weak_identity:
            return False
        started_at = _launch_started_at(active_run)
        if started_at is None or abs(actual_created - started_at) > PROCESS_START_MATCH_TOLERANCE_SECONDS:
            return False
    else:
        if abs(actual_created - expected_created_value) > 1.0:
            return False

    expected_runner_names = _expected_runner_names(active_run)
    if not expected_runner_names:
        return True
    try:
        cmdline = tuple(Path(str(token)).name.lower() for token in process.cmdline())
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except (psutil.AccessDenied, OSError):
        return True
    return any(name in cmdline for name in expected_runner_names)


def _resolved_path_string(value: Any) -> str:
    try:
        return str(Path(str(value)).resolve(strict=False))
    except (OSError, ValueError):
        return str(value)


def _env_path_matches(actual: str | None, expected: Any) -> bool:
    if actual in (None, "") or expected in (None, ""):
        return False
    return os.path.normcase(_resolved_path_string(actual)) == os.path.normcase(_resolved_path_string(expected))


def _process_matches_active_run_environment(
    process: psutil.Process,
    active_run: Mapping[str, Any],
) -> bool:
    expected_session = str(
        active_run.get("transcript_session_id") or active_run.get("launch_id") or active_run.get("session_id") or ""
    ).strip()
    expected_progress_path = active_run.get("progress_path")
    expected_cleanup_manifest_path = active_run.get("cleanup_manifest_path")
    if not expected_session and not expected_progress_path and not expected_cleanup_manifest_path:
        return False
    try:
        environ = process.environ()
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, OSError, ValueError):
        return False
    if expected_session and str(environ.get(TRANSCRIPT_SESSION_ENV, "")).strip() == expected_session:
        return True
    if _env_path_matches(environ.get(PROGRESS_ENV_VAR), expected_progress_path):
        return True
    return _env_path_matches(environ.get(CLEANUP_MANIFEST_ENV), expected_cleanup_manifest_path)


def _active_run_has_environment_markers(active_run: Mapping[str, Any]) -> bool:
    return any(
        str(active_run.get(key) or "").strip()
        for key in ("transcript_session_id", "launch_id", "session_id", "progress_path", "cleanup_manifest_path")
    )


def _process_children(process: psutil.Process) -> tuple[psutil.Process, ...]:
    try:
        children = process.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, OSError, ValueError):
        return ()
    return tuple(child for child in children if _process_is_live(child))


def _active_run_environment_processes(active_run: Mapping[str, Any]) -> tuple[psutil.Process, ...]:
    if not _active_run_has_environment_markers(active_run):
        return ()
    matched: list[psutil.Process] = []
    for candidate in psutil.process_iter(["pid"]):
        if not _process_is_live(candidate):
            continue
        if _process_matches_active_run_environment(candidate, active_run):
            matched.append(candidate)
    return tuple(matched)


def active_run_process(
    active_run: Mapping[str, Any] | None,
    *,
    allow_weak_identity: bool = True,
) -> psutil.Process | None:
    """Resolve the recorded parent only when PID and process identity still match."""
    if not isinstance(active_run, Mapping):
        return None
    pid = active_run.get("pid")
    if pid is None:
        return None
    try:
        process = psutil.Process(int(pid))
        if not _process_is_live(process):
            return None
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, ValueError, TypeError):
        return None
    if not _process_matches_active_run(process, active_run, allow_weak_identity=allow_weak_identity):
        return None
    return process


def active_run_processes(
    active_run: Mapping[str, Any] | None,
    *,
    allow_weak_identity: bool = True,
) -> tuple[psutil.Process, ...]:
    """Return verified parent/children, or environment-marked survivors after restart."""
    if not isinstance(active_run, Mapping):
        return ()
    matched: list[psutil.Process] = []
    seen_pids: set[int] = set()

    parent = active_run_process(active_run, allow_weak_identity=allow_weak_identity)
    if parent is not None:
        matched.append(parent)
        seen_pids.add(int(parent.pid))
        for child in _process_children(parent):
            if int(child.pid) not in seen_pids:
                matched.append(child)
                seen_pids.add(int(child.pid))

    if parent is None:
        for candidate in _active_run_environment_processes(active_run):
            if int(candidate.pid) in seen_pids:
                continue
            matched.append(candidate)
            seen_pids.add(int(candidate.pid))
    return tuple(matched)


def active_run_is_running(active_run: Mapping[str, Any] | None) -> bool:
    """Return whether any process strongly associated with the run is live."""
    return bool(active_run_processes(active_run))


def launch_background_process(spec: LaunchSpec, *, ui_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Start one runner and atomically publish its process and diagnostic metadata."""
    command = build_command(spec)
    log_dir = LOGS_DIR / "dashboard"
    log_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = PROJECT_ROOT / "results" / "dashboard" / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    launch_id = _new_dashboard_launch_id()
    transcript_enabled, transcript_dir = _resolve_transcript_settings(command)
    started_at = time.time()
    log_path = log_dir / f"dashboard_run_{launch_id}.log"
    progress_path = progress_dir / f"dashboard_progress_{launch_id}.jsonl"
    label = f"Stages {','.join(str(stage_id) for stage_id in spec.normalized_stage_ids())}"
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    env = child_env(utf8_child_env())
    if spec.config_path:
        env[CONFIG_ENV_VAR] = str(resolve_config_path(spec.config_path))
    else:
        env.pop(CONFIG_ENV_VAR, None)
    env[PROGRESS_ENV_VAR] = str(progress_path)
    env[TRANSCRIPT_SESSION_ENV] = launch_id
    env.pop(TRANSCRIPT_PARENT_RUN_ENV, None)
    env.pop(TRANSCRIPT_RUN_ENV, None)
    with _active_run_manifest_guard():
        current_payload = _read_run_manifest_unlocked()
        current_active_run = _manifest_live_active_run(current_payload)
        if current_active_run is not None:
            if _spec_requests_cleanup(spec):
                active_label = str(
                    current_active_run.get("label")
                    or current_active_run.get("launch_id")
                    or current_active_run.get("session_id")
                    or "the active dashboard run"
                )
                raise RuntimeError(
                    "Clean launch aborted because another dashboard run is active "
                    f"({active_label}). Stop it before launching a clean run; no cleanup manifest was written."
                )
            return current_active_run

        cleanup_manifest_path = _write_cleanup_manifest(launch_id, spec)
        if cleanup_manifest_path is not None:
            env[CLEANUP_MANIFEST_ENV] = str(cleanup_manifest_path)

        with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
            log_handle.write(f"# dashboard launch @ {datetime.now().isoformat()}\n")
            log_handle.write(f"# launch_id: {launch_id}\n")
            log_handle.write(f"# cwd: {PROJECT_ROOT}\n")
            log_handle.write(f"# command: {format_command(command)}\n\n")
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
                env=env,
            )
        process_create_time = _capture_process_create_time(process.pid)
        launch_detail = _compact_active_run_launch_detail(
            launch_id=launch_id,
            command=command,
            spec=spec,
        )
        active_run = {
            "launch_id": launch_id,
            "session_id": launch_id,
            "pid": process.pid,
            "process_create_time": process_create_time,
            "runner_script": str(spec.runner_script()),
            "started_at": started_at,
            "log_path": str(log_path),
            "progress_path": str(progress_path),
            "cleanup_manifest_path": str(cleanup_manifest_path) if cleanup_manifest_path is not None else None,
            "transcript_session_id": launch_id,
            "transcript_dir": str(transcript_dir) if transcript_dir is not None else None,
            "transcript_enabled": transcript_enabled,
            "label": label,
            "runner": "pipeline" if spec.uses_pipeline_runner() else "core",
            "stage_ids": spec.normalized_stage_ids(),
            "modes": spec.normalized_modes(),
            **launch_detail,
        }
        payload = _merged_run_manifest_payload(current_payload, active_run=active_run, ui_state=ui_state)
        _write_run_manifest_payload_unlocked(payload)
        _write_dashboard_session_record(active_run)
        return active_run


def process_is_running(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        process = psutil.Process(int(pid))
        if not process.is_running():
            return False
        return process.status() not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
        return False


def _wait_for_exit(processes: Sequence[psutil.Process], *, timeout: float) -> list[psutil.Process]:
    tracked: list[psutil.Process] = []
    access_denied: list[psutil.Process] = []
    for process in processes:
        try:
            if process.is_running():
                tracked.append(process)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied:
            access_denied.append(process)
    if not tracked:
        return access_denied
    _, alive = psutil.wait_procs(tracked, timeout=timeout)
    return [*alive, *access_denied]


def _unique_live_processes(processes: Sequence[psutil.Process]) -> list[psutil.Process]:
    live: list[psutil.Process] = []
    seen: set[int] = set()
    for process in processes:
        try:
            pid = int(process.pid)
        except (TypeError, ValueError):
            continue
        if pid in seen:
            continue
        seen.add(pid)
        try:
            if process.is_running() and process.status() not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                live.append(process)
        except (psutil.NoSuchProcess, psutil.ZombieProcess, OSError, ValueError):
            continue
        except psutil.AccessDenied:
            live.append(process)
    return live


def stop_process_tree(pid: int | None, *, expected_create_time: float | None = None) -> StopStatus:
    """Stop a verified process tree, escalating from interrupt to terminate and kill."""
    if pid is None:
        return "not_found"
    try:
        process = psutil.Process(int(pid))
    except (TypeError, ValueError, psutil.NoSuchProcess, psutil.ZombieProcess):
        return "not_found"
    except psutil.AccessDenied:
        return "failed"
    if expected_create_time is not None:
        actual_created = _process_create_time(process)
        if actual_created is None or abs(actual_created - float(expected_create_time)) > 1.0:
            return "not_found"

    try:
        children = process.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return "stopped"
    except (psutil.AccessDenied, OSError, ValueError):
        return "failed"
    tracked = _unique_live_processes([*children, process])

    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)
        alive = _wait_for_exit(tracked, timeout=STOP_GRACE_TIMEOUT_SECONDS)
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        alive = _unique_live_processes(tracked)
    except (psutil.AccessDenied, OSError, SystemError, ValueError):
        alive = list(tracked)

    alive = _unique_live_processes([*alive, *_process_children(process), process])
    if not alive:
        return "stopped"

    for child in alive:
        if child.pid == process.pid:
            continue
        try:
            child.terminate()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied:
            return "failed"
    try:
        process.terminate()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        pass
    except psutil.AccessDenied:
        return "failed"

    alive = _wait_for_exit(
        _unique_live_processes([*alive, *_process_children(process), process]),
        timeout=STOP_TERMINATE_TIMEOUT_SECONDS,
    )
    alive = _unique_live_processes([*alive, *_process_children(process), process])
    if not alive:
        return "stopped"

    kill_errors = False
    for survivor in alive:
        try:
            survivor.kill()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied:
            kill_errors = True
            continue
    remaining = _wait_for_exit(
        _unique_live_processes([*alive, *_process_children(process), process]),
        timeout=STOP_KILL_TIMEOUT_SECONDS,
    )
    return "stopped" if not remaining and not kill_errors else "failed"


def stop_active_run(active_run: Mapping[str, Any] | None) -> StopStatus:
    """Stop only processes that strongly match persisted active-run identity."""

    # A started-at estimate is sufficient for telemetry, never for a destructive signal.
    process = active_run_process(active_run, allow_weak_identity=False)
    if process is None:
        matched_processes = active_run_processes(active_run, allow_weak_identity=False)
        if not matched_processes:
            return "not_found"
        statuses = [
            stop_process_tree(candidate.pid, expected_create_time=_process_create_time(candidate))
            for candidate in matched_processes
        ]
        if any(status == "failed" for status in statuses):
            return "failed"
        return "stopped" if any(status == "stopped" for status in statuses) else "not_found"
    expected_create_time: float | None = None
    if isinstance(active_run, Mapping):
        raw_create_time = active_run.get("process_create_time")
        try:
            expected_create_time = float(raw_create_time)
        except (TypeError, ValueError):
            expected_create_time = None
    status = stop_process_tree(process.pid, expected_create_time=expected_create_time)
    if status == "failed":
        return "failed"
    stopped_pids = {int(process.pid)}
    late_matches = tuple(
        candidate
        for candidate in active_run_processes(active_run, allow_weak_identity=False)
        if int(candidate.pid) not in stopped_pids
    )
    if not late_matches:
        return status
    late_statuses = [
        stop_process_tree(candidate.pid, expected_create_time=_process_create_time(candidate))
        for candidate in late_matches
    ]
    if any(late_status == "failed" for late_status in late_statuses):
        return "failed"
    return "stopped" if any(late_status == "stopped" for late_status in late_statuses) else status


def tail_log(path: str | Path, max_lines: int = 120, *, max_bytes: int | None = None) -> str:
    """Read a bounded UTF-8-safe log tail for live dashboard refreshes."""
    candidate = Path(path)
    if not candidate.exists():
        return ""
    if max_lines <= 0:
        return ""

    newline_budget = max_lines + 1
    chunk_size = 8192
    buffer = bytearray()
    with candidate.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        file_size = handle.tell()
        position = file_size
        byte_budget = max(0, int(max_bytes)) if max_bytes is not None else None
        while position > 0 and buffer.count(b"\n") <= newline_budget:
            if byte_budget is not None:
                remaining = byte_budget - len(buffer)
                if remaining <= 0:
                    break
                read_size = min(chunk_size, position, remaining)
            else:
                read_size = min(chunk_size, position)
            position -= read_size
            handle.seek(position)
            buffer[:0] = handle.read(read_size)

    text = buffer.decode("utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    return "".join(f"{line.rstrip(chr(13) + chr(10))}\n" for line in lines[-max_lines:])


def read_log(path: str | Path) -> str:
    candidate = Path(path)
    if not candidate.exists():
        return ""
    return candidate.read_text(encoding="utf-8", errors="replace")


def format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "0s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
