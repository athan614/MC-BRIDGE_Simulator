"""CLI bridges shared by independently runnable stage modules.

Helpers merge stage-required flags with user tokens, reject conflicting raw
arguments, and delegate to the established core or master runner. This preserves
one parser and one resume policy while allowing every stage to remain directly
addressable.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

from analysis.common.child_process import child_env

project_root = Path(__file__).resolve().parents[2]
analysis_dir = project_root / "analysis"

STAGE_RAW_CLI_ENABLED = frozenset({8, 9, 10, 11})
PROTECTED_STAGE_RAW_FLAGS: dict[int, tuple[str, ...]] = {
    8: (
        "--force",
        "--fsync-logs",
        "--freeze-calibration",
        "--logdir",
        "--no-log",
        "--point-workers",
        "--progress",
        "--resume",
    ),
    9: (
        "--anchor-nm-policy",
        "--distance-um",
        "--enable-isi",
        "--force",
        "--fsync-logs",
        "--logdir",
        "--mode",
        "--nm",
        "--no-ctrl",
        "--no-log",
        "--output-dir",
        "--output-prefix",
        "--progress",
        "--resume",
        "--suffix",
        "--ts-grid",
        "--with-ctrl",
    ),
    10: (
        "--ablation",
        "--modes",
        "--progress",
        "--resume",
    ),
}


def _coerce_argv(argv: Sequence[str] | None) -> List[str]:
    return list(sys.argv[1:] if argv is None else argv)


def _replace_option(argv: Sequence[str], flag: str, value: str) -> List[str]:
    cleaned: List[str] = []
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token == flag:
            skip_next = True
            continue
        if token.startswith(f"{flag}="):
            continue
        cleaned.append(token)
    cleaned.extend([flag, value])
    return cleaned


def _ensure_flag(argv: Sequence[str], flag: str) -> List[str]:
    if any(token == flag or token.startswith(f"{flag}=") for token in argv):
        return list(argv)
    return [*argv, flag]


def _drop_flags(argv: Sequence[str], *flags: str) -> List[str]:
    remove = set(flags)
    return [
        token
        for token in argv
        if token not in remove and not any(token.startswith(f"{flag}=") for flag in remove)
    ]


def _ensure_study(argv: Sequence[str], study: str) -> List[str]:
    merged: List[str] = []
    existing: List[str] = []
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token == "--studies":
            skip_next = True
            continue
        if token.startswith("--studies="):
            continue
        merged.append(token)
    for idx, token in enumerate(argv):
        if token == "--studies" and idx + 1 < len(argv):
            existing.extend(part.strip() for part in str(argv[idx + 1]).split(",") if part.strip())
        elif token.startswith("--studies="):
            existing.extend(part.strip() for part in token.split("=", 1)[1].split(",") if part.strip())
    if study not in existing:
        existing.append(study)
    if existing:
        merged.extend(["--studies", ",".join(existing)])
    return merged


def _run_script(script_name: str, argv: Sequence[str]) -> int:
    cmd = [sys.executable, "-u", str(analysis_dir / script_name), *argv]
    return subprocess.call(cmd, cwd=project_root, env=child_env())


def stage_raw_cli_enabled(stage_id: int) -> bool:
    """Return whether a stage exposes expert child-argument passthrough."""
    return int(stage_id) in STAGE_RAW_CLI_ENABLED


def _split_windows_cli(raw: str) -> List[str]:
    from ctypes import POINTER, byref, c_int, c_void_p, c_wchar_p, windll

    argc = c_int()
    command_line_to_argv = windll.shell32.CommandLineToArgvW
    command_line_to_argv.argtypes = [c_wchar_p, POINTER(c_int)]
    command_line_to_argv.restype = POINTER(c_wchar_p)

    local_free = windll.kernel32.LocalFree
    local_free.argtypes = [c_void_p]
    local_free.restype = c_void_p

    argv = command_line_to_argv(raw, byref(argc))
    if not argv:
        raise ValueError("Could not parse Windows CLI arguments.")
    try:
        return [argv[index] for index in range(argc.value)]
    finally:
        local_free(argv)


def split_cli_tokens(raw: str, *, windows: bool | None = None) -> List[str]:
    """Tokenize a user-supplied command fragment with platform-native rules."""
    clean = str(raw or "").strip()
    if not clean:
        return []
    if windows is None:
        windows = sys.platform.startswith("win")
    if windows:
        return _split_windows_cli(clean)
    return shlex.split(clean)


def join_cli_tokens(tokens: Sequence[str], *, windows: bool | None = None) -> str:
    """Serialize tokens for display without changing their round-trip meaning."""
    normalized = [str(token) for token in tokens]
    if windows is None:
        windows = sys.platform.startswith("win")
    if windows:
        return subprocess.list2cmdline(normalized)
    return shlex.join(normalized)


def validate_stage_extra_tokens(tokens: Sequence[str], stage_id: int) -> List[str]:
    """Reject passthrough tokens that could override suite-owned invariants."""
    stage_id = int(stage_id)
    if not stage_raw_cli_enabled(stage_id):
        raise ValueError(f"Stage {stage_id} does not support expert child CLI passthrough.")
    normalized = [str(token) for token in tokens]
    protected = PROTECTED_STAGE_RAW_FLAGS.get(stage_id, ())
    blocked = [
        token
        for token in normalized
        if any(token == flag or token.startswith(f"{flag}=") for flag in protected)
    ]
    protected_set = set(protected)
    abbreviated = []
    for token in normalized:
        flag = str(token).split("=", 1)[0]
        if not flag.startswith("--") or flag in protected_set:
            continue
        if any(protected_flag.startswith(flag) for protected_flag in protected_set):
            abbreviated.append(token)
    if blocked:
        blocked_display = ", ".join(dict.fromkeys(blocked))
        raise ValueError(
            f"Stage {stage_id} expert CLI cannot override suite-owned flags: {blocked_display}."
        )
    if abbreviated:
        abbreviated_display = ", ".join(dict.fromkeys(abbreviated))
        raise ValueError(
            f"Stage {stage_id} expert CLI cannot use abbreviated suite-owned flags: {abbreviated_display}."
        )
    return normalized


def parse_stage_extra_args(raw: str, stage_id: int, *, windows: bool | None = None) -> List[str]:
    """Parse and validate a stage's expert child-argument fragment."""
    stage_id = int(stage_id)
    clean = str(raw or "").strip()
    if not clean:
        return []
    if not stage_raw_cli_enabled(stage_id):
        raise ValueError(f"Stage {stage_id} does not support expert child CLI passthrough.")
    tokens = split_cli_tokens(clean, windows=windows)
    return validate_stage_extra_tokens(tokens, stage_id)


def stage_extra_args(args: argparse.Namespace, stage_id: int) -> List[str]:
    """Read validated expert arguments for a stage from a parsed namespace."""
    raw = getattr(args, f"stage{int(stage_id)}_extra_args", "") or ""
    if not raw:
        return []
    return parse_stage_extra_args(raw, int(stage_id))


def run_final_stage(stage_id: int, argv: Sequence[str] | None = None) -> int:
    """Run one core stage through the canonical core CLI."""
    args = _coerce_argv(argv)
    args = _replace_option(args, "--run-stages", str(stage_id))
    return _run_script("run_core_stages.py", args)


def run_master_stage(
    stage_id: int,
    argv: Sequence[str] | None = None,
    *,
    required_flags: Sequence[str] = (),
    remove_flags: Sequence[str] = (),
    studies: Sequence[str] = (),
) -> int:
    """Run one post-simulation stage through the canonical master CLI."""
    args = _coerce_argv(argv)
    args = _drop_flags(args, *remove_flags)
    args = _replace_option(args, "--run-stages", str(stage_id))
    for flag in required_flags:
        args = _ensure_flag(args, flag)
    for study in studies:
        args = _ensure_study(args, study)
    return _run_script("run_master.py", args)
