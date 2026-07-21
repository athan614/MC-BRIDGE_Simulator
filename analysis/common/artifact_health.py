"""Validate result artefacts before preview and quarantine unsafe outputs.

The dashboard treats these reports as a boundary between untrusted workspace files
and rendering code. Keep format-specific checks here so new result types can be
added without weakening path and preview safeguards elsewhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
import shutil
import stat as stat_module
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence

import pandas as pd

HealthStatus = Literal["healthy", "warning", "corrupt", "missing"]


@dataclass
class ArtifactHealthReport:
    """Serializable health assessment consumed by dashboard and maintenance views."""
    path: str
    kind: str
    status: HealthStatus
    summary: str
    details: list[str] = field(default_factory=list)
    preview_safe: bool = False
    skipped_rows: int = 0
    rows: int | None = None
    columns: list[str] = field(default_factory=list)
    quarantine_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _results_root(project_root: Path) -> Path:
    return (project_root / "results").resolve()


def _within_results(project_root: Path, path: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(_results_root(project_root))
        return True
    except ValueError:
        return False


def _is_reparse_or_symlink(path: Path) -> bool:
    if path.is_symlink():
        return True
    if os.name != "nt":
        return False
    try:
        attributes = path.stat(follow_symlinks=False).st_file_attributes
    except (AttributeError, OSError):
        return False
    return bool(attributes & stat_module.FILE_ATTRIBUTE_REPARSE_POINT)


def _indirect_artifact_report(candidate: Path, *, kind: str, label: str) -> ArtifactHealthReport | None:
    if not _is_reparse_or_symlink(candidate):
        return None
    return ArtifactHealthReport(
        path=str(candidate),
        kind=kind,
        status="warning",
        summary=f"{label} preview refused because the path is a symlink or reparse point.",
        preview_safe=False,
    )


def _wait_for_lock(path: Path, wait_lock_s: float = 0.25) -> None:
    lock = path.with_suffix(path.suffix + ".lock")
    t0 = time.time()
    while lock.exists() and (time.time() - t0) < wait_lock_s:
        time.sleep(0.05)


def _read_text_best_effort(path: Path, *, tail_chars: int = 12000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-tail_chars:]
    except Exception:
        return ""


def _capture_csv_preview(path: Path, *, max_rows: int | None = None) -> tuple[pd.DataFrame, int, str | None]:
    _wait_for_lock(path)
    bad_count = [0]

    def _capture_bad_line(_: list[str]) -> None:
        bad_count[0] += 1
        return None

    read_kwargs: dict[str, Any] = {
        "encoding_errors": "ignore",
        "on_bad_lines": _capture_bad_line,
        "engine": "python",
    }
    if max_rows is not None and max_rows > 0:
        read_kwargs["nrows"] = int(max_rows)
    try:
        df = pd.read_csv(str(path), **read_kwargs)
        return df, bad_count[0], None
    except Exception as exc:
        return pd.DataFrame(), bad_count[0], f"{type(exc).__name__}: {exc}"


def _csv_expectations(path: Path) -> tuple[list[tuple[str, ...]], list[list[str]]]:
    name = path.name.lower()
    required_groups: list[tuple[str, ...]] = []
    duplicate_key_candidates: list[list[str]] = []
    if "lod_vs_distance" in name:
        required_groups = [("distance_um",), ("lod_nm",)]
        duplicate_key_candidates = [["distance_um", "use_ctrl"], ["distance_um"]]
    elif "ser_vs_nm" in name:
        required_groups = [("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol", "Nm_per_symbol", "Nm"), ("ser", "SER")]
        duplicate_key_candidates = [
            ["pipeline_Nm_per_symbol", "use_ctrl"],
            ["pipeline.Nm_per_symbol", "use_ctrl"],
            ["Nm_per_symbol", "use_ctrl"],
            ["Nm", "use_ctrl"],
            ["pipeline_Nm_per_symbol"],
            ["pipeline.Nm_per_symbol"],
            ["Nm_per_symbol"],
            ["Nm"],
        ]
    elif "capacity_bounds" in name:
        required_groups = [
            ("mode",),
            ("soft_mi_proxy_bits_per_symbol", "I_soft_bits", "capacity_bits_per_symbol"),
        ]
    elif "snr_vs_ts" in name:
        required_groups = [("symbol_period_s", "ts_s"), ("snr_db", "snr_dB", "ser")]
    return required_groups, duplicate_key_candidates


def validate_csv_artifact(
    path: Path,
    *,
    kind: str = "result",
    max_preview_rows: int | None = None,
) -> tuple[pd.DataFrame, ArtifactHealthReport]:
    """Load a bounded CSV preview and report structural or integrity problems."""
    candidate = Path(path)
    if not candidate.exists():
        return pd.DataFrame(), ArtifactHealthReport(
            path=str(candidate),
            kind=kind,
            status="missing",
            summary="CSV artefact is missing.",
        )
    unsafe_report = _indirect_artifact_report(candidate, kind=kind, label="CSV artefact")
    if unsafe_report is not None:
        return pd.DataFrame(), unsafe_report

    df, skipped_rows, read_error = _capture_csv_preview(candidate, max_rows=max_preview_rows)
    details: list[str] = []
    if read_error is not None:
        details.append(read_error)
        return df, ArtifactHealthReport(
            path=str(candidate),
            kind=kind,
            status="corrupt",
            summary="CSV could not be parsed.",
            details=details,
            preview_safe=not df.empty,
            skipped_rows=skipped_rows,
            rows=int(len(df)) if not df.empty else None,
            columns=list(df.columns) if not df.empty else [],
        )

    required_groups, duplicate_key_candidates = _csv_expectations(candidate)
    missing_groups = [
        " / ".join(group)
        for group in required_groups
        if not any(column in df.columns for column in group)
    ]
    if missing_groups:
        details.append(f"Missing required column group(s): {', '.join(missing_groups)}")

    duplicate_warning = None
    for key_group in duplicate_key_candidates:
        if all(column in df.columns for column in key_group):
            duplicate_count = int(df.duplicated(subset=key_group, keep=False).sum())
            if duplicate_count > 0:
                duplicate_warning = f"Detected {duplicate_count} duplicate row(s) for key {', '.join(key_group)}."
                details.append(duplicate_warning)
            break

    meta_path = candidate.with_suffix(candidate.suffix + ".meta.json")
    if meta_path.exists():
        if _is_reparse_or_symlink(meta_path):
            details.append("Metadata sidecar is a symlink or reparse point and was not read.")
        else:
            try:
                json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                details.append(f"Metadata sidecar is unreadable: {type(exc).__name__}: {exc}")

    if skipped_rows > 0:
        details.append(f"Skipped {skipped_rows} malformed row(s) while loading a preview.")
    if max_preview_rows is not None and max_preview_rows > 0 and len(df) >= int(max_preview_rows):
        details.append(f"Preview limited to first {int(max_preview_rows)} row(s).")

    if missing_groups or skipped_rows > 0:
        status: HealthStatus = "corrupt" if kind in {"result", "checkpoint"} else "warning"
        summary = "CSV is malformed or structurally incomplete."
    elif duplicate_warning is not None or any("Metadata sidecar is unreadable" in item for item in details):
        status = "warning"
        summary = "CSV loaded, but integrity warnings were detected."
    else:
        status = "healthy"
        summary = "CSV loaded successfully."

    return df, ArtifactHealthReport(
        path=str(candidate),
        kind=kind,
        status=status,
        summary=summary,
        details=details,
        preview_safe=True,
        skipped_rows=skipped_rows,
        rows=int(len(df)),
        columns=list(df.columns),
    )


def validate_json_artifact(path: Path, *, kind: str = "cache", require_mapping: bool = True) -> tuple[Any | None, ArtifactHealthReport]:
    """Load JSON only from direct files and describe failures without raising them."""
    candidate = Path(path)
    if not candidate.exists():
        return None, ArtifactHealthReport(
            path=str(candidate),
            kind=kind,
            status="missing",
            summary="JSON artefact is missing.",
        )
    unsafe_report = _indirect_artifact_report(candidate, kind=kind, label="JSON artefact")
    if unsafe_report is not None:
        return None, unsafe_report

    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, ArtifactHealthReport(
            path=str(candidate),
            kind=kind,
            status="corrupt",
            summary="JSON artefact could not be parsed.",
            details=[f"{type(exc).__name__}: {exc}"],
            preview_safe=bool(_read_text_best_effort(candidate)),
        )

    if require_mapping and not isinstance(payload, dict):
        return payload, ArtifactHealthReport(
            path=str(candidate),
            kind=kind,
            status="corrupt",
            summary="JSON artefact has an unexpected top-level type.",
            details=[f"Expected an object/dict, found {type(payload).__name__}."],
            preview_safe=True,
        )

    return payload, ArtifactHealthReport(
        path=str(candidate),
        kind=kind,
        status="healthy",
        summary="JSON artefact loaded successfully.",
        preview_safe=True,
    )


def quarantine_artifact(
    path: Path,
    *,
    project_root: Path,
    reason: str,
    details: Optional[dict[str, Any]] = None,
    stamp: str | None = None,
) -> Path | None:
    """Move one results artefact into quarantine and record its original location."""
    candidate = Path(path)
    if not candidate.exists():
        return None
    if not _within_results(project_root, candidate):
        raise RuntimeError(f"Refusing to quarantine outside results/: {candidate}")

    results_root = _results_root(project_root)
    quarantine_stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    relative = candidate.resolve(strict=False).relative_to(results_root)
    destination = results_root / "quarantine" / quarantine_stamp / relative
    if destination.exists():
        suffix = 1
        while True:
            alt = destination.with_name(f"{destination.name}__{suffix}")
            if not alt.exists():
                destination = alt
                break
            suffix += 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(candidate), str(destination))

    metadata_path = destination.with_name(destination.name + ".quarantine.json")
    payload = {
        "reason": reason,
        "original_path": str(relative).replace("\\", "/"),
        "quarantined_at": time.time(),
        "quarantine_path": str(destination.relative_to(results_root)).replace("\\", "/"),
        "details": details or {},
    }
    metadata_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination


def quarantine_artifact_bundle(
    paths: Iterable[Path],
    *,
    project_root: Path,
    reason: str,
    details: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Quarantine related artefacts under one timestamp for later inspection."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    moved: list[str] = []
    errors: list[str] = []
    for target in dict.fromkeys(Path(path) for path in paths):
        if not target.exists():
            continue
        try:
            quarantined = quarantine_artifact(
                target,
                project_root=project_root,
                reason=reason,
                details=details,
                stamp=stamp,
            )
        except Exception as exc:
            errors.append(f"{target}: {exc}")
            continue
        if quarantined is not None:
            moved.append(str(quarantined))
    return {"quarantined": moved, "errors": errors}
