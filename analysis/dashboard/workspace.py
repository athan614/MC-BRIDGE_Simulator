"""Discover, preview, and maintain dashboard-visible workspace artefacts.

This module is the filesystem boundary for the dashboard. Reads are confined to
known workspace roots; destructive actions revalidate paths, reject links and
active locks, and stage removals before recursive deletion. Add new result
categories here rather than teaching individual views to traverse the repository.
"""

from __future__ import annotations

import ast
import csv
from datetime import datetime
import json
import os
import shutil
import stat as stat_module
from pathlib import Path
from typing import Any, Iterable, Sequence
from uuid import uuid4

import pandas as pd
import yaml

from analysis.common.artifact_health import (
    ArtifactHealthReport,
    quarantine_artifact_bundle,
    validate_csv_artifact,
    validate_json_artifact,
)
from analysis.common.maintenance_suite import (
    MaintenanceContext,
    clear_distance,
    clear_lod_state,
    clear_nm,
    clear_seed_cache,
    clear_threshold_cache,
    reset_stage,
    resolve_stage_reset_targets,
)
from analysis.dashboard.state_paths import dashboard_state_dir, dashboard_state_dir_is_overridden
from analysis.dashboard.stage_details import infer_stage_id, stage_detail, stage_ids_from_metadata
from analysis.stages.catalog import CORE_STAGE_IDS as CORE_STAGE_ID_SET, STAGE_ENTRYPOINTS, sort_stage_ids, stage_display_code

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = RESULTS_DIR / "data"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
LOGS_DIR = RESULTS_DIR / "logs"
CACHE_DIR = RESULTS_DIR / "cache"
DASHBOARD_DIR = RESULTS_DIR / "dashboard"
DELETE_STAGING_DIR = RESULTS_DIR / ".dashboard_delete_staging"
QUARANTINE_DIR = RESULTS_DIR / "quarantine"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_ROOTS: dict[str, Path] = {
    "data": DATA_DIR,
    "figures": FIGURES_DIR,
    "logs": LOGS_DIR,
    "cache": CACHE_DIR,
    "tables": TABLES_DIR,
    "dashboard": DASHBOARD_DIR,
    "quarantine": QUARANTINE_DIR,
}
WORKSPACE_CATEGORY_LABELS: dict[str, str] = {
    "data": "Datasets",
    "figures": "Figures",
    "logs": "Logs",
    "cache": "Cache",
    "tables": "Tables",
    "dashboard": "Dashboard state",
    "quarantine": "Quarantine",
    "other": "Other results",
}
PRESERVED_WORKSPACE_CATEGORIES: frozenset[str] = frozenset({"dashboard", "quarantine"})
CLEAR_ALL_PRESERVED_CATEGORIES: frozenset[str] = PRESERVED_WORKSPACE_CATEGORIES
WORKSPACE_GROUP_LABELS: dict[str, str] = {
    "parent": "Parent folder",
    "stage": "Stage",
    "category": "Category",
    "suffix": "File type",
}
CORE_STAGE_IDS = sort_stage_ids(CORE_STAGE_ID_SET)
DATASET_PREVIEW_ROWS = 250
DATASET_PLOT_ROWS = 100_000
DEFAULT_WORKSPACE_SEARCH_LIMIT = 500
DEFAULT_WORKSPACE_SEARCH_SCAN_LIMIT = 5_000

PREFERRED_X_COLUMNS = (
    "distance_um",
    "Nm",
    "Nm_per_symbol",
    "symbol_period_s",
    "ts_s",
    "guard_factor",
    "gm_S",
    "C_tot_F",
    "alpha_H",
)
PREFERRED_Y_COLUMNS = (
    "SER",
    "ser",
    "lod_nm",
    "snr_db",
    "snr_dB",
    "soft_mi_proxy_bits_per_symbol",
    "soft_mi_proxy_bits_per_s",
    "I_soft_bits",
    "capacity_bits_per_symbol",
    "capacity_bps",
    "guard_penalty_db",
)
PREFERRED_COLOR_COLUMNS = (
    "mode",
    "modulation",
    "use_ctrl",
    "study",
    "metric",
)


def repo_relative(path: Path) -> str:
    try:
        rel = path.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = path
    return str(rel).replace("\\", "/")


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def format_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def load_default_config_text() -> str:
    return CONFIG_PATH.read_text(encoding="utf-8")


def load_default_config() -> dict[str, Any]:
    payload = yaml.safe_load(load_default_config_text())
    return payload if isinstance(payload, dict) else {}


def config_highlights(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    pipe = cfg.get("pipeline", {})
    noise = cfg.get("noise", {})
    oect = cfg.get("oect", {})
    detection = cfg.get("detection", {})
    return [
        ("Mode baseline", str(pipe.get("modulation", "Hybrid"))),
        ("Anchor distance", f"{pipe.get('distance_um', '—')} um"),
        ("Warm-start Nm", f"{pipe.get('Nm_per_symbol', '—')}"),
        ("Symbol period", f"{pipe.get('symbol_period_s', '—')} s"),
        ("Guard factor", f"{pipe.get('guard_factor', '—')}"),
        ("Detector", str(pipe.get("detector_mode", detection.get("detector_mode", "zscore")))),
        ("Noise correlation", f"{noise.get('rho_corr', '—')}"),
        ("gm / C", f"{oect.get('gm_S', '—')} S / {oect.get('C_tot_F', '—')} F"),
    ]


def _path_within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve(strict=False).relative_to(root.resolve(strict=False))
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


def preview_safety_error(path: Path) -> str | None:
    """Return a refusal reason when an artefact is unsafe for dashboard preview."""
    candidate = Path(path)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        return f"Refused to preview unresolved artefact path: {exc}"
    if not _path_within(RESULTS_DIR, resolved):
        return f"Refused to preview artefact outside results/: {candidate}"
    if _is_reparse_or_symlink(candidate):
        return f"Refused to preview symlink or reparse-point artefact: {repo_relative(candidate)}"
    return None


def _delete_staging_path_for(target: Path) -> Path:
    DELETE_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    stem = target.name or "path"
    return DELETE_STAGING_DIR / f"{stem}.{uuid4().hex}.delete"


def _relocate_for_deletion(target: Path) -> Path:
    """Atomically detach a target from its public path before recursive removal."""
    staging_path = _delete_staging_path_for(target)
    target.replace(staging_path)
    return staging_path


def _delete_relocated_path(path: Path) -> None:
    if _is_reparse_or_symlink(path):
        raise RuntimeError(f"Refused to recursively delete relocated symlink or reparse point: {path}")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def ensure_results_tree() -> None:
    """Restore the stable results directory contract after maintenance operations."""
    for root in RESULTS_ROOTS.values():
        root.mkdir(parents=True, exist_ok=True)


def _directory_stats(path: Path) -> tuple[int, int]:
    file_count = 0
    size_bytes = 0
    if not path.exists():
        return file_count, size_bytes
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        file_count += 1
        try:
            size_bytes += child.stat().st_size
        except OSError:
            continue
    return file_count, size_bytes


def _directory_stats_by_ancestor(root: Path) -> dict[Path, tuple[int, int]]:
    """Aggregate recursive file counts/sizes for every directory under root in one walk."""

    stats: dict[Path, list[int]] = {}
    if not root.exists():
        return {}
    resolved_root = root.resolve(strict=False)
    for child in root.rglob("*"):
        if not child.is_file():
            continue
        try:
            size_bytes = child.stat().st_size
        except OSError:
            size_bytes = 0
        try:
            parent = child.parent.resolve(strict=False)
            parent.relative_to(resolved_root)
        except ValueError:
            continue
        while True:
            entry = stats.setdefault(parent, [0, 0])
            entry[0] += 1
            entry[1] += size_bytes
            if parent == resolved_root:
                break
            parent = parent.parent
    return {path: (values[0], values[1]) for path, values in stats.items()}


def infer_stage_ids(path_like: str | Path, *, metadata: Any = None) -> tuple[int, ...]:
    explicit_stage_ids = stage_ids_from_metadata(metadata)
    if explicit_stage_ids:
        return explicit_stage_ids
    candidate = str(path_like).replace("\\", "/").lower()
    path = Path(str(path_like))
    if path.name.startswith("thresholds_") and path.suffix.lower() == ".json":
        return CORE_STAGE_IDS
    if "_s" in path.stem:
        try:
            suffix = path.stem.rsplit("_s", 1)[1]
            suffix = suffix.split(".", 1)[0]
            tokens = [int(token) for token in suffix.split("_", 1)[0].split("-") if token.isdigit()]
            if tokens:
                return tuple(sorted(set(tokens)))
        except Exception:
            pass
    stage_id = infer_stage_id(candidate)
    return (stage_id,) if stage_id is not None else ()


def stage_label(stage_ids: Iterable[int]) -> str:
    resolved = sort_stage_ids(stage_ids)
    if not resolved:
        return "Unclassified"
    if resolved == CORE_STAGE_IDS:
        return "01 / 02A / 02B / 03 / 04 Core calibration + sweeps"
    if len(resolved) == 1:
        detail = stage_detail(resolved[0])
        title = detail.title if detail is not None else "Unclassified"
        return f"{stage_display_code(resolved[0])} {title}"
    return ", ".join(stage_display_code(stage_id) for stage_id in resolved)


def artifact_description(path: Path, category: str, *, stage_ids: Iterable[int] = (), is_dir: bool = False) -> str:
    candidate = repo_relative(path).lower()
    resolved_stage_ids = tuple(sorted({int(stage_id) for stage_id in stage_ids}))
    stage_blurb = ""
    if resolved_stage_ids and resolved_stage_ids != CORE_STAGE_IDS:
        detail = stage_detail(resolved_stage_ids[0])
        if detail is not None:
            stage_blurb = f" Stage {stage_display_code(resolved_stage_ids[0])}: {detail.scientific_goal}"

    if path.name.endswith(".meta.json"):
        return "Sidecar metadata written next to a CSV for crash-safe resume, provenance, and dedupe bookkeeping."
    if path.suffix.lower() == ".lock":
        return "Lock file guarding concurrent writes to the paired artefact."
    if "dashboard_progress_" in path.name:
        return "Structured progress-event stream emitted by dashboard-launched runs."
    if "dashboard_run_" in path.name:
        return "Captured stdout/stderr from a dashboard-launched run."
    if path.name.endswith(".transcript.log"):
        return "Normalized diagnostic transcript with semantic progress snapshots for a run."
    if path.name.endswith(".raw.log"):
        return "Raw stdout/stderr chunk capture preserving carriage returns and partial writes."
    if path.name.endswith(".events.jsonl"):
        return "Structured run-transcript event stream for tasks, workers, status changes, and transcript lines."
    if path.name.endswith(".manifest.json"):
        return "Manifest linking transcript, raw capture, event stream, and run/session metadata."
    if path.name == "maintenance.log":
        return "Maintenance action log showing what was removed and whether any deletion failed."
    if category == "cache":
        if path.name.startswith("thresholds_"):
            return "Cached detector thresholds reused across compatible core runs (01 / 02A / 02B / 03 / 04)."
        if "lod_state" in candidate:
            return "LoD checkpoint state used to resume distance searches without recomputing completed points."
        if "lod_search" in candidate or "lod_validation" in candidate or "lod_sigma" in candidate:
            return "LoD search/validation cache reused by Stage 2."
        if "ser_vs_nm" in candidate or "nm_refine" in candidate or "ser_refine" in candidate:
            return "Per-seed SER sweep cache used to accelerate or resume Stage 1."
        if "device_fom" in candidate:
            return "Device FoM sweep cache reused by Stage 3."
        if "guard_frontier" in candidate or "guard_tradeoff" in candidate or "isi_tradeoff" in candidate:
            return "Guard/ISI intermediate state used by Stage 4 timing sweeps."
        if is_dir:
            return "Cached intermediate results and per-seed state under `results/cache`."
        return "Cache artefact stored under `results/cache`."
    if category == "data":
        if "ser_vs_nm" in candidate:
            return "Stage 1 SER versus emitted molecule count dataset."
        if "lod_vs_distance" in candidate:
            return "Stage 02A LoD versus diffusion distance dataset."
        if "hybrid_hds_grid" in candidate:
            return "Stage 02B Hybrid HDS grid dataset."
        if "device_fom" in candidate:
            return "Stage 03 device figure-of-merit sweep dataset."
        if "guard_frontier" in candidate or "guard_tradeoff" in candidate or "isi_grid" in candidate:
            return "Stage 4 guard/ISI trade-off dataset."
        if "sensitivity_" in candidate:
            return "Stage 8 sensitivity sweep dataset covering transport, binding, device, or correlation perturbations."
        if "snr_vs_ts" in candidate or "snr_panels_summary" in candidate or "stage09_parts" in candidate:
            return "Stage 9 symbol-period sweep dataset or merged timing summary."
        if "capacity_bounds" in candidate:
            return "Stage 10 memoryless scalar decision-statistic soft-MI proxy export; not sequence information rate."
        if "table_" in candidate or "summary_" in candidate:
            return "Structured summary or table export generated by an analysis stage."
        return f"Structured data artefact stored under `results/data`.{stage_blurb}"
    if category == "figures":
        if "fig_sensitivity" in candidate:
            return "Stage 8 sensitivity figure export."
        if "fig_snr" in candidate or "snr_panels" in candidate:
            return "Stage 9 timing/ISI figure export."
        if "fig_capacity" in candidate:
            return "Stage 10 memoryless scalar decision-statistic soft-MI proxy figure."
        if "hybrid_multidim" in candidate:
            return "Stage 11 Hybrid multidimensional benchmark figure."
        return f"Rendered figure artefact stored under `results/figures`.{stage_blurb}"
    if category == "logs":
        return f"Execution log captured under `results/logs`.{stage_blurb}"
    if category == "tables":
        return f"Tabular analysis artefact stored under `results/tables`.{stage_blurb}"
    if category == "dashboard":
        return "Dashboard-owned state file such as a config override or progress stream."
    if category == "quarantine":
        return "Quarantined artefact preserved for inspection instead of silent overwrite or deletion."
    if category == "other":
        return f"Custom or unclassified result artefact stored under `{repo_relative(path.parent)}`.{stage_blurb}"
    return f"Workspace artefact under `{repo_relative(path.parent)}`.{stage_blurb}"


def related_artifact_paths(path: Path) -> list[Path]:
    """Return recognized sidecars and branches that form one logical artefact."""
    related = [path]
    if path.is_file() and path.suffix.lower() == ".csv":
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        lock_path = path.with_suffix(path.suffix + ".lock")
        if meta_path.exists():
            related.append(meta_path)
        if lock_path.exists():
            related.append(lock_path)
    return related


def _workspace_record(
    path: Path,
    *,
    category: str,
    size_bytes: int | None = None,
    modified: float | None = None,
    is_dir: bool | None = None,
    file_count: int | None = None,
) -> dict[str, Any]:
    resolved_is_dir = path.is_dir() if is_dir is None else is_dir
    if size_bytes is None or modified is None:
        try:
            stat = path.stat()
        except OSError:
            stat = None
        if modified is None:
            modified = stat.st_mtime if stat is not None else 0.0
        if size_bytes is None:
            if resolved_is_dir:
                _, size_bytes = _directory_stats(path)
            else:
                size_bytes = stat.st_size if stat is not None else 0
    stage_ids = infer_stage_ids(repo_relative(path), metadata=_stage_metadata_payload_for_path(path))
    primary_stage_id = stage_ids[0] if len(stage_ids) == 1 else None
    return {
        "path": path,
        "relative_path": repo_relative(path),
        "name": path.name,
        "parent": repo_relative(path.parent),
        "size_bytes": int(size_bytes),
        "size_label": format_bytes(int(size_bytes)),
        "modified": float(modified),
        "modified_label": format_timestamp(float(modified)) if modified else "—",
        "stage_id": primary_stage_id,
        "stage_ids": stage_ids,
        "stage_title": stage_label(stage_ids),
        "category": category,
        "category_label": WORKSPACE_CATEGORY_LABELS.get(category, category.title()),
        "is_dir": resolved_is_dir,
        "file_count": file_count,
        "description": artifact_description(path, category, stage_ids=stage_ids, is_dir=resolved_is_dir),
    }


def _artifact_records(root: Path, suffixes: Iterable[str], *, category: str) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    wanted = {suffix.lower() for suffix in suffixes}
    records: list[dict[str, Any]] = []
    for path in root.rglob("*"):
        if preview_safety_error(path) is not None or not path.is_file() or path.suffix.lower() not in wanted:
            continue
        records.append(_workspace_record(path, category=category))
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records


def discover_datasets() -> list[dict[str, Any]]:
    return _artifact_records(DATA_DIR, (".csv",), category="data")


def discover_figures() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rasters = _artifact_records(FIGURES_DIR, (".png", ".jpg", ".jpeg", ".webp"), category="figures")
    vectors = _artifact_records(FIGURES_DIR, (".pdf", ".svg"), category="figures")
    return rasters, vectors


def discover_logs() -> list[dict[str, Any]]:
    return _artifact_records(LOGS_DIR, (".log", ".txt", ".jsonl"), category="logs")


def discover_tables() -> list[dict[str, Any]]:
    return _artifact_records(TABLES_DIR, (".csv", ".tex", ".md"), category="tables")


def discover_dashboard_artifacts() -> list[dict[str, Any]]:
    return _artifact_records(DASHBOARD_DIR, (".jsonl", ".json", ".yaml", ".yml", ".txt"), category="dashboard")


def discover_quarantine_items() -> list[dict[str, Any]]:
    if not QUARANTINE_DIR.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in QUARANTINE_DIR.rglob("*"):
        if not path.is_file():
            continue
        records.append(_workspace_record(path, category="quarantine"))
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records


def discover_cache_entries(max_depth: int = 3) -> list[dict[str, Any]]:
    if not CACHE_DIR.exists():
        return []
    records: list[dict[str, Any]] = []
    stats_by_dir = _directory_stats_by_ancestor(CACHE_DIR)
    for path in CACHE_DIR.rglob("*"):
        if path.name.startswith("."):
            continue
        try:
            depth = len(path.relative_to(CACHE_DIR).parts)
        except ValueError:
            continue
        if path.is_dir():
            if depth > max_depth:
                continue
            file_count, size_bytes = stats_by_dir.get(path.resolve(strict=False), (0, 0))
            if file_count == 0 and depth > 1:
                continue
            try:
                modified = path.stat().st_mtime
            except OSError:
                modified = 0.0
            records.append(
                _workspace_record(
                    path,
                    category="cache",
                    size_bytes=size_bytes,
                    modified=modified,
                    is_dir=True,
                    file_count=file_count,
                )
            )
            continue
        if depth > max_depth and path.suffix.lower() not in {".json", ".lock"}:
            continue
        records.append(_workspace_record(path, category="cache"))
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records


def discover_other_results_items() -> list[dict[str, Any]]:
    if not RESULTS_DIR.exists():
        return []
    known_roots = {root.resolve(strict=False) for root in RESULTS_ROOTS.values()}
    records: list[dict[str, Any]] = []
    for path in RESULTS_DIR.iterdir():
        if path.name.startswith("."):
            continue
        if path.resolve(strict=False) in known_roots:
            continue
        category = "other"
        if path.is_dir():
            file_count, size_bytes = _directory_stats(path)
            records.append(
                _workspace_record(
                    path,
                    category=category,
                    size_bytes=size_bytes,
                    modified=path.stat().st_mtime,
                    is_dir=True,
                    file_count=file_count,
                )
            )
            continue
        records.append(_workspace_record(path, category=category))
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records


def discover_workspace_items() -> list[dict[str, Any]]:
    """Return normalized records across every dashboard-visible result category."""
    raster_figures, vector_figures = discover_figures()
    records = [
        *discover_datasets(),
        *raster_figures,
        *vector_figures,
        *discover_logs(),
        *discover_tables(),
        *discover_dashboard_artifacts(),
        *discover_quarantine_items(),
        *discover_cache_entries(),
        *discover_other_results_items(),
    ]
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records


def workspace_category_for_path(path: Path) -> str:
    candidate = Path(path)
    try:
        parts = candidate.resolve(strict=False).relative_to(RESULTS_DIR.resolve(strict=False)).parts
    except ValueError:
        return "dashboard"
    if not parts:
        return "dashboard"
    token = parts[0].lower()
    return token if token in WORKSPACE_CATEGORY_LABELS else "other"


def workspace_record_for_path(path: Path, *, include_dir_stats: bool = True) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    if candidate.resolve(strict=False) == RESULTS_DIR.resolve():
        raise ValueError("Use a dedicated folder summary for the results root.")
    category = workspace_category_for_path(candidate)
    if candidate.is_dir():
        modified = candidate.stat().st_mtime
        if include_dir_stats:
            file_count, size_bytes = _directory_stats(candidate)
        else:
            file_count, size_bytes = None, 0
        return _workspace_record(
            candidate,
            category=category,
            size_bytes=size_bytes,
            modified=modified,
            is_dir=True,
            file_count=file_count,
        )
    return _workspace_record(candidate, category=category)


def _workspace_query_tokens(query: str) -> tuple[str, ...]:
    return tuple(token.lower() for token in str(query).replace(",", " ").split() if token.strip())


def _path_matches_workspace_query(path: Path, tokens: Sequence[str]) -> bool:
    if not tokens:
        return True
    haystack = " ".join(
        (
            repo_relative(path),
            path.name,
            repo_relative(path.parent),
            path.suffix,
        )
    ).lower()
    return all(token in haystack for token in tokens)


def discover_workspace_children(
    parent: Path,
    *,
    recursive: bool = False,
    include_dir_stats: bool = True,
    query: str = "",
    limit: int | None = None,
    scan_limit: int | None = None,
) -> list[dict[str, Any]]:
    candidate = Path(parent)
    if not candidate.exists() or not candidate.is_dir() or not _path_within(RESULTS_DIR, candidate):
        return []
    tokens = _workspace_query_tokens(query)
    result_limit = int(limit) if limit is not None else None
    if result_limit is not None and result_limit <= 0:
        return []
    scan_limit_value = int(scan_limit) if scan_limit is not None else None
    if scan_limit_value is not None and scan_limit_value <= 0:
        return []
    iterator = candidate.rglob("*") if recursive else candidate.iterdir()
    records: list[dict[str, Any]] = []
    scanned = 0
    for child in iterator:
        scanned += 1
        if scan_limit_value is not None and scanned > scan_limit_value:
            break
        if not _path_within(RESULTS_DIR, child):
            continue
        if not _path_matches_workspace_query(child, tokens):
            continue
        try:
            records.append(workspace_record_for_path(child, include_dir_stats=include_dir_stats))
        except (FileNotFoundError, PermissionError, OSError, ValueError):
            continue
        if result_limit is not None and len(records) >= result_limit:
            break
    if recursive:
        records.sort(key=lambda item: (str(item["relative_path"]).lower(),))
    else:
        records.sort(
            key=lambda item: (
                0 if bool(item.get("is_dir", False)) else 1,
                str(item["name"]).lower(),
                str(item["relative_path"]).lower(),
            )
        )
    return records


def workspace_breadcrumbs(path: Path) -> list[Path]:
    candidate = Path(path)
    if not _path_within(RESULTS_DIR, candidate):
        return [RESULTS_DIR]
    resolved = candidate.resolve(strict=False)
    try:
        relative = resolved.relative_to(RESULTS_DIR.resolve())
    except ValueError:
        return [RESULTS_DIR]
    crumbs = [RESULTS_DIR]
    cursor = RESULTS_DIR
    for part in relative.parts:
        cursor = cursor / part
        crumbs.append(cursor)
    return crumbs


def filter_workspace_records(
    records: Sequence[dict[str, Any]],
    *,
    categories: Iterable[str] | None = None,
    stage_title: str = "All",
    query: str = "",
) -> list[dict[str, Any]]:
    selected_categories = None
    if categories is not None:
        selected_categories = {str(category).strip() for category in categories if str(category).strip()}
    tokens = [token.lower() for token in str(query).replace(",", " ").split() if token.strip()]
    filtered: list[dict[str, Any]] = []
    for record in records:
        if selected_categories is not None and str(record.get("category", "")) not in selected_categories:
            continue
        if stage_title != "All" and str(record.get("stage_title", "")) != stage_title:
            continue
        if tokens:
            haystack = " ".join(
                (
                    str(record.get("relative_path", "")),
                    str(record.get("description", "")),
                    str(record.get("parent", "")),
                    str(record.get("name", "")),
                    str(record.get("stage_title", "")),
                    str(record.get("category_label", "")),
                )
            ).lower()
            if not all(token in haystack for token in tokens):
                continue
        filtered.append(record)
    return filtered


def workspace_group_value(record: dict[str, Any], group_by: str) -> str:
    normalized = str(group_by).strip().lower()
    if normalized == "stage":
        return str(record.get("stage_title") or "Unclassified")
    if normalized == "category":
        return str(record.get("category_label") or record.get("category") or "Unknown")
    if normalized == "suffix":
        if bool(record.get("is_dir", False)):
            return "Directory"
        suffix = Path(str(record.get("name") or "")).suffix.lower()
        return suffix or "No extension"
    return str(record.get("parent") or ".")


def summarize_workspace_groups(
    records: Sequence[dict[str, Any]],
    *,
    group_by: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        label = workspace_group_value(record, group_by)
        entry = grouped.setdefault(
            label,
            {
                "label": label,
                "count": 0,
                "size_bytes": 0,
                "modified": 0.0,
                "sample_path": str(record.get("relative_path", "")),
            },
        )
        entry["count"] += 1
        entry["size_bytes"] += int(record.get("size_bytes", 0))
        entry["modified"] = max(float(entry["modified"]), float(record.get("modified", 0.0)))
    summaries = list(grouped.values())
    for item in summaries:
        item["size_label"] = format_bytes(int(item["size_bytes"]))
        item["modified_label"] = format_timestamp(float(item["modified"])) if float(item["modified"]) else "—"
    summaries.sort(
        key=lambda item: (
            -int(item["count"]),
            -float(item["modified"]),
            str(item["label"]).lower(),
        )
    )
    return summaries


def filter_workspace_group_summaries(
    groups: Sequence[dict[str, Any]],
    *,
    query: str = "",
) -> list[dict[str, Any]]:
    tokens = [token.lower() for token in str(query).replace(",", " ").split() if token.strip()]
    if not tokens:
        return list(groups)
    return [
        group
        for group in groups
        if all(
            token in " ".join(
                (
                    str(group.get("label", "")),
                    str(group.get("sample_path", "")),
                )
            ).lower()
            for token in tokens
        )
    ]


def filter_workspace_groups(
    records: Sequence[dict[str, Any]],
    *,
    group_by: str,
    selected_groups: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    chosen = {str(group).strip() for group in (selected_groups or ()) if str(group).strip()}
    if not chosen:
        return list(records)
    return [record for record in records if workspace_group_value(record, group_by) in chosen]


def resolve_workspace_group_scope(
    records: Sequence[dict[str, Any]],
    *,
    group_by: str,
    available_group_labels: Sequence[str],
    selected_groups: Iterable[str] | None = None,
    fallback_to_available_groups: bool = False,
    scope_query: str = "",
) -> list[dict[str, Any]]:
    available = [str(label) for label in available_group_labels if str(label).strip()]
    available_set = set(available)
    explicit = [
        str(group)
        for group in (selected_groups or ())
        if str(group).strip() and (not available_set or str(group) in available_set)
    ]
    effective_groups = explicit
    if not effective_groups and fallback_to_available_groups:
        effective_groups = available
    scoped = filter_workspace_groups(records, group_by=group_by, selected_groups=effective_groups)
    if scope_query.strip():
        scoped = filter_workspace_records(scoped, query=scope_query)
    return scoped


def preview_workspace_targets(
    paths: Iterable[Path],
    *,
    include_related: bool = True,
) -> list[str]:
    preview: list[str] = []
    seen: set[str] = set()
    for path in paths:
        targets = related_artifact_paths(path) if include_related else [path]
        for target in targets:
            resolved = str(target.resolve(strict=False))
            if resolved in seen:
                continue
            seen.add(resolved)
            if target.exists() and target.is_dir():
                file_count, size_bytes = _directory_stats(target)
                preview.append(
                    f"{repo_relative(target)} [directory: {file_count} file(s), {format_bytes(size_bytes)}]"
                )
            else:
                preview.append(repo_relative(target))
    return preview


def recent_artifacts(limit: int = 8) -> list[dict[str, Any]]:
    records = [
        *discover_datasets()[: limit * 2],
        *discover_logs()[: limit * 2],
        *discover_figures()[0][: limit * 2],
        *discover_figures()[1][: limit * 2],
        *discover_cache_entries()[: limit * 2],
    ]
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records[:limit]


def _recent_artifacts_from_records(*record_groups: Sequence[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    records = [record for group in record_groups for record in group]
    records.sort(key=lambda item: item["modified"], reverse=True)
    return records[:limit]


def _read_docstring(path: Path) -> str:
    try:
        module = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return ""
    docstring = ast.get_docstring(module) or ""
    return docstring.strip().splitlines()[0] if docstring else ""


def _module_records(paths: Iterable[Path]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for path in sorted(paths):
        if path.name == "__init__.py":
            continue
        relative = path.relative_to(PROJECT_ROOT).with_suffix("")
        dotted = ".".join(relative.parts)
        records.append(
            {
                "module": dotted,
                "path": repo_relative(path),
                "summary": _read_docstring(path),
            }
        )
    return records


def list_service_modules() -> list[dict[str, str]]:
    return _module_records((ANALYSIS_DIR / "services").glob("*.py"))


def list_physics_modules() -> list[dict[str, str]]:
    paths = [
        *sorted((SRC_DIR / "mc_channel").glob("*.py")),
        *sorted((SRC_DIR / "mc_receiver").glob("*.py")),
        *sorted((SRC_DIR / "mc_detection").glob("*.py")),
        SRC_DIR / "pipeline.py",
        SRC_DIR / "config_utils.py",
    ]
    return _module_records(paths)


def count_tests() -> int:
    return sum(1 for _ in PROJECT_ROOT.rglob("test_*.py"))


def collect_workspace_snapshot() -> dict[str, Any]:
    datasets = discover_datasets()
    raster_figures, vector_figures = discover_figures()
    logs = discover_logs()
    cache_entries = discover_cache_entries()
    tables = discover_tables()
    quarantine_items = discover_quarantine_items()
    services = list_service_modules()
    stages = list(STAGE_ENTRYPOINTS)
    physics = list_physics_modules()
    cfg = load_default_config()
    total_results_bytes = sum(
        record["size_bytes"]
        for record in (*datasets, *raster_figures, *vector_figures, *logs, *cache_entries, *tables, *quarantine_items)
    )
    return {
        "project_root": PROJECT_ROOT,
        "config_path": CONFIG_PATH,
        "results_dir": RESULTS_DIR,
        "stages": stages,
        "services": services,
        "physics": physics,
        "config": cfg,
        "config_highlights": config_highlights(cfg),
        "recent_artifacts": _recent_artifacts_from_records(
            datasets,
            logs,
            raster_figures,
            vector_figures,
            cache_entries,
        ),
        "counts": {
            "stages": len(stages),
            "service_modules": len(services),
            "physics_modules": len(physics),
            "datasets": len(datasets),
            "figures": len(raster_figures) + len(vector_figures),
            "logs": len(logs),
            "cache_items": len(cache_entries),
            "tables": len(tables),
            "quarantine_items": len(quarantine_items),
            "tests": count_tests(),
            "results_size": format_bytes(total_results_bytes),
        },
    }


def _normalized_mode_tokens(modes: Iterable[str] | None = None) -> tuple[str, ...]:
    if modes is None:
        return ()
    return tuple(sorted({str(mode).strip().lower() for mode in modes if str(mode).strip() and str(mode).strip().lower() != "all"}))


def _path_matches_modes(path: Path, mode_tokens: Iterable[str] | None = None) -> bool:
    normalized = _normalized_mode_tokens(mode_tokens)
    if not normalized:
        return True
    relative = repo_relative(path).lower()
    return any(
        token in relative.split("/") or f"_{token}" in relative or f"{token}_" in relative
        for token in normalized
    )


def _read_numeric_values_from_csvs(paths: Iterable[Path], column_candidates: Iterable[str]) -> list[int]:
    values: set[int] = set()
    candidates = tuple(column_candidates)
    for path in paths:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = tuple(reader.fieldnames or ())
                column = next((candidate for candidate in candidates if candidate in fieldnames), None)
                if column is None:
                    continue
                for row in reader:
                    raw = row.get(column)
                    if raw in (None, ""):
                        continue
                    try:
                        values.add(int(float(raw)))
                    except (TypeError, ValueError):
                        continue
        except OSError:
            continue
    return sorted(values)


def discover_cache_modes() -> list[str]:
    if not CACHE_DIR.exists():
        return []
    return sorted({path.name for path in CACHE_DIR.iterdir() if path.is_dir()})


def discover_seed_sweeps(modes: Iterable[str] | None = None) -> list[str]:
    mode_tokens = _normalized_mode_tokens(modes)
    sweeps: set[str] = set()
    if not CACHE_DIR.exists():
        return []
    for mode_dir in CACHE_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        if mode_tokens and mode_dir.name.lower() not in mode_tokens:
            continue
        for child in mode_dir.rglob("*"):
            if not child.is_dir():
                continue
            name = child.name
            if "_" not in name:
                continue
            try:
                has_seed_payloads = any(child.glob("seed_*.json")) or any(
                    grandchild.is_dir() and any(grandchild.glob("seed_*.json"))
                    for grandchild in child.iterdir()
                )
            except OSError:
                has_seed_payloads = False
            if not has_seed_payloads:
                continue
            sweep_name = name.rsplit("_", 1)[0]
            if sweep_name:
                sweeps.add(sweep_name)
    return sorted(sweeps)


def discover_lod_distances(modes: Iterable[str] | None = None) -> list[int]:
    mode_tokens = _normalized_mode_tokens(modes)
    csv_paths = [
        path for path in DATA_DIR.glob("lod_vs_distance_*.csv")
        if _path_matches_modes(path, mode_tokens)
    ]
    values = set(_read_numeric_values_from_csvs(csv_paths, ("distance_um",)))
    if not CACHE_DIR.exists():
        return sorted(values)
    for mode_dir in CACHE_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        if mode_tokens and mode_dir.name.lower() not in mode_tokens:
            continue
        for child in mode_dir.rglob("d*um"):
            if child.is_dir() and child.name.startswith("d") and child.name.endswith("um"):
                try:
                    values.add(int(float(child.name[1:-2])))
                except ValueError:
                    continue
        for state_file in mode_dir.rglob("d*um_state.json"):
            stem = state_file.stem
            if not stem.startswith("d") or not stem.endswith("um_state"):
                continue
            try:
                values.add(int(float(stem[1:-8])))
            except ValueError:
                continue
    return sorted(values)


def discover_nm_values(modes: Iterable[str] | None = None) -> list[int]:
    mode_tokens = _normalized_mode_tokens(modes)
    csv_paths = [
        path for path in DATA_DIR.glob("ser_vs_nm*.csv")
        if _path_matches_modes(path, mode_tokens)
    ]
    values = set(
        _read_numeric_values_from_csvs(
            csv_paths,
            ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol", "Nm_per_symbol", "Nm"),
        )
    )
    if not CACHE_DIR.exists():
        return sorted(values)
    for mode_dir in CACHE_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        if mode_tokens and mode_dir.name.lower() not in mode_tokens:
            continue
        for sweep_dir in mode_dir.rglob("ser_vs_nm_*"):
            if not sweep_dir.is_dir():
                continue
            for child in sweep_dir.iterdir():
                if not child.is_dir():
                    continue
                try:
                    values.add(int(float(child.name)))
                except ValueError:
                    continue
    return sorted(values)


def preview_results_category(category: str) -> list[Path]:
    if category == "other":
        known_names = {root.name for root in RESULTS_ROOTS.values()}
        if not RESULTS_DIR.exists():
            return []
        return sorted(
            (
                child
                for child in RESULTS_DIR.iterdir()
                if (
                    not child.name.startswith(".")
                    and child.name not in known_names
                )
            ),
            key=lambda item: item.name.lower(),
        )
    root = RESULTS_ROOTS.get(category)
    if root is None:
        return []
    if not root.exists():
        return []
    return sorted(
        (child for child in root.iterdir() if not child.name.startswith(".")),
        key=lambda item: item.name.lower(),
    )


def _preview_root_contents(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        (child for child in root.iterdir() if not child.name.startswith(".")),
        key=lambda item: item.name.lower(),
    )


def _dashboard_state_reset_root() -> Path:
    return dashboard_state_dir(DASHBOARD_DIR)


def preview_dashboard_state_reset() -> list[Path]:
    return _preview_root_contents(_dashboard_state_reset_root())


def preview_quarantine_clear() -> list[Path]:
    return _preview_root_contents(QUARANTINE_DIR)


def preview_all_results_contents(*, preserve_dashboard_state: bool = False) -> list[Path]:
    if not RESULTS_DIR.exists():
        return []
    preserved_names = {
        RESULTS_ROOTS[category].name
        for category in CLEAR_ALL_PRESERVED_CATEGORIES
        if category in RESULTS_ROOTS
    } if preserve_dashboard_state else set()
    return sorted(
        (
            child
            for child in RESULTS_DIR.iterdir()
            if not child.name.startswith(".") and child.name not in preserved_names
        ),
        key=lambda item: item.name.lower(),
    )


def active_results_locks(limit: int = 50) -> list[Path]:
    """List scientific result locks, excluding dashboard-owned state locks."""
    if not RESULTS_DIR.exists():
        return []
    locks: list[Path] = []
    for path in RESULTS_DIR.rglob("*.lock"):
        if path.name.startswith("."):
            continue
        if _path_within(DASHBOARD_DIR, path):
            continue
        locks.append(path)
        if len(locks) >= limit:
            break
    locks.sort(key=lambda item: repo_relative(item))
    return locks


def _blocking_delete_locks(path: Path, *, limit: int = 20) -> list[Path]:
    candidate = Path(path).resolve(strict=False)
    if candidate.suffix.lower() == ".lock":
        return [candidate] if candidate.exists() else []
    if candidate.exists() and candidate.is_dir():
        locks: list[Path] = []
        for lock_path in candidate.rglob("*.lock"):
            if lock_path.name.startswith("."):
                continue
            if _path_within(DASHBOARD_DIR, lock_path):
                continue
            locks.append(lock_path)
            if len(locks) >= limit:
                break
        return sorted(locks, key=lambda item: repo_relative(item))
    lock_path = candidate.with_suffix(candidate.suffix + ".lock")
    return [lock_path] if lock_path.exists() else []


def _format_lock_blockers(lock_paths: Sequence[Path]) -> str:
    labels = [repo_relative(path) for path in lock_paths[:5]]
    suffix = "" if len(lock_paths) <= 5 else f", and {len(lock_paths) - 5} more"
    return ", ".join(labels) + suffix


def _lock_target_path(lock_path: Path) -> Path:
    candidate = Path(lock_path)
    return candidate.with_suffix("")


def _format_age_minutes(age_minutes: float) -> str:
    if age_minutes < 1:
        return "<1 min"
    if age_minutes < 60:
        return f"{age_minutes:.1f} min"
    age_hours = age_minutes / 60.0
    if age_hours < 24:
        return f"{age_hours:.1f} hr"
    return f"{age_hours / 24.0:.1f} day"


def summarize_results_lock(lock_path: Path, *, stale_after_minutes: float, now: float | None = None) -> dict[str, Any]:
    candidate = Path(lock_path)
    stat = candidate.stat()
    current_time = float(now if now is not None else datetime.now().timestamp())
    age_seconds = max(0.0, float(current_time - stat.st_mtime))
    age_minutes = age_seconds / 60.0
    target = _lock_target_path(candidate)
    target_exists = target.exists()
    target_age_minutes: float | None = None
    target_recent = False
    if target_exists:
        try:
            target_age_seconds = max(
                0.0,
                float(current_time - target.stat().st_mtime),
            )
            target_age_minutes = target_age_seconds / 60.0
            target_recent = target_age_minutes < float(stale_after_minutes)
        except OSError:
            target_age_minutes = None
    stale = age_minutes >= float(stale_after_minutes) and not target_exists
    target_relative = repo_relative(target) if _path_within(RESULTS_DIR, target) else str(target)
    return {
        "path": candidate,
        "relative_path": repo_relative(candidate),
        "target_path": target,
        "target_relative": target_relative,
        "target_exists": target_exists,
        "age_minutes": age_minutes,
        "age_label": _format_age_minutes(age_minutes),
        "updated_label": format_timestamp(stat.st_mtime),
        "target_age_minutes": target_age_minutes,
        "target_age_label": _format_age_minutes(target_age_minutes) if target_age_minutes is not None else "missing",
        "target_recent": target_recent,
        "stale": stale,
    }


def _summarize_existing_results_lock(
    lock_path: Path,
    *,
    stale_after_minutes: float,
    now: float,
) -> dict[str, Any] | None:
    try:
        return summarize_results_lock(lock_path, stale_after_minutes=stale_after_minutes, now=now)
    except (FileNotFoundError, OSError, PermissionError):
        return None


def stale_results_locks(*, stale_after_minutes: float = 30.0) -> list[dict[str, Any]]:
    if stale_after_minutes <= 0:
        raise ValueError("stale_after_minutes must be positive.")
    now = datetime.now().timestamp()
    summaries = [
        summary
        for path in active_results_locks(limit=10_000)
        if (summary := _summarize_existing_results_lock(path, stale_after_minutes=stale_after_minutes, now=now))
        is not None
    ]
    return [item for item in summaries if bool(item.get("stale"))]


def summarize_active_results_locks() -> list[dict[str, Any]]:
    now = datetime.now().timestamp()
    return [
        summary
        for path in active_results_locks(limit=10_000)
        if (summary := _summarize_existing_results_lock(path, stale_after_minutes=30.0, now=now)) is not None
    ]


def clear_stale_results_locks(*, stale_after_minutes: float = 30.0) -> dict[str, Any]:
    """Remove old locks only when their corresponding result target is absent."""
    candidates = stale_results_locks(stale_after_minutes=stale_after_minutes)
    removed: list[str] = []
    errors: list[str] = []
    skipped: list[str] = []
    for item in candidates:
        path = Path(item["path"])
        if not path.exists():
            skipped.append(str(item["relative_path"]))
            continue
        if not _path_within(RESULTS_DIR, path):
            errors.append(f"Refused to remove lock outside results/: {path}")
            continue
        try:
            path.unlink()
            removed.append(str(item["relative_path"]))
        except Exception as exc:
            errors.append(f"{item['relative_path']}: {exc}")
    return {
        "removed": removed,
        "errors": errors,
        "skipped": skipped,
        "removed_count": len(removed),
    }


def force_clear_results_locks(paths: Iterable[Path]) -> dict[str, Any]:
    """Remove explicitly selected lock files after results-root confinement checks."""
    requested = list(paths)
    removed: list[str] = []
    errors: list[str] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for target in requested:
        candidate = Path(target)
        key = str(candidate.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        if candidate.suffix.lower() != ".lock":
            errors.append(f"Refused to remove non-lock file: {candidate}")
            continue
        if not _path_within(RESULTS_DIR, candidate):
            errors.append(f"Refused to remove lock outside results/: {candidate}")
            continue
        if not candidate.exists():
            skipped.append(repo_relative(candidate))
            continue
        try:
            candidate.unlink()
            removed.append(repo_relative(candidate))
        except Exception as exc:
            errors.append(f"{repo_relative(candidate)}: {exc}")
    return {
        "removed": removed,
        "errors": errors,
        "skipped": skipped,
        "removed_count": len(removed),
    }


def preview_stage_reset(stage_tokens: Iterable[str]) -> list[Path]:
    tokens = [str(token).strip() for token in stage_tokens if str(token).strip()]
    return sorted(resolve_stage_reset_targets(PROJECT_ROOT, tokens), key=lambda item: repo_relative(item))


def _artifact_mode_scope(path: Path) -> str:
    relative = repo_relative(path).lower()
    mode_hits = [token for token in ("mosk", "csk", "hybrid") if token in relative.split("/") or f"_{token}" in relative or f"{token}_" in relative]
    if len(mode_hits) == 1:
        return mode_hits[0]

    meta_path = path.with_suffix(path.suffix + ".meta.json") if path.suffix.lower() == ".csv" else None
    if meta_path is not None and meta_path.exists():
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            categories = payload.get("categories", {}) if isinstance(payload, dict) else {}
            mode_values = categories.get("mode", []) if isinstance(categories, dict) else []
            normalized = {str(value).strip().lower() for value in mode_values if str(value).strip()}
            if len(normalized) == 1:
                return next(iter(normalized))
            if len(normalized) > 1:
                return "shared"
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass
    return "shared"


def _artifact_ablation_scope(path: Path) -> str:
    relative = repo_relative(path).lower()
    segments = [segment for segment in relative.split("/") if segment]
    if any(segment == "wctrl" or segment.endswith("_wctrl") for segment in segments):
        return "ctrl"
    if any(segment == "noctrl" or segment.endswith("_noctrl") for segment in segments):
        return "noctrl"
    if "__ctrl" in relative or "/wctrl/" in relative or relative.endswith("/wctrl"):
        return "ctrl"
    if "__noctrl" in relative or "/noctrl/" in relative or relative.endswith("/noctrl"):
        return "noctrl"

    meta_path = path.with_suffix(path.suffix + ".meta.json") if path.suffix.lower() == ".csv" else None
    if meta_path is not None and meta_path.exists():
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            categories = payload.get("categories", {}) if isinstance(payload, dict) else {}
            use_ctrl_values = categories.get("use_ctrl", []) if isinstance(categories, dict) else []
            normalized = {str(value).strip().lower() for value in use_ctrl_values if str(value).strip()}
            if normalized in ({"true"}, {"1"}):
                return "ctrl"
            if normalized in ({"false"}, {"0"}):
                return "noctrl"
            if len(normalized) > 1:
                return "shared"
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass
    return "shared"


def plan_stage_reset_scope(
    stage_tokens: Iterable[str],
    *,
    modes: Iterable[str] | None = None,
    ablation: str = "both",
) -> dict[str, Any]:
    """Partition reset targets into selected, shared-preserved, and excluded scopes."""
    selected_modes = set(_normalized_mode_tokens(modes))
    selected_ablation = str(ablation or "both").strip().lower()
    full_targets = preview_stage_reset(stage_tokens)
    selective_targets: list[Path] = []
    preserved_other_scope: list[Path] = []
    preserved_shared_outputs: list[Path] = []

    for path in full_targets:
        mode_scope = _artifact_mode_scope(path)
        ablation_scope = _artifact_ablation_scope(path)

        mode_matches = not selected_modes or mode_scope == "shared" or mode_scope in selected_modes
        other_mode_detected = bool(selected_modes) and mode_scope not in {"shared", *selected_modes}

        if other_mode_detected:
            preserved_other_scope.append(path)
            continue

        if mode_scope == "shared" and selected_modes:
            preserved_shared_outputs.append(path)
            continue

        if selected_ablation == "both":
            selective_targets.append(path)
            continue

        desired_ablation = "ctrl" if selected_ablation == "on" else "noctrl"
        if ablation_scope == desired_ablation and mode_matches:
            selective_targets.append(path)
        elif ablation_scope in {"ctrl", "noctrl"}:
            preserved_other_scope.append(path)
        else:
            preserved_shared_outputs.append(path)

    return {
        "all_targets": full_targets,
        "selective_targets": sorted(set(selective_targets), key=repo_relative),
        "preserved_other_scope": sorted(set(preserved_other_scope), key=repo_relative),
        "preserved_shared_outputs": sorted(set(preserved_shared_outputs), key=repo_relative),
        "has_other_scope_conflict": bool(preserved_other_scope or preserved_shared_outputs),
    }


def _read_json_payload(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _sidecar_payload_for_path(path: Path) -> dict[str, Any] | None:
    if path.suffix.lower() != ".csv":
        return None
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    if not meta_path.exists():
        return None
    return _read_json_payload(meta_path)


def _stage_metadata_payload_for_path(path: Path) -> dict[str, Any] | None:
    if path.suffix.lower() == ".csv":
        return _sidecar_payload_for_path(path)
    if path.name.endswith(".meta.json"):
        return _read_json_payload(path)
    if path.name == "run_master_state.json":
        payload = _read_json_payload(path) or {}
        snapshot = payload.get("_launch_snapshot")
        if isinstance(snapshot, dict):
            selection = snapshot.get("resolved_selection")
            return selection if isinstance(selection, dict) else snapshot
        return payload
    return None


def _format_scope(scope: str) -> str:
    normalized = str(scope or "shared").strip().lower()
    if normalized == "ctrl":
        return "CTRL on"
    if normalized == "noctrl":
        return "CTRL off"
    if normalized == "shared":
        return "Shared / mixed"
    if normalized == "mosk":
        return "MoSK"
    if normalized == "csk":
        return "CSK"
    if normalized == "hybrid":
        return "Hybrid"
    return normalized


def _run_state_stage_ids(snapshot: dict[str, Any]) -> tuple[int, ...]:
    explicit = stage_ids_from_metadata(
        snapshot,
        snapshot.get("resolved_selection") if isinstance(snapshot, dict) else None,
        snapshot.get("resolved_args") if isinstance(snapshot, dict) else None,
    )
    if explicit:
        return explicit
    resolved = snapshot.get("resolved_args", {}) if isinstance(snapshot, dict) else {}
    raw = str(resolved.get("run_stages", "")).strip()
    stage_ids: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            stage_ids.append(int(token))
        except ValueError:
            continue
    return tuple(sorted(dict.fromkeys(stage_ids)))


def summarize_artifact_provenance(path: Path) -> dict[str, Any]:
    candidate = Path(path)
    relative_path = repo_relative(candidate)
    sidecar = _sidecar_payload_for_path(candidate)
    stage_metadata = _stage_metadata_payload_for_path(candidate)
    mode_scope = _artifact_mode_scope(candidate)
    ablation_scope = _artifact_ablation_scope(candidate)
    stage_ids = infer_stage_ids(relative_path, metadata=stage_metadata)
    stage_title = stage_label(stage_ids)
    generated_at = None
    generated_label = "—"
    rows = None
    categories: dict[str, Any] = {}
    medians: dict[str, Any] = {}
    config_path = None
    config_sha = None
    fingerprint = None
    exact_snapshot = None
    provenance = "inferred"
    kind = "artifact"
    note = "Scope inferred from artifact path."

    if candidate.name == "run_master_state.json":
        kind = "pipeline_state"
        payload = _read_json_payload(candidate) or {}
        fingerprint = payload.get("_fingerprint")
        exact_snapshot = payload.get("_launch_snapshot") if isinstance(payload.get("_launch_snapshot"), dict) else None
        if exact_snapshot is not None:
            provenance = "exact"
            note = "Exact pipeline launch snapshot loaded from run_master_state.json."
            stage_ids = _run_state_stage_ids(exact_snapshot)
            stage_title = stage_label(stage_ids)
            generated_at = exact_snapshot.get("captured_at")
            config = exact_snapshot.get("config", {}) if isinstance(exact_snapshot, dict) else {}
            if isinstance(config, dict):
                config_path = config.get("resolved_path")
                config_sha = config.get("sha256")
        else:
            provenance = "legacy_state"
            note = "Legacy pipeline state without a stored launch snapshot."
    elif sidecar is not None:
        provenance = "best_effort"
        note = "Best-effort provenance from CSV sidecar metadata."
        generated_at = sidecar.get("generated_at")
        rows = sidecar.get("rows")
        categories = sidecar.get("categories") if isinstance(sidecar.get("categories"), dict) else {}
        medians = sidecar.get("medians") if isinstance(sidecar.get("medians"), dict) else {}
        config_sha = sidecar.get("run_master_config_sha256")
        fingerprint = sidecar.get("run_master_fingerprint")
        if fingerprint:
            provenance = "fingerprinted_sidecar"
            note = "CSV sidecar carries a run_master fingerprint; exact launch snapshot may be available from run_master_state history."
        if candidate.name == "hybrid_hds_grid.csv":
            provenance = "best_effort"
            fingerprint = None
            note = "Hybrid HDS grids may merge resumed rows from multiple runs or CTRL branches; treat sidecar provenance as best-effort."

    if generated_at not in (None, ""):
        try:
            generated_label = format_timestamp(float(generated_at))
        except (TypeError, ValueError, OSError):
            generated_label = "—"

    return {
        "path": candidate,
        "relative_path": relative_path,
        "kind": kind,
        "stage_ids": stage_ids,
        "stage_title": stage_title,
        "mode_scope": mode_scope,
        "mode_scope_label": _format_scope(mode_scope),
        "ablation_scope": ablation_scope,
        "ablation_scope_label": _format_scope(ablation_scope),
        "provenance": provenance,
        "provenance_label": {
            "exact": "Exact run snapshot",
            "legacy_state": "Legacy run state",
            "best_effort": "Best-effort sidecar",
            "fingerprinted_sidecar": "Sidecar + run fingerprint",
            "inferred": "Path inference only",
        }.get(provenance, provenance),
        "rows": rows,
        "generated_at": generated_at,
        "generated_label": generated_label,
        "categories": categories,
        "medians": medians,
        "config_path": config_path,
        "config_sha256": config_sha,
        "fingerprint": fingerprint,
        "exact_snapshot": exact_snapshot,
        "note": note,
    }


def summarize_artifact_collection(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [summarize_artifact_provenance(path) for path in sorted({Path(path) for path in paths}, key=repo_relative)]


def preview_threshold_cache(modes: Iterable[str] | None = None) -> list[Path]:
    mode_tokens = _normalized_mode_tokens(modes)
    paths = sorted(CACHE_DIR.glob("thresholds_*.json"))
    if not mode_tokens:
        return paths
    return [path for path in paths if any(token in path.name.lower() for token in mode_tokens)]


def preview_seed_cache(sweeps: Iterable[str] | None = None, modes: Iterable[str] | None = None) -> list[Path]:
    if not CACHE_DIR.exists():
        return []
    mode_tokens = _normalized_mode_tokens(modes)
    sweep_tokens = {str(sweep).strip().lower() for sweep in sweeps or () if str(sweep).strip()}
    if not sweep_tokens or any(token in {"all", "*"} for token in sweep_tokens):
        return []
    matches: set[Path] = set()
    for mode_dir in CACHE_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        if mode_tokens and mode_dir.name.lower() not in mode_tokens:
            continue
        for target in mode_dir.rglob("*"):
            if not target.is_dir():
                continue
            lowered = target.name.lower()
            if any(lowered.startswith(f"{sweep}_") for sweep in sweep_tokens):
                matches.add(target)
    return sorted(matches, key=lambda item: repo_relative(item))


def preview_lod_state(specs: Iterable[str] | None = None, modes: Iterable[str] | None = None) -> list[Path]:
    mode_tokens = _normalized_mode_tokens(modes)
    spec_tokens = [str(spec).strip().lower() for spec in specs or () if str(spec).strip()]
    patterns = (
        "lod_state",
        "lod_search*",
        "lod_validation*",
        "lod_sigma*",
    )
    matches: set[Path] = set()
    for pattern in patterns:
        for path in CACHE_DIR.rglob(pattern):
            if not _path_matches_modes(path, mode_tokens):
                continue
            matches.add(path)
    for spec in spec_tokens:
        try:
            distance_token = f"d{int(float(spec))}um"
        except ValueError:
            continue
        for path in CACHE_DIR.rglob(distance_token):
            if _path_matches_modes(path, mode_tokens):
                matches.add(path)
    return sorted(matches, key=lambda item: repo_relative(item))


def preview_clear_distance(distances: Iterable[float], modes: Iterable[str] | None = None) -> list[Path]:
    int_distances = {int(float(distance)) for distance in distances}
    if not int_distances:
        return []
    mode_tokens = _normalized_mode_tokens(modes)
    matches: set[Path] = set()
    for csv_path in DATA_DIR.glob("lod_vs_distance_*.csv"):
        if not _path_matches_modes(csv_path, mode_tokens):
            continue
        matches.add(csv_path)
        for related in related_artifact_paths(csv_path)[1:]:
            matches.add(related)
    if not CACHE_DIR.exists():
        return sorted(matches, key=lambda item: repo_relative(item))
    for mode_dir in CACHE_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        if mode_tokens and mode_dir.name.lower() not in mode_tokens:
            continue
        for distance in int_distances:
            d_tag = f"d{distance}um"
            for distance_dir in mode_dir.rglob(d_tag):
                if not distance_dir.is_dir():
                    continue
                matches.add(distance_dir)
            for state_file in mode_dir.rglob(f"{d_tag}_state.json"):
                matches.add(state_file)
    return sorted(matches, key=lambda item: repo_relative(item))


def preview_clear_nm(nm_values: Iterable[float], modes: Iterable[str] | None = None) -> list[Path]:
    normalized_nm = {int(float(value)) for value in nm_values}
    if not normalized_nm:
        return []
    mode_tokens = _normalized_mode_tokens(modes)
    matches: set[Path] = set()
    for csv_path in DATA_DIR.glob("ser_vs_nm*.csv"):
        if not _path_matches_modes(csv_path, mode_tokens):
            continue
        matches.add(csv_path)
        for related in related_artifact_paths(csv_path)[1:]:
            matches.add(related)
    if not CACHE_DIR.exists():
        return sorted(matches, key=lambda item: repo_relative(item))
    for mode_dir in CACHE_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        if mode_tokens and mode_dir.name.lower() not in mode_tokens:
            continue
        for sweep_dir in mode_dir.rglob("ser_vs_nm_*"):
            if not sweep_dir.is_dir():
                continue
            for nm_value in normalized_nm:
                target = sweep_dir / f"{float(nm_value):.10g}"
                if target.exists():
                    matches.add(target)
    return sorted(matches, key=lambda item: repo_relative(item))


def delete_workspace_paths(paths: Iterable[Path], *, include_related: bool = True) -> dict[str, Any]:
    """Delete verified results artefacts and optionally their recognized sidecars."""
    requested = list(paths)
    expanded: list[Path] = []
    removed: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    for path in requested:
        blockers = _blocking_delete_locks(Path(path))
        if blockers:
            errors.append(
                f"Refused to delete locked target {repo_relative(Path(path))}: "
                + _format_lock_blockers(blockers)
            )
            continue
        expanded.extend(related_artifact_paths(path) if include_related else [path])

    unique_targets: list[Path] = []
    seen: set[str] = set()
    for target in expanded:
        resolved = target.resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        unique_targets.append(target)

    for target in unique_targets:
        current_resolved = target.resolve(strict=False)
        if not _path_within(RESULTS_DIR, current_resolved):
            errors.append(f"Refused to delete outside results/: {target}")
            continue
        if current_resolved == RESULTS_DIR.resolve():
            errors.append("Refused to delete the results root directly.")
            continue
        if not target.exists():
            skipped.append(repo_relative(target))
            continue
        current_resolved = target.resolve(strict=False)
        if not _path_within(RESULTS_DIR, current_resolved):
            errors.append(f"Refused to delete path after it changed outside results/: {target}")
            continue
        if current_resolved == RESULTS_DIR.resolve():
            errors.append("Refused to delete the results root directly.")
            continue
        blockers = _blocking_delete_locks(target)
        if blockers:
            errors.append(
                f"Refused to delete locked target {repo_relative(target)}: "
                + _format_lock_blockers(blockers)
            )
            continue
        if _is_reparse_or_symlink(target):
            errors.append(f"Refused to delete symlink or reparse point from dashboard maintenance: {target}")
            continue
        # A rename narrows the race window: consumers stop seeing the target before traversal starts.
        relocated: Path | None = None
        try:
            relocated = _relocate_for_deletion(target)
            relocated_resolved = relocated.resolve(strict=False)
            if not _path_within(DELETE_STAGING_DIR, relocated_resolved):
                raise RuntimeError(f"Relocated path escaped delete staging area: {relocated}")
            _delete_relocated_path(relocated)
            removed.append(repo_relative(target))
        except Exception as exc:
            errors.append(f"{repo_relative(target)}: {exc}")
            if relocated is not None and relocated.exists():
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    relocated.replace(target)
                except Exception:
                    pass

    ensure_results_tree()
    return {
        "removed": removed,
        "skipped": skipped,
        "errors": errors,
        "removed_count": len(removed),
    }


def quarantine_workspace_paths(paths: Iterable[Path], *, include_related: bool = True, reason: str = "manual_quarantine") -> dict[str, Any]:
    """Move selected artefacts and sidecars to an inspectable quarantine bundle."""
    requested = list(paths)
    expanded: list[Path] = []
    for path in requested:
        expanded.extend(related_artifact_paths(path) if include_related else [path])
    result = quarantine_artifact_bundle(
        expanded,
        project_root=PROJECT_ROOT,
        reason=reason,
        details={"source": "dashboard"},
    )
    ensure_results_tree()
    return {
        "quarantined": [repo_relative(Path(path)) for path in result["quarantined"]],
        "errors": result["errors"],
        "quarantined_count": len(result["quarantined"]),
    }


def _targets_within_results_category(category: str, targets: Iterable[Path]) -> tuple[list[Path], list[str]]:
    selected = [Path(target) for target in targets]
    errors: list[str] = []
    guarded: list[Path] = []
    root = RESULTS_ROOTS.get(category)
    if category == "other":
        known_roots = [
            known_root.resolve(strict=False)
            for known_category, known_root in RESULTS_ROOTS.items()
            if known_category != "other"
        ]
        for target in selected:
            resolved = target.resolve(strict=False)
            if not _path_within(RESULTS_DIR, resolved):
                errors.append(f"Refused to clear outside results/: {target}")
                continue
            if any(_path_within(known_root, resolved) for known_root in known_roots):
                errors.append(f"Refused to clear known workspace category through Other results: {target}")
                continue
            guarded.append(target)
        return guarded, errors
    if root is None:
        return [], [f"Unknown workspace category: {category}"]
    label = WORKSPACE_CATEGORY_LABELS.get(category, category)
    for target in selected:
        resolved = target.resolve(strict=False)
        if not _path_within(root, resolved):
            errors.append(f"Refused to clear outside {label}: {target}")
            continue
        guarded.append(target)
    return guarded, errors


def clear_results_category(category: str, *, targets: Iterable[Path] | None = None) -> dict[str, Any]:
    """Clear a category after constraining explicit targets to its registered root."""
    if category in PRESERVED_WORKSPACE_CATEGORIES:
        label = WORKSPACE_CATEGORY_LABELS.get(category, category)
        return {
            "removed": [],
            "skipped": [],
            "errors": [f"{label} requires an explicit advanced maintenance action."],
            "removed_count": 0,
        }
    selected = list(targets) if targets is not None else preview_results_category(category)
    guarded, errors = _targets_within_results_category(category, selected)
    if errors:
        ensure_results_tree()
        return {"removed": [], "skipped": [], "errors": errors, "removed_count": 0}
    result = delete_workspace_paths(guarded, include_related=False)
    root = RESULTS_ROOTS.get(category)
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
    return result


def _targets_within_maintenance_root(
    targets: Iterable[Path],
    root: Path,
    *,
    label: str,
) -> tuple[list[Path], list[str]]:
    guarded: list[Path] = []
    errors: list[str] = []
    root_resolved = root.resolve(strict=False)
    for target in targets:
        candidate = Path(target)
        resolved = candidate.resolve(strict=False)
        if resolved == root_resolved:
            errors.append(f"Refused to clear the {label} root directly; clear its reviewed contents instead.")
            continue
        if not _path_within(root, resolved):
            errors.append(f"Refused to clear outside {label}: {candidate}")
            continue
        guarded.append(candidate)
    return guarded, errors


def _delete_dashboard_state_paths(targets: Iterable[Path], root: Path) -> dict[str, Any]:
    removed: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    root_resolved = root.resolve(strict=False)
    for target in targets:
        candidate = Path(target)
        resolved = candidate.resolve(strict=False)
        if resolved == root_resolved or not _path_within(root, resolved):
            errors.append(f"Refused to clear outside dashboard state: {candidate}")
            continue
        if not candidate.exists():
            skipped.append(str(candidate))
            continue
        resolved = candidate.resolve(strict=False)
        if resolved == root_resolved or not _path_within(root, resolved):
            errors.append(f"Refused to clear path after it changed outside dashboard state: {candidate}")
            continue
        if _is_reparse_or_symlink(candidate):
            errors.append(f"Refused to delete symlink or reparse point from dashboard state: {candidate}")
            continue
        try:
            if candidate.is_dir():
                shutil.rmtree(candidate)
            else:
                candidate.unlink()
            removed.append(repo_relative(candidate))
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
    root.mkdir(parents=True, exist_ok=True)
    return {
        "removed": removed,
        "skipped": skipped,
        "errors": errors,
        "removed_count": len(removed),
    }


def reset_dashboard_state(*, targets: Iterable[Path] | None = None) -> dict[str, Any]:
    """Reset dashboard metadata without touching scientific result categories."""
    dashboard_state_root = _dashboard_state_reset_root()
    selected = list(targets) if targets is not None else preview_dashboard_state_reset()
    guarded, errors = _targets_within_maintenance_root(selected, dashboard_state_root, label="dashboard state")
    if errors:
        ensure_results_tree()
        return {"removed": [], "skipped": [], "errors": errors, "removed_count": 0}
    if dashboard_state_dir_is_overridden():
        result = _delete_dashboard_state_paths(guarded, dashboard_state_root)
    else:
        result = delete_workspace_paths(guarded, include_related=False)
    ensure_results_tree()
    dashboard_state_root.mkdir(parents=True, exist_ok=True)
    return result


def clear_quarantine(*, targets: Iterable[Path] | None = None) -> dict[str, Any]:
    """Remove selected quarantine entries through the guarded maintenance path."""
    selected = list(targets) if targets is not None else preview_quarantine_clear()
    guarded, errors = _targets_within_maintenance_root(selected, QUARANTINE_DIR, label="quarantine")
    if errors:
        ensure_results_tree()
        return {"removed": [], "skipped": [], "errors": errors, "removed_count": 0}
    result = delete_workspace_paths(guarded, include_related=False)
    ensure_results_tree()
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    return result


def clear_all_results_contents(*, targets: Iterable[Path] | None = None) -> dict[str, Any]:
    """Clear result contents while preserving the dashboard state category."""
    if not RESULTS_DIR.exists():
        ensure_results_tree()
        return {"removed": [], "skipped": [], "errors": [], "removed_count": 0}
    if targets is None:
        targets = preview_all_results_contents(preserve_dashboard_state=True)
    preserved_roots = [
        RESULTS_ROOTS[category]
        for category in CLEAR_ALL_PRESERVED_CATEGORIES
        if category in RESULTS_ROOTS
    ]
    filtered_targets = [
        Path(path)
        for path in targets
        if not any(_path_within(root, Path(path)) for root in preserved_roots)
    ]
    result = delete_workspace_paths(filtered_targets, include_related=False)
    ensure_results_tree()
    return result


def _maintenance_context(*, allow_results_log: bool = True) -> MaintenanceContext:
    log_path = LOGS_DIR / "maintenance.log" if allow_results_log else None
    return MaintenanceContext(project_root=PROJECT_ROOT, dry_run=False, log_path=log_path)


def _preflight_corrupted_csvs(csv_paths: Iterable[Path], *, reason: str, context: dict[str, Any]) -> dict[str, Any]:
    corrupted: list[Path] = []
    warnings: list[str] = []
    for csv_path in csv_paths:
        if not csv_path.exists():
            continue
        _, health = validate_csv_artifact(csv_path, kind="result")
        if health.status == "corrupt":
            corrupted.extend(related_artifact_paths(csv_path))
            warnings.append(f"{repo_relative(csv_path)}: {health.summary}")
    if not corrupted:
        return {"quarantined": [], "warnings": warnings, "errors": []}
    quarantine_result = quarantine_artifact_bundle(
        corrupted,
        project_root=PROJECT_ROOT,
        reason=reason,
        details=context,
    )
    return {
        "quarantined": [repo_relative(Path(path)) for path in quarantine_result["quarantined"]],
        "warnings": warnings,
        "errors": quarantine_result["errors"],
    }


def run_stage_reset(stage_tokens: Iterable[str]) -> dict[str, Any]:
    """Run a stage-aware reset after quarantining structurally corrupt CSVs."""
    tokens = [str(token) for token in stage_tokens if str(token).strip()]
    ctx = _maintenance_context()
    try:
        removed = reset_stage(PROJECT_ROOT, tokens, ctx, verbose=False)
    finally:
        ctx.close()
    ensure_results_tree()
    return {"removed_count": removed, "stage_tokens": tokens}


def run_clear_threshold_cache(modes: Iterable[str] | None = None) -> dict[str, Any]:
    mode_list = [str(mode) for mode in modes or () if str(mode).strip()]
    ctx = _maintenance_context()
    try:
        removed = clear_threshold_cache(PROJECT_ROOT, ctx, modes=mode_list or None, verbose=False)
    finally:
        ctx.close()
    ensure_results_tree()
    return {"removed_count": removed, "modes": mode_list}


def run_clear_seed_cache(sweeps: Iterable[str] | None = None, modes: Iterable[str] | None = None) -> dict[str, Any]:
    sweep_list = [str(sweep) for sweep in sweeps or () if str(sweep).strip()]
    mode_list = [str(mode) for mode in modes or () if str(mode).strip()]
    if not sweep_list or any(str(sweep).strip().lower() in {"all", "*"} for sweep in sweep_list):
        return {
            "removed_count": 0,
            "sweeps": sweep_list,
            "modes": mode_list,
            "errors": ["Select one or more explicit seed-cache sweeps; the dashboard will not clear whole mode cache folders."],
        }
    ctx = _maintenance_context()
    try:
        removed = clear_seed_cache(PROJECT_ROOT, sweep_list, ctx, modes=mode_list or None, verbose=False)
    finally:
        ctx.close()
    ensure_results_tree()
    return {"removed_count": removed, "sweeps": sweep_list, "modes": mode_list, "errors": []}


def run_clear_lod_state(specs: Iterable[str] | None = None, modes: Iterable[str] | None = None) -> dict[str, Any]:
    spec_list = [str(spec) for spec in specs or () if str(spec).strip()] or ["all"]
    mode_list = [str(mode) for mode in modes or () if str(mode).strip()]
    if mode_list and spec_list == ["all"]:
        spec_list = mode_list
    ctx = _maintenance_context()
    try:
        removed = clear_lod_state(PROJECT_ROOT, spec_list, ctx, verbose=False)
    finally:
        ctx.close()
    ensure_results_tree()
    return {"removed_count": removed, "specs": spec_list, "modes": mode_list}


def run_clear_distance(distances: Iterable[float], modes: Iterable[str] | None = None) -> dict[str, Any]:
    distance_list = [float(distance) for distance in distances]
    mode_list = [str(mode) for mode in modes or () if str(mode).strip()]
    csv_targets = [path for path in DATA_DIR.glob("lod_vs_distance_*.csv") if _path_matches_modes(path, mode_list or None)]
    preflight = _preflight_corrupted_csvs(
        csv_targets,
        reason="corrupt_lod_csv_before_distance_cleanup",
        context={"distances": distance_list, "modes": mode_list},
    )
    if preflight["errors"]:
        ensure_results_tree()
        return {
            "removed_count": 0,
            "distances": distance_list,
            "modes": mode_list,
            "quarantined": preflight["quarantined"],
            "warnings": preflight["warnings"],
            "errors": [
                *preflight["errors"],
                "Aborted LoD distance cleanup because at least one corrupt CSV bundle could not be quarantined safely.",
            ],
        }
    ctx = _maintenance_context()
    try:
        removed = clear_distance(PROJECT_ROOT, distance_list, ctx, modes=mode_list or None, verbose=False)
    finally:
        ctx.close()
    ensure_results_tree()
    return {
        "removed_count": removed,
        "distances": distance_list,
        "modes": mode_list,
        "quarantined": preflight["quarantined"],
        "warnings": preflight["warnings"],
        "errors": preflight["errors"],
    }


def run_clear_nm(nm_values: Iterable[float], modes: Iterable[str] | None = None) -> dict[str, Any]:
    nm_list = [float(value) for value in nm_values]
    mode_list = [str(mode) for mode in modes or () if str(mode).strip()]
    csv_targets = [path for path in DATA_DIR.glob("ser_vs_nm*.csv") if _path_matches_modes(path, mode_list or None)]
    preflight = _preflight_corrupted_csvs(
        csv_targets,
        reason="corrupt_ser_csv_before_nm_cleanup",
        context={"nm_values": nm_list, "modes": mode_list},
    )
    if preflight["errors"]:
        ensure_results_tree()
        return {
            "removed_count": 0,
            "nm_values": nm_list,
            "modes": mode_list,
            "quarantined": preflight["quarantined"],
            "warnings": preflight["warnings"],
            "errors": [
                *preflight["errors"],
                "Aborted SER/Nm cleanup because at least one corrupt CSV bundle could not be quarantined safely.",
            ],
        }
    ctx = _maintenance_context()
    try:
        removed = clear_nm(PROJECT_ROOT, nm_list, ctx, modes=mode_list or None, verbose=False)
    finally:
        ctx.close()
    ensure_results_tree()
    return {
        "removed_count": removed,
        "nm_values": nm_list,
        "modes": mode_list,
        "quarantined": preflight["quarantined"],
        "warnings": preflight["warnings"],
        "errors": preflight["errors"],
    }


def load_dataset_preview(path: Path) -> dict[str, Any]:
    """Return a bounded, validated table suitable for interactive preview."""
    safety_error = preview_safety_error(path)
    if safety_error:
        return {
            "df": pd.DataFrame(),
            "health": ArtifactHealthReport(
                path=str(path),
                kind="result",
                status="warning",
                summary=safety_error,
                preview_safe=False,
            ).to_dict(),
        }
    df, health = validate_csv_artifact(path, kind="result", max_preview_rows=DATASET_PREVIEW_ROWS)
    return {
        "df": df,
        "health": health.to_dict(),
        "row_limit": DATASET_PREVIEW_ROWS,
        "row_limited": len(df) >= DATASET_PREVIEW_ROWS,
    }


def load_dataset_plot_data(path: Path, *, max_rows: int = DATASET_PLOT_ROWS) -> dict[str, Any]:
    """Load a bounded validated frame for plotting without trusting file size."""
    safety_error = preview_safety_error(path)
    if safety_error:
        return {
            "df": pd.DataFrame(),
            "health": ArtifactHealthReport(
                path=str(path),
                kind="result",
                status="warning",
                summary=safety_error,
                preview_safe=False,
            ).to_dict(),
            "row_limit": max_rows,
            "row_limited": False,
        }
    row_limit = int(max_rows)
    df, health = validate_csv_artifact(path, kind="result", max_preview_rows=row_limit)
    return {
        "df": df,
        "health": health.to_dict(),
        "row_limit": row_limit,
        "row_limited": row_limit > 0 and len(df) >= row_limit,
    }


def load_json_preview(path: Path, *, kind: str = "cache") -> dict[str, Any]:
    safety_error = preview_safety_error(path)
    if safety_error:
        return {
            "payload": None,
            "health": ArtifactHealthReport(
                path=str(path),
                kind=kind,
                status="warning",
                summary=safety_error,
                preview_safe=False,
            ).to_dict(),
        }
    payload, health = validate_json_artifact(path, kind=kind)
    return {
        "payload": payload,
        "health": health.to_dict(),
    }


def artifact_health_summary(path: Path, *, category: str, is_dir: bool = False) -> dict[str, Any]:
    """Return a display-ready health report for one workspace record."""
    candidate = Path(path)
    safety_error = preview_safety_error(candidate)
    if safety_error:
        return ArtifactHealthReport(
            path=str(candidate),
            kind=category,
            status="warning",
            summary=safety_error,
            preview_safe=False,
        ).to_dict()
    if is_dir:
        report = ArtifactHealthReport(
            path=str(candidate),
            kind=category,
            status="healthy" if candidate.exists() else "missing",
            summary="Directory inventory target." if candidate.exists() else "Directory is missing.",
            preview_safe=candidate.exists(),
        )
        return report.to_dict()

    suffix = candidate.suffix.lower()
    if suffix == ".csv":
        _, health = validate_csv_artifact(candidate, kind="result")
        return health.to_dict()
    if suffix == ".json":
        payload_kind = "cache" if category in {"cache", "dashboard", "quarantine"} else "result"
        _, health = validate_json_artifact(candidate, kind=payload_kind)
        return health.to_dict()

    report = ArtifactHealthReport(
        path=str(candidate),
        kind=category,
        status="healthy" if candidate.exists() else "missing",
        summary="No structured validation required." if candidate.exists() else "Artefact is missing.",
        preview_safe=candidate.exists(),
    )
    return report.to_dict()


def load_dataset(path: Path) -> pd.DataFrame:
    return load_dataset_preview(path)["df"]


def suggest_axes(df: pd.DataFrame) -> tuple[str | None, str | None, str | None]:
    numeric_cols = list(df.select_dtypes(include="number").columns)
    if not numeric_cols:
        return None, None, None

    x_col = next((col for col in PREFERRED_X_COLUMNS if col in df.columns), numeric_cols[0])
    y_col = next(
        (col for col in PREFERRED_Y_COLUMNS if col in numeric_cols and col != x_col),
        next((col for col in numeric_cols if col != x_col), numeric_cols[0]),
    )
    color_col = next(
        (
            col
            for col in PREFERRED_COLOR_COLUMNS
            if col in df.columns and df[col].nunique(dropna=False) <= 12
        ),
        None,
    )
    return x_col, y_col, color_col
