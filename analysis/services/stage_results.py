"""Persist modular stage results with locking, metadata, and resumable branches.

Canonical CSVs, CTRL branches, and per-process staging shards share one merge and
deduplication contract. New stages should define their basename, ownership, and
dedupe key here rather than writing ad hoc result files.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import RNG_STREAM_SCHEMA_VERSION

logger = logging.getLogger(__name__)

NUMERICAL_MODEL_VERSION_COLUMNS: Dict[str, str] = {
    "transport_model_version": TRANSPORT_MODEL_VERSION,
    "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
    "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
}

STAGE_CSV_BASENAMES = {
    "ser": "ser_vs_nm_{mode}",
    "lod": "lod_vs_distance_{mode}",
    "dist": "ser_snr_vs_distance_{mode}",
    "isi": "isi_tradeoff_{mode}",
    "device": "device_fom_{mode}",
    "guard": "guard_tradeoff_{mode}",
    "guard_frontier": "guard_frontier_{mode}",
}

STAGE_IDS_BY_KEY = {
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

ARTIFACT_STAGE_HINTS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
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


def canonical_value_key(value: Any) -> str:
    """Convert a numeric parameter value to a stable string key."""
    if isinstance(value, (int, float)):
        return f"{float(value):.10g}"
    return str(value)


def _value_key(value: Any) -> str:
    return canonical_value_key(value)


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
    for token, stage_ids in ARTIFACT_STAGE_HINTS:
        if token in candidate:
            return stage_ids
    return ()


def _dataframe_stage_ids(df: Optional[pd.DataFrame]) -> Tuple[int, ...]:
    if df is None or df.empty:
        return ()
    resolved: List[int] = []
    if "stage_ids" in df.columns:
        for value in df["stage_ids"].dropna().tolist():
            resolved.extend(_coerce_stage_ids(value))
    if "stage_id" in df.columns:
        for value in df["stage_id"].dropna().tolist():
            resolved.extend(_coerce_stage_ids(value))
    return tuple(sorted(dict.fromkeys(resolved)))


def _metadata_stage_ids(metadata: Optional[Dict[str, Any]]) -> Tuple[int, ...]:
    if not isinstance(metadata, dict):
        return ()
    resolved = _coerce_stage_ids(metadata.get("stage_ids"))
    if resolved:
        return resolved
    return _coerce_stage_ids(metadata.get("stage_id"))


def _resolve_stage_ids(
    artifact_path: Path,
    *,
    explicit_stage_ids: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[int, ...]:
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
        version_text = enriched[column].astype("string").str.strip()
        missing_version = enriched[column].isna() | (version_text == "")
        if missing_version.any():
            enriched.loc[missing_version, column] = current_version
    if df.empty or not resolved:
        return enriched

    stage_blob = json.dumps(list(resolved), separators=(",", ":"))
    if len(resolved) == 1:
        stage_id = resolved[0]
        enriched["stage_id"] = stage_id
        if "stage_ids" in enriched.columns:
            enriched["stage_ids"] = stage_blob
        return enriched

    enriched["stage_ids"] = stage_blob
    if "stage_id" in enriched.columns:
        enriched["stage_id"] = pd.NA
    return enriched


def _filter_transport_model_dataframe(
    df: pd.DataFrame,
    transport_model_version: Optional[str] = TRANSPORT_MODEL_VERSION,
    electrical_noise_model_version: Optional[str] = ELECTRICAL_NOISE_MODEL_VERSION,
    rng_stream_schema_version: Optional[str] = RNG_STREAM_SCHEMA_VERSION,
) -> pd.DataFrame:
    """Keep rows produced by the complete active numerical-model identity.

    The legacy name is retained for callers, but compatibility now requires the
    transport, electrical-noise, and RNG-stream versions. Missing columns are
    deliberately stale rather than implicitly upgraded during resume.
    """

    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
    required_versions = {
        "transport_model_version": transport_model_version,
        "electrical_noise_model_version": electrical_noise_model_version,
        "rng_stream_schema_version": rng_stream_schema_version,
    }
    compatible = pd.Series(True, index=df.index, dtype=bool)
    for column, expected in required_versions.items():
        if not expected:
            continue
        if column not in df.columns:
            return pd.DataFrame(columns=df.columns)
        compatible &= df[column].astype(str).str.strip() == str(expected)
    return df[compatible].copy()


def filter_dataframe_by_transport_model(
    df: Optional[pd.DataFrame],
    transport_model_version: Optional[str] = TRANSPORT_MODEL_VERSION,
    electrical_noise_model_version: Optional[str] = ELECTRICAL_NOISE_MODEL_VERSION,
    rng_stream_schema_version: Optional[str] = RNG_STREAM_SCHEMA_VERSION,
) -> pd.DataFrame:
    """Keep only rows produced by the active numerical-model versions."""
    if df is None:
        return pd.DataFrame()
    return _filter_transport_model_dataframe(
        df,
        transport_model_version,
        electrical_noise_model_version,
        rng_stream_schema_version,
    )


def _with_file_lock(path: Path, fn: Callable[[], None], timeout_s: float = 60.0) -> None:
    """Serialize writers using a sibling lock understood by readers and maintenance."""
    lock = path.with_suffix(path.suffix + ".lock")
    t0 = time.time()
    while True:
        try:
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
                print(f"⚠️  CSV lock timeout ({timeout_s}s) for {path.name}, attempting cleanup...")
                try:
                    lock.unlink(missing_ok=True)
                    time.sleep(0.1)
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
                except Exception:
                    print(f"⚠️  CSV lock cleanup failed for {path.name}, proceeding without lock protection")
                    fn()
                    return
            time.sleep(0.1)


def _extract_csv_metadata(
    df: pd.DataFrame,
    *,
    csv_path: Optional[Path] = None,
    explicit_stage_ids: Any = None,
) -> Dict[str, Any]:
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
    for column in numeric_candidates:
        if column in df.columns:
            series = pd.to_numeric(df[column], errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan).dropna()
            if not series.empty:
                medians[column] = float(series.median())
    if medians:
        meta["medians"] = medians

    categorical_candidates = ["mode", "correlation_mode", "detector_mode", "burst_shape", "use_ctrl"]
    categories: Dict[str, List[str]] = {}
    for column in categorical_candidates:
        if column in df.columns:
            values = df[column].dropna().unique().tolist()
            if values:
                categories[column] = [str(value) for value in values]
    if categories:
        meta["categories"] = categories

    return meta


def _write_csv_metadata(csv_path: Path, metadata: Dict[str, Any]) -> None:
    meta_path = csv_path.with_suffix(csv_path.suffix + ".meta.json")
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    payload = dict(metadata)
    payload.update(_stage_metadata_fields(_resolve_stage_ids(csv_path, metadata=payload)))
    for key, current_version in NUMERICAL_MODEL_VERSION_COLUMNS.items():
        payload[key] = current_version
    payload["generated_at"] = time.time()
    payload.setdefault("source_csv", str(csv_path))
    if os.environ.get("MCVD_RUN_FINGERPRINT"):
        payload["run_master_fingerprint"] = os.environ["MCVD_RUN_FINGERPRINT"]
    if os.environ.get("MCVD_RUN_CONFIG_SHA256"):
        payload["run_master_config_sha256"] = os.environ["MCVD_RUN_CONFIG_SHA256"]
    if os.environ.get("MCVD_RUN_PRESET"):
        payload["run_master_preset"] = os.environ["MCVD_RUN_PRESET"]
    with open(tmp_meta, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_meta, meta_path)


def _write_prepared_csv_unlocked(csv_path: Path, prepared_df: pd.DataFrame, resolved_stage_ids: Sequence[int]) -> None:
    unique_tag = f".tmp.{os.getpid()}_{threading.get_ident()}_{int(time.time()*1e9)}"
    tmp = csv_path.with_suffix(csv_path.suffix + unique_tag)
    prepared_df.to_csv(tmp, index=False)
    try:
        os.replace(tmp, csv_path)
        _write_csv_metadata(
            csv_path,
            _extract_csv_metadata(prepared_df, csv_path=csv_path, explicit_stage_ids=resolved_stage_ids),
        )
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def _write_csv_unlocked(csv_path: Path, df: pd.DataFrame, stage_ids: Any = None) -> None:
    resolved_stage_ids = _resolve_stage_ids(csv_path, explicit_stage_ids=stage_ids, df=df)
    prepared_df = _ensure_stage_columns(df, resolved_stage_ids)
    _write_prepared_csv_unlocked(csv_path, prepared_df, resolved_stage_ids)


def atomic_write_csv(csv_path: Path, df: pd.DataFrame, stage_ids: Any = None) -> None:
    """Atomically write a CSV and refresh its metadata sidecar."""
    _with_file_lock(csv_path, lambda: _write_csv_unlocked(csv_path, df, stage_ids=stage_ids))


def robust_read_csv(path: Path, wait_lock_s: float = 1.0, **kwargs) -> pd.DataFrame:
    """Read a CSV defensively while tolerating partially written rows."""
    if path is None:
        return pd.DataFrame()
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()

    lock = path.with_suffix(path.suffix + ".lock")
    t0 = time.time()
    while lock.exists() and (time.time() - t0) < wait_lock_s:
        time.sleep(0.05)

    read_kwargs: Dict[str, Any] = {"encoding_errors": "ignore"}
    read_kwargs.update(kwargs)
    bad_count = [0]

    if "on_bad_lines" not in read_kwargs:
        def _capture_bad_line(_: List[str]) -> None:
            bad_count[0] += 1
            return None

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


def read_current_transport_csv(
    path: Path,
    wait_lock_s: float = 1.0,
    transport_model_version: Optional[str] = TRANSPORT_MODEL_VERSION,
    electrical_noise_model_version: Optional[str] = ELECTRICAL_NOISE_MODEL_VERSION,
    rng_stream_schema_version: Optional[str] = RNG_STREAM_SCHEMA_VERSION,
    **kwargs,
) -> pd.DataFrame:
    """Read a CSV and drop rows from stale numerical-model versions."""
    return filter_dataframe_by_transport_model(
        robust_read_csv(path, wait_lock_s=wait_lock_s, **kwargs),
        transport_model_version,
        electrical_noise_model_version,
        rng_stream_schema_version,
    )


def ablation_token(use_ctrl: bool) -> str:
    """Return the stable filename token for one CTRL ablation branch."""
    return "ctrl" if use_ctrl else "noctrl"


def stage_csv_paths(stage: str, data_dir: Path, mode: str, suffix: str, use_ctrl: bool) -> Tuple[Path, Path, Path]:
    """Resolve canonical, selected-branch, and opposite-branch CSV paths."""
    template = STAGE_CSV_BASENAMES[stage]
    base = template.format(mode=mode.lower())
    canonical = data_dir / f"{base}{suffix}.csv"
    token = ablation_token(use_ctrl)
    branch = data_dir / f"{base}__{token}{suffix}.csv"
    other_token = "noctrl" if token == "ctrl" else "ctrl"
    other_branch = data_dir / f"{base}__{other_token}{suffix}.csv"
    return canonical, branch, other_branch


def dedupe_ser_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    nm_key = None
    for candidate in ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol"):
        if candidate in df.columns:
            nm_key = candidate
            break
    if nm_key is None:
        return df
    subset = [nm_key]
    if "use_ctrl" in df.columns:
        subset.append("use_ctrl")
    return df.drop_duplicates(subset=subset, keep="last").sort_values(subset)


def dedupe_lod_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "distance_um" not in df.columns:
        return df
    df = df.copy()
    keys = ["distance_um"]
    if "use_ctrl" in df.columns:
        keys.append("use_ctrl")
    if "lod_nm" in df.columns:
        lod_values = pd.to_numeric(df["lod_nm"], errors="coerce")
        df["__is_valid__"] = lod_values.gt(0) & np.isfinite(lod_values)
        ordered = df.sort_index()
        latest = ordered.groupby(keys, as_index=False, group_keys=False).tail(1)
        valid = ordered[ordered["__is_valid__"]].groupby(keys, as_index=False, group_keys=False).tail(1)
        result = pd.concat([latest, valid]).drop_duplicates(subset=keys, keep="last").drop(columns=["__is_valid__"])
    else:
        result = df.drop_duplicates(subset=keys, keep="last")
    return result.sort_values(keys)


def dedupe_distance_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "distance_um" not in df.columns:
        return df
    keys = ["distance_um"]
    if "use_ctrl" in df.columns:
        keys.append("use_ctrl")
    return df.drop_duplicates(subset=keys, keep="last").sort_values(keys)


def dedupe_isi_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys: List[str] = []
    if "distance_um" in df.columns:
        keys.append("distance_um")
    if "pipeline.guard_factor" in df.columns:
        keys.append("pipeline.guard_factor")
    elif "guard_factor" in df.columns:
        keys.append("guard_factor")
    if "use_ctrl" in df.columns:
        keys.append("use_ctrl")
    if not keys:
        return df
    return df.drop_duplicates(subset=keys, keep="last").sort_values(keys)


def dedupe_device_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    if "param_value" in df.columns:
        df["param_value"] = pd.to_numeric(df["param_value"], errors="coerce")
    keys: List[str] = []
    if "param_type" in df.columns:
        keys.append("param_type")
    if "param_value" in df.columns:
        keys.append("param_value")
    if "use_ctrl" in df.columns:
        keys.append("use_ctrl")
    if not keys:
        return df
    return df.drop_duplicates(subset=keys, keep="last").sort_values(keys)


def dedupe_guard_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    guard_col = "guard_factor" if "guard_factor" in df.columns else "pipeline.guard_factor" if "pipeline.guard_factor" in df.columns else None
    if guard_col is None:
        return df
    df = df.copy()
    df["distance_um"] = pd.to_numeric(df.get("distance_um", pd.Series(dtype=float)), errors="coerce")
    df[guard_col] = pd.to_numeric(df[guard_col], errors="coerce")
    if "use_ctrl" in df.columns:
        df["use_ctrl"] = df["use_ctrl"].astype(bool)
    keys = ["distance_um", guard_col]
    if "use_ctrl" in df.columns:
        keys.append("use_ctrl")
    return df.dropna(subset=keys).drop_duplicates(subset=keys, keep="last").sort_values(keys)


def dedupe_guard_frontier_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["distance_um"] = pd.to_numeric(df.get("distance_um", pd.Series(dtype=float)), errors="coerce")
    if "use_ctrl" in df.columns:
        df["use_ctrl"] = df["use_ctrl"].astype(bool)
    keys = ["distance_um"]
    if "use_ctrl" in df.columns:
        keys.append("use_ctrl")
    return df.dropna(subset=keys).drop_duplicates(subset=keys, keep="last").sort_values(keys)


SWEEP_BASE_CONFIG_HASH_COLUMN = "sweep_base_config_hash"

# Tables in which all rows of one CTRL state form one curve of one sweep, so that
# rows of another configuration must not stand beside them.
SINGLE_CONFIGURATION_STAGES = frozenset({"ser"})


def stage_for_csv(csv_path: Path) -> Optional[str]:
    """Return the stage key of a canonical or branch table from its file name."""
    name = csv_path.name
    for stage, template in STAGE_CSV_BASENAMES.items():
        prefix = template.split("{", 1)[0]
        if name.startswith(prefix):
            return stage
    return None


def _config_hashes(df: pd.DataFrame) -> pd.Series:
    if SWEEP_BASE_CONFIG_HASH_COLUMN not in df.columns:
        return pd.Series("", index=df.index, dtype=object)
    return df[SWEEP_BASE_CONFIG_HASH_COLUMN].map(lambda value: "" if pd.isna(value) else str(value).strip())


def _single_config_hash(frames: Iterable[pd.DataFrame]) -> Optional[str]:
    """Return the configuration hash shared by every row of ``frames``, if there is one."""
    hashes: Set[str] = set()
    for frame in frames:
        if frame is not None and not frame.empty:
            hashes.update(_config_hashes(frame))
    hashes.discard("")
    return next(iter(hashes)) if len(hashes) == 1 else None


# Rows that a single-configuration table no longer keeps are moved to a table of
# the same name in this subfolder of the data folder. The patterns that find the
# tables (results/data/ser_vs_nm*.csv) do not descend into it.
SUPERSEDED_DIR_NAME = "superseded"

WriteUnlocked = Callable[[Path, pd.DataFrame, Sequence[int]], None]
WithLock = Callable[[Path, Callable[[], None]], None]


class SupersededRowsArchiveError(RuntimeError):
    """Rows that a table drops could not be copied to its archive; the table is left as it was."""


def superseded_archive_path(table_csv: Path) -> Path:
    """Return the archive that keeps the rows ``table_csv`` drops."""
    return table_csv.parent / SUPERSEDED_DIR_NAME / table_csv.name


def _csv_text_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` as the text a CSV file of it holds, one string per cell."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer, dtype=str, keep_default_na=False)


def archive_superseded_rows(
    table_csv: Path,
    rows: pd.DataFrame,
    *,
    with_lock: Optional[WithLock] = None,
    write_unlocked: Optional[WriteUnlocked] = None,
) -> Path:
    """Append ``rows`` to the archive of ``table_csv`` and return the archive path.

    Earlier archived rows are kept, the columns are the union of both, and a row
    that is already archived with the same text in every column is not added
    again. The archive is read, extended and written under its own lock with the
    atomic writer of the tables. Any failure raises SupersededRowsArchiveError.
    """
    archive = superseded_archive_path(table_csv)
    lock = with_lock or _with_file_lock
    write = write_unlocked or _write_prepared_csv_unlocked

    def _append() -> None:
        new_rows = _csv_text_frame(rows)
        if archive.exists():
            existing = pd.read_csv(archive, dtype=str, keep_default_na=False)
        else:
            existing = pd.DataFrame(dtype=str)
        columns = list(existing.columns) + [column for column in new_rows.columns if column not in existing.columns]
        combined = pd.concat([existing, new_rows], ignore_index=True).reindex(columns=columns).fillna("")
        combined = combined.drop_duplicates(keep="first").reset_index(drop=True)
        write(archive, combined, _resolve_stage_ids(archive))

    try:
        archive.parent.mkdir(parents=True, exist_ok=True)
        lock(archive, _append)
    except Exception as exc:
        raise SupersededRowsArchiveError(
            f"could not copy {len(rows)} row(s) of {table_csv.name} computed with another configuration "
            f"to {archive} ({type(exc).__name__}: {exc}); {table_csv.name} was not changed."
        ) from exc
    return archive


def _warn_rows_moved(label: str, moved_hashes: pd.Series, reference_hash: str, archive: Path) -> None:
    counts = moved_hashes.replace("", "<none recorded>").value_counts()
    details = ", ".join(f"{int(count)} row(s) of {value}" for value, count in counts.items())
    logger.warning(
        "%s: moved %d row(s) computed with another configuration (%s) to %s; the table keeps "
        "only rows of configuration %s (column %s).",
        label,
        int(len(moved_hashes)),
        details,
        archive,
        reference_hash,
        SWEEP_BASE_CONFIG_HASH_COLUMN,
    )


def drop_rows_of_other_configurations(
    df: pd.DataFrame,
    reference_hash: Optional[str],
    *,
    table_csv: Path,
    with_lock: Optional[WithLock] = None,
    write_unlocked: Optional[WriteUnlocked] = None,
) -> pd.DataFrame:
    """Keep only rows computed with the configuration ``reference_hash``.

    Rows of another configuration, and rows that record none, are first copied to
    the archive of ``table_csv`` (superseded_archive_path) and then left out, with
    a warning that names the archive and counts the rows per configuration hash.
    """
    if df.empty or not reference_hash:
        return df
    hashes = _config_hashes(df)
    keep = hashes == reference_hash
    if bool(keep.all()):
        return df
    archive = archive_superseded_rows(table_csv, df[~keep], with_lock=with_lock, write_unlocked=write_unlocked)
    _warn_rows_moved(table_csv.name, hashes[~keep], reference_hash, archive)
    return df[keep]


def _ctrl_states(df: pd.DataFrame) -> pd.Series:
    if "use_ctrl" not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return df["use_ctrl"].map(lambda value: _row_use_ctrl({"use_ctrl": value}))


def drop_canonical_rows_of_other_configurations(
    combined: pd.DataFrame,
    branch_frames: Sequence[pd.DataFrame],
    *,
    table_csv: Path,
    with_lock: Optional[WithLock] = None,
    write_unlocked: Optional[WriteUnlocked] = None,
) -> pd.DataFrame:
    """Within each CTRL state, keep the rows of the configuration its branch files hold.

    The branch files are written by the runs themselves; the canonical table may
    still hold rows of earlier runs. A CTRL state whose branch rows carry no single
    configuration hash is left as it is. The rows left out are first copied to the
    archive of ``table_csv`` in one step.
    """
    branch_frames = [frame for frame in branch_frames if frame is not None and not frame.empty]
    if combined.empty or not branch_frames:
        return combined
    branch_rows = pd.concat(branch_frames, ignore_index=True)
    branch_states = _ctrl_states(branch_rows)
    states = _ctrl_states(combined)
    keep = pd.Series(True, index=combined.index)
    moved: List[Tuple[str, pd.Series, str]] = []
    for state in dict.fromkeys(branch_states.tolist()):
        reference = _single_config_hash([branch_rows[branch_states.map(lambda value: value == state)]])
        if reference is None:
            continue
        group_rows = combined[states.map(lambda value: value == state)]
        if group_rows.empty:
            continue
        hashes = _config_hashes(group_rows)
        other = hashes != reference
        if not bool(other.any()):
            continue
        keep.loc[group_rows.index[other.to_numpy()]] = False
        label = table_csv.name if state is None else f"{table_csv.name} (use_ctrl={state})"
        moved.append((label, hashes[other], reference))
    if not moved:
        return combined
    archive = archive_superseded_rows(table_csv, combined[~keep], with_lock=with_lock, write_unlocked=write_unlocked)
    for label, moved_hashes, reference in moved:
        _warn_rows_moved(label, moved_hashes, reference, archive)
    return combined[keep]


def _row_use_ctrl(row: Dict[str, Any], default: Optional[bool] = None) -> Optional[bool]:
    if "use_ctrl" in row:
        value = row["use_ctrl"]
        if pd.isna(value):
            return default
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "1", "t", "yes"}:
            return True
        if text in {"false", "0", "f", "no"}:
            return False
        try:
            return bool(int(float(text)))
        except (TypeError, ValueError):
            return default
    return default


def _lod_row_is_valid(row: Dict[str, Any]) -> bool:
    value = row.get("lod_nm")
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric > 0.0


def _extract_numeric(row: Dict[str, Any], *candidates: str) -> Optional[float]:
    for key in candidates:
        if key in row:
            value = row[key]
            if pd.isna(value):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


class _StageBranchAccumulator:
    """Select the best resumable row for each stage-specific scientific key."""
    def __init__(self, stage: str, default_use_ctrl: Optional[bool] = None, filter_use_ctrl: Optional[bool] = None) -> None:
        self.stage = stage
        self.default_use_ctrl = default_use_ctrl
        self.filter_use_ctrl = filter_use_ctrl
        self._records: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._seq = 0

    def add_dataframe(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        for row in df.to_dict(orient="records"):
            self.add_row({str(key): value for key, value in row.items()})

    def add_row(self, row: Dict[str, Any]) -> None:
        local = dict(row)
        use_ctrl = _row_use_ctrl(local, self.default_use_ctrl)
        if self.filter_use_ctrl is not None and use_ctrl is not None and use_ctrl != self.filter_use_ctrl:
            return
        if use_ctrl is None and self.default_use_ctrl is not None:
            use_ctrl = self.default_use_ctrl
        if use_ctrl is not None:
            local["use_ctrl"] = bool(use_ctrl)
        key = self._make_key(local, use_ctrl)
        if key is None:
            self._seq += 1
            return
        status = self._status(local)
        existing = self._records.get(key)
        if existing is None or self._should_replace(existing["__status__"], status):
            local["__status__"] = status
            self._records[key] = local
        self._seq += 1

    def finalize(self, dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame()
        rows = []
        for record in self._records.values():
            rec = dict(record)
            rec.pop("__status__", None)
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
        priority = 1 if self.stage == "lod" and _lod_row_is_valid(row) else 0
        return (priority, self._seq)

    @staticmethod
    def _should_replace(existing: Tuple[int, int], new: Tuple[int, int]) -> bool:
        if new[0] > existing[0]:
            return True
        if new[0] == existing[0] and new[1] >= existing[1]:
            return True
        return False


def _load_stage_csv(
    stage: str,
    csv_path: Path,
    dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame],
    use_ctrl: Optional[bool] = None,
    filter_use_ctrl: Optional[bool] = None,
) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    accumulator = _StageBranchAccumulator(stage, default_use_ctrl=use_ctrl, filter_use_ctrl=filter_use_ctrl)
    try:
        for chunk in pd.read_csv(csv_path, chunksize=50_000):
            chunk = _filter_transport_model_dataframe(chunk)
            if chunk.empty:
                continue
            accumulator.add_dataframe(chunk)
    except Exception:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return pd.DataFrame()
        df = _filter_transport_model_dataframe(df)
        accumulator.add_dataframe(df)
    return accumulator.finalize(dedupe_fn)


def load_existing_lod_dataframe(data_dir: Path, mode: str, suffix: str, use_ctrl: bool) -> Tuple[pd.DataFrame, Optional[Path]]:
    """Load a compatible LoD branch, falling back to the canonical table."""
    lod_csv, lod_csv_branch, _ = stage_csv_paths("lod", data_dir, mode, suffix, use_ctrl)
    branch_df = _load_stage_csv("lod", lod_csv_branch, dedupe_lod_dataframe, use_ctrl=use_ctrl, filter_use_ctrl=use_ctrl)
    if not branch_df.empty:
        return branch_df, lod_csv_branch
    canonical_df = _load_stage_csv("lod", lod_csv, dedupe_lod_dataframe, use_ctrl=use_ctrl, filter_use_ctrl=use_ctrl)
    if not canonical_df.empty:
        return canonical_df, lod_csv
    return pd.DataFrame(), None


def filter_dataframe_by_correlation_mode(df: Optional[pd.DataFrame], correlation_mode: Optional[str]) -> pd.DataFrame:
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


def clear_csv_with_metadata(csv_path: Path) -> None:
    """Remove a CSV and its metadata sidecar as one logical artefact."""
    meta_path = csv_path.with_suffix(csv_path.suffix + ".meta.json")
    for path in (csv_path, meta_path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


def update_branch_csv(
    stage: str,
    branch_csv: Path,
    new_frames: Iterable[pd.DataFrame],
    use_ctrl: bool,
    dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame],
    existing_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge new frames into one ablation branch using stage-specific row quality.

    For a single-configuration table, existing rows of another configuration than
    the new rows are moved to the table's archive (superseded_archive_path) with a
    warning before the new rows are merged in, also where a new row replaces one
    at the same point.
    """
    flush_staged_rows(branch_csv)
    new_frames = [frame for frame in new_frames if frame is not None and not frame.empty]
    accumulator = _StageBranchAccumulator(stage, default_use_ctrl=use_ctrl)
    existing = existing_df if existing_df is not None and not existing_df.empty else None
    if existing is None and branch_csv.exists():
        loaded = _load_stage_csv(stage, branch_csv, dedupe_fn, use_ctrl=use_ctrl)
        if not loaded.empty:
            existing = loaded
    if existing is not None:
        if stage in SINGLE_CONFIGURATION_STAGES:
            existing = drop_rows_of_other_configurations(
                existing, _single_config_hash(new_frames), table_csv=branch_csv
            )
        accumulator.add_dataframe(existing)
    for frame in new_frames:
        accumulator.add_dataframe(frame)
    combined = accumulator.finalize(dedupe_fn)
    if not combined.empty:
        atomic_write_csv(branch_csv, combined, stage_ids=STAGE_IDS_BY_KEY.get(stage))
    return combined


def discover_stage_suffixes(stage: str, mode: str, data_dir: Path) -> Set[str]:
    """Discover persisted experiment suffixes for a stage and modulation mode."""
    template = STAGE_CSV_BASENAMES.get(stage)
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


def ensure_ablation_branch(
    stage: str,
    canonical_csv: Path,
    branch_csv: Path,
    use_ctrl: bool,
    resume: bool,
    dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Materialize a resumable ablation branch from compatible canonical rows."""
    if branch_csv.exists():
        branch_df = _load_stage_csv(stage, branch_csv, dedupe_fn, use_ctrl=use_ctrl)
        if not branch_df.empty:
            return branch_df
    if resume and canonical_csv.exists():
        branch_df = _load_stage_csv(stage, canonical_csv, dedupe_fn, use_ctrl=use_ctrl, filter_use_ctrl=use_ctrl)
        if not branch_df.empty:
            atomic_write_csv(branch_csv, branch_df, stage_ids=STAGE_IDS_BY_KEY.get(stage))
            return branch_df
    return pd.DataFrame()


def merge_branch_csv(canonical_csv: Path, branch_paths: List[Path], dedupe_fn: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    """Merge compatible branch files into the canonical stage CSV.

    For a single-configuration table, the canonical rows of each CTRL state keep
    only the configuration that the branch files hold for that state; the other
    rows are moved to the table's archive (superseded_archive_path) before the
    branch rows are merged in.
    """
    for path in branch_paths + [canonical_csv]:
        flush_staged_rows(path)
    canonical_frame = pd.DataFrame()
    branch_frames: List[pd.DataFrame] = []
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
    if not canonical_frame.empty and stage_for_csv(canonical_csv) in SINGLE_CONFIGURATION_STAGES:
        canonical_frame = drop_canonical_rows_of_other_configurations(
            canonical_frame, branch_frames, table_csv=canonical_csv
        )
    frames = [frame for frame in [canonical_frame] + branch_frames if not frame.empty]
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    combined = dedupe_fn(combined)
    atomic_write_csv(canonical_csv, combined)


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
    """Merge process-local shards into the canonical CSV under its writer lock."""
    staging = csv_path.parent / ".staging"
    if not staging.exists():
        return
    pattern = f"{csv_path.stem}__*.csv"
    for shard in staging.glob(pattern):
        try:
            shard_df = robust_read_csv(shard)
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
                    existing = _filter_transport_model_dataframe(robust_read_csv(csv_path))
                    combined = pd.concat([existing, shard_df], ignore_index=True)
                except Exception:
                    combined = shard_df
            else:
                combined = shard_df
            _write_csv_unlocked(csv_path, combined)

        _with_file_lock(csv_path, _append_shard)
        shard.unlink(missing_ok=True)


def append_row_atomic(
    csv_path: Path,
    row: Dict[str, Any],
    columns: Optional[List[str]] = None,
    stage_ids: Any = None,
) -> None:
    """Append one row through a process-local shard and stage-aware metadata path."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if row.get("mode", "").startswith("CSK") and row.get("csk_store_combiner_meta", True):
        if "combiner" not in row:
            row["combiner"] = row.get("csk_selected_combiner", row.get("csk_combiner", "zscore"))
        if "sigma_da" not in row:
            row["sigma_da"] = row.get("noise_sigma_da", np.nan)
        if "sigma_sero" not in row:
            row["sigma_sero"] = row.get("noise_sigma_sero", np.nan)
        if "rho_cc" not in row:
            row["rho_cc"] = row.get("rho_cc", 0.0)
        if "leakage_frac" not in row:
            combiner = row.get("combiner", "zscore")
            row["leakage_frac"] = row.get("csk_leakage_frac", 0.0) if combiner == "leakage" else np.nan
        row.setdefault("csk_levels", row.get("M", 4))
        row.setdefault("csk_target_channel", "DA")

    resolved_stage_ids = _resolve_stage_ids(csv_path, explicit_stage_ids=stage_ids)
    staged_row = dict(row)
    for column, current_version in NUMERICAL_MODEL_VERSION_COLUMNS.items():
        staged_row.setdefault(column, current_version)
    stage_fields = _stage_metadata_fields(resolved_stage_ids)
    if "stage_id" in stage_fields:
        staged_row.setdefault("stage_id", stage_fields["stage_id"])
    if "stage_ids" in stage_fields and len(resolved_stage_ids) > 1:
        staged_row.setdefault("stage_ids", json.dumps(stage_fields["stage_ids"], separators=(",", ":")))

    new_row = pd.DataFrame([staged_row])
    if columns is not None:
        ordered_columns = list(columns)
        for extra in (*NUMERICAL_MODEL_VERSION_COLUMNS, "stage_id", "stage_ids"):
            if extra in new_row.columns and extra not in ordered_columns:
                ordered_columns.append(extra)
        new_row = new_row.reindex(columns=ordered_columns)

    shard = _shard_path(csv_path)
    header = not shard.exists()
    new_row.to_csv(shard, mode="a", header=header, index=False)


def load_completed_values(
    csv_path: Path,
    key: str,
    use_ctrl: Optional[bool] = None,
    correlation_mode: Optional[str] = None,
    transport_model_version: Optional[str] = TRANSPORT_MODEL_VERSION,
    electrical_noise_model_version: Optional[str] = ELECTRICAL_NOISE_MODEL_VERSION,
    rng_stream_schema_version: Optional[str] = RNG_STREAM_SCHEMA_VERSION,
) -> Set[str]:
    """Return canonical keys already completed for the requested experiment scope."""
    if not csv_path.exists():
        return set()
    try:
        df = robust_read_csv(csv_path)
        if df.empty:
            return set()

        df = _filter_transport_model_dataframe(
            df,
            transport_model_version,
            electrical_noise_model_version,
            rng_stream_schema_version,
        )
        if df.empty:
            return set()

        if use_ctrl is not None and "use_ctrl" in df.columns:
            df = df[df["use_ctrl"] == use_ctrl]

        corr_mode = str(correlation_mode or "").strip().lower()
        if corr_mode:
            if "correlation_mode" not in df.columns:
                return set()
            corr_series = df["correlation_mode"].astype(str).str.strip().str.lower()
            df = df[corr_series == corr_mode]
            if df.empty:
                return set()

        for candidate in (key, "pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol"):
            if candidate in df.columns:
                values = pd.to_numeric(df[candidate], errors="coerce").dropna().tolist()
                return set(_value_key(value) for value in values)
    except Exception:
        pass
    return set()
