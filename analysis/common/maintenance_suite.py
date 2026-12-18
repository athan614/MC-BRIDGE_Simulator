"""
Maintenance helpers for simulator result and cache management.

This module centralises the logic used by ``run_final_analysis.py`` and
``run_master.py`` so both front-ends expose the same maintenance surface. Stage
ownership metadata is the extension point for adding reset behavior without
scattering deletion patterns across command-line and dashboard front-ends.
"""

from __future__ import annotations

import csv
import glob
import shutil
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from datetime import datetime
from typing import TextIO
import sys

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


TreePrinter = Callable[[str], None]

# Folders, relative to the project root, that hold detector-threshold files:
# results/data, where the analysis backend writes them (_thresholds_filename),
# and results/cache, the folder these commands searched before; both are
# listed and cleared.
THRESHOLD_CACHE_DIRS: Tuple[Path, ...] = (Path("results") / "data", Path("results") / "cache")


@dataclass(frozen=True)
class StageDefinition:
    """Metadata describing a resettable analysis stage/sweep."""

    id: str
    name: str
    description: str
    csv_patterns: Tuple[str, ...]
    cache_patterns: Tuple[str, ...]
    extra_patterns: Tuple[str, ...] = ()


# Reset ownership follows the public stage numbering used by all runner front-ends.
#   Stage 1 - SER vs Nm sweeps
#   Stage 2 - LoD vs distance generation
#   Stage 3 - Device FoM parameter sweeps
#   Stage 4 - Guard-frontier / ISI trade-off sweeps
#   Stage IDs 5--7 are unassigned and intentionally absent from the public
#   runtime registry.
#   Stage 8 - Sensitivity sweeps (temp/diffusion/binding/device/correlation)
#   Stage 9 - Symbol-period (Ts) sweeps
#   Stage 10 - Capacity analysis exports
#   Stage 11 - Hybrid multidimensional benchmarks
#   Stage 12 - Hybrid HDS grid

STAGE_REGISTRY: Dict[str, StageDefinition] = {
    "1": StageDefinition(
        id="1",
        name="SER vs Nm",
        description="Monte Carlo SER curves per modulation mode.",
        csv_patterns=(
            "results/data/ser_vs_nm*.csv",
            "results/data/noise_only_*.csv",
        ),
        cache_patterns=(
            "results/cache/*/ser_vs_nm_*",
            "results/cache/*/ser_vs_nm*/**",
            "results/cache/*/transport_*/**/ser_vs_nm*/**",
            "results/cache/*/nm_refine*/**",
            "results/cache/*/transport_*/**/nm_refine*/**",
            "results/cache/*/ser_refine*/**",
            "results/cache/*/transport_*/**/ser_refine*/**",
        ),
        extra_patterns=(
            # Metadata sidecars of the tables, and the zero-signal noise resume record.
            "results/data/ser_vs_nm*.csv.meta.json",
            "results/data/noise_only_*.meta.json",
        ),
    ),
    "2": StageDefinition(
        id="2",
        name="LoD vs distance",
        description="LoD grid search and validation.",
        csv_patterns=(
            "results/data/lod_vs_distance_*.csv",
            "results/data/ser_snr_vs_distance_*.csv",
        ),
        cache_patterns=(
            "results/cache/*/lod_state/**",
            "results/cache/*/transport_*/**/lod_state/**",
            "results/cache/*/lod_search*/**",
            "results/cache/*/transport_*/**/lod_search*/**",
            "results/cache/*/lod_validation*/**",
            "results/cache/*/transport_*/**/lod_validation*/**",
            "results/cache/*/lod_sigma*/**",
            "results/cache/*/transport_*/**/lod_sigma*/**",
            "results/cache/*/d*um/**",
            "results/cache/*/transport_*/**/d*um/**",
            # Seed results of the SER/SNR-versus-distance sweep.
            "results/cache/*/lod_vs_distance*/**",
            "results/cache/*/transport_*/**/lod_vs_distance*/**",
        ),
        extra_patterns=(
            "results/data/lod_vs_distance_*.meta.json",
            "results/data/lod_vs_distance_*.lock",
            "results/data/ser_snr_vs_distance_*.csv.meta.json",
            "results/data/shared_nm_anchor_dist_*.json",
        ),
    ),
    "3": StageDefinition(
        id="3",
        name="Device FoM sweeps",
        description="OECT gm/C sweeps used for device figures of merit.",
        csv_patterns=("results/data/device_fom_*.csv",),
        cache_patterns=(
            "results/cache/*/device_fom*/**",
            "results/cache/*/transport_*/**/device_fom*/**",
        ),
        extra_patterns=(
            "results/figures/fig_device_fom.png",
            "results/data/device_fom_*.csv.meta.json",
            "results/data/shared_nm_anchor_device_*.json",
        ),
    ),
    "4": StageDefinition(
        id="4",
        name="Guard frontier / ISI trade-off",
        description="Guard-factor sweeps and derived ISI frontiers.",
        csv_patterns=(
            "results/data/guard_frontier_*.csv",
            "results/data/guard_tradeoff_*.csv",
            "results/data/isi_tradeoff_*.csv",
            # Hybrid ISI-distance grid: canonical table and its CTRL branches.
            "results/data/isi_grid_hybrid*.csv",
        ),
        cache_patterns=(
            "results/cache/*/guard_frontier*/**",
            "results/cache/*/transport_*/**/guard_frontier*/**",
            "results/cache/*/guard_tradeoff*/**",
            "results/cache/*/transport_*/**/guard_tradeoff*/**",
            "results/cache/*/isi_tradeoff*/**",
            "results/cache/*/transport_*/**/isi_tradeoff*/**",
        ),
        extra_patterns=(
            "results/figures/fig_guard_frontier.png",
            "results/figures/fig_isi_tradeoff.png",
            "results/data/guard_frontier_*.csv.meta.json",
            "results/data/guard_tradeoff_*.csv.meta.json",
            "results/data/isi_tradeoff_*.csv.meta.json",
            # Hybrid grid sidecars and resume records (<branch>.resume.json; older
            # versions kept the resume record at <branch>.csv.meta.json), and the
            # backups written when a resume record did not match.
            "results/data/isi_grid_hybrid*.json",
            "results/data/isi_grid_hybrid*.bak_*",
        ),
    ),
    "8": StageDefinition(
        id="8",
        name="Sensitivity sweeps",
        description="Parameter sensitivity sweeps (T, D, binding, device gm/C, correlation).",
        csv_patterns=(
            "results/data/sensitivity_T_*.csv",
            "results/data/sensitivity_D_*.csv",
            "results/data/sensitivity_binding*.csv",
            "results/data/sensitivity_device*.csv",
            "results/data/sensitivity_corr*.csv",
            "results/data/sensitivity_ctrl_regime*.csv",
        ),
        cache_patterns=(
            "results/cache/stage8_anchor_*.json",
        ),
        extra_patterns=(
            "results/figures/fig_sensitivity_*.png",
            # Point rows not yet merged into the tables.
            "results/data/.tmp_sensitivity/sensitivity_*",
        ),
    ),
    "9": StageDefinition(
        id="9",
        name="Ts sweeps",
        description="SNR/SER versus symbol-period sweeps.",
        csv_patterns=(
            "results/data/snr_vs_ts_*.csv",
            "results/data/stage09_parts",
            "results/data/stage09_parts/**",
            "results/data/stage10_parts",
            "results/data/stage10_parts/**",
            "results/data/snr_panels_summary*.csv",
        ),
        cache_patterns=(
            "results/cache/stage09_anchor_*.json",
            "results/cache/*/snr_vs_ts*/**",
            "results/cache/*/transport_*/**/snr_vs_ts*/**",
        ),
        extra_patterns=(
            "results/figures/fig_snr_vs_ts*.png",
            "results/figures/fig_snr_panels*.png",
            "results/data/snr_vs_ts_*.csv.meta.json",
            "results/data/snr_panels_summary*.csv.meta.json",
        ),
    ),
    "10": StageDefinition(
        id="10",
        name="Information-retention analysis",
        description="Memoryless scalar soft-MI proxy table and figures.",
        csv_patterns=(
            "results/data/capacity_bounds*.csv",
        ),
        cache_patterns=(),
        extra_patterns=(
            "results/data/capacity_bounds_table.tex",
            "results/figures/fig_capacity_*.png",
        ),
    ),
    "11": StageDefinition(
        id="11",
        name="Hybrid multidimensional benchmarks",
        description="Hybrid-mode multidimensional ISI/ONSI benchmark panels.",
        csv_patterns=(),
        cache_patterns=(),
        extra_patterns=(
            "results/figures/fig_hybrid_multidim_benchmarks*.png",
        ),
    ),
    "12": StageDefinition(
        id="12",
        name="Hybrid HDS grid",
        description="Hybrid-only Nm x distance decision-surface grid derived from Stage-2 LoD anchors.",
        csv_patterns=(
            "results/data/hybrid_hds_grid.csv",
        ),
        cache_patterns=(),
        extra_patterns=(
            "results/data/hybrid_hds_grid.csv.meta.json",
            "results/data/hybrid_hds_grid.csv.lock",
        ),
    ),
}

STAGE_ALIASES: Dict[str, str] = {
    "ser": "1",
    "ser_vs_nm": "1",
    "nm": "1",
    "lod": "2",
    "2a": "2",
    "lod_vs_distance": "2",
    "device": "3",
    "device_fom": "3",
    "guard": "4",
    "guard_frontier": "4",
    "isi": "4",
    "sensitivity": "8",
    "sensitivity_sweeps": "8",
    "ts": "9",
    "snr_vs_ts": "9",
    "capacity": "10",
    "capacity_analysis": "10",
    "hybrid": "11",
    "hybrid_benchmarks": "11",
    "hybrid_multidim": "11",
    "hybrid_multidim_benchmarks": "11",
    "hds": "12",
    "2b": "12",
    "hybrid_hds": "12",
    "hybrid_hds_grid": "12",
    "hds_grid": "12",
}

TREE_CATEGORIES: Dict[str, Tuple[str, int]] = {
    "cache": ("results/cache", 3),
    "data": ("results/data", 2),
    "figures": ("results/figures", 2),
    "logs": ("results/logs", 1),
}

AVAILABLE_LIST_CATEGORIES = sorted(
    set(TREE_CATEGORIES.keys())
    | {
        "thresholds",
        "lod",
        "ser",
        "device",
        "guard",
        "sensitivity",
        "ts",
        "capacity",
        "hybrid",
        "stages",
        "cache-summary",
        "overview",
    }
)


@dataclass
class MaintenanceContext:
    """Constrain and audit destructive maintenance operations under ``results/``."""
    project_root: Path
    dry_run: bool = False
    log_path: Optional[Path] = None
    _log_handle: Optional[TextIO] = field(init=False, default=None)

    def _ensure_log(self) -> None:
        if not self.log_path:
            return
        if self._log_handle is None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.log_path.open("a", encoding="utf-8")
            stamp = datetime.now().isoformat(timespec="seconds")
            self._log_handle.write(f"\n# Maintenance session {stamp}\n")
            self._log_handle.flush()

    def record(self, message: str) -> None:
        # A dry run writes nothing, not even the maintenance log.
        if not self.log_path or self.dry_run:
            return
        self._ensure_log()
        assert self._log_handle is not None
        self._log_handle.write(message + "\n")
        self._log_handle.flush()

    def _results_root(self) -> Path:
        return (self.project_root / "results").resolve()

    def _within_results(self, path: Path) -> bool:
        try:
            path.resolve(strict=False).relative_to(self._results_root())
            return True
        except ValueError:
            return False

    def delete_path(self, path: Path, verbose: bool = True) -> bool:
        if not path.exists():
            return False
        if not self._within_results(path):
            if verbose:
                print(f"  refused to remove outside results/: {path}")
            self.record(f"refused to remove outside results/: {path}")
            return False
        display = path
        try:
            display = path.relative_to(self.project_root)
        except ValueError:
            pass
        if self.dry_run:
            if verbose:
                print(f"  [dry-run] would remove {display}")
            self.record(f"dry-run -> remove {display}")
            return True
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            if verbose:
                print(f"  removed {display}")
            self.record(f"removed {display}")
            return True
        except Exception as exc:  # pragma: no cover - defensive
            print(f"  failed to remove {display}: {exc}")
            self.record(f"failed to remove {display}: {exc}")
            return False

    def cleanup_empty_dirs(self, path: Path, stop: Path) -> None:
        if self.dry_run:
            return
        try:
            current = path
            while current != stop and current.is_dir():
                if any(current.iterdir()):
                    break
                display = current
                try:
                    display = current.relative_to(self.project_root)
                except ValueError:
                    pass
                current.rmdir()
                self.record(f"removed empty directory {display}")
                current = current.parent
        except FileNotFoundError:
            return

    def close(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


def _print(msg: str, out: TreePrinter) -> None:
    out(msg)


def list_stage_catalog(out: TreePrinter = print) -> None:
    """Emit stage numbering summary."""
    _print("Stage catalogue:", out)
    for stage_id in sorted(STAGE_REGISTRY.keys(), key=int):
        stage = STAGE_REGISTRY[stage_id]
        _print(f"  [{stage.id}] {stage.name} - {stage.description}", out)


def _print_tree(base: Path, out: TreePrinter, max_depth: int = 2) -> None:
    if not base.exists():
        _print(f"  {base} (missing)", out)
        return

    def _walk(path: Path, depth: int) -> None:
        indent = "  " * depth
        label = f"{path.name}/" if path.is_dir() else path.name
        _print(f"{indent}- {label}", out)
        if not path.is_dir() or depth >= max_depth:
            return
        try:
            children = sorted(child for child in path.iterdir() if not child.name.startswith("."))
        except FileNotFoundError:
            return
        for child in children:
            _walk(child, depth + 1)

    _walk(base, 0)


def threshold_cache_files(project_root: Path, modes: Optional[Sequence[str]] = None) -> List[Path]:
    """Return the detector-threshold files under ``project_root``, optionally for some modes."""
    paths: List[Path] = []
    for folder in THRESHOLD_CACHE_DIRS:
        paths.extend(sorted((project_root / folder).glob("thresholds_*.json")))
    tokens = {str(token).strip().lower() for token in modes or () if str(token).strip()}
    tokens.discard("all")
    if tokens:
        paths = [path for path in paths if any(token in path.name.lower() for token in tokens)]
    return paths


def _list_thresholds(project_root: Path, out: TreePrinter) -> None:
    paths = threshold_cache_files(project_root)
    _print("Threshold cache files:", out)
    if not paths:
        _print("  <none>", out)
        return
    for path in paths:
        _print(f"  {path.relative_to(project_root)}", out)


def _list_lod(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    files = sorted(data_root.glob("lod_vs_distance_*.csv"))
    _print("LoD vs distance datasets:", out)
    if not files:
        _print("  <none>", out)
        return
    for csv_path in files:
        distances: List[str] = []
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    value = row.get("distance_um")
                    if value is None:
                        continue
                    try:
                        distances.append(f"{float(value):.0f}")
                    except ValueError:
                        continue
        except FileNotFoundError:
            continue
        summary = ", ".join(sorted(set(distances)))
        _print(f"  {csv_path.relative_to(project_root)} -> [{summary}]", out)


def _list_ser(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    files = sorted(data_root.glob("ser_vs_nm*.csv"))
    _print("SER vs Nm datasets:", out)
    if not files:
        _print("  <none>", out)
        return
    for csv_path in files:
        values: List[str] = []
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    nm_val = None
                    for key in ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol", "Nm", "Nm_per_symbol"):
                        if key in row and row[key]:
                            nm_val = row[key]
                            break
                    if nm_val is None:
                        continue
                    try:
                        values.append(f"{float(nm_val):.0f}")
                    except ValueError:
                        continue
        except FileNotFoundError:
            continue
        summary = ", ".join(sorted(set(values)))
        _print(f"  {csv_path.relative_to(project_root)} -> [{summary}]", out)


def _list_device(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    files = sorted(data_root.glob("device_fom_*.csv"))
    _print("Device FoM datasets:", out)
    if not files:
        _print("  <none>", out)
        return
    for csv_path in files:
        _print(f"  {csv_path.relative_to(project_root)}", out)


def _list_guard(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    trade = sorted(data_root.glob("guard_tradeoff_*.csv"))
    front = sorted(data_root.glob("guard_frontier_*.csv"))
    _print("Guard trade-off datasets:", out)
    if not trade:
        _print("  tradeoff: <none>", out)
    else:
        for path in trade:
            _print(f"  tradeoff: {path.relative_to(project_root)}", out)
    if not front:
        _print("  frontier: <none>", out)
    else:
        for path in front:
            _print(f"  frontier: {path.relative_to(project_root)}", out)


def _list_cache_summary(project_root: Path, out: TreePrinter) -> None:
    cache_root = project_root / "results" / "cache"
    _print("Cache summary (per mode):", out)
    if not cache_root.exists():
        _print("  <cache directory missing>", out)
        return
    for mode_dir in sorted(child for child in cache_root.iterdir() if child.is_dir()):
        _print(f"  {mode_dir.relative_to(project_root)}/", out)
        sweeps = sorted(child.name for child in mode_dir.iterdir() if child.is_dir())
        if not sweeps:
            _print("    <empty>", out)
            continue
        for sweep in sweeps:
            _print(f"    - {sweep}", out)


def _list_sensitivity(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    files = sorted(data_root.glob("sensitivity_*.csv"))
    _print("Sensitivity sweep datasets:", out)
    if not files:
        _print("  <none>", out)
        return
    for csv_path in files:
        _print(f"  {csv_path.relative_to(project_root)}", out)


def _list_ts(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    files = sorted(data_root.glob("snr_vs_ts_*.csv"))
    _print("Ts sweep datasets:", out)
    if not files:
        _print("  <none>", out)
        return
    for csv_path in files:
        _print(f"  {csv_path.relative_to(project_root)}", out)


def _list_capacity(project_root: Path, out: TreePrinter) -> None:
    data_root = project_root / "results" / "data"
    files = sorted(data_root.glob("capacity_bounds*.csv"))
    _print("Information-retention datasets:", out)
    if not files:
        _print("  <none>", out)
        return
    for csv_path in files:
        _print(f"  {csv_path.relative_to(project_root)}", out)


def list_resources(project_root: Path, categories: Sequence[str], ctx: Optional[MaintenanceContext] = None, out: TreePrinter = print) -> None:
    """Render selected workspace inventories through a shared CLI output contract."""
    if not categories:
        _print("No maintenance categories provided.", out)
        return
    for category in categories:
        cat = category.lower()
        if cat in TREE_CATEGORIES:
            rel, depth = TREE_CATEGORIES[cat]
            base = project_root / rel
            _print(f"[{cat}] {base}", out)
            _print_tree(base, out, max_depth=depth)
        elif cat in ("thresholds", "threshold"):
            _list_thresholds(project_root, out)
        elif cat in ("lod", "distance", "distances"):
            _list_lod(project_root, out)
        elif cat in ("ser", "nm", "ser_vs_nm"):
            _list_ser(project_root, out)
        elif cat in ("device", "device_fom"):
            _list_device(project_root, out)
        elif cat in ("guard", "isi", "guard_frontier"):
            _list_guard(project_root, out)
        elif cat in ("sensitivity", "sens"):
            _list_sensitivity(project_root, out)
        elif cat in ("ts", "snr_vs_ts"):
            _list_ts(project_root, out)
        elif cat in ("capacity", "capacity_analysis"):
            _list_capacity(project_root, out)
        elif cat in ("stages", "stage"):
            list_stage_catalog(out)
        elif cat in ("cache-summary", "overview"):
            _list_cache_summary(project_root, out)
        else:
            _print(f"[{cat}] Unknown category. Available: {', '.join(AVAILABLE_LIST_CATEGORIES)}", out)
        if ctx is not None:
            ctx.record(f"listed maintenance category {cat}")


def _latest_matching_csv(data_root: Path, pattern: str) -> Optional[Path]:
    matches = sorted(data_root.glob(pattern))
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def _read_numeric_column(path: Path, column: str) -> List[float]:
    values: List[float] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or column not in reader.fieldnames:
                return values
            for row in reader:
                raw = row.get(column)
                if raw is None or raw == "":
                    continue
                if not isinstance(raw, (str, int, float)):
                    continue
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    values.append(val)
    except FileNotFoundError:
        return values
    return values


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return float("nan")
    mean = sum(values) / len(values)
    var = sum((val - mean) ** 2 for val in values) / (len(values) - 1)
    return math.sqrt(var)


def _median(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    sorted_vals = sorted(values)
    mid = len(sorted_vals) // 2
    if len(sorted_vals) % 2:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def check_sensitivity_regressions(
    project_root: Path,
    out: TreePrinter = print,
    strict: bool = True,
) -> bool:
    """Quick regression checks for Stage-8 sensitivity ctrl-delta outputs."""
    data_root = project_root / "results" / "data"
    errors: List[str] = []

    def _check_delta_std(axis: str, threshold_db: float) -> Optional[Path]:
        path = _latest_matching_csv(data_root, f"sensitivity_{axis}_ctrl_delta_*snr*.csv")
        if path is None:
            errors.append(f"Missing sensitivity_{axis}_ctrl_delta_*snr*.csv (run Stage-8 sweeps).")
            return None
        values = _read_numeric_column(path, "delta_snr_db")
        sigma = _std(values)
        if not math.isfinite(sigma) or sigma <= threshold_db:
            errors.append(
                f"{path.name}: delta_snr_db std={sigma:.3g} dB (expected > {threshold_db:.2f} dB)."
            )
        return path

    _check_delta_std("device", 0.05)
    _check_delta_std("binding", 0.05)
    corr_path = _check_delta_std("corr", 0.05)

    if corr_path is not None:
        snr_vals = _read_numeric_column(corr_path, "snr_on")
        snr_std = _std(snr_vals)
        if not math.isfinite(snr_std) or snr_std <= 0.1:
            errors.append(
                f"{corr_path.name}: snr_on std={snr_std:.3g} dB (expected > 0.10 dB)."
            )

        ser_vals = _read_numeric_column(corr_path, "ser_on")
        ser_med = _median(ser_vals)
        if not math.isfinite(ser_med) or ser_med >= 0.2:
            errors.append(
                f"{corr_path.name}: ser_on median={ser_med:.3g} (expected < 0.2; avoid ~0.5)."
            )

    if errors:
        for msg in errors:
            out(f"[error] {msg}")
        if strict:
            raise RuntimeError("Sensitivity regression checks failed.")
        return False

    out("[ok] Sensitivity regression checks passed.")
    return True


def _confirm_action(prompt: str, auto_confirm: bool) -> bool:
    if auto_confirm:
        return True
    try:
        resp = input(f"{prompt} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return resp in ("y", "yes")


def _expand_patterns(project_root: Path, patterns: Sequence[str]) -> List[Path]:
    results: List[Path] = []
    for pattern in patterns:
        full_pattern = project_root / pattern
        results.extend(Path(p) for p in glob.glob(str(full_pattern), recursive=True))
    return results


def _resolve_stage_ids(stage_tokens: Sequence[str]) -> List[str]:
    resolved: List[str] = []
    for token in stage_tokens:
        token_lower = token.lower()
        if token_lower in STAGE_REGISTRY:
            resolved.append(token_lower)
        elif token_lower in STAGE_ALIASES:
            resolved.append(STAGE_ALIASES[token_lower])
        else:
            raise ValueError(f"Unknown stage identifier '{token}'.")
    return sorted(set(resolved), key=int)


def _stage_patterns_with_staging(stage: StageDefinition) -> tuple[tuple[str, ...], tuple[str, ...]]:
    direct_patterns = stage.csv_patterns + stage.cache_patterns + stage.extra_patterns
    staging_patterns: List[str] = []
    for csv_pattern in stage.csv_patterns:
        csv_path = Path(csv_pattern)
        staging_patterns.append(str(csv_path.parent / ".staging" / csv_path.name))
    return direct_patterns, tuple(staging_patterns)


def resolve_stage_reset_targets(project_root: Path, stage_tokens: Sequence[str]) -> List[Path]:
    """Resolve reset targets without deleting artefacts shared by unselected stages."""
    resolved = _resolve_stage_ids(stage_tokens)
    if not resolved:
        return []
    selected = set(resolved)
    ownership: Dict[str, set[str]] = {}
    path_lookup: Dict[str, Path] = {}

    for stage_id, stage in STAGE_REGISTRY.items():
        direct_patterns, staging_patterns = _stage_patterns_with_staging(stage)
        for path in _expand_patterns(project_root, direct_patterns + staging_patterns):
            key = str(path.resolve(strict=False))
            ownership.setdefault(key, set()).add(stage_id)
            path_lookup[key] = path

    selected_targets: List[Path] = []
    for stage_id in resolved:
        stage = STAGE_REGISTRY[stage_id]
        direct_patterns, staging_patterns = _stage_patterns_with_staging(stage)
        for path in _expand_patterns(project_root, direct_patterns + staging_patterns):
            key = str(path.resolve(strict=False))
            owners = ownership.get(key, {stage_id})
            if owners - selected:
                continue
            selected_targets.append(path_lookup.get(key, path))

    deduped = {str(path.resolve(strict=False)): path for path in selected_targets}
    return sorted(deduped.values(), key=lambda item: str(item))


def clear_threshold_cache(project_root: Path, ctx: MaintenanceContext, modes: Optional[Sequence[str]] = None, verbose: bool = True) -> int:
    """Remove detector-threshold caches for selected modulation modes."""
    matches = threshold_cache_files(project_root, modes)
    removed = sum(1 for path in matches if ctx.delete_path(path, verbose=verbose))
    if verbose:
        print(f"{_cleared(ctx)} {removed} threshold cache file(s).")
    return removed


def _iter_mode_dirs(project_root: Path, modes: Optional[Sequence[str]] = None) -> List[Path]:
    cache_root = project_root / "results" / "cache"
    if not cache_root.exists():
        return []
    requested = {m.lower() for m in modes} if modes else None
    dirs: List[Path] = []
    for mode_dir in sorted(child for child in cache_root.iterdir() if child.is_dir()):
        if requested and "all" not in requested and mode_dir.name.lower() not in requested:
            continue
        dirs.append(mode_dir)
    return dirs


def _matches_modes(path: Path, modes: Optional[Sequence[str]] = None) -> bool:
    requested = {str(mode).strip().lower() for mode in modes or () if str(mode).strip()}
    if not requested or "all" in requested:
        return True
    candidate = str(path).replace("\\", "/").lower()
    return any(
        token in candidate.split("/") or f"_{token}" in candidate or f"{token}_" in candidate
        for token in requested
    )


def clear_lod_state(project_root: Path, specs: Sequence[str], ctx: MaintenanceContext, verbose: bool = True) -> int:
    """Remove LoD search state selected by mode, distance, or full reset token."""
    if not specs:
        return 0
    normalized = [spec.lower() for spec in specs]
    wipe_all = any(token in ("all", "*") for token in normalized)
    removed = 0
    if wipe_all:
        patterns = [
            "results/cache/*/lod_state/**",
            "results/cache/*/transport_*/**/lod_state/**",
            "results/cache/*/d*um",
            "results/cache/*/transport_*/**/d*um",
            "results/cache/*/lod_search*/**",
            "results/cache/*/transport_*/**/lod_search*/**",
            "results/cache/*/lod_validation*/**",
            "results/cache/*/transport_*/**/lod_validation*/**",
            "results/cache/*/lod_sigma*/**",
            "results/cache/*/transport_*/**/lod_sigma*/**",
        ]
        for path in _expand_patterns(project_root, patterns):
            removed += ctx.delete_path(path, verbose=verbose)
        if verbose:
            print(f"{_cleared(ctx)} LoD state for all modes ({_removed(ctx)} {removed} item(s)).")
        return removed

    targets: List[Tuple[Optional[str], Optional[int], Optional[str]]] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) == 1:
            try:
                targets.append((None, int(float(parts[0])), None))
            except ValueError:
                targets.append((parts[0], None, None))
        else:
            mode = parts[0] or None
            dist = None
            ctrl = None
            try:
                dist = int(float(parts[1]))
            except ValueError:
                pass
            if len(parts) >= 3:
                ctrl = parts[2].lower()
            targets.append((mode, dist, ctrl))

    mode_filters = sorted({mode for mode, _, _ in targets if mode})
    mode_sequence: Optional[Sequence[str]] = mode_filters if mode_filters else None
    for mode_dir in _iter_mode_dirs(project_root, mode_sequence):
        for mode, dist, ctrl in targets:
            if mode and mode_dir.name.lower() != mode.lower():
                continue
            ctrl_candidates = []
            ctrl_token = (ctrl or "").lower()
            if ctrl_token in ("", "both"):
                ctrl_candidates = ["wctrl", "noctrl", "ctrl_unspecified"]
            elif ctrl_token.startswith("w"):
                ctrl_candidates = ["wctrl"]
            elif ctrl_token.startswith("n"):
                ctrl_candidates = ["noctrl"]
            else:
                ctrl_candidates = ["wctrl", "noctrl"]

            lod_state_roots = [path for path in mode_dir.rglob("lod_state") if path.is_dir()]
            for lod_state_root in lod_state_roots:
                for ctrl_seg in ctrl_candidates:
                    state_dir = lod_state_root / ctrl_seg
                    if dist is None:
                        removed += ctx.delete_path(state_dir, verbose=verbose)
                    else:
                        state_file = state_dir / f"d{dist}um_state.json"
                        removed += ctx.delete_path(state_file, verbose=verbose)
                        ctx.cleanup_empty_dirs(state_file.parent, lod_state_root.parent)

            d_tag = f"d{dist}um" if dist is not None else None
            for child in list(mode_dir.rglob("d*um")):
                if not child.is_dir():
                    continue
                if dist is None:
                    removed += ctx.delete_path(child, verbose=verbose)
                elif d_tag and child.name == d_tag:
                    removed += ctx.delete_path(child, verbose=verbose)
    if verbose:
        print(f"{_cleared(ctx)} {removed} LoD cache artefact(s).")
    return removed


def clear_seed_cache(project_root: Path, sweeps: Sequence[str], ctx: MaintenanceContext, modes: Optional[Sequence[str]] = None, verbose: bool = True) -> int:
    """Remove per-seed sweep caches within the requested mode scope."""
    if not sweeps:
        return 0
    normalized = [token.lower() for token in sweeps]
    remove_all = any(token in ("all", "*") for token in normalized)
    removed = 0
    if remove_all:
        for mode_dir in _iter_mode_dirs(project_root, modes):
            removed += ctx.delete_path(mode_dir, verbose=verbose)
        if verbose:
            print(f"{_cleared(ctx)} all per-mode seed caches ({_removed(ctx)} {removed} directories/files).")
        return removed

    for mode_dir in _iter_mode_dirs(project_root, modes):
        for sweep in normalized:
            pattern = f"**/{sweep}_*"
            for target in mode_dir.glob(pattern):
                if target.is_dir():
                    removed += ctx.delete_path(target, verbose=verbose)
    if verbose:
        print(f"{_cleared(ctx)} seed cache entries matching sweeps {', '.join(sweeps)} ({_removed(ctx)} {removed}).")
    return removed


def _cleared(ctx: "MaintenanceContext") -> str:
    """First words of a summary line: nothing is cleared under a dry run."""
    return "Would clear" if ctx.dry_run else "Cleared"


def _removed(ctx: "MaintenanceContext") -> str:
    return "would remove" if ctx.dry_run else "removed"


def _remove_csv_rows(
    csv_path: Path,
    column_candidates: Sequence[str],
    values: Sequence[float],
    verbose: bool = True,
    *,
    ctx: Optional[MaintenanceContext] = None,
) -> int:
    """Remove the rows whose value is in ``values``; under a dry run only count them."""
    if not csv_path.exists():
        return 0
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            fieldnames = reader.fieldnames or []
    except Exception:  # pragma: no cover - CSV may be malformed
        return 0
    if not rows:
        return 0
    column = None
    for candidate in column_candidates:
        if candidate in rows[0]:
            column = candidate
            break
    if column is None:
        return 0
    targets = {float(value) for value in values}
    filtered: List[Dict[str, str]] = []
    for row in rows:
        try:
            val = float(row.get(column, "nan"))
        except ValueError:
            filtered.append(row)
            continue
        if val in targets:
            continue
        filtered.append(row)
    if len(filtered) == len(rows):
        return 0
    if ctx is not None and ctx.dry_run:
        display = csv_path
        try:
            display = csv_path.relative_to(ctx.project_root)
        except ValueError:
            pass
        if verbose:
            print(f"  [dry-run] would remove {len(rows) - len(filtered)} row(s) from {display}")
        return len(rows) - len(filtered)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered)
    if verbose:
        print(f"  updated {csv_path} (removed {len(rows) - len(filtered)} row(s))")
    return len(rows) - len(filtered)


def clear_distance(project_root: Path, distances: Sequence[float], ctx: MaintenanceContext, modes: Optional[Sequence[str]] = None, verbose: bool = True) -> int:
    """Remove cached and tabular rows for selected receiver distances."""
    if not distances:
        return 0
    removed = 0
    int_distances = [int(float(d)) for d in distances]
    cache_root = project_root / "results" / "cache"
    for mode_dir in _iter_mode_dirs(project_root, modes):
        for dist in int_distances:
            d_tag = f"d{dist}um"
            for target in list(mode_dir.rglob(d_tag)):
                if target.is_dir():
                    removed += ctx.delete_path(target, verbose=verbose)
            for lod_state_dir in list(mode_dir.rglob("lod_state")):
                if not lod_state_dir.is_dir():
                    continue
                for ctrl in ("wctrl", "noctrl", "ctrl_unspecified"):
                    state_file = lod_state_dir / ctrl / f"{d_tag}_state.json"
                    removed += ctx.delete_path(state_file, verbose=verbose)
                    ctx.cleanup_empty_dirs(state_file.parent, lod_state_dir.parent)
    if cache_root.exists():
        ctx.cleanup_empty_dirs(cache_root, cache_root)

    data_root = project_root / "results" / "data"
    for csv_path in sorted(data_root.glob("lod_vs_distance_*.csv")):
        if not _matches_modes(csv_path, modes):
            continue
        removed += _remove_csv_rows(csv_path, ("distance_um",), int_distances, verbose=verbose, ctx=ctx)
    requested = {str(mode).strip().lower() for mode in modes or () if str(mode).strip()}
    if not requested or "all" in requested or "hybrid" in requested:
        hds_csv = data_root / "hybrid_hds_grid.csv"
        removed += _remove_csv_rows(hds_csv, ("distance_um",), int_distances, verbose=verbose, ctx=ctx)
    if verbose:
        print(f"Processed LoD cleanup for distances {', '.join(str(d) for d in int_distances)}.")
    return removed


def clear_nm(project_root: Path, nm_values: Sequence[float], ctx: MaintenanceContext, modes: Optional[Sequence[str]] = None, verbose: bool = True) -> int:
    """Remove cached and tabular rows for selected molecule counts."""
    if not nm_values:
        return 0
    ints = [int(float(v)) for v in nm_values]
    removed = 0
    for mode_dir in _iter_mode_dirs(project_root, modes):
        for sweep_dir in list(mode_dir.rglob("ser_vs_nm_*")):
            if not sweep_dir.is_dir():
                continue
            for nm_val in ints:
                key = f"{float(nm_val):.10g}"
                target = sweep_dir / key
                removed += ctx.delete_path(target, verbose=verbose)
            ctx.cleanup_empty_dirs(sweep_dir, mode_dir)
    data_root = project_root / "results" / "data"
    for csv_path in sorted(data_root.glob("ser_vs_nm*.csv")):
        if not _matches_modes(csv_path, modes):
            continue
        removed += _remove_csv_rows(
            csv_path,
            ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol", "Nm_per_symbol", "Nm"),
            ints,
            verbose=verbose,
            ctx=ctx,
        )
    if verbose:
        print(f"Processed SER cleanup for Nm values {', '.join(str(v) for v in ints)}.")
    return removed


def reset_stage(project_root: Path, stage_tokens: Sequence[str], ctx: MaintenanceContext, verbose: bool = True) -> int:
    """Delete artefacts owned exclusively by the selected analysis stages."""
    if not stage_tokens:
        return 0
    resolved = _resolve_stage_ids(stage_tokens)
    removed = 0
    target_map = {
        stage_id: []
        for stage_id in resolved
    }
    all_targets = resolve_stage_reset_targets(project_root, stage_tokens)
    for path in all_targets:
        for stage_id in resolved:
            stage = STAGE_REGISTRY[stage_id]
            direct_patterns, staging_patterns = _stage_patterns_with_staging(stage)
            if path in _expand_patterns(project_root, direct_patterns + staging_patterns):
                target_map[stage_id].append(path)
    for stage_id in resolved:
        stage = STAGE_REGISTRY[stage_id]
        if verbose:
            print(f"Resetting stage {stage.id} - {stage.name}")
            if not target_map.get(stage_id):
                print("  nothing to remove")
        for path in target_map.get(stage_id, []):
            removed += ctx.delete_path(path, verbose=verbose)
    return removed


def nuke_results(project_root: Path, ctx: MaintenanceContext, verbose: bool = True) -> None:
    """Remove result contents while preserving the stable results root."""
    results_root = project_root / "results"
    if not results_root.exists():
        if verbose:
            print("results/ directory does not exist - nothing to remove.")
        ctx.record("results/ directory missing; nothing to remove")
        return
    if ctx.log_path is not None and not ctx.dry_run:
        try:
            log_inside_results = ctx.log_path.resolve(strict=False).relative_to(results_root.resolve())
            _ = log_inside_results
        except ValueError:
            log_inside_results = None
        if log_inside_results is not None:
            if verbose:
                print("Closing maintenance log before wiping results/.")
            ctx.close()
            ctx.log_path = None
    for child in list(results_root.iterdir()):
        ctx.delete_path(child, verbose=verbose)
    if ctx.dry_run:
        if verbose:
            print("Dry run: nothing was removed from results/.")
        ctx.record("dry-run -> clear entire results/ tree")
        return
    results_root.mkdir(parents=True, exist_ok=True)
    if verbose:
        print("Cleared entire results/ tree.")
    ctx.record("cleared entire results/ tree")


def execute_maintenance_flags(args, project_root: Path, out: TreePrinter = print) -> bool:
    """Interpret maintenance-related argparse flags."""
    list_categories = getattr(args, "list_maintenance", None)
    auto_confirm = bool(getattr(args, "yes", False))
    actions_requested = any([
        getattr(args, "nuke_results", False),
        bool(list_categories),
        bool(getattr(args, "list_stages", False)),
        getattr(args, "clear_threshold_cache", None) is not None,
        getattr(args, "clear_lod_state", None) is not None,
        getattr(args, "clear_seed_cache", None) is not None,
        getattr(args, "clear_distance", None) is not None,
        getattr(args, "clear_nm", None) is not None,
        bool(getattr(args, "reset_stage", None)),
    ])

    if not actions_requested:
        return False

    dry_run = bool(getattr(args, "maintenance_dry_run", False))
    log_override = getattr(args, "maintenance_log", None)
    log_path: Optional[Path]
    if isinstance(log_override, str):
        if log_override.strip().lower() in {"none", "-"}:
            log_path = None
        else:
            log_path = Path(log_override)
    else:
        log_path = log_override
    if log_path is None and not dry_run:
        log_path = project_root / "results" / "logs" / "maintenance.log"
    elif log_path is not None and not log_path.is_absolute():
        log_path = project_root / log_path

    ctx = MaintenanceContext(project_root=project_root, dry_run=dry_run, log_path=log_path)
    if dry_run:
        if log_path is not None:
            print(f"[dry-run] maintenance log not written: {log_path}")
        ctx.record("maintenance dry-run session started")
    else:
        ctx.record("maintenance session started")

    performed = False

    if getattr(args, "nuke_results", False):
        if dry_run or _confirm_action("This will delete the entire results/ directory. Continue?", auto_confirm):
            nuke_results(project_root, ctx, verbose=True)
            performed = True
        else:
            print("Skipped nuke_results (confirmation declined).")

    if list_categories:
        list_resources(project_root, list_categories, ctx=ctx, out=out)
        performed = True

    if getattr(args, "list_stages", False):
        list_stage_catalog(out=out)
        ctx.record("listed stage catalogue")
        performed = True

    thresh_modes = getattr(args, "clear_threshold_cache", None)
    if thresh_modes is not None:
        modes = thresh_modes if thresh_modes else None
        clear_threshold_cache(project_root, ctx, modes=modes, verbose=True)
        performed = True

    lod_specs = getattr(args, "clear_lod_state", None)
    if lod_specs is not None:
        spec_list = lod_specs or ["all"]
        clear_lod_state(project_root, spec_list, ctx, verbose=True)
        performed = True

    seed_specs = getattr(args, "clear_seed_cache", None)
    if seed_specs is not None:
        sweep_list = seed_specs or ["all"]
        clear_seed_cache(project_root, sweep_list, ctx, verbose=True)
        performed = True

    distances = getattr(args, "clear_distance", None)
    if distances is not None:
        clear_distance(project_root, distances, ctx, verbose=True)
        performed = True

    nm_values = getattr(args, "clear_nm", None)
    if nm_values is not None:
        clear_nm(project_root, nm_values, ctx, verbose=True)
        performed = True

    stage_tokens = getattr(args, "reset_stage", None)
    if stage_tokens:
        # A dry run removes nothing, so it lists the targets without asking.
        if dry_run or _confirm_action("Resetting stage(s) will delete matching results/cache. Continue?", auto_confirm):
            reset_stage(project_root, stage_tokens, ctx, verbose=True)
            performed = True
        else:
            print("Skipped reset_stage (confirmation declined).")

    if performed:
        ctx.record("maintenance actions completed")
    else:
        ctx.record("no maintenance action executed")

    ctx.close()
    return performed

