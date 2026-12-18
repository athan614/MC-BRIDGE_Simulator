"""Stage 9 suite: symbol-period sweeps, merging, and SNR panels.

The suite schedules independent mode/CTRL jobs, archives their branch outputs,
and merges only compatible metadata. Panel generation occurs after the merged
CSV is durable, so a resumed run cannot plot a partially written sweep.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import pandas as pd

from src.correlation_modes import CORRELATION_MODE_CHOICES, correlation_mode_arg, normalize_correlation_mode
from analysis.services import selection, stage_results
from analysis.stages.base import pipeline_stage
from analysis.stages.pipeline_runtime import PipelineStageContext
from analysis.stages.shared import join_cli_tokens, split_cli_tokens, stage_extra_args, validate_stage_extra_tokens

STAGE09_NM = 20000
TS_MULTIPLIERS = ["1x", "2x", "5x", "10x", "20x"]
DEFAULT_TS_GRID = ",".join(TS_MULTIPLIERS)


def _tokens_include_option(tokens: Sequence[str], option: str) -> bool:
    prefix = f"{option}="
    return any(str(token) == option or str(token).startswith(prefix) for token in tokens)


def _positive_integer_arg(value: str) -> int:
    text = str(value).strip().replace("_", "")
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if not number.is_finite() or number != number.to_integral_value() or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(number)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 9 master-pipeline passthroughs. "
            "The suite runner owns mode selection, CTRL ablation, distance selection, ISI branch selection, "
            "progress, logging policy, and output naming while exposing Stage 9 Ts-grid and anchor-Nm controls."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--anchor-nm-policy",
        choices=["fixed", "auto", "cli", "lod_isi_off", "calibrate", "config"],
        default=None,
        help="Optional Stage 9 child anchor-Nm policy override. When omitted, the child sweep default is preserved.",
    )
    parser.add_argument(
        "--fixed-nm",
        type=_positive_integer_arg,
        default=None,
        help=f"Fixed Nm_per_symbol used when the Stage 9 anchor policy is fixed/cli (default {STAGE09_NM:g}).",
    )
    parser.add_argument(
        "--ts-grid",
        type=str,
        default=None,
        help="Optional comma-separated Ts multipliers override. When omitted, the child sweep default grid is preserved.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=6,
        help="Per-point seed count for each Stage 9 child sweep.",
    )
    parser.add_argument(
        "--target-ser",
        type=float,
        default=0.01,
        help="Target SER used when Stage 9 calibrates an anchor Nm.",
    )
    parser.add_argument(
        "--anchor-seeds",
        type=int,
        default=0,
        help="Seed count for any Stage 9 anchor-Nm calibration step (0 = auto).",
    )
    parser.add_argument(
        "--anchor-seq-len",
        type=int,
        default=None,
        help="Optional sequence_length override for Stage 9 anchor calibration only.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Optional sequence_length override for Stage 9 evaluation runs.",
    )
    parser.add_argument(
        "--detector-mode",
        choices=["raw", "zscore", "whitened"],
        default=None,
        help="Detector mode override for Stage 9 child sweeps.",
    )
    parser.add_argument(
        "--correlation-mode",
        type=correlation_mode_arg,
        choices=CORRELATION_MODE_CHOICES,
        default="legacy",
        help=(
            "Correlation policy for Stage 9 Ts-sweep children. fixed-rho/legacy is the fixed-config "
            "baseline; calibration-rho/measured is an explicit robustness mode that records "
            "raw measured rho values and uses calibration-applied/fallback rho values at runtime."
        ),
    )
    return parser


def _append_child_logging_flags(cmd: list[str], args: argparse.Namespace) -> None:
    if getattr(args, "no_log", False):
        cmd.append("--no-log")
        return
    logdir = getattr(args, "logdir", None)
    if logdir:
        cmd.extend(["--logdir", str(logdir)])
    if getattr(args, "fsync_logs", False):
        cmd.append("--fsync-logs")


def _build_stage09_suite_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--anchor-nm-policy", choices=["fixed", "auto", "cli", "lod_isi_off", "calibrate", "config"], default=None)
    parser.add_argument("--fixed-nm", "--nm", dest="fixed_nm", type=_positive_integer_arg, default=None)
    parser.add_argument("--ts-grid", type=str, default=None)
    parser.add_argument(
        "--correlation-mode",
        type=correlation_mode_arg,
        choices=CORRELATION_MODE_CHOICES,
        default=None,
        help=(
            "Stage 9 correlation policy override. fixed-rho/legacy is the fixed-config baseline; "
            "calibration-rho/measured is an explicit robustness mode."
        ),
    )
    parser.add_argument("--mode", default=None)
    ctrl_group = parser.add_mutually_exclusive_group()
    ctrl_group.add_argument("--with-ctrl", dest="use_ctrl", action="store_true")
    ctrl_group.add_argument("--no-ctrl", dest="use_ctrl", action="store_false")
    parser.set_defaults(use_ctrl=None)
    parser.add_argument("--distance-um", type=float, default=None)
    parser.add_argument("--progress", default=None)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--suffix", default=None)
    parser.add_argument("--enable-isi", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--logdir", default=None)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--fsync-logs", action="store_true")
    return parser


def _stage09_suite_settings(args: argparse.Namespace) -> Dict[str, Any]:
    cached = getattr(args, "_stage09_suite_settings", None)
    if isinstance(cached, dict):
        return cached

    raw = str(getattr(args, "stage9_extra_args", "") or "").strip()
    raw_tokens = split_cli_tokens(raw) if raw else []
    owned_args, passthrough = _build_stage09_suite_args_parser().parse_known_args(raw_tokens)
    passthrough_args = validate_stage_extra_tokens(passthrough, 9) if passthrough else []
    top_level_corr = (
        normalize_correlation_mode(getattr(args, "correlation_mode", None))
        if getattr(args, "correlation_mode", None)
        else ""
    )
    owned_corr = normalize_correlation_mode(owned_args.correlation_mode or "legacy")
    owned_corr_explicit = _tokens_include_option(raw_tokens, "--correlation-mode")
    if top_level_corr and top_level_corr != "legacy":
        correlation_mode = top_level_corr
    elif owned_corr_explicit:
        correlation_mode = owned_corr
    elif top_level_corr:
        correlation_mode = top_level_corr
    else:
        correlation_mode = owned_corr
    explicit_fixed_nm = (
        getattr(args, "fixed_nm", None) is not None
        or owned_args.fixed_nm is not None
    )
    anchor_nm_policy = getattr(args, "anchor_nm_policy", None)
    if anchor_nm_policy is None:
        anchor_nm_policy = owned_args.anchor_nm_policy
    if anchor_nm_policy is None and explicit_fixed_nm:
        anchor_nm_policy = "fixed"
    settings: Dict[str, Any] = {
        "anchor_nm_policy": (
            str(anchor_nm_policy).strip().lower()
            if anchor_nm_policy is not None and str(anchor_nm_policy).strip()
            else None
        ),
        "correlation_mode": correlation_mode,
        "fixed_nm": float(
            getattr(args, "fixed_nm", None)
            if getattr(args, "fixed_nm", None) is not None
            else owned_args.fixed_nm
            if owned_args.fixed_nm is not None
            else float(STAGE09_NM)
        ),
        "passthrough_args": list(passthrough_args),
        "ts_grid_spec": str(getattr(args, "ts_grid", None) or owned_args.ts_grid or DEFAULT_TS_GRID),
    }
    setattr(args, "_stage09_suite_settings", settings)
    return settings


def _stage09_passthrough_args(args: argparse.Namespace) -> List[str]:
    return list(_stage09_suite_settings(args)["passthrough_args"])


def _stage09_correlation_mode(args: argparse.Namespace) -> str:
    return str(_stage09_suite_settings(args).get("correlation_mode", "legacy") or "legacy")


def _stage09_ts_multipliers(args: argparse.Namespace) -> List[str]:
    settings = _stage09_suite_settings(args)
    cached = settings.get("ts_grid_tokens")
    if isinstance(cached, list) and cached:
        return list(cached)

    spec = str(settings.get("ts_grid_spec", DEFAULT_TS_GRID) or DEFAULT_TS_GRID)
    multipliers: List[str] = []
    seen: set[str] = set()
    invalid_tokens: List[str] = []
    for token in spec.split(","):
        raw = token.strip()
        if not raw:
            continue
        clean = raw.lower()
        if clean.endswith("x"):
            clean = clean[:-1]
        try:
            value = float(clean)
        except ValueError:
            invalid_tokens.append(raw)
            continue
        if not math.isfinite(value) or value <= 0:
            invalid_tokens.append(raw)
            continue
        normalized = f"{value:g}x"
        if normalized in seen:
            continue
        seen.add(normalized)
        multipliers.append(normalized)
    if invalid_tokens:
        invalid_display = ", ".join(dict.fromkeys(invalid_tokens))
        raise ValueError(f"Stage 9 ts-grid contains invalid multiplier(s): {invalid_display}")
    if not multipliers:
        raise ValueError("Stage 9 ts-grid must include at least one positive multiplier.")
    settings["ts_grid_tokens"] = multipliers
    settings["ts_grid_spec"] = ",".join(settings["ts_grid_tokens"])
    return list(settings["ts_grid_tokens"])


def _append_stage09_anchor_nm_args(cmd: list[str], args: argparse.Namespace) -> None:
    settings = _stage09_suite_settings(args)
    policy_value = settings.get("anchor_nm_policy")
    if policy_value is None or not str(policy_value).strip():
        return
    policy = str(policy_value).lower()
    child_policy = "cli" if policy in {"fixed", "cli"} else policy
    cmd.extend(["--anchor-nm-policy", child_policy])
    if child_policy != "cli":
        return
    fixed_nm = settings.get("fixed_nm", float(STAGE09_NM))
    if fixed_nm is None or float(fixed_nm) <= 0:
        raise ValueError("Stage 9 fixed anchor policy requires --fixed-nm > 0.")
    cmd.extend(["--nm", selection.format_cli_number(float(fixed_nm))])


def _ctrl_states(context: PipelineStageContext) -> List[bool]:
    return [True, False] if context.args.ablation == "both" else [context.args.ablation == "on"]


def _ctrl_states_for_mode(context: PipelineStageContext, mode: str) -> List[bool]:
    if str(mode).upper() == "MOSK":
        return [False]
    return _ctrl_states(context)


def _build_ts_jobs(
    context: PipelineStageContext,
    backend: Any,
    stage09_parts_dir: Path,
) -> tuple[List[List[str]], List[Dict[str, Any]]]:
    ctrl_states = _ctrl_states(context)
    ts_multipliers = _stage09_ts_multipliers(context.args)
    ts_jobs: List[List[str]] = []
    group_specs: List[Dict[str, Any]] = []
    group_index: Dict[tuple, Dict[str, Any]] = {}

    for mode in context.mode_list:
        ctrl_states = _ctrl_states_for_mode(context, mode)
        resolved_distances = selection.resolve_ts_distances(mode, context.args.distances)
        distances: List[Optional[float]] = list(resolved_distances) if resolved_distances else [None]
        for use_ctrl in ctrl_states:
            for dist in distances:
                suffix_parts: List[str] = []
                if dist is not None and (len(distances) > 1 or (context.args.distances or [])):
                    suffix_parts.append(selection.format_distance_suffix(float(dist)))
                if len(ctrl_states) > 1:
                    suffix_parts.append("ctrl" if use_ctrl else "noctrl")
                base_suffix = f"_{'_'.join(suffix_parts)}" if suffix_parts else ""

                for enable_isi in context.isi_states:
                    cmd = [sys.executable, "-u", "analysis/sweep_snr_vs_ts.py", "--mode", mode]
                    cmd.extend(["--correlation-mode", _stage09_correlation_mode(context.args)])
                    if context.args.resume and not context.args.reset:
                        cmd.append("--resume")
                    cmd.extend(["--progress", context.args.progress])
                    cmd.append("--with-ctrl" if use_ctrl else "--no-ctrl")
                    if dist is not None:
                        cmd.extend(["--distance-um", selection.format_cli_number(float(dist))])
                    if enable_isi:
                        cmd.append("--enable-isi")
                    _append_stage09_anchor_nm_args(cmd, context.args)
                    _append_child_logging_flags(cmd, context.args)
                    cmd.extend(_stage09_passthrough_args(context.args))

                    suffix = base_suffix
                    if context.use_isi_suffix:
                        suffix = f"{base_suffix}_{'isi_on' if enable_isi else 'isi_off'}"

                    group_key = (mode, use_ctrl, dist, enable_isi, suffix)
                    group = group_index.get(group_key)
                    if group is None:
                        group = {
                            "mode": mode,
                            "use_ctrl": use_ctrl,
                            "dist": dist,
                            "enable_isi": enable_isi,
                            "base_suffix": suffix,
                            "ts_suffixes": [],
                        }
                        group_index[group_key] = group
                        group_specs.append(group)

                    for multiplier in ts_multipliers:
                        ts_suffix = f"{suffix}_ts{multiplier}" if suffix else f"_ts{multiplier}"
                        group["ts_suffixes"].append(ts_suffix)
                        ts_cmd = list(cmd)
                        ts_cmd.extend(
                            [
                                "--ts-grid",
                                multiplier,
                                "--suffix",
                                ts_suffix,
                                "--output-dir",
                                str(stage09_parts_dir),
                            ]
                        )
                        ts_jobs.append(ts_cmd)

    return ts_jobs, group_specs


def _job_option(cmd: Sequence[str], option: str) -> Optional[str]:
    if option in cmd:
        index = list(cmd).index(option)
        if index + 1 < len(cmd):
            return str(cmd[index + 1])
    return None


def _job_stored_anchor(cmd: Sequence[str]) -> bool:
    """True when the job's part table records an anchor that the calibration stored."""
    output_dir = _job_option(cmd, "--output-dir")
    mode = _job_option(cmd, "--mode")
    if output_dir is None or mode is None:
        return False
    part_csv = Path(output_dir) / f"snr_vs_ts_{mode.lower()}{_job_option(cmd, '--suffix') or ''}.csv"
    try:
        sources = stage_results.read_current_transport_csv(part_csv)["anchor_nm_source"]
    except Exception:
        return False
    return not sources.empty and set(sources.astype(str)) <= {"calibrated", "cache"}


def _run_ts_jobs(context: PipelineStageContext, jobs: List[List[str]]) -> None:
    multipliers = _stage09_ts_multipliers(context.args)
    if _stage09_suite_settings(context.args).get("anchor_nm_policy") == "calibrate" and len(multipliers) > 1:
        # Every child of a branch runs the same anchor LoD search with the same cache files.
        # The first multiplier of each branch runs the search alone; the others then load the
        # stored anchor. When no anchor was stored, they run one at a time.
        leaders = [cmd for cmd in jobs if _job_option(cmd, "--ts-grid") == multipliers[0]]
        followers = [cmd for cmd in jobs if _job_option(cmd, "--ts-grid") != multipliers[0]]
        _run_ts_job_batch(context, leaders)
        if all(_job_stored_anchor(cmd) for cmd in leaders):
            _run_ts_job_batch(context, followers)
        else:
            for cmd in followers:
                context.run_command("snr_ts", cmd)
        return
    _run_ts_job_batch(context, jobs)


def _run_ts_job_batch(context: PipelineStageContext, jobs: List[List[str]]) -> None:
    ts_parallel = int(getattr(context.args, "ts_parallel", 1) or 1)
    if ts_parallel <= 1 and context.args.isi_ablation == "both" and context.args.isi_parallel:
        ts_parallel = 2

    if ts_parallel > 1 and len(jobs) > 1:
        max_workers = min(ts_parallel, len(jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(context.run_tracked, cmd): cmd for cmd in jobs}
            for future in as_completed(futures):
                rc = future.result()
                context.handle_rc("snr_ts", rc, cancel_message="Master pipeline stopped by user")
    else:
        for cmd in jobs:
            context.run_command("snr_ts", cmd)


def _find_stage09_csv(search_dirs: List[Path], mode_name: str, suffix: str) -> Optional[Path]:
    for root in search_dirs:
        candidate = root / f"snr_vs_ts_{mode_name.lower()}{suffix}.csv"
        if candidate.exists():
            return candidate
    return None


def _archive_stage09_csv(path: Path, parts_dir: Path) -> None:
    if path.parent == parts_dir:
        return
    parts_dir.mkdir(parents=True, exist_ok=True)
    destination = parts_dir / path.name
    if destination.exists():
        destination = parts_dir / f"{path.stem}_{int(time.time())}{path.suffix}"
    try:
        path.replace(destination)
    except Exception:
        return


def _merge_stage09_outputs(
    context: PipelineStageContext,
    backend: Any,
    group_specs: List[Dict[str, Any]],
    stage09_parts_dir: Path,
) -> Dict[tuple, Set[Path]]:
    data_dir = context.results_dir / "data"
    legacy_stage10_parts_dir = context.results_dir / "data" / "stage10_parts"
    search_dirs = [stage09_parts_dir, legacy_stage10_parts_dir, data_dir, context.results_dir]
    combined_index: Dict[tuple, Set[Path]] = {}
    corr_mode = _stage09_correlation_mode(context.args)

    for group in group_specs:
        mode = group["mode"]
        base_suffix = str(group.get("base_suffix", ""))
        ts_suffixes = list(dict.fromkeys(group.get("ts_suffixes", [])))
        frames: List[pd.DataFrame] = []
        for ts_suffix in ts_suffixes:
            csv_path = _find_stage09_csv(search_dirs, mode, ts_suffix)
            if csv_path is None:
                continue
            try:
                raw_frame = stage_results.read_current_transport_csv(csv_path)
            except Exception:
                continue
            frame = stage_results.filter_dataframe_by_correlation_mode(raw_frame, corr_mode)
            if frame.empty:
                continue
            frames.append(frame)
            for legacy_root in (data_dir, context.results_dir):
                legacy_path = legacy_root / f"snr_vs_ts_{mode.lower()}{ts_suffix}.csv"
                if legacy_path.exists() and legacy_path != csv_path:
                    _archive_stage09_csv(legacy_path, stage09_parts_dir)
            _archive_stage09_csv(csv_path, stage09_parts_dir)

        if not frames:
            print(
                f"WARNING: Stage 9: no {mode} row for this branch; "
                f"snr_vs_ts_{mode.lower()}{base_suffix}.csv not written.",
                flush=True,
            )
            continue

        merged = pd.concat(frames, ignore_index=True)
        if "Ts_multiplier" in merged.columns:
            subset_cols = ["Ts_multiplier"]
            if "correlation_mode" in merged.columns:
                subset_cols.append("correlation_mode")
            merged = merged.drop_duplicates(subset=subset_cols, keep="last")
            merged = merged.sort_values(by=subset_cols, ignore_index=True)
        elif "symbol_period_s" in merged.columns:
            subset_cols = ["symbol_period_s"]
            if "correlation_mode" in merged.columns:
                subset_cols.append("correlation_mode")
            merged = merged.drop_duplicates(subset=subset_cols, keep="last")
            merged = merged.sort_values(by=subset_cols, ignore_index=True)

        data_dir.mkdir(parents=True, exist_ok=True)
        out_csv = data_dir / f"snr_vs_ts_{mode.lower()}{base_suffix}.csv"
        stage_results.atomic_write_csv(out_csv, merged, stage_ids=(9,))
        combined_index.setdefault((mode, group.get("dist")), set()).add(out_csv)

        plot_cmd = [sys.executable, "-u", "analysis/sweep_snr_vs_ts.py", "--mode", mode]
        plot_cmd.extend(["--correlation-mode", corr_mode])
        plot_cmd.extend(["--progress", "none"])
        _append_stage09_anchor_nm_args(plot_cmd, context.args)
        plot_cmd.extend(["--ts-grid", ",".join(_stage09_ts_multipliers(context.args))])
        plot_cmd.append("--with-ctrl" if group["use_ctrl"] else "--no-ctrl")
        if group["dist"] is not None:
            plot_cmd.extend(["--distance-um", selection.format_cli_number(float(group["dist"]))])
        if group["enable_isi"]:
            plot_cmd.append("--enable-isi")
        if base_suffix:
            plot_cmd.extend(["--suffix", base_suffix])
        _append_child_logging_flags(plot_cmd, context.args)
        plot_cmd.extend(_stage09_passthrough_args(context.args))
        context.run_command("snr_ts", plot_cmd)

    for (mode, dist), paths in combined_index.items():
        frames = []
        for path in sorted(paths):
            try:
                frame = stage_results.read_current_transport_csv(path)
                if not frame.empty:
                    frames.append(frame)
            except Exception:
                continue
        if not frames:
            continue
        merged = pd.concat(frames, ignore_index=True)
        dedupe_cols = [
            col
            for col in ("Ts_multiplier", "enable_isi", "use_ctrl", "distance_um", "correlation_mode")
            if col in merged.columns
        ]
        if dedupe_cols:
            merged = merged.drop_duplicates(subset=dedupe_cols, keep="last")
        sort_cols = [
            col
            for col in ("correlation_mode", "enable_isi", "use_ctrl", "Ts_multiplier", "symbol_period_s")
            if col in merged.columns
        ]
        if sort_cols:
            merged = merged.sort_values(by=sort_cols, ignore_index=True)
        dist_suffix = f"_{selection.format_distance_suffix(float(dist))}" if dist is not None else ""
        all_csv = data_dir / f"snr_vs_ts_{mode.lower()}{dist_suffix}_all.csv"
        stage_results.atomic_write_csv(all_csv, merged, stage_ids=(9,))

    return combined_index


def _run_panel_command(
    context: PipelineStageContext,
    label: str,
    ts_suffix: str,
    panel_summary_paths: List[Path],
) -> None:
    # The step runs only when its tables may have changed, so existing figures are rebuilt.
    panel_cmd = [sys.executable, "-u", "analysis/plots/plot_snr_panels.py", "--force"]
    summary_output: Optional[Path] = None
    if context.mode_list:
        if set(context.mode_list) == {"MoSK", "CSK", "Hybrid"} and len(context.mode_list) == 3:
            panel_cmd.extend(["--modes", "all"])
        else:
            panel_cmd.extend(["--modes", *context.mode_list])
    if ts_suffix:
        panel_cmd.extend(["--ts-suffix", ts_suffix])
    if label:
        fig_dir = context.results_dir / "figures"
        data_dir = context.results_dir / "data"
        summary_output = data_dir / f"snr_panels_summary_{label}.csv"
        panel_cmd.extend(
            [
                "--output-prefix",
                f"fig_snr_panels_{label}",
                "--combined-output",
                str(fig_dir / f"fig_snr_panels_{label}.png"),
                "--summary-output",
                str(summary_output),
            ]
        )
    context.run_command("snr_panels", panel_cmd)
    if summary_output is not None:
        if summary_output.exists():
            panel_summary_paths.append(summary_output)
        else:
            data_dir = context.results_dir / "data"
            panel_summary_paths.extend(data_dir.glob(f"snr_panels_summary_{label}_*.csv"))


def _merge_panel_summaries(context: PipelineStageContext, panel_summary_paths: List[Path]) -> None:
    if not panel_summary_paths:
        return

    data_dir = context.results_dir / "data"
    grouped: Dict[tuple, List[Path]] = {}
    for path in panel_summary_paths:
        label = path.stem
        if label.startswith("snr_panels_summary_"):
            label = label[len("snr_panels_summary_") :]
        dist_token = ""
        mode_tokens = []
        for part in label.split("_"):
            numeric_token = part[1:-2].replace("p", ".", 1) if part.startswith("d") and part.endswith("um") else ""
            if part.startswith("d") and part.endswith("um") and numeric_token.replace(".", "", 1).isdigit():
                dist_token = part
            if part in {"mosk", "csk", "hybrid", "all"}:
                mode_tokens.append(part)
        mode_token = "_".join(mode_tokens) if mode_tokens else "all"
        grouped.setdefault((dist_token, mode_token), []).append(path)

    for (dist_token, mode_token), paths in grouped.items():
        frames = []
        for path in sorted(set(paths)):
            try:
                frame = stage_results.read_current_transport_csv(path)
                if not frame.empty:
                    frames.append(frame)
            except Exception:
                continue
        if not frames:
            continue
        merged = pd.concat(frames, ignore_index=True)
        dedupe_cols = [
            col
            for col in ("correlation_mode", "Ts_multiplier", "enable_isi", "use_ctrl", "distance_um")
            if col in merged.columns
        ]
        if dedupe_cols:
            merged = merged.drop_duplicates(subset=dedupe_cols, keep="last")
        else:
            merged = merged.drop_duplicates(keep="last")
        sort_cols = [
            col
            for col in ("correlation_mode", "enable_isi", "use_ctrl", "Ts_multiplier", "symbol_period_s")
            if col in merged.columns
        ]
        if sort_cols:
            merged = merged.sort_values(by=sort_cols, ignore_index=True)
        dist_suffix = f"_{dist_token}" if dist_token else ""
        out_csv = data_dir / f"snr_panels_summary{dist_suffix}_{mode_token}_all.csv"
        stage_results.atomic_write_csv(out_csv, merged, stage_ids=(9,))


def _build_stage09_cli_bridge_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--anchor-nm-policy", choices=["fixed", "auto", "cli", "lod_isi_off", "calibrate", "config"])
    parser.add_argument("--fixed-nm", "--nm", dest="fixed_nm", type=_positive_integer_arg)
    parser.add_argument("--ts-grid", type=str)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--target-ser", type=float)
    parser.add_argument("--anchor-seeds", type=int)
    parser.add_argument("--anchor-seq-len", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--detector-mode", choices=["raw", "zscore", "whitened"])
    return parser


def _merge_stage09_extra_args(argv: List[str], extra_tokens: List[str]) -> List[str]:
    if not extra_tokens:
        return argv

    merged: List[str] = []
    existing_extra_tokens: List[str] = []
    skip_next = False
    for idx, token in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if token == "--stage9-extra-args":
            if idx + 1 < len(argv):
                existing_extra_tokens.extend(split_cli_tokens(str(argv[idx + 1])))
            skip_next = True
            continue
        if token.startswith("--stage9-extra-args="):
            existing_extra_tokens.extend(split_cli_tokens(token.split("=", 1)[1]))
            continue
        merged.append(token)

    merged.extend(["--stage9-extra-args", join_cli_tokens([*existing_extra_tokens, *extra_tokens])])
    return merged


def _bridge_stage09_cli_args(argv: Sequence[str] | None) -> List[str]:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    bridge_args, remaining = _build_stage09_cli_bridge_parser().parse_known_args(argv_list)
    provided = vars(bridge_args)
    extra_tokens: List[str] = []
    if "anchor_nm_policy" in provided:
        extra_tokens.extend(["--anchor-nm-policy", str(provided["anchor_nm_policy"])])
    if "fixed_nm" in provided:
        extra_tokens.extend(["--fixed-nm", selection.format_cli_number(float(provided["fixed_nm"]))])
    if "ts_grid" in provided:
        extra_tokens.extend(["--ts-grid", str(provided["ts_grid"])])
    if "seeds" in provided:
        extra_tokens.extend(["--seeds", str(int(provided["seeds"]))])
    if "target_ser" in provided:
        extra_tokens.extend(["--target-ser", selection.format_cli_number(float(provided["target_ser"]))])
    if "anchor_seeds" in provided:
        extra_tokens.extend(["--anchor-seeds", str(int(provided["anchor_seeds"]))])
    if "anchor_seq_len" in provided:
        extra_tokens.extend(["--anchor-seq-len", str(int(provided["anchor_seq_len"]))])
    if "sequence_length" in provided:
        extra_tokens.extend(["--sequence-length", str(int(provided["sequence_length"]))])
    if "detector_mode" in provided:
        extra_tokens.extend(["--detector-mode", str(provided["detector_mode"])])
    return _merge_stage09_extra_args(remaining, extra_tokens)


def execute(context: PipelineStageContext, backend: Any) -> None:
    """Run the Stage 9 Ts suite and its summary panel generation."""
    stage09_parts_dir = context.results_dir / "data" / "stage09_parts"

    if context.has_step("snr_ts"):
        context.ensure_not_cancelled("snr_ts", "Master pipeline stopped by user")
        if not context.step_done("snr_ts"):
            ts_jobs, group_specs = _build_ts_jobs(context, backend, stage09_parts_dir)
            _run_ts_jobs(context, ts_jobs)
            _merge_stage09_outputs(context, backend, group_specs, stage09_parts_dir)
            context.mark_done("snr_ts")
        context.complete_step("snr_ts")

    if context.has_step("snr_panels"):
        context.ensure_not_cancelled("snr_panels", "Master pipeline stopped by user")
        if not context.step_done("snr_panels"):
            panel_summary_paths: List[Path] = []
            mode_tokens = [mode.lower() for mode in context.mode_list] if context.mode_list else []
            mode_label = "_".join(mode_tokens) if mode_tokens else "all"
            base_suffixes: Set[str] = set()

            for mode in context.mode_list:
                ctrl_states = _ctrl_states_for_mode(context, mode)
                resolved_distances = selection.resolve_ts_distances(mode, context.args.distances)
                distances: List[Optional[float]] = list(resolved_distances) if resolved_distances else [None]
                for use_ctrl in ctrl_states:
                    for dist in distances:
                        suffix_parts: List[str] = []
                        if dist is not None and (len(distances) > 1 or (context.args.distances or [])):
                            suffix_parts.append(selection.format_distance_suffix(float(dist)))
                        if len(ctrl_states) > 1:
                            suffix_parts.append("ctrl" if use_ctrl else "noctrl")
                        base_suffixes.add(f"_{'_'.join(suffix_parts)}" if suffix_parts else "")

            suffix_list = sorted(base_suffixes) if base_suffixes else [""]
            panel_total = len(suffix_list) * (len(context.isi_states) if context.use_isi_suffix else 1)
            max_panels = 8
            if panel_total > max_panels:
                print(f"SNR panels: {panel_total} variants detected; capping to {max_panels}.")

            panel_count = 0
            for base_suffix in suffix_list:
                if context.use_isi_suffix:
                    for enable_isi in context.isi_states:
                        if panel_count >= max_panels:
                            break
                        ts_suffix = f"{base_suffix}_{'isi_on' if enable_isi else 'isi_off'}"
                        label = ts_suffix.lstrip("_")
                        label = f"{label}_{mode_label}" if label else mode_label
                        _run_panel_command(context, label, ts_suffix, panel_summary_paths)
                        panel_count += 1
                    if panel_count >= max_panels:
                        break
                else:
                    if panel_count >= max_panels:
                        break
                    label = base_suffix.lstrip("_")
                    label = f"{label}_{mode_label}" if label else mode_label
                    _run_panel_command(context, label, base_suffix, panel_summary_paths)
                    panel_count += 1

            _merge_panel_summaries(context, panel_summary_paths)
            context.mark_done("snr_panels")
        context.complete_step("snr_panels")


STAGE = pipeline_stage(9, execute)


def main(argv: Sequence[str] | None = None) -> int:
    return STAGE.run_cli(argv=_bridge_stage09_cli_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
