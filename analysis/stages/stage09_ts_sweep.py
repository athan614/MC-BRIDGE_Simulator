"""Stage 9 worker: evaluate receiver performance versus symbol period.

``Ts`` values are seconds. Each point reuses the selected Nm/calibration anchor
and records its correlation and CTRL identity. Resume filtering accepts rows
only from the same branch and anchor contract.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import argparse
import copy
import math
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import matplotlib as mpl

if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from analysis.common.config_runtime import load_processed_config
from analysis.common.ieee_plot_style import apply_ieee_style
from analysis.common.log_utils import setup_tee_logging
from analysis.core_analysis_backend import _apply_correlation_policy
from src.correlation_modes import CORRELATION_MODE_CHOICES, correlation_mode_arg, normalize_correlation_mode
from analysis.run_final_analysis import (
    calibrate_thresholds_cached,
    calculate_dynamic_symbol_period,
    preprocess_config_full,
    read_seed_cache,
    run_single_instance,
    write_seed_cache,
)
from analysis.services import stage_results
from analysis.services.calibration import CALIBRATION_SEED_SCHEME, disjoint_calibration_seeds
from analysis.services.sweeps import clear_seed_failure, is_sample_budget_refusal, last_seed_failure
from analysis.stages.shared import project_root
from analysis.stages.stage09_ts_anchors import (
    build_stage09_cache_tag,
    calibrate_anchor_nm,
    lookup_lod_anchor_nm,
    resolve_anchor_distance,
)
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from analysis.stages.stage09_ts_metrics import aggregate_ts_metrics
from analysis.common.ui_progress import ProgressManager
from src.pipeline import _resolve_decision_window

DATA_DIR = project_root / "results" / "data"
FIG_DIR = project_root / "results" / "figures"
DEFAULT_TS_GRID = "1x,2x,5x,10x,20x"
MAX_TS_GRID_MULTIPLIER = 100.0


class _NoopBar:
    def __init__(self) -> None:
        self._completed = 0

    def update(self, n: int = 1, description: Optional[str] = None) -> None:
        self._completed += n

    def close(self) -> None:
        return

    def set_description(self, text: str) -> None:
        return


def _positive_integer_arg(value: str) -> int:
    text = str(value).strip().replace("_", "")
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if not number.is_finite() or number != number.to_integral_value() or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(number)


def _make_progress(pm: Optional[ProgressManager], total: int, desc: str):
    if pm is not None:
        return pm.task(total=total, description=desc, kind="sweep")
    try:
        from tqdm import tqdm  # type: ignore

        return tqdm(total=total, desc=desc, leave=False)
    except Exception:
        return _NoopBar()


def _bool_mask_for_column(df: pd.DataFrame, column: str, expected: bool) -> pd.Series:
    values = df[column]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool) == bool(expected)
    normalized = values.map(lambda value: str(value).strip().lower())
    if expected:
        return normalized.isin({"1", "true", "yes", "on"})
    return normalized.isin({"0", "false", "no", "off"})


def _filter_reusable_ts_rows(
    df_raw: pd.DataFrame,
    *,
    correlation_mode: str,
    anchor_distance: float,
    anchor_nm: float,
    use_ctrl: bool,
    enable_isi: bool,
    config_hash: Optional[str] = None,
) -> pd.DataFrame:
    df = stage_results.filter_dataframe_by_correlation_mode(df_raw, correlation_mode)
    if df.empty:
        return df
    required_numeric = {
        "distance_um": float(anchor_distance),
        "Nm_per_symbol": float(anchor_nm),
    }
    for column, expected in required_numeric.items():
        if column not in df.columns:
            return df.iloc[0:0].copy()
        values = pd.to_numeric(df[column], errors="coerce")
        df = df[np.isfinite(values) & np.isclose(values, expected, rtol=1e-9, atol=1e-6)]
        if df.empty:
            return df
    required_bool = {
        "use_ctrl": bool(use_ctrl),
        "enable_isi": bool(enable_isi),
    }
    for column, expected in required_bool.items():
        if column not in df.columns:
            return df.iloc[0:0].copy()
        df = df[_bool_mask_for_column(df, column, expected)]
        if df.empty:
            return df
    if config_hash is not None:
        if "stage09_config_hash" not in df.columns:
            return df.iloc[0:0].copy()
        df = df[df["stage09_config_hash"].astype(str) == str(config_hash)]
    return df


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep SNR and SER versus symbol period. "
            "Shorter Ts raises nominal symbol rate but usually increases ISI; longer Ts suppresses ISI at the cost of throughput."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--mode", choices=["MoSK", "CSK", "Hybrid"], default="MoSK")
    ctrl_group = parser.add_mutually_exclusive_group()
    ctrl_group.add_argument("--with-ctrl", dest="use_ctrl", action="store_true")
    ctrl_group.add_argument("--no-ctrl", dest="use_ctrl", action="store_false")
    parser.set_defaults(use_ctrl=None)
    parser.add_argument("--distance-um", type=float, default=None)
    parser.add_argument("--nm", type=_positive_integer_arg, default=None)
    parser.add_argument(
        "--anchor-nm-policy",
        choices=["auto", "cli", "lod_isi_off", "calibrate", "config"],
        default="auto",
        help=(
            "auto=CLI Nm if provided, else ISI-off LoD at same distance/CTRL, else config; "
            "cli=use --nm; lod_isi_off=Stage-2 LoD anchor; calibrate=run Stage-2 search; "
            "config=use config Nm."
        ),
    )
    parser.add_argument("--ts-grid", type=str, default=DEFAULT_TS_GRID)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--target-ser", type=float, default=0.01)
    parser.add_argument("--anchor-seeds", type=int, default=0)
    parser.add_argument("--anchor-seq-len", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--detector-mode", choices=["raw", "zscore", "whitened"], default=None)
    parser.add_argument(
        "--correlation-mode",
        type=correlation_mode_arg,
        choices=CORRELATION_MODE_CHOICES,
        default="legacy",
        help=(
            "Correlation policy for this Ts sweep. fixed-rho/legacy is the fixed-config baseline; "
            "calibration-rho/measured is an explicit robustness mode that records raw measured rho values "
            "and uses calibration-applied/fallback rho values at runtime."
        ),
    )
    parser.add_argument("--output-prefix", type=str, default="snr_vs_ts")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress", choices=["gui", "rich", "tqdm", "none"], default="tqdm")
    parser.add_argument("--logdir", default=str(project_root / "results" / "logs"))
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--fsync-logs", action="store_true")
    parser.add_argument("--enable-isi", action="store_true")
    return parser


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_argument_parser().parse_args(argv)
    args.correlation_mode = normalize_correlation_mode(args.correlation_mode)
    return args


def _load_cfg() -> Dict[str, Any]:
    cfg = load_processed_config(preprocess_config_full)
    cfg.setdefault("pipeline", {})
    cfg.setdefault("sim", {})
    cfg.setdefault("detection", {})
    return cfg


def _parse_ts_grid(spec: str) -> List[float]:
    multipliers: List[float] = []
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
        if not math.isfinite(value) or value <= 0 or value > MAX_TS_GRID_MULTIPLIER:
            invalid_tokens.append(raw)
            continue
        multipliers.append(value)
    if invalid_tokens:
        invalid_display = ", ".join(dict.fromkeys(invalid_tokens))
        raise ValueError(f"Stage 9 ts-grid contains invalid multiplier(s): {invalid_display}")
    if not multipliers:
        raise ValueError("Stage 9 ts-grid must include at least one positive multiplier.")
    return multipliers


def _positive_integer_nm(value: Any, source: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Stage 9 {source} Nm must be a finite positive integer.")
    if isinstance(value, int):
        nm_value = int(value)
    else:
        text = str(value).strip().replace("_", "")
        try:
            number = Decimal(text)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Stage 9 {source} Nm must be a finite positive integer.") from exc
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"Stage 9 {source} Nm must be a finite positive integer.")
        nm_value = int(number)
    if nm_value <= 0:
        raise ValueError(f"Stage 9 {source} Nm must be a finite positive integer.")
    return nm_value


def _current_correlation_mode(cfg: Dict[str, Any]) -> str:
    return normalize_correlation_mode(cfg.get("_correlation_mode", cfg.get("pipeline", {}).get("_correlation_mode", "legacy")))


def _resolve_anchor_nm(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    anchor_distance: float,
    anchor_seeds: Sequence[int],
) -> Tuple[float, str]:
    anchor_nm = _positive_integer_nm(cfg["pipeline"].get("Nm_per_symbol", 2000.0), "config")
    correlation_mode = _current_correlation_mode(cfg)
    detector_mode = (
        str(cfg["pipeline"].get("detector_mode", ""))
        if cfg["pipeline"].get("detector_mode") is not None
        else ""
    )
    policy = str(args.anchor_nm_policy).lower()

    if policy == "cli":
        if args.nm is None:
            raise SystemExit("--anchor-nm-policy=cli requires --nm.")
        return _positive_integer_nm(args.nm, "CLI anchor"), "cli"

    if policy == "config":
        if args.nm is not None:
            print("⚠️  --nm ignored because --anchor-nm-policy=config was requested.")
        return anchor_nm, "config"

    if policy == "calibrate":
        if args.nm is not None:
            print("⚠️  --nm ignored because --anchor-nm-policy=calibrate was requested.")
        return calibrate_anchor_nm(
            cfg,
            anchor_distance,
            float(args.target_ser),
            anchor_seeds,
            detector_mode or None,
            bool(args.enable_isi),
            args.anchor_seq_len,
        )

    use_ctrl = bool(cfg.get("pipeline", {}).get("use_control_channel", True))
    if policy == "lod_isi_off":
        if args.nm is not None:
            print("⚠️  --nm ignored because --anchor-nm-policy=lod_isi_off was requested.")
        nm_lod = lookup_lod_anchor_nm(args.mode, anchor_distance, use_ctrl, correlation_mode=correlation_mode)
        if nm_lod is None:
            print("⚠️  ISI-off LoD not found; falling back to config Nm.")
            return anchor_nm, "config"
        return _positive_integer_nm(nm_lod, "LoD anchor"), "lod_isi_off"

    if args.nm is not None:
        return _positive_integer_nm(args.nm, "CLI anchor"), "cli"
    nm_lod = lookup_lod_anchor_nm(args.mode, anchor_distance, use_ctrl, correlation_mode=correlation_mode)
    if nm_lod is not None:
        return _positive_integer_nm(nm_lod, "LoD anchor"), "lod_isi_off"
    return anchor_nm, "config"


class Stage09PointSkipped(Exception):
    """No seed of a Stage 9 point returned a result; the point gets no row."""

    def __init__(self, reason: str, *, budget_refused: bool) -> None:
        super().__init__(reason)
        self.reason = reason
        self.budget_refused = budget_refused


def _warn(message: str) -> None:
    print(f"WARNING: {message}", flush=True)


def _sweep_cache_tag(cfg: Dict[str, Any], anchor_distance: float, anchor_nm: float) -> str:
    """Identity of seed caches and CSV rows; includes the calibration seed scheme."""
    return f"{build_stage09_cache_tag(cfg, anchor_distance, anchor_nm)}_cal{CALIBRATION_SEED_SCHEME}"


def _collect_point(
    cfg_base: Dict[str, Any],
    symbol_period: float,
    nm_value: float,
    seeds: Sequence[int],
    *,
    resume: bool = False,
    cache_tag: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg_base)
    cfg.setdefault("pipeline", {})
    cfg.setdefault("detection", {})
    cfg.setdefault("sim", {})
    cfg["pipeline"]["symbol_period_s"] = symbol_period
    cfg["pipeline"]["Nm_per_symbol"] = _positive_integer_nm(nm_value, "evaluation")
    dt = float(cfg["sim"]["dt_s"])
    detection_win = _resolve_decision_window(cfg, symbol_period, dt)
    cfg["detection"]["decision_window_s"] = detection_win
    cfg["pipeline"]["time_window_s"] = max(cfg["pipeline"].get("time_window_s", 0.0), detection_win)
    cfg["sim"]["time_window_s"] = max(cfg["sim"].get("time_window_s", symbol_period), symbol_period)

    pipeline_cfg = cfg.get("pipeline", {})
    mode_name = str(pipeline_cfg.get("modulation", "mosk"))
    channel_profile = str(pipeline_cfg.get("channel_profile", "tri"))
    cache_use_ctrl = bool(pipeline_cfg.get("use_control_channel", True))
    if channel_profile in ("single", "dual"):
        cache_use_ctrl = False

    results: List[Dict[str, Any]] = []
    seeds_to_run: List[int] = []
    if resume:
        for seed in seeds:
            cached = read_seed_cache(mode_name, "snr_vs_ts", symbol_period, seed, cache_use_ctrl, cache_tag)
            if cached is not None:
                results.append(cached)
            else:
                seeds_to_run.append(int(seed))
    else:
        seeds_to_run = [int(seed) for seed in seeds]

    if seeds_to_run:
        # Thresholds are fitted on records that share no seed ID with the evaluation records.
        cal_seeds = disjoint_calibration_seeds(seeds, max(6, len(seeds)))
        try:
            thresholds = calibrate_thresholds_cached(cfg, cal_seeds)
        except Exception as exc:
            # Without thresholds no seed of this point can be evaluated.
            reason = f"threshold calibration: {type(exc).__name__}: {exc}"
            raise Stage09PointSkipped(reason, budget_refused=is_sample_budget_refusal(reason)) from exc
        for key, value in thresholds.items():
            if isinstance(key, str) and key.startswith("noise."):
                cfg.setdefault("noise", {})[key.split(".", 1)[1]] = value
            else:
                cfg["pipeline"][key] = value

        failed_seeds = 0
        budget_refused_seeds = 0
        last_error = ""
        for seed in seeds_to_run:
            run_cfg = copy.deepcopy(cfg)
            run_cfg["pipeline"]["random_seed"] = int(seed)
            clear_seed_failure()
            result = run_single_instance(run_cfg, int(seed), attach_isi_meta=True)
            if result:
                result["__seed"] = int(seed)
                results.append(result)
                write_seed_cache(mode_name, "snr_vs_ts", symbol_period, seed, result, cache_use_ctrl, cache_tag)
            else:
                failed_seeds += 1
                last_error = last_seed_failure() or f"seed {seed}: no result returned"
                if is_sample_budget_refusal(last_error):
                    budget_refused_seeds += 1
        if not results:
            raise Stage09PointSkipped(
                last_error or "no seed returned a result (the error of each seed is printed above)",
                budget_refused=0 < failed_seeds == budget_refused_seeds,
            )

    csk_levels = int(cfg["pipeline"].get("csk_levels", 4))
    metrics = aggregate_ts_metrics(results, csk_levels)
    detection_cfg = cfg.get("detection", {})
    if not metrics.get("detector_mode"):
        metrics["detector_mode"] = str(pipeline_cfg.get("detector_mode", ""))

    mode_upper = str(pipeline_cfg.get("modulation", "")).upper()
    bits_per_symbol = 1.0
    if mode_upper == "CSK":
        bits_per_symbol = float(math.log2(max(csk_levels, 2)))
    elif mode_upper == "HYBRID":
        bits_per_symbol = 2.0
    ser_val = metrics.get("ser", float("nan"))
    irt_bps = (
        float(bits_per_symbol / symbol_period * (1.0 - float(ser_val)))
        if symbol_period > 0 and math.isfinite(float(ser_val))
        else float("nan")
    )
    metrics.update(
        {
            "symbol_period_s": symbol_period,
            "decision_window_s": detection_win,
            "Nm_per_symbol": cfg["pipeline"]["Nm_per_symbol"],
            "bits_per_symbol": bits_per_symbol,
            "irt_bps": irt_bps,
            "R_eff_bps": irt_bps,
            "enable_isi": bool(pipeline_cfg.get("enable_isi", False)),
            "use_ctrl": cache_use_ctrl,
            "channel_profile": channel_profile,
            "correlation_mode": _current_correlation_mode(cfg),
            "decision_window_policy": str(detection_cfg.get("decision_window_policy", "")),
            "decision_window_fraction": detection_cfg.get(
                "decision_window_fraction",
                detection_cfg.get("decision_window_frac", float("nan")),
            ),
            "decision_window_anchor": str(detection_cfg.get("decision_window_anchor", "")),
        }
    )
    return metrics


def _add_binding_markers(ax: Axes, cfg: Dict[str, Any], x_min: float, x_max: float) -> None:
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > 0.0):
        return
    nt_cfg = cfg.get("neurotransmitters", {})
    markers: List[Tuple[float, str, str, float, float]] = []
    for key, label in (("DA", "DA"), ("SERO", "5-HT")):
        try:
            k_off = float((nt_cfg.get(key, {}) or {}).get("k_off_s", 0.0))
        except (TypeError, ValueError):
            k_off = 0.0
        if not (math.isfinite(k_off) and k_off > 0.0):
            continue
        markers.append((1.0 / k_off, f"{label} tau", "--", 0.7, 0.25))
        markers.append((5.0 / k_off, f"{label} 5tau", "-", 1.0, 0.35))
    if not markers:
        return

    x_lo = x_min * 0.9
    x_hi = x_max * 1.1
    for x_val, text, style, line_width, alpha in markers:
        if not (x_lo <= x_val <= x_hi):
            continue
        ax.axvline(x_val, color="0.35", linestyle=style, linewidth=line_width, alpha=alpha, zorder=0)
        ax.text(
            x_val,
            0.98,
            text,
            rotation=90,
            va="top",
            ha="right",
            fontsize=6,
            color="0.35",
            transform=ax.get_xaxis_transform(),
        )


def plot_results(df: pd.DataFrame, mode: str, out_png: Path, cfg: Dict[str, Any]) -> None:
    if df.empty:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(df["symbol_period_s"], df["snr_db"], marker="o", label="SNR (dB)")
    ax.set_xscale("log")
    ax.set_xlabel("Symbol period Ts (s)")
    ax.set_ylabel("SNR (dB)")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(f"{mode} : SNR vs Ts")
    try:
        x_vals = pd.to_numeric(df["symbol_period_s"], errors="coerce").dropna()
        if not x_vals.empty:
            _add_binding_markers(ax, cfg, float(x_vals.min()), float(x_vals.max()))
    except Exception:
        pass

    if "ser" in df.columns and np.isfinite(df["ser"]).any():
        ax2 = ax.twinx()
        ax2.plot(df["symbol_period_s"], df["ser"], color="tab:red", linestyle="--", marker="s", label="SER")
        ax2.set_ylabel("SER")
        ax2.set_yscale("log")
        ax2.grid(False)
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    else:
        ax.legend(loc="upper left", fontsize=8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp_png, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    tmp_png.replace(out_png)
    print(f"[saved] {out_png}")


def main() -> int:
    args = _parse_args()
    progress_manager = ProgressManager(args.progress, gui_session_meta={"mode": args.mode, "resume": args.resume})
    if not args.no_log:
        setup_tee_logging(Path(args.logdir), prefix="sweep_snr_vs_ts", fsync=args.fsync_logs)
    else:
        print("[log] File logging disabled by --no-log")

    cfg = _load_cfg()
    _apply_correlation_policy(cfg, args.correlation_mode)
    if args.use_ctrl is not None:
        cfg.setdefault("pipeline", {})["use_control_channel"] = bool(args.use_ctrl)
        channel_profile = str(cfg.get("pipeline", {}).get("channel_profile", "tri"))
        if args.use_ctrl:
            if channel_profile in ("dual", "single"):
                cfg["pipeline"]["channel_profile"] = "tri"
        elif channel_profile == "tri":
            cfg["pipeline"]["channel_profile"] = "dual"

    cfg["pipeline"]["modulation"] = args.mode
    cfg["pipeline"]["enable_isi"] = bool(args.enable_isi)
    cfg["_cal_enable_isi"] = bool(args.enable_isi)
    if not args.enable_isi:
        cfg["pipeline"].pop("isi_memory_symbols", None)
    if args.detector_mode:
        cfg["pipeline"]["detector_mode"] = args.detector_mode

    seeds = list(range(args.seeds))
    anchor_seed_count = int(args.anchor_seeds) if args.anchor_seeds and args.anchor_seeds > 0 else 0
    if anchor_seed_count <= 0:
        anchor_seed_count = max(2, min(4, len(seeds)))
    anchor_seeds = list(range(anchor_seed_count))

    output_dir = DATA_DIR
    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = project_root / output_dir

    anchor_distance, _ = resolve_anchor_distance(cfg, args.mode)
    if args.distance_um is not None:
        anchor_distance = float(args.distance_um)
    anchor_nm, anchor_source = _resolve_anchor_nm(args, cfg, anchor_distance, anchor_seeds)

    if args.sequence_length is not None and args.sequence_length > 0:
        cfg["pipeline"]["sequence_length"] = int(args.sequence_length)

    cfg["pipeline"]["distance_um"] = anchor_distance
    ts_base = calculate_dynamic_symbol_period(anchor_distance, cfg)
    cfg["pipeline"]["symbol_period_s"] = ts_base
    cfg["sim"]["time_window_s"] = max(cfg["sim"].get("time_window_s", ts_base), ts_base)
    cfg["detection"]["decision_window_s"] = _resolve_decision_window(cfg, ts_base, float(cfg["sim"]["dt_s"]))

    print(
        "[note] Stage 9 Ts sweeps trade raw symbol rate against ISI. "
        "Shorter Ts increases residual-symbol overlap and can degrade SER/SNR, while longer Ts usually reduces ISI but lowers bits/s."
    )
    multipliers = _parse_ts_grid(args.ts_grid)
    corr_mode = _current_correlation_mode(cfg)
    # The evaluation IDs are range(args.seeds). Changing the count can also
    # change the fitted thresholds, so it must invalidate both storage layers.
    cache_tag = f"{_sweep_cache_tag(cfg, anchor_distance, anchor_nm)}_n{len(seeds)}"
    resume_enabled = bool(args.resume and not args.force)
    expected_use_ctrl = bool(cfg.get("pipeline", {}).get("use_control_channel", True))
    if str(cfg.get("pipeline", {}).get("channel_profile", "tri")) in ("single", "dual"):
        expected_use_ctrl = False
    expected_enable_isi = bool(cfg.get("pipeline", {}).get("enable_isi", False))

    csv_path = output_dir / f"{args.output_prefix}_{args.mode.lower()}{args.suffix}.csv"
    fig_path = FIG_DIR / f"fig_{args.output_prefix}_{args.mode.lower()}{args.suffix}.png"

    existing_rows: List[Dict[str, Any]] = []
    done_multipliers: set[float] = set()
    if resume_enabled and csv_path.exists():
        try:
            df_prev_raw = stage_results.read_current_transport_csv(csv_path)
            df_prev = _filter_reusable_ts_rows(
                df_prev_raw,
                correlation_mode=corr_mode,
                anchor_distance=anchor_distance,
                anchor_nm=anchor_nm,
                use_ctrl=expected_use_ctrl,
                enable_isi=expected_enable_isi,
                config_hash=cache_tag,
            )
            if not df_prev_raw.empty and df_prev.empty:
                print(
                    "[resume] Existing Ts CSV ignored because it does not match the current "
                    f"correlation/anchor/CTRL/ISI settings; recomputing. correlation_mode={corr_mode}"
                )
            existing_rows = cast(List[Dict[str, Any]], df_prev.to_dict("records"))
            done_multipliers = {float(x) for x in df_prev.get("Ts_multiplier", []) if pd.notna(x)}
            if not df_prev.empty:
                print(f"[resume] Loaded {len(df_prev)} existing Ts points from {csv_path}")
        except Exception as exc:
            print(f"[resume] Failed to load existing CSV ({exc}); recomputing.")
            existing_rows, done_multipliers = [], set()
    elif not args.force and csv_path.exists():
        df_prev_raw = stage_results.read_current_transport_csv(csv_path)
        df_prev = _filter_reusable_ts_rows(
            df_prev_raw,
            correlation_mode=corr_mode,
            anchor_distance=anchor_distance,
            anchor_nm=anchor_nm,
            use_ctrl=expected_use_ctrl,
            enable_isi=expected_enable_isi,
            config_hash=cache_tag,
        )
        if not df_prev.empty:
            plot_results(df_prev, args.mode, fig_path, cfg)
            progress_manager.stop()
            return 0
        if not df_prev_raw.empty:
            print(
                "[reuse] Existing Ts CSV ignored because it does not match the current "
                f"correlation/anchor/CTRL/ISI settings; recomputing. correlation_mode={corr_mode}"
            )

    rows: List[Dict[str, Any]] = cast(List[Dict[str, Any]], existing_rows)
    ctrl_label = "CTRL on" if bool(args.use_ctrl) else "CTRL off" if args.use_ctrl is not None else "CTRL default"
    distance_label = f"d={float(anchor_distance):.0f} um"
    progress = _make_progress(
        progress_manager if args.progress != "none" else None,
        total=len(multipliers),
        desc=f"Stage 09 | {args.mode} Ts sweep",
    )
    sweep_label = f"Stage 09 {args.mode} Ts sweep ({ctrl_label}, {distance_label})"
    skipped_points: List[str] = []
    budget_refused_points = 0
    last_skip_reason = ""
    for multiplier in multipliers:
        if hasattr(progress, "set_description"):
            progress.set_description(
                f"Stage 09 | {args.mode} | {ctrl_label} | {distance_label} | Ts x{multiplier}"
            )
        if resume_enabled and multiplier in done_multipliers:
            print(f"[resume] skip Ts multiplier {multiplier} (cached)")
            progress.update(1)
            continue
        symbol_period = ts_base * multiplier
        try:
            metrics = _collect_point(cfg, symbol_period, anchor_nm, seeds, resume=resume_enabled, cache_tag=cache_tag)
        except Stage09PointSkipped as skip:
            # The point gets no row; say so, with the engine's reason.
            skipped_points.append(f"{multiplier:g}")
            last_skip_reason = skip.reason
            budget_refused_points += int(skip.budget_refused)
            _warn(
                f"{sweep_label}: point Ts_multiplier={multiplier:g} skipped, no row written: "
                f"none of {len(seeds)} seed(s) returned a result; last error: {skip.reason}"
            )
            progress.update(1)
            continue
        metrics["Ts_multiplier"] = multiplier
        metrics["distance_um"] = anchor_distance
        metrics["mode"] = args.mode
        metrics["anchor_target_ser"] = float(args.target_ser)
        metrics["anchor_nm_source"] = anchor_source
        metrics["anchor_seeds"] = int(len(anchor_seeds))
        metrics["transport_model_version"] = TRANSPORT_MODEL_VERSION
        metrics["stage09_config_hash"] = cache_tag
        if args.anchor_seq_len is not None:
            metrics["anchor_seq_len"] = int(args.anchor_seq_len)
        rows.append(metrics)
        progress.update(1)
    progress.close()

    if skipped_points:
        points = f"Ts_multiplier = {', '.join(skipped_points)}"
        _warn(f"{sweep_label}: {len(skipped_points)} point(s) skipped without a row ({points})")
        if not rows:
            # The sweep ends with an error whatever the reason. The suite starts one process per
            # multiplier and merges the part tables it finds, so a process that ended normally
            # without writing its table would let the table of an earlier run stand in its place.
            progress_manager.stop()
            if budget_refused_points == len(skipped_points):
                cause = "the engine refuses the record of every point for a sample budget"
            else:
                cause = f"no seed returned a result at any of the {len(skipped_points)} point(s)"
            print(
                f"ERROR: {sweep_label}: no row was written: {cause} ({points}); "
                f"last error: {last_skip_reason}; {csv_path.name} not written",
                flush=True,
            )
            return 1

    df = pd.DataFrame(rows)
    if not df.empty:
        subset_cols = ["Ts_multiplier"]
        for column in ("correlation_mode", "distance_um", "Nm_per_symbol", "use_ctrl", "enable_isi"):
            if column in df.columns:
                subset_cols.append(column)
        df = df.drop_duplicates(subset=subset_cols, keep="last").sort_values(by=subset_cols, ignore_index=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stage_results.atomic_write_csv(csv_path, df, stage_ids=(9,))
    print(f"[saved] {csv_path}")

    plot_results(df, args.mode, fig_path, cfg)
    progress_manager.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

