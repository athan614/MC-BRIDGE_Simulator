#!/usr/bin/env python3
"""
Memoryless scalar MI-proxy estimates from confusion matrices and calibration statistics.

The soft-MI estimate fits Gaussian distributions to one scalar decision
statistic per symbol. It is useful for receiver-design screening, but it is not
a finite-memory diffusion/binding/OECT sequence information-rate estimator.

Outputs
-------
results/data/capacity_bounds_<modes>.csv
results/data/capacity_bounds_table.tex
results/figures/fig_capacity_{mode}.png
results/figures/fig_capacity_all.png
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
import json
import math
import os
import sys
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import os
import matplotlib as mpl
if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from numbers import Real
from analysis.common.config_runtime import load_processed_config
from analysis.common.ui_progress import ProgressManager

project_root = Path(__file__).resolve().parents[2]

from analysis.common.ieee_plot_style import apply_ieee_style
from analysis.run_final_analysis import (
    preprocess_config_full,
    run_calibration_symbols,
    calculate_dynamic_symbol_period,
    canonical_value_key,
)
from analysis.core_analysis_backend import TRANSPORT_CACHE_SEGMENT
from src.pipeline import _resolve_decision_window

ALL_MODES: Tuple[str, ...] = ("MoSK", "CSK", "Hybrid")
SOFT_MI_PROXY_ESTIMATOR = "scalar_gaussian_decision_stat"
CAPACITY_PROXY_INTERPRETATION = "memoryless_scalar_soft_mi_proxy_not_sequence_information_rate"


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate memoryless scalar decision-statistic soft-MI proxy bounds for MoSK, CSK, and Hybrid modes.",
        allow_abbrev=False,
    )
    parser.add_argument("--target-ser", type=float, default=0.01, help="SER operating point (default: 0.01).")
    parser.add_argument("--samples", type=int, default=800, help="Calibration symbols per class (default: 800).")
    parser.add_argument("--mc", type=int, default=5000, help="Monte Carlo samples for soft-MI proxy estimation (default: 5000).")
    parser.add_argument("--force", action="store_true", help="Ignore existing CSV and recompute.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing rows and only compute missing mode/grid points.")
    parser.add_argument(
        "--progress",
        choices=["gui", "rich", "tqdm", "none"],
        default="tqdm",
        help="Progress backend (gui, rich, tqdm, none).",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="all",
        help="Comma-separated list of modes (MoSK,CSK,Hybrid) or 'all' (default).",
    )
    parser.add_argument(
        "--ablation",
        choices=["auto", "on", "off", "both"],
        default="auto",
        help="CTRL state policy for CSK/Hybrid: auto (cfg default), on, off, or both.",
    )
    parser.add_argument(
        "--isi-state",
        choices=["auto", "on", "off"],
        default="auto",
        help="ISI state for the scalar proxy calibration: auto uses config, on/off override pipeline.enable_isi.",
    )
    return parser


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_argument_parser().parse_args(argv)


def _resolve_modes(spec: Optional[str]) -> List[str]:
    if not spec:
        return list(ALL_MODES)
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return list(ALL_MODES)
    if len(tokens) == 1 and tokens[0].lower() == "all":
        return list(ALL_MODES)
    resolved: List[str] = []
    for token in tokens:
        token_upper = token.upper()
        if token_upper == "MOSK":
            resolved.append("MoSK")
        elif token_upper == "CSK":
            resolved.append("CSK")
        elif token_upper == "HYBRID":
            resolved.append("Hybrid")
        else:
            raise ValueError(f"Unsupported mode '{token}'. Expected MoSK, CSK, Hybrid, or 'all'.")
    # Preserve order but remove duplicates while keeping first occurrence
    deduped: List[str] = []
    for mode in resolved:
        if mode not in deduped:
            deduped.append(mode)
    return deduped


def _ctrl_states_for_mode(mode: str, ablation: str, default_ctrl: bool) -> List[bool]:
    if mode == "MoSK":
        return [False]
    if ablation == "on":
        return [True]
    if ablation == "off":
        return [False]
    if ablation == "both":
        return [True, False]
    return [bool(default_ctrl)]


def _filter_rows_for_ablation(
    df: pd.DataFrame,
    selected_modes: Sequence[str],
    ablation: str,
    default_ctrl: bool,
) -> pd.DataFrame:
    if df.empty:
        return df
    if "mode" not in df.columns:
        return df

    work = df[df["mode"].astype(str).isin(selected_modes)].copy()
    if work.empty:
        return work
    if "use_ctrl" not in work.columns:
        return work

    use_ctrl_numeric = pd.to_numeric(work["use_ctrl"], errors="coerce")
    keep_mask = np.zeros(len(work), dtype=bool)
    for mode in selected_modes:
        allowed = set(_ctrl_states_for_mode(mode, ablation, default_ctrl))
        mode_mask = work["mode"].astype(str) == mode
        if not mode_mask.any():
            continue
        mode_ctrl = use_ctrl_numeric[mode_mask]
        mode_keep = mode_ctrl.isin([1.0 if v else 0.0 for v in allowed]).to_numpy(dtype=bool)
        keep_mask[np.where(mode_mask.to_numpy(dtype=bool))[0]] = mode_keep
    return work.iloc[np.where(keep_mask)[0]].copy()


def _load_cfg() -> Dict[str, Any]:
    return load_processed_config(preprocess_config_full)


def _apply_isi_state(cfg: Dict[str, Any], isi_state: str) -> None:
    state = str(isi_state or "auto").strip().lower()
    if state in {"on", "off"}:
        cfg.setdefault("pipeline", {})["enable_isi"] = state == "on"


def _resolve_detection_window(cfg: Dict[str, Any], Ts: float) -> float:
    detection = cfg.setdefault("detection", {})
    pipeline_cfg = cfg.setdefault("pipeline", {})
    dt = float(cfg["sim"]["dt_s"])
    detection_window_s = _resolve_decision_window(cfg, Ts, dt)

    pipeline_cfg["time_window_s"] = max(
        float(pipeline_cfg.get("time_window_s", 0.0)),
        detection_window_s,
    )
    return detection_window_s


def _nm_column(df: pd.DataFrame) -> Optional[str]:
    for col in (
        "pipeline_Nm_per_symbol",
        "pipeline.Nm_per_symbol",
        "Nm_per_symbol",
        "nm_per_symbol",
    ):
        if col in df.columns:
            return col
    return None


def _coerce_float(value: Any) -> Optional[float]:
    if isinstance(value, (float, int, np.floating, np.integer, bool, np.bool_)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    if isinstance(value, Real):
        return float(value)
    try:
        arr = np.asarray(value)
        if arr.shape == ():
            return float(arr.item())
    except Exception:
        return None
    return None


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        return bool(numeric) if math.isfinite(numeric) else None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    return None


def _alphabet_size(mode: str, cfg: Optional[Dict[str, Any]] = None) -> int:
    if mode == "MoSK":
        return 2
    if mode == "Hybrid":
        return 4
    if mode == "CSK":
        raw = (cfg or {}).get("pipeline", {}).get("csk_levels", 4)
        try:
            levels = int(raw)
        except (TypeError, ValueError):
            levels = 4
        return max(levels, 2)
    return 4


def hard_decision_mi_from_confusion(C: np.ndarray) -> float:
    """Estimate I(X;Y) in bit/symbol from an empirical confusion matrix."""
    total = float(C.sum())
    if total <= 0:
        return float("nan")
    Pxy = C / total
    Px = Pxy.sum(axis=1, keepdims=True)
    Py = Pxy.sum(axis=0, keepdims=True)
    I = 0.0
    for i in range(Pxy.shape[0]):
        for j in range(Pxy.shape[1]):
            p = float(Pxy[i, j])
            if p <= 0 or Px[i, 0] <= 0 or Py[0, j] <= 0:
                continue
            I += p * (math.log2(p) - math.log2(Px[i, 0]) - math.log2(Py[0, j]))
    return float(I)


def symmetric_channel_ceiling(M: int, ser: float) -> float:
    """Return the MI of an M-ary symmetric memoryless channel at the given SER."""
    if M <= 1 or not math.isfinite(ser):
        return float("nan")
    p_err = min(max(float(ser), 0.0), 1.0)
    if p_err >= 1.0:
        return 0.0
    eps = 1e-12
    p_corr = max(1.0 - p_err, eps)
    if M == 1:
        return 0.0
    p_wrong = max(p_err / (M - 1), eps)
    return math.log2(M) + p_corr * math.log2(p_corr) + p_err * math.log2(p_wrong)


def _select_operating_point(df: pd.DataFrame, target_ser: float) -> Tuple[Optional[float], Optional[float], Optional[bool]]:
    nm_col = _nm_column(df)
    if nm_col is None or "ser" not in df.columns:
        return None, None, None
    df_valid = df.dropna(subset=[nm_col]).copy()
    if df_valid.empty:
        return None, None, None
    ser_numeric = pd.to_numeric(df_valid["ser"], errors="coerce")
    df_valid = df_valid.loc[ser_numeric.notna()].copy()
    if df_valid.empty:
        return None, None, None
    df_valid["ser"] = ser_numeric.loc[df_valid.index]
    df_valid = df_valid[df_valid["ser"] <= float(target_ser)]
    if df_valid.empty:
        return None, None, None
    df_valid["ser_diff"] = (df_valid["ser"] - target_ser).abs()
    idx = df_valid["ser_diff"].idxmin()
    nm = _coerce_float(df_valid.loc[idx, nm_col])
    if nm is None or not math.isfinite(nm):
        return None, None, None
    distance: Optional[float] = None
    if "distance_um" in df_valid.columns:
        distance = _coerce_float(df_valid.loc[idx, "distance_um"])
    use_ctrl: Optional[bool] = None
    if "use_ctrl" in df_valid.columns:
        use_ctrl = _coerce_bool(df_valid.loc[idx, "use_ctrl"])
    return nm, distance, use_ctrl


def _select_operating_grid(
    df: pd.DataFrame,
    target_ser: float,
    desired_ctrl: Optional[bool],
    max_points: int = 10,
) -> List[Tuple[float, float, Optional[bool]]]:
    nm_col = _nm_column(df)
    if nm_col is None or "ser" not in df.columns or "distance_um" not in df.columns:
        return []
    work = df.copy()
    work["distance_um"] = pd.to_numeric(work["distance_um"], errors="coerce")
    work["ser"] = pd.to_numeric(work["ser"], errors="coerce")
    work[nm_col] = pd.to_numeric(work[nm_col], errors="coerce")
    work = work.dropna(subset=["distance_um", "ser", nm_col])
    if work.empty:
        return []
    if desired_ctrl is not None and "use_ctrl" in work.columns:
        work = work[work["use_ctrl"].map(_coerce_bool) == bool(desired_ctrl)]
    if work.empty:
        return []
    distances = sorted(work["distance_um"].unique().tolist())
    combos: List[Tuple[float, float, Optional[bool]]] = []
    for dist in distances:
        subset = work[np.isclose(work["distance_um"], dist)]
        subset = subset[subset["ser"] <= float(target_ser)]
        if subset.empty:
            continue
        idx = (subset["ser"] - target_ser).abs().idxmin()
        row = subset.loc[idx]
        nm_scalar = _coerce_float(row.get(nm_col))
        if nm_scalar is None or not math.isfinite(nm_scalar):
            continue
        nm_val = float(nm_scalar)
        ctrl_val = _coerce_bool(row.get("use_ctrl"))
        combos.append((nm_val, float(dist), ctrl_val if ctrl_val is not None else desired_ctrl))
        if len(combos) >= max_points:
            break
    return combos


def _augment_with_lod(
    df_lod: pd.DataFrame,
    desired_ctrl: Optional[bool],
    combos: List[Tuple[float, float, Optional[bool]]],
    target_ser: float,
    max_points: int = 10,
) -> List[Tuple[float, float, Optional[bool]]]:
    if df_lod is None or df_lod.empty or len(combos) >= max_points:
        return combos
    work = df_lod.copy()
    work["distance_um"] = pd.to_numeric(work["distance_um"], errors="coerce")
    work["lod_nm"] = pd.to_numeric(work["lod_nm"], errors="coerce")
    work = work.dropna(subset=["distance_um", "lod_nm"])
    if work.empty:
        return combos
    if desired_ctrl is not None and "use_ctrl" in work.columns:
        work = work[work["use_ctrl"].map(_coerce_bool) == bool(desired_ctrl)]
    if "lod_found" in work.columns:
        work = work[work["lod_found"].map(_coerce_bool) == True]
    if "ser_at_lod" in work.columns:
        work["ser_at_lod"] = pd.to_numeric(work["ser_at_lod"], errors="coerce")
        work = work[work["ser_at_lod"] <= float(target_ser)]
    if work.empty:
        return combos
    seen = {round(float(dist), 6) for _, dist, _ in combos}
    for dist in sorted(work["distance_um"].unique().tolist()):
        if len(combos) >= max_points:
            break
        key = round(float(dist), 6)
        if key in seen:
            continue
        subset = work[np.isclose(work["distance_um"], dist)]
        if subset.empty:
            continue
        nm_vals = pd.to_numeric(subset["lod_nm"], errors="coerce").dropna()
        if nm_vals.empty:
            continue
        nm_candidate = float(nm_vals.iloc[-1])
        ctrl_val: Optional[bool] = None
        if "use_ctrl" in subset.columns and subset["use_ctrl"].notna().any():
            ctrl_val = _coerce_bool(subset["use_ctrl"].iloc[-1])
        combos.append((nm_candidate, float(dist), ctrl_val if ctrl_val is not None else desired_ctrl))
        seen.add(key)
    return combos


def _iter_ser_segments(mode: str) -> List[Path]:
    base = project_root / "results" / "cache" / mode.lower()
    segments: List[Path] = []
    if not base.exists():
        return segments
    version_root = base / TRANSPORT_CACHE_SEGMENT
    candidates: List[Path] = []
    if version_root.exists():
        candidates.extend(path for path in version_root.rglob("ser_vs_nm*") if path.is_dir())
    candidates.extend(path for path in base.glob("ser_vs_nm*") if path.is_dir())
    if not candidates:
        candidates.extend(path for path in base.rglob("ser_vs_nm*") if path.is_dir())
    seen: set[str] = set()
    for child in sorted(candidates, key=lambda p: (len(p.parts), str(p).lower())):
        if not child.name.startswith("ser_vs_nm"):
            continue
        key = str(child.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        segments.append(child)
    return segments


def _segment_matches_ctrl(name: str, use_ctrl: Optional[bool]) -> bool:
    if use_ctrl is True:
        return "wctrl" in name
    if use_ctrl is False:
        return "noctrl" in name
    return True


def _collect_confusion_from_cache(
    mode: str,
    nm: float,
    use_ctrl: Optional[bool],
    cfg: Optional[Dict[str, Any]] = None,
    tolerance: float = 0.1,
) -> Tuple[np.ndarray, Optional[float], int]:
    segments = [
        seg for seg in _iter_ser_segments(mode)
        if _segment_matches_ctrl(seg.name, use_ctrl)
    ]
    if not segments:
        size = _alphabet_size(mode, cfg)
        return np.zeros((size, size), dtype=int), None, 0

    best_dir: Optional[Path] = None
    best_diff = float("inf")

    for seg in segments:
        target_key = canonical_value_key(nm)
        candidate = seg / target_key
        if candidate.exists():
            best_dir = candidate
            best_diff = 0.0
            break
        for child in seg.iterdir():
            if not child.is_dir():
                continue
            try:
                value = float(child.name)
            except ValueError:
                continue
            diff = abs(value - nm)
            rel = diff / nm if nm not in (0.0, 0) else diff
            if rel <= tolerance and diff < best_diff:
                best_dir = child
                best_diff = diff

    if best_dir is None or not best_dir.exists():
        size = _alphabet_size(mode, cfg)
        return np.zeros((size, size), dtype=int), None, 0

    tx_all: List[int] = []
    rx_all: List[int] = []

    for seed_file in best_dir.glob("seed_*.json"):
        try:
            with seed_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue
        tx = data.get("symbols_tx")
        rx = data.get("symbols_rx")
        if not isinstance(tx, list) or not isinstance(rx, list):
            continue
        if len(tx) != len(rx):
            continue
        try:
            tx_all.extend(int(v) for v in tx)
            rx_all.extend(int(v) for v in rx)
        except Exception:
            continue

    if not tx_all or not rx_all:
        size = _alphabet_size(mode, cfg)
        return np.zeros((size, size), dtype=int), None, 0

    tx_arr = np.asarray(tx_all, dtype=int)
    rx_arr = np.asarray(rx_all, dtype=int)
    max_symbol = int(max(tx_arr.max(initial=0), rx_arr.max(initial=0))) + 1
    size = max(_alphabet_size(mode, cfg), max_symbol)
    C = np.zeros((size, size), dtype=int)
    for t, r in zip(tx_arr, rx_arr):
        if 0 <= t < size and 0 <= r < size:
            C[t, r] += 1

    try:
        nm_cache = float(best_dir.name)
    except ValueError:
        nm_cache = None

    return C, nm_cache, int(tx_arr.size)


def soft_mi_from_Q(
    cfg: Dict[str, Any],
    mode: str,
    distance_um: float,
    nm: float,
    samples: int,
    mc_samples: int,
    use_ctrl: Optional[bool],
) -> float:
    """Estimate scalar soft-decision MI using fitted Gaussian class densities.

    The estimate assumes equiprobable symbols and conditionally Gaussian scalar
    decision statistics. It does not model temporal dependence between symbols.
    """
    if not math.isfinite(nm) or nm <= 0:
        return float("nan")

    cfg_run = copy.deepcopy(cfg)
    cfg_run["pipeline"]["modulation"] = mode
    cfg_run["pipeline"]["distance_um"] = float(distance_um)
    cfg_run["pipeline"]["Nm_per_symbol"] = float(nm)
    if use_ctrl is not None:
        cfg_run["pipeline"]["use_control_channel"] = bool(use_ctrl)

    Ts = calculate_dynamic_symbol_period(float(distance_um), cfg_run)
    cfg_run["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_run, Ts)
    cfg_run["sim"]["time_window_s"] = max(float(cfg_run["sim"].get("time_window_s", Ts)), Ts)

    M = _alphabet_size(mode, cfg_run)
    mus: List[float] = []
    sigs: List[float] = []
    pri = np.ones(M) / M

    for symbol in range(M):
        try:
            res = run_calibration_symbols(cfg_run, symbol=symbol, mode=mode, num_symbols=samples)
        except Exception:
            res = None
        q_vals: List[float] = []
        if isinstance(res, dict):
            if isinstance(res.get("q_values"), list):
                q_vals = res["q_values"]
            elif isinstance(res.get("decision_stats"), list):
                q_vals = res["decision_stats"]
        if not q_vals:
            return float("nan")
        arr = np.asarray(q_vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan")
        mus.append(float(np.mean(arr)))
        std = float(np.std(arr, ddof=1) if arr.size > 1 else 0.0)
        if not math.isfinite(std) or std <= 0.0:
            return float("nan")
        sigs.append(std)

    rng = np.random.default_rng(12345)
    xs = rng.integers(0, M, size=mc_samples)
    ys = np.zeros(mc_samples, dtype=float)
    for idx, sym in enumerate(xs):
        ys[idx] = rng.normal(loc=mus[sym], scale=sigs[sym])

    def log_py(y_val: float) -> float:
        total = 0.0
        for i in range(M):
            coef = pri[i] / (math.sqrt(2.0 * math.pi) * sigs[i])
            total += coef * math.exp(-0.5 * ((y_val - mus[i]) / sigs[i]) ** 2)
        return math.log(max(total, 1e-300))

    bits = 0.0
    for sym, y_val in zip(xs, ys):
        log_cond = -0.5 * ((y_val - mus[sym]) / sigs[sym]) ** 2 - math.log(math.sqrt(2.0 * math.pi) * sigs[sym])
        bits += (log_cond - log_py(y_val)) / math.log(2.0)
    return float(max(bits / mc_samples, 0.0))


def _plot_capacity(df_mode: pd.DataFrame, mode: str) -> None:
    if df_mode.empty:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    states: List[Optional[bool]] = []
    if "use_ctrl" in df_mode.columns and df_mode["use_ctrl"].notna().any():
        states.extend(
            bool(v)
            for v in sorted(
                {bool(v) for v in pd.to_numeric(df_mode["use_ctrl"], errors="coerce").dropna()},
                reverse=True,
            )
        )
    else:
        states.append(None)

    for ctrl_state in states:
        if ctrl_state is None:
            subset = df_mode.sort_values("distance_um")
            suffix = ""
            style = "-"
        else:
            subset = df_mode[pd.to_numeric(df_mode["use_ctrl"], errors="coerce") == (1.0 if ctrl_state else 0.0)].sort_values("distance_um")
            suffix = " (CTRL on)" if ctrl_state else " (CTRL off)"
            style = "-" if ctrl_state else "--"
        if subset.empty:
            continue
        ax.plot(subset["distance_um"], subset["I_soft_bits"], marker="o", linestyle=style, label=f"Decision-stat soft-MI proxy{suffix}")
        if "I_hd_bits" in subset.columns and subset["I_hd_bits"].notna().any():
            ax.plot(subset["distance_um"], subset["I_hd_bits"], marker="s", linestyle=style, label=f"Hard MI (confusion){suffix}")
        if "I_sym_ceiling_bits" in subset.columns and subset["I_sym_ceiling_bits"].notna().any():
            ax.plot(subset["distance_um"], subset["I_sym_ceiling_bits"], linestyle=":" if ctrl_state else "-.", label=f"Symmetric ceiling{suffix}")

    ax.set_xlabel("Distance (um)")
    ax.set_ylabel("Bits per scalar use")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_png = project_root / "results" / "figures" / f"fig_capacity_{mode.lower()}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _plot_capacity_dashboard(df: pd.DataFrame, modes: Sequence[str]) -> None:
    if df.empty or not modes:
        return
    data = [(m, df[df["mode"] == m].sort_values("distance_um")) for m in modes]
    if not any(not d.empty for _, d in data):
        return
    apply_ieee_style()
    fig, axes = plt.subplots(1, len(modes), figsize=(9.6, 2.6), sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    legend_handles = None
    legend_labels = None
    for ax, (mode, df_mode) in zip(axes, data):
        ax.set_title(mode)
        if df_mode.empty:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_xlabel("Distance (um)")
            continue
        states: List[Optional[bool]] = []
        if "use_ctrl" in df_mode.columns and df_mode["use_ctrl"].notna().any():
            states.extend(
                bool(v)
                for v in sorted(
                    {bool(v) for v in pd.to_numeric(df_mode["use_ctrl"], errors="coerce").dropna()},
                    reverse=True,
                )
            )
        else:
            states.append(None)
        for ctrl_state in states:
            if ctrl_state is None:
                subset = df_mode.sort_values("distance_um")
                suffix = ""
                style = "-"
            else:
                subset = df_mode[pd.to_numeric(df_mode["use_ctrl"], errors="coerce") == (1.0 if ctrl_state else 0.0)].sort_values("distance_um")
                suffix = " (CTRL on)" if ctrl_state else " (CTRL off)"
                style = "-" if ctrl_state else "--"
            if subset.empty:
                continue
            ax.plot(subset["distance_um"], subset["I_soft_bits"], marker="o", linestyle=style, label=f"Decision-stat soft-MI proxy{suffix}")
            if subset.get("I_hd_bits") is not None and subset["I_hd_bits"].notna().any():
                ax.plot(subset["distance_um"], subset["I_hd_bits"], marker="s", linestyle=style, label=f"Hard MI{suffix}")
            if subset.get("I_sym_ceiling_bits") is not None and subset["I_sym_ceiling_bits"].notna().any():
                ax.plot(subset["distance_um"], subset["I_sym_ceiling_bits"], linestyle=":" if ctrl_state else "-.", label=f"Sym. ceiling{suffix}")
        ax.set_xlabel("Distance (um)")
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles and labels:
            legend_handles, legend_labels = handles, labels
    axes[0].set_ylabel("Bits per scalar use")
    if legend_handles and legend_labels:
        axes[-1].legend(legend_handles, legend_labels, loc="upper right")
    out_png = project_root / "results" / "figures" / "fig_capacity_all.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _write_capacity_table(df: pd.DataFrame, modes: Sequence[str]) -> None:
    if df.empty or not modes:
        return
    rows = []
    for mode in modes:
        df_mode = df[df["mode"] == mode]
        if df_mode.empty:
            rows.append((mode, "--", "--", "--"))
            continue
        states: List[Optional[bool]] = []
        if "use_ctrl" in df_mode.columns and df_mode["use_ctrl"].notna().any():
            states.extend(
                bool(v)
                for v in sorted(
                    {bool(v) for v in pd.to_numeric(df_mode["use_ctrl"], errors="coerce").dropna()},
                    reverse=True,
                )
            )
        else:
            states.append(None)

        def fmt(val: Any) -> str:
            if val is None:
                return "--"
            try:
                fval = float(val)
            except Exception:
                return "--"
            if not math.isfinite(fval):
                return "--"
            return f"{fval:.2f}"

        for ctrl_state in states:
            if ctrl_state is None:
                subset = df_mode
                label = mode
            else:
                subset = df_mode[pd.to_numeric(df_mode["use_ctrl"], errors="coerce") == (1.0 if ctrl_state else 0.0)]
                label = f"{mode} ({'CTRL on' if ctrl_state else 'CTRL off'})"
            if subset.empty:
                continue
            last = subset.sort_values("distance_um").iloc[-1]
            rows.append((label, fmt(last.get("I_soft_bits")), fmt(last.get("I_hd_bits")), fmt(last.get("I_sym_ceiling_bits"))))
    table_path = project_root / "results" / "data" / "capacity_bounds_table.tex"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    slash = "\\" * 2
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\hline")
    lines.append(f"Mode & Decision-stat soft-MI proxy (bits) & Hard MI (bits) & Symmetric ceiling (bits) {slash}")
    lines.append(r"\hline")
    for mode, soft_val, hard_val, ceil_val in rows:
        row = f"{mode} & {soft_val} & {hard_val} & {ceil_val}"
        lines.append(row + " " + slash)
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    tmp = table_path.with_suffix(table_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, table_path)
    print(f"[saved] {table_path}")


def _input_note(path: Path, status: str, no_row_text: str) -> str:
    """Say what one Stage 10 input table contributed to the operating-point search."""
    if status == "missing":
        return f"{path.name} not found"
    if status == "unreadable":
        return f"{path.name} could not be read"
    return f"{path.name} has {no_row_text}"


def main() -> None:
    args = _parse_args()
    if args.samples <= 0 or args.mc <= 0:
        raise ValueError("--samples and --mc must be positive integers")
    if not (math.isfinite(float(args.target_ser)) and 0.0 < float(args.target_ser) < 1.0):
        raise ValueError("--target-ser must be finite and satisfy 0 < target_ser < 1")

    selected_modes = _resolve_modes(args.modes)
    if not selected_modes:
        selected_modes = list(ALL_MODES)

    pm = ProgressManager(args.progress, gui_session_meta={"resume": args.resume, "progress": args.progress})
    overall_bar = pm.task(total=len(selected_modes), description="Information-retention modes", kind="overall") if args.progress != "none" else None

    cfg = _load_cfg()
    _apply_isi_state(cfg, getattr(args, "isi_state", "auto"))
    default_ctrl = bool(cfg.get("pipeline", {}).get("use_control_channel", True))
    data_dir = project_root / "results" / "data"

    mode_tokens = [m.lower() for m in ALL_MODES if m in selected_modes]
    mode_tag = "_".join(mode_tokens) if mode_tokens else "all"
    out_csv = project_root / "results" / "data" / f"capacity_bounds_{mode_tag}.csv"
    existing_df = pd.DataFrame()
    existing_keys: set[tuple] = set()
    if args.resume and not args.force and out_csv.exists():
        try:
            existing_df = pd.read_csv(out_csv)
            existing_df = _filter_rows_for_ablation(existing_df, selected_modes, args.ablation, default_ctrl)
            for _, row in existing_df.iterrows():
                nm_val = row.get("Nm", float("nan"))
                for alt_nm_col in ("Nm_per_symbol", "pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol"):
                    if (pd.isna(nm_val) or not math.isfinite(float(nm_val))) and alt_nm_col in row:
                        nm_val = row.get(alt_nm_col, nm_val)
                existing_keys.add(
                    (
                        str(row.get("mode", "")).strip(),
                        float(row.get("distance_um", float("nan"))),
                        float(nm_val),
                        bool(row.get("use_ctrl", True)),
                        bool(row.get("isi_enabled", cfg.get("pipeline", {}).get("enable_isi", False))),
                    )
                )
            print(f"[resume] Loaded {len(existing_df)} existing capacity rows from {out_csv}")
        except Exception as exc:
            print(f"[resume] Failed to load existing capacity CSV ({exc}); recomputing.")
            existing_df = pd.DataFrame()
            existing_keys = set()

    records: List[Dict[str, Any]] = cast(List[Dict[str, Any]], existing_df.to_dict("records")) if not existing_df.empty else []

    for mode in selected_modes:
        ser_csv = data_dir / f"ser_vs_nm_{mode.lower()}.csv"
        ctrl_states = _ctrl_states_for_mode(mode, args.ablation, default_ctrl)
        df_ser = pd.DataFrame()
        ser_status = "missing"
        if ser_csv.exists():
            try:
                df_ser = pd.read_csv(ser_csv)
                ser_status = "present"
            except Exception:
                df_ser = pd.DataFrame()
                ser_status = "unreadable"
        lod_csv = data_dir / f"lod_vs_distance_{mode.lower()}.csv"
        df_lod = pd.DataFrame()
        lod_status = "missing"
        if lod_csv.exists():
            try:
                df_lod = pd.read_csv(lod_csv)
                lod_status = "present"
            except Exception:
                df_lod = pd.DataFrame()
                lod_status = "unreadable"

        state_jobs: List[Tuple[bool, List[Tuple[float, float, Optional[bool]]]]] = []
        for desired_ctrl in ctrl_states:
            combos: List[Tuple[float, float, Optional[bool]]] = []
            nm_hint: Optional[float] = None
            distance_hint: Optional[float] = None
            ctrl_hint: Optional[bool] = None

            if not df_ser.empty:
                try:
                    df_ser_state = df_ser
                    if "use_ctrl" in df_ser_state.columns:
                        df_ser_state = df_ser_state[df_ser_state["use_ctrl"].map(_coerce_bool) == desired_ctrl]
                    nm_hint, distance_hint, ctrl_hint = _select_operating_point(df_ser_state, args.target_ser)
                    combos = _select_operating_grid(df_ser_state, args.target_ser, desired_ctrl)
                except Exception:
                    combos = []
                    nm_hint, distance_hint, ctrl_hint = None, None, None

            combos = _augment_with_lod(df_lod, desired_ctrl, combos, target_ser=float(args.target_ser))

            if not combos:
                ctrl_label = "CTRL on" if desired_ctrl else "CTRL off"
                print(
                    f"[skip] {mode}: no validated SER<=target operating point for {ctrl_label} capacity "
                    f"(target SER {float(args.target_ser):g}): "
                    f"{_input_note(ser_csv, ser_status, f'no usable row with ser <= {float(args.target_ser):g} for {ctrl_label}')}; "
                    f"{_input_note(lod_csv, lod_status, f'no usable row with lod_found true and ser_at_lod <= {float(args.target_ser):g} for {ctrl_label}')}."
                )
                continue
            state_jobs.append((desired_ctrl, combos[:10]))

        total_mode_points = sum(len(combos) for _, combos in state_jobs)
        mode_bar = pm.task(total=total_mode_points, description=f"Stage 10 | {mode} soft-MI proxy", kind="sweep") if args.progress != "none" else None

        for desired_ctrl, combos in state_jobs:
            for point_idx, (nm_value, distance_value, ctrl_value) in enumerate(combos, start=1):
                use_ctrl = desired_ctrl if ctrl_value is None else bool(ctrl_value)
                if mode_bar and hasattr(mode_bar, "set_description"):
                    mode_bar.set_description(
                        f"Stage 10 | {mode} | {'CTRL on' if use_ctrl else 'CTRL off'} | "
                        f"d={float(distance_value):.0f} um | Nm={float(nm_value):.0f}"
                    )
                key = (mode, float(distance_value), float(nm_value), bool(use_ctrl), bool(cfg.get("pipeline", {}).get("enable_isi", False)))
                if args.resume and key in existing_keys:
                    print(f"[resume] Skipping {mode} distance={distance_value} Nm={nm_value} use_ctrl={use_ctrl} (cached)")
                    if mode_bar:
                        mode_bar.update(1)
                    continue

                print(f"[info] {mode}: point {point_idx:02d} distance={distance_value:.1f} um, Nm={nm_value:.3g}, use_ctrl={use_ctrl}")

                confusion, nm_cache, total_samples = _collect_confusion_from_cache(mode, nm_value, use_ctrl, cfg)
                nm_cache_val = _coerce_float(nm_cache)
                nm_eff = nm_cache_val if (nm_cache_val is not None and math.isfinite(nm_cache_val)) else nm_value

                ser_cache = float("nan")
                if total_samples > 0:
                    ser_cache = 1.0 - (np.trace(confusion) / total_samples)

                I_hd = hard_decision_mi_from_confusion(confusion) if total_samples > 0 else float("nan")
                I_sym = symmetric_channel_ceiling(confusion.shape[0], ser_cache) if total_samples > 0 else float("nan")
                I_soft = soft_mi_from_Q(cfg, mode, distance_value, nm_eff, args.samples, args.mc, use_ctrl)
                try:
                    cfg_rate = copy.deepcopy(cfg)
                    cfg_rate["pipeline"]["modulation"] = mode
                    cfg_rate["pipeline"]["distance_um"] = float(distance_value)
                    cfg_rate["pipeline"]["Nm_per_symbol"] = float(nm_eff)
                    cfg_rate["pipeline"]["use_control_channel"] = bool(use_ctrl)
                    Ts_eff = calculate_dynamic_symbol_period(float(distance_value), cfg_rate)
                except Exception:
                    Ts_eff = float("nan")
                soft_mi_proxy_bps = (
                    float(I_soft) / float(Ts_eff)
                    if math.isfinite(float(I_soft)) and math.isfinite(float(Ts_eff)) and float(Ts_eff) > 0.0
                    else float("nan")
                )
                isi_enabled = bool(cfg.get("pipeline", {}).get("enable_isi", False))
                capacity_status = "ok" if math.isfinite(I_soft) else "calibration_failed"

                records.append({
                    "mode": mode,
                    "distance_um": distance_value,
                    "Nm": nm_eff,
                    "use_ctrl": use_ctrl,
                    "total_samples": total_samples,
                    "ser_from_cache": ser_cache,
                    "I_hd_bits": I_hd,
                    "I_sym_ceiling_bits": I_sym,
                    "I_soft_bits": I_soft,
                    "soft_mi_proxy_bits_per_symbol": I_soft,
                    "capacity_soft_bits_per_s": soft_mi_proxy_bps,
                    "soft_mi_proxy_bits_per_s": soft_mi_proxy_bps,
                    "symbol_period_s": Ts_eff,
                    "mi_estimator": SOFT_MI_PROXY_ESTIMATOR,
                    "capacity_interpretation": CAPACITY_PROXY_INTERPRETATION,
                    "soft_mi_proxy_calibration_samples": int(args.samples),
                    "soft_mi_proxy_mc_samples": int(args.mc),
                    "target_ser": float(args.target_ser),
                    "isi_state_source": str(getattr(args, "isi_state", "auto")),
                    "sequence_information_rate_estimator": False,
                    "memoryless_scalar_channel_assumption": True,
                    "isi_enabled": isi_enabled,
                    "isi_sequence_capacity_valid": False,
                    "capacity_warning": (
                        "ISI enabled: scalar memoryless soft-MI proxy, not finite-memory sequence information rate."
                        if isi_enabled
                        else "Scalar memoryless soft-MI proxy, not sequence information rate."
                    ),
                    "capacity_status": capacity_status,
                    "point_index": point_idx,
                })
                existing_keys.add(key)
                if mode_bar:
                    mode_bar.update(1)
        if mode_bar:
            mode_bar.close()
        if overall_bar:
            overall_bar.update(1)

    df_out = pd.DataFrame(records)
    isi_enabled_default = bool(cfg.get("pipeline", {}).get("enable_isi", False))
    if not df_out.empty:
        if "I_soft_bits" in df_out.columns and "soft_mi_proxy_bits_per_symbol" not in df_out.columns:
            df_out["soft_mi_proxy_bits_per_symbol"] = df_out["I_soft_bits"]
        elif "I_soft_bits" in df_out.columns:
            df_out["soft_mi_proxy_bits_per_symbol"] = df_out["soft_mi_proxy_bits_per_symbol"].fillna(df_out["I_soft_bits"])
        if "capacity_soft_bits_per_s" in df_out.columns and "soft_mi_proxy_bits_per_s" not in df_out.columns:
            df_out["soft_mi_proxy_bits_per_s"] = df_out["capacity_soft_bits_per_s"]
        elif "capacity_soft_bits_per_s" in df_out.columns:
            df_out["soft_mi_proxy_bits_per_s"] = df_out["soft_mi_proxy_bits_per_s"].fillna(df_out["capacity_soft_bits_per_s"])
        for column, value in {
            "mi_estimator": SOFT_MI_PROXY_ESTIMATOR,
            "capacity_interpretation": CAPACITY_PROXY_INTERPRETATION,
            "sequence_information_rate_estimator": False,
            "memoryless_scalar_channel_assumption": True,
            "isi_enabled": isi_enabled_default,
            "isi_sequence_capacity_valid": False,
            "soft_mi_proxy_calibration_samples": int(args.samples),
            "soft_mi_proxy_mc_samples": int(args.mc),
            "target_ser": float(args.target_ser),
            "isi_state_source": str(getattr(args, "isi_state", "auto")),
        }.items():
            if column not in df_out.columns:
                df_out[column] = value
            else:
                df_out[column] = df_out[column].fillna(value)
        warning_default = (
            "ISI enabled: scalar memoryless soft-MI proxy, not finite-memory sequence information rate."
            if isi_enabled_default
            else "Scalar memoryless soft-MI proxy, not sequence information rate."
        )
        if "capacity_warning" not in df_out.columns:
            df_out["capacity_warning"] = warning_default
        else:
            df_out["capacity_warning"] = df_out["capacity_warning"].fillna(warning_default)
        if "capacity_status" not in df_out.columns:
            df_out["capacity_status"] = "ok"
        else:
            df_out["capacity_status"] = df_out["capacity_status"].fillna("ok")
    df_out = _filter_rows_for_ablation(df_out, selected_modes, args.ablation, default_ctrl)
    if df_out.empty:
        # No operating point qualified: write no table and no figure. An earlier
        # table of the same mode selection is removed, as a run with rows would
        # have replaced it, so that it cannot be read as the result of this run.
        if out_csv.exists():
            out_csv.unlink()
            print(f"[removed] {out_csv} (earlier table; this run produced no rows)")
        earlier = [
            path
            for path in (
                project_root / "results" / "data" / "capacity_bounds_table.tex",
                project_root / "results" / "figures" / "fig_capacity_all.png",
                *(project_root / "results" / "figures" / f"fig_capacity_{mode.lower()}.png" for mode in selected_modes),
            )
            if path.exists()
        ]
        for path in earlier:
            print(f"[note] {path} is left from an earlier run; it is not a result of this run.")
        pm.stop()
        print(
            f"[done] Information-retention proxy analysis complete: no operating point qualified for "
            f"{', '.join(selected_modes)} (target SER {float(args.target_ser):g}); no capacity table or figure written."
        )
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    df_out.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    print(f"[saved] {out_csv}")

    for mode in selected_modes:
        df_mode = df_out[df_out["mode"] == mode]
        _plot_capacity(df_mode, mode)

    _plot_capacity_dashboard(df_out, selected_modes)
    _write_capacity_table(df_out, selected_modes)
    pm.stop()

    print("[done] Information-retention proxy analysis complete.")


if __name__ == "__main__":
    main()

