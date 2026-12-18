#!/usr/bin/env python3
"""
Parameter sensitivity sweeps for LoD versus temperature, diffusion, and binding kinetics.

Each sweep reuses the LoD search (with resume support) so the outputs remain
consistent with the main analysis pipeline. Unless a dedicated regime study
says otherwise, one parameter family is perturbed at a time around a common
distance/Nm anchor. Temperatures are kelvin internally, diffusion coefficients
are m^2/s, binding rates use M^-1 s^-1 and s^-1, transconductance is siemens,
and capacitance is farads.

Frozen-calibration studies hold detector thresholds fixed but recompute any
noise term affected by the perturbation. Temporary point files and final CSVs
carry configuration hashes so resume cannot mix incompatible study contracts.

Outputs (per metric suffix: "", "_snr", "_ser"; mode token appended)
-------
results/data/sensitivity_T_{mode}{suffix}.csv
results/data/sensitivity_D_{mode}{suffix}.csv
results/data/sensitivity_binding_{mode}{suffix}.csv
results/data/sensitivity_device_{mode}{suffix}.csv
results/data/sensitivity_corr_{mode}{suffix}.csv
results/data/sensitivity_ctrl_regime_{mode}{suffix}.csv
results/data/sensitivity_ctrl_regime_ctrl_delta_{mode}{suffix}.csv
results/figures/fig_sensitivity_T_{mode}{suffix}.png
results/figures/fig_sensitivity_D_{mode}{suffix}.png
results/figures/fig_sensitivity_binding_kon{scale}_{mode}{suffix}.png
results/figures/fig_sensitivity_device_{mode}{suffix}.png
results/figures/fig_sensitivity_corr_{mode}{suffix}.png
results/figures/fig_sensitivity_ctrl_regime_{mode}{suffix}.png
results/figures/fig_sensitivity_ctrl_regime_ctrl_delta_{mode}{suffix}.png
"""
from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import argparse
import atexit
import copy
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Set, cast, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed

import os
import matplotlib as mpl
if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

project_root = Path(__file__).resolve().parents[2]

from analysis.common.ieee_plot_style import apply_ieee_style
from analysis.common.ui_progress import ProgressManager
from analysis.common.log_utils import setup_tee_logging
from analysis.common.config_runtime import load_processed_config
from analysis.run_final_analysis import (
    preprocess_config_full,
    calculate_dynamic_symbol_period,
    find_lod_for_ser,
    calibrate_thresholds_cached,
    run_single_instance,
    _build_freeze_snapshot,
    worker_init,
    CPU_CONFIG,
)
from analysis.services.calibration import CALIBRATION_SEED_SCHEME, disjoint_calibration_seeds
from src.pipeline import _resolve_decision_window

MetricDict = Dict[str, float]

_SEED_POOL: Optional[ProcessPoolExecutor] = None
_SEED_POOL_WORKERS = 0
_SEED_WORKERS = 1
_POINT_WORKERS = 1
_POINT_WORKER_CONTEXT: Dict[str, Any] = {}
_STAGE8_FREEZE_SNAPSHOTS: Dict[bool, Dict[str, Any]] = {}


def _metric_suffix(metric: str) -> str:
    return "" if metric == "lod" else f"_{metric}"


def _mode_suffix(cfg: Dict[str, Any]) -> str:
    mode = str(cfg.get("pipeline", {}).get("modulation", "")).strip().lower()
    return f"_{mode}" if mode else ""


def _file_suffix(cfg: Dict[str, Any], metric: str) -> str:
    return f"{_mode_suffix(cfg)}{_metric_suffix(metric)}"


def _resolve_stage8_freeze_snapshot(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    analysis_cfg = cfg.get("analysis", {})
    if not isinstance(analysis_cfg, dict) or not bool(analysis_cfg.get("freeze_calibration", False)):
        return None
    snapshot_map = cfg.get("_stage8_freeze_snapshots")
    if not isinstance(snapshot_map, dict) or not snapshot_map:
        snapshot_map = _STAGE8_FREEZE_SNAPSHOTS
    use_ctrl = bool(cfg.get("pipeline", {}).get("use_control_channel", True))
    snapshot = snapshot_map.get(bool(use_ctrl))
    return snapshot if isinstance(snapshot, dict) and snapshot else None


def _build_stage8_freeze_snapshots(
    base_cfg: Dict[str, Any],
    anchor_distance: int,
    nm_anchor: float,
    ctrl_states: Sequence[bool],
    detector_mode: Optional[str],
    seeds: Sequence[int],
) -> Dict[bool, Dict[str, Any]]:
    snapshots: Dict[bool, Dict[str, Any]] = {}
    # Frozen thresholds are fitted on records that share no seed ID with the evaluation records.
    cal_seeds = disjoint_calibration_seeds(seeds, max(6, len(seeds)))
    for use_ctrl in ctrl_states:
        cfg_snap = copy.deepcopy(base_cfg)
        cfg_snap.setdefault("pipeline", {})
        cfg_snap["pipeline"]["use_control_channel"] = bool(use_ctrl)
        _apply_sensitivity_overrides(cfg_snap, detector_mode, freeze_calibration=True)
        # Stage-8 freeze snapshots should calibrate using the evaluation window policy.
        cfg_snap["_cal_use_policy_window"] = True
        cfg_snap["pipeline"]["distance_um"] = anchor_distance
        Ts = float(base_cfg["pipeline"].get("symbol_period_s", float("nan")))
        if math.isfinite(Ts) and Ts > 0:
            cfg_snap["pipeline"]["symbol_period_s"] = Ts
            _resolve_detection_window(cfg_snap, Ts)
        # Calibrate frozen thresholds at the anchor amplitude, not the config default.
        if math.isfinite(nm_anchor) and nm_anchor > 0:
            _warm_start(cfg_snap, nm_anchor)
        snapshot = _build_freeze_snapshot(
            cfg_snap,
            "pipeline.distance_um",
            anchor_distance,
            cal_seeds,
            recalibrate=False,
        )
        if snapshot:
            # Stage 8 freezes thresholds only; noise must be recomputed per sweep point.
            snapshot["freeze_noise"] = False
            snapshots[bool(use_ctrl)] = snapshot
        else:
            print(f"[warn] Freeze snapshot unavailable for CTRL={'on' if use_ctrl else 'off'}; proceeding without freeze.")
    return snapshots


def _inject_thresholds(cfg: Dict[str, Any], thresholds: Dict[str, Any], allow_noise_keys: bool = True) -> None:
    for key, value in thresholds.items():
        if key is None:
            continue
        if isinstance(key, str) and key.startswith("noise."):
            if not allow_noise_keys:
                continue
            _, sub = key.split(".", 1)
            cfg.setdefault("noise", {})[sub] = value
        else:
            cfg.setdefault("pipeline", {})[key] = value


def _nan_metric_dict() -> MetricDict:
    return {
        "snr_db": float("nan"),
        "snr_q_db": float("nan"),
        "snr_i_db": float("nan"),
        "delta_Q_diff": float("nan"),
        "delta_I_diff": float("nan"),
        "delta_over_sigma_Q": float("nan"),
        "delta_over_sigma_I": float("nan"),
        "sigma_Q_diff": float("nan"),
        "sigma_I_diff": float("nan"),
        "sigma_Q_diff_post": float("nan"),
        "sigma_I_diff_post": float("nan"),
        "sigma_Q_diff_mosk_used": float("nan"),
        "snr_mosk_db_actual": float("nan"),
        "snr_mosk_lin_actual": float("nan"),
        "delta_mosk": float("nan"),
        "sigma_mosk_pool": float("nan"),
        "dprime_mosk": float("nan"),
        "n_mosk_a": float("nan"),
        "n_mosk_b": float("nan"),
        "snr_amp_db_actual": float("nan"),
        "snr_amp_lin_actual": float("nan"),
        "delta_amp": float("nan"),
        "sigma_amp_pool": float("nan"),
        "dprime_amp": float("nan"),
        "n_amp_a": float("nan"),
        "n_amp_b": float("nan"),
        "dprime_amp_da": float("nan"),
        "dprime_amp_sero": float("nan"),
        "snr_amp_da_db_actual": float("nan"),
        "snr_amp_sero_db_actual": float("nan"),
        "delta_amp_da": float("nan"),
        "sigma_amp_da_pool": float("nan"),
        "n_amp_da0": float("nan"),
        "n_amp_da1": float("nan"),
        "delta_amp_sero": float("nan"),
        "sigma_amp_sero_pool": float("nan"),
        "n_amp_sero0": float("nan"),
        "n_amp_sero1": float("nan"),
        "ber_mosk": float("nan"),
        "ber_amp": float("nan"),
        "snr_q_db_actual": float("nan"),
        "snr_i_db_actual": float("nan"),
        "delta_Q_diff_actual": float("nan"),
        "delta_I_diff_actual": float("nan"),
        "delta_over_sigma_Q_actual": float("nan"),
        "delta_over_sigma_I_actual": float("nan"),
        "sigma_Q_diff_actual": float("nan"),
        "sigma_I_diff_actual": float("nan"),
        "rho_signal_ctrl_used_mean": float("nan"),
        "rho_signal_ctrl_used_std": float("nan"),
        "rho_signal_ctrl_used_median": float("nan"),
        "rho_signal_ctrl_measured_mean": float("nan"),
        "rho_signal_ctrl_measured_std": float("nan"),
        "rho_signal_ctrl_measured_median": float("nan"),
        "rho_cc_used_mean": float("nan"),
        "rho_cc_used_std": float("nan"),
        "rho_cc_measured_mean": float("nan"),
        "rho_cc_measured_std": float("nan"),
        "ser_eval": float("nan"),
    }


def _resolve_seed_workers(requested: int) -> int:
    if requested and requested > 0:
        return max(1, int(requested))
    if CPU_CONFIG and isinstance(CPU_CONFIG, dict):
        try:
            return max(1, int(CPU_CONFIG.get("total_p_threads", 1)))
        except Exception:
            pass
    return 1


def _resolve_point_workers(requested: int) -> int:
    if requested == 0:
        if CPU_CONFIG and isinstance(CPU_CONFIG, dict):
            try:
                return max(1, int(CPU_CONFIG.get("total_p_threads", 1)))
            except Exception:
                return 1
        return 1
    if requested and requested > 0:
        return max(1, int(requested))
    return 1


def _point_worker_init(context: Dict[str, Any]) -> None:
    global _POINT_WORKER_CONTEXT, _SEED_WORKERS
    _POINT_WORKER_CONTEXT = context
    _SEED_WORKERS = 1
    try:
        worker_init()
    except Exception as exc:
        print(f"[warn] Point worker affinity init failed ({exc})")


def _temp_dir() -> Path:
    return project_root / "results" / "data" / ".tmp_sensitivity"


def _temp_prefix(axis: str, suffix: str, run_tag: Optional[str]) -> str:
    safe_tag = run_tag or "run"
    return f"sensitivity_{axis}{suffix}_{safe_tag}"


def _append_temp_row(temp_dir: Path, prefix: str, row: Dict[str, Any]) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    path = temp_dir / f"{prefix}_pid{pid}.csv"
    df = pd.DataFrame([row])
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)


def _merge_temp_rows(out_csv: Path, temp_dir: Path, prefix: str, subset_keys: Sequence[str]) -> pd.DataFrame:
    temp_paths = sorted(temp_dir.glob(f"{prefix}_pid*.csv")) if temp_dir.exists() else []
    if out_csv.exists():
        try:
            df_existing = pd.read_csv(out_csv)
        except Exception:
            df_existing = pd.DataFrame()
    else:
        df_existing = pd.DataFrame()

    if not temp_paths:
        return df_existing

    temp_frames: List[pd.DataFrame] = []
    for path in temp_paths:
        try:
            df_temp = pd.read_csv(path)
        except Exception:
            continue
        if not df_temp.empty:
            temp_frames.append(df_temp)

    if temp_frames:
        combined = pd.concat([df_existing] + temp_frames, ignore_index=True)
        if not combined.empty:
            combined = combined.drop_duplicates(subset=list(subset_keys), keep="last")
        _save_csv_atomic(combined, out_csv)
        for path in temp_paths:
            try:
                path.unlink()
            except Exception:
                pass
        return combined
    return df_existing


def _seed_worker(cfg: Dict[str, Any], seed: int) -> Optional[Dict[str, Any]]:
    return run_single_instance(cfg, int(seed), attach_isi_meta=True)


def _get_seed_pool(max_workers: int) -> Optional[ProcessPoolExecutor]:
    global _SEED_POOL, _SEED_POOL_WORKERS
    if max_workers <= 1:
        return None
    if _SEED_POOL is not None and _SEED_POOL_WORKERS == max_workers:
        return _SEED_POOL
    if _SEED_POOL is not None:
        try:
            _SEED_POOL.shutdown(wait=True)
        except Exception:
            pass
    try:
        _SEED_POOL = ProcessPoolExecutor(max_workers=max_workers, initializer=worker_init)
    except Exception as exc:
        print(f"[warn] Seed pool init failed ({exc}); retrying without affinity")
        _SEED_POOL = ProcessPoolExecutor(max_workers=max_workers)
    _SEED_POOL_WORKERS = max_workers
    return _SEED_POOL


def _shutdown_seed_pool() -> None:
    global _SEED_POOL
    if _SEED_POOL is None:
        return
    try:
        _SEED_POOL.shutdown(wait=True)
    except Exception:
        pass
    _SEED_POOL = None


atexit.register(_shutdown_seed_pool)


def _hash_config(cfg: Dict[str, Any]) -> str:
    try:
        payload = json.dumps(cfg, sort_keys=True, default=str)
    except Exception:
        payload = json.dumps(str(cfg), sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _build_run_tag(
    base_cfg: Dict[str, Any],
    anchor_distance_um: float,
    nm_anchor: float,
    anchor_ctrl: bool,
    args: argparse.Namespace,
) -> str:
    fingerprint = {
        "mode_name": str(base_cfg.get("pipeline", {}).get("modulation", "")),
        "anchor_distance_um": float(anchor_distance_um),
        "nm_anchor": float(nm_anchor),
        "anchor_ctrl": bool(anchor_ctrl),
        "metric": str(getattr(args, "metric", "")),
        "detector_mode": getattr(args, "detector_mode", None),
        "seeds": int(getattr(args, "seeds", 0)),
        "target_ser": float(getattr(args, "target_ser", 0.0)),
        "cfg_hash": _hash_config(base_cfg),
        "calibration_seed_scheme": CALIBRATION_SEED_SCHEME,
        # Frozen and per-point thresholds give different rows; they never share a tag.
        "freeze_calibration": bool(getattr(args, "freeze_calibration", False)),
    }
    token = json.dumps(fingerprint, sort_keys=True, default=str)
    return hashlib.sha1(token.encode("utf-8")).hexdigest()[:10]


def _snr_from_ratio(ratio: float) -> float:
    if not math.isfinite(ratio) or ratio == 0.0:
        return float("nan")
    return 10.0 * math.log10(ratio * ratio)


def _snr_from_two_lists(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    arr_a = arr_a[np.isfinite(arr_a)]
    arr_b = arr_b[np.isfinite(arr_b)]
    n_a = int(arr_a.size)
    n_b = int(arr_b.size)
    if n_a == 0 or n_b == 0:
        return {
            "delta": float("nan"),
            "sigma_a": float("nan"),
            "sigma_b": float("nan"),
            "sigma_pool": float("nan"),
            "snr_lin": float("nan"),
            "snr_db": float("nan"),
            "dprime": float("nan"),
            "n_a": float(n_a),
            "n_b": float(n_b),
        }
    mu_a = float(np.mean(arr_a))
    mu_b = float(np.mean(arr_b))
    sigma_a = float(np.std(arr_a, ddof=1)) if n_a > 1 else 0.0
    sigma_b = float(np.std(arr_b, ddof=1)) if n_b > 1 else 0.0
    delta = float(mu_a - mu_b)
    var_sum = sigma_a * sigma_a + sigma_b * sigma_b
    snr_lin = (delta * delta) / var_sum if var_sum > 0 else 0.0
    snr_db = 10.0 * math.log10(max(snr_lin, 1e-30))
    var_pool = 0.5 * var_sum
    dprime = abs(delta) / math.sqrt(max(var_pool, 1e-30))
    return {
        "delta": delta,
        "sigma_a": sigma_a,
        "sigma_b": sigma_b,
        "sigma_pool": float(var_pool),
        "snr_lin": float(snr_lin),
        "snr_db": float(snr_db),
        "dprime": float(dprime),
        "n_a": float(n_a),
        "n_b": float(n_b),
    }


def _aggregate_results(cfg: Dict[str, Any], results: List[Dict[str, Any]]) -> MetricDict:
    metrics = _nan_metric_dict()
    if not results:
        return metrics

    total_symbols = 0.0
    total_errors = 0.0
    mosk_a: List[float] = []
    mosk_b: List[float] = []
    amp_a: List[float] = []
    amp_b: List[float] = []
    charge_da_all: List[float] = []
    charge_sero_all: List[float] = []
    current_da_all: List[float] = []
    current_sero_all: List[float] = []
    noise_charge_sigmas: List[float] = []
    noise_current_sigmas: List[float] = []
    mosk_charge_sigmas_used: List[float] = []
    rho_signal_ctrl_used_vals: List[float] = []
    rho_signal_ctrl_measured_vals: List[float] = []
    rho_cc_used_vals: List[float] = []
    rho_cc_measured_vals: List[float] = []
    hybrid_amp_acc: Dict[Tuple[str, int], Dict[str, float]] = {}
    mosk_err_sum = 0
    mosk_total_sum = 0
    amp_err_sum = 0
    amp_total_sum = 0
    modulation = str(cfg.get("pipeline", {}).get("modulation", "")).lower()
    is_hybrid = modulation == "hybrid"

    def _append_finite(target: List[float], value: Any) -> None:
        try:
            val = float(value)
        except Exception:
            return
        if math.isfinite(val):
            target.append(val)

    def _merge_amp_summary(
        acc: Dict[Tuple[str, int], Dict[str, float]],
        key: Tuple[str, int],
        payload: Mapping[str, Any],
    ) -> None:
        try:
            n2 = int(float(payload.get("count", 0)))
        except Exception:
            return
        if n2 <= 0:
            return
        try:
            mean2 = float(payload.get("mean", float("nan")))
        except Exception:
            return
        try:
            var2 = float(payload.get("var", float("nan")))
        except Exception:
            var2 = float("nan")
        if not math.isfinite(mean2):
            return
        if not math.isfinite(var2):
            var2 = 0.0
        m2_2 = var2 * (n2 - 1) if n2 > 1 else 0.0

        entry = acc.get(key)
        if entry is None or entry.get("n", 0) <= 0:
            acc[key] = {"n": n2, "mean": mean2, "m2": m2_2}
            return

        n1 = float(entry["n"])
        mean1 = float(entry["mean"])
        m2_1 = float(entry["m2"])
        total = n1 + n2
        if total <= 0:
            return
        delta = mean2 - mean1
        mean = mean1 + delta * (n2 / total)
        m2 = m2_1 + m2_2 + delta * delta * (n1 * n2 / total)
        entry["n"] = total
        entry["mean"] = mean
        entry["m2"] = m2

    def _seed_rho_cc_measured(res: Dict[str, Any]) -> float:
        q_da_vals: List[float] = []
        q_sero_vals: List[float] = []
        sym_vals: List[int] = []

        aux_q = res.get("aux_q")
        symbols_tx = res.get("symbols_tx", res.get("tx_symbols"))
        if isinstance(aux_q, list) and isinstance(symbols_tx, list):
            n = min(len(aux_q), len(symbols_tx))
            for i in range(n):
                pair = aux_q[i]
                if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                    continue
                try:
                    q_da_vals.append(float(pair[0]))
                    q_sero_vals.append(float(pair[1]))
                    sym_vals.append(int(symbols_tx[i]))
                except Exception:
                    continue
        else:
            const_pts = res.get("constellation_points")
            if isinstance(const_pts, list):
                for pt in const_pts:
                    if not isinstance(pt, dict):
                        continue
                    try:
                        symbol_value = pt.get("symbol_tx", pt.get("symbol", -1))
                        if symbol_value is None:
                            continue
                        q_da_vals.append(float(pt.get("q_da", float("nan"))))
                        q_sero_vals.append(float(pt.get("q_sero", float("nan"))))
                        sym_vals.append(int(symbol_value))
                    except Exception:
                        continue

        if len(q_da_vals) < 3 or len(q_sero_vals) < 3 or len(sym_vals) < 3:
            return float("nan")

        q_da_arr = np.asarray(q_da_vals, dtype=float)
        q_sero_arr = np.asarray(q_sero_vals, dtype=float)
        sym_arr = np.asarray(sym_vals, dtype=int)
        if q_da_arr.size != q_sero_arr.size or q_da_arr.size != sym_arr.size:
            n = min(q_da_arr.size, q_sero_arr.size, sym_arr.size)
            q_da_arr = q_da_arr[:n]
            q_sero_arr = q_sero_arr[:n]
            sym_arr = sym_arr[:n]
        if q_da_arr.size < 3:
            return float("nan")

        resid_da = np.empty_like(q_da_arr)
        resid_sero = np.empty_like(q_sero_arr)
        for sym in np.unique(sym_arr):
            mask = sym_arr == sym
            if not np.any(mask):
                continue
            mean_da = float(np.mean(q_da_arr[mask]))
            mean_sero = float(np.mean(q_sero_arr[mask]))
            resid_da[mask] = q_da_arr[mask] - mean_da
            resid_sero[mask] = q_sero_arr[mask] - mean_sero

        finite_mask = np.isfinite(resid_da) & np.isfinite(resid_sero)
        if finite_mask.sum() < 3:
            return float("nan")
        resid_da = resid_da[finite_mask]
        resid_sero = resid_sero[finite_mask]
        if resid_da.size < 3:
            return float("nan")
        if np.std(resid_da, ddof=1) <= 0 or np.std(resid_sero, ddof=1) <= 0:
            return float("nan")
        try:
            return float(np.corrcoef(resid_da, resid_sero)[0, 1])
        except Exception:
            return float("nan")

    for res in results:
        seq_len = float(res.get("sequence_length", cfg["pipeline"].get("sequence_length", 0)))
        ser_val = res.get("ser", res.get("SER", float("nan")))
        errors = res.get("errors", float("nan"))
        if not math.isfinite(errors) and math.isfinite(ser_val) and seq_len > 0:
            errors = float(ser_val) * seq_len
        if math.isfinite(errors):
            total_errors += float(errors)
        if math.isfinite(seq_len):
            total_symbols += float(seq_len)

        mosk_a.extend([float(x) for x in res.get("stats_da", [])])
        mosk_b.extend([float(x) for x in res.get("stats_sero", [])])
        if "amp_stats_a" in res and "amp_stats_b" in res:
            amp_a.extend([float(x) for x in res.get("amp_stats_a", [])])
            amp_b.extend([float(x) for x in res.get("amp_stats_b", [])])
        elif "stats_a" in res and "stats_b" in res:
            amp_a.extend([float(x) for x in res.get("stats_a", [])])
            amp_b.extend([float(x) for x in res.get("stats_b", [])])
        else:
            csk_levels = res.get("stats_csk_levels", [])
            if isinstance(csk_levels, list) and len(csk_levels) >= 2:
                amp_a.extend([float(x) for x in csk_levels[0]])
                amp_b.extend([float(x) for x in csk_levels[-1]])

        amp_summary = res.get("hybrid_amp_stats")
        if isinstance(amp_summary, dict):
            for key_raw, payload in amp_summary.items():
                if not isinstance(payload, dict):
                    continue
                try:
                    mol_label, amp_token = str(key_raw).split("_", 1)
                    amp_idx = int(amp_token)
                except (ValueError, TypeError):
                    continue
                mol_norm = mol_label.upper()
                if mol_norm not in ("DA", "SERO"):
                    continue
                if amp_idx not in (0, 1):
                    continue
                _merge_amp_summary(hybrid_amp_acc, (mol_norm, amp_idx), payload)

        charge_da_all.extend([float(x) for x in res.get("stats_charge_da", [])])
        charge_sero_all.extend([float(x) for x in res.get("stats_charge_sero", [])])
        current_da_all.extend([float(x) for x in res.get("stats_current_da", [])])
        current_sero_all.extend([float(x) for x in res.get("stats_current_sero", [])])
        det_win = float(res.get("decision_window_s", cfg["detection"].get("decision_window_s", float("nan"))))
        sigma_charge = float(res.get("noise_sigma_I_diff", float("nan")))
        if not math.isfinite(sigma_charge):
            sigma_charge = float(res.get("noise_sigma_diff_charge", float("nan")))

        sigma_measured = float(res.get("noise_sigma_I_diff_measured", float("nan")))
        if not math.isfinite(sigma_measured):
            sigma_measured = float(res.get("noise_sigma_diff_charge_measured", float("nan")))
        if not math.isfinite(sigma_measured):
            sigma_current_measured = float(res.get("noise_sigma_diff_current_measured", float("nan")))
            if math.isfinite(sigma_current_measured) and math.isfinite(det_win) and det_win > 0:
                sigma_measured = sigma_current_measured * det_win
        if math.isfinite(sigma_measured):
            sigma_charge = sigma_measured

        noise_charge_sigmas.append(sigma_charge)
        sigma_mosk_used = float(res.get("mosk_sigma_diff_used", float("nan")))
        if not math.isfinite(sigma_mosk_used):
            sigma_mosk_used = sigma_charge
        mosk_charge_sigmas_used.append(sigma_mosk_used)
        sigma_current = float("nan")
        if math.isfinite(det_win) and det_win > 0 and math.isfinite(sigma_charge):
            sigma_current = sigma_charge / det_win
        noise_current_sigmas.append(sigma_current)

        _append_finite(rho_signal_ctrl_used_vals, res.get("rho_signal_ctrl_used", res.get("rho_signal_ctrl", float("nan"))))
        _append_finite(rho_signal_ctrl_measured_vals, res.get("rho_signal_ctrl_measured", float("nan")))
        _append_finite(rho_cc_used_vals, res.get("rho_cc_used", float("nan")))
        seed_rho_cc = _seed_rho_cc_measured(res)
        if math.isfinite(seed_rho_cc):
            rho_cc_measured_vals.append(float(seed_rho_cc))
        else:
            _append_finite(rho_cc_measured_vals, res.get("rho_cc_measured", res.get("noise_rho_measured", float("nan"))))

        if is_hybrid:
            errs = res.get("subsymbol_errors", {})
            if isinstance(errs, dict):
                try:
                    mosk_err_sum += int(errs.get("mosk", 0) or 0)
                except Exception:
                    pass
                try:
                    # Hybrid uses 'csk' to track amplitude-bit errors after MoSK passes.
                    amp_err_sum += int(errs.get("csk", 0) or 0)
                except Exception:
                    pass
            try:
                mosk_total_sum += int(seq_len) if seq_len and seq_len > 0 else 0
            except Exception:
                pass
            try:
                amp_total_sum += int(res.get("n_mosk_correct", 0) or 0)
            except Exception:
                pass

    ser_eval = float("nan")
    if total_symbols > 0:
        ser_eval = max(0.0, min(1.0, total_errors / total_symbols))

    mosk_stats = _snr_from_two_lists(mosk_a, mosk_b)
    amp_stats = _snr_from_two_lists(amp_a, amp_b)
    snr_amp_db_actual = amp_stats["snr_db"]
    snr_amp_lin_actual = amp_stats["snr_lin"]
    delta_amp = amp_stats["delta"]
    sigma_amp_pool = amp_stats["sigma_pool"]
    dprime_amp = amp_stats["dprime"]
    n_amp_a = amp_stats["n_a"]
    n_amp_b = amp_stats["n_b"]

    def _amp_summary_for_mol(mol: str) -> Dict[str, float]:
        entry0 = hybrid_amp_acc.get((mol, 0))
        entry1 = hybrid_amp_acc.get((mol, 1))
        if not entry0 or not entry1:
            return {
                "delta": float("nan"),
                "sigma_pool": float("nan"),
                "dprime": float("nan"),
                "snr_db": float("nan"),
                "snr_lin": float("nan"),
                "n0": float("nan"),
                "n1": float("nan"),
            }
        n0 = float(entry0.get("n", 0.0))
        n1 = float(entry1.get("n", 0.0))
        mean0 = float(entry0.get("mean", float("nan")))
        mean1 = float(entry1.get("mean", float("nan")))
        m2_0 = float(entry0.get("m2", 0.0))
        m2_1 = float(entry1.get("m2", 0.0))
        var0 = m2_0 / (n0 - 1.0) if n0 > 1 else 0.0
        var1 = m2_1 / (n1 - 1.0) if n1 > 1 else 0.0
        if not (math.isfinite(mean0) and math.isfinite(mean1)):
            return {
                "delta": float("nan"),
                "sigma_pool": float("nan"),
                "dprime": float("nan"),
                "snr_db": float("nan"),
                "snr_lin": float("nan"),
                "n0": n0,
                "n1": n1,
            }
        sigma_pool = math.sqrt(max(0.5 * (var0 + var1), 0.0))
        delta = float(mean1 - mean0)
        denom = sigma_pool if sigma_pool > 0 else 1e-30
        dprime = delta / denom
        snr_lin = dprime * dprime
        snr_db = 10.0 * math.log10(max(snr_lin, 1e-30))
        return {
            "delta": delta,
            "sigma_pool": sigma_pool,
            "dprime": dprime,
            "snr_db": snr_db,
            "snr_lin": snr_lin,
            "n0": n0,
            "n1": n1,
        }

    amp_da = _amp_summary_for_mol("DA")
    amp_sero = _amp_summary_for_mol("SERO")
    dprime_amp_da = amp_da["dprime"]
    dprime_amp_sero = amp_sero["dprime"]
    snr_amp_da_db_actual = amp_da["snr_db"]
    snr_amp_sero_db_actual = amp_sero["snr_db"]
    delta_amp_da = amp_da["delta"]
    sigma_amp_da_pool = amp_da["sigma_pool"]
    n_amp_da0 = amp_da["n0"]
    n_amp_da1 = amp_da["n1"]
    delta_amp_sero = amp_sero["delta"]
    sigma_amp_sero_pool = amp_sero["sigma_pool"]
    n_amp_sero0 = amp_sero["n0"]
    n_amp_sero1 = amp_sero["n1"]

    worst_amp = None
    if math.isfinite(dprime_amp_da):
        worst_amp = ("DA", abs(dprime_amp_da), amp_da)
    if math.isfinite(dprime_amp_sero):
        if worst_amp is None or abs(dprime_amp_sero) < worst_amp[1]:
            worst_amp = ("SERO", abs(dprime_amp_sero), amp_sero)
    if worst_amp is not None:
        chosen = worst_amp[2]
        dprime_amp = float(chosen["dprime"])
        snr_amp_db_actual = float(chosen["snr_db"])
        snr_amp_lin_actual = float(chosen["snr_lin"])
        delta_amp = float(chosen["delta"])
        sigma_amp_pool = float(chosen["sigma_pool"])
        n_amp_a = float(chosen["n0"])
        n_amp_b = float(chosen["n1"])

    mean_charge_da = float(np.nanmean(charge_da_all)) if charge_da_all else float("nan")
    mean_charge_sero = float(np.nanmean(charge_sero_all)) if charge_sero_all else float("nan")
    mean_current_da = float(np.nanmean(current_da_all)) if current_da_all else float("nan")
    mean_current_sero = float(np.nanmean(current_sero_all)) if current_sero_all else float("nan")

    delta_q_diff = float("nan")
    if np.isfinite(mean_charge_da) and np.isfinite(mean_charge_sero):
        delta_q_diff = float(mean_charge_da - mean_charge_sero)

    delta_i_diff = float("nan")
    if np.isfinite(mean_current_da) and np.isfinite(mean_current_sero):
        delta_i_diff = float(mean_current_da - mean_current_sero)

    actual_q_stats = _snr_from_two_lists(charge_da_all, charge_sero_all)
    actual_i_stats = _snr_from_two_lists(current_da_all, current_sero_all)
    sigma_q_actual = float("nan")
    if math.isfinite(actual_q_stats["sigma_pool"]) and actual_q_stats["sigma_pool"] >= 0:
        sigma_q_actual = math.sqrt(max(actual_q_stats["sigma_pool"], 0.0))
    sigma_i_actual = float("nan")
    if math.isfinite(actual_i_stats["sigma_pool"]) and actual_i_stats["sigma_pool"] >= 0:
        sigma_i_actual = math.sqrt(max(actual_i_stats["sigma_pool"], 0.0))
    delta_over_sigma_q_actual = float("nan")
    if math.isfinite(actual_q_stats["delta"]) and math.isfinite(sigma_q_actual) and sigma_q_actual > 0:
        delta_over_sigma_q_actual = float(actual_q_stats["delta"] / sigma_q_actual)
    delta_over_sigma_i_actual = float("nan")
    if math.isfinite(actual_i_stats["delta"]) and math.isfinite(sigma_i_actual) and sigma_i_actual > 0:
        delta_over_sigma_i_actual = float(actual_i_stats["delta"] / sigma_i_actual)

    sigma_q = float(np.nanmedian(np.asarray(noise_charge_sigmas, dtype=float))) if noise_charge_sigmas else float("nan")
    sigma_i = float(np.nanmedian(np.asarray(noise_current_sigmas, dtype=float))) if noise_current_sigmas else float("nan")
    sigma_q_mosk_used = (
        float(np.nanmedian(np.asarray(mosk_charge_sigmas_used, dtype=float))) if mosk_charge_sigmas_used else float("nan")
    )
    if not math.isfinite(sigma_q_mosk_used):
        sigma_q_mosk_used = sigma_q

    delta_over_sigma_q = float("nan")
    if np.isfinite(delta_q_diff) and np.isfinite(sigma_q_mosk_used) and sigma_q_mosk_used > 0:
        delta_over_sigma_q = float(delta_q_diff / sigma_q_mosk_used)

    delta_over_sigma_i = float("nan")
    if np.isfinite(delta_i_diff) and np.isfinite(sigma_i) and sigma_i > 0:
        delta_over_sigma_i = float(delta_i_diff / sigma_i)

    def _summary_stats(values: Sequence[float]) -> Tuple[float, float, float]:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan"), float("nan"), float("nan")
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else float("nan")
        median = float(np.median(arr))
        return mean, std, median

    rho_signal_ctrl_used_mean, rho_signal_ctrl_used_std, rho_signal_ctrl_used_median = _summary_stats(rho_signal_ctrl_used_vals)
    rho_signal_ctrl_measured_mean, rho_signal_ctrl_measured_std, rho_signal_ctrl_measured_median = _summary_stats(
        rho_signal_ctrl_measured_vals
    )
    rho_cc_used_mean, rho_cc_used_std, _ = _summary_stats(rho_cc_used_vals)
    rho_cc_measured_mean, rho_cc_measured_std, _ = _summary_stats(rho_cc_measured_vals)
    ber_mosk = float(mosk_err_sum / mosk_total_sum) if mosk_total_sum > 0 else float("nan")
    ber_amp = float(amp_err_sum / amp_total_sum) if amp_total_sum > 0 else float("nan")

    metrics.update(
        {
            # snr_db tracks the MoSK-stat SNR (Hybrid uses MoSK bit stats here).
            "snr_db": mosk_stats["snr_db"],
            "snr_q_db": _snr_from_ratio(delta_over_sigma_q),
            "snr_i_db": _snr_from_ratio(delta_over_sigma_i),
            "delta_Q_diff": delta_q_diff,
            "delta_I_diff": delta_i_diff,
            "delta_over_sigma_Q": delta_over_sigma_q,
            "delta_over_sigma_I": delta_over_sigma_i,
            "sigma_Q_diff": sigma_q_mosk_used,
            "sigma_I_diff": sigma_i,
            "sigma_Q_diff_post": sigma_q,
            "sigma_I_diff_post": sigma_i,
            "sigma_Q_diff_mosk_used": sigma_q_mosk_used,
            "snr_mosk_db_actual": mosk_stats["snr_db"],
            "snr_mosk_lin_actual": mosk_stats["snr_lin"],
            "delta_mosk": mosk_stats["delta"],
            "sigma_mosk_pool": mosk_stats["sigma_pool"],
            "dprime_mosk": mosk_stats["dprime"],
            "n_mosk_a": mosk_stats["n_a"],
            "n_mosk_b": mosk_stats["n_b"],
            "snr_amp_db_actual": snr_amp_db_actual,
            "snr_amp_lin_actual": snr_amp_lin_actual,
            "delta_amp": delta_amp,
            "sigma_amp_pool": sigma_amp_pool,
            "dprime_amp": dprime_amp,
            "n_amp_a": n_amp_a,
            "n_amp_b": n_amp_b,
            "dprime_amp_da": dprime_amp_da,
            "dprime_amp_sero": dprime_amp_sero,
            "snr_amp_da_db_actual": snr_amp_da_db_actual,
            "snr_amp_sero_db_actual": snr_amp_sero_db_actual,
            "delta_amp_da": delta_amp_da,
            "sigma_amp_da_pool": sigma_amp_da_pool,
            "n_amp_da0": n_amp_da0,
            "n_amp_da1": n_amp_da1,
            "delta_amp_sero": delta_amp_sero,
            "sigma_amp_sero_pool": sigma_amp_sero_pool,
            "n_amp_sero0": n_amp_sero0,
            "n_amp_sero1": n_amp_sero1,
            "snr_q_db_actual": actual_q_stats["snr_db"],
            "snr_i_db_actual": actual_i_stats["snr_db"],
            "delta_Q_diff_actual": actual_q_stats["delta"],
            "delta_I_diff_actual": actual_i_stats["delta"],
            "delta_over_sigma_Q_actual": delta_over_sigma_q_actual,
            "delta_over_sigma_I_actual": delta_over_sigma_i_actual,
            "sigma_Q_diff_actual": sigma_q_actual,
            "sigma_I_diff_actual": sigma_i_actual,
            "rho_signal_ctrl_used_mean": rho_signal_ctrl_used_mean,
            "rho_signal_ctrl_used_std": rho_signal_ctrl_used_std,
            "rho_signal_ctrl_used_median": rho_signal_ctrl_used_median,
            "rho_signal_ctrl_measured_mean": rho_signal_ctrl_measured_mean,
            "rho_signal_ctrl_measured_std": rho_signal_ctrl_measured_std,
            "rho_signal_ctrl_measured_median": rho_signal_ctrl_measured_median,
            "rho_cc_used_mean": rho_cc_used_mean,
            "rho_cc_used_std": rho_cc_used_std,
            "rho_cc_measured_mean": rho_cc_measured_mean,
            "rho_cc_measured_std": rho_cc_measured_std,
            "ser_eval": ser_eval,
            "ber_mosk": ber_mosk,
            "ber_amp": ber_amp,
        }
    )
    return metrics


def _augment_row_common(row: Dict[str, Any], cfg: Dict[str, Any], run_tag: str) -> Dict[str, Any]:
    enriched = dict(row)
    enriched["run_tag"] = run_tag
    distance_val = enriched.get("distance_um", cfg.get("pipeline", {}).get("distance_um"))
    try:
        if distance_val is not None:
            enriched["distance_um"] = float(distance_val)
    except Exception:
        pass

    modulation = str(cfg.get("pipeline", {}).get("modulation", "MoSK"))
    if modulation == "MoSK":
        bits_per_symbol = 1.0
    elif modulation == "CSK":
        levels = int(cfg.get("pipeline", {}).get("csk_levels", 4))
        bits_per_symbol = float(math.log2(max(levels, 2)))
    else:
        bits_per_symbol = 2.0
    enriched["bits_per_symbol"] = bits_per_symbol

    Ts_val = enriched.get("symbol_period_s", cfg.get("pipeline", {}).get("symbol_period_s", float("nan")))
    try:
        Ts_float = float(Ts_val)
    except Exception:
        Ts_float = float("nan")
    enriched["bitrate_bps"] = bits_per_symbol / Ts_float if (math.isfinite(Ts_float) and Ts_float > 0) else float("nan")
    noise_cfg = cfg.get("noise", {})
    rho_pre_cfg = noise_cfg.get("rho_corr", noise_cfg.get("rho_correlated", float("nan")))
    rho_post_cfg = noise_cfg.get("rho_between_channels_after_ctrl", float("nan"))
    try:
        enriched["rho_pre_cfg"] = float(rho_pre_cfg)
    except Exception:
        enriched["rho_pre_cfg"] = float("nan")
    try:
        enriched["rho_post_cfg"] = float(rho_post_cfg)
    except Exception:
        enriched["rho_post_cfg"] = float("nan")

    pipeline_cfg = cfg.get("pipeline", {})
    try:
        enriched["sequence_length"] = float(pipeline_cfg.get("sequence_length", float("nan")))
    except Exception:
        enriched["sequence_length"] = float("nan")
    meta = cfg.get("analysis", {}).get("stage8_meta", {})
    if isinstance(meta, dict):
        for key in (
            "metric",
            "target_ser",
            "seed_count",
            "seeds_list_hash",
            "freeze_calibration",
            "resume",
            "nm_anchor_used",
            "nm_anchor_source",
            "nm_anchor_ser_before",
        ):
            if key in meta:
                enriched[key] = meta[key]
    enriched["timestamp_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    return enriched


def _collect_metric_profile(cfg: Dict[str, Any], seeds: Sequence[int]) -> MetricDict:
    cfg_eval = copy.deepcopy(cfg)
    metrics = _nan_metric_dict()
    if not seeds:
        return metrics
    cfg_eval.setdefault("pipeline", {})
    cfg_eval.setdefault("detection", {})
    freeze_snapshot = _resolve_stage8_freeze_snapshot(cfg_eval)
    if freeze_snapshot:
        thresholds = dict(freeze_snapshot.get("thresholds", {}))
        cfg_eval["detection"]["thresholds_override"] = thresholds
        cfg_eval["pipeline"]["_freeze_calibration_active"] = True
        cfg_eval["pipeline"]["_freeze_baseline_id"] = str(freeze_snapshot.get("baseline_id", ""))
        freeze_noise = bool(freeze_snapshot.get("freeze_noise", True))
        freeze_payload = freeze_snapshot.get("noise", {})
        if freeze_noise and isinstance(freeze_payload, dict) and freeze_payload:
            cfg_eval["pipeline"]["_frozen_noise"] = freeze_payload
        else:
            cfg_eval["pipeline"].pop("_frozen_noise", None)
        # Stage-8 snapshots may freeze thresholds only; don't overwrite sweep noise keys.
        _inject_thresholds(cfg_eval, thresholds, allow_noise_keys=freeze_noise)
    else:
        cal_seeds = disjoint_calibration_seeds(seeds, max(6, len(seeds)))
        thresholds = calibrate_thresholds_cached(cfg_eval, cal_seeds)
        _inject_thresholds(cfg_eval, thresholds)
    results: List[Dict[str, Any]] = []
    seed_workers = _SEED_WORKERS
    if seed_workers <= 1 or len(seeds) <= 1:
        for seed in seeds:
            res = run_single_instance(cfg_eval, int(seed), attach_isi_meta=True)
            if res:
                results.append(res)
    else:
        pool = _get_seed_pool(seed_workers)
        if pool is None:
            for seed in seeds:
                res = run_single_instance(cfg_eval, int(seed), attach_isi_meta=True)
                if res:
                    results.append(res)
        else:
            futures = [pool.submit(_seed_worker, cfg_eval, int(seed)) for seed in seeds]
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"[warn] Seed worker failed: {exc}")
                    continue
                if res:
                    results.append(res)
    return _aggregate_results(cfg_eval, results)


def _resolve_metric_column(
    df: pd.DataFrame,
    metric: str,
    prefer: str = "q",
) -> Tuple[Optional[str], str, bool]:
    metric = metric.lower()
    prefer = prefer.lower()
    if metric == "lod":
        if "lod_nm" in df.columns:
            return "lod_nm", "LoD (Nm)", False
        return None, "", False
    if metric == "ser":
        candidates = ["ser_eval", "ser_at_lod", "ser"]
        for col in candidates:
            if col in df.columns and np.isfinite(df[col]).any():
                return col, "SER", True
        return None, "", True
    if metric == "snr":
        if "snr_amp_db_actual" in df.columns:
            amp_series = pd.to_numeric(df["snr_amp_db_actual"], errors="coerce")
            if np.isfinite(amp_series).any():
                return "snr_amp_db_actual", "Actual SNR (amp)", False
        if prefer == "i":
            candidates = ["snr_db", "snr_i_db", "snr_q_db", "snr_mosk_db_actual", "snr_amp_db_actual"]
        else:
            candidates = ["snr_mosk_db_actual", "snr_db", "snr_q_db", "snr_i_db", "snr_amp_db_actual"]
        for col in candidates:
            if col in df.columns and np.isfinite(df[col]).any():
                if col == "snr_mosk_db_actual":
                    ylabel = "Actual SNR (MoSK)"
                elif col == "snr_amp_db_actual":
                    ylabel = "Actual SNR (amp)"
                elif col == "snr_db":
                    ylabel = "SNR (dB)"
                else:
                    ylabel = "SNR_I (dB)" if "snr_i" in col else "SNR_Q (dB)"
                return col, ylabel, False
        return None, "SNR (dB)", False
    return None, "", False


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run parameter sensitivity sweeps for LoD.")
    parser.add_argument(
        "--target-ser",
        type=float,
        default=0.01,
        help="Target SER for LoD search (default: 0.01).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=4,
        help="Number of seeds for LoD estimation (default: 4).",
    )
    parser.add_argument(
        "--seed-workers",
        type=int,
        default=0,
        help="Parallel workers for per-seed sims in Stage 8 (0 = auto P-core count, 1 = serial).",
    )
    parser.add_argument(
        "--point-workers",
        type=int,
        default=0,
        help="Parallel workers for per-point Stage 8 sweeps (0 = auto P-core count, 1 = serial).",
    )
    parser.add_argument(
        "--enable-isi",
        action="store_true",
        help="Enable ISI during Stage 8 sensitivity sweeps (default: off).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if cached CSVs already exist.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a partially computed sweep by skipping rows already present in CSV outputs.",
    )
    parser.add_argument(
        "--progress",
        choices=["gui", "rich", "tqdm", "none"],
        default="tqdm",
        help="Progress backend (gui, rich, tqdm, none).",
    )
    parser.add_argument(
        "--logdir",
        default=str(project_root / "results" / "logs"),
        help="Directory for log files.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable file logging.",
    )
    parser.add_argument(
        "--fsync-logs",
        action="store_true",
        help="Force fsync on each write.",
    )
    parser.add_argument(
        "--freeze-calibration",
        action="store_true",
        help="Reuse baseline detector thresholds/noise during sweeps.",
    )
    parser.add_argument(
        "--detector-mode",
        choices=["raw", "zscore", "whitened"],
        default=None,
        help="Detector mode to apply for the T/D/ρ sweeps (device/binding use raw).",
    )
    parser.add_argument(
        "--metric",
        choices=["lod", "snr", "ser"],
        default="snr",
        help="Metric for sensitivity panels (lod, snr, or ser).",
    )
    parser.add_argument(
        "--dual-ctrl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run sweeps with CTRL on and off (default: on; use --no-dual-ctrl for CTRL-on only).",
    )
    return parser


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_argument_parser().parse_args(argv)


def water_viscosity_pa_s(T_K: float) -> float:
    """Approximate water viscosity (Pa*s) using an Andrade-like fit (0-60 C)."""
    T_C = T_K - 273.15
    A, B, C = 2.414e-5, 247.8, 140.0
    return A * 10.0 ** (B / (T_C + C))


def scale_diffusion_for_temperature(D_ref: float, T_ref: float, T_new: float) -> float:
    """Scale diffusion coefficient with temperature/viscosity (Stokes-Einstein trend)."""
    mu_ref = water_viscosity_pa_s(T_ref)
    mu_new = water_viscosity_pa_s(T_new)
    return D_ref * (T_new / T_ref) * (mu_ref / mu_new)


def _load_cfg() -> Dict[str, Any]:
    return load_processed_config(preprocess_config_full)


def _save_csv_atomic(df: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    # On Windows another reader can briefly prevent the atomic rename.
    for attempt in range(4):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 3:
                raise
            time.sleep(0.05 * 2**attempt)


def _save_json_atomic(payload: Dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, dest)


def _append_row_atomic(
    dest: Path,
    row: Dict[str, Any],
    subset: Sequence[str],
    run_tag: Optional[str] = None,
    distance_um: Optional[float] = None,
) -> None:
    """Append one row to CSV with deduplication and atomic replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            df = pd.read_csv(dest)
        except Exception:
            df = pd.DataFrame()
    else:
        df = pd.DataFrame()

    if not df.empty and "run_tag" not in df.columns:
        try:
            legacy_path = dest.with_suffix(dest.suffix + ".legacy")
            os.replace(dest, legacy_path)
            print(f"[info] Archived legacy sensitivity CSV without run_tag to {legacy_path}")
        except Exception:
            pass
        df = pd.DataFrame()

    if not df.empty and "use_ctrl" in df.columns:
        df = df[df["use_ctrl"].notna()]
    # Rows of other run tags and anchor distances stay in the table, as they do when points
    # run in parallel (_merge_temp_rows). Every reader selects the current tag and distance,
    # and the duplicate keys of every sweep contain both.
    if not df.empty and distance_um is not None and "distance_um" not in df.columns:
        df = pd.DataFrame()

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    if not df.empty:
        df = df.drop_duplicates(subset=list(subset), keep="last")
    _save_csv_atomic(df, dest)


def _load_existing_rows(
    dest: Path,
    key_cols: Sequence[str],
    run_tag: Optional[str] = None,
    distance_um: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Set[Tuple[Any, ...]]]:
    if not dest.exists():
        return [], set()
    try:
        df = pd.read_csv(dest)
    except Exception:
        return [], set()

    if "use_ctrl" in df.columns:
        df = df[df["use_ctrl"].notna()]
    if "run_tag" in df.columns:
        df = df[df["run_tag"] == run_tag]
    else:
        return [], set()
    if distance_um is not None:
        if "distance_um" in df.columns:
            dist_series = pd.to_numeric(df["distance_um"], errors="coerce")
            df = df[dist_series == float(distance_um)]
        else:
            df = pd.DataFrame()

    rows = cast(List[Dict[str, Any]], df.to_dict("records"))
    keys: Set[Tuple[Any, ...]] = set()
    for _, r in df.iterrows():
        try:
            keys.add(tuple(r.get(col) for col in key_cols))
        except Exception:
            continue
    return rows, keys


def _filter_cached_df(
    df: pd.DataFrame,
    run_tag: Optional[str],
    distance_um: Optional[float],
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df_clean = df.copy()
    if "use_ctrl" in df_clean.columns:
        df_clean = df_clean[df_clean["use_ctrl"].notna()]
    if "run_tag" in df_clean.columns:
        df_clean = df_clean[df_clean["run_tag"] == run_tag]
    else:
        return pd.DataFrame()
    if distance_um is not None:
        if "distance_um" in df_clean.columns:
            dist_series = pd.to_numeric(df_clean["distance_um"], errors="coerce")
            df_clean = df_clean[dist_series == float(distance_um)]
        else:
            return pd.DataFrame()
    return df_clean


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(int(value))
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _filter_ctrl_rows(df: pd.DataFrame, use_ctrl: bool) -> pd.DataFrame:
    if "use_ctrl" not in df.columns:
        return df
    ctrl_series = df["use_ctrl"].map(_coerce_bool)
    return df[ctrl_series == bool(use_ctrl)]


class _NoopBar:
    def __init__(self) -> None:
        self._completed = 0
    def update(self, n: int = 1, description: Optional[str] = None) -> None:
        self._completed += n
    def close(self) -> None:
        pass
    def set_description(self, text: str) -> None:
        pass


def _make_progress(pm: Optional[ProgressManager], total: int, desc: str, kind: str = "sweep"):
    if pm is not None:
        return pm.task(total=total, description=desc, kind=kind)
    try:
        return tqdm(total=total, desc=desc, leave=False)
    except Exception:
        return _NoopBar()


def _sensitivity_progress_label(axis: str, task: Dict[str, Any]) -> str:
    ctrl_label = "CTRL on" if bool(task.get("use_ctrl", True)) else "CTRL off"
    if axis == "T":
        return f"Stage 08 | T sweep | {ctrl_label} | T={float(task['T_K']):.0f} K"
    if axis == "D":
        return f"Stage 08 | D sweep | {ctrl_label} | scale={float(task['D_scale']):.2f}x"
    if axis == "binding":
        return (
            f"Stage 08 | Binding sweep | {ctrl_label} | "
            f"kon={float(task['kon_scale']):.2f}x | koff={float(task['koff_scale']):.2f}x"
        )
    if axis == "device":
        return (
            f"Stage 08 | Device sweep | {ctrl_label} | "
            f"gm={float(task['gm_S']):.2e} | C={float(task['C_tot_F']):.2e}"
        )
    if axis == "corr":
        return (
            f"Stage 08 | Corr sweep | {ctrl_label} | "
            f"rho={float(task['rho_corr']):.2f} | rho_post={float(task['rho_post']):.2f}"
        )
    if axis == "ctrl_regime":
        return (
            f"Stage 08 | CTRL regime | {ctrl_label} | "
            f"rho={float(task['rho_corr']):.2f} | alpha={float(task['alpha_scale']):.2f}x"
        )
    return f"Stage 08 | {axis} | {ctrl_label}"


def _resolve_detection_window(cfg: Dict[str, Any], Ts: float) -> float:
    dt = float(cfg["sim"]["dt_s"])
    win = _resolve_decision_window(cfg, Ts, dt)
    cfg["pipeline"]["time_window_s"] = max(
        float(cfg["pipeline"].get("time_window_s", 0.0)),
        win,
    )
    cfg["sim"]["time_window_s"] = max(float(cfg["sim"].get("time_window_s", Ts)), Ts)
    return win


def _apply_sensitivity_overrides(
    cfg: Dict[str, Any],
    detector_mode: Optional[str] = None,
    freeze_calibration: bool = False,
) -> None:
    pipeline_cfg = cfg.setdefault("pipeline", {})
    if detector_mode:
        pipeline_cfg["detector_mode"] = detector_mode
    if freeze_calibration:
        analysis_cfg = cfg.setdefault("analysis", {})
        analysis_cfg["freeze_calibration"] = True


def _plot_param(
    df: pd.DataFrame,
    x: str,
    out_png: Path,
    xlabel: str,
    metric: str,
    prefer: str = "q",
    label: Optional[str] = None,
) -> None:
    if df.empty:
        return
    col, ylabel, logy = _resolve_metric_column(df, metric, prefer)
    if not col:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    if "use_ctrl" in df.columns:
        for uc, group in df.groupby("use_ctrl"):
            df_sorted = group.sort_values(by=x)
            if not np.isfinite(df_sorted[col]).any():
                continue
            series_label = f"{'CTRL on' if uc else 'CTRL off'}"
            ax.plot(df_sorted[x], df_sorted[col], marker="o", label=series_label)
    else:
        df_sorted = df.sort_values(by=x)
        series_label = label or col
        if np.isfinite(df_sorted[col]).any():
            ax.plot(df_sorted[x], df_sorted[col], marker="o", label=series_label)
        else:
            plt.close(fig)
            return
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _build_ctrl_delta_df(
    df: pd.DataFrame,
    axis_keys: Sequence[str],
    snr_prefer: str,
) -> pd.DataFrame:
    if df is None or df.empty or "use_ctrl" not in df.columns:
        return pd.DataFrame()
    if any(key not in df.columns for key in axis_keys):
        return pd.DataFrame()

    df_local = df.copy()
    df_local["_use_ctrl"] = df_local["use_ctrl"].map(_coerce_bool)
    if not df_local["_use_ctrl"].any() or not (~df_local["_use_ctrl"]).any():
        return pd.DataFrame()

    snr_col, _, _ = _resolve_metric_column(df_local, "snr", prefer=snr_prefer)
    if snr_col is None or snr_col not in df_local.columns:
        return pd.DataFrame()
    if "ser_eval" not in df_local.columns:
        return pd.DataFrame()

    group_cols = list(axis_keys)
    on = (
        df_local[df_local["_use_ctrl"]]
        .groupby(group_cols, dropna=False)[[snr_col, "ser_eval"]]
        .mean()
        .reset_index()
    )
    off = (
        df_local[~df_local["_use_ctrl"]]
        .groupby(group_cols, dropna=False)[[snr_col, "ser_eval"]]
        .mean()
        .reset_index()
    )
    merged = pd.merge(on, off, on=group_cols, suffixes=("_on", "_off"))
    if merged.empty:
        return pd.DataFrame()

    merged["delta_snr_db"] = merged[f"{snr_col}_on"] - merged[f"{snr_col}_off"]
    ser_on = merged["ser_eval_on"]
    ser_off = merged["ser_eval_off"]
    merged["ser_ratio"] = np.where(
        np.isfinite(ser_on) & np.isfinite(ser_off) & (ser_on > 0),
        ser_off / ser_on,
        float("nan"),
    )
    merged = merged.rename(
        columns={
            f"{snr_col}_on": "snr_on",
            f"{snr_col}_off": "snr_off",
            "ser_eval_on": "ser_on",
            "ser_eval_off": "ser_off",
        }
    )

    for col in ("run_tag", "distance_um"):
        if col in df_local.columns:
            values = df_local[col].dropna().unique()
            if len(values) == 1:
                merged[col] = values[0]

    ordered = list(axis_keys)
    for col in ("run_tag", "distance_um"):
        if col in merged.columns:
            ordered.append(col)
    ordered += ["snr_on", "snr_off", "delta_snr_db", "ser_on", "ser_off", "ser_ratio"]
    existing = [col for col in ordered if col in merged.columns]
    remainder = [col for col in merged.columns if col not in existing]
    return merged[existing + remainder]


def _plot_ctrl_delta_1d(df: pd.DataFrame, x: str, out_png: Path, xlabel: str) -> None:
    if df is None or df.empty:
        return
    if x not in df.columns or "delta_snr_db" not in df.columns:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    df_sorted = df.sort_values(by=x)
    if np.isfinite(pd.to_numeric(df_sorted["delta_snr_db"], errors="coerce")).any():
        ax.plot(df_sorted[x], df_sorted["delta_snr_db"], marker="o")
    else:
        plt.close(fig)
        return
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Delta SNR (dB)")
    ax.grid(True, alpha=0.3)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _plot_ctrl_delta_binding(df: pd.DataFrame, out_png: Path) -> None:
    if df is None or df.empty:
        return
    required = {"kon_scale", "koff_scale", "delta_snr_db"}
    if not required.issubset(df.columns):
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for kon_scale, group in df.groupby("kon_scale"):
        group_sorted = group.sort_values(by="koff_scale")
        if not np.isfinite(pd.to_numeric(group_sorted["delta_snr_db"], errors="coerce")).any():
            continue
        ax.plot(group_sorted["koff_scale"], group_sorted["delta_snr_db"], marker="o", label=f"kon x {kon_scale:g}")
    ax.set_xlabel("koff scale")
    ax.set_ylabel("Delta SNR (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _plot_ctrl_delta_device(df: pd.DataFrame, out_png: Path) -> None:
    if df is None or df.empty:
        return
    required = {"gm_S", "C_tot_F", "delta_snr_db"}
    if not required.issubset(df.columns):
        return
    subset = df.dropna(subset=["delta_snr_db"])
    if subset.empty:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    pivot = subset.pivot_table(index="gm_S", columns="C_tot_F", values="delta_snr_db", aggfunc="mean")
    if pivot.empty:
        plt.close(fig)
        return
    for c_val in sorted(pivot.columns):
        ax.plot(pivot.index, pivot[c_val], marker="o", label=f"C_tot={c_val:.0e} F")
    ax.set_xlabel("gm (S)")
    ax.set_ylabel("Delta SNR (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _plot_ctrl_delta_correlation(df: pd.DataFrame, out_png: Path) -> None:
    if df is None or df.empty:
        return
    required = {"rho_corr", "rho_post", "delta_snr_db"}
    if not required.issubset(df.columns):
        return
    subset = df.dropna(subset=["delta_snr_db"])
    if subset.empty:
        return
    rho_post_vals = sorted(
        float(v) for v in pd.to_numeric(subset["rho_post"], errors="coerce").dropna().unique()
    )
    if len(rho_post_vals) <= 1:
        _plot_ctrl_delta_1d(subset, "rho_corr", out_png, "rho pre-CTRL")
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    pivot = subset.pivot_table(index="rho_corr", columns="rho_post", values="delta_snr_db", aggfunc="mean")
    if pivot.empty:
        plt.close(fig)
        return
    for col_val in sorted(pivot.columns):
        ax.plot(pivot.index, pivot[col_val], marker="o", label=f"rho_post={col_val:.2f}")
    ax.set_xlabel("rho pre-CTRL")
    ax.set_ylabel("Delta SNR (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _plot_ctrl_regime_ser(df: pd.DataFrame, out_png: Path) -> None:
    if df is None or df.empty:
        return
    required = {"rho_corr", "alpha_scale", "ser_eval", "use_ctrl"}
    if not required.issubset(df.columns):
        return
    subset = df.dropna(subset=["ser_eval"])
    if subset.empty:
        return
    subset = subset.copy()
    subset["_use_ctrl"] = subset["use_ctrl"].map(_coerce_bool)
    if not subset["_use_ctrl"].any() or not (~subset["_use_ctrl"]).any():
        return
    on = subset[subset["_use_ctrl"]]
    off = subset[~subset["_use_ctrl"]]
    pivot_on = on.pivot_table(index="alpha_scale", columns="rho_corr", values="ser_eval", aggfunc="mean")
    pivot_off = off.pivot_table(index="alpha_scale", columns="rho_corr", values="ser_eval", aggfunc="mean")
    if pivot_on.empty or pivot_off.empty:
        return
    rho_vals = sorted(set(pivot_on.columns).union(pivot_off.columns))
    alpha_vals = sorted(set(pivot_on.index).union(pivot_off.index))
    pivot_on = pivot_on.reindex(index=alpha_vals, columns=rho_vals)
    pivot_off = pivot_off.reindex(index=alpha_vals, columns=rho_vals)
    vmin = float(np.nanmin([pivot_on.values, pivot_off.values]))
    vmax = float(np.nanmax([pivot_on.values, pivot_off.values]))
    if not (math.isfinite(vmin) and math.isfinite(vmax)):
        return
    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharex=True, sharey=True)

    def _heatmap(ax: Axes, pivot: pd.DataFrame, title: str):
        im = ax.imshow(pivot.values, origin="lower", aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("rho_corr")
        ax.set_ylabel("alpha_scale")
        ax.set_xticks(range(len(rho_vals)))
        ax.set_xticklabels([f"{v:.2f}" for v in rho_vals], rotation=45, ha="right")
        ax.set_yticks(range(len(alpha_vals)))
        ax.set_yticklabels([f"{v:g}" for v in alpha_vals])
        return im

    im0 = _heatmap(axes[0], pivot_off, "SER (CTRL off)")
    im1 = _heatmap(axes[1], pivot_on, "SER (CTRL on)")
    fig.colorbar(im1, ax=axes.ravel().tolist(), label="SER", fraction=0.046, pad=0.04)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _plot_ctrl_regime_delta(df: pd.DataFrame, out_png: Path, delta_snr_label: str) -> None:
    if df is None or df.empty:
        return
    required = {"rho_corr", "alpha_scale", "delta_snr_db", "delta_ser"}
    if not required.issubset(df.columns):
        return
    subset = df.dropna(subset=["delta_snr_db", "delta_ser"])
    if subset.empty:
        return
    pivot_ser = subset.pivot_table(index="alpha_scale", columns="rho_corr", values="delta_ser", aggfunc="mean")
    pivot_snr = subset.pivot_table(index="alpha_scale", columns="rho_corr", values="delta_snr_db", aggfunc="mean")
    if pivot_ser.empty or pivot_snr.empty:
        return
    rho_vals = sorted(set(pivot_ser.columns).union(pivot_snr.columns))
    alpha_vals = sorted(set(pivot_ser.index).union(pivot_snr.index))
    pivot_ser = pivot_ser.reindex(index=alpha_vals, columns=rho_vals)
    pivot_snr = pivot_snr.reindex(index=alpha_vals, columns=rho_vals)

    def _max_abs(values: np.ndarray) -> float:
        if values.size == 0:
            return float("nan")
        return float(np.nanmax(np.abs(values)))

    ser_max = _max_abs(pivot_ser.values)
    snr_max = _max_abs(pivot_snr.values)
    if not (math.isfinite(ser_max) and math.isfinite(snr_max)):
        return
    ser_norm = mcolors.TwoSlopeNorm(vmin=-ser_max, vcenter=0.0, vmax=ser_max) if ser_max > 0 else None
    snr_norm = mcolors.TwoSlopeNorm(vmin=-snr_max, vcenter=0.0, vmax=snr_max) if snr_max > 0 else None

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharex=True, sharey=True)

    def _heatmap(ax: Axes, pivot: pd.DataFrame, title: str, norm, cmap: str, cbar_label: str):
        im = ax.imshow(pivot.values, origin="lower", aspect="auto", cmap=cmap, norm=norm)
        ax.set_title(title)
        ax.set_xlabel("rho_corr")
        ax.set_ylabel("alpha_scale")
        ax.set_xticks(range(len(rho_vals)))
        ax.set_xticklabels([f"{v:.2f}" for v in rho_vals], rotation=45, ha="right")
        ax.set_yticks(range(len(alpha_vals)))
        ax.set_yticklabels([f"{v:g}" for v in alpha_vals])
        fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)

    _heatmap(axes[0], pivot_ser, "Delta SER (off - on)", ser_norm, "coolwarm", "Delta SER")
    _heatmap(axes[1], pivot_snr, "Delta SNR", snr_norm, "coolwarm", delta_snr_label)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(out_png.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    print(f"[saved] {out_png}")


def _find_nm_column(df: pd.DataFrame) -> Optional[str]:
    for col in ("pipeline_Nm_per_symbol", "pipeline.Nm_per_symbol", "Nm_per_symbol", "Nm"):
        if col in df.columns:
            return col
    return None


def _find_ser_column(df: pd.DataFrame) -> Optional[str]:
    for col in ("ser_eval", "ser", "SER"):
        if col in df.columns:
            return col
    return None


def _find_distance_column(df: pd.DataFrame) -> Optional[str]:
    for col in ("distance_um", "pipeline.distance_um"):
        if col in df.columns:
            return col
    return None


def _select_anchor_from_stage2(
    data_dir: Path,
    mode: str,
    anchor_distance_um: int,
    anchor_ctrl: bool,
) -> Optional[float]:
    csv_path = data_dir / f"lod_vs_distance_{mode}.csv"
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    if "distance_um" not in df.columns or "lod_nm" not in df.columns:
        return None
    df = _filter_ctrl_rows(df, anchor_ctrl)
    df = df.dropna(subset=["distance_um", "lod_nm"])
    if df.empty:
        return None
    df["distance_um"] = pd.to_numeric(df["distance_um"], errors="coerce")
    df["lod_nm"] = pd.to_numeric(df["lod_nm"], errors="coerce")
    df = df[df["lod_nm"].notna() & df["distance_um"].notna() & (df["lod_nm"] > 0)]
    if df.empty:
        return None
    exact = df[np.isclose(df["distance_um"], float(anchor_distance_um))]
    if not exact.empty:
        nm_val = float(exact["lod_nm"].iloc[-1])
        if math.isfinite(nm_val) and nm_val > 0:
            return nm_val
    if len(df) < 2:
        return None
    df_sorted = df.sort_values("distance_um")
    dist_vals = df_sorted["distance_um"].to_numpy(dtype=float)
    lod_vals = df_sorted["lod_nm"].to_numpy(dtype=float)
    if len(dist_vals) < 2:
        return None
    try:
        log_lod = np.log(lod_vals)
        nm_pred = float(np.exp(np.interp(float(anchor_distance_um), dist_vals, log_lod)))
    except Exception:
        return None
    if math.isfinite(nm_pred) and nm_pred > 0:
        return nm_pred
    return None


def _select_anchor_from_stage1(
    data_dir: Path,
    mode: str,
    anchor_distance_um: int,
    target_ser: float,
    anchor_ctrl: bool,
) -> Optional[float]:
    csv_path = data_dir / f"ser_vs_nm_{mode}.csv"
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    nm_col = _find_nm_column(df)
    ser_col = _find_ser_column(df)
    if nm_col is None or ser_col is None:
        return None
    df = _filter_ctrl_rows(df, anchor_ctrl)
    dist_col = _find_distance_column(df)
    if dist_col is not None:
        dist_vals = pd.to_numeric(df[dist_col], errors="coerce")
        df = df[dist_vals.notna()]
        df = df[np.isclose(pd.to_numeric(df[dist_col], errors="coerce"), float(anchor_distance_um))]
        if df.empty:
            return None
    df[nm_col] = pd.to_numeric(df[nm_col], errors="coerce")
    df[ser_col] = pd.to_numeric(df[ser_col], errors="coerce")
    df = df.dropna(subset=[nm_col, ser_col])
    df = df[df[nm_col] > 0]
    if df.empty:
        return None
    df_good = df[df[ser_col] <= float(target_ser)]
    if not df_good.empty:
        nm_val = float(df_good[nm_col].min())
        if math.isfinite(nm_val) and nm_val > 0:
            return nm_val
    df["ser_delta"] = (df[ser_col] - float(target_ser)).abs()
    df_sorted = df.sort_values(by=["ser_delta", nm_col])
    nm_val = float(df_sorted.iloc[0][nm_col])
    return nm_val if math.isfinite(nm_val) and nm_val > 0 else None


def _resolve_anchor_nm(
    base_cfg: Dict[str, Any],
    anchor_distance_um: int,
    target_ser: float,
    seeds: Sequence[int],
    detector_mode: Optional[str],
    freeze_calibration: bool,
    enable_isi: bool,
    anchor_ctrl: bool,
) -> Tuple[float, str]:
    mode = str(base_cfg.get("pipeline", {}).get("modulation", "mosk")).lower()
    source = "config"
    det_cfg = base_cfg.get("detection", {})
    policy_current = str(det_cfg.get("decision_window_policy", "fraction_of_ts")).lower()
    try:
        fraction_current = float(det_cfg.get("decision_window_fraction", 0.9))
    except Exception:
        fraction_current = 0.9
    # Stage 8 anchor selection is decoupled from stage-1/2 CSVs.
    nm_anchor = None

    if nm_anchor is None:
        cache_dir = project_root / "results" / "cache"
        cache_path = cache_dir / (
            f"stage8_anchor_{mode}_d{anchor_distance_um}_ser{target_ser:g}_isi{1 if enable_isi else 0}.json"
        )
        cached = None
        if cache_path.exists():
            try:
                cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                cached_payload = {}
            cached = cached_payload.get("nm_anchor")
            if cached is not None:
                try:
                    cached_val = float(cached)
                except Exception:
                    cached_val = float("nan")
                if not (math.isfinite(cached_val) and cached_val > 0):
                    cached = None
                if cached is not None:
                    # Anchors from LoD searches calibrated on overlapping seed IDs are not reused.
                    if cached_payload.get("calibration_seed_scheme") != CALIBRATION_SEED_SCHEME:
                        cached = None
                    if "anchor_ctrl" in cached_payload and bool(cached_payload["anchor_ctrl"]) != bool(anchor_ctrl):
                        cached = None
                    if "detector_mode" in cached_payload and cached_payload["detector_mode"] != detector_mode:
                        cached = None
                    if cached is not None:
                        policy_cached = str(cached_payload.get("decision_window_policy", "")).lower()
                        if policy_cached != policy_current:
                            cached = None
                    if cached is not None:
                        try:
                            fraction_cached = float(cached_payload.get("decision_window_fraction", float("nan")))
                        except Exception:
                            fraction_cached = float("nan")
                        if not math.isfinite(fraction_cached) or abs(fraction_cached - fraction_current) > 1e-9:
                            cached = None
        if cached is not None:
            nm_anchor = float(cached)
            source = "calibrated"
        else:
            cfg_anchor = copy.deepcopy(base_cfg)
            cfg_anchor.setdefault("pipeline", {})
            cfg_anchor.setdefault("detection", {})
            cfg_anchor["pipeline"]["distance_um"] = anchor_distance_um
            cfg_anchor["pipeline"]["use_control_channel"] = bool(anchor_ctrl)
            _apply_sensitivity_overrides(cfg_anchor, detector_mode, freeze_calibration)
            Ts = calculate_dynamic_symbol_period(anchor_distance_um, cfg_anchor)
            cfg_anchor["pipeline"]["symbol_period_s"] = Ts
            _resolve_detection_window(cfg_anchor, Ts)
            nm_hint = float(cfg_anchor["pipeline"].get("Nm_per_symbol", float("nan")))
            if math.isfinite(nm_hint) and nm_hint > 0:
                _warm_start(cfg_anchor, nm_hint)
            cache_label = f"stage8_anchor_{mode}_d{anchor_distance_um}_ser{target_ser:g}_{'noctrl' if not anchor_ctrl else 'wctrl'}"
            lod_nm, ser_at_lod, _ = _compute_lod(cfg_anchor, seeds, target_ser, cache_label, resume_search=True)
            if math.isfinite(lod_nm) and lod_nm > 0:
                nm_anchor = float(lod_nm)
                source = "calibrated"
                payload = {
                    "nm_anchor": float(nm_anchor),
                    "ser_at_lod": float(ser_at_lod),
                    "distance_um": int(anchor_distance_um),
                    "target_ser": float(target_ser),
                    "mode": mode,
                    "enable_isi": bool(enable_isi),
                    "anchor_ctrl": bool(anchor_ctrl),
                    "detector_mode": detector_mode,
                    "decision_window_policy": policy_current,
                    "decision_window_fraction": float(fraction_current),
                    "calibration_seed_scheme": CALIBRATION_SEED_SCHEME,
                }
                _save_json_atomic(payload, cache_path)
            else:
                nm_anchor = float(cfg_anchor["pipeline"].get("Nm_per_symbol", 1e4))

    nm_anchor = float(nm_anchor) if nm_anchor is not None else float(base_cfg["pipeline"].get("Nm_per_symbol", 1e4))
    if not (math.isfinite(nm_anchor) and nm_anchor > 0):
        nm_anchor = float(base_cfg["pipeline"].get("Nm_per_symbol", 1e4))
        source = "config"

    print(
        f"[anchor] distance={anchor_distance_um} um, Nm_anchor={nm_anchor:.3g} (source: {source}), "
        f"anchor_ctrl={'OFF' if not anchor_ctrl else 'ON'}"
    )
    return nm_anchor, source


def _ensure_anchor_nm(
    base_cfg: Dict[str, Any],
    anchor_distance_um: int,
    nm_anchor: float,
    target_ser: float,
    seeds: Sequence[int],
    detector_mode: Optional[str],
    metric: str,
    nm_anchor_source: str,
) -> Tuple[float, str, float]:
    if metric.lower() == "lod":
        return nm_anchor, nm_anchor_source, float("nan")
    if not (math.isfinite(nm_anchor) and nm_anchor > 0) or not seeds:
        return nm_anchor, nm_anchor_source, float("nan")

    seeds_eval = list(seeds)[: max(1, min(2, len(seeds)))]
    cfg_eval = copy.deepcopy(base_cfg)
    cfg_eval.setdefault("analysis", {})["freeze_calibration"] = False
    cfg_eval["pipeline"]["use_control_channel"] = False
    _apply_sensitivity_overrides(cfg_eval, detector_mode, freeze_calibration=False)
    cfg_eval["_cal_use_policy_window"] = True
    cfg_eval["pipeline"]["distance_um"] = anchor_distance_um
    Ts = float(base_cfg["pipeline"].get("symbol_period_s", float("nan")))
    if math.isfinite(Ts) and Ts > 0:
        cfg_eval["pipeline"]["symbol_period_s"] = Ts
        _resolve_detection_window(cfg_eval, Ts)
    nm_eval = int(max(1, round(float(nm_anchor))))
    cfg_eval["pipeline"]["Nm_per_symbol"] = nm_eval
    metrics = _collect_metric_profile(cfg_eval, seeds_eval)
    ser_eval_before = float(metrics.get("ser_eval", float("nan")))
    threshold = max(0.05, 2 * float(target_ser))
    if not math.isfinite(ser_eval_before) or ser_eval_before <= threshold:
        return nm_anchor, nm_anchor_source, ser_eval_before

    cfg_lod = copy.deepcopy(base_cfg)
    cfg_lod.setdefault("analysis", {})["freeze_calibration"] = False
    cfg_lod["pipeline"]["use_control_channel"] = False
    _apply_sensitivity_overrides(cfg_lod, detector_mode, freeze_calibration=False)
    cfg_lod["_cal_use_policy_window"] = True
    cfg_lod["pipeline"]["distance_um"] = anchor_distance_um
    if math.isfinite(Ts) and Ts > 0:
        cfg_lod["pipeline"]["symbol_period_s"] = Ts
        _resolve_detection_window(cfg_lod, Ts)
    cache_label = f"stage8_anchor_recal_d{anchor_distance_um}um"
    # Force fresh LoD when anchor SER is invalid to avoid stale resume artifacts.
    lod_nm, _, _ = _compute_lod(cfg_lod, seeds, target_ser, cache_label, resume_search=False, use_seed_cache=False)
    if math.isfinite(lod_nm) and lod_nm > 0:
        print(f"[anchor] Recalibrated Nm_anchor={lod_nm:.3g} (auto_recalibrated)")
        return float(lod_nm), "auto_recalibrated", ser_eval_before

    return nm_anchor, nm_anchor_source, ser_eval_before


def _warm_start(cfg: Dict[str, Any], nm_hint: float) -> None:
    if math.isfinite(nm_hint) and nm_hint > 0:
        cfg["pipeline"]["Nm_per_symbol"] = int(nm_hint)
        cfg["_warm_lod_guess"] = int(nm_hint)


def _compute_lod(
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    cache_label: str,
    resume_search: bool = True,
    use_seed_cache: bool = True,
) -> Tuple[float, float, Dict[str, Any]]:
    cfg_local = copy.deepcopy(cfg)
    cfg_local.setdefault("_cal_use_policy_window", True)
    cfg_local["_sweep_use_policy_window"] = True
    search_metrics: Dict[str, Any] = {}
    try:
        lod_nm, ser_at_lod, _, search_metrics = find_lod_for_ser(
            cfg_local,
            list(seeds),
            target_ser=target_ser,
            resume=resume_search,
            cache_tag=cache_label,
            use_seed_cache=use_seed_cache,
        )
    except Exception as exc:
        print(f"[warn] LoD search failed for {cache_label}: {exc}")
        return float("nan"), float("nan"), {"skip_reason": "lod_search_failed"}

    if isinstance(lod_nm, (int, float)) and math.isfinite(lod_nm) and float(lod_nm) > 0:
        return float(lod_nm), float(ser_at_lod), search_metrics
    return float("nan"), float("nan"), search_metrics


def _evaluate_lod_and_metrics(
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    nm_hint: float,
    cache_label: str,
    resume_search: bool = True,
) -> Tuple[float, float, MetricDict, float, Dict[str, Any]]:
    lod_nm, ser_at_lod, search_metrics = _compute_lod(cfg, seeds, target_ser, cache_label, resume_search=resume_search)
    if not isinstance(search_metrics, dict):
        search_metrics = {}
    search_metrics.setdefault("_resume_used", bool(resume_search))
    nm_eval = lod_nm if math.isfinite(lod_nm) and lod_nm > 0 else nm_hint
    metrics = _nan_metric_dict()
    if math.isfinite(nm_eval) and nm_eval > 0:
        cfg_eval = copy.deepcopy(cfg)
        cfg_eval["pipeline"]["Nm_per_symbol"] = int(max(1, round(nm_eval)))
        metrics = _collect_metric_profile(cfg_eval, seeds)
    nm_eval_out = float(nm_eval) if math.isfinite(nm_eval) else float("nan")
    return float(lod_nm), float(ser_at_lod), metrics, nm_eval_out, search_metrics


def _evaluate_point(
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    nm_anchor: float,
    cache_label: str,
    metric: str,
    resume_search: bool = True,
) -> Tuple[float, float, MetricDict, float, Dict[str, Any]]:
    metric = metric.lower()
    search_metrics: Dict[str, Any] = {}
    if metric == "lod":
        lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_lod_and_metrics(
            cfg, seeds, target_ser, nm_anchor, cache_label, resume_search=resume_search
        )
        return _sanity_check_metrics(
            lod_nm, ser_at_lod, metrics, nm_eval, cfg, seeds, target_ser, nm_anchor, cache_label, search_metrics
        )

    nm_eval = float(nm_anchor) if math.isfinite(nm_anchor) else float("nan")
    metrics = _nan_metric_dict()
    cfg.setdefault("pipeline", {})
    if math.isfinite(nm_eval) and nm_eval > 0:
        nm_int = int(max(1, round(nm_eval)))
        cfg["pipeline"]["Nm_per_symbol"] = nm_int
        metrics = _collect_metric_profile(cfg, seeds)
    search_metrics = {"skip_reason": "metric_only", "metric": metric, "cache_label": cache_label}
    if math.isfinite(nm_eval):
        search_metrics["nm_anchor"] = nm_eval
    return float("nan"), float("nan"), metrics, nm_eval, search_metrics


def _sanity_check_metrics(
    lod_nm: float,
    ser_at_lod: float,
    metrics: MetricDict,
    nm_eval: float,
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    nm_hint: float,
    cache_label: str,
    search_metrics: Dict[str, Any],
) -> Tuple[float, float, MetricDict, float, Dict[str, Any]]:
    skip_reason = ""
    resume_used = True
    if isinstance(search_metrics, dict):
        skip_reason = str(search_metrics.get("skip_reason") or "")
        resume_used = bool(search_metrics.get("_resume_used", True))
    if skip_reason:
        return lod_nm, ser_at_lod, metrics, nm_eval, search_metrics

    ser_eval = metrics.get("ser_eval", float("nan"))
    threshold = max(0.05, 2 * target_ser)
    if not resume_used:
        return lod_nm, ser_at_lod, metrics, nm_eval, search_metrics
    if (not math.isfinite(ser_eval)) or ser_eval > threshold:
        nm_note = nm_eval if math.isfinite(nm_eval) and nm_eval > 0 else nm_hint
        print(f"[warn] SER at nm_eval={nm_note:.3g} is {ser_eval:.3g} (target {target_ser:.3g}); retrying without resume")
        return _evaluate_lod_and_metrics(cfg, seeds, target_ser, nm_hint, cache_label, resume_search=False)
    return lod_nm, ser_at_lod, metrics, nm_eval, search_metrics


def _build_row_T_point(
    base_cfg: Dict[str, Any],
    T: float,
    use_ctrl: bool,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    seeds: Sequence[int],
    target_ser: float,
    metric: str,
    run_tag: Optional[str],
    resume: bool,
    D_refs: Dict[str, float],
    T_ref: float,
    point_idx: int,
    total_points: int,
) -> Tuple[Dict[str, Any], str]:
    cfg_t = copy.deepcopy(base_cfg)
    cfg_t["pipeline"]["use_control_channel"] = bool(use_ctrl)
    _apply_sensitivity_overrides(cfg_t, detector_mode, freeze_calibration)
    cfg_t["sim"]["temperature_K"] = T

    for nt, D_ref in D_refs.items():
        cfg_t["neurotransmitters"][nt]["D_m2_s"] = scale_diffusion_for_temperature(D_ref, T_ref, T)

    cfg_t["pipeline"]["distance_um"] = anchor_distance
    Ts = float(base_cfg["pipeline"]["symbol_period_s"])
    cfg_t["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_t, Ts)

    if math.isfinite(nm_anchor) and nm_anchor > 0:
        _warm_start(cfg_t, nm_anchor)

    ctrl_tag = "wctrl" if use_ctrl else "noctrl"
    cache_label = f"{run_tag or 'run'}_T_{int(T)}K_{ctrl_tag}"
    lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_point(
        cfg_t, seeds, target_ser, nm_anchor, cache_label, metric, resume_search=resume
    )

    row = {
        "T_K": T,
        "lod_nm": lod_nm,
        "ser_at_lod": ser_at_lod,
        "nm_eval": nm_eval,
        "symbol_period_s": Ts,
        "decision_window_s": float(cfg_t["detection"]["decision_window_s"]),
        "distance_um": anchor_distance,
        "use_ctrl": bool(use_ctrl),
        "lod_skip_reason": (search_metrics.get("skip_reason") or "") if isinstance(search_metrics, dict) else "",
        "lod_nm_ceiling": float(search_metrics.get("nm_ceiling", float("nan"))) if isinstance(search_metrics, dict) else float("nan"),
    }
    row.update(metrics)
    row = _augment_row_common(row, cfg_t, run_tag or "")
    log_line = f"[sens][T] {point_idx}/{total_points} lod_nm={lod_nm} ser_at_lod={ser_at_lod} nm_eval={nm_eval}"
    return row, log_line


def _build_row_D_point(
    base_cfg: Dict[str, Any],
    scale: float,
    use_ctrl: bool,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    seeds: Sequence[int],
    target_ser: float,
    metric: str,
    run_tag: Optional[str],
    resume: bool,
    D_refs: Dict[str, float],
    lam_da: float,
    point_idx: int,
    total_points: int,
) -> Tuple[Dict[str, Any], str]:
    cfg_s = copy.deepcopy(base_cfg)
    cfg_s["pipeline"]["use_control_channel"] = bool(use_ctrl)
    _apply_sensitivity_overrides(cfg_s, detector_mode, freeze_calibration)
    for nt, D_ref in D_refs.items():
        cfg_s["neurotransmitters"][nt]["D_m2_s"] = D_ref * scale

    cfg_s["pipeline"]["distance_um"] = anchor_distance
    Ts = float(base_cfg["pipeline"]["symbol_period_s"])
    cfg_s["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_s, Ts)

    if math.isfinite(nm_anchor) and nm_anchor > 0:
        _warm_start(cfg_s, nm_anchor)

    ctrl_tag = "wctrl" if use_ctrl else "noctrl"
    cache_label = f"{run_tag or 'run'}_Dscale_{scale:.2f}_{ctrl_tag}"
    lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_point(
        cfg_s, seeds, target_ser, nm_anchor, cache_label, metric, resume_search=resume
    )

    row = {
        "D_scale": scale,
        "lod_nm": lod_nm,
        "ser_at_lod": ser_at_lod,
        "nm_eval": nm_eval,
        "symbol_period_s": Ts,
        "decision_window_s": float(cfg_s["detection"]["decision_window_s"]),
        "distance_um": anchor_distance,
        "use_ctrl": bool(use_ctrl),
        "lod_skip_reason": (search_metrics.get("skip_reason") or "") if isinstance(search_metrics, dict) else "",
        "lod_nm_ceiling": float(search_metrics.get("nm_ceiling", float("nan"))) if isinstance(search_metrics, dict) else float("nan"),
    }
    row.update(metrics)
    row = _augment_row_common(row, cfg_s, run_tag or "")
    D_da = float(D_refs.get("DA", float("nan"))) if "DA" in D_refs else float("nan")
    lam_sq = lam_da * lam_da if math.isfinite(lam_da) else float("nan")
    row["D_eff"] = (D_da * scale / lam_sq) if (math.isfinite(D_da) and math.isfinite(lam_sq) and lam_sq > 0) else float("nan")
    log_line = f"[sens][D] {point_idx}/{total_points} lod_nm={lod_nm} ser_at_lod={ser_at_lod} nm_eval={nm_eval}"
    return row, log_line


def _build_row_binding_point(
    base_cfg: Dict[str, Any],
    s_on: float,
    s_off: float,
    use_ctrl: bool,
    anchor_distance: int,
    nm_anchor: float,
    freeze_calibration: bool,
    seeds: Sequence[int],
    target_ser: float,
    metric: str,
    run_tag: Optional[str],
    resume: bool,
    k_on_refs: Dict[str, float],
    k_off_refs: Dict[str, float],
    binding_ref: Dict[str, float],
    point_idx: int,
    total_points: int,
) -> Tuple[Dict[str, Any], str]:
    cfg_b = copy.deepcopy(base_cfg)
    cfg_b["pipeline"]["use_control_channel"] = bool(use_ctrl)
    _apply_sensitivity_overrides(cfg_b, detector_mode=None, freeze_calibration=freeze_calibration)

    for nt, val in k_on_refs.items():
        cfg_b["neurotransmitters"][nt]["k_on_M_s"] = val * s_on
    for nt, val in k_off_refs.items():
        cfg_b["neurotransmitters"][nt]["k_off_s"] = val * s_off
    if "binding" in cfg_b:
        cfg_b["binding"]["k_on_M_s"] = binding_ref["k_on_M_s"] * s_on
        cfg_b["binding"]["k_off_s"] = binding_ref["k_off_s"] * s_off

    cfg_b["pipeline"]["distance_um"] = anchor_distance
    Ts = calculate_dynamic_symbol_period(anchor_distance, cfg_b)
    cfg_b["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_b, Ts)

    if math.isfinite(nm_anchor) and nm_anchor > 0:
        _warm_start(cfg_b, nm_anchor)

    ctrl_tag = "wctrl" if use_ctrl else "noctrl"
    cache_label = f"{run_tag or 'run'}_binding_kon{s_on:.2f}_koff{s_off:.2f}_{ctrl_tag}"
    lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_point(
        cfg_b, seeds, target_ser, nm_anchor, cache_label, metric, resume_search=resume
    )

    row = {
        "kon_scale": s_on,
        "koff_scale": s_off,
        "lod_nm": lod_nm,
        "ser_at_lod": ser_at_lod,
        "nm_eval": nm_eval,
        "symbol_period_s": Ts,
        "decision_window_s": float(cfg_b["detection"]["decision_window_s"]),
        "distance_um": anchor_distance,
        "use_ctrl": bool(use_ctrl),
        "lod_skip_reason": (search_metrics.get("skip_reason") or "") if isinstance(search_metrics, dict) else "",
        "lod_nm_ceiling": float(search_metrics.get("nm_ceiling", float("nan"))) if isinstance(search_metrics, dict) else float("nan"),
    }
    row.update(metrics)
    row = _augment_row_common(row, cfg_b, run_tag or "")
    kon_base = k_on_refs.get("DA", None)
    if kon_base is None or not math.isfinite(kon_base) or kon_base <= 0:
        kon_base = next((v for v in k_on_refs.values() if math.isfinite(v) and v > 0), binding_ref.get("k_on_M_s", float("nan")))
    koff_base = k_off_refs.get("DA", None)
    if koff_base is None or not math.isfinite(koff_base) or koff_base <= 0:
        koff_base = next((v for v in k_off_refs.values() if math.isfinite(v) and v > 0), binding_ref.get("k_off_s", float("nan")))
    kon_val = (kon_base * s_on) if (kon_base is not None and math.isfinite(kon_base)) else float("nan")
    koff_val = (koff_base * s_off) if (koff_base is not None and math.isfinite(koff_base)) else float("nan")
    row["Kd_M"] = (koff_val / kon_val) if (math.isfinite(koff_val) and math.isfinite(kon_val) and kon_val > 0) else float("nan")
    log_line = f"[sens][binding] {point_idx}/{total_points} lod_nm={lod_nm} ser_at_lod={ser_at_lod} nm_eval={nm_eval}"
    return row, log_line


def _build_row_device_point(
    base_cfg: Dict[str, Any],
    gm: float,
    c_tot: float,
    use_ctrl: bool,
    anchor_distance: int,
    nm_anchor: float,
    freeze_calibration: bool,
    seeds: Sequence[int],
    target_ser: float,
    metric: str,
    run_tag: Optional[str],
    resume: bool,
    point_idx: int,
    total_points: int,
) -> Tuple[Dict[str, Any], str]:
    cfg_d = copy.deepcopy(base_cfg)
    cfg_d["pipeline"]["use_control_channel"] = bool(use_ctrl)
    _apply_sensitivity_overrides(cfg_d, detector_mode=None, freeze_calibration=freeze_calibration)
    cfg_d.setdefault("oect", {})
    cfg_d["oect"]["gm_S"] = gm
    cfg_d["oect"]["C_tot_F"] = c_tot
    cfg_d["pipeline"]["distance_um"] = anchor_distance
    Ts = calculate_dynamic_symbol_period(anchor_distance, cfg_d)
    cfg_d["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_d, Ts)
    _warm_start(cfg_d, nm_anchor)
    ctrl_tag = "wctrl" if use_ctrl else "noctrl"
    cache_label = f"{run_tag or 'run'}_gm_{gm:.2e}_C_{c_tot:.2e}_{ctrl_tag}"
    lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_point(
        cfg_d, seeds, target_ser, nm_anchor, cache_label, metric, resume_search=resume
    )

    row = {
        "gm_S": gm,
        "C_tot_F": c_tot,
        "lod_nm": lod_nm,
        "ser_at_lod": ser_at_lod,
        "nm_eval": nm_eval,
        "symbol_period_s": Ts,
        "decision_window_s": float(cfg_d["detection"]["decision_window_s"]),
        "distance_um": anchor_distance,
        "use_ctrl": bool(use_ctrl),
        "lod_skip_reason": (search_metrics.get("skip_reason") or "") if isinstance(search_metrics, dict) else "",
        "lod_nm_ceiling": float(search_metrics.get("nm_ceiling", float("nan"))) if isinstance(search_metrics, dict) else float("nan"),
    }
    row.update(metrics)
    row = _augment_row_common(row, cfg_d, run_tag or "")
    row["gm_over_Ctot"] = (gm / c_tot) if (math.isfinite(gm) and math.isfinite(c_tot) and c_tot > 0) else float("nan")
    row["Ctot_over_gm"] = (c_tot / gm) if (math.isfinite(gm) and math.isfinite(c_tot) and gm > 0) else float("nan")
    log_line = f"[sens][device] {point_idx}/{total_points} lod_nm={lod_nm} ser_at_lod={ser_at_lod} nm_eval={nm_eval}"
    return row, log_line


def _build_row_corr_point(
    base_cfg: Dict[str, Any],
    r0: float,
    r1: float,
    corr_alpha_scale: float,
    use_ctrl: bool,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    seeds: Sequence[int],
    target_ser: float,
    metric: str,
    run_tag: Optional[str],
    resume: bool,
    point_idx: int,
    total_points: int,
) -> Tuple[Dict[str, Any], str]:
    cfg_c = copy.deepcopy(base_cfg)
    cfg_c["pipeline"]["use_control_channel"] = bool(use_ctrl)
    _apply_sensitivity_overrides(cfg_c, detector_mode, freeze_calibration)
    cfg_c.setdefault("noise", {})
    base_noise = base_cfg.get("noise", {})
    if "alpha_H" in base_noise:
        cfg_c["noise"]["alpha_H"] = float(base_noise["alpha_H"]) * float(corr_alpha_scale)
    if "K_d_Hz" in base_noise:
        cfg_c["noise"]["K_d_Hz"] = float(base_noise["K_d_Hz"]) * float(corr_alpha_scale)
    cfg_c["noise"]["rho_corr"] = r0
    cfg_c["noise"]["rho_correlated"] = r0
    cfg_c["noise"]["effective_correlation"] = r0
    cfg_c["noise"]["rho_between_channels_after_ctrl"] = r1
    cfg_c.setdefault("pipeline", {})
    cfg_c["noise"]["rho_signal_ctrl"] = r0
    cfg_c["pipeline"]["distance_um"] = anchor_distance
    Ts = calculate_dynamic_symbol_period(anchor_distance, cfg_c)
    cfg_c["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_c, Ts)
    _warm_start(cfg_c, nm_anchor)
    ctrl_tag = "wctrl" if use_ctrl else "noctrl"
    cache_label = f"{run_tag or 'run'}_rho_pre_{r0:.2f}_rho_post_{r1:.2f}_{ctrl_tag}"
    lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_point(
        cfg_c, seeds, target_ser, nm_anchor, cache_label, metric, resume_search=resume
    )

    row = {
        "rho_corr": r0,
        "rho_post": r1,
        "corr_alpha_scale": float(corr_alpha_scale),
        "lod_nm": lod_nm,
        "ser_at_lod": ser_at_lod,
        "nm_eval": nm_eval,
        "symbol_period_s": Ts,
        "decision_window_s": float(cfg_c["detection"]["decision_window_s"]),
        "distance_um": anchor_distance,
        "use_ctrl": bool(use_ctrl),
        "rho_signal_ctrl": r0,
        "lod_skip_reason": (search_metrics.get("skip_reason") or "") if isinstance(search_metrics, dict) else "",
        "lod_nm_ceiling": float(search_metrics.get("nm_ceiling", float("nan"))) if isinstance(search_metrics, dict) else float("nan"),
    }
    row.update(metrics)
    row = _augment_row_common(row, cfg_c, run_tag or "")
    log_line = f"[sens][corr] {point_idx}/{total_points} lod_nm={lod_nm} ser_at_lod={ser_at_lod} nm_eval={nm_eval}"
    return row, log_line


def _build_row_ctrl_regime_point(
    base_cfg: Dict[str, Any],
    rho_corr: float,
    alpha_scale: float,
    use_ctrl: bool,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    seeds: Sequence[int],
    target_ser: float,
    metric: str,
    run_tag: Optional[str],
    resume: bool,
    point_idx: int,
    total_points: int,
) -> Tuple[Dict[str, Any], str]:
    cfg_r = copy.deepcopy(base_cfg)
    cfg_r["pipeline"]["use_control_channel"] = bool(use_ctrl)
    _apply_sensitivity_overrides(cfg_r, detector_mode, freeze_calibration)
    cfg_r.setdefault("noise", {})
    base_noise = base_cfg.get("noise", {})

    if "alpha_H" in base_noise:
        cfg_r["noise"]["alpha_H"] = float(base_noise["alpha_H"]) * alpha_scale
    if "K_d_Hz" in base_noise:
        cfg_r["noise"]["K_d_Hz"] = float(base_noise["K_d_Hz"]) * alpha_scale

    cfg_r["noise"]["rho_corr"] = rho_corr
    cfg_r["noise"]["rho_correlated"] = rho_corr
    cfg_r["noise"]["effective_correlation"] = rho_corr
    rho_post = float(base_noise.get("rho_between_channels_after_ctrl", 0.5))
    cfg_r["noise"]["rho_between_channels_after_ctrl"] = rho_post
    cfg_r["noise"]["rho_signal_ctrl"] = rho_corr

    cfg_r["pipeline"]["distance_um"] = anchor_distance
    Ts = float(base_cfg["pipeline"]["symbol_period_s"])
    cfg_r["pipeline"]["symbol_period_s"] = Ts
    _resolve_detection_window(cfg_r, Ts)
    if math.isfinite(nm_anchor) and nm_anchor > 0:
        _warm_start(cfg_r, nm_anchor)

    ctrl_tag = "wctrl" if use_ctrl else "noctrl"
    cache_label = f"{run_tag or 'run'}_ctrl_regime_rho{rho_corr:.2f}_alpha{alpha_scale:.2f}_{ctrl_tag}"
    lod_nm, ser_at_lod, metrics, nm_eval, search_metrics = _evaluate_point(
        cfg_r, seeds, target_ser, nm_anchor, cache_label, metric, resume_search=resume
    )

    row = {
        "rho_corr": rho_corr,
        "rho_post": rho_post,
        "alpha_scale": alpha_scale,
        "lod_nm": lod_nm,
        "ser_at_lod": ser_at_lod,
        "nm_eval": nm_eval,
        "symbol_period_s": Ts,
        "decision_window_s": float(cfg_r["detection"]["decision_window_s"]),
        "distance_um": anchor_distance,
        "use_ctrl": bool(use_ctrl),
        "rho_signal_ctrl": rho_corr,
        "lod_skip_reason": (search_metrics.get("skip_reason") or "") if isinstance(search_metrics, dict) else "",
        "lod_nm_ceiling": float(search_metrics.get("nm_ceiling", float("nan"))) if isinstance(search_metrics, dict) else float("nan"),
    }
    row.update(metrics)
    row = _augment_row_common(row, cfg_r, run_tag or "")
    log_line = f"[sens][ctrl-regime] {point_idx}/{total_points} ser_eval={row.get('ser_eval', float('nan'))}"
    return row, log_line


def _run_point_task(task: Dict[str, Any]) -> Dict[str, Any]:
    ctx = _POINT_WORKER_CONTEXT
    axis = str(ctx.get("axis", ""))
    temp_dir = Path(str(ctx.get("temp_dir", _temp_dir())))
    prefix = str(ctx.get("temp_prefix", "sensitivity"))

    if axis == "T":
        row, log_line = _build_row_T_point(
            ctx["base_cfg"],
            task["T_K"],
            task["use_ctrl"],
            ctx["anchor_distance"],
            ctx["nm_anchor"],
            ctx["detector_mode"],
            ctx["freeze_calibration"],
            ctx["seeds"],
            ctx["target_ser"],
            ctx["metric"],
            ctx["run_tag"],
            ctx["resume"],
            ctx["D_refs"],
            ctx["T_ref"],
            task["point_idx"],
            task["total_points"],
        )
    elif axis == "D":
        row, log_line = _build_row_D_point(
            ctx["base_cfg"],
            task["D_scale"],
            task["use_ctrl"],
            ctx["anchor_distance"],
            ctx["nm_anchor"],
            ctx["detector_mode"],
            ctx["freeze_calibration"],
            ctx["seeds"],
            ctx["target_ser"],
            ctx["metric"],
            ctx["run_tag"],
            ctx["resume"],
            ctx["D_refs"],
            ctx["lam_da"],
            task["point_idx"],
            task["total_points"],
        )
    elif axis == "binding":
        row, log_line = _build_row_binding_point(
            ctx["base_cfg"],
            task["kon_scale"],
            task["koff_scale"],
            task["use_ctrl"],
            ctx["anchor_distance"],
            ctx["nm_anchor"],
            ctx["freeze_calibration"],
            ctx["seeds"],
            ctx["target_ser"],
            ctx["metric"],
            ctx["run_tag"],
            ctx["resume"],
            ctx["k_on_refs"],
            ctx["k_off_refs"],
            ctx["binding_ref"],
            task["point_idx"],
            task["total_points"],
        )
    elif axis == "device":
        row, log_line = _build_row_device_point(
            ctx["base_cfg"],
            task["gm_S"],
            task["C_tot_F"],
            task["use_ctrl"],
            ctx["anchor_distance"],
            ctx["nm_anchor"],
            ctx["freeze_calibration"],
            ctx["seeds"],
            ctx["target_ser"],
            ctx["metric"],
            ctx["run_tag"],
            ctx["resume"],
            task["point_idx"],
            task["total_points"],
        )
    elif axis == "corr":
        row, log_line = _build_row_corr_point(
            ctx["base_cfg"],
            task["rho_corr"],
            task["rho_post"],
            task["corr_alpha_scale"],
            task["use_ctrl"],
            ctx["anchor_distance"],
            ctx["nm_anchor"],
            ctx["detector_mode"],
            ctx["freeze_calibration"],
            ctx["seeds"],
            ctx["target_ser"],
            ctx["metric"],
            ctx["run_tag"],
            ctx["resume"],
            task["point_idx"],
            task["total_points"],
        )
    elif axis == "ctrl_regime":
        row, log_line = _build_row_ctrl_regime_point(
            ctx["base_cfg"],
            task["rho_corr"],
            task["alpha_scale"],
            task["use_ctrl"],
            ctx["anchor_distance"],
            ctx["nm_anchor"],
            ctx["detector_mode"],
            ctx["freeze_calibration"],
            ctx["seeds"],
            ctx["target_ser"],
            ctx["metric"],
            ctx["run_tag"],
            ctx["resume"],
            task["point_idx"],
            task["total_points"],
        )
    else:
        raise ValueError(f"Unknown axis for point task: {axis}")

    _append_temp_row(temp_dir, prefix, row)
    return {"log_line": log_line, "progress_label": _sensitivity_progress_label(axis, task)}


def _run_point_tasks_parallel(
    tasks: Sequence[Dict[str, Any]],
    progress: Any,
    context: Dict[str, Any],
) -> None:
    if not tasks:
        return
    max_workers = int(max(1, _POINT_WORKERS))
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_point_worker_init,
        initargs=(context,),
    ) as pool:
        futures = [pool.submit(_run_point_task, task) for task in tasks]
        try:
            for fut in as_completed(futures):
                info = fut.result()
                if isinstance(info, dict):
                    log_line = info.get("log_line")
                    if log_line:
                        print(log_line, flush=True)
                    progress_label = info.get("progress_label")
                    if progress_label and hasattr(progress, "set_description"):
                        progress.set_description(str(progress_label))
                progress.update(1)
        except Exception:
            for fut in futures:
                fut.cancel()
            raise


def run_sensitivity_T(
    base_cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    metric: str,
    ctrl_states: Sequence[bool],
    run_tag: Optional[str],
    force: bool = False,
    resume: bool = False,
    pm: Optional[ProgressManager] = None,
) -> pd.DataFrame:
    suffix = _file_suffix(base_cfg, metric)
    out_csv = project_root / "results" / "data" / f"sensitivity_T{suffix}.csv"
    out_fig = project_root / "results" / "figures" / f"fig_sensitivity_T{suffix}.png"
    subset_keys = ["run_tag", "distance_um", "T_K", "use_ctrl"]
    temp_dir = _temp_dir()
    temp_prefix = _temp_prefix("T", suffix, run_tag)
    _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys)
    if not force and out_csv.exists() and not resume:
        try:
            df_cached = pd.read_csv(out_csv)
        except Exception:
            df_cached = pd.DataFrame()
        df_cached = _filter_cached_df(df_cached, run_tag, anchor_distance)
        if not df_cached.empty:
            _plot_param(df_cached, "T_K", out_fig, "Temperature (K)", metric, prefer="q")
            df_delta = _build_ctrl_delta_df(df_cached, ["T_K"], snr_prefer="q")
            if not df_delta.empty:
                delta_csv = project_root / "results" / "data" / f"sensitivity_T_ctrl_delta{suffix}.csv"
                delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_T_ctrl_delta{suffix}.png"
                _save_csv_atomic(df_delta, delta_csv)
                _plot_ctrl_delta_1d(df_delta, "T_K", delta_fig, "Temperature (K)")
            return df_cached
    existing_rows, done = _load_existing_rows(out_csv, subset_keys, run_tag, anchor_distance) if (resume and not force) else ([], set())

    # Ten-point temperature sweep centered on physiological 310 K
    T_grid = [285.0, 290.0, 295.0, 300.0, 305.0, 310.0, 315.0, 320.0, 325.0, 330.0]
    D_refs = {
        nt: float(params["D_m2_s"])
        for nt, params in base_cfg["neurotransmitters"].items()
        if "D_m2_s" in params
    }
    T_ref = float(base_cfg["sim"].get("temperature_K", 310.0))

    rows: List[Dict[str, float]] = cast(List[Dict[str, float]], existing_rows)
    total_points = len(T_grid) * len(ctrl_states)
    progress = _make_progress(pm, total=total_points, desc="Stage 08 | T sweep")
    point_parallel = _POINT_WORKERS > 1
    tasks: List[Dict[str, Any]] = []
    for t_idx, T in enumerate(T_grid):
        for c_idx, use_ctrl in enumerate(ctrl_states):
            point_idx = t_idx * len(ctrl_states) + c_idx
            key = (run_tag, float(anchor_distance), T, bool(use_ctrl))
            if resume and key in done:
                print(f"[resume] skip T={T}K (cached, CTRL={'on' if use_ctrl else 'off'})")
                progress.update(1)
                continue
            if point_parallel:
                tasks.append(
                    {
                        "T_K": T,
                        "use_ctrl": bool(use_ctrl),
                        "point_idx": point_idx + 1,
                        "total_points": total_points,
                    }
                )
                continue
            if hasattr(progress, "set_description"):
                progress.set_description(
                    _sensitivity_progress_label("T", {"T_K": T, "use_ctrl": bool(use_ctrl)})
                )
            row, log_line = _build_row_T_point(
                base_cfg,
                T,
                bool(use_ctrl),
                anchor_distance,
                nm_anchor,
                detector_mode,
                freeze_calibration,
                seeds,
                target_ser,
                metric,
                run_tag,
                resume,
                D_refs,
                T_ref,
                point_idx + 1,
                total_points,
            )
            rows.append(row)
            _append_row_atomic(out_csv, row, subset_keys, run_tag=run_tag, distance_um=anchor_distance)
            print(log_line, flush=True)
            progress.update(1)

    if point_parallel:
        context = {
            "axis": "T",
            "base_cfg": base_cfg,
            "seeds": list(seeds),
            "target_ser": float(target_ser),
            "anchor_distance": int(anchor_distance),
            "nm_anchor": float(nm_anchor),
            "detector_mode": detector_mode,
            "freeze_calibration": bool(freeze_calibration),
            "metric": str(metric),
            "run_tag": run_tag,
            "resume": bool(resume),
            "D_refs": D_refs,
            "T_ref": float(T_ref),
            "temp_dir": str(temp_dir),
            "temp_prefix": temp_prefix,
        }
        _run_point_tasks_parallel(tasks, progress, context)
    progress.close()

    df = _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys) if point_parallel else (
        pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    )
    if not df.empty:
        df = df.drop_duplicates(subset=subset_keys)
    _save_csv_atomic(df, out_csv)
    _plot_param(_filter_cached_df(df, run_tag, anchor_distance), "T_K", out_fig, "Temperature (K)", metric, prefer="q")

    df_delta = _build_ctrl_delta_df(_filter_cached_df(df, run_tag, anchor_distance), ["T_K"], snr_prefer="q")
    if not df_delta.empty:
        delta_csv = project_root / "results" / "data" / f"sensitivity_T_ctrl_delta{suffix}.csv"
        delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_T_ctrl_delta{suffix}.png"
        _save_csv_atomic(df_delta, delta_csv)
        _plot_ctrl_delta_1d(df_delta, "T_K", delta_fig, "Temperature (K)")
    return df


def run_sensitivity_D(
    base_cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    metric: str,
    ctrl_states: Sequence[bool],
    run_tag: Optional[str],
    force: bool = False,
    resume: bool = False,
    pm: Optional[ProgressManager] = None,
) -> pd.DataFrame:
    suffix = _file_suffix(base_cfg, metric)
    out_csv = project_root / "results" / "data" / f"sensitivity_D{suffix}.csv"
    out_fig = project_root / "results" / "figures" / f"fig_sensitivity_D{suffix}.png"
    subset_keys = ["run_tag", "distance_um", "D_scale", "use_ctrl"]
    temp_dir = _temp_dir()
    temp_prefix = _temp_prefix("D", suffix, run_tag)
    _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys)
    if not force and out_csv.exists() and not resume:
        try:
            df_cached = pd.read_csv(out_csv)
        except Exception:
            df_cached = pd.DataFrame()
        df_cached = _filter_cached_df(df_cached, run_tag, anchor_distance)
        if not df_cached.empty:
            _plot_param(df_cached, "D_scale", out_fig, "Diffusion scale (x)", metric, prefer="q")
            df_delta = _build_ctrl_delta_df(df_cached, ["D_scale"], snr_prefer="q")
            if not df_delta.empty:
                delta_csv = project_root / "results" / "data" / f"sensitivity_D_ctrl_delta{suffix}.csv"
                delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_D_ctrl_delta{suffix}.png"
                _save_csv_atomic(df_delta, delta_csv)
                _plot_ctrl_delta_1d(df_delta, "D_scale", delta_fig, "Diffusion scale (x)")
            return df_cached
    existing_rows, done = _load_existing_rows(out_csv, subset_keys, run_tag, anchor_distance) if (resume and not force) else ([], set())

    # Log-friendly diffusion scaling factors (10 pts from 0.5x to 2x)
    scales = [0.5, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4, 1.55, 1.75, 2.0]
    D_refs = {
        nt: float(base_cfg["neurotransmitters"][nt]["D_m2_s"])
        for nt in ("DA", "SERO", "CTRL")
        if nt in base_cfg["neurotransmitters"] and "D_m2_s" in base_cfg["neurotransmitters"][nt]
    }

    rows: List[Dict[str, float]] = cast(List[Dict[str, float]], existing_rows)
    total_points = len(scales) * len(ctrl_states)
    progress = _make_progress(pm, total=total_points, desc="Stage 08 | D sweep")
    lam_da = float(base_cfg.get("neurotransmitters", {}).get("DA", {}).get("lambda", float("nan")))
    point_parallel = _POINT_WORKERS > 1
    tasks: List[Dict[str, Any]] = []
    for s_idx, scale in enumerate(scales):
        for c_idx, use_ctrl in enumerate(ctrl_states):
            point_idx = s_idx * len(ctrl_states) + c_idx
            key = (run_tag, float(anchor_distance), scale, bool(use_ctrl))
            if resume and key in done:
                print(f"[resume] skip D_scale={scale} (cached, CTRL={'on' if use_ctrl else 'off'})")
                progress.update(1)
                continue
            if point_parallel:
                tasks.append(
                    {
                        "D_scale": scale,
                        "use_ctrl": bool(use_ctrl),
                        "point_idx": point_idx + 1,
                        "total_points": total_points,
                    }
                )
                continue
            if hasattr(progress, "set_description"):
                progress.set_description(
                    _sensitivity_progress_label("D", {"D_scale": scale, "use_ctrl": bool(use_ctrl)})
                )
            row, log_line = _build_row_D_point(
                base_cfg,
                scale,
                bool(use_ctrl),
                anchor_distance,
                nm_anchor,
                detector_mode,
                freeze_calibration,
                seeds,
                target_ser,
                metric,
                run_tag,
                resume,
                D_refs,
                lam_da,
                point_idx + 1,
                total_points,
            )
            rows.append(row)
            _append_row_atomic(out_csv, row, subset_keys, run_tag=run_tag, distance_um=anchor_distance)
            print(log_line, flush=True)
            progress.update(1)
    if point_parallel:
        context = {
            "axis": "D",
            "base_cfg": base_cfg,
            "seeds": list(seeds),
            "target_ser": float(target_ser),
            "anchor_distance": int(anchor_distance),
            "nm_anchor": float(nm_anchor),
            "detector_mode": detector_mode,
            "freeze_calibration": bool(freeze_calibration),
            "metric": str(metric),
            "run_tag": run_tag,
            "resume": bool(resume),
            "D_refs": D_refs,
            "lam_da": float(lam_da),
            "temp_dir": str(temp_dir),
            "temp_prefix": temp_prefix,
        }
        _run_point_tasks_parallel(tasks, progress, context)
    progress.close()

    df = _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys) if point_parallel else (
        pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    )
    if not df.empty:
        df = df.drop_duplicates(subset=subset_keys)
    _save_csv_atomic(df, out_csv)
    _plot_param(_filter_cached_df(df, run_tag, anchor_distance), "D_scale", out_fig, "Diffusion scale (x)", metric, prefer="q")

    df_delta = _build_ctrl_delta_df(_filter_cached_df(df, run_tag, anchor_distance), ["D_scale"], snr_prefer="q")
    if not df_delta.empty:
        delta_csv = project_root / "results" / "data" / f"sensitivity_D_ctrl_delta{suffix}.csv"
        delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_D_ctrl_delta{suffix}.png"
        _save_csv_atomic(df_delta, delta_csv)
        _plot_ctrl_delta_1d(df_delta, "D_scale", delta_fig, "Diffusion scale (x)")
    return df


def run_sensitivity_binding(
    base_cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    anchor_distance: int,
    nm_anchor: float,
    freeze_calibration: bool,
    ctrl_states: Sequence[bool],
    metric: str,
    run_tag: Optional[str],
    force: bool = False,
    resume: bool = False,
    pm: Optional[ProgressManager] = None,
) -> pd.DataFrame:
    suffix = _file_suffix(base_cfg, metric)
    out_csv = project_root / "results" / "data" / f"sensitivity_binding{suffix}.csv"
    fig_base = project_root / "results" / "figures"
    subset_keys = ["run_tag", "distance_um", "kon_scale", "koff_scale", "use_ctrl"]
    temp_dir = _temp_dir()
    temp_prefix = _temp_prefix("binding", suffix, run_tag)
    _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys)
    if not force and out_csv.exists() and not resume:
        try:
            df_cached = pd.read_csv(out_csv)
        except Exception:
            df_cached = pd.DataFrame()
        df_cached = _filter_cached_df(df_cached, run_tag, anchor_distance)
        if not df_cached.empty:
            for s_on in sorted(df_cached["kon_scale"].unique()):
                suffix_val = str(s_on).replace(".", "p")
                fig_path = fig_base / f"fig_sensitivity_binding_kon{suffix_val}{suffix}.png"
                subset = df_cached[df_cached["kon_scale"] == s_on]
                _plot_param(subset, "koff_scale", fig_path, f"koff scale (kon x {s_on:g})", metric, prefer="q")
            df_delta = _build_ctrl_delta_df(df_cached, ["kon_scale", "koff_scale"], snr_prefer="q")
            if not df_delta.empty:
                delta_csv = project_root / "results" / "data" / f"sensitivity_binding_ctrl_delta{suffix}.csv"
                delta_fig = fig_base / f"fig_sensitivity_binding_ctrl_delta{suffix}.png"
                _save_csv_atomic(df_delta, delta_csv)
                _plot_ctrl_delta_binding(df_delta, delta_fig)
            return df_cached
    existing_rows, done = _load_existing_rows(out_csv, subset_keys, run_tag, anchor_distance) if (resume and not force) else ([], set())

    # Ten-point on/off-rate multipliers to capture gradual kinetic changes
    scales = [0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    k_on_refs = {
        nt: float(params.get("k_on_M_s", 0.0))
        for nt, params in base_cfg["neurotransmitters"].items()
    }
    k_off_refs = {
        nt: float(params.get("k_off_s", 0.0))
        for nt, params in base_cfg["neurotransmitters"].items()
    }
    binding_ref = {
        "k_on_M_s": float(base_cfg.get("binding", {}).get("k_on_M_s", 0.0)),
        "k_off_s": float(base_cfg.get("binding", {}).get("k_off_s", 0.0)),
    }

    rows: List[Dict[str, float]] = cast(List[Dict[str, float]], existing_rows)
    total_points = len(scales) * len(scales) * len(ctrl_states)
    progress = _make_progress(pm, total=total_points, desc="Stage 08 | Binding sweep")
    point_parallel = _POINT_WORKERS > 1
    tasks: List[Dict[str, Any]] = []
    for on_idx, s_on in enumerate(scales):
        for off_idx, s_off in enumerate(scales):
            for c_idx, use_ctrl in enumerate(ctrl_states):
                point_idx = (on_idx * len(scales) + off_idx) * len(ctrl_states) + c_idx
                key = (run_tag, float(anchor_distance), s_on, s_off, bool(use_ctrl))
                if resume and key in done:
                    progress.update(1)
                    continue
                if point_parallel:
                    tasks.append(
                        {
                            "kon_scale": s_on,
                            "koff_scale": s_off,
                            "use_ctrl": bool(use_ctrl),
                            "point_idx": point_idx + 1,
                            "total_points": total_points,
                        }
                    )
                    continue
                if hasattr(progress, "set_description"):
                    progress.set_description(
                        _sensitivity_progress_label(
                            "binding",
                            {"kon_scale": s_on, "koff_scale": s_off, "use_ctrl": bool(use_ctrl)},
                        )
                    )
                row, log_line = _build_row_binding_point(
                    base_cfg,
                    s_on,
                    s_off,
                    bool(use_ctrl),
                    anchor_distance,
                    nm_anchor,
                    freeze_calibration,
                    seeds,
                    target_ser,
                    metric,
                    run_tag,
                    resume,
                    k_on_refs,
                    k_off_refs,
                    binding_ref,
                    point_idx + 1,
                    total_points,
                )
                rows.append(row)
                _append_row_atomic(out_csv, row, subset_keys, run_tag=run_tag, distance_um=anchor_distance)
                print(log_line, flush=True)
                progress.update(1)
    if point_parallel:
        context = {
            "axis": "binding",
            "base_cfg": base_cfg,
            "seeds": list(seeds),
            "target_ser": float(target_ser),
            "anchor_distance": int(anchor_distance),
            "nm_anchor": float(nm_anchor),
            "freeze_calibration": bool(freeze_calibration),
            "metric": str(metric),
            "run_tag": run_tag,
            "resume": bool(resume),
            "k_on_refs": k_on_refs,
            "k_off_refs": k_off_refs,
            "binding_ref": binding_ref,
            "temp_dir": str(temp_dir),
            "temp_prefix": temp_prefix,
        }
        _run_point_tasks_parallel(tasks, progress, context)
    progress.close()

    df = _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys) if point_parallel else (
        pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    )
    if not df.empty:
        df = df.drop_duplicates(subset=subset_keys)
    _save_csv_atomic(df, out_csv)

    df_plot = _filter_cached_df(df, run_tag, anchor_distance)
    for s_on in sorted(df_plot["kon_scale"].unique()) if "kon_scale" in df_plot.columns else []:
        df_on = df_plot[df_plot["kon_scale"] == s_on].sort_values("koff_scale")
        suffix_val = str(s_on).replace(".", "p")
        fig_path = fig_base / f"fig_sensitivity_binding_kon{suffix_val}{suffix}.png"
        _plot_param(df_on, "koff_scale", fig_path, f"koff scale (kon x {s_on:g})", metric, prefer="q")

    df_delta = _build_ctrl_delta_df(
        _filter_cached_df(df, run_tag, anchor_distance),
        ["kon_scale", "koff_scale"],
        snr_prefer="q",
    )
    if not df_delta.empty:
        delta_csv = project_root / "results" / "data" / f"sensitivity_binding_ctrl_delta{suffix}.csv"
        delta_fig = fig_base / f"fig_sensitivity_binding_ctrl_delta{suffix}.png"
        _save_csv_atomic(df_delta, delta_csv)
        _plot_ctrl_delta_binding(df_delta, delta_fig)

    return df


def _plot_device_curves(df: pd.DataFrame, out_fig: Path, metric: str) -> None:
    if df is None or df.empty:
        return
    col, ylabel, logy = _resolve_metric_column(df, metric, prefer="i")
    required = {"gm_S", "C_tot_F"}
    if col is None or not required.issubset(df.columns) or col not in df.columns:
        return
    subset = df.dropna(subset=[col])
    if subset.empty:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    groups = subset.groupby("use_ctrl") if "use_ctrl" in subset.columns else [(None, subset)]
    for uc, df_uc in groups:
        pivot = df_uc.pivot_table(index="gm_S", columns="C_tot_F", values=col, aggfunc="mean")
        if pivot.empty:
            continue
        for c_val in sorted(pivot.columns):
            label = f"C_tot={c_val:.0e} F"
            if uc is not None:
                label += f" ({'CTRL on' if uc else 'CTRL off'})"
            ax.plot(pivot.index, pivot[c_val], marker="o", label=label)
    ax.set_xlabel("gm (S)")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_fig.with_suffix(out_fig.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_fig)
    print(f"[saved] {out_fig}")


def _plot_correlation_curves(df: pd.DataFrame, out_fig: Path, metric: str) -> None:
    if df is None or df.empty:
        return
    col, ylabel, logy = _resolve_metric_column(df, metric, prefer="i")
    required = {"rho_corr", "rho_post"}
    if col is None or not required.issubset(df.columns) or col not in df.columns:
        return
    subset = df.dropna(subset=[col])
    if subset.empty:
        return
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    rho_post_vals = sorted(
        float(v) for v in pd.to_numeric(subset["rho_post"], errors="coerce").dropna().unique()
    )
    groups = subset.groupby("use_ctrl") if "use_ctrl" in subset.columns else [(None, subset)]
    if len(rho_post_vals) <= 1:
        rho_post_label = f"rho_post={rho_post_vals[0]:.2f}" if rho_post_vals else None
        for uc, df_uc in groups:
            pivot = df_uc.pivot_table(index="rho_corr", values=col, aggfunc="mean")
            if pivot.empty:
                continue
            label = rho_post_label or col
            if uc is not None:
                label = f"{label} ({'CTRL on' if uc else 'CTRL off'})" if label else f"{'CTRL on' if uc else 'CTRL off'}"
            ax.plot(pivot.index, pivot[col], marker="o", label=label)
    else:
        for uc, df_uc in groups:
            pivot = df_uc.pivot_table(index="rho_corr", columns="rho_post", values=col, aggfunc="mean")
            if pivot.empty:
                continue
            for col_val in sorted(pivot.columns):
                label = f"rho_post={col_val:.2f}"
                if uc is not None:
                    label += f" ({'CTRL on' if uc else 'CTRL off'})"
                ax.plot(pivot.index, pivot[col_val], marker="o", label=label)
    ax.set_xlabel("rho pre-CTRL")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_fig.with_suffix(out_fig.suffix + ".tmp")
    fig.savefig(tmp, dpi=400, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, out_fig)
    print(f"[saved] {out_fig}")


def run_sensitivity_device(
    base_cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    anchor_distance: int,
    nm_anchor: float,
    freeze_calibration: bool,
    metric: str,
    ctrl_states: Sequence[bool],
    run_tag: Optional[str],
    force: bool = False,
    resume: bool = False,
    pm: Optional[ProgressManager] = None,
) -> pd.DataFrame:
    suffix = _file_suffix(base_cfg, metric)
    out_csv = project_root / "results" / "data" / f"sensitivity_device{suffix}.csv"
    out_fig = project_root / "results" / "figures" / f"fig_sensitivity_device{suffix}.png"
    subset_keys = ["run_tag", "distance_um", "gm_S", "C_tot_F", "use_ctrl"]
    temp_dir = _temp_dir()
    temp_prefix = _temp_prefix("device", suffix, run_tag)
    _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys)
    if not force and out_csv.exists() and not resume:
        try:
            df_cached = pd.read_csv(out_csv)
        except Exception:
            df_cached = pd.DataFrame()
        df_cached = _filter_cached_df(df_cached, run_tag, anchor_distance)
        if not df_cached.empty:
            _plot_device_curves(df_cached, out_fig, metric)
            df_delta = _build_ctrl_delta_df(df_cached, ["gm_S", "C_tot_F"], snr_prefer="i")
            if not df_delta.empty:
                delta_csv = project_root / "results" / "data" / f"sensitivity_device_ctrl_delta{suffix}.csv"
                delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_device_ctrl_delta{suffix}.png"
                _save_csv_atomic(df_delta, delta_csv)
                _plot_ctrl_delta_device(df_delta, delta_fig)
            return df_cached
    existing_rows, done = _load_existing_rows(out_csv, subset_keys, run_tag, anchor_distance) if (resume and not force) else ([], set())

    # Ten gm values (roughly log-spaced) and ten capacitances for smoother FoMs
    gm_grid = [1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3, 4.0e-3, 5.0e-3, 6.5e-3, 8.0e-3, 1.0e-2]
    c_grid = [1.0e-8, 1.5e-8, 2.0e-8, 2.5e-8, 3.0e-8, 4.0e-8, 5.0e-8, 6.5e-8, 8.0e-8, 1.0e-7]
    rows: list[dict[str, float]] = cast(List[Dict[str, float]], existing_rows)
    total_points = len(gm_grid) * len(c_grid) * len(ctrl_states)
    progress = _make_progress(pm, total=total_points, desc="Stage 08 | Device sweep")

    point_parallel = _POINT_WORKERS > 1
    tasks: List[Dict[str, Any]] = []
    for gm_idx, gm in enumerate(gm_grid):
        for c_idx, c_tot in enumerate(c_grid):
            for ctrl_idx, use_ctrl in enumerate(ctrl_states):
                point_idx = (gm_idx * len(c_grid) + c_idx) * len(ctrl_states) + ctrl_idx
                key = (run_tag, float(anchor_distance), gm, c_tot, bool(use_ctrl))
                if resume and key in done:
                    progress.update(1)
                    continue
                if point_parallel:
                    tasks.append(
                        {
                            "gm_S": gm,
                            "C_tot_F": c_tot,
                            "use_ctrl": bool(use_ctrl),
                            "point_idx": point_idx + 1,
                            "total_points": total_points,
                        }
                    )
                    continue
                if hasattr(progress, "set_description"):
                    progress.set_description(
                        _sensitivity_progress_label(
                            "device",
                            {"gm_S": gm, "C_tot_F": c_tot, "use_ctrl": bool(use_ctrl)},
                        )
                    )
                row, log_line = _build_row_device_point(
                    base_cfg,
                    gm,
                    c_tot,
                    bool(use_ctrl),
                    anchor_distance,
                    nm_anchor,
                    freeze_calibration,
                    seeds,
                    target_ser,
                    metric,
                    run_tag,
                    resume,
                    point_idx + 1,
                    total_points,
                )
                rows.append(row)
                _append_row_atomic(out_csv, row, subset_keys, run_tag=run_tag, distance_um=anchor_distance)
                print(log_line, flush=True)
                progress.update(1)

    if point_parallel:
        context = {
            "axis": "device",
            "base_cfg": base_cfg,
            "seeds": list(seeds),
            "target_ser": float(target_ser),
            "anchor_distance": int(anchor_distance),
            "nm_anchor": float(nm_anchor),
            "freeze_calibration": bool(freeze_calibration),
            "metric": str(metric),
            "run_tag": run_tag,
            "resume": bool(resume),
            "temp_dir": str(temp_dir),
            "temp_prefix": temp_prefix,
        }
        _run_point_tasks_parallel(tasks, progress, context)

    df = _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys) if point_parallel else (
        pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    )
    if not df.empty:
        df = df.drop_duplicates(subset=subset_keys)
    progress.close()
    _save_csv_atomic(df, out_csv)
    _plot_device_curves(_filter_cached_df(df, run_tag, anchor_distance), out_fig, metric)

    df_delta = _build_ctrl_delta_df(
        _filter_cached_df(df, run_tag, anchor_distance),
        ["gm_S", "C_tot_F"],
        snr_prefer="i",
    )
    if not df_delta.empty:
        delta_csv = project_root / "results" / "data" / f"sensitivity_device_ctrl_delta{suffix}.csv"
        delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_device_ctrl_delta{suffix}.png"
        _save_csv_atomic(df_delta, delta_csv)
        _plot_ctrl_delta_device(df_delta, delta_fig)
    return df


def run_sensitivity_correlation(
    base_cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    metric: str,
    ctrl_states: Sequence[bool],
    run_tag: Optional[str],
    force: bool = False,
    resume: bool = False,
    pm: Optional[ProgressManager] = None,
) -> pd.DataFrame:
    suffix = _file_suffix(base_cfg, metric)
    out_csv = project_root / "results" / "data" / f"sensitivity_corr{suffix}.csv"
    out_fig = project_root / "results" / "figures" / f"fig_sensitivity_corr{suffix}.png"
    subset_keys = ["run_tag", "distance_um", "rho_corr", "rho_post", "use_ctrl"]
    temp_dir = _temp_dir()
    temp_prefix = _temp_prefix("corr", suffix, run_tag)
    _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys)
    if not force and out_csv.exists() and not resume:
        try:
            df_cached = pd.read_csv(out_csv)
        except Exception:
            df_cached = pd.DataFrame()
        df_cached = _filter_cached_df(df_cached, run_tag, anchor_distance)
        if not df_cached.empty:
            _plot_correlation_curves(df_cached, out_fig, metric)
            df_delta = _build_ctrl_delta_df(df_cached, ["rho_corr", "rho_post"], snr_prefer="i")
            if not df_delta.empty:
                delta_csv = project_root / "results" / "data" / f"sensitivity_corr_ctrl_delta{suffix}.csv"
                delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_corr_ctrl_delta{suffix}.png"
                _save_csv_atomic(df_delta, delta_csv)
                _plot_ctrl_delta_correlation(df_delta, delta_fig)
            return df_cached
    existing_rows, done = _load_existing_rows(out_csv, subset_keys, run_tag, anchor_distance) if (resume and not force) else ([], set())

    # Ten-point pre-correlation sweep (rho_post fixed for symmetric triplet)
    rho_pre = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    rho_post = [float(base_cfg.get("noise", {}).get("rho_between_channels_after_ctrl", 0.5))]
    corr_alpha_scale = float(base_cfg.get("analysis", {}).get("corr_sweep_alpha_scale", 1.0))
    if not math.isfinite(corr_alpha_scale):
        corr_alpha_scale = 1.0
    rows: list[dict[str, float]] = cast(List[Dict[str, float]], existing_rows)
    total_points = len(rho_pre) * len(rho_post) * len(ctrl_states)
    progress = _make_progress(pm, total=total_points, desc="Stage 08 | Corr sweep")

    point_parallel = _POINT_WORKERS > 1
    tasks: List[Dict[str, Any]] = []
    point_idx = 0
    for r0 in rho_pre:
        for r1 in rho_post:
            for use_ctrl in ctrl_states:
                point_idx += 1
                key = (run_tag, float(anchor_distance), r0, r1, bool(use_ctrl))
                if resume and key in done:
                    progress.update(1)
                    continue
                if point_parallel:
                    tasks.append(
                        {
                            "rho_corr": r0,
                            "rho_post": r1,
                            "corr_alpha_scale": corr_alpha_scale,
                            "use_ctrl": bool(use_ctrl),
                            "point_idx": point_idx,
                            "total_points": total_points,
                        }
                    )
                    continue
                if hasattr(progress, "set_description"):
                    progress.set_description(
                        _sensitivity_progress_label(
                            "corr",
                            {
                                "rho_corr": r0,
                                "rho_post": r1,
                                "corr_alpha_scale": corr_alpha_scale,
                                "use_ctrl": bool(use_ctrl),
                            },
                        )
                    )
                row, log_line = _build_row_corr_point(
                    base_cfg,
                    r0,
                    r1,
                    corr_alpha_scale,
                    bool(use_ctrl),
                    anchor_distance,
                    nm_anchor,
                    detector_mode,
                    freeze_calibration,
                    seeds,
                    target_ser,
                    metric,
                    run_tag,
                    resume,
                    point_idx,
                    total_points,
                )
                rows.append(row)
                _append_row_atomic(out_csv, row, subset_keys, run_tag=run_tag, distance_um=anchor_distance)
                print(log_line, flush=True)
                progress.update(1)

    if point_parallel:
        context = {
            "axis": "corr",
            "base_cfg": base_cfg,
            "seeds": list(seeds),
            "target_ser": float(target_ser),
            "anchor_distance": int(anchor_distance),
            "nm_anchor": float(nm_anchor),
            "detector_mode": detector_mode,
            "freeze_calibration": bool(freeze_calibration),
            "metric": str(metric),
            "run_tag": run_tag,
            "resume": bool(resume),
            "temp_dir": str(temp_dir),
            "temp_prefix": temp_prefix,
        }
        _run_point_tasks_parallel(tasks, progress, context)

    df = _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys) if point_parallel else (
        pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    )
    if not df.empty:
        df = df.drop_duplicates(subset=subset_keys)
    progress.close()
    _save_csv_atomic(df, out_csv)
    _plot_correlation_curves(_filter_cached_df(df, run_tag, anchor_distance), out_fig, metric)

    df_delta = _build_ctrl_delta_df(
        _filter_cached_df(df, run_tag, anchor_distance),
        ["rho_corr", "rho_post"],
        snr_prefer="i",
    )
    if not df_delta.empty:
        delta_csv = project_root / "results" / "data" / f"sensitivity_corr_ctrl_delta{suffix}.csv"
        delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_corr_ctrl_delta{suffix}.png"
        _save_csv_atomic(df_delta, delta_csv)
        _plot_ctrl_delta_correlation(df_delta, delta_fig)
    return df


def run_ctrl_benefit_regime(
    base_cfg: Dict[str, Any],
    seeds: Sequence[int],
    target_ser: float,
    anchor_distance: int,
    nm_anchor: float,
    detector_mode: Optional[str],
    freeze_calibration: bool,
    metric: str,
    ctrl_states: Sequence[bool],
    run_tag: Optional[str],
    force: bool = False,
    resume: bool = False,
    pm: Optional[ProgressManager] = None,
) -> pd.DataFrame:
    metric_eval = metric if metric in ("snr", "ser") else "snr"
    suffix = _file_suffix(base_cfg, metric_eval)
    out_csv = project_root / "results" / "data" / f"sensitivity_ctrl_regime{suffix}.csv"
    out_fig = project_root / "results" / "figures" / f"fig_sensitivity_ctrl_regime{suffix}.png"
    delta_csv = project_root / "results" / "data" / f"sensitivity_ctrl_regime_ctrl_delta{suffix}.csv"
    delta_fig = project_root / "results" / "figures" / f"fig_sensitivity_ctrl_regime_ctrl_delta{suffix}.png"
    subset_keys = ["run_tag", "distance_um", "rho_corr", "alpha_scale", "use_ctrl"]
    temp_dir = _temp_dir()
    temp_prefix = _temp_prefix("ctrl_regime", suffix, run_tag)
    _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys)

    if not force and out_csv.exists() and not resume:
        try:
            df_cached = pd.read_csv(out_csv)
        except Exception:
            df_cached = pd.DataFrame()
        df_cached = _filter_cached_df(df_cached, run_tag, anchor_distance)
        if not df_cached.empty:
            _plot_ctrl_regime_ser(df_cached, out_fig)
            snr_col, snr_label, _ = _resolve_metric_column(df_cached, "snr", prefer="q")
            df_delta = _build_ctrl_delta_df(df_cached, ["rho_corr", "alpha_scale"], snr_prefer="q")
            if not df_delta.empty:
                df_delta["delta_ser"] = df_delta["ser_off"] - df_delta["ser_on"]
                _save_csv_atomic(df_delta, delta_csv)
                if snr_col:
                    delta_label = f"Delta {snr_label}"
                else:
                    delta_label = "Delta SNR (dB)"
                _plot_ctrl_regime_delta(df_delta, delta_fig, delta_label)
            return df_cached

    existing_rows, done = _load_existing_rows(out_csv, subset_keys, run_tag, anchor_distance) if (resume and not force) else ([], set())
    rho_corr_list = np.linspace(0.0, 0.95, 10).tolist()
    default_alpha_scales = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    alpha_scale_cfg = base_cfg.get("analysis", {}).get("ctrl_regime_alpha_scales")
    alpha_scale_list: List[float] = []
    if isinstance(alpha_scale_cfg, str):
        tokens = [t.strip() for t in alpha_scale_cfg.replace(";", ",").split(",") if t.strip()]
        for tok in tokens:
            try:
                alpha_scale_list.append(float(tok))
            except Exception:
                continue
    elif isinstance(alpha_scale_cfg, (list, tuple, np.ndarray)):
        for val in alpha_scale_cfg:
            try:
                alpha_scale_list.append(float(val))
            except Exception:
                continue
    if not alpha_scale_list:
        alpha_scale_list = list(default_alpha_scales)
    alpha_scale_list = sorted({float(v) for v in alpha_scale_list if math.isfinite(float(v))})
    rows: list[dict[str, float]] = cast(List[Dict[str, float]], existing_rows)
    total_points = len(rho_corr_list) * len(alpha_scale_list) * len(ctrl_states)
    progress = _make_progress(pm, total=total_points, desc="Stage 08 | CTRL regime sweep")

    point_parallel = _POINT_WORKERS > 1
    tasks: List[Dict[str, Any]] = []
    point_idx = 0
    for alpha_scale in alpha_scale_list:
        for rho_corr in rho_corr_list:
            for use_ctrl in ctrl_states:
                point_idx += 1
                key = (run_tag, float(anchor_distance), float(rho_corr), float(alpha_scale), bool(use_ctrl))
                if resume and key in done:
                    progress.update(1)
                    continue
                if point_parallel:
                    tasks.append(
                        {
                            "rho_corr": rho_corr,
                            "alpha_scale": alpha_scale,
                            "use_ctrl": bool(use_ctrl),
                            "point_idx": point_idx,
                            "total_points": total_points,
                        }
                    )
                    continue
                if hasattr(progress, "set_description"):
                    progress.set_description(
                        _sensitivity_progress_label(
                            "ctrl_regime",
                            {"rho_corr": rho_corr, "alpha_scale": alpha_scale, "use_ctrl": bool(use_ctrl)},
                        )
                    )
                row, log_line = _build_row_ctrl_regime_point(
                    base_cfg,
                    float(rho_corr),
                    float(alpha_scale),
                    bool(use_ctrl),
                    anchor_distance,
                    nm_anchor,
                    detector_mode,
                    freeze_calibration,
                    seeds,
                    target_ser,
                    metric_eval,
                    run_tag,
                    resume,
                    point_idx,
                    total_points,
                )
                rows.append(row)
                _append_row_atomic(out_csv, row, subset_keys, run_tag=run_tag, distance_um=anchor_distance)
                print(log_line, flush=True)
                progress.update(1)

    if point_parallel:
        context = {
            "axis": "ctrl_regime",
            "base_cfg": base_cfg,
            "seeds": list(seeds),
            "target_ser": float(target_ser),
            "anchor_distance": int(anchor_distance),
            "nm_anchor": float(nm_anchor),
            "detector_mode": detector_mode,
            "freeze_calibration": bool(freeze_calibration),
            "metric": str(metric_eval),
            "run_tag": run_tag,
            "resume": bool(resume),
            "temp_dir": str(temp_dir),
            "temp_prefix": temp_prefix,
        }
        _run_point_tasks_parallel(tasks, progress, context)

    df = _merge_temp_rows(out_csv, temp_dir, temp_prefix, subset_keys) if point_parallel else (
        pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    )
    if not df.empty:
        df = df.drop_duplicates(subset=subset_keys)
    progress.close()
    _save_csv_atomic(df, out_csv)
    df_filtered = _filter_cached_df(df, run_tag, anchor_distance)
    _plot_ctrl_regime_ser(df_filtered, out_fig)

    snr_col, snr_label, _ = _resolve_metric_column(df_filtered, "snr", prefer="q")
    df_delta = _build_ctrl_delta_df(df_filtered, ["rho_corr", "alpha_scale"], snr_prefer="q")
    if not df_delta.empty:
        df_delta["delta_ser"] = df_delta["ser_off"] - df_delta["ser_on"]
        _save_csv_atomic(df_delta, delta_csv)
        if snr_col:
            delta_label = f"Delta {snr_label}"
        else:
            delta_label = "Delta SNR (dB)"
        _plot_ctrl_regime_delta(df_delta, delta_fig, delta_label)
    return df


def main() -> None:
    args = _parse_args()
    if args.seeds <= 0:
        raise ValueError("--seeds must be a positive integer")
    global _SEED_WORKERS, _POINT_WORKERS
    _POINT_WORKERS = _resolve_point_workers(args.point_workers)
    if _POINT_WORKERS > 1:
        _SEED_WORKERS = 1
    else:
        _SEED_WORKERS = _resolve_seed_workers(args.seed_workers)
    if not args.no_log:
        setup_tee_logging(Path(args.logdir), prefix="sensitivity_study", fsync=args.fsync_logs)
    else:
        print("[log] File logging disabled by --no-log")

    pm = ProgressManager(args.progress, gui_session_meta={"resume": args.resume, "progress": args.progress})

    base_cfg = copy.deepcopy(_load_cfg())
    base_cfg.setdefault("pipeline", {})
    base_cfg.setdefault("detection", {})
    base_cfg["_cal_enable_isi"] = bool(args.enable_isi)
    base_cfg["pipeline"]["enable_isi"] = bool(args.enable_isi)
    if not args.enable_isi:
        base_cfg["pipeline"]["enable_isi_equalizer"] = False

    if _POINT_WORKERS > 1:
        print(f"[point-par] Stage 8 using {_POINT_WORKERS} point workers (seed parallel disabled)")
    elif _SEED_WORKERS > 1:
        print(f"[seed-par] Stage 8 using {_SEED_WORKERS} workers (P-cores only when detected)")

    anchor_distance = int(round(float(base_cfg["pipeline"].get("distance_um", 45.0))))
    seeds = list(range(args.seeds))
    anchor_ctrl = False
    nm_anchor, nm_anchor_source = _resolve_anchor_nm(
        base_cfg,
        anchor_distance,
        args.target_ser,
        seeds,
        args.detector_mode,
        args.freeze_calibration,
        args.enable_isi,
        anchor_ctrl,
    )

    base_cfg["pipeline"]["distance_um"] = anchor_distance
    Ts_anchor = calculate_dynamic_symbol_period(anchor_distance, base_cfg)
    base_cfg["pipeline"]["symbol_period_s"] = Ts_anchor
    _resolve_detection_window(base_cfg, Ts_anchor)
    base_cfg["sim"]["time_window_s"] = max(float(base_cfg["sim"].get("time_window_s", Ts_anchor)), Ts_anchor)
    nm_anchor, nm_anchor_source, nm_anchor_ser_before = _ensure_anchor_nm(
        base_cfg,
        anchor_distance,
        nm_anchor,
        args.target_ser,
        seeds,
        args.detector_mode,
        args.metric,
        nm_anchor_source,
    )
    run_tag = _build_run_tag(base_cfg, anchor_distance, nm_anchor, anchor_ctrl, args)
    run_tag = f"{run_tag}-isi" if args.enable_isi else f"{run_tag}-noisi"

    base_ctrl = bool(base_cfg["pipeline"].get("use_control_channel", True))
    ctrl_states: List[bool] = [True, False] if args.dual_ctrl else [base_ctrl]

    seed_hash = hashlib.sha1(json.dumps(list(seeds), sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]
    base_cfg.setdefault("analysis", {})["stage8_meta"] = {
        "metric": str(args.metric),
        "target_ser": float(args.target_ser),
        "seed_count": float(len(seeds)),
        "seeds_list_hash": seed_hash,
        "freeze_calibration": bool(args.freeze_calibration),
        "resume": bool(args.resume),
        "nm_anchor_used": float(nm_anchor) if math.isfinite(nm_anchor) else float("nan"),
        "nm_anchor_source": str(nm_anchor_source),
        "nm_anchor_ser_before": float(nm_anchor_ser_before) if math.isfinite(nm_anchor_ser_before) else float("nan"),
    }

    if args.freeze_calibration:
        global _STAGE8_FREEZE_SNAPSHOTS
        snapshots = _build_stage8_freeze_snapshots(
            base_cfg,
            anchor_distance,
            nm_anchor,
            ctrl_states,
            args.detector_mode,
            seeds,
        )
        if snapshots:
            base_cfg["_stage8_freeze_snapshots"] = snapshots
            _STAGE8_FREEZE_SNAPSHOTS = snapshots

    run_sensitivity_T(
        base_cfg,
        seeds,
        args.target_ser,
        anchor_distance,
        nm_anchor,
        detector_mode=args.detector_mode,
        freeze_calibration=args.freeze_calibration,
        metric=args.metric,
        ctrl_states=ctrl_states,
        run_tag=run_tag,
        force=args.force,
        resume=args.resume,
        pm=pm,
    )
    run_sensitivity_D(
        base_cfg,
        seeds,
        args.target_ser,
        anchor_distance,
        nm_anchor,
        detector_mode=args.detector_mode,
        freeze_calibration=args.freeze_calibration,
        metric=args.metric,
        ctrl_states=ctrl_states,
        run_tag=run_tag,
        force=args.force,
        resume=args.resume,
        pm=pm,
    )
    run_sensitivity_binding(
        base_cfg,
        seeds,
        args.target_ser,
        anchor_distance,
        nm_anchor,
        freeze_calibration=True,
        metric=args.metric,
        ctrl_states=ctrl_states,
        run_tag=run_tag,
        force=args.force,
        resume=args.resume,
        pm=pm,
    )
    run_sensitivity_device(
        base_cfg,
        seeds,
        args.target_ser,
        anchor_distance,
        nm_anchor,
        freeze_calibration=True,
        metric=args.metric,
        ctrl_states=ctrl_states,
        run_tag=run_tag,
        force=args.force,
        resume=args.resume,
        pm=pm,
    )
    run_sensitivity_correlation(
        base_cfg,
        seeds,
        args.target_ser,
        anchor_distance,
        nm_anchor,
        detector_mode=args.detector_mode,
        freeze_calibration=args.freeze_calibration,
        metric=args.metric,
        ctrl_states=ctrl_states,
        run_tag=run_tag,
        force=args.force,
        resume=args.resume,
        pm=pm,
    )
    run_ctrl_benefit_regime(
        base_cfg,
        seeds,
        args.target_ser,
        anchor_distance,
        nm_anchor,
        detector_mode=args.detector_mode,
        freeze_calibration=args.freeze_calibration,
        metric=args.metric,
        ctrl_states=ctrl_states,
        run_tag=run_tag,
        force=args.force,
        resume=args.resume,
        pm=pm,
    )

    print("[done] Parameter sensitivity sweeps completed.")
    pm.stop()


if __name__ == "__main__":
    main()

# Smoke check (manual):
# 1) Set config/default.yaml:
#    analysis:
#      corr_sweep_alpha_scale: 100
#    pipeline:
#      modulation: Hybrid
#      sequence_length: 32
# 2) Run: python -m analysis.studies.sensitivity_study --metric ser --freeze-calibration --seeds 2 --force
# Expect:
# - rho_signal_ctrl_used_* columns vary with rho_corr
# - CTRL-on SER lower than CTRL-off at high rho_corr (not necessarily at low rho_corr)

