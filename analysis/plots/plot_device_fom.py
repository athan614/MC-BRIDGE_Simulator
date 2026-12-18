#!/usr/bin/env python3
"""Plot receiver metrics versus OECT transconductance and capacitance.

Stage 3 stores ``gm_S`` in siemens and ``C_tot_F`` in farads; axis conversion is
performed only for display. Configured nominal values are drawn as references,
not inserted as simulated samples.
"""
from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import argparse
from pathlib import Path
from typing import Dict, Optional
import sys

import numpy as np
import pandas as pd
import yaml
import os
import matplotlib as mpl
if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[2]

results_dir = project_root / "results"
data_dir = results_dir / "data"
fig_dir = results_dir / "figures"

from analysis.common.ieee_plot_style import apply_ieee_style

MODES = ["MoSK", "CSK", "Hybrid"]


def _load_config_defaults() -> Dict[str, float]:
    cfg_path = project_root / "config" / "default.yaml"
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {"gm_S": 0.0, "C_tot_F": 0.0}
    try:
        oect = cfg.get("oect", {})
        return {
            "gm_S": float(oect.get("gm_S", 0.0)),
            "C_tot_F": float(oect.get("C_tot_F", 0.0)),
        }
    except Exception:
        return {"gm_S": 0.0, "C_tot_F": 0.0}


def _sqrt_snr_from_snr_db(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    sqrt_snr = 10 ** (values / 20.0)
    return sqrt_snr.mask(np.isneginf(values), 0.0)


def _resolve_metric_series(
    df: pd.DataFrame,
    mode: str,
    metric: str,
    hybrid_branch: str,
) -> Optional[pd.Series]:
    selected = metric
    if metric == "decision":
        if mode == "CSK":
            selected = "csk"
        elif mode == "Hybrid":
            selected = hybrid_branch
        else:
            selected = "mosk"

    if selected == "current":
        return df["delta_over_sigma_I"] if "delta_over_sigma_I" in df.columns else None
    if selected == "current_abs":
        return df["delta_over_sigma_I_abs"] if "delta_over_sigma_I_abs" in df.columns else None
    if selected == "charge":
        return df["delta_over_sigma_Q"] if "delta_over_sigma_Q" in df.columns else None
    if selected == "charge_abs":
        return df["delta_over_sigma_Q_abs"] if "delta_over_sigma_Q_abs" in df.columns else None
    if selected in ("mosk", "mosk_pooled"):
        if "delta_over_sigma_mosk" in df.columns:
            return df["delta_over_sigma_mosk"]
        if "delta_over_sigma" in df.columns:
            return df["delta_over_sigma"]
        if "snr_db_mosk" in df.columns:
            return _sqrt_snr_from_snr_db(df["snr_db_mosk"])
        return None
    if selected in ("mosk_amp0", "mosk_amp1", "mosk_amp_worst", "mosk_amp_mean"):
        col_map = {
            "mosk_amp0": ("delta_over_sigma_mosk_amp0", "snr_db_mosk_amp0"),
            "mosk_amp1": ("delta_over_sigma_mosk_amp1", "snr_db_mosk_amp1"),
            "mosk_amp_worst": ("delta_over_sigma_mosk_amp_worst", "snr_db_mosk_amp_worst"),
            "mosk_amp_mean": ("delta_over_sigma_mosk_amp_mean", "snr_db_mosk_amp_mean"),
        }
        delta_col, snr_col = col_map[selected]
        if delta_col in df.columns:
            return df[delta_col]
        if snr_col in df.columns:
            return _sqrt_snr_from_snr_db(df[snr_col])
        return None
    if selected == "amp":
        if "delta_over_sigma_amp" in df.columns:
            return df["delta_over_sigma_amp"]
        if "snr_db_amp" in df.columns:
            return _sqrt_snr_from_snr_db(df["snr_db_amp"])
        return None
    if selected == "csk":
        if "delta_over_sigma_csk_min" in df.columns:
            return df["delta_over_sigma_csk_min"]
        if "snr_db_csk_min" in df.columns:
            return _sqrt_snr_from_snr_db(df["snr_db_csk_min"])
        return None
    if selected == "min":
        if "delta_over_sigma_min" in df.columns:
            return df["delta_over_sigma_min"]
        if "snr_db" in df.columns:
            return _sqrt_snr_from_snr_db(df["snr_db"])
        return None
    return None


def _prepare_series(df: pd.DataFrame, param_type: str, value_col: str) -> Optional[pd.DataFrame]:
    if df.empty:
        return None
    subset = df[df["param_type"] == param_type].copy()
    if subset.empty:
        return None
    subset["param_value"] = pd.to_numeric(subset["param_value"], errors="coerce")
    subset[value_col] = pd.to_numeric(subset[value_col], errors="coerce")
    subset = subset.dropna(subset=["param_value", value_col])
    if subset.empty:
        return None
    grouped = (
        subset.groupby("param_value", as_index=False)
        .agg({value_col: "median"})
        .sort_values(by="param_value")
    )
    return grouped


def _load_mode_data(mode: str, suffix: str, use_ctrl: Optional[bool]) -> Optional[pd.DataFrame]:
    csv_path = data_dir / f"device_fom_{mode.lower()}{suffix}.csv"
    if not csv_path.exists():
        print(f"??  Missing data file: {csv_path}")
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"??  Could not read {csv_path}: {exc}")
        return None
    if use_ctrl is not None and "use_ctrl" in df.columns:
        df = df[df["use_ctrl"] == use_ctrl]
    if df.empty:
        return None
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot device FoM trends versus OECT parameters.")
    parser.add_argument("--variant", default="", help="Optional variant suffix used during analysis runs.")
    parser.add_argument(
        "--ctrl",
        choices=["on", "off", "any"],
        default="on",
        help="Select control-channel configuration to plot (default: on).",
    )
    parser.add_argument(
        "--metric",
        choices=[
            "decision",
            "mosk",
            "mosk_pooled",
            "mosk_amp0",
            "mosk_amp1",
            "mosk_amp_worst",
            "mosk_amp_mean",
            "amp",
            "csk",
            "min",
            "current_abs",
            "charge_abs",
            "current",
            "charge",
        ],
        default="decision",
        help="Metric to plot: decision-stat sqrt(SNR) (default) or explicit mosk/amp/csk/min/current/charge variants.",
    )
    parser.add_argument(
        "--domain",
        choices=["current", "charge"],
        default=None,
        help="Deprecated alias for --metric current/charge.",
    )
    parser.add_argument(
        "--hybrid-branch",
        choices=["mosk", "amp", "min"],
        default="mosk",
        help="When metric=decision, select which Hybrid branch to plot (default: mosk).",
    )
    args = parser.parse_args()

    suffix = f"_{args.variant}" if args.variant else ""
    if args.ctrl == "on":
        desired_ctrl: Optional[bool] = True
    elif args.ctrl == "off":
        desired_ctrl = False
    else:
        desired_ctrl = None

    metric = args.metric
    if args.domain is not None:
        metric = args.domain

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
    ax_gm, ax_c = axes

    if metric == "current":
        ylabel = r"$\Delta I_{\mathrm{diff}} / \sigma_{I,\mathrm{diff}}$"
        title_metric = "Delta-over-Sigma (current)"
    elif metric == "current_abs":
        ylabel = r"$|\Delta I_{\mathrm{diff}}| / \sigma_{I,\mathrm{diff}}$"
        title_metric = "Delta-over-Sigma (current, |·|)"
    elif metric == "charge":
        ylabel = r"$\Delta Q_{\mathrm{diff}} / \sigma_{Q,\mathrm{diff}}$"
        title_metric = "Delta-over-Sigma (charge)"
    elif metric == "charge_abs":
        ylabel = r"$|\Delta Q_{\mathrm{diff}}| / \sigma_{Q,\mathrm{diff}}$"
        title_metric = "Delta-over-Sigma (charge, |·|)"
    elif metric in ("mosk", "mosk_pooled"):
        ylabel = "MoSK decision-stat sqrt(SNR)"
        title_metric = "MoSK decision-stat sqrt(SNR)"
    elif metric == "mosk_amp0":
        ylabel = "MoSK decision-stat sqrt(SNR) (amp=0)"
        title_metric = "MoSK sqrt(SNR) (amp=0)"
    elif metric == "mosk_amp1":
        ylabel = "MoSK decision-stat sqrt(SNR) (amp=1)"
        title_metric = "MoSK sqrt(SNR) (amp=1)"
    elif metric == "mosk_amp_worst":
        ylabel = "MoSK decision-stat sqrt(SNR) (worst amp)"
        title_metric = "MoSK sqrt(SNR) (worst amp)"
    elif metric == "mosk_amp_mean":
        ylabel = "MoSK decision-stat sqrt(SNR) (mean amp)"
        title_metric = "MoSK sqrt(SNR) (mean amp)"
    elif metric == "amp":
        ylabel = "Hybrid amplitude decision-stat sqrt(SNR)"
        title_metric = "Hybrid amplitude decision-stat sqrt(SNR)"
    elif metric == "csk":
        ylabel = "CSK min-adjacent decision-stat sqrt(SNR)"
        title_metric = "CSK min-adjacent decision-stat sqrt(SNR)"
    elif metric == "min":
        ylabel = "Min-branch decision-stat sqrt(SNR)"
        title_metric = "Min-branch decision-stat sqrt(SNR)"
    else:
        ylabel = "Decision-stat sqrt(SNR) (mode-specific)"
        title_metric = "Decision-stat sqrt(SNR)"

    defaults = _load_config_defaults()

    plotted_any = False
    for mode in MODES:
        df_mode = _load_mode_data(mode, suffix, desired_ctrl)
        if df_mode is None:
            continue
        metric_series = _resolve_metric_series(df_mode, mode, metric, args.hybrid_branch)
        if metric_series is None:
            print(f"??  Skipping {mode}: metric '{metric}' unavailable")
            continue
        df_mode = df_mode.copy()
        df_mode["metric_value"] = metric_series

        gm_series = _prepare_series(df_mode, "gm_S", "metric_value")
        c_series = _prepare_series(df_mode, "C_tot_F", "metric_value")

        label = mode
        if mode == "Hybrid":
            if metric == "decision":
                label = f"Hybrid ({args.hybrid_branch})"
            elif metric in ("mosk", "mosk_pooled"):
                label = "Hybrid (mosk)"
            elif metric == "mosk_amp0":
                label = "Hybrid (mosk amp0)"
            elif metric == "mosk_amp1":
                label = "Hybrid (mosk amp1)"
            elif metric == "mosk_amp_worst":
                label = "Hybrid (mosk worst)"
            elif metric == "mosk_amp_mean":
                label = "Hybrid (mosk mean)"
            elif metric == "amp":
                label = "Hybrid (amp)"
            elif metric == "min":
                label = "Hybrid (min)"
        if gm_series is not None and not gm_series.empty:
            x = gm_series["param_value"].to_numpy(dtype=float) * 1e3  # S -> mS
            y = gm_series["metric_value"].to_numpy(dtype=float)
            ax_gm.plot(x, y, marker="o", linewidth=2, label=label)
            plotted_any = True
        if c_series is not None and not c_series.empty:
            x = c_series["param_value"].to_numpy(dtype=float) * 1e9  # F -> nF
            y = c_series["metric_value"].to_numpy(dtype=float)
            ax_c.plot(x, y, marker="o", linewidth=2, label=label)
            plotted_any = True

    ax_gm.set_xlabel("g_m (mS)")
    ax_gm.set_ylabel(ylabel)
    ax_gm.grid(True, alpha=0.3)
    if defaults["gm_S"] > 0:
        ax_gm.axvline(defaults["gm_S"] * 1e3, color="grey", linestyle="--", alpha=0.6)

    ax_c.set_xlabel("C_tot (nF)")
    ax_c.set_ylabel(ylabel)
    ax_c.grid(True, alpha=0.3)
    if defaults["C_tot_F"] > 0:
        ax_c.axvline(defaults["C_tot_F"] * 1e9, color="grey", linestyle="--", alpha=0.6)

    handles, labels = ax_gm.get_legend_handles_labels()
    if handles:
        ax_gm.legend(loc="best", fontsize=8)
    handles_c, labels_c = ax_c.get_legend_handles_labels()
    if handles_c and not handles:
        ax_c.legend(loc="best", fontsize=8)

    if not plotted_any:
        fig.text(0.5, 0.5, "No device FoM data available", ha="center", va="center")

    fig.suptitle(f"Device FoM: {title_metric} vs OECT Parameters", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))

    out_path = fig_dir / "fig_device_fom.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"? Saved: {out_path}")


if __name__ == "__main__":
    main()

