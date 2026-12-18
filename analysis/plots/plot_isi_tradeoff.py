"""
Plot the Stage 4 guard-factor and intersymbol-interference trade-off.

Loads results/data/isi_tradeoff_{mode}.csv for modes in {MoSK, CSK, Hybrid}
and produces results/figures/fig_isi_tradeoff.png.

CSV expected columns:
- guard_factor (or pipeline.guard_factor)
- ser
- symbol_period_s
- use_ctrl (optional)

Guard factor is dimensionless, ``symbol_period_s`` is in seconds, and SER is a
Monte Carlo proportion. CTRL branches are rendered separately when present.
"""
from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from pathlib import Path
import sys
import math
from typing import Dict, Optional
import numpy as np
import pandas as pd
import os
import matplotlib as mpl
if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")
import matplotlib.pyplot as plt
from pandas._typing import AggFuncTypeBase

project_root = Path(__file__).resolve().parents[2]

from analysis.common.ieee_plot_style import apply_ieee_style

def _median_numeric(series: pd.Series) -> float:
    return float(np.median(pd.to_numeric(series, errors='coerce')))

def _infer_symbol_counts(df: pd.DataFrame) -> pd.Series:
    if 'symbols_evaluated' in df.columns:
        return pd.to_numeric(df['symbols_evaluated'], errors='coerce')
    if 'sequence_length' in df.columns and 'num_runs' in df.columns:
        seq = pd.to_numeric(df['sequence_length'], errors='coerce')
        runs = pd.to_numeric(df['num_runs'], errors='coerce')
        return seq * runs
    return pd.Series(np.nan, index=df.index, dtype=float)

def _ser_floor(values: pd.Series, default_floor: float = 1e-6) -> pd.Series:
    floor = 0.5 / values
    valid = np.isfinite(floor) & (floor > 0)
    return floor.where(valid, other=default_floor)

def _gf_col(df: pd.DataFrame) -> Optional[str]:
    if 'guard_factor' in df.columns:
        return 'guard_factor'
    if 'pipeline.guard_factor' in df.columns:
        return 'pipeline.guard_factor'
    return None

def _nm_col(df: pd.DataFrame) -> Optional[str]:
    for key in ('Nm_per_symbol', 'pipeline.Nm_per_symbol', 'pipeline_Nm_per_symbol'):
        if key in df.columns:
            return key
    return None

def _try_load(fp: Path) -> Optional[pd.DataFrame]:
    if fp.exists():
        return pd.read_csv(fp)
    return None

def main() -> None:
    apply_ieee_style()
    results_dir = project_root / "results"
    data_dir = results_dir / "data"
    figs_dir = results_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    dfs: Dict[str, pd.DataFrame] = {}
    for m in ['MoSK', 'CSK', 'Hybrid']:
        df = _try_load(data_dir / f"isi_tradeoff_{m.lower()}.csv")
        if df is not None and not df.empty:
            dfs[m] = df

    plt.figure(figsize=(10.5, 5.8))
    ax = plt.gca()
    ax_ratio = None
    plotted = False
    ratio_plotted = False

    for m, df in dfs.items():
        df = df.copy()
        gfcol = _gf_col(df)
        nm_col = _nm_col(df)
        if gfcol is None or 'ser' not in df.columns:
            continue
        df["__symbol_count"] = _infer_symbol_counts(df)

        def _agg_map(frame: pd.DataFrame) -> Dict[str, AggFuncTypeBase]:
            agg: Dict[str, AggFuncTypeBase] = {
                'ser': 'median',
                'symbol_period_s': _median_numeric,
            }
            if "__symbol_count" in frame.columns:
                agg["__symbol_count"] = _median_numeric
            if 'isi_ratio_mean' in frame.columns:
                agg['isi_ratio_mean'] = _median_numeric
            return agg

        if 'use_ctrl' in df.columns and df['use_ctrl'].nunique() > 1:
            for ctrl_state, grp in df.groupby('use_ctrl'):
                g = grp.groupby(gfcol, as_index=False).agg(_agg_map(grp)).sort_values(gfcol)
                ls = '-' if bool(ctrl_state) else '--'
                lbl = f"{m} - {'CTRL' if bool(ctrl_state) else 'no CTRL'}"
                if nm_col is not None and nm_col in grp.columns:
                    nm_vals = pd.to_numeric(grp[nm_col], errors='coerce')
                    if nm_vals.notna().any():
                        nm_val = float(np.nanmedian(nm_vals))
                        if math.isfinite(nm_val):
                            lbl = f"{lbl} (Nm={int(round(nm_val)):,d})"
                if "__symbol_count" in g.columns:
                    counts = pd.to_numeric(g["__symbol_count"], errors="coerce")
                else:
                    counts = pd.Series(np.nan, index=g.index, dtype=float)
                floor = _ser_floor(counts)
                ser_vals = pd.to_numeric(g["ser"], errors="coerce")
                ser_plot = np.maximum(ser_vals, floor)
                line = ax.semilogy(g[gfcol], ser_plot, marker='o', linewidth=2, linestyle=ls, label=lbl)[0]
                if 'isi_ratio_mean' in g.columns and not g['isi_ratio_mean'].isna().all():
                    if ax_ratio is None:
                        ax_ratio = ax.twinx()
                        ax_ratio.set_yscale('log')
                        ax_ratio.set_ylabel('ISI ratio (ISI / signal)')
                        ax_ratio.grid(False)
                    ratio_vals = np.maximum(pd.to_numeric(g['isi_ratio_mean'], errors='coerce'), 1e-8)
                    ax_ratio.plot(g[gfcol], ratio_vals, linestyle=':', marker='s', linewidth=1.6,
                                  color=line.get_color(), alpha=0.8, label=f"{lbl} (ISI ratio)")
                    ratio_plotted = True
                plotted = True
        else:
            g = df.groupby(gfcol, as_index=False).agg(_agg_map(df)).sort_values(gfcol)
            lbl = m
            if nm_col is not None and nm_col in df.columns:
                nm_vals = pd.to_numeric(df[nm_col], errors='coerce')
                if nm_vals.notna().any():
                    nm_val = float(np.nanmedian(nm_vals))
                    if math.isfinite(nm_val):
                        lbl = f"{lbl} (Nm={int(round(nm_val)):,d})"
            if "__symbol_count" in g.columns:
                counts = pd.to_numeric(g["__symbol_count"], errors="coerce")
            else:
                counts = pd.Series(np.nan, index=g.index, dtype=float)
            floor = _ser_floor(counts)
            ser_vals = pd.to_numeric(g["ser"], errors="coerce")
            ser_plot = np.maximum(ser_vals, floor)
            line = ax.semilogy(g[gfcol], ser_plot, marker='o', linewidth=2, label=lbl)[0]
            if 'isi_ratio_mean' in g.columns and not g['isi_ratio_mean'].isna().all():
                if ax_ratio is None:
                    ax_ratio = ax.twinx()
                    ax_ratio.set_yscale('log')
                    ax_ratio.set_ylabel('ISI ratio (ISI / signal)')
                    ax_ratio.grid(False)
                ratio_vals = np.maximum(pd.to_numeric(g['isi_ratio_mean'], errors='coerce'), 1e-8)
                ax_ratio.plot(g[gfcol], ratio_vals, linestyle=':', marker='s', linewidth=1.6,
                              color=line.get_color(), alpha=0.8, label=f"{m} (ISI ratio)")
                ratio_plotted = True
            plotted = True

    ax.set_xlabel('Guard parameter g  (Ts = (1+g)*t95; g may be negative)')
    ax.set_ylabel('SER with ISI enabled')
    ax.set_title('ISI Robustness: SER vs Guard Parameter (Ts/t95 sweep)')
    ax.grid(True, which='both', ls='--', alpha=0.3)
    ax.axhline(0.01, color='k', ls=':', alpha=0.6)
    ax.legend(ncol=2, loc='upper left')
    if ax_ratio and ratio_plotted:
        ax_ratio.legend(loc='lower right', fontsize=9)

    # Secondary axis: median Ts, if available (rough guide)
    try:
        guard_union = None
        Ts_median = None
        for m, df in dfs.items():
            gfcol = _gf_col(df)
            if gfcol is None or 'symbol_period_s' not in df.columns:
                continue
            # Use the full dataset for Ts median (regardless of CTRL state)
            g = df.groupby(gfcol, as_index=False).agg({'symbol_period_s': 'median'}).sort_values(gfcol)
            if guard_union is None:
                guard_union = g[gfcol].to_numpy()
                Ts_median = g['symbol_period_s'].to_numpy()
            else:
                if len(g) >= len(guard_union):
                    guard_union = g[gfcol].to_numpy()
                    Ts_median = g['symbol_period_s'].to_numpy()
        if guard_union is not None and Ts_median is not None:
            ax2 = ax.twinx()
            ax2.plot(guard_union, Ts_median, 'k-.', linewidth=1.4, marker='.', ms=6, alpha=0.7)
            ax2.set_ylabel('Median Ts (s)')
    except Exception:
        pass

    plt.tight_layout()
    out_path = figs_dir / "fig_isi_tradeoff.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✓ ISI trade-off figure saved to {out_path}")

if __name__ == "__main__":
    main()

