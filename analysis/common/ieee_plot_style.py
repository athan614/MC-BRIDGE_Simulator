"""Shared IEEE-oriented Matplotlib defaults for publication figures.

Usage:
    from analysis.common.ieee_plot_style import apply_ieee_style, okabe_ito
    apply_ieee_style()

Callers may supply local overrides; keep global defaults conservative so new
figure modules inherit consistent typography and accessible colours.
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib as mpl
from cycler import cycler
from typing import Dict, Any

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

# Okabe–Ito palette remains distinguishable in print and for common colour-vision deficiencies.
okabe_ito = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # magenta
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

def apply_ieee_style(overrides: Dict[str, Any] | None = None) -> None:
    """Apply compact IEEE-friendly defaults plus optional per-figure overrides."""
    rc = {
        # Fonts
        "font.family": "serif",
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        # Lines & markers
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        # Figure layout
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        # Grid
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        # Color cycle
        "axes.prop_cycle": cycler(color=okabe_ito),
    }
    if overrides:
        rc.update(overrides)
    mpl.rcParams.update(rc)

