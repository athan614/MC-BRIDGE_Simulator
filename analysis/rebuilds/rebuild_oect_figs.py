"""Rebuild the OECT electrical-noise validation figures.

The renderer uses the same sequence-continuous, one-sided PSD convention as
the receiver pipeline.  Electrical sampling is independent of the molecular
transport grid, the low-frequency plateau is fixed by configuration, and each
thermal, flicker, and drift component has an explicit three-channel
correlation matrix.

Outputs in ``results/figures/notebook_replicas`` are kept stable:

* ``oect_differential_psd.png`` compares raw and CTRL-referenced noise.
* ``oect_noise_breakdown.png`` compares generated component spectra with the
  configured analytical PSDs.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib as mpl

if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch  # type: ignore[import-untyped]
import yaml

project_root = Path(__file__).resolve().parents[2]

from analysis.common.ieee_plot_style import apply_ieee_style, okabe_ito  # noqa: E402
from src.constants import BOLTZMANN  # noqa: E402
from src.mc_receiver import oect as oect_mod  # noqa: E402
from src.mc_receiver.config_utils import resolve_oect_dc_current  # noqa: E402
from src.mc_receiver.noise import (  # noqa: E402
    NOISE_COMPONENTS,
    ContinuousNoiseRecord,
    OneSidedPSDSpec,
    analytical_charge_covariances,
    generate_continuous_noise,
    one_sided_component_psd,
    validate_correlation_matrix,
)

DEFAULT_RECORD_DURATION_S = 200.0


@dataclass(frozen=True)
class NoiseFigureModel:
    """Resolved OECT electrical-noise assumptions."""

    spec: OneSidedPSDSpec
    correlations: Mapping[str, NDArray[np.float64]]
    sample_rate_hz: float
    decision_window_s: float
    ctrl_reference_gain: float


def _mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = parent.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping.")
    return value


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return result


def _legacy_colored_rho(noise: Mapping[str, Any]) -> float:
    values = [
        _finite(noise[key], f"noise.{key}")
        for key in ("rho_corr", "rho_correlated")
        if key in noise and noise[key] is not None
    ]
    if len(values) == 2 and not np.isclose(values[0], values[1]):
        raise ValueError("noise.rho_corr and noise.rho_correlated must agree.")
    return values[0] if values else 0.9


def _equicorrelation(rho: float) -> NDArray[np.float64]:
    matrix = np.full((3, 3), rho, dtype=float)
    np.fill_diagonal(matrix, 1.0)
    return validate_correlation_matrix(matrix, name="legacy_colored_correlation")


def _resolve_component_correlations(
    noise: Mapping[str, Any],
) -> dict[str, NDArray[np.float64]]:
    """Return explicit matrices for all three physical noise components."""

    nested = noise.get("correlation_matrices", {})
    if not isinstance(nested, Mapping):
        raise ValueError("noise.correlation_matrices must be a mapping.")
    unknown = set(nested) - set(NOISE_COMPONENTS)
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ValueError(f"Unknown noise correlation components: {names}.")

    identity = np.eye(3, dtype=float)
    colored = _equicorrelation(_legacy_colored_rho(noise))
    resolved: dict[str, NDArray[np.float64]] = {}
    for component in NOISE_COMPONENTS:
        candidate = nested.get(component)
        if candidate is None:
            candidate = identity if component == "thermal" else colored
        resolved[component] = validate_correlation_matrix(
            candidate,
            name=f"noise.correlation_matrices.{component}",
        )
    return resolved


def _decision_window_s(cfg: Mapping[str, Any], symbol_duration_s: float) -> float:
    detection = _mapping(cfg, "detection")
    policy = str(detection.get("decision_window_policy", "fraction_of_ts")).lower()
    if policy in {"fraction_of_ts", "fraction", "frac", "tail", "tail_fraction"}:
        fraction = _positive(
            detection.get("decision_window_fraction", 0.6),
            "detection.decision_window_fraction",
        )
        return min(fraction, 1.0) * symbol_duration_s
    if policy in {"full_ts", "full", "ts"}:
        return symbol_duration_s
    if policy in {"fixed", "fixed_window", "seconds"}:
        return min(
            _positive(
                detection.get("decision_window_s", symbol_duration_s),
                "detection.decision_window_s",
            ),
            symbol_duration_s,
        )
    raise ValueError(f"Unsupported detection.decision_window_policy {policy!r}.")


def _build_noise_figure_model(cfg: Mapping[str, Any]) -> NoiseFigureModel:
    """Resolve the exact electrical model used to render the validation figures."""

    sim = _mapping(cfg, "sim")
    oect = _mapping(cfg, "oect")
    noise = _mapping(cfg, "noise")
    pipeline = _mapping(cfg, "pipeline")

    temperature_K = _positive(sim.get("temperature_K", 310.0), "sim.temperature_K")
    resistance_ohm = _positive(oect.get("R_ch_Ohm"), "oect.R_ch_Ohm")
    gm_S = _positive(oect.get("gm_S"), "oect.gm_S")
    current = resolve_oect_dc_current(oect, gm_S=gm_S)

    alpha_h = _finite(noise.get("alpha_H", 0.0), "noise.alpha_H")
    carrier_count = _positive(noise.get("N_c"), "noise.N_c")
    drift_hz = _finite(noise.get("K_d_Hz", 0.0), "noise.K_d_Hz")
    if alpha_h < 0.0:
        raise ValueError("noise.alpha_H must be non-negative.")
    if drift_hz < 0.0:
        raise ValueError("noise.K_d_Hz must be non-negative.")

    bandwidth_hz = _positive(
        noise.get("detection_bandwidth_Hz", cfg.get("detection_bandwidth_Hz", 50.0)),
        "noise.detection_bandwidth_Hz",
    )
    sample_rate_hz = _positive(
        noise.get("sample_rate_Hz", max(200.0, 2.0 * bandwidth_hz)),
        "noise.sample_rate_Hz",
    )
    if sample_rate_hz < 2.0 * bandwidth_hz:
        raise ValueError(
            "noise.sample_rate_Hz must be at least twice "
            "noise.detection_bandwidth_Hz."
        )
    low_frequency_cutoff_hz = _positive(
        noise.get("low_frequency_cutoff_Hz", 1.0e-3),
        "noise.low_frequency_cutoff_Hz",
    )

    i_dc = float(current.resolved_A)
    spec = OneSidedPSDSpec(
        thermal_psd_A2_per_Hz=4.0 * BOLTZMANN * temperature_K / resistance_ohm,
        flicker_coefficient_A2=(alpha_h / carrier_count) * i_dc**2,
        drift_coefficient_A2_Hz=drift_hz * i_dc**2,
        bandwidth_hz=bandwidth_hz,
        low_frequency_cutoff_hz=low_frequency_cutoff_hz,
    )

    symbol_duration_s = _positive(
        pipeline.get("symbol_period_s", sim.get("time_window_s", 20.0)),
        "pipeline.symbol_period_s",
    )
    ctrl_gain = _finite(
        pipeline.get("ctrl_reference_gain", 1.0),
        "pipeline.ctrl_reference_gain",
    )
    if ctrl_gain < 0.0:
        raise ValueError("pipeline.ctrl_reference_gain must be non-negative.")

    return NoiseFigureModel(
        spec=spec,
        correlations=_resolve_component_correlations(noise),
        sample_rate_hz=sample_rate_hz,
        decision_window_s=_decision_window_s(cfg, symbol_duration_s),
        ctrl_reference_gain=ctrl_gain,
    )


def _load_cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    cfg_path = project_root / "config" / "default.yaml"
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config/default.yaml must contain a mapping.")
        cfg = loaded

    cfg.setdefault("sim", {}).setdefault("dt_s", 0.01)
    cfg.setdefault("sim", {}).setdefault("temperature_K", 310.0)
    cfg.setdefault("oect", {})
    for key, value in oect_mod.default_params().items():
        cfg["oect"].setdefault(key, value)
    cfg.setdefault("noise", {})
    cfg["noise"].setdefault("sample_rate_Hz", 200.0)
    cfg["noise"].setdefault("low_frequency_cutoff_Hz", 1.0e-3)
    cfg["noise"].setdefault("detection_bandwidth_Hz", 50.0)
    cfg.setdefault("pipeline", {}).setdefault(
        "symbol_period_s", cfg["sim"].get("time_window_s", 20.0)
    )
    cfg.setdefault("detection", {}).setdefault("decision_window_fraction", 0.6)
    return cfg


def _record_duration_s(cfg: Mapping[str, Any], model: NoiseFigureModel) -> float:
    noise = _mapping(cfg, "noise")
    duration = _positive(
        noise.get("figure_record_duration_s", DEFAULT_RECORD_DURATION_S),
        "noise.figure_record_duration_s",
    )
    exact_samples = duration * model.sample_rate_hz
    if not np.isclose(exact_samples, round(exact_samples), rtol=0.0, atol=1e-9):
        raise ValueError(
            "noise.figure_record_duration_s must contain an integer number of "
            "electrical samples."
        )
    return duration


def _generate_record(
    cfg: Mapping[str, Any], model: NoiseFigureModel, *, seed: int
) -> ContinuousNoiseRecord:
    """Generate one colored-noise realization over the complete figure record."""

    return generate_continuous_noise(
        model.spec,
        duration_s=_record_duration_s(cfg, model),
        sample_rate_hz=model.sample_rate_hz,
        correlations=model.correlations,
        rng=seed,
    )


def _psd(x: NDArray[np.float64], fs: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nperseg = min(len(x), 8_192)
    frequencies, density = welch(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
    )
    return np.asarray(frequencies, dtype=float), np.asarray(density, dtype=float)


def _theoretical_current_psds(
    frequencies_hz: NDArray[np.float64], model: NoiseFigureModel
) -> dict[str, NDArray[np.float64]]:
    """Return analytical raw, referenced, and DA component one-sided PSDs."""

    component_psds = one_sided_component_psd(frequencies_hz, model.spec)
    raw = np.zeros_like(frequencies_hz, dtype=float)
    referenced = np.zeros_like(frequencies_hz, dtype=float)
    output: dict[str, NDArray[np.float64]] = {}
    gain = model.ctrl_reference_gain
    for component in NOISE_COMPONENTS:
        psd = component_psds[component]
        raw += psd[0]
        cross = model.correlations[component][0, 2] * np.sqrt(psd[0] * psd[2])
        referenced += psd[0] + gain**2 * psd[2] - 2.0 * gain * cross
        output[component] = np.asarray(psd[0], dtype=float)
    output["raw"] = raw
    output["referenced"] = np.maximum(referenced, 0.0)
    output["total"] = raw
    return output


def _charge_noise_summary(model: NoiseFigureModel) -> dict[str, float]:
    """Return exact raw and referenced charge variances for the decision window."""

    covariances = analytical_charge_covariances(
        model.spec,
        decision_window_s=model.decision_window_s,
        correlations=model.correlations,
    )
    total = covariances["total"]
    projection = np.asarray([1.0, 0.0, -model.ctrl_reference_gain], dtype=float)
    raw_variance = float(total[0, 0])
    referenced_variance = float(projection @ total @ projection)
    if referenced_variance < 0.0 and abs(referenced_variance) < 1e-12 * raw_variance:
        referenced_variance = 0.0
    if referenced_variance < 0.0:
        raise RuntimeError("Referenced analytical charge variance is negative.")
    return {
        "raw_variance_C2": raw_variance,
        "referenced_variance_C2": referenced_variance,
        "raw_std_C": math.sqrt(raw_variance),
        "referenced_std_C": math.sqrt(referenced_variance),
        "std_ratio": (
            math.sqrt(referenced_variance / raw_variance)
            if raw_variance > 0.0
            else float("nan")
        ),
    }


def _model_frequency_grid(model: NoiseFigureModel) -> NDArray[np.float64]:
    lower = max(model.spec.low_frequency_cutoff_hz / 10.0, 1.0e-8)
    return np.geomspace(lower, model.spec.bandwidth_hz, 2_000)


def _positive_frequency_slice(
    frequencies: NDArray[np.float64], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    keep = (frequencies > 0.0) & (values > 0.0)
    return frequencies[keep], values[keep]


def _set_model_psd_limits(
    ax: plt.Axes, model_arrays: tuple[NDArray[np.float64], ...]
) -> None:
    positive = np.concatenate([values[values > 0.0] for values in model_arrays])
    lower = float(np.min(positive)) / 3.0
    upper = float(np.max(positive)) * 3.0
    ax.set_ylim(lower, upper)


def _atomic_save(fig: plt.Figure, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = outpath.with_suffix(outpath.suffix + ".tmp")
    fig.savefig(tmp, dpi=300, bbox_inches="tight", pad_inches=0.02, format="png")
    plt.close(fig)
    os.replace(tmp, outpath)
    print(f"Saved: {outpath}")


def fig_differential_psd(cfg: Mapping[str, Any]) -> None:
    """Plot raw and CTRL-referenced PSDs from one continuous realization."""

    apply_ieee_style()
    model = _build_noise_figure_model(cfg)
    record = _generate_record(cfg, model, seed=123)
    raw_current = record.total_A[0]
    referenced_current = raw_current - model.ctrl_reference_gain * record.total_A[2]

    empirical_f, empirical_raw = _psd(raw_current, model.sample_rate_hz)
    _, empirical_referenced = _psd(referenced_current, model.sample_rate_hz)
    model_f = _model_frequency_grid(model)
    theory = _theoretical_current_psds(model_f, model)
    charge = _charge_noise_summary(model)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    raw_color, referenced_color = okabe_ito[0], okabe_ito[1]
    f, p = _positive_frequency_slice(empirical_f, empirical_raw)
    ax.loglog(f, p, color=raw_color, label="Generated DA", lw=1.5)
    f, p = _positive_frequency_slice(empirical_f, empirical_referenced)
    ax.loglog(f, p, color=referenced_color, label="Generated DA-CTRL", lw=1.5)
    ax.loglog(
        model_f,
        theory["raw"],
        color=raw_color,
        ls="--",
        lw=1.2,
        label="Analytical DA",
    )
    ax.loglog(
        model_f,
        theory["referenced"],
        color=referenced_color,
        ls="--",
        lw=1.2,
        label="Analytical DA-CTRL",
    )
    ax.axvline(
        model.spec.low_frequency_cutoff_hz,
        color="0.35",
        ls=":",
        lw=1.0,
        label="Fixed low-frequency cutoff",
    )
    ax.set_xlim(model_f[0], model.spec.bandwidth_hz)
    _set_model_psd_limits(ax, (theory["raw"], theory["referenced"]))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"One-sided PSD (A$^2$/Hz)")
    ax.set_title("Sequence-continuous OECT noise with CTRL referencing")
    ax.text(
        0.03,
        0.04,
        (
            rf"$W={model.decision_window_s:g}$ s" "\n"
            rf"Analytical $\sigma_Q$ ratio = {charge['std_ratio']:.3f}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
    )
    ax.grid(True, which="both", ls="--", alpha=0.25)
    ax.legend(loc="best", ncol=2)

    _atomic_save(
        fig,
        project_root / "results/figures/notebook_replicas/oect_differential_psd.png",
    )


def fig_noise_budget(cfg: Mapping[str, Any]) -> None:
    """Plot generated and analytical thermal, flicker, and drift spectra."""

    apply_ieee_style()
    model = _build_noise_figure_model(cfg)
    record = _generate_record(cfg, model, seed=456)
    model_f = _model_frequency_grid(model)
    theory = _theoretical_current_psds(model_f, model)

    labels = {
        "thermal": "Thermal",
        "flicker": r"Flicker $1/f$",
        "drift": r"Drift $1/f^2$",
    }
    colors = {
        "thermal": okabe_ito[0],
        "flicker": okabe_ito[1],
        "drift": okabe_ito[2],
    }
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for component in NOISE_COMPONENTS:
        empirical_f, empirical_psd = _psd(
            record.components_A[component][0], model.sample_rate_hz
        )
        f, p = _positive_frequency_slice(empirical_f, empirical_psd)
        ax.loglog(f, p, color=colors[component], lw=1.3)
        ax.loglog(
            model_f,
            theory[component],
            color=colors[component],
            ls="--",
            lw=1.1,
        )

    empirical_f, empirical_total = _psd(record.total_A[0], model.sample_rate_hz)
    f, p = _positive_frequency_slice(empirical_f, empirical_total)
    ax.loglog(f, p, color="black", lw=1.7)
    ax.loglog(model_f, theory["total"], color="black", ls="--", lw=1.4)
    ax.axvline(model.spec.low_frequency_cutoff_hz, color="0.35", ls=":", lw=1.0)
    ax.set_xlim(model_f[0], model.spec.bandwidth_hz)
    _set_model_psd_limits(
        ax,
        tuple(theory[component] for component in NOISE_COMPONENTS)
        + (theory["total"],),
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"One-sided PSD (A$^2$/Hz)")
    ax.set_title("OECT current-noise budget and analytical closure")
    ax.grid(True, which="both", ls="--", alpha=0.25)

    component_handles = [
        Line2D([0], [0], color=colors[name], label=labels[name])
        for name in NOISE_COMPONENTS
    ]
    component_handles.append(Line2D([0], [0], color="black", label="Total"))
    style_handles = [
        Line2D([0], [0], color="0.25", ls="-", label="Generated"),
        Line2D([0], [0], color="0.25", ls="--", label="Analytical"),
    ]
    first_legend = ax.legend(handles=component_handles, loc="upper right")
    ax.add_artist(first_legend)
    ax.legend(handles=style_handles, loc="lower left")

    _atomic_save(
        fig,
        project_root / "results/figures/notebook_replicas/oect_noise_breakdown.png",
    )


def main() -> None:
    cfg = _load_cfg()
    fig_differential_psd(cfg)
    fig_noise_budget(cfg)


if __name__ == "__main__":
    main()
