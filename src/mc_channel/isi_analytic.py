"""Analytical intersymbol-interference helpers for the passive channel.

The coefficient interface is deliberately independent of the Monte Carlo
receiver, allowing alternative truncation rules and analytical overlays to be
added without changing symbol generation.
"""
from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Any, Dict

import numpy as np

from src.constants import ELEMENTARY_CHARGE, get_nt_params
from src.mc_channel.timing import active_transmitter_channels, channel_distance_m
from src.mc_receiver.binding import mean_binding
from .transport import finite_burst_concentration

__all__ = [
    "window_coefficients",
    "tail_threshold_isi_memory_symbols",
    "gaussian_ser_binary",
    "predicted_stats_mosk",
]


def _positive_integer_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    if isinstance(value, int):
        count = int(value)
    else:
        text = str(value).strip().replace("_", "")
        try:
            number = Decimal(text)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{name} must be a positive integer.") from exc
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"{name} must be a positive integer.")
        count = int(number)
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return count


def window_coefficients(
    distance_m: float,
    Ts: float,
    win_s: float,
    cfg: Dict[str, Any],
    k_max: int = 200,
    nt_name: str = "DA",
    stop_early: bool = True,
    window_start_s: float | None = None,
) -> np.ndarray:
    """
    Return decision-window coefficients h_k(r, Ts, W).

    Each coefficient is the window-averaged molar concentration contributed
    by a unit-molecule release emitted ``k`` symbols earlier:

        h_k = (1 / W) * integral [p_rel * Gbar](r, t + k Ts) dt

    over the tail-anchored decision window t in [Ts - W, Ts]. The same finite
    release profile, point or square-area observer, and boundary configured
    for the production transport path are used here. ``window_start_s`` moves
    the window to t in [start, start + W] for the offset readout anchor.
    """
    sim_cfg = cfg.get("sim", {})
    dt = float(sim_cfg.get("dt_s", 0.01))
    if dt <= 0:
        raise ValueError("dt_s must be positive")

    # Coefficients use the same discrete sampling grid as the runtime detector.
    t_local = np.arange(0.0, max(win_s, dt), dt)
    if t_local.size == 0:
        t_local = np.array([0.0])

    h_vals = []
    max_ref = 0.0

    for k in range(int(max(0, k_max)) + 1):
        if window_start_s is None:
            t0 = k * Ts + (Ts - win_s)
        else:
            t0 = k * Ts + float(window_start_s)
        t_abs = t0 + t_local
        unit_concentration = finite_burst_concentration(
            1.0,
            float(distance_m),
            t_abs,
            cfg,
            nt_name,
        )
        hk = float(np.trapezoid(unit_concentration, dx=dt)) / win_s
        h_vals.append(hk)
        max_ref = max(max_ref, abs(hk))
        if stop_early and k > 5 and max_ref > 0 and abs(hk) < 1e-6 * max_ref:
            break

    return np.asarray(h_vals, dtype=float)


def _legacy_memory_fallback(cfg: Dict[str, Any]) -> int:
    pipeline = cfg.get("pipeline", {})
    for key in ("isi_memory_symbols", "isi_memory"):
        value = pipeline.get(key)
        if value is not None:
            return max(2, _positive_integer_count(value, f"pipeline.{key}"))
    return 2


def tail_threshold_isi_memory_symbols(
    cfg: Dict[str, Any],
    distance_um: float,
    Ts: float,
    W: float,
    *,
    eps: float = 1e-3,
    max_symbols: int = 60,
) -> int:
    """
    Select the ISI truncation depth from a relative tail-mass threshold.

    For each active transmitter species, choose the smallest ``K >= 2`` for
    which ``sum(h_k, k >= K) <= eps * h_0``, then use the largest selected
    depth across the active channels. The result is capped by ``max_symbols``.
    If a channel cannot be evaluated, the configured fallback depth keeps
    existing configurations usable.
    """
    fallback = _legacy_memory_fallback(cfg)
    cap = max(2, _positive_integer_count(max_symbols, "max_symbols"))
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        eps = 1e-3

    # The offset readout anchor evaluates the coefficients on its own interval.
    # Other anchors call window_coefficients exactly as before.
    detection = cfg.get("detection", {})
    window_kwargs: Dict[str, Any] = {}
    if (
        isinstance(detection, dict)
        and str(detection.get("decision_window_anchor", "")).strip().lower() == "offset"
        and detection.get("decision_window_start_s") is not None
    ):
        window_kwargs["window_start_s"] = float(detection["decision_window_start_s"])

    try:
        selected_memory: list[int] = []
        for channel in active_transmitter_channels(cfg):
            distance_m = channel_distance_m(cfg, channel, fallback_distance_um=float(distance_um))
            coeffs = window_coefficients(
                distance_m,
                float(Ts),
                float(W),
                cfg,
                k_max=cap,
                nt_name=channel,
                stop_early=False,
                **window_kwargs,
            )
            coeffs_arr = np.asarray(coeffs, dtype=float)
            if coeffs_arr.size < 2 or not np.isfinite(coeffs_arr).any():
                continue

            coeffs_clean = np.nan_to_num(coeffs_arr, nan=0.0, posinf=0.0, neginf=0.0)
            coeffs_clean = np.maximum(coeffs_clean, 0.0)
            h0 = float(coeffs_clean[0]) if coeffs_clean.size else float("nan")
            if not (math.isfinite(h0) and h0 > 0.0):
                h0 = float(np.nanmax(coeffs_clean)) if coeffs_clean.size else float("nan")
            if not (math.isfinite(h0) and h0 > 0.0):
                continue

            tail_sums = np.cumsum(coeffs_clean[::-1])[::-1]
            max_k = min(cap, max(2, coeffs_clean.size))
            threshold = float(eps) * h0
            memory_k = max_k
            for k in range(2, max_k + 1):
                tail_val = float(tail_sums[k]) if k < tail_sums.size else 0.0
                if tail_val <= threshold:
                    memory_k = int(k)
                    break
            selected_memory.append(int(memory_k))

        if selected_memory:
            return int(max(selected_memory))
        return min(cap, fallback)
    except Exception:
        return min(cap, fallback)


def gaussian_ser_binary(mu0: float, mu1: float, sigma0: float, sigma1: float) -> float:
    """
    Equal-variance Gaussian SER bracketing formula for two hypotheses.

    When ``sigma0`` and ``sigma1`` differ, their variances are pooled for the
    same equal-variance bracketing use case; the result is not an
    unequal-variance optimum.
    """
    var = max(0.5 * (sigma0 ** 2 + sigma1 ** 2), 1e-18)
    sigma_eff = math.sqrt(var)
    arg = abs(mu1 - mu0) / (2.0 * math.sqrt(2.0) * sigma_eff)
    return 0.5 * math.erfc(arg)


def predicted_stats_mosk(Nm: float, h: np.ndarray, cfg: Dict[str, Any]) -> tuple[float, float, float, float]:
    """
    Return a coarse MoSK mean proxy for the analytic overlay script.

    This helper approximates the mean-charge model by:
    1. using h[0] as the window-averaged molar concentration coefficient,
    2. approximating the within-window concentration as constant at c_bar,
    3. evolving deterministic Langmuir binding on that constant profile, and
    4. integrating the resulting OECT current over the decision window.

    It remains a low-order proxy because it replaces the true time-varying
    concentration trajectory within the window by its average.
    """
    oect = cfg.get("oect", {})
    gm = float(oect.get("gm_S", 0.001))
    C_tot = float(oect.get("C_tot_F", 1e-7))
    if C_tot <= 0:
        return 0.0, 0.0, 0.0, 0.0

    detection = cfg.get("detection", {})
    sim_cfg = cfg.get("sim", {})
    win_s = float(detection.get("decision_window_s", cfg.get("pipeline", {}).get("symbol_period_s", 0.0)))
    dt = float(sim_cfg.get("dt_s", 0.01))
    if win_s <= 0 or dt <= 0:
        return 0.0, 0.0, 0.0, 0.0

    own_cbar = float(Nm) * float(h[0] if h.size > 0 else 0.0)
    n_steps = max(2, int(round(win_s / dt)) + 1)

    def _mean_charge_for_species(nt_name: str, c_bar: float) -> float:
        if not math.isfinite(c_bar) or c_bar <= 0.0:
            return 0.0
        conc_profile = np.full(n_steps, c_bar, dtype=float)
        bound_mean = mean_binding(conc_profile, nt_name, cfg, initial_bound=0.0)
        q_eff = float(get_nt_params(cfg, nt_name)["q_eff_e"])
        current_mean = (gm * q_eff * ELEMENTARY_CHARGE / C_tot) * bound_mean
        return float(np.trapezoid(current_mean, dx=dt))

    charge_da = _mean_charge_for_species("DA", own_cbar)
    charge_sero = _mean_charge_for_species("SERO", own_cbar)
    sign_da = 1.0 if float(get_nt_params(cfg, "DA")["q_eff_e"]) >= 0 else -1.0
    sign_sero = 1.0 if float(get_nt_params(cfg, "SERO")["q_eff_e"]) >= 0 else -1.0

    # Keep the statistic orientation invariant to accumulation/depletion polarity.
    mu_da = sign_da * charge_da
    mu_sero = -sign_sero * charge_sero
    return mu_da, mu_sero, 0.0, 0.0
