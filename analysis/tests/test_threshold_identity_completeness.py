"""Every configuration key that the engine or the calibration reads is either in the threshold identity or listed as unable to change thresholds.

The scan reads the syntax trees of all files under ``src/`` and of the
calibration functions of the analysis layer and collects the string keys they
look up in a mapping:

* ``m.get("k")``, ``m.setdefault("k")``, ``m.pop("k")``, ``m["k"]`` and ``"k" in m``;
* keys held in a tuple or list that a ``for`` loop runs over and uses as a key;
* string arguments of helper functions that use one of their parameters as a
  key, directly or through such a loop (for example
  ``_resolve_burst_parameter(cfg, "gamma_scale_theta")``);
* a name assigned a string in the same function and then used as a key;
* f-string keys, recorded with their source text (``f'{component}_correlation_matrix'``).

What it cannot see: keys reached through ``getattr``, ``**kwargs``, iteration
over a whole section (``for k, v in noise.items()``), dictionaries of key
tuples looked up by another value (``binding.N_sites_ctrl`` and its spellings,
listed here by hand), keys built in another function and passed on, and which
section a key belongs to (the same name can be a configuration key and a
result field). The mutations below therefore name the section they change.

A scanned key must be in exactly one of IDENTITY, NOT_THRESHOLD_INPUTS,
NOT_CONFIGURATION and SECTIONS. Each IDENTITY entry changes the key in the
default configuration and expects a new memory key (``get_cache_key``), a new
file identity (``_threshold_file_identity``, stored in the file and compared
on load) and a new file name.
"""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pytest

from analysis import core_analysis_backend as core
from analysis.common.config_runtime import load_processed_config

ROOT = Path(__file__).resolve().parents[2]
SEEDS = list(range(10))

# Calibration code of the analysis layer whose key reads count as well.
ANALYSIS_FUNCTIONS: Dict[str, Tuple[str, ...]] = {
    "analysis/core_analysis_backend.py": (
        "calibrate_thresholds",
        "calibrate_thresholds_cached",
        "run_calibration_symbols",
        "run_sequence_wrapper",
        "_measure_rho_for_seed",
        "_resolve_calibration_window",
        "_enforce_min_window",
        "_resolve_calibration_enable_isi",
        "_resolve_calibration_isi_memory_meta",
        "_resolve_calibration_sequence_policy",
        "_resolve_calibration_warmup_symbols",
        "_calibration_seed_ids",
        "_get_correlation_mode",
        "_fixed_rho_values",
        "_prepare_cfg_for_threshold_cache",
        "_balanced_symbol_sequence",
    ),
}


# --- the scan ---------------------------------------------------------------

def _strings(node: ast.AST, names: Dict[str, Set[str]]) -> List[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [s for elt in node.elts for s in _strings(elt, names)]
    if isinstance(node, ast.JoinedStr):
        return [ast.unparse(node)]
    if isinstance(node, ast.Name) and node.id in names:
        return sorted(names[node.id])
    return []


def _key_expressions(node: ast.AST) -> Iterable[ast.AST]:
    """The expressions that ``node`` uses as a mapping key."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("get", "setdefault", "pop") and node.args:
            yield node.args[0]
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        yield node.slice
    elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        # ``value in ("a", "b")`` tests a value, not a key.
        if not isinstance(node.comparators[0], (ast.Tuple, ast.List, ast.Set, ast.Constant, ast.JoinedStr)):
            yield node.left


def _uses_name_as_key(scope: ast.AST, name: str) -> bool:
    return any(
        isinstance(expr, ast.Name) and expr.id == name
        for sub in ast.walk(scope)
        for expr in _key_expressions(sub)
    )


def _key_parameters(fn: ast.FunctionDef) -> Set[int]:
    params = [arg.arg for arg in fn.args.args]
    found: Set[int] = set()
    for index, param in enumerate(params):
        if _uses_name_as_key(fn, param):
            found.add(index)
        for loop in ast.walk(fn):
            if (
                isinstance(loop, ast.For)
                and isinstance(loop.iter, ast.Name)
                and loop.iter.id == param
                and isinstance(loop.target, ast.Name)
                and _uses_name_as_key(loop, loop.target.id)
            ):
                found.add(index)
    return found


def _assigned_strings(scope: ast.AST) -> Dict[str, Set[str]]:
    names: Dict[str, Set[str]] = {}
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, (ast.Constant, ast.JoinedStr)):
                values = _strings(node.value, {})
                if values:
                    names.setdefault(node.targets[0].id, set()).update(values)
    return names


def _scan_units() -> List[Tuple[str, ast.AST]]:
    units: List[Tuple[str, ast.AST]] = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        units.append((path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))))
    for rel, wanted in ANALYSIS_FUNCTIONS.items():
        module = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        present = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
        missing = sorted(set(wanted) - set(present))
        assert not missing, f"calibration functions not found in {rel}: {missing}"
        units.extend((f"{rel}::{name}", present[name]) for name in wanted)
    return units


def scanned_keys() -> Dict[str, Set[str]]:
    """Map every key that the scanned code looks up to the places that read it."""
    units = _scan_units()
    helpers: Dict[str, Set[int]] = {}
    for _, unit in units:
        for fn in ast.walk(unit):
            if isinstance(fn, ast.FunctionDef):
                indices = _key_parameters(fn)
                if indices:
                    helpers.setdefault(fn.name, set()).update(indices)
    found: Dict[str, Set[str]] = {}
    for where, unit in units:
        scopes = [fn for fn in ast.walk(unit) if isinstance(fn, ast.FunctionDef)] or [unit]
        for scope in scopes:
            names = _assigned_strings(scope)
            for node in ast.walk(scope):
                keys: List[str] = []
                for expr in _key_expressions(node):
                    keys += _strings(expr, names)
                if isinstance(node, ast.Call):
                    func = node.func
                    called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                    for index in helpers.get(called, ()):
                        if index < len(node.args):
                            keys += _strings(node.args[index], names)
                if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                    if _uses_name_as_key(node, node.target.id):
                        keys += _strings(node.iter, names)
                for key in keys:
                    found.setdefault(key, set()).add(f"{where}:{getattr(node, 'lineno', 0)}")
    return found


# --- the mutations ----------------------------------------------------------

Edit = Callable[[dict], None]


def put(path: str, value: Any) -> Edit:
    parts = path.split(".")

    def _apply(cfg: dict) -> None:
        node = cfg
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    return _apply


def drop(path: str) -> Edit:
    parts = path.split(".")

    def _apply(cfg: dict) -> None:
        node = cfg
        for part in parts[:-1]:
            node = node.get(part, {})
        node.pop(parts[-1], None)

    return _apply


def both(*edits: Edit) -> Edit:
    def _apply(cfg: dict) -> None:
        for edit in edits:
            edit(cfg)

    return _apply


@dataclass(frozen=True)
class Change:
    """``edit`` changes one configuration key; ``setting`` prepares both configurations first."""

    edit: Edit
    setting: Optional[Edit] = None
    note: str = ""
    patch: Optional[Callable[[pytest.MonkeyPatch], None]] = None


ISI_ON = both(put("pipeline.enable_isi", True), put("pipeline.symbol_period_s", 5.0))
CSK = put("pipeline.modulation", "CSK")
GAMMA = put("burst_shape", "gamma")
FIXED_WINDOW = both(
    put("detection.decision_window_policy", "fixed"),
    put("detection.decision_window_s", 1.0),
    put("detection.decision_window_anchor", "tail"),
)
NO_POLICY_WINDOW = both(put("_cal_use_policy_window", False), put("_sweep_use_policy_window", False))
NO_SEQUENCE_POLICY_OVERRIDE = drop("analysis.calibration_sequence_policy")
ZERO_CURRENT = both(put("oect.I_dc_A", 0.0), put("oect.current_mode", "numerical_floor"))


def _coefficients_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.mc_channel.isi_analytic as isi_analytic

    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("coefficients not available")

    monkeypatch.setattr(isi_analytic, "window_coefficients", _raise)


# Keys in the identity: each change must give a new memory key and a new file identity.
IDENTITY: Dict[str, List[Change]] = {
    # transport and release
    "alpha": [
        Change(put("alpha", 0.3)),
        Change(put("sim.alpha", 0.3), both(drop("alpha"), put("sim.alpha", 0.2)), "legacy sim value"),
    ],
    "clearance_rate": [
        Change(put("clearance_rate", 0.02)),
        Change(put("sim.clearance_rate", 0.02), both(drop("clearance_rate"), put("sim.clearance_rate", 0.01)), "legacy sim value"),
    ],
    "burst_shape": [Change(put("burst_shape", "instant")), Change(put("pipeline.burst_shape", "gamma"))],
    "T_release_ms": [Change(put("T_release_ms", 20.0)), Change(put("pipeline.T_release_ms", 20.0))],
    "gamma_shape_k": [Change(put("gamma_shape_k", 3.0), GAMMA)],
    "gamma_scale_theta": [
        Change(put("gamma_scale_theta", 0.05), GAMMA),
        Change(put("pipeline.gamma_scale_theta", 0.05), GAMMA),
    ],
    "observer_model": [Change(put("transport.observer_model", "square_area_average"))],
    "gate_side_um": [Change(put("transport.gate_side_um", 100.0))],
    "observer_quadrature_order": [Change(put("transport.observer_quadrature_order", 8))],
    "boundary": [Change(put("transport.boundary", "reflecting_plane"))],
    "channel_distances": [
        Change(put("pipeline.channel_distances", {"DA": 60.0})),
        Change(put("channel_distances", {"SERO": 60.0}), note="legacy top-level map"),
    ],
    "dt_s": [Change(put("sim.dt_s", 0.02))],
    # operating point and modulation
    "modulation": [Change(put("pipeline.modulation", "MoSK"))],
    "Nm_per_symbol": [Change(put("pipeline.Nm_per_symbol", 6000))],
    "distance_um": [Change(put("pipeline.distance_um", 45.4))],
    "symbol_period_s": [Change(put("pipeline.symbol_period_s", 20.4), FIXED_WINDOW)],
    "csk_levels": [Change(put("pipeline.csk_levels", 8), CSK)],
    "csk_target_channel": [Change(put("pipeline.csk_target_channel", "SERO"))],
    "csk_level_scheme": [Change(put("pipeline.csk_level_scheme", "zero_based"))],
    "csk_dual_channel": [Change(put("pipeline.csk_dual_channel", False), CSK)],
    "csk_combiner": [Change(put("pipeline.csk_combiner", "whitened"))],
    "csk_selected_combiner": [Change(put("pipeline.csk_selected_combiner", "leakage"), put("pipeline.csk_leakage_frac", 0.1))],
    "csk_leakage_frac": [Change(put("pipeline.csk_leakage_frac", 0.1), put("pipeline.csk_combiner", "leakage"))],
    "csk_tail_fraction": [Change(put("pipeline.csk_tail_fraction", 0.5))],
    "channel_profile": [Change(put("pipeline.channel_profile", "dual"))],
    "use_control_channel": [Change(put("pipeline.use_control_channel", False))],
    "ctrl_reference_gain": [Change(put("pipeline.ctrl_reference_gain", 0.5))],
    "guard_factor": [Change(put("pipeline.guard_factor", 0.3))],
    "detector_mode": [Change(put("pipeline.detector_mode", "raw"))],
    "enable_molecular_noise": [Change(put("pipeline.enable_molecular_noise", False))],
    "enable_isi_equalizer": [Change(put("pipeline.enable_isi_equalizer", True))],
    "isi_equalizer_taps": [Change(put("pipeline.isi_equalizer_taps", 5), put("pipeline.enable_isi_equalizer", True))],
    "isi_equalizer_alpha": [Change(put("pipeline.isi_equalizer_alpha", 0.2), put("pipeline.enable_isi_equalizer", True))],
    "warmup_symbols": [Change(put("pipeline.warmup_symbols", 5))],
    # ISI
    "enable_isi": [Change(put("pipeline.enable_isi", True))],
    "_cal_enable_isi": [Change(put("_cal_enable_isi", True))],
    "binding_stateful": [Change(put("pipeline.binding_stateful", False), ISI_ON)],
    "stateful": [Change(put("binding.stateful", False), ISI_ON)],
    "isi_memory_symbols": [Change(put("pipeline.isi_memory_symbols", 3), ISI_ON)],
    "_isi_memory_auto_signature": [Change(put("pipeline._isi_memory_auto_signature", "earlier"), both(ISI_ON, put("pipeline.isi_memory_symbols", 3)))],
    "_isi_memory_auto_value": [
        Change(
            put("pipeline._isi_memory_auto_value", 4),
            both(ISI_ON, put("pipeline.isi_memory_symbols", 3), put("pipeline._isi_memory_auto_signature", "earlier"),
                 put("pipeline._isi_memory_auto_value", 3)),
        )
    ],
    "isi_memory_cap_symbols": [
        Change(put("pipeline.isi_memory_cap_symbols", 2), ISI_ON),
        Change(put("analysis.isi_memory_cap_symbols", 2), both(ISI_ON, drop("pipeline.isi_memory_cap_symbols")),
               "analysis value, read when pipeline has none"),
    ],
    "isi_tail_eps": [
        Change(put("pipeline.isi_tail_eps", 0.5), ISI_ON),
        Change(put("analysis.isi_tail_eps", 0.5), both(ISI_ON, drop("pipeline.isi_tail_eps"))),
    ],
    "isi_memory": [Change(put("pipeline.isi_memory", 7), ISI_ON, "fallback depth when the coefficients cannot be evaluated",
                          patch=_coefficients_fail)],
    # detection window
    "decision_window_policy": [Change(put("detection.decision_window_policy", "full_ts"))],
    "decision_window_fraction": [Change(put("detection.decision_window_fraction", 0.9))],
    "decision_window_anchor": [Change(put("detection.decision_window_anchor", "start"), FIXED_WINDOW)],
    "decision_window_s": [Change(put("detection.decision_window_s", 2.0), FIXED_WINDOW)],
    "decision_window_start_s": [
        Change(put("detection.decision_window_start_s", 1.0), both(FIXED_WINDOW, put("detection.decision_window_anchor", "offset"),
                                                                  put("detection.decision_window_start_s", 0.0)))
    ],
    "min_decision_samples": [Change(put("detection.min_decision_samples", 300), FIXED_WINDOW)],
    "_min_decision_points": [Change(put("_min_decision_points", 200), FIXED_WINDOW)],
    "_min_decision_window_s": [Change(put("_min_decision_window_s", 2.0), FIXED_WINDOW)],
    "min_decision_window_s": [Change(put("pipeline.min_decision_window_s", 2.0), FIXED_WINDOW)],
    # Under fraction_of_ts the engine integrates over fraction * Ts whatever these say;
    # with a fixed window they decide between the window and the whole symbol.
    "_cal_use_policy_window": [
        Change(put("_cal_use_policy_window", False), both(FIXED_WINDOW, put("_sweep_use_policy_window", False)))
    ],
    "_sweep_use_policy_window": [Change(put("_sweep_use_policy_window", True), both(FIXED_WINDOW, NO_POLICY_WINDOW))],
    # calibration procedure
    "_cal_symbols_per_seed": [Change(put("_cal_symbols_per_seed", 50))],
    "_cal_eps_rel": [Change(put("_cal_eps_rel", 0.05))],
    "_cal_patience": [Change(put("_cal_patience", 3))],
    "_cal_min_seeds": [Change(put("_cal_min_seeds", 2))],
    "_cal_max_seeds": [Change(put("_cal_max_seeds", 5))],
    "_cal_min_samples_per_class": [Change(put("_cal_min_samples_per_class", 20))],
    "_cal_enable_es_mosk": [Change(put("_cal_enable_es_mosk", False))],
    "_cal_enable_es_hybrid": [Change(put("_cal_enable_es_hybrid", False))],
    "calibration_sequence_policy": [Change(put("analysis.calibration_sequence_policy", "mixed"))],
    "_cal_sequence_policy": [Change(put("_cal_sequence_policy", "mixed"), NO_SEQUENCE_POLICY_OVERRIDE)],
    "calibration_warmup_symbols": [Change(put("analysis.calibration_warmup_symbols", 5), put("analysis.calibration_sequence_policy", "mixed"))],
    "_cal_warmup_symbols": [Change(put("_cal_warmup_symbols", 5), put("analysis.calibration_sequence_policy", "mixed"))],
    "_correlation_mode": [Change(put("_correlation_mode", "measured")), Change(put("pipeline._correlation_mode", "measured"))],
    "_use_measured_rho": [Change(put("pipeline._use_measured_rho", False))],
    "_rho_cc_floor": [Change(put("_rho_cc_floor", 0.5))],
    "_ctrl_auto": [Change(put("_ctrl_auto", True))],
    "_ctrl_auto_rho_min_abs": [Change(put("_ctrl_auto_rho_min_abs", 0.3), put("_ctrl_auto", True))],
    "_ctrl_auto_min_gain_db": [Change(put("_ctrl_auto_min_gain_db", 1.0), put("_ctrl_auto", True))],
    # receptor binding
    "N_apt": [Change(put("N_apt", 1000), drop("binding.N_sites"))],
    "N_sites": [Change(put("binding.N_sites", 1000))],
    "N_sites_da": [Change(put("binding.N_sites_da", 1000))],
    "N_sites_sero": [Change(put("binding.N_sites_sero", 1000))],
    "N_sites_DA": [Change(put("binding.N_sites_DA", 1000))],
    "N_sites_SERO": [Change(put("binding.N_sites_SERO", 1000))],
    "N_sites_5ht": [Change(put("binding.N_sites_5ht", 1000))],
    "N_sites_5HT": [Change(put("binding.N_sites_5HT", 1000))],
    "N_sites_ctrl": [Change(put("binding.N_sites_ctrl", 1000))],
    "N_sites_CTRL": [Change(put("binding.N_sites_CTRL", 1000))],
    "mode": [Change(put("binding.mode", "irreversible_capture"))],
    # neurotransmitters (DA, SERO and CTRL)
    "k_on_M_s": [Change(put("neurotransmitters.DA.k_on_M_s", 2e5)), Change(put("neurotransmitters.CTRL.k_on_M_s", 1e5))],
    "k_off_s": [Change(put("neurotransmitters.SERO.k_off_s", 0.006)), Change(put("neurotransmitters.CTRL.k_off_s", 0.01))],
    "D_m2_s": [Change(put("neurotransmitters.DA.D_m2_s", 5e-10)), Change(put("neurotransmitters.CTRL.D_m2_s", 5e-10))],
    "lambda": [Change(put("neurotransmitters.SERO.lambda", 1.5)), Change(put("neurotransmitters.CTRL.lambda", 1.5))],
    "q_eff_e": [Change(put("neurotransmitters.DA.q_eff_e", -0.3)), Change(put("neurotransmitters.CTRL.q_eff_e", 0.1))],
    "damkohler": [Change(put("neurotransmitters.DA.damkohler", 2.0)), Change(put("neurotransmitters.CTRL.damkohler", 2.0))],
    "q_eff_tortuosity_policy": [
        Change(put("transduction.q_eff_tortuosity_policy", "lumped")),
        Change(put("q_eff_tortuosity_policy", "lumped"), drop("transduction"), "top-level spelling"),
    ],
    # OECT device
    "gm_S": [Change(put("oect.gm_S", 0.006))],
    "C_tot_F": [Change(put("oect.C_tot_F", 6e-8))],
    "R_ch_Ohm": [Change(put("oect.R_ch_Ohm", 600.0))],
    "I_dc_A": [Change(put("oect.I_dc_A", 2e-4))],
    "V_g_bias_V": [Change(put("oect.V_g_bias_V", -0.3), drop("oect.I_dc_A"))],
    "I_dc_floor_A": [Change(put("oect.I_dc_floor_A", 5e-5), ZERO_CURRENT)],
    "current_mode": [Change(put("oect.current_mode", "zero_current"), ZERO_CURRENT)],
    "I_dc_mode": [Change(put("oect.I_dc_mode", "zero_current"), both(ZERO_CURRENT, drop("oect.current_mode")))],
    # electrical noise (the whole noise section is in the identity)
    "alpha_H": [Change(put("noise.alpha_H", 2e-3))],
    "N_c": [Change(put("noise.N_c", 5e11))],
    "K_d_Hz": [Change(put("noise.K_d_Hz", 1e-15))],
    "sample_rate_Hz": [Change(put("noise.sample_rate_Hz", 400.0))],
    "sample_rate_hz": [Change(put("noise.sample_rate_hz", 400.0), drop("noise.sample_rate_Hz"))],
    "electrical_sample_rate_Hz": [Change(put("noise.electrical_sample_rate_Hz", 400.0), drop("noise.sample_rate_Hz"))],
    "low_frequency_cutoff_Hz": [Change(put("noise.low_frequency_cutoff_Hz", 1e-2))],
    "low_frequency_cutoff_hz": [Change(put("noise.low_frequency_cutoff_hz", 1e-2), drop("noise.low_frequency_cutoff_Hz"))],
    "detection_bandwidth_Hz": [
        Change(put("noise.detection_bandwidth_Hz", 40.0)),
        Change(put("detection_bandwidth_Hz", 40.0), drop("noise.detection_bandwidth_Hz"), "top-level fallback"),
    ],
    "max_electrical_sequence_samples": [Change(put("noise.max_electrical_sequence_samples", 30_000_000))],
    "rho_corr": [Change(put("noise.rho_corr", 0.8), drop("noise.rho_correlated"))],
    "rho_correlated": [Change(put("noise.rho_correlated", 0.8), drop("noise.rho_corr"))],
    "correlation_matrix": [Change(put("noise.correlation_matrix", [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]]))],
    "correlation_matrices": [Change(put("noise.correlation_matrices", {"thermal": [[1.0, 0.1, 0.1], [0.1, 1.0, 0.1], [0.1, 0.1, 1.0]]}))],
    "f'{component}_correlation_matrix'": [Change(put("noise.flicker_correlation_matrix", [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]]))],
    "effective_correlation": [Change(put("noise.effective_correlation", 0.7))],
    "rho_signal_ctrl": [Change(put("noise.rho_signal_ctrl", 0.7), note="noise.rho_signal_ctrl; the pipeline key of this name is in NOT_THRESHOLD_INPUTS' reasons")],
    "rho_between_channels_after_ctrl": [Change(put("noise.rho_between_channels_after_ctrl", 0.4))],
    "temperature_K": [Change(put("sim.temperature_K", 300.0))],
    "deterministic_mode": [Change(put("sim.deterministic_mode", True)),
                           Change(put("deterministic_mode", True), drop("sim.deterministic_mode"), "top-level fallback")],
}

# Configuration keys that cannot change fitted thresholds.
NOT_THRESHOLD_INPUTS: Dict[str, str] = {
    "random_seed": "set per calibration seed by calibrate_thresholds; the calibration seed IDs enter the identity through the seeds argument",
    "sequence_length": "set by the calibration to the number of calibration symbols (_cal_symbols_per_seed, which is in the identity)",
    "_tx_symbols_override": "set by run_calibration_symbols to the prescribed calibration sequence",
    "_noise_only_run": "set only on copies for zero-signal noise probes; allows zero molecules and collects noise diagnostics, the statistics are unchanged",
    "_suppress_threshold_warnings": "logging only",
    "_collect_psd": "adds a spectrum to the result; no random draws",
    "_collect_noise_components": "returns the noise components as well; sequence runs draw no per-symbol electrical noise, so nothing else changes",
    "disable_progress": "progress bar only",
    "collect_isi_metrics": "diagnostic ISI ratio only; run_sequence sets it anyway",
    "_metrics": "diagnostic accumulator that run_sequence keeps on the configuration",
    "store_calibration_stats": "adds a trace of the statistics to the returned dictionary; not saved and not used for the thresholds",
    "csk_store_combiner_meta": "adds combiner and correlation fields to the calibration result only",
    "_freeze_calibration_active": "copied into the result as provenance",
    "_freeze_baseline_id": "copied into the result as provenance",
    "_frozen_noise": "removed from the configuration by calibrate_thresholds and calibrate_thresholds_cached before the identity is built",
    "_prefer_distance_freeze": "removed from the configuration by calibrate_thresholds and calibrate_thresholds_cached before the identity is built",
    "_resume_active": "read by run_sequence_wrapper, which calibration does not use; stripped before the memory key is built",
    "_threshold_cache_meta": "read by run_sequence_wrapper to keep thresholds when resuming; calibration does not use it",
    "_rho_measurement_symbols": "length of the noise record that measures a correlation for a cached payload that has none; the thresholds stay as fitted",
    "time_window_s": "written by the calibration and by threshold application; the engine does not read it",
    "mosk_threshold": "decision threshold of evaluation runs; calibration statistics are grouped by the transmitted symbol and do not depend on it",
    "mosk_comparator": "decision direction of evaluation runs; see mosk_threshold",
    "hybrid_threshold_da": "decision threshold of evaluation runs; see mosk_threshold",
    "hybrid_threshold_sero": "decision threshold of evaluation runs; see mosk_threshold",
    "hybrid_threshold_da_increasing": "decision direction of evaluation runs; see mosk_threshold",
    "hybrid_threshold_sero_increasing": "decision direction of evaluation runs; see mosk_threshold",
    "csk_thresholds_increasing": "decision direction of evaluation runs; see mosk_threshold",
    **{key: "decision thresholds of evaluation runs (csk_thresholds_da, csk_thresholds_sero); see mosk_threshold" for key in (
        "f'csk_thresholds_{target}'",
        "f'csk_thresholds_{current_target.lower()}'",
        "f'csk_thresholds_{target_channel.lower()}'",
        "f'csk_thresholds_{tgt.lower()}'",
    )},
    "rho_signal_ctrl_used": (
        "correlation written back from an earlier calibration into pipeline; the engine uses pipeline correlations only "
        "for reported values and as a fallback when the PSD covariance is missing, which calculate_proper_noise_sigma "
        "always provides; the statistics use the PSD covariance"
    ),
    "rho_signal_ctrl_applied": "see rho_signal_ctrl_used",
    "rho_signal_ctrl_measured": "see rho_signal_ctrl_used",
    "rho_cc_measured": "see rho_signal_ctrl_used (also a field of calibration results)",
    "rho_cc_used": "see rho_signal_ctrl_used",
    "rho_post_ctrl_used": "see rho_signal_ctrl_used",
    "rho_between_channels_after_ctrl_used": "see rho_signal_ctrl_used",
    "rho_between_channels_after_ctrl_measured": "see rho_signal_ctrl_used",
    "rho_signal_ctrl_source": "copied from pipeline into result metadata",
    "rho_signal_ctrl_fallback_reason": "copied from pipeline into result metadata",
    "rho_signal_ctrl_fallback_applied": "copied from pipeline into result metadata",
    "rho_between_channels_after_ctrl_source": "copied from pipeline into result metadata",
    "rho_between_channels_after_ctrl_fallback_reason": "copied from pipeline into result metadata",
    "rho_between_channels_after_ctrl_fallback_applied": "copied from pipeline into result metadata",
    "isi_memory_tail_start_k": "removed by the engine when a configured depth replaces an automatic one; never read as an input",
    "decision_window_start_samples": "written by the engine's window resolution from decision_window_start_s before it is read",
    "decision_window_samples": "written by the engine's window resolution; read back as metadata",
    "decision_window_requested_s": "written by the engine's window resolution; read back as metadata",
    "decision_window_requested_samples": "written by the engine's window resolution; read back as metadata",
    "decision_window_symbol_samples": "written by the engine's window resolution; read back as metadata",
    "decision_window_clipped": "written by the engine's window resolution; read back as metadata",
    "decision_window_fraction_requested": "written by the engine's window resolution; read back as metadata",
    "decision_window_fraction_used": "written by the engine's window resolution; read back as metadata",
    "max_samples_per_symbol": "limit that only refuses a run",
    "max_total_sequence_samples": "limit that only refuses a run",
    "max_isi_work_samples_per_symbol": "limit that only refuses a run",
    "binding_tau_factor": "read by timing.active_channel_timings for symbol-period planning; neither run_sequence nor the calibration calls it",
    "aptamer_radius_m": "read only by constants.calculate_damkohler_number, which neither run_sequence nor the calibration calls",
    "tau_OECT_s": "read only by the OECT impulse-response helpers, which run_sequence does not call",
    "snr_dB_range": "read only by the analytic SNR sweep helper, which run_sequence does not call",
    "name": "descriptive label of a neurotransmitter (it appears in the file identity as a label)",
}

# Strings that the scan finds but that are not configuration keys.
NOT_CONFIGURATION: Dict[str, str] = {
    **{key: "field of an engine result or of the calibration's statistics" for key in (
        "q_values", "raw_stats", "zscore_stats", "whitened_stats", "aux_q", "channel_integrals", "per_symbol",
        "constellation_points", "q_da", "q_sero", "symbols_tx", "tx_symbols_overridden", "tx_symbols_source",
        "mosk_stats_raw", "mosk_stats_zscore", "mosk_stats_whitened", "stats_csk_levels", "stats_hybrid_amp",
        "hybrid_amplitude_stats_raw_by_class", "hybrid_identity_stats_raw_by_class", "rho_cc",
        "rho_da_ctrl_measured", "rho_sero_ctrl_measured", "noise_components", "noise_thermal_fraction",
        "noise_flicker_fraction", "noise_drift_fraction", "csk", "mosk", "zscore", "isi_ratio_values",
        "signal", "thermal", "flicker", "drift", "total", "signal_rms_A", "snr_db", "total_noise_rms_A",
        "da", "sero", "da_low", "da_high", "sero_low", "sero_high", "MoSK", "CSK", "Hybrid",
    )},
    **{key: "field of the noise-component metadata of a result" for key in (
        "I_dc_used_A", "I_dc_user_A", "I_dc_current_mode", "I_dc_floor_applied", "V_g_bias_used_V",
        "thermal_sigma", "flicker_sigma", "drift_sigma", "thermal_fraction", "flicker_fraction", "drift_fraction",
        "thermal_sigma_single", "flicker_sigma_single", "drift_sigma_single", "single_ended_sigma",
        "sigma_diff_charge", "sigma_mosk_stat_charge", "rho_pre_ctrl", "rho_post_ctrl",
        "rho_pre_ctrl_total_covariance", "rho_post_ctrl_total_covariance", "rho_signal_ctrl_total_covariance",
        "rho_da_ctrl_total_covariance", "rho_sero_ctrl_total_covariance", "charge_covariance_single_C2",
        "charge_covariance_referenced_C2", "detector_noise_weights", "ctrl_reduction_fraction_mean",
        "ctrl_reduction_fraction_thermal", "ctrl_reduction_fraction_flicker", "ctrl_reduction_fraction_drift",
    )},
    **{key: "field of a frozen-noise payload, which calibration removes first" for key in (
        "detection_window_s", "sigma_da", "sigma_sero", "sigma_diff", "sigma_diff_mosk", "rho_for_diff",
    )},
    **{key: "field of the threshold file or of its __meta__, compared on load" for key in (
        "__meta__", "_metadata", "version", "use_ctrl", "M", "target", "combiner", "leakage_frac",
        "calibration_identity_token", "threshold_file_identity", "transport_model_version",
        "transport_cache_token", "electrical_noise_model_version", "rng_stream_schema_version",
        "noise_cache_token", "calibration_enable_isi", "nt_pair_fp", "q_eff_signs", "decision_window_used",
        "calibration_isi_memory_token", "noise.rho_signal_ctrl", "noise.rho_between_channels_after_ctrl",
        "target_channel",
    )},
    "T_release_ms_source": "field of the release metadata of a result",
    "burst_shape_source": "field of the release metadata of a result",
    "-": "substring test on a modulation name in the analytic helpers",
}

# Section names; their keys are listed one by one above.
SECTIONS: Dict[str, str] = {
    name: "configuration section" for name in (
        "pipeline", "detection", "noise", "sim", "oect", "binding", "neurotransmitters", "analysis",
        "transduction", "transport",
    )
}
SECTIONS.update({name: "neurotransmitter section (also a channel key of binding states and currents)" for name in ("DA", "SERO", "CTRL")})


# --- tests ------------------------------------------------------------------

def _default_cfg() -> dict:
    cfg = load_processed_config(core.preprocess_config_full, None)
    cfg["pipeline"]["enable_isi"] = False
    cfg["pipeline"]["symbol_period_s"] = 20.0
    return cfg


def _identity(cfg: dict) -> Tuple[str, str, str]:
    clean = core._prepare_cfg_for_threshold_cache(deepcopy(cfg))
    return (
        core.get_cache_key(clean, SEEDS),
        core._threshold_file_identity(clean, SEEDS),
        core._thresholds_filename(clean, SEEDS).name,
    )


@pytest.fixture(scope="module")
def scanned() -> Dict[str, Set[str]]:
    return scanned_keys()


def test_the_lists_do_not_overlap() -> None:
    lists = [set(IDENTITY), set(NOT_THRESHOLD_INPUTS), set(NOT_CONFIGURATION), set(SECTIONS)]
    for i, first in enumerate(lists):
        for second in lists[i + 1:]:
            assert not (first & second), sorted(first & second)


def test_every_key_the_engine_or_the_calibration_reads_is_classified(scanned: Dict[str, Set[str]]) -> None:
    classified = set(IDENTITY) | set(NOT_THRESHOLD_INPUTS) | set(NOT_CONFIGURATION) | set(SECTIONS)
    unclassified = {key: sorted(scanned[key])[:3] for key in sorted(set(scanned) - classified)}
    assert not unclassified, (
        "keys read by src/ or by the calibration that are neither in the threshold identity nor listed as "
        f"unable to change thresholds: {unclassified}"
    )


def test_the_scan_finds_keys_read_through_helpers_and_loops(scanned: Dict[str, Set[str]]) -> None:
    # A blind scan would make the test above pass for the wrong reason.
    assert "gamma_scale_theta" in scanned  # _resolve_burst_parameter(cfg, "gamma_scale_theta")
    assert "rho_signal_ctrl_applied" in scanned  # tuple passed to _first_finite_pipeline_rho
    assert "rho_corr" in scanned  # for key in ("rho_corr", "rho_correlated")
    assert "f'{component}_correlation_matrix'" in scanned
    assert "csk_dual_channel" in scanned and "detector_mode" in scanned
    assert len(scanned) > 200


CHANGES = [
    pytest.param(key, index, id=f"{key}-{index}")
    for key, changes in sorted(IDENTITY.items())
    for index in range(len(changes))
]


@pytest.mark.parametrize(("key", "index"), CHANGES)
def test_each_identity_key_changes_the_memory_key_and_the_file_identity(
    key: str, index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    change = IDENTITY[key][index]
    if change.patch is not None:
        change.patch(monkeypatch)
    baseline = _default_cfg()
    if change.setting is not None:
        change.setting(baseline)
    changed = deepcopy(baseline)
    change.edit(changed)
    assert changed != baseline, "the change did not change the configuration"

    memory_a, file_a, name_a = _identity(baseline)
    memory_b, file_b, name_b = _identity(changed)

    assert memory_a != memory_b
    assert file_a != file_b
    assert name_a != name_b


# Settings that must keep their identity, so that a stage still hits its cache.
SAME_SETTING: Dict[str, Tuple[Edit, Edit]] = {
    "csk_dual_channel omitted or true": (drop("pipeline.csk_dual_channel"), put("pipeline.csk_dual_channel", True)),
    "detector_mode omitted or zscore": (drop("pipeline.detector_mode"), put("pipeline.detector_mode", "zscore")),
    "detector_mode spelling": (put("pipeline.detector_mode", "raw"), put("pipeline.detector_mode", "RAW")),
    "csk_selected_combiner omitted or equal to csk_combiner": (
        drop("pipeline.csk_selected_combiner"), put("pipeline.csk_selected_combiner", "zscore")),
    "csk_tail_fraction omitted or 1.0": (drop("pipeline.csk_tail_fraction"), put("pipeline.csk_tail_fraction", 1.0)),
    "isi equalizer omitted or off": (drop("pipeline.enable_isi_equalizer"), put("pipeline.enable_isi_equalizer", False)),
    "equalizer taps while it is off": (put("pipeline.isi_equalizer_taps", 3), put("pipeline.isi_equalizer_taps", 9)),
    "_ctrl_auto omitted or off": (drop("_ctrl_auto"), put("_ctrl_auto", False)),
    "_ctrl_auto limits while it is off": (put("_ctrl_auto_rho_min_abs", 0.1), put("_ctrl_auto_rho_min_abs", 0.5)),
    "_rho_cc_floor omitted or 0.2": (drop("_rho_cc_floor"), put("_rho_cc_floor", 0.2)),
    "_use_measured_rho omitted or true": (drop("pipeline._use_measured_rho"), put("pipeline._use_measured_rho", True)),
    "gamma scale with the rectangular release": (put("gamma_scale_theta", 0.005), put("gamma_scale_theta", 0.05)),
    "CTRL damkohler omitted or 0": (drop("neurotransmitters.CTRL.damkohler"), put("neurotransmitters.CTRL.damkohler", 0.0)),
    "Nm as integer or float": (put("pipeline.Nm_per_symbol", 5000), put("pipeline.Nm_per_symbol", 5000.0)),
    "evaluation seed, length and progress": (
        put("pipeline.random_seed", 1), both(put("pipeline.random_seed", 2), put("pipeline.sequence_length", 77),
                                             put("disable_progress", True)),
    ),
    "decision thresholds of evaluation runs": (
        put("pipeline.mosk_threshold", 0.0),
        both(put("pipeline.mosk_threshold", 1.5), put("pipeline.mosk_comparator", "<"),
             put("pipeline.csk_thresholds_da", [1.0, 2.0, 3.0]), put("pipeline.csk_thresholds_increasing", False),
             put("pipeline.hybrid_threshold_da", 0.3), put("pipeline.hybrid_threshold_sero", 0.4)),
    ),
    "correlations written back into pipeline": (
        put("pipeline.rho_signal_ctrl_used", 0.9),
        both(put("pipeline.rho_signal_ctrl_used", 0.4), put("pipeline.rho_between_channels_after_ctrl_used", 0.3),
             put("pipeline.rho_cc_measured", 0.3), put("pipeline.rho_signal_ctrl_measured", 0.2)),
    ),
}


@pytest.mark.parametrize("name", sorted(SAME_SETTING))
def test_the_same_setting_keeps_its_identity(name: str) -> None:
    first, second = SAME_SETTING[name]
    cfg_a = _default_cfg()
    cfg_b = _default_cfg()
    first(cfg_a)
    second(cfg_b)

    assert _identity(cfg_a) == _identity(cfg_b)


def test_the_threshold_schema_tag_was_raised() -> None:
    assert core.THRESHOLD_SCHEMA_TAG == "v8_engine_inputs"


# --- the cache in use ---------------------------------------------------------

@pytest.fixture
def calibration_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> List[dict]:
    calls: List[dict] = []

    def fake_run_calibration_symbols(cfg, symbol, mode, **_kwargs):
        calls.append(deepcopy(cfg))
        center = 10.0 * float(symbol)
        return {"q_values": [center, center + 0.5], "rho_cc_measured": 0.5, "rho_signal_ctrl_measured": 0.6}

    monkeypatch.setattr(core, "run_calibration_symbols", fake_run_calibration_symbols)
    monkeypatch.setattr(core, "calibration_cache", {})
    monkeypatch.setattr(core, "project_root", tmp_path)
    return calls


def _csk_cfg() -> dict:
    cfg = _default_cfg()
    cfg["pipeline"]["modulation"] = "CSK"
    cfg.update({"_cal_min_seeds": 1, "_cal_max_seeds": 1, "_cal_min_samples_per_class": 1})
    return cfg


REFIT_CHANGES: Dict[str, Edit] = {
    "csk_dual_channel off": put("pipeline.csk_dual_channel", False),
    "detector_mode raw": put("pipeline.detector_mode", "raw"),
    "gamma scale (gamma release)": both(GAMMA, put("gamma_scale_theta", 0.05)),
    "selected combiner": put("pipeline.csk_selected_combiner", "whitened"),
    "_ctrl_auto": put("_ctrl_auto", True),
}


@pytest.mark.parametrize("name", sorted(REFIT_CHANGES))
def test_cached_calibration_refits_in_memory_and_on_disk(name: str, calibration_calls: List[dict], tmp_path: Path) -> None:
    base = _csk_cfg()
    if name.startswith("gamma"):
        GAMMA(base)
    changed = deepcopy(base)
    REFIT_CHANGES[name](changed)

    core.calibrate_thresholds_cached(base, [0])
    assert calibration_calls
    calibration_calls.clear()
    core.calibrate_thresholds_cached(deepcopy(base), [0])
    assert calibration_calls == []  # the same setting hits the memory cache

    core.calibrate_thresholds_cached(changed, [0])
    assert calibration_calls  # another setting is fitted, not taken from memory
    calibration_calls.clear()

    core.calibration_cache.clear()  # a new process: only the files remain
    core.calibrate_thresholds_cached(deepcopy(base), [0])
    core.calibrate_thresholds_cached(deepcopy(changed), [0])
    assert calibration_calls == []  # each setting loads its own file
    assert len(list((tmp_path / "results" / "data").glob("thresholds_*.json"))) == 2


def test_a_file_fitted_with_the_dual_channel_is_refused_for_the_single_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, calibration_calls: List[dict]
) -> None:
    # One file for both settings: only the identity stored in the file can tell them apart.
    shared = tmp_path / "thresholds_shared.json"
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: shared)
    dual_on = _csk_cfg()
    dual_off = deepcopy(dual_on)
    dual_off["pipeline"]["csk_dual_channel"] = False

    core.calibrate_thresholds(dual_on, [0])
    meta = json.loads(shared.read_text(encoding="utf-8"))["__meta__"]
    assert meta["version"] == "v8_engine_inputs"
    calibration_calls.clear()
    core.calibrate_thresholds(dual_on, [0])
    assert calibration_calls == []

    core.calibrate_thresholds(dual_off, [0])
    assert calibration_calls


def test_a_file_of_the_previous_schema_is_refitted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, calibration_calls: List[dict]
) -> None:
    shared = tmp_path / "thresholds_shared.json"
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: shared)
    cfg = _csk_cfg()
    core.calibrate_thresholds(cfg, [0])
    payload = json.loads(shared.read_text(encoding="utf-8"))
    payload["__meta__"]["version"] = "v7_calibration_identity"
    shared.write_text(json.dumps(payload), encoding="utf-8")
    calibration_calls.clear()

    core.calibrate_thresholds(cfg, [0])

    assert calibration_calls
