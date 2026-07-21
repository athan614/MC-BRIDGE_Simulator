"""Aggregate Stage 9 seed outputs into symbol-period metrics.

Time is retained in seconds, SNR is reported in decibels, and SER is aggregated
from error and symbol counts when those denominators are available. The module
contains no simulation calls and can be reused by alternate sweep schedulers.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from analysis.run_final_analysis import calculate_snr_from_stats


def aggregate_ts_metrics(results: List[Dict[str, Any]], csk_levels: int) -> Dict[str, Any]:
    """Aggregate per-seed Ts sweep outputs into release-facing Stage-9 metrics."""
    metrics = {
        "snr_db": float("nan"),
        "snr_db_mosk": float("nan"),
        "snr_db_amp": float("nan"),
        "snr_db_csk_min": float("nan"),
        "mosk_stat_delta_mean": float("nan"),
        "mosk_stat_units": "",
        "mosk_ser": float("nan"),
        "conditional_csk_ser": float("nan"),
        "hybrid_bits_per_symbol_total": float("nan"),
        "isi_enabled": float("nan"),
        "isi_memory_symbols": float("nan"),
        "isi_overlap_ratio": float("nan"),
        "isi_ratio_mean": float("nan"),
        "isi_ratio_median": float("nan"),
        "detector_mode": "",
        "ser": float("nan"),
        "delta_Q_diff": float("nan"),
        "delta_I_diff": float("nan"),
        "delta_over_sigma_Q": float("nan"),
        "delta_over_sigma_I": float("nan"),
    }
    if not results:
        return metrics

    def _to_float(value: Any) -> float:
        if value is None:
            return float("nan")
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    def _prefer_measured(res: Dict[str, Any], base_key: str) -> float:
        measured_key = f"{base_key}_measured"
        val = _to_float(res.get(measured_key))
        if math.isfinite(val):
            return val
        return _to_float(res.get(base_key))

    def _finite_median(values: List[float]) -> float:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        return float(np.median(arr)) if arr.size else float("nan")

    def _summary_variance(entry: Dict[str, float]) -> float:
        count = float(entry.get("count", 0.0))
        if count <= 1:
            return 0.0
        if "m2" in entry:
            m2 = float(entry.get("m2", 0.0))
            if not math.isfinite(m2) or m2 < 0:
                return 0.0
            return m2 / (count - 1.0)
        var = float(entry.get("var", 0.0))
        if not math.isfinite(var) or var < 0:
            return 0.0
        return var

    def _merge_stat_summary(dest: Dict[Any, Dict[str, float]], key: Any, payload: Dict[str, Any]) -> None:
        try:
            count = float(payload.get("count", 0.0))
            mean = float(payload.get("mean", float("nan")))
            var = float(payload.get("var", 0.0))
        except (TypeError, ValueError):
            return
        if not (math.isfinite(count) and count > 0):
            return
        if not math.isfinite(mean):
            return
        if not math.isfinite(var) or var < 0:
            var = 0.0
        m2 = var * max(count - 1.0, 0.0)
        entry = dest.get(key)
        if entry is None:
            dest[key] = {"count": count, "mean": mean, "m2": m2}
            return
        prev_count = float(entry.get("count", 0.0))
        prev_mean = float(entry.get("mean", 0.0))
        prev_m2 = float(entry.get("m2", 0.0))
        total = prev_count + count
        if total <= 0:
            return
        delta = mean - prev_mean
        entry["m2"] = prev_m2 + m2 + delta * delta * prev_count * count / total
        entry["mean"] = (prev_mean * prev_count + mean * count) / total
        entry["count"] = total

    def _paired_snr_db(samples_a: Sequence[float], samples_b: Sequence[float]) -> float:
        if not samples_a or not samples_b:
            return float("nan")
        arr_a = np.asarray(samples_a, dtype=float)
        arr_b = np.asarray(samples_b, dtype=float)
        if arr_a.size < 2 or arr_b.size < 2:
            return float("nan")
        mean_a = float(np.mean(arr_a))
        mean_b = float(np.mean(arr_b))
        diff = abs(mean_b - mean_a)
        var_a = float(np.var(arr_a, ddof=1))
        var_b = float(np.var(arr_b, ddof=1))
        denom = arr_a.size + arr_b.size - 2
        if denom > 0 and (var_a > 0 or var_b > 0):
            pooled_var = (((arr_a.size - 1) * var_a) + ((arr_b.size - 1) * var_b)) / denom
        else:
            pooled_var = (var_a + var_b) / 2.0
        if pooled_var <= 0 or not math.isfinite(pooled_var):
            return float("nan")
        if diff == 0:
            return float("-inf")
        snr_linear = (diff / math.sqrt(pooled_var)) ** 2
        if snr_linear <= 0 or not math.isfinite(snr_linear):
            return float("nan")
        return 10.0 * math.log10(snr_linear)

    def _paired_snr_db_summary(stat_a: Dict[str, float], stat_b: Dict[str, float]) -> float:
        count_a = float(stat_a.get("count", 0.0))
        count_b = float(stat_b.get("count", 0.0))
        if count_a <= 0 or count_b <= 0:
            return float("nan")
        mean_a = float(stat_a.get("mean", float("nan")))
        mean_b = float(stat_b.get("mean", float("nan")))
        if not (math.isfinite(mean_a) and math.isfinite(mean_b)):
            return float("nan")
        diff = abs(mean_b - mean_a)
        if diff == 0:
            return float("-inf")
        var_a = _summary_variance(stat_a)
        var_b = _summary_variance(stat_b)
        pooled_num = 0.0
        pooled_den = 0.0
        if count_a > 1 and math.isfinite(var_a):
            pooled_num += (count_a - 1.0) * var_a
            pooled_den += count_a - 1.0
        if count_b > 1 and math.isfinite(var_b):
            pooled_num += (count_b - 1.0) * var_b
            pooled_den += count_b - 1.0
        if pooled_den > 0:
            pooled_var = pooled_num / pooled_den
        else:
            finite_terms = [value for value in (var_a, var_b) if math.isfinite(value) and value >= 0.0]
            if not finite_terms:
                return float("nan")
            pooled_var = float(np.mean(finite_terms))
        if pooled_var <= 0:
            return float("nan")
        snr_linear = (diff**2) / pooled_var
        if snr_linear <= 0 or not math.isfinite(snr_linear):
            return float("nan")
        return 10.0 * math.log10(snr_linear)

    def _min_adjacent_snr(level_map: Dict[int, List[float]]) -> float:
        if not level_map:
            return float("nan")
        keys = sorted(level_map.keys())
        best = float("nan")
        for idx_level in range(len(keys) - 1):
            a_key = keys[idx_level]
            b_key = keys[idx_level + 1]
            snr_val = _paired_snr_db(level_map.get(a_key, []), level_map.get(b_key, []))
            if math.isnan(snr_val):
                continue
            if math.isnan(best) or snr_val < best:
                best = snr_val
        return best

    def _min_adjacent_snr_summary(summary_map: Dict[int, Dict[str, float]]) -> float:
        if not summary_map:
            return float("nan")
        keys = sorted(summary_map.keys())
        best = float("nan")
        for idx_level in range(len(keys) - 1):
            a_key = keys[idx_level]
            b_key = keys[idx_level + 1]
            snr_val = _paired_snr_db_summary(summary_map[a_key], summary_map[b_key])
            if math.isnan(snr_val):
                continue
            if math.isnan(best) or snr_val < best:
                best = snr_val
        return best

    def _coerce_finite(values: Sequence[Any]) -> List[float]:
        arr = np.asarray(list(values), dtype=float)
        arr = arr[np.isfinite(arr)]
        return arr.tolist()

    all_da: List[float] = []
    all_sero: List[float] = []
    charge_da: List[float] = []
    charge_sero: List[float] = []
    current_da: List[float] = []
    current_sero: List[float] = []
    total_symbols = 0.0
    total_errors = 0.0
    sigma_diff_charge_vals: List[float] = []
    sigma_diff_current_vals: List[float] = []
    mosk_errors_total = 0
    csk_errors_total = 0
    mosk_correct_total = 0
    mosk_correct_seen = False
    isi_enabled_vals: List[bool] = []
    isi_memory_vals: List[float] = []
    isi_overlap_vals: List[float] = []
    isi_ratio_mean_vals: List[float] = []
    isi_ratio_median_vals: List[float] = []
    csk_level_samples: Dict[int, List[float]] = {}
    csk_level_summary: Dict[int, Dict[str, float]] = {}
    hybrid_amp_samples: Dict[int, List[float]] = {}
    hybrid_amp_summary: Dict[Tuple[str, int], Dict[str, float]] = {}
    mode_upper = ""
    detector_mode = ""

    for res in results:
        if not mode_upper:
            mode_val = res.get("modulation")
            if mode_val:
                mode_upper = str(mode_val).upper()
        if not detector_mode:
            det_val = res.get("detector_mode")
            if det_val:
                detector_mode = str(det_val).lower()
        all_da.extend(res.get("stats_da", []))
        all_sero.extend(res.get("stats_sero", []))
        charge_da.extend(res.get("stats_charge_da", []))
        charge_sero.extend(res.get("stats_charge_sero", []))
        current_da.extend(res.get("stats_current_da", []))
        current_sero.extend(res.get("stats_current_sero", []))
        seq_len = float(res.get("sequence_length", 0))
        total_symbols += seq_len
        errors = float(res.get("errors", seq_len * float(res.get("ser", 0.0))))
        total_errors += errors
        subsymbol_errors = res.get("subsymbol_errors", {})
        if isinstance(subsymbol_errors, dict):
            try:
                mosk_errors_total += int(subsymbol_errors.get("mosk", 0))
            except (TypeError, ValueError):
                pass
            try:
                csk_errors_total += int(subsymbol_errors.get("csk", 0))
            except (TypeError, ValueError):
                pass
        mosk_correct = res.get("n_mosk_correct", None)
        if mosk_correct is not None:
            try:
                mosk_correct_total += int(mosk_correct)
                mosk_correct_seen = True
            except (TypeError, ValueError):
                pass
        sigma_diff_charge = _prefer_measured(res, "noise_sigma_diff_charge")
        if not math.isfinite(sigma_diff_charge):
            sigma_diff_charge = _prefer_measured(res, "noise_sigma_I_diff")
        sigma_diff_charge_vals.append(sigma_diff_charge)
        decision_window = _to_float(res.get("decision_window_s"))
        if math.isfinite(sigma_diff_charge) and math.isfinite(decision_window) and decision_window > 0:
            sigma_diff_current_vals.append(float(sigma_diff_charge) / decision_window)
        else:
            sigma_diff_current_vals.append(float("nan"))

        isi_enabled_val = res.get("isi_enabled", None)
        if isi_enabled_val is not None:
            isi_enabled_vals.append(bool(isi_enabled_val))
        isi_memory_vals.append(_to_float(res.get("isi_memory_symbols")))
        isi_overlap_vals.append(_to_float(res.get("isi_overlap_ratio")))
        isi_ratio_mean_vals.append(_to_float(res.get("isi_ratio_mean")))
        isi_ratio_median_vals.append(_to_float(res.get("isi_ratio_median")))

        level_summary = res.get("csk_level_stats")
        if isinstance(level_summary, dict):
            for key_raw, payload in level_summary.items():
                if not isinstance(payload, dict):
                    continue
                try:
                    level_idx = int(key_raw)
                except (TypeError, ValueError):
                    continue
                _merge_stat_summary(csk_level_summary, level_idx, payload)

        levels = res.get("stats_csk_levels", [])
        if isinstance(levels, list):
            for idx_level, samples in enumerate(levels):
                if not isinstance(samples, list):
                    continue
                filtered = _coerce_finite(samples)
                if filtered:
                    csk_level_samples.setdefault(idx_level, []).extend(filtered)

        amp_summary = res.get("hybrid_amp_stats")
        if isinstance(amp_summary, dict):
            for key_raw, payload in amp_summary.items():
                if not isinstance(payload, dict):
                    continue
                try:
                    mol_label, amp_token = str(key_raw).split("_", 1)
                    amp_idx = int(amp_token)
                except (ValueError, AttributeError):
                    continue
                _merge_stat_summary(hybrid_amp_summary, (mol_label.upper(), amp_idx), payload)

        amp_stats = res.get("stats_hybrid_amp", [])
        if isinstance(amp_stats, list):
            for bit_idx, samples in enumerate(amp_stats[:2]):
                if not isinstance(samples, list):
                    continue
                filtered = _coerce_finite(samples)
                if filtered:
                    hybrid_amp_samples.setdefault(bit_idx, []).extend(filtered)

    snr_lin = calculate_snr_from_stats(all_da, all_sero) if all_da and all_sero else 0.0
    snr_legacy_db = (10.0 * np.log10(snr_lin)) if snr_lin > 0 else float("nan")
    snr_db_mosk = snr_legacy_db if mode_upper in ("MOSK", "HYBRID") else float("nan")
    if mode_upper in ("MOSK", "HYBRID"):
        metrics["snr_db_mosk"] = snr_db_mosk

    snr_db_csk_min = _min_adjacent_snr_summary(csk_level_summary) if csk_level_summary else float("nan")
    if math.isnan(snr_db_csk_min):
        snr_db_csk_min = _min_adjacent_snr(csk_level_samples)
    metrics["snr_db_csk_min"] = snr_db_csk_min

    snr_db_amp = float("nan")
    if hybrid_amp_summary:
        grouped: Dict[str, Dict[int, Dict[str, float]]] = {}
        for (mol, amp_idx), summary in hybrid_amp_summary.items():
            grouped.setdefault(mol, {})[amp_idx] = summary
        worst_val = float("nan")
        for entries in grouped.values():
            if 0 in entries and 1 in entries:
                snr_val = _paired_snr_db_summary(entries[0], entries[1])
                if math.isnan(snr_val):
                    continue
                if math.isnan(worst_val) or snr_val < worst_val:
                    worst_val = snr_val
        if not math.isnan(worst_val):
            snr_db_amp = worst_val
    if math.isnan(snr_db_amp):
        bit0_samples = hybrid_amp_samples.get(0, [])
        bit1_samples = hybrid_amp_samples.get(1, [])
        if bit0_samples and bit1_samples:
            _paired_snr_db(bit0_samples, bit1_samples)
    metrics["snr_db_amp"] = snr_db_amp

    snr_db = snr_legacy_db
    if mode_upper == "CSK" and math.isfinite(snr_db_csk_min):
        snr_db = snr_db_csk_min
    elif mode_upper == "HYBRID":
        candidates = [val for val in (snr_db_mosk, snr_db_amp) if math.isfinite(val)]
        if candidates:
            snr_db = min(candidates)
    metrics["snr_db"] = snr_db

    mosk_stat_delta_mean = float("nan")
    mosk_stat_units = ""
    if mode_upper in ("MOSK", "HYBRID"):
        if all_da and all_sero:
            stat_mean_da = float(np.nanmean(all_da))
            stat_mean_sero = float(np.nanmean(all_sero))
            if math.isfinite(stat_mean_da) and math.isfinite(stat_mean_sero):
                mosk_stat_delta_mean = float(stat_mean_da - stat_mean_sero)
        if detector_mode == "raw":
            mosk_stat_units = "raw_charge"
        elif detector_mode == "whitened":
            mosk_stat_units = "whitened_sigma_diff"
        else:
            mosk_stat_units = "normalized_sigma_diff"
    metrics["mosk_stat_delta_mean"] = mosk_stat_delta_mean
    metrics["mosk_stat_units"] = mosk_stat_units

    if mode_upper == "HYBRID" and total_symbols > 0:
        if not mosk_correct_seen:
            mosk_correct_total = max(int(round(total_symbols)) - mosk_errors_total, 0)
        mosk_ser = mosk_errors_total / total_symbols
        conditional_csk_ser = csk_errors_total / mosk_correct_total if mosk_correct_total > 0 else 0.0
        correct_csk = max(mosk_correct_total - csk_errors_total, 0)
        bits_mosk_realized = (total_symbols - mosk_errors_total) / total_symbols
        bits_csk_realized = correct_csk / total_symbols
        bits_total_realized = bits_mosk_realized + bits_csk_realized
        metrics["mosk_ser"] = float(mosk_ser)
        metrics["conditional_csk_ser"] = float(conditional_csk_ser)
        metrics["hybrid_bits_per_symbol_total"] = (
            float(bits_total_realized) if math.isfinite(bits_total_realized) else float("nan")
        )

    if isi_enabled_vals:
        metrics["isi_enabled"] = bool(any(isi_enabled_vals))
    med_isi_memory = _finite_median(isi_memory_vals)
    if math.isfinite(med_isi_memory):
        metrics["isi_memory_symbols"] = int(round(med_isi_memory))
    metrics["isi_overlap_ratio"] = _finite_median(isi_overlap_vals)
    metrics["isi_ratio_mean"] = _finite_median(isi_ratio_mean_vals)
    metrics["isi_ratio_median"] = _finite_median(isi_ratio_median_vals)
    if detector_mode:
        metrics["detector_mode"] = detector_mode

    delta_q = float("nan")
    delta_i = float("nan")
    if charge_da and charge_sero:
        delta_q = float(np.nanmean(charge_da) - np.nanmean(charge_sero))
        metrics["delta_Q_diff"] = delta_q
    if current_da and current_sero:
        delta_i = float(np.nanmean(current_da) - np.nanmean(current_sero))
        metrics["delta_I_diff"] = delta_i

    med_sigma_diff_charge = _finite_median(sigma_diff_charge_vals)
    med_sigma_diff_current = _finite_median(sigma_diff_current_vals)
    if math.isfinite(delta_q) and math.isfinite(med_sigma_diff_charge) and med_sigma_diff_charge > 0:
        metrics["delta_over_sigma_Q"] = float(delta_q / med_sigma_diff_charge)
    if math.isfinite(delta_i) and math.isfinite(med_sigma_diff_current) and med_sigma_diff_current > 0:
        metrics["delta_over_sigma_I"] = float(delta_i / med_sigma_diff_current)

    ser = total_errors / total_symbols if total_symbols > 0 else float("nan")
    metrics["ser"] = max(0.0, min(1.0, ser)) if math.isfinite(ser) else float("nan")
    return metrics
