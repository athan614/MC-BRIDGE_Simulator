"""Tests for modulation-aware sensitivity-noise selection."""

import pytest

from analysis.studies.sensitivity_study import _aggregate_results


def _fake_result(noise_sigma_i_diff: float, mosk_sigma_diff_used: float, decision_window_s: float = 0.1) -> dict:
    charge_da = [10.0, 11.0]
    charge_sero = [6.0, 7.0]
    current_da = [q / decision_window_s for q in charge_da]
    current_sero = [q / decision_window_s for q in charge_sero]
    return {
        "sequence_length": 2,
        "errors": 0,
        "stats_da": [1.0, 1.2],
        "stats_sero": [0.8, 0.9],
        "stats_charge_da": charge_da,
        "stats_charge_sero": charge_sero,
        "stats_current_da": current_da,
        "stats_current_sero": current_sero,
        "noise_sigma_I_diff": noise_sigma_i_diff,
        "mosk_sigma_diff_used": mosk_sigma_diff_used,
        "decision_window_s": decision_window_s,
    }


def test_mosk_sigma_selection_ctrl_invariant() -> None:
    cfg = {
        "pipeline": {"modulation": "Hybrid", "sequence_length": 2},
        "detection": {"decision_window_s": 0.1},
    }
    results_ctrl_off = [_fake_result(noise_sigma_i_diff=1.0, mosk_sigma_diff_used=2.0)]
    results_ctrl_on = [_fake_result(noise_sigma_i_diff=3.0, mosk_sigma_diff_used=2.0)]

    metrics_off = _aggregate_results(cfg, results_ctrl_off)
    metrics_on = _aggregate_results(cfg, results_ctrl_on)

    assert metrics_off["snr_q_db"] == pytest.approx(metrics_on["snr_q_db"])
    assert metrics_off["delta_over_sigma_Q"] == pytest.approx(metrics_on["delta_over_sigma_Q"])
    assert metrics_off["sigma_Q_diff_mosk_used"] == pytest.approx(2.0)
    assert metrics_on["sigma_Q_diff_mosk_used"] == pytest.approx(2.0)
    assert metrics_off["sigma_Q_diff_post"] == pytest.approx(1.0)
    assert metrics_on["sigma_Q_diff_post"] == pytest.approx(3.0)

