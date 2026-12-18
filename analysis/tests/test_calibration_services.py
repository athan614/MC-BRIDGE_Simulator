"""Tests for threshold-calibration orchestration and cache reuse."""

from copy import deepcopy

import pytest

from analysis import core_analysis_backend as core
from analysis.services import calibration


def test_should_apply_threshold_key_filters_diagnostics() -> None:
    assert calibration.should_apply_threshold_key("mosk_threshold") is True
    assert calibration.should_apply_threshold_key("q_values") is False
    assert calibration.should_apply_threshold_key("__meta__") is False


def test_apply_thresholds_into_cfg_routes_noise_and_window() -> None:
    cfg = {
        "pipeline": {"symbol_period_s": 2.0, "time_window_s": 0.5},
        "detection": {"decision_window_policy": "fraction_of_ts", "decision_window_fraction": 0.6},
    }
    calibration.apply_thresholds_into_cfg(
        cfg,
        {
            "noise.rho_signal_ctrl": 0.7,
            "mosk_threshold": 1.25,
            "__meta__": {"decision_window_used": 1.5},
        },
        enforce_min_window=lambda current_cfg, ts: ts * 0.8,
    )
    assert cfg["noise"]["rho_signal_ctrl"] == 0.7
    assert cfg["pipeline"]["mosk_threshold"] == 1.25
    assert cfg["detection"]["decision_window_s"] == 1.5
    assert cfg["detection"]["decision_window_policy"] == "fraction_of_ts"
    assert cfg["pipeline"]["time_window_s"] == 1.5


def test_run_calibration_symbols_passes_policy_window_to_sequence_engine(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run_sequence(local_cfg):
        captured["policy"] = local_cfg["detection"]["decision_window_policy"]
        captured["fraction"] = local_cfg["detection"]["decision_window_fraction"]
        tx = list(local_cfg["pipeline"]["_tx_symbols_override"])
        return {
            "symbols_tx": tx,
            "constellation_points": [
                {"symbol_index": index, "symbol_tx": value, "q_da": 1.0, "q_sero": 0.0}
                for index, value in enumerate(tx)
            ],
            "mosk_stats_raw": [1.0] * len(tx),
            "mosk_stats_zscore": [2.0] * len(tx),
            "mosk_stats_whitened": [2.0] * len(tx),
        }

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    cfg = {
        "sim": {"dt_s": 0.01},
        "pipeline": {
            "symbol_period_s": 1.0,
            "detector_mode": "zscore",
            "random_seed": 0,
            "use_control_channel": False,
        },
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.6,
        },
    }

    result = core.run_calibration_symbols(cfg, 0, mode="MoSK", num_symbols=2)
    assert result is not None
    assert captured == {"policy": "fraction_of_ts", "fraction": 0.6}


def test_infer_csk_threshold_orientation_uses_threshold_order() -> None:
    assert calibration.infer_csk_threshold_orientation([1.0, 2.0, 3.0], -1.0) is True
    assert calibration.infer_csk_threshold_orientation([3.0, 2.0, 1.0], 1.0) is False


def _threshold_cache_cfg(*, enable_isi: bool, isi_memory_symbols: int | None = None) -> dict:
    pipeline = {
        "modulation": "MoSK",
        "Nm_per_symbol": 1000.0,
        "distance_um": 45.0,
        "symbol_period_s": 5.0,
        "use_control_channel": False,
        "enable_isi": enable_isi,
    }
    if isi_memory_symbols is not None:
        pipeline["isi_memory_symbols"] = isi_memory_symbols
    return {
        "pipeline": pipeline,
        "detection": {"decision_window_s": 5.0},
        "noise": {},
        "oect": {},
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1.0, "k_off_s": 1.0, "q_eff_e": 1.0, "D_m2_s": 1e-10, "lambda": 1.0},
            "SERO": {"k_on_M_s": 1.0, "k_off_s": 1.0, "q_eff_e": -1.0, "D_m2_s": 1e-10, "lambda": 1.0},
        },
    }


def test_threshold_cache_defaults_to_runtime_isi_and_preserves_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(core, "project_root", tmp_path)
    runtime_isi_cfg = _threshold_cache_cfg(enable_isi=True)
    override_cfg = _threshold_cache_cfg(enable_isi=True)
    override_cfg["_cal_enable_isi"] = False

    assert "calisi1" in core._threshold_file_identity(runtime_isi_cfg)
    assert "calisi0" in core._threshold_file_identity(override_cfg)
    assert core._thresholds_filename(runtime_isi_cfg).name != core._thresholds_filename(override_cfg).name
    assert not (tmp_path / "results").exists()


def test_threshold_cache_identity_includes_calibration_isi_memory() -> None:
    cfg_short = _threshold_cache_cfg(enable_isi=True, isi_memory_symbols=3)
    cfg_long = _threshold_cache_cfg(enable_isi=True, isi_memory_symbols=9)

    assert core.get_cache_key(cfg_short) != core.get_cache_key(cfg_long)
    assert core._thresholds_filename(cfg_short).name != core._thresholds_filename(cfg_long).name


@pytest.mark.parametrize(
    ("mutation", "value"),
    [
        (("noise", "sample_rate_Hz"), 256.0),
        (("noise", "correlation_matrices"), {"flicker": [[1.0, 0.2, 0.3], [0.2, 1.0, 0.4], [0.3, 0.4, 1.0]]}),
        (("pipeline", "ctrl_reference_gain"), 0.85),
        (("transport", "observer_model"), "square_area_average"),
        (("transport", "gate_side_um"), 150.0),
        (("transport", "observer_quadrature_order"), 32),
        (("sim", "dt_s"), 0.02),
    ],
)
def test_threshold_cache_identity_tracks_sequence_noise_and_observer_configuration(
    mutation: tuple[str, str],
    value: object,
) -> None:
    baseline = _threshold_cache_cfg(enable_isi=False)
    baseline.update(
        {
            "noise": {"sample_rate_Hz": 128.0, "correlation_matrices": {}},
            "transport": {
                "observer_model": "point",
                "gate_side_um": 200.0,
                "observer_quadrature_order": 24,
            },
            "sim": {"dt_s": 0.01},
        }
    )
    changed = deepcopy(baseline)
    section, key = mutation
    changed[section][key] = value

    assert core.get_cache_key(baseline) != core.get_cache_key(changed)
    assert core._thresholds_filename(baseline).name != core._thresholds_filename(changed).name


@pytest.mark.parametrize("value", [2.5, "2.5", 0, -1])
def test_threshold_cache_rejects_invalid_explicit_isi_memory(value: object) -> None:
    cfg = _threshold_cache_cfg(enable_isi=True)
    cfg["pipeline"]["isi_memory_symbols"] = value

    with pytest.raises(ValueError, match="isi_memory_symbols"):
        core.get_cache_key(cfg)


@pytest.mark.parametrize("value", [10.5, "10.5", 0, -1])
def test_threshold_cache_rejects_invalid_isi_memory_cap(value: object) -> None:
    cfg = _threshold_cache_cfg(enable_isi=True)
    cfg["pipeline"]["isi_memory_cap_symbols"] = value

    with pytest.raises(ValueError, match="isi_memory_cap_symbols"):
        core.get_cache_key(cfg)
