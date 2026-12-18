"""Sequence-engine contract tests for production threshold calibration."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from analysis import core_analysis_backend as core


def _config(*, mode: str, detector_mode: str = "zscore") -> dict[str, Any]:
    return {
        "sim": {"dt_s": 0.01, "deterministic_mode": False},
        "pipeline": {
            "modulation": mode,
            "symbol_period_s": 1.0,
            "sequence_length": 8,
            "random_seed": 731,
            "Nm_per_symbol": 1000,
            "use_control_channel": mode != "MoSK",
            "detector_mode": detector_mode,
            "csk_levels": 4,
            "csk_target_channel": "DA",
            "csk_combiner": "zscore",
            "csk_selected_combiner": "zscore",
            "csk_store_combiner_meta": True,
            "csk_leakage_frac": 0.0,
            "ctrl_reference_gain": 0.9,
        },
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.6,
            "decision_window_anchor": "tail",
        },
        "noise": {"rho_signal_ctrl": 0.8, "rho_between_channels_after_ctrl": 0.4},
    }


def _constellation(tx: list[int]) -> list[dict[str, float]]:
    return [
        {
            "symbol_index": float(index),
            "symbol_tx": float(symbol),
            "q_da": float(10 + index),
            "q_sero": float(-10 - index),
        }
        for index, symbol in enumerate(tx)
    ]


def _common_result(tx: list[int]) -> dict[str, Any]:
    return {
        "symbols_tx": tx,
        "tx_symbols_overridden": True,
        "tx_symbols_source": "pipeline._tx_symbols_override",
        "constellation_points": _constellation(tx),
        "rho_cc": 0.41,
        "rho_cc_used": 0.41,
        "rho_cc_measured": 0.43,
        "rho_signal_ctrl_measured": 0.79,
        "rho_da_ctrl_measured": 0.78,
        "rho_sero_ctrl_measured": 0.80,
        "rho_between_channels_after_ctrl_used": 0.41,
        "ctrl_reference_gain": 0.9,
    }


def _forbid_direct_symbol_currents(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("production calibration must not call _single_symbol_currents directly")


def test_mosk_calibration_uses_override_warmup_and_sequence_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(mode="MoSK")
    original = copy.deepcopy(config)
    calls: list[dict[str, Any]] = []

    def fake_run_sequence(local: dict[str, Any]) -> dict[str, Any]:
        calls.append(copy.deepcopy(local))
        tx = list(local["pipeline"]["_tx_symbols_override"])
        result = _common_result(tx)
        result.update(
            {
                "mosk_stats_raw": [100.0 + index for index in range(len(tx))],
                "mosk_stats_zscore": [10.0 + index for index in range(len(tx))],
                "mosk_stats_whitened": [20.0 + index for index in range(len(tx))],
            }
        )
        return result

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(
        core, "_single_symbol_currents", _forbid_direct_symbol_currents, raising=False
    )
    result = core.run_calibration_symbols(
        config,
        0,
        mode="MoSK",
        tx_symbols=[0, 1, 0, 1],
        warmup_symbols=1,
        return_by_symbol=True,
    )

    assert result is not None
    assert config == original
    assert len(calls) == 1
    assert calls[0]["pipeline"]["_tx_symbols_override"] == [0, 1, 0, 1]
    assert calls[0]["pipeline"]["sequence_length"] == 4
    assert calls[0]["pipeline"]["random_seed"] == 731
    assert calls[0]["pipeline"]["use_control_channel"] is False
    assert result["warmup_symbols"] == 1
    assert result["retained_sequence_length"] == 3
    assert result["tx_symbols"] == [1, 0, 1]
    assert result["calibration_engine"] == "src.pipeline.run_sequence"
    assert result["q_values"] == [12.0]
    assert result["raw_stats"] == [102.0]
    assert result["whitened_stats"] == [22.0]
    assert result["aux_q"] == [(12.0, -12.0)]
    assert result["per_symbol"][1]["q_values"] == [11.0, 13.0]
    assert result["channel_integrals"]["runtime_detector"] == result["aux_q"]


def test_csk_mapping_preserves_combiner_and_correlation_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(mode="CSK")

    def fake_run_sequence(local: dict[str, Any]) -> dict[str, Any]:
        tx = list(local["pipeline"]["_tx_symbols_override"])
        result = _common_result(tx)
        result["stats_csk_levels"] = [
            [0.1, 0.2],
            [1.1, 1.2],
            [2.1],
            [3.1],
        ]
        return result

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(
        core, "_single_symbol_currents", _forbid_direct_symbol_currents, raising=False
    )
    result = core.run_calibration_symbols(
        config,
        1,
        mode="CSK",
        tx_symbols=[0, 1, 2, 3, 0, 1],
        warmup_symbols=1,
        return_by_symbol=True,
    )

    assert result is not None
    assert result["q_values"] == [1.1, 1.2]
    assert result["zscore_stats"] == [1.1, 1.2]
    assert result["raw_stats"] == [11.0, 15.0]
    assert result["combiner"] == "zscore"
    assert result["rho_cc"] == pytest.approx(0.41)
    assert result["rho_cc_measured"] == pytest.approx(0.43)
    assert result["rho_signal_ctrl_measured"] == pytest.approx(0.79)
    assert result["ctrl_reference_gain"] == pytest.approx(0.9)
    assert result["correlation_metadata"]["rho_da_ctrl_measured"] == pytest.approx(0.78)
    assert result["per_symbol"][0]["q_values"] == [0.2]


def test_hybrid_prefers_raw_per_class_arrays_and_applies_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(mode="Hybrid")
    calls = 0

    def fake_run_sequence(local: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        tx = list(local["pipeline"]["_tx_symbols_override"])
        result = _common_result(tx)
        result["hybrid_amplitude_stats_raw_by_class"] = {
            "DA_0": [100.0, 104.0],
            "DA_1": [101.0],
            "SERO_0": [102.0],
            "SERO_1": [103.0],
        }
        result["hybrid_identity_stats_raw_by_class"] = {
            "DA_0": [200.0, 204.0],
            "DA_1": [201.0],
            "SERO_0": [202.0],
            "SERO_1": [203.0],
        }
        return result

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(
        core, "_single_symbol_currents", _forbid_direct_symbol_currents, raising=False
    )
    result = core.run_calibration_symbols(
        config,
        0,
        mode="Hybrid",
        tx_symbols=[0, 1, 2, 3, 0],
        warmup_symbols=1,
        return_by_symbol=True,
    )

    assert result is not None
    assert calls == 1
    assert result["q_values"] == [104.0]
    assert result["zscore_stats"] == [104.0]
    assert result["hybrid_identity_stats"] == [204.0]
    assert result["per_symbol"][1]["q_values"] == [101.0]
    assert result["per_symbol"][2]["q_values"] == [102.0]
    assert result["hybrid_fallback_calibration_seeds"] == {}
    assert result["rho_cc_measured"] == pytest.approx(0.43)


def test_hybrid_fallback_uses_one_continuous_override_record_per_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(mode="Hybrid", detector_mode="raw")
    overrides: list[list[int]] = []

    def fake_run_sequence(local: dict[str, Any]) -> dict[str, Any]:
        tx = list(local["pipeline"]["_tx_symbols_override"])
        overrides.append(tx)
        result = _common_result(tx)
        if len(set(tx)) == 1 and len(overrides) > 1:
            symbol = tx[0]
            amp = symbol & 1
            result["stats_hybrid_amp"] = [[], []]
            result["stats_hybrid_amp"][amp] = [float(symbol) + 0.1 * index for index in range(len(tx))]
        return result

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(
        core, "_single_symbol_currents", _forbid_direct_symbol_currents, raising=False
    )
    result = core.run_calibration_symbols(
        config,
        0,
        mode="Hybrid",
        tx_symbols=[0, 1, 2, 3],
        return_by_symbol=True,
    )

    assert result is not None
    assert overrides[0] == [0, 1, 2, 3]
    assert len(overrides) == 5
    assert all(len(set(override)) == 1 for override in overrides[1:])
    assert set(result["hybrid_fallback_calibration_seeds"]) == {0, 1, 2, 3}
    assert result["per_symbol"][3]["q_values"] == [3.0]


def test_measure_rho_uses_one_noise_only_sequence_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(mode="CSK")
    calls: list[dict[str, Any]] = []

    def fake_run_sequence(local: dict[str, Any]) -> dict[str, Any]:
        calls.append(copy.deepcopy(local))
        return {
            "rho_signal_ctrl_measured": 0.77,
            "rho_da_ctrl_measured": 0.75,
            "rho_sero_ctrl_measured": 0.79,
        }

    monkeypatch.setattr(core, "run_sequence", fake_run_sequence)
    monkeypatch.setattr(
        core, "_single_symbol_currents", _forbid_direct_symbol_currents, raising=False
    )
    measured = core._measure_rho_for_seed(config, "CSK")

    assert measured == pytest.approx(0.77)
    assert len(calls) == 1
    pipeline = calls[0]["pipeline"]
    assert pipeline["_noise_only_run"] is True
    assert pipeline["Nm_per_symbol"] == 0
    assert pipeline["sequence_length"] == 20
    assert pipeline["_tx_symbols_override"] == [0] * 20
    assert pipeline["random_seed"] == 731
    assert pipeline["ctrl_reference_gain"] == pytest.approx(0.9)


def test_measure_rho_falls_back_to_component_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        core,
        "run_sequence",
        lambda _cfg: {
            "rho_signal_ctrl_measured": float("nan"),
            "rho_da_ctrl_measured": 0.6,
            "rho_sero_ctrl_measured": 0.8,
        },
    )
    assert core._measure_rho_for_seed(_config(mode="Hybrid"), "Hybrid") == pytest.approx(0.7)


def test_calibration_sequence_failures_return_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "run_sequence", lambda _cfg: (_ for _ in ()).throw(RuntimeError("boom")))
    assert core.run_calibration_symbols(_config(mode="MoSK"), 0, mode="MoSK") is None

    monkeypatch.setattr(
        core,
        "run_sequence",
        lambda _cfg: {
            "symbols_tx": [1],
            "constellation_points": [
                {"symbol_index": 0.0, "symbol_tx": 1.0, "q_da": 1.0, "q_sero": -1.0}
            ],
            "mosk_stats_raw": [1.0],
            "mosk_stats_zscore": [1.0],
            "mosk_stats_whitened": [1.0],
        },
    )
    assert core.run_calibration_symbols(
        _config(mode="MoSK"),
        0,
        mode="MoSK",
        tx_symbols=[0],
    ) is None


def test_calibration_sequence_failure_is_reported_to_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "run_sequence", lambda _cfg: (_ for _ in ()).throw(RuntimeError("boom")))
    failures: list[BaseException] = []

    assert core.run_calibration_symbols(_config(mode="MoSK"), 0, mode="MoSK", failures=failures) is None
    assert [str(exc) for exc in failures] == ["boom"]


def _threshold_config(mode: str) -> dict[str, Any]:
    config = _config(mode=mode)
    config["pipeline"].update({"distance_um": 45.0, "enable_isi": False})
    config["neurotransmitters"] = {
        "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "q_eff_e": -0.35, "D_m2_s": 4.9e-10, "lambda": 1.6},
        "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "q_eff_e": 0.35, "D_m2_s": 5.3e-10, "lambda": 1.6},
    }
    config.update({"_cal_min_seeds": 1, "_cal_max_seeds": 2, "_cal_min_samples_per_class": 1})
    return config


@pytest.mark.parametrize("mode", ["MoSK", "CSK", "Hybrid"])
def test_threshold_calibration_raises_when_every_run_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path, mode: str
) -> None:
    monkeypatch.setattr(core, "run_sequence", lambda _cfg: (_ for _ in ()).throw(RuntimeError("engine boom")))
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: tmp_path / "thresholds.json")

    with pytest.raises(RuntimeError, match="no finite samples") as excinfo:
        core.calibrate_thresholds(_threshold_config(mode), [0, 1], recalibrate=True, save_to_file=False)

    assert "engine boom" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    ("mode", "empty_symbol", "label"),
    [
        ("MoSK", 1, "molecule class SERO"),
        ("CSK", 2, "CSK level 2"),
        ("Hybrid", 3, "Hybrid amplitude class SERO high"),
    ],
)
def test_threshold_calibration_names_a_class_without_samples(
    monkeypatch: pytest.MonkeyPatch, tmp_path, mode: str, empty_symbol: int, label: str
) -> None:
    def fake_run_calibration_symbols(cfg, symbol, mode, **_kwargs):
        if mode == cfg_mode and int(symbol) == empty_symbol:
            return {"q_values": []}
        return {"q_values": [float(symbol), float(symbol) + 0.5]}

    cfg_mode = mode
    monkeypatch.setattr(core, "run_calibration_symbols", fake_run_calibration_symbols)
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: tmp_path / "thresholds.json")

    with pytest.raises(RuntimeError, match=label):
        core.calibrate_thresholds(_threshold_config(mode), [0], recalibrate=True, save_to_file=False)
