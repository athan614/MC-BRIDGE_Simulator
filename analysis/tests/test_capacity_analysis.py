"""Tests for Stage 10 information-retention analysis and its numerical guards."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from analysis.studies import capacity_analysis as capacity


def _cfg(levels: int = 6) -> dict:
    return {
        "pipeline": {
            "csk_levels": levels,
            "modulation": "CSK",
            "distance_um": 25.0,
            "Nm_per_symbol": 1000.0,
            "symbol_period_s": 1.0,
            "time_window_s": 1.0,
        },
        "sim": {"dt_s": 0.1},
        "detection": {"decision_window_policy": "full_ts"},
    }


def test_alphabet_size_uses_configured_csk_levels() -> None:
    cfg = _cfg(levels=6)

    assert capacity._alphabet_size("MoSK", cfg) == 2
    assert capacity._alphabet_size("CSK", cfg) == 6
    assert capacity._alphabet_size("Hybrid", cfg) == 4


def test_collect_confusion_empty_cache_uses_configured_csk_levels(monkeypatch) -> None:
    monkeypatch.setattr(capacity, "_iter_ser_segments", lambda mode: [])

    confusion, nm_cache, total = capacity._collect_confusion_from_cache("CSK", 1000.0, True, _cfg(levels=5))

    assert confusion.shape == (5, 5)
    assert nm_cache is None
    assert total == 0


def test_collect_confusion_reads_transport_scoped_ser_cache(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(capacity, "project_root", tmp_path)
    seed_dir = (
        tmp_path
        / "results"
        / "cache"
        / "csk"
        / capacity.TRANSPORT_CACHE_SEGMENT
        / "corr_measured"
        / "ser_vs_nm_wctrl"
        / "1000"
    )
    seed_dir.mkdir(parents=True)
    (seed_dir / "seed_1.json").write_text(
        json.dumps({"symbols_tx": [0, 1, 2, 3], "symbols_rx": [0, 1, 1, 3]}),
        encoding="utf-8",
    )

    confusion, nm_cache, total = capacity._collect_confusion_from_cache("CSK", 1000.0, True, _cfg(levels=4))

    assert nm_cache == pytest.approx(1000.0)
    assert total == 4
    assert confusion.shape == (4, 4)
    assert confusion[2, 1] == 1


def test_soft_mi_calibrates_each_configured_csk_symbol(monkeypatch) -> None:
    seen_symbols: list[int] = []

    monkeypatch.setattr(capacity, "calculate_dynamic_symbol_period", lambda distance_um, cfg: 1.0)

    def fake_calibration(_cfg, *, symbol, mode, num_symbols):
        seen_symbols.append(int(symbol))
        return {"q_values": [float(symbol), float(symbol) + 0.1]}

    monkeypatch.setattr(capacity, "run_calibration_symbols", fake_calibration)

    result = capacity.soft_mi_from_Q(_cfg(levels=5), "CSK", 25.0, 1000.0, samples=2, mc_samples=20, use_ctrl=True)

    assert np.isfinite(result)
    assert seen_symbols == [0, 1, 2, 3, 4]


def test_soft_mi_returns_nan_when_calibration_missing_for_any_symbol(monkeypatch) -> None:
    monkeypatch.setattr(capacity, "calculate_dynamic_symbol_period", lambda distance_um, cfg: 1.0)

    def fake_calibration(_cfg, *, symbol, mode, num_symbols):
        if int(symbol) == 1:
            return {"q_values": []}
        return {"q_values": [float(symbol), float(symbol) + 0.1]}

    monkeypatch.setattr(capacity, "run_calibration_symbols", fake_calibration)

    result = capacity.soft_mi_from_Q(_cfg(levels=3), "CSK", 25.0, 1000.0, samples=2, mc_samples=20, use_ctrl=True)

    assert np.isnan(result)


def test_select_operating_point_requires_ser_at_or_below_target() -> None:
    df = pd.DataFrame(
        {
            "Nm_per_symbol": [1000.0, 2000.0, 3000.0],
            "ser": [0.08, 0.04, 0.02],
            "distance_um": [25.0, 25.0, 25.0],
            "use_ctrl": [1, 1, 1],
        }
    )

    nm, distance, use_ctrl = capacity._select_operating_point(df, target_ser=0.05)

    assert nm == pytest.approx(2000.0)
    assert distance == pytest.approx(25.0)
    assert use_ctrl is True


def test_select_operating_point_returns_none_when_no_ser_row_passes() -> None:
    df = pd.DataFrame(
        {
            "Nm_per_symbol": [1000.0, 2000.0],
            "ser": [0.08, 0.06],
            "distance_um": [25.0, 25.0],
        }
    )

    assert capacity._select_operating_point(df, target_ser=0.05) == (None, None, None)


def test_select_operating_grid_ignores_failing_ser_rows() -> None:
    df = pd.DataFrame(
        {
            "Nm_per_symbol": [1000.0, 2000.0, 3000.0],
            "ser": [0.06, 0.04, 0.03],
            "distance_um": [25.0, 25.0, 50.0],
            "use_ctrl": [True, True, True],
        }
    )

    combos = capacity._select_operating_grid(df, target_ser=0.05, desired_ctrl=True)

    assert combos == [(2000.0, 25.0, True), (3000.0, 50.0, True)]


def test_augment_with_lod_requires_successful_target_validation() -> None:
    df_lod = pd.DataFrame(
        {
            "distance_um": [25.0, 50.0, 75.0],
            "lod_nm": [1000.0, 2000.0, 3000.0],
            "use_ctrl": [True, True, True],
            "lod_found": [True, False, True],
            "ser_at_lod": [0.04, 0.03, 0.06],
        }
    )

    combos = capacity._augment_with_lod(df_lod, True, [], target_ser=0.05)

    assert combos == [(1000.0, 25.0, True)]


def test_resolve_detection_window_overwrites_stale_policy_window() -> None:
    cfg = _cfg(levels=4)
    cfg["sim"]["dt_s"] = 0.01
    cfg["pipeline"]["time_window_s"] = 0.0
    cfg["detection"] = {
        "decision_window_policy": "fraction_of_ts",
        "decision_window_fraction": 0.5,
        "decision_window_s": 0.9,
    }

    win = capacity._resolve_detection_window(cfg, Ts=1.0)

    assert win == pytest.approx(0.5)
    assert cfg["detection"]["decision_window_s"] == pytest.approx(0.5)
    assert cfg["detection"]["decision_window_anchor"] == "tail"
    assert cfg["pipeline"]["time_window_s"] == pytest.approx(0.5)


def test_plot_capacity_draws_soft_mi_proxy_line(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(capacity, "project_root", tmp_path)
    labels: list[str] = []
    original_plot = capacity.plt.Axes.plot

    def spy_plot(self, *args, **kwargs):
        labels.append(str(kwargs.get("label", "")))
        return original_plot(self, *args, **kwargs)

    monkeypatch.setattr(capacity.plt.Axes, "plot", spy_plot)
    df = pd.DataFrame(
        {
            "mode": ["CSK"],
            "distance_um": [25.0],
            "use_ctrl": [True],
            "I_soft_bits": [0.5],
            "I_hd_bits": [0.4],
            "I_sym_ceiling_bits": [0.8],
        }
    )

    capacity._plot_capacity(df, "CSK")

    assert any("Decision-stat soft-MI proxy" in label for label in labels)


def test_main_backfills_proxy_metadata_for_resumed_rows(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(capacity, "project_root", tmp_path)
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    out_csv = data_dir / "capacity_bounds_csk.csv"
    pd.DataFrame(
        [
            {
                "mode": "CSK",
                "distance_um": 25.0,
                "Nm": 1000.0,
                "use_ctrl": True,
                "I_soft_bits": 0.5,
                "capacity_soft_bits_per_s": 0.25,
            }
        ]
    ).to_csv(out_csv, index=False)
    monkeypatch.setattr(capacity, "_load_cfg", lambda: _cfg(levels=4))
    monkeypatch.setattr(
        capacity,
        "_parse_args",
        lambda: SimpleNamespace(
            samples=2,
            mc=20,
            target_ser=0.01,
            modes="CSK",
            progress="none",
            ablation="on",
            resume=True,
            force=False,
            isi_state="off",
        ),
    )

    capacity.main()

    written = pd.read_csv(out_csv)
    assert written["soft_mi_proxy_bits_per_symbol"].iloc[0] == pytest.approx(0.5)
    assert written["soft_mi_proxy_bits_per_s"].iloc[0] == pytest.approx(0.25)
    assert written["capacity_status"].iloc[0] == "ok"
    assert isinstance(written["capacity_warning"].iloc[0], str)
    assert "soft-MI proxy" in written["capacity_warning"].iloc[0]


def test_resume_key_includes_isi_state(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(capacity, "project_root", tmp_path)
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "mode": "CSK",
                "distance_um": 25.0,
                "Nm": 1000.0,
                "use_ctrl": True,
                "I_soft_bits": 0.2,
                "isi_enabled": False,
            }
        ]
    ).to_csv(data_dir / "capacity_bounds_csk.csv", index=False)
    pd.DataFrame(
        [
            {
                "Nm_per_symbol": 1000.0,
                "distance_um": 25.0,
                "ser": 0.0,
                "use_ctrl": True,
            }
        ]
    ).to_csv(data_dir / "ser_vs_nm_csk.csv", index=False)
    cfg = _cfg(levels=2)
    cfg["pipeline"]["enable_isi"] = False
    monkeypatch.setattr(capacity, "_load_cfg", lambda: cfg)
    monkeypatch.setattr(capacity, "calculate_dynamic_symbol_period", lambda distance_um, cfg_run: 2.0)
    monkeypatch.setattr(capacity, "_collect_confusion_from_cache", lambda mode, nm, use_ctrl, cfg_run: (np.eye(2, dtype=int), nm, 2))
    monkeypatch.setattr(capacity, "soft_mi_from_Q", lambda *args, **kwargs: 0.4)
    monkeypatch.setattr(
        capacity,
        "_parse_args",
        lambda: SimpleNamespace(
            samples=2,
            mc=20,
            target_ser=0.01,
            modes="CSK",
            progress="none",
            ablation="on",
            resume=True,
            force=False,
            isi_state="on",
        ),
    )

    capacity.main()

    written = pd.read_csv(data_dir / "capacity_bounds_csk.csv")
    assert len(written) == 2
    assert {bool(value) for value in written["isi_enabled"].tolist()} == {False, True}


@pytest.mark.parametrize("target_ser", [float("nan"), 0.0, 1.0, 1.2])
def test_main_rejects_invalid_target_ser(monkeypatch, target_ser: float) -> None:
    monkeypatch.setattr(
        capacity,
        "_parse_args",
        lambda: SimpleNamespace(
            samples=1,
            mc=1,
            target_ser=target_ser,
            modes="CSK",
            progress="none",
        ),
    )

    with pytest.raises(ValueError, match="target-ser"):
        capacity.main()
