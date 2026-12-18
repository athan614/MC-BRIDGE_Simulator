"""Stage 10 when no operating point qualifies for the information-retention proxy."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from analysis.studies import capacity_analysis as capacity


def _cfg() -> dict:
    return {
        "pipeline": {
            "csk_levels": 4,
            "modulation": "MoSK",
            "distance_um": 45.0,
            "Nm_per_symbol": 5000.0,
            "symbol_period_s": 1.0,
            "time_window_s": 1.0,
            "enable_isi": False,
            "use_control_channel": True,
        },
        "sim": {"dt_s": 0.1},
        "detection": {"decision_window_policy": "full_ts"},
    }


def _args(modes: str, target_ser: float = 0.01, resume: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        samples=2,
        mc=20,
        target_ser=target_ser,
        modes=modes,
        progress="none",
        ablation="on",
        resume=resume,
        force=False,
        isi_state="off",
    )


def _install(monkeypatch, tmp_path, args: SimpleNamespace) -> None:
    monkeypatch.setattr(capacity, "project_root", tmp_path)
    monkeypatch.setattr(capacity, "_load_cfg", _cfg)
    monkeypatch.setattr(capacity, "_parse_args", lambda: args)
    monkeypatch.setattr(capacity, "calculate_dynamic_symbol_period", lambda distance_um, cfg_run: 2.0)
    monkeypatch.setattr(
        capacity,
        "_collect_confusion_from_cache",
        lambda mode, nm, use_ctrl, cfg_run: (np.eye(4, dtype=int), nm, 4),
    )
    monkeypatch.setattr(capacity, "soft_mi_from_Q", lambda *a, **k: 0.4)


def _write_mosk_inputs_without_qualifying_row(data_dir) -> None:
    pd.DataFrame(
        [
            {"pipeline_Nm_per_symbol": 5000.0, "distance_um": 45.0, "ser": 0.44, "use_ctrl": False},
            {"pipeline_Nm_per_symbol": 20000.0, "distance_um": 45.0, "ser": 0.23, "use_ctrl": False},
        ]
    ).to_csv(data_dir / "ser_vs_nm_mosk.csv", index=False)
    pd.DataFrame(
        [{"distance_um": 25.0, "lod_nm": float("nan"), "lod_found": False, "ser_at_lod": 1.0, "use_ctrl": False}]
    ).to_csv(data_dir / "lod_vs_distance_mosk.csv", index=False)


def test_stage10_without_inputs_ends_cleanly_and_names_missing_files(monkeypatch, tmp_path, capsys) -> None:
    _install(monkeypatch, tmp_path, _args("MoSK"))

    capacity.main()

    out = capsys.readouterr().out
    assert "ser_vs_nm_mosk.csv not found" in out
    assert "lod_vs_distance_mosk.csv not found" in out
    assert "target SER 0.01" in out
    assert "no operating point qualified for MoSK" in out
    assert "[saved]" not in out
    assert not (tmp_path / "results" / "data" / "capacity_bounds_mosk.csv").exists()
    assert not (tmp_path / "results" / "data" / "capacity_bounds_table.tex").exists()
    figures = tmp_path / "results" / "figures"
    assert not figures.exists() or not any(figures.iterdir())


def test_stage10_inputs_without_qualifying_row_remove_earlier_table(monkeypatch, tmp_path, capsys) -> None:
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    _write_mosk_inputs_without_qualifying_row(data_dir)
    earlier = data_dir / "capacity_bounds_mosk.csv"
    pd.DataFrame([{"mode": "MoSK", "distance_um": 45.0, "Nm": 20000.0, "use_ctrl": False, "I_soft_bits": 0.24}]).to_csv(
        earlier, index=False
    )
    figures = tmp_path / "results" / "figures"
    figures.mkdir(parents=True)
    earlier_fig = figures / "fig_capacity_mosk.png"
    earlier_fig.write_bytes(b"png")
    _install(monkeypatch, tmp_path, _args("MoSK"))

    capacity.main()

    out = capsys.readouterr().out
    assert "ser_vs_nm_mosk.csv has no usable row with ser <= 0.01 for CTRL off" in out
    assert "lod_vs_distance_mosk.csv has no usable row with lod_found true and ser_at_lod <= 0.01 for CTRL off" in out
    assert not earlier.exists()
    assert "[removed]" in out
    assert f"[note] {earlier_fig} is left from an earlier run" in out
    assert earlier_fig.read_bytes() == b"png"
    assert "no capacity table or figure written" in out


def test_stage10_writes_rows_of_qualifying_modes_and_names_inputs_of_the_others(monkeypatch, tmp_path, capsys) -> None:
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    _write_mosk_inputs_without_qualifying_row(data_dir)
    pd.DataFrame(
        [{"pipeline_Nm_per_symbol": 1000.0, "distance_um": 25.0, "ser": 0.005, "use_ctrl": True}]
    ).to_csv(data_dir / "ser_vs_nm_csk.csv", index=False)
    _install(monkeypatch, tmp_path, _args("MoSK,CSK"))

    capacity.main()

    out = capsys.readouterr().out
    assert "ser_vs_nm_mosk.csv has no usable row with ser <= 0.01 for CTRL off" in out
    written = pd.read_csv(data_dir / "capacity_bounds_mosk_csk.csv")
    assert written["mode"].tolist() == ["CSK"]
    assert written["Nm"].tolist() == [1000.0]
    assert (tmp_path / "results" / "figures" / "fig_capacity_csk.png").exists()
    assert out.rstrip().endswith("[done] Information-retention proxy analysis complete.")
