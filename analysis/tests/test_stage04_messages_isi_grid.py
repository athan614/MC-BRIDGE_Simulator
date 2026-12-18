"""Stage 04 says what it does with the Hybrid ISI-distance grid for every modulation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from analysis.stages import stage04_guard_frontier


def _apply_sweep_param(cfg: dict, name: str, value: Any) -> None:
    section, key = name.split(".", 1)
    cfg.setdefault(section, {})[key] = value


def _run_stage04(tmp_path, mode: str, isi_sweep: str) -> list[str]:
    calls: list[str] = []
    backend = SimpleNamespace(
        resolve_stage4_distance_grid=lambda cfg, grid, df_lod: [45.0],
        _resolve_anchor_distance=lambda cfg, df_lod, **kwargs: 45.0,
        calculate_dynamic_symbol_period=lambda distance, cfg: 1666.67,
        _enforce_min_window=lambda cfg, ts: ts,
        _apply_sweep_param=_apply_sweep_param,
        _coerce_float_sequence=lambda values: list(values or []),
        _filter_stage4_guard_values=lambda values, allow_negative: [v for v in values if v >= 0.0],
        # No guard factor within the runtime limits, as in the reference configuration.
        _calculate_guard_sampling_load=lambda cfg, pairs: ([], [], 0.0),
        _write_hybrid_isi_distance_grid=lambda **kwargs: calls.append("grid"),
        _downsample_guard_values=lambda values, count: list(values),
        _run_guard_frontier=lambda *args, **kwargs: calls.append("frontier"),
    )
    cfg = {
        "pipeline": {
            "modulation": mode,
            "Nm_per_symbol": 5000.0,
            "distance_um": 45.0,
            "use_control_channel": False,
            "guard_factor": 0.0,
            "sequence_length": 1000,
        },
        "detection": {},
        "analysis": {"stage4_guard_max_ts": 600.0},
    }
    context = SimpleNamespace(
        args=SimpleNamespace(
            recalibrate=False,
            sequence_length=1000,
            ablation_parallel=False,
            resume=False,
            isi_sweep=isi_sweep,
            progress="none",
            debug_calibration=False,
        ),
        cfg=cfg,
        mode=mode,
        data_dir=tmp_path,
        suffix="",
        lod_distance_grid=[45.0],
        df_lod=None,
        lod_results_path=tmp_path / "missing_lod.csv",
        corr_mode="legacy",
        do_isi=isi_sweep != "never",
        seeds=[11, 12],
        hierarchy_supported=False,
        pm=SimpleNamespace(set_status=lambda **kwargs: None),
        advance_manual_progress=lambda label: None,
        mode_key=None,
    )
    stage04_guard_frontier.execute(context, backend)
    return calls


@pytest.mark.parametrize("mode", ["MoSK", "CSK"])
@pytest.mark.parametrize("isi_sweep", ["always", "auto", "never"])
def test_non_hybrid_modes_say_the_isi_grid_is_hybrid_only(tmp_path, capsys, mode: str, isi_sweep: str) -> None:
    calls = _run_stage04(tmp_path, mode, isi_sweep)
    out = capsys.readouterr().out

    assert "skipped by --isi-sweep" not in out
    assert f"4. Hybrid ISI-distance grid not written: it is computed for Hybrid only (mode {mode})." in out
    assert calls == ["frontier"]


def test_hybrid_writes_the_isi_grid(tmp_path, capsys) -> None:
    calls = _run_stage04(tmp_path, "Hybrid", "always")
    out = capsys.readouterr().out

    assert "4. Generating Hybrid ISI-distance grid" in out
    assert "not written" not in out
    assert calls == ["grid", "frontier"]
