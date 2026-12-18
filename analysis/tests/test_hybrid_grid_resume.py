"""Resume of the Hybrid guard/ISI distance grid with the backend's own result files."""

from __future__ import annotations

from types import SimpleNamespace

from analysis import core_analysis_backend as core
from analysis.services import guard_isi


def _apply_sweep_param(cfg, param, value):
    section, field = param.split(".", 1)
    cfg.setdefault(section, {})[field] = value


def _cfg() -> dict:
    return {
        "pipeline": {
            "modulation": "Hybrid",
            "Nm_per_symbol": 1000.0,
            "distance_um": 25.0,
            "symbol_period_s": 1.0,
            "use_control_channel": False,
        },
        "analysis": {"stage4_grid_seed_count": 3},
    }


def _run_grid(out_csv, seeds, resume: bool) -> list[int]:
    evaluated: list[int] = []

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        evaluated.append(int(seed))
        return {
            "ser": 0.0,
            "subsymbol_errors": {"mosk": 0, "csk": 0},
            "symbol_period_s": 1.0,
            "isi_memory_symbols": 1.0,
            "isi_overlap_ratio": 0.0,
            "isi_ratio_mean": 0.0,
            "isi_ratio_median": 0.0,
        }

    backend = SimpleNamespace(
        _apply_sweep_param=_apply_sweep_param,
        calibrate_thresholds_cached=lambda cfg, seeds, recalibrate=False: {
            "hybrid_threshold_da": 0.1,
            "hybrid_threshold_sero": 0.2,
        },
        _apply_thresholds_into_cfg=lambda cfg, thresholds: cfg["pipeline"].update(thresholds),
        get_nt_params=lambda cfg, name: {},
        _stable_cache_token=core._stable_cache_token,
        _atomic_write_json=core._atomic_write_json,
        _robust_read_csv=core._robust_read_csv,
        flush_staged_rows=core.flush_staged_rows,
        append_row_atomic=core.append_row_atomic,
        _dedupe_guard_dataframe=core._dedupe_guard_dataframe,
        _atomic_write_csv=core._atomic_write_csv,
        _merge_branch_csv=core._merge_branch_csv,
        _load_stage_csv=core._load_stage_csv,
        run_single_instance=run_single_instance,
        calculate_dynamic_symbol_period=lambda distance, cfg: 1.0,
    )
    guard_isi.write_hybrid_isi_distance_grid(backend, _cfg(), [25.0], [0.1], out_csv, seeds, resume=resume)
    return evaluated


def test_hybrid_grid_resume_reuses_the_points_of_an_identical_run(tmp_path) -> None:
    out_csv = tmp_path / "isi_grid_hybrid.csv"

    assert _run_grid(out_csv, [11, 12, 13], resume=False) == [11, 12, 13]
    # The CSV writer's metadata sidecar must not replace the grid's resume record.
    assert out_csv.with_name("isi_grid_hybrid__noctrl.csv.meta.json").exists()
    assert _run_grid(out_csv, [11, 12, 13], resume=True) == []


def test_hybrid_grid_resume_recomputes_after_a_change_of_the_evaluation_seeds(tmp_path) -> None:
    out_csv = tmp_path / "isi_grid_hybrid.csv"

    assert _run_grid(out_csv, [11, 12, 13], resume=False) == [11, 12, 13]
    assert _run_grid(out_csv, [21, 22, 23], resume=True) == [21, 22, 23]


def test_hybrid_grid_resume_recomputes_points_of_an_earlier_calibration_seed_scheme(tmp_path, monkeypatch) -> None:
    out_csv = tmp_path / "isi_grid_hybrid.csv"

    with monkeypatch.context() as patch:
        patch.setattr(guard_isi, "CALIBRATION_SEED_SCHEME", "earlier_scheme")
        assert _run_grid(out_csv, [11, 12, 13], resume=False) == [11, 12, 13]
        assert _run_grid(out_csv, [11, 12, 13], resume=True) == []

    assert _run_grid(out_csv, [11, 12, 13], resume=True) == [11, 12, 13]
    assert _run_grid(out_csv, [11, 12, 13], resume=True) == []
