"""Tests for Stage 09 symbol-period sweep validation, caching, and resume rules."""

import argparse
import json

import pandas as pd
import pytest

from analysis.stages import stage09_ts_anchors, stage09_ts_suite, stage09_ts_sweep
from analysis.stages.stage09_ts_anchors import (
    build_anchor_cache_path,
    build_stage09_cache_tag,
    calibrate_anchor_nm,
    load_anchor_cache,
    sanitize_cache_tag,
)
from analysis.stages.stage09_ts_suite import _ctrl_states_for_mode, _merge_panel_summaries, _stage09_ts_multipliers
from analysis.stages.stage09_ts_sweep import (
    DEFAULT_TS_GRID,
    _collect_point,
    _parse_ts_grid,
    _resolve_anchor_nm,
)
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import RNG_STREAM_SCHEMA_VERSION


def _model_versions() -> dict[str, str]:
    return {
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
    }


def test_parse_ts_grid_strips_x_suffix() -> None:
    assert _parse_ts_grid("1x, 2x, 5") == [1.0, 2.0, 5.0]


def test_parse_ts_grid_rejects_invalid_tokens() -> None:
    with pytest.raises(ValueError, match="invalid multiplier"):
        _parse_ts_grid("bad")


def test_parse_ts_grid_rejects_nonpositive_values() -> None:
    with pytest.raises(ValueError, match="invalid multiplier"):
        _parse_ts_grid("0x,-2x")


@pytest.mark.parametrize("token", ["nan", "NaN", "inf", "+inf", "infx"])
def test_parse_ts_grid_rejects_nonfinite_values(token: str) -> None:
    with pytest.raises(ValueError, match="invalid multiplier"):
        _parse_ts_grid(token)


@pytest.mark.parametrize("token", ["nan", "NaN", "inf", "+inf", "infx"])
def test_stage09_suite_ts_grid_rejects_nonfinite_values(token: str) -> None:
    args = argparse.Namespace(
        stage9_extra_args=f"--ts-grid {token}",
        ts_grid=None,
        fixed_nm=None,
        anchor_nm_policy=None,
        correlation_mode=None,
    )

    with pytest.raises(ValueError, match="invalid multiplier"):
        _stage09_ts_multipliers(args)


def test_stage09_ts_sweep_default_grid_is_stable() -> None:
    assert DEFAULT_TS_GRID == "1x,2x,5x,10x,20x"


def test_stage09_anchor_distance_prefers_analysis_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(stage09_ts_anchors, "DATA_DIR", tmp_path)
    (tmp_path / "ser_vs_nm_hybrid.csv").write_text("distance_um\n25\n25\n", encoding="utf-8")
    cfg = {
        "pipeline": {"distance_um": 45.0, "Nm_per_symbol": 2000.0},
        "analysis": {"stage09_anchor_distance_um": 75.0},
    }

    distance_um, nm = stage09_ts_anchors.resolve_anchor_distance(cfg, "Hybrid")

    assert distance_um == 75.0
    assert nm == 2000.0


def test_sanitize_cache_tag_normalizes_invalid_characters() -> None:
    assert sanitize_cache_tag(" stage09/ts sweep ") == "stage09_ts_sweep"


def test_build_stage09_cache_tag_includes_correlation_mode() -> None:
    cfg = {
        "_correlation_mode": "legacy",
        "pipeline": {
            "modulation": "Hybrid",
            "use_control_channel": True,
            "channel_profile": "tri",
            "detector_mode": "raw",
            "enable_isi": False,
            "symbol_period_policy": "dynamic",
        },
        "detection": {
            "decision_window_policy": "fraction",
            "decision_window_fraction": 0.5,
        },
    }

    tag = build_stage09_cache_tag(cfg, 50.0, 2000.0)

    assert "corrlegacy" in tag
    assert f"transport{TRANSPORT_MODEL_VERSION}" in tag


def test_build_stage09_cache_tag_preserves_fractional_distance() -> None:
    cfg = {
        "_correlation_mode": "measured",
        "pipeline": {
            "modulation": "Hybrid",
            "use_control_channel": True,
            "channel_profile": "tri",
            "detector_mode": "raw",
            "enable_isi": False,
            "symbol_period_policy": "dynamic",
        },
        "detection": {},
    }

    tag_37p4 = build_stage09_cache_tag(cfg, 37.4, 2000.0)
    tag_37p5 = build_stage09_cache_tag(cfg, 37.5, 2000.0)

    assert tag_37p4 != tag_37p5
    assert "d37p4um" in tag_37p4
    assert "d37p5um" in tag_37p5


def test_stage09_reusable_rows_require_matching_anchor_and_runtime_context() -> None:
    df = pd.DataFrame(
        [
            {
                "Ts_multiplier": 1.0,
                "correlation_mode": "measured",
                "distance_um": 25.0,
                "Nm_per_symbol": 2000.0,
                "use_ctrl": True,
                "enable_isi": False,
            },
            {
                "Ts_multiplier": 2.0,
                "correlation_mode": "measured",
                "distance_um": 75.0,
                "Nm_per_symbol": 2000.0,
                "use_ctrl": True,
                "enable_isi": False,
            },
            {
                "Ts_multiplier": 5.0,
                "correlation_mode": "measured",
                "distance_um": 75.0,
                "Nm_per_symbol": 2500.0,
                "use_ctrl": True,
                "enable_isi": False,
            },
        ]
    )

    reusable = stage09_ts_sweep._filter_reusable_ts_rows(
        df,
        correlation_mode="measured",
        anchor_distance=75.0,
        anchor_nm=2000.0,
        use_ctrl=True,
        enable_isi=False,
    )

    assert reusable["Ts_multiplier"].tolist() == [2.0]


def test_stage09_reusable_rows_reject_missing_anchor_metadata() -> None:
    df = pd.DataFrame(
        [
            {
                "Ts_multiplier": 1.0,
                "correlation_mode": "measured",
                "distance_um": 75.0,
            }
        ]
    )

    reusable = stage09_ts_sweep._filter_reusable_ts_rows(
        df,
        correlation_mode="measured",
        anchor_distance=75.0,
        anchor_nm=2000.0,
        use_ctrl=True,
        enable_isi=False,
    )

    assert reusable.empty


def test_build_anchor_cache_path_preserves_fractional_distance(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(stage09_ts_anchors, "project_root", tmp_path)
    path_37p4 = build_anchor_cache_path("Hybrid", 37.4, 0.01, False, True, "measured")
    path_37p5 = build_anchor_cache_path("Hybrid", 37.5, 0.01, False, True, "measured")

    assert path_37p4 != path_37p5
    assert "d37p4um" in path_37p4.name
    assert "d37p5um" in path_37p5.name
    assert sanitize_cache_tag(TRANSPORT_MODEL_VERSION) in path_37p4.name
    assert not (tmp_path / "results").exists()


def test_resolve_anchor_nm_rejects_negative_cli_nm() -> None:
    args = argparse.Namespace(
        anchor_nm_policy="cli",
        nm=-5.0,
        mode="Hybrid",
        target_ser=0.01,
        enable_isi=False,
        anchor_seq_len=None,
    )
    cfg = {
        "_correlation_mode": "measured",
        "pipeline": {
            "Nm_per_symbol": 2000.0,
            "use_control_channel": True,
        },
    }

    with pytest.raises(ValueError, match="Nm"):
        _resolve_anchor_nm(args, cfg, 50.0, [0])


@pytest.mark.parametrize("argv", [["--fixed-nm", "10.5"], ["--nm", "10.5"]])
def test_stage09_suite_rejects_fractional_fixed_nm(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        stage09_ts_suite.build_argument_parser().parse_args(argv)


def test_stage09_suite_accepts_integer_like_fixed_nm() -> None:
    args = stage09_ts_suite.build_argument_parser().parse_args(["--fixed-nm", "60.0"])

    assert args.fixed_nm == 60


def test_stage09_direct_cli_bridge_rejects_fractional_nm_alias() -> None:
    with pytest.raises(SystemExit):
        stage09_ts_suite._bridge_stage09_cli_args(["--nm", "10.5"])


def test_stage09_ts_sweep_rejects_fractional_cli_nm() -> None:
    with pytest.raises(SystemExit):
        stage09_ts_sweep.build_argument_parser().parse_args(["--nm", "10.5"])


def test_collect_point_rejects_negative_nm_before_integer_coercion() -> None:
    cfg = {
        "pipeline": {
            "modulation": "Hybrid",
            "csk_levels": 4,
            "use_control_channel": True,
        },
        "detection": {
            "decision_window_policy": "full_ts",
        },
        "sim": {
            "dt_s": 0.1,
        },
    }

    with pytest.raises(ValueError, match="Nm"):
        _collect_point(cfg, 1.0, -4.2, [])


def test_collect_point_rejects_fractional_nm_before_integer_coercion() -> None:
    cfg = {
        "pipeline": {
            "modulation": "Hybrid",
            "csk_levels": 4,
            "use_control_channel": True,
        },
        "detection": {
            "decision_window_policy": "full_ts",
        },
        "sim": {
            "dt_s": 0.1,
        },
    }

    with pytest.raises(ValueError, match="Nm"):
        _collect_point(cfg, 1.0, 10.5, [])


def test_load_anchor_cache_rejects_mismatched_correlation_mode(tmp_path) -> None:
    cache_path = tmp_path / "stage09_anchor.json"
    cache_path.write_text(
        json.dumps(
            {
                "nm_anchor": 1234.0,
                "target_ser": 0.01,
                **_model_versions(),
                "detector_mode": "raw",
                "correlation_mode": "legacy",
                "anchor_ctrl": True,
                "decision_window_policy": "fraction",
                "decision_window_fraction": 0.5,
                "anchor_seeds": 4,
                "anchor_seq_len": None,
            }
        ),
        encoding="utf-8",
    )

    assert (
        load_anchor_cache(
            cache_path,
            target_ser=0.01,
            detector_mode="raw",
            correlation_mode="measured",
            anchor_ctrl=True,
            decision_policy="fraction",
            decision_fraction=0.5,
            anchor_seeds=4,
            anchor_seq_len=None,
        )
        is None
    )
    assert load_anchor_cache(
        cache_path,
        target_ser=0.01,
        detector_mode="raw",
        correlation_mode="legacy",
        anchor_ctrl=True,
        decision_policy="fraction",
        decision_fraction=0.5,
        anchor_seeds=4,
        anchor_seq_len=None,
    ) == 1234.0


def test_load_anchor_cache_rejects_missing_transport_version(tmp_path) -> None:
    cache_path = tmp_path / "stage09_anchor.json"
    cache_path.write_text(
        json.dumps(
            {
                "nm_anchor": 1234.0,
                "target_ser": 0.01,
                "detector_mode": "raw",
                "correlation_mode": "legacy",
                "anchor_ctrl": True,
                "decision_window_policy": "fraction",
                "decision_window_fraction": 0.5,
                "anchor_seeds": 4,
                "anchor_seq_len": None,
            }
        ),
        encoding="utf-8",
    )

    assert (
        load_anchor_cache(
            cache_path,
            target_ser=0.01,
            detector_mode="raw",
            correlation_mode="legacy",
            anchor_ctrl=True,
            decision_policy="fraction",
            decision_fraction=0.5,
            anchor_seeds=4,
            anchor_seq_len=None,
        )
        is None
    )


def test_lookup_lod_anchor_nm_filters_by_correlation_mode(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "mode": "Hybrid",
                "isi_enabled": False,
                "use_ctrl": True,
                "distance_um": 50.0,
                "lod_nm": 1000.0,
                "correlation_mode": "legacy",
                **_model_versions(),
            },
            {
                "mode": "Hybrid",
                "isi_enabled": False,
                "use_ctrl": True,
                "distance_um": 50.0,
                "lod_nm": 2000.0,
                "correlation_mode": "measured",
                **_model_versions(),
            },
        ]
    ).to_csv(data_dir / "lod_vs_distance_hybrid.csv", index=False)
    monkeypatch.setattr(stage09_ts_anchors, "project_root", tmp_path)

    assert stage09_ts_anchors.lookup_lod_anchor_nm("Hybrid", 50.0, True, correlation_mode="legacy") == 1000.0
    assert stage09_ts_anchors.lookup_lod_anchor_nm("Hybrid", 50.0, True, correlation_mode="measured") == 2000.0
    assert stage09_ts_anchors.lookup_lod_anchor_nm("Hybrid", 50.0, True, correlation_mode="missing") is None


def test_calibrate_anchor_nm_internal_cache_tag_includes_correlation_mode(tmp_path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _fake_find_lod_for_ser(cfg_base, seeds, **kwargs):
        captured["cache_tag"] = kwargs.get("cache_tag")
        return 1500.0, 0.009, 0, {}

    monkeypatch.setattr(stage09_ts_anchors, "project_root", tmp_path)
    monkeypatch.setattr(stage09_ts_anchors, "find_lod_for_ser", _fake_find_lod_for_ser)
    monkeypatch.setattr(stage09_ts_anchors, "calculate_dynamic_symbol_period", lambda *_args, **_kwargs: 1.0)

    cfg = {
        "_correlation_mode": "measured",
        "pipeline": {
            "modulation": "Hybrid",
            "Nm_per_symbol": 2000.0,
            "use_control_channel": True,
        },
        "detection": {
            "decision_window_policy": "fraction",
            "decision_window_fraction": 0.5,
        },
        "sim": {
            "dt_s": 0.1,
        },
    }

    nm_anchor, source = calibrate_anchor_nm(
        cfg,
        37.5,
        0.01,
        [0, 1],
        "raw",
        False,
        None,
    )

    assert nm_anchor == 1500.0
    assert source == "calibrated"
    assert captured["cache_tag"] == (
        f"stage09_anchor_hybrid_d37p5um_ser0.01_isi0_corrmeasured_{sanitize_cache_tag(TRANSPORT_MODEL_VERSION)}"
    )


def test_stage09_mosk_only_emits_noctrl_branch() -> None:
    class _Args:
        ablation = "both"

    class _Context:
        args = _Args()

    assert _ctrl_states_for_mode(_Context(), "MoSK") == [False]
    assert _ctrl_states_for_mode(_Context(), "Hybrid") == [True, False]


def test_merge_panel_summaries_preserves_fractional_distance_suffix(tmp_path) -> None:
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    csv_path = data_dir / "snr_panels_summary_d37p5um_hybrid_ctrl.csv"
    pd.DataFrame(
        [
            {
                "Ts_multiplier": 1.0,
                "enable_isi": False,
                "use_ctrl": True,
                "distance_um": 37.5,
                **_model_versions(),
            }
        ]
    ).to_csv(csv_path, index=False)

    class _Context:
        results_dir = tmp_path / "results"

    _merge_panel_summaries(_Context(), [csv_path])

    merged_path = data_dir / "snr_panels_summary_d37p5um_hybrid_all.csv"
    assert merged_path.exists()
    merged = pd.read_csv(merged_path)
    assert merged["transport_model_version"].tolist() == [TRANSPORT_MODEL_VERSION]
