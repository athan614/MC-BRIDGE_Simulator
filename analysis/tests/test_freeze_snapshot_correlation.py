"""Frozen calibration snapshots carry the correlations of the noise covariance."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from analysis import core_analysis_backend as core
from src.config_utils import preprocess_config


def _config(mode: str, *, use_ctrl: bool = True) -> dict:
    cfg = preprocess_config(yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8")))
    cfg["pipeline"]["modulation"] = mode
    cfg["pipeline"]["use_control_channel"] = use_ctrl
    return cfg


def _snapshot_noise(cfg: dict) -> dict:
    snapshot = core._build_freeze_snapshot(cfg, "pipeline.distance_um", 45.0, [], False)
    assert snapshot is not None
    return snapshot["noise"]


def _correlation(matrix: list[list[float]]) -> float:
    covariance = np.asarray(matrix, dtype=float)
    return float(covariance[0, 1] / math.sqrt(covariance[0, 0] * covariance[1, 1]))


def test_snapshot_rho_cc_uses_referenced_covariance_for_non_equicorrelated_noise() -> None:
    cfg = _config("CSK")
    cfg["noise"]["correlation_matrices"] = {
        "thermal": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "flicker": [[1.0, 0.8, 0.8], [0.8, 1.0, 0.8], [0.8, 0.8, 1.0]],
        "drift": [[1.0, 0.8, 0.3], [0.8, 1.0, 0.3], [0.3, 0.3, 1.0]],
    }

    noise = _snapshot_noise(cfg)
    expected = _correlation(noise["noise_components"]["charge_covariance_referenced_C2"])

    assert noise["rho_cc"] == pytest.approx(expected, rel=1e-12)
    assert noise["rho_for_diff"] == pytest.approx(expected, rel=1e-12)
    assert abs(noise["rho_cc"] - float(cfg["noise"]["rho_between_channels_after_ctrl"])) > 0.1


def test_snapshot_rho_without_ctrl_uses_single_ended_covariance() -> None:
    cfg = _config("CSK", use_ctrl=False)

    noise = _snapshot_noise(cfg)
    expected = _correlation(noise["noise_components"]["charge_covariance_single_C2"])

    assert noise["rho_cc"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("mode", ["CSK", "Hybrid"])
def test_snapshot_rho_cc_is_unchanged_for_equicorrelated_default_noise(mode: str) -> None:
    noise = _snapshot_noise(_config(mode))

    assert noise["rho_cc"] == 0.5
    assert noise["rho_for_diff"] == 0.5
