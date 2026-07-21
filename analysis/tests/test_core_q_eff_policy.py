"""Tests for effective-charge policy propagation through the core runner."""

from __future__ import annotations

import pytest

from analysis import core_analysis_backend as core


def _q_eff_cfg(*, policy: str = "legacy_divide_lambda", lambda_value: float = 1.6) -> dict:
    return {
        "transduction": {"q_eff_tortuosity_policy": policy},
        "neurotransmitters": {
            "DA": {
                "q_eff_e": -0.35,
                "lambda": lambda_value,
            },
        },
    }


def test_core_resolved_q_eff_uses_policy_switch() -> None:
    cfg = _q_eff_cfg()

    assert core._resolved_q_eff_e(cfg, "DA") == pytest.approx(-0.35 / 1.6)

    cfg["transduction"]["q_eff_tortuosity_policy"] = "lumped"
    assert core._resolved_q_eff_e(cfg, "DA") == pytest.approx(-0.35)


def test_core_q_eff_policy_helpers_fail_closed_for_invalid_policy() -> None:
    cfg = _q_eff_cfg(policy="unknown")

    with pytest.raises(ValueError, match="q_eff_tortuosity_policy"):
        core._q_eff_policy_cache_token(cfg)
    with pytest.raises(ValueError, match="q_eff_tortuosity_policy"):
        core._resolved_q_eff_e(cfg, "DA")


def test_core_resolved_q_eff_fails_closed_for_invalid_lambda() -> None:
    cfg = _q_eff_cfg(lambda_value=0.0)

    with pytest.raises(ValueError, match="lambda"):
        core._resolved_q_eff_e(cfg, "DA")
