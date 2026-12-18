"""Tests for core-runner CLI validation and unsupported option combinations."""

from __future__ import annotations

import pytest

from analysis import core_analysis_backend as core


@pytest.mark.parametrize("flag", ["--nm-grid", "--nm-grid-hybrid"])
def test_parse_arguments_rejects_invalid_nm_grid(flag: str) -> None:
    with pytest.raises(SystemExit):
        core.parse_arguments([flag, "100,25.5"])


def test_parse_arguments_supports_explicit_enable_isi() -> None:
    args = core.parse_arguments(["--enable-isi"])

    assert args.enable_isi is True
    assert args.disable_isi is False


def test_parse_arguments_accepts_valid_mode_specific_nm_grid() -> None:
    args = core.parse_arguments(["--nm-grid-hybrid", "100,200"])

    assert args.cli_nm_overrides["Hybrid"] == [100, 200]


def test_parse_arguments_supports_seed_base_override() -> None:
    args = core.parse_arguments(["--seed-base", "123456"])

    assert args.seed_base == 123456


def test_parse_arguments_rejects_negative_seed_base() -> None:
    with pytest.raises(SystemExit):
        core.parse_arguments(["--seed-base", "-1"])


def test_parse_arguments_leaves_yaml_owned_cli_overrides_unset_when_omitted() -> None:
    args = core.parse_arguments([])

    assert args.channel_profile is None
    assert args.csk_level_scheme is None
    assert args.use_ctrl is None
    assert args.allow_ts_exceed is None
    assert args.correlation_mode == "legacy"


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("fixed-rho", "legacy"),
        ("calibration-rho", "measured"),
        ("empirical-rho", "measured"),
    ],
)
def test_parse_arguments_accepts_user_friendly_correlation_aliases(alias: str, canonical: str) -> None:
    args = core.parse_arguments(["--correlation-mode", alias])

    assert args.correlation_mode == canonical


def test_apply_cli_overrides_can_explicitly_disable_yaml_allow_ts_exceed() -> None:
    cfg = {"analysis": {"allow_ts_exceed": True}, "pipeline": {}}
    args = core.parse_arguments(["--no-allow-ts-exceed"])

    core.apply_cli_overrides(cfg, args)

    assert cfg["analysis"]["allow_ts_exceed"] is False


def test_apply_cli_overrides_preserves_yaml_channel_profile_and_csk_scheme() -> None:
    cfg = {
        "pipeline": {
            "channel_profile": "dual",
            "csk_level_scheme": "zero_based",
            "use_control_channel": False,
        }
    }

    core.apply_cli_overrides(cfg, core.parse_arguments([]))

    assert cfg["pipeline"]["channel_profile"] == "dual"
    assert cfg["pipeline"]["csk_level_scheme"] == "zero_based"
    assert cfg["pipeline"]["use_control_channel"] is False


def test_apply_cli_overrides_uses_fallbacks_when_yaml_and_cli_omit_values() -> None:
    cfg = {"pipeline": {}}

    core.apply_cli_overrides(cfg, core.parse_arguments([]))

    assert cfg["pipeline"]["channel_profile"] == "tri"
    assert cfg["pipeline"]["csk_level_scheme"] == "uniform"


def test_legacy_correlation_policy_preserves_fixed_post_ctrl_rho() -> None:
    cfg = {
        "pipeline": {},
        "noise": {
            "effective_correlation": 0.9,
            "rho_signal_ctrl": 0.9,
            "rho_between_channels_after_ctrl": 0.5,
        },
    }

    core._apply_correlation_policy(cfg, "legacy")

    assert cfg["noise"]["rho_signal_ctrl"] == pytest.approx(0.9)
    assert cfg["noise"]["rho_between_channels_after_ctrl"] == pytest.approx(0.5)
    assert cfg["pipeline"]["rho_signal_ctrl_used"] == pytest.approx(0.9)
    assert cfg["pipeline"]["rho_between_channels_after_ctrl_used"] == pytest.approx(0.5)
    assert cfg["pipeline"]["_use_measured_rho"] is False


def test_csk_quick_measured_rho_does_not_replace_configured_fallback(monkeypatch, tmp_path) -> None:
    def fake_run_calibration_symbols(_cfg, symbol, **_kwargs):
        center = 0.0 if int(symbol) == 0 else 10.0
        return {
            "q_values": [center, center + 0.5],
            "rho_signal_ctrl_measured": 0.1,
            "rho_cc_measured": 0.1,
        }

    monkeypatch.setattr(core, "run_calibration_symbols", fake_run_calibration_symbols)
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: tmp_path / "thresholds.json")

    cfg = {
        "_correlation_mode": "measured",
        "_cal_min_seeds": 1,
        "_cal_max_seeds": 1,
        "_cal_min_samples_per_class": 1,
        "_cal_enable_es_mosk": False,
        "pipeline": {
            "_correlation_mode": "measured",
            "_use_measured_rho": True,
            "modulation": "CSK",
            "csk_levels": 2,
            "csk_target_channel": "DA",
            "csk_combiner": "zscore",
            "use_control_channel": True,
            "symbol_period_s": 1.0,
            "time_window_s": 1.0,
            "Nm_per_symbol": 100.0,
            "distance_um": 50.0,
        },
        "sim": {"dt_s": 0.1},
        "detection": {"decision_window_policy": "full_ts"},
        "noise": {
            "rho_corr": 0.9,
            "rho_correlated": 0.9,
            "rho_signal_ctrl": 0.9,
            "rho_between_channels_after_ctrl": 0.5,
        },
        "neurotransmitters": {
            "DA": {"name": "DA", "q_eff_e": 1.0, "lambda": 1.0, "k_on_M_s": 1.0, "k_off_s": 1.0, "D_m2_s": 1.0},
            "SERO": {"name": "SERO", "q_eff_e": -1.0, "lambda": 1.0, "k_on_M_s": 1.0, "k_off_s": 1.0, "D_m2_s": 1.0},
        },
    }

    thresholds = core.calibrate_thresholds(cfg, [0], recalibrate=True, save_to_file=False)

    assert thresholds["rho_cc_measured"] == pytest.approx(0.1)
    assert thresholds["noise.rho_between_channels_after_ctrl"] == pytest.approx(0.5)
    assert thresholds["rho_between_channels_after_ctrl_used"] == pytest.approx(0.5)
    assert thresholds["rho_between_channels_after_ctrl_source"] == "configured_fallback"
    assert thresholds["rho_between_channels_after_ctrl_fallback_reason"] == "measured_below_floor"


def test_apply_cli_overrides_explicit_cli_values_override_yaml_values() -> None:
    cfg = {
        "pipeline": {
            "channel_profile": "tri",
            "csk_level_scheme": "uniform",
            "use_control_channel": True,
        }
    }

    args = core.parse_arguments(["--channel-profile", "single", "--csk-level-scheme", "zero-based"])
    core.apply_cli_overrides(cfg, args)

    assert cfg["pipeline"]["channel_profile"] == "single"
    assert cfg["pipeline"]["csk_level_scheme"] == "zero_based"
    assert cfg["pipeline"]["use_control_channel"] is False


def test_resolve_use_control_channel_preserves_yaml_when_cli_omits_ctrl_flag() -> None:
    cfg = {"pipeline": {"channel_profile": "tri", "use_control_channel": False}}
    args = core.parse_arguments([])
    profile = core._resolve_channel_profile(cfg, args)

    assert core._resolve_use_control_channel(cfg, args, profile) is False
    assert cfg["pipeline"]["use_control_channel"] is False


def test_resolve_use_control_channel_lets_explicit_cli_override_yaml_for_tri_profile() -> None:
    cfg = {"pipeline": {"channel_profile": "tri", "use_control_channel": False}}
    args = core.parse_arguments(["--with-ctrl"])
    profile = core._resolve_channel_profile(cfg, args)

    assert core._resolve_use_control_channel(cfg, args, profile) is True
    assert cfg["pipeline"]["use_control_channel"] is True


def test_resolve_use_control_channel_single_or_dual_profile_forces_ctrl_off() -> None:
    cfg = {"pipeline": {"channel_profile": "dual", "use_control_channel": True}}
    args = core.parse_arguments(["--with-ctrl"])
    profile = core._resolve_channel_profile(cfg, args)

    assert core._resolve_use_control_channel(cfg, args, profile) is False
    assert cfg["pipeline"]["use_control_channel"] is False


@pytest.mark.parametrize("mode", ["MoSK", "Hybrid"])
def test_channel_profile_single_is_rejected_for_two_species_modes(mode: str) -> None:
    with pytest.raises(ValueError, match="channel_profile=single"):
        core._validate_channel_profile_mode_compatibility("single", mode)


def test_channel_profile_single_remains_valid_for_csk_da_only_baseline() -> None:
    cfg = {"pipeline": {"modulation": "CSK", "channel_profile": "tri", "use_control_channel": True}}
    args = core.parse_arguments(["--channel-profile", "single", "--with-ctrl"])

    profile = core._resolve_channel_profile(cfg, args)
    core._validate_channel_profile_mode_compatibility(profile, "CSK")

    assert profile == "single"
    assert core._resolve_use_control_channel(cfg, args, profile) is False
    assert cfg["pipeline"]["use_control_channel"] is False
