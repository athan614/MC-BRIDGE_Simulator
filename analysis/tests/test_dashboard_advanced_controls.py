"""Tests for advanced dashboard controls and generated runner arguments."""

import argparse
from types import SimpleNamespace
from pathlib import Path

import pytest
import yaml

from analysis.dashboard import argparse_ui
from analysis.dashboard.argparse_ui import _group_parser_actions, _render_option, validate_parser_tokens
from analysis.dashboard import app
from analysis.dashboard.parser_registry import load_parser


def _option_map(parser_key: str, *, exclude_dests: set[str] | None = None) -> dict[str, object]:
    parser = load_parser(parser_key)

    assert parser is not None
    return {option.dest: option for option in _group_parser_actions(parser, exclude_dests=exclude_dests or set())}


def test_master_advanced_controls_expose_new_runner_flags_with_help_text() -> None:
    options = _option_map("master")

    expected = {
        "isi_ablation": "--isi-ablation",
        "isi_parallel": "--isi-parallel",
        "ts_parallel": "--ts-parallel",
        "shared_pool": "--shared-pool",
        "share_ablation_workers": "--share-ablation-workers",
        "ablation_total_worker_budget": "--ablation-total-worker-budget",
        "point_workers": "--point-workers",
    }

    for dest, flag in expected.items():
        option = options[dest]
        assert flag in option.option_strings
        assert option.help_text


def test_master_advanced_controls_hide_dashboard_owned_path_flags() -> None:
    parser = load_parser("master")

    assert parser is not None
    options = {
        option.dest: option
        for option in _group_parser_actions(parser, exclude_dests=app.MASTER_ADVANCED_EXCLUDES)
    }

    for hidden_dest in (
        "logdir",
        "no_log",
        "fsync_logs",
        "transcript_dir",
        "no_transcript",
    ):
        assert hidden_dest not in options


def test_stage_specific_advanced_controls_keep_stage8_and_stage9_tuners_separate() -> None:
    stage8_options = _option_map(
        "stage8",
        exclude_dests=app.STAGE_ADVANCED_EXCLUDES | app.STAGE_SPECIFIC_ADVANCED_EXCLUDES.get(8, set()),
    )
    stage9_options = _option_map(
        "stage9",
        exclude_dests=app.STAGE_ADVANCED_EXCLUDES | app.STAGE_SPECIFIC_ADVANCED_EXCLUDES.get(9, set()),
    )

    assert "--target-ser" in stage8_options["target_ser"].option_strings
    assert "--seed-workers" in stage8_options["seed_workers"].option_strings
    assert "--metric" in stage8_options["metric"].option_strings
    assert "--dual-ctrl" in stage8_options["dual_ctrl"].option_strings
    for hidden_stage8_dest in (
        "point_workers",
        "progress",
        "logdir",
        "no_log",
        "fsync_logs",
        "transcript_dir",
        "no_transcript",
        "force",
        "resume",
        "freeze_calibration",
        "ts_parallel",
    ):
        assert hidden_stage8_dest not in stage8_options

    assert "--fixed-nm" in stage9_options["fixed_nm"].option_strings
    assert "--anchor-seeds" in stage9_options["anchor_seeds"].option_strings
    assert "--sequence-length" in stage9_options["sequence_length"].option_strings
    for hidden_stage9_dest in (
        "anchor_nm_policy",
        "mode",
        "use_ctrl",
        "distance_um",
        "nm",
        "output_prefix",
        "output_dir",
        "suffix",
        "ts_grid",
        "progress",
        "logdir",
        "no_log",
        "fsync_logs",
        "transcript_dir",
        "no_transcript",
        "force",
        "resume",
        "enable_isi",
        "ts_parallel",
        "isi_parallel",
    ):
        assert hidden_stage9_dest not in stage9_options


def test_core_advanced_controls_hide_dashboard_owned_launch_flags() -> None:
    parser = load_parser("core")

    assert parser is not None
    options = {
        option.dest: option
        for option in _group_parser_actions(parser, exclude_dests=app.CORE_ADVANCED_EXCLUDES)
    }

    for hidden_dest in (
        "enable_isi",
        "disable_isi",
        "force_noise_resample",
        "parallel_modes",
        "ablation_parallel",
        "logdir",
        "no_log",
        "fsync_logs",
        "transcript_dir",
        "no_transcript",
        "merge_ablation_csvs",
        "merge_data_dir",
        "merge_stages",
    ):
        assert hidden_dest not in options


@pytest.mark.parametrize(
    ("parser_key", "tokens", "message"),
    (
        ("stage8", ("--target-ser", "nan"), "finite"),
        ("stage8", ("--target-ser=nan",), "finite"),
        ("stage8", ("--target-ser", "0"), "greater than 0"),
        ("stage8", ("--target-ser=0",), "greater than 0"),
        ("stage8", ("--target-ser", "1"), "less than 1"),
        ("stage8", ("--target-ser=1",), "less than 1"),
        ("stage8", ("--target-ser", "1.2"), "less than 1"),
        ("stage8", ("--target-ser=1.2",), "less than 1"),
        ("stage8", ("--seed-workers", "-1"), "at least 0"),
        ("stage8", ("--seed-workers=-1",), "at least 0"),
        ("core", ("--ser-target", "0"), "greater than 0"),
        ("core", ("--ser-target=0",), "greater than 0"),
        ("core", ("--ser-target", "1"), "less than 1"),
        ("core", ("--ser-target=1",), "less than 1"),
        ("core", ("--lod-screen-delta", "0"), "greater than 0"),
        ("core", ("--lod-screen-delta=0",), "greater than 0"),
        ("core", ("--lod-screen-delta", "1"), "less than 1"),
        ("core", ("--lod-screen-delta=1",), "less than 1"),
        ("core", ("--max-workers", "0"), "greater than 0"),
        ("core", ("--max-workers=0",), "greater than 0"),
        ("core", ("--decision-window-frac", "0"), "at least 0.1"),
        ("core", ("--decision-window-frac", "0.05"), "at least 0.1"),
        ("core", ("--decision-window-frac", "1.2"), "at most 1"),
        ("core", ("--guard-factor", "-1"), "greater than -1"),
        ("stage10", ("--samples", "0"), "greater than 0"),
    ),
)
def test_advanced_control_numeric_validation_rejects_unsafe_scientific_values(
    parser_key: str,
    tokens: tuple[str, ...],
    message: str,
) -> None:
    parser = load_parser(parser_key)

    assert parser is not None
    with pytest.raises(ValueError, match=message):
        validate_parser_tokens(parser, tokens, scope_label=parser_key)


@pytest.mark.parametrize(
    ("parser_key", "tokens"),
    (
        ("stage8", ("--target-ser", "0.01", "--seed-workers", "0")),
        ("stage8", ("--target-ser=0.01", "--seed-workers=0")),
        ("core", ("--target-ci", "0", "--guard-factor", "0.15", "--watchdog-secs", "0")),
        ("core", ("--target-ci=0", "--guard-factor=0.15", "--watchdog-secs=0")),
        ("core", ("--target-ci", "1", "--ctrl-rho-min-abs", "0")),
        ("core", ("--target-ci=1", "--ctrl-rho-min-abs=1")),
        ("core", ("--decision-window-frac", "1.0")),
        ("stage10", ("--samples", "16", "--mc", "32", "--target-ser", "0.05")),
        ("stage10", ("--samples=16", "--mc=32", "--target-ser=0.05")),
    ),
)
def test_advanced_control_numeric_validation_accepts_physical_boundary_values(
    parser_key: str,
    tokens: tuple[str, ...],
) -> None:
    parser = load_parser(parser_key)

    assert parser is not None
    validate_parser_tokens(parser, tokens, scope_label=parser_key)


def test_lone_no_prefixed_store_true_flags_are_positive_actions() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-log", action="store_true", default=False)

    option = _group_parser_actions(parser)[0]

    assert option.positive_flags == ("--no-log",)
    assert option.negative_flags == ()


def test_bool_control_without_negative_flag_does_not_offer_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", action="store_true", default=False)
    option = _group_parser_actions(parser)[0]
    seen: dict[str, tuple[str, ...]] = {}

    def fake_selectbox(label, options, key, help=None):
        seen["options"] = tuple(options)
        return "Default"

    monkeypatch.setattr(argparse_ui, "st", SimpleNamespace(selectbox=fake_selectbox))

    _render_option(option, key_prefix="advanced", tokens=[], raw_summary=[])

    assert seen["options"] == ("Default", "Enable")


def test_bool_control_with_negative_flag_emits_disable_token(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-ts-exceed", dest="allow_ts_exceed", action="store_true", default=None)
    parser.add_argument("--no-allow-ts-exceed", dest="allow_ts_exceed", action="store_false")
    option = _group_parser_actions(parser)[0]
    tokens: list[str] = []
    raw_summary: list[str] = []

    def fake_selectbox(label, options, key, help=None):
        assert tuple(options) == ("Default", "Enable", "Disable")
        return "Disable"

    monkeypatch.setattr(argparse_ui, "st", SimpleNamespace(selectbox=fake_selectbox))

    _render_option(option, key_prefix="advanced", tokens=tokens, raw_summary=raw_summary)

    assert tokens == ["--no-allow-ts-exceed"]
    assert raw_summary == ["--no-allow-ts-exceed"]


def test_anchor_distance_override_materializes_run_only_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(app, "CONFIG_OVERRIDE_DIR", tmp_path)
    payload = app.load_default_config()
    original_distance = payload["pipeline"]["distance_um"]

    path, updated = app._materialize_anchor_distance_override(None, payload, 75.5)

    assert path is not None
    assert payload["pipeline"]["distance_um"] == original_distance
    assert updated["pipeline"]["distance_um"] == 75.5
    assert updated["analysis"]["anchor_distance_um"] == 75.5
    assert updated["analysis"]["device_anchor_distance_um"] == 75.5
    assert updated["analysis"]["isi_anchor_distance_um"] == 75.5
    assert updated["analysis"]["stage09_anchor_distance_um"] == 75.5
    written = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert written["pipeline"]["distance_um"] == 75.5
    assert written["analysis"]["dashboard_anchor_distance_override_um"] == 75.5


def test_launch_parallel_modes_state_is_clamped_before_slider_render(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = SimpleNamespace(session_state={"launch_parallel_modes": 3})
    monkeypatch.setattr(app, "st", fake_st)

    app._clamp_launch_parallel_modes(2)

    assert fake_st.session_state["launch_parallel_modes"] == 2


def test_dynamic_worker_state_clamps_to_current_widget_bounds() -> None:
    session_state = {
        "launch_custom_workers": 999,
        "launch_ts_parallel": 999,
        "launch_point_workers": 999,
        "launch_adv_parallel_modes": 999,
    }

    assert app._clamp_session_int_state(session_state, "launch_custom_workers", 4, minimum=1, maximum=8) == 8
    assert app._clamp_session_int_state(session_state, "launch_ts_parallel", 1, minimum=1, maximum=8) == 8
    assert app._clamp_session_int_state(session_state, "launch_point_workers", 0, minimum=0, maximum=8) == 8
    assert app._clamp_session_int_state(session_state, "launch_adv_parallel_modes", 0, minimum=0, maximum=2) == 2


def test_reset_dashboard_form_state_clears_derived_stage_toggle_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = SimpleNamespace(
        session_state={
            "selected_stages": [],
            "stage_toggle_1": False,
            "_stage_toggle_sync_signature": ((1,), False),
            "launch_custom_workers": 99,
        }
    )
    persisted: list[dict[str, object]] = []
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_active_run_for_persistence", lambda: None)
    monkeypatch.setattr(app, "persist_dashboard_ui_state", lambda ui_state, *, active_run=None: persisted.append(dict(ui_state)))

    app._reset_dashboard_form_state()

    assert fake_st.session_state["selected_stages"] == app.DEFAULT_STAGE_IDS
    assert "stage_toggle_1" not in fake_st.session_state
    assert "_stage_toggle_sync_signature" not in fake_st.session_state
    assert persisted and persisted[-1]["selected_stages"] == app.DEFAULT_STAGE_IDS


def test_q_eff_policy_override_updates_run_only_config_without_mutating_default() -> None:
    payload = app.load_default_config()

    updated = app._apply_q_eff_policy_to_payload(payload, "lumped")

    assert payload["transduction"]["q_eff_tortuosity_policy"] == "legacy_divide_lambda"
    assert updated["transduction"]["q_eff_tortuosity_policy"] == "lumped"


def test_q_eff_policy_override_materializes_cached_config(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(app, "CONFIG_OVERRIDE_DIR", tmp_path)
    payload = app.load_default_config()

    path, updated = app._materialize_q_eff_policy_override(
        None,
        payload,
        app.Q_EFF_POLICY_LUMPED_LABEL,
    )

    assert path is not None
    written = yaml.safe_load(tmp_path.joinpath(app.Path(path).name).read_text(encoding="utf-8"))
    assert updated["transduction"]["q_eff_tortuosity_policy"] == "lumped"
    assert written["transduction"]["q_eff_tortuosity_policy"] == "lumped"


def test_channel_resolution_preview_uses_channel_specific_sites_distances_and_q_eff() -> None:
    payload = app.load_default_config()
    payload["binding"]["N_sites_da"] = 123
    payload["binding"]["N_sites_sero"] = 456
    payload["pipeline"]["channel_distances"] = {"DA": 75.0, "SERO": 95.0, "CTRL": 120.0}

    rows = {row["Channel"]: row for row in app._channel_resolution_preview(payload)}

    assert rows["DA"]["N_sites"] == 123
    assert rows["DA"]["N_sites_source"] == "binding.N_sites_da"
    assert rows["SERO"]["N_sites"] == 456
    assert rows["SERO"]["N_sites_source"] == "binding.N_sites_sero"
    assert rows["CTRL"]["N_sites"] == 0
    assert rows["CTRL"]["N_sites_source"] == "CTRL reference"
    assert rows["DA"]["distance_um"] == 75.0
    assert rows["SERO"]["distance_um"] == 95.0
    assert rows["CTRL"]["distance_um"] == 120.0
    assert rows["DA"]["q_eff_e_raw"] == pytest.approx(-0.35)
    assert rows["DA"]["q_eff_e_resolved"] == pytest.approx(-0.35 / 1.6)


def test_channel_resolution_preview_reports_explicit_ctrl_sites_and_lumped_q_eff() -> None:
    payload = app._apply_q_eff_policy_to_payload(app.load_default_config(), "lumped")
    payload["binding"]["N_sites_ctrl"] = 12

    rows = {row["Channel"]: row for row in app._channel_resolution_preview(payload)}

    assert rows["CTRL"]["N_sites"] == 12
    assert rows["CTRL"]["N_sites_source"] == "binding.N_sites_ctrl"
    assert rows["DA"]["q_eff_e_resolved"] == pytest.approx(rows["DA"]["q_eff_e_raw"])


def test_q_eff_policy_researcher_ui_text_is_decoupled_from_manuscript() -> None:
    text = " ".join(
        [
            *app.Q_EFF_POLICY_UI_OPTIONS,
            *app.Q_EFF_POLICY_DETAILS.values(),
        ]
    )

    assert "manuscript" not in text.lower()
