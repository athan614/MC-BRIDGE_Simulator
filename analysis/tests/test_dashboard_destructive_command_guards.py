"""Tests for confirmation gates around destructive dashboard actions."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
from typing import Any

import pytest

from analysis.dashboard.argparse_ui import _group_parser_actions
from analysis.dashboard.parser_registry import load_parser
from analysis.dashboard.process import LaunchSpec, build_command


def _load_app_module():
    return importlib.import_module("analysis.dashboard.app")


class _DummyContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _LaunchClickStreamlit:
    def __init__(self) -> None:
        self.session_state: dict[str, Any] = {"active_run": None}
        self.warnings: list[str] = []

    def markdown(self, *args, **kwargs) -> None:
        return None

    def caption(self, *args, **kwargs) -> None:
        return None

    def code(self, *args, **kwargs) -> None:
        return None

    def warning(self, message: str, *args, **kwargs) -> None:
        self.warnings.append(str(message))

    def columns(self, spec, *args, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_DummyContext() for _ in range(count)]

    def button(self, label: str, *args, **kwargs) -> bool:
        return label == "Launch run"

    def download_button(self, *args, **kwargs) -> None:
        return None

    def container(self, *args, **kwargs):
        return _DummyContext()


@contextmanager
def _panel_stub(*args, **kwargs):
    yield


def _confirmation_payload_for_spec(session_state: dict[str, Any], spec: LaunchSpec) -> dict[str, Any] | None:
    for key, value in session_state.items():
        if "confirm" not in str(key):
            continue
        if isinstance(value, dict) and value.get("spec") == spec:
            return value
    return None


def _render_launch_click(app, monkeypatch: pytest.MonkeyPatch, spec: LaunchSpec) -> tuple[_LaunchClickStreamlit, list[LaunchSpec]]:
    fake_st = _LaunchClickStreamlit()
    launches: list[LaunchSpec] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", _panel_stub)
    monkeypatch.setattr(app, "_active_run_is_live", lambda active_run: False)
    monkeypatch.setattr(app, "_global_active_run", lambda: None)
    monkeypatch.setattr(app, "_start_dashboard_run", lambda launch_spec, **_kwargs: launches.append(launch_spec))
    monkeypatch.setattr(app, "_render_live_telemetry", lambda active_run: None)
    monkeypatch.setattr(app, "detect_resume_candidate_paths", lambda launch_spec: [])

    app._render_run_panel(spec, None)

    return fake_st, launches


def _core_structured_flag(dest: str) -> str:
    parser = load_parser("core")
    assert parser is not None
    options = {option.dest: option for option in _group_parser_actions(parser)}
    option = options[dest]
    flags = option.positive_flags or option.option_strings
    assert flags
    return flags[0]


def test_structured_core_maintenance_flags_are_confirmed_before_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    structured_flags = (
        _core_structured_flag("maintenance_only"),
        _core_structured_flag("nuke_results"),
        _core_structured_flag("yes"),
    )
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        resume=True,
        runner_extra_args=structured_flags,
    )

    command = build_command(spec)

    assert "--maintenance-only" in command
    assert "--nuke-results" in command
    assert "--yes" in command

    fake_st, launches = _render_launch_click(app, monkeypatch, spec)

    assert launches == []
    assert _confirmation_payload_for_spec(fake_st.session_state, spec) is not None


@pytest.mark.parametrize(
    "raw_flag",
    ("--nuke", "--maintenance-o", "--y", "--reset", "--merge-ablation-csvs", "--merge-data-dir", "--merge-s"),
)
@pytest.mark.parametrize(
    ("blocked_flags_name", "scope_label"),
    (
        ("RUNNER_RAW_BLOCKED_FLAGS", "Raw runner passthrough"),
        ("CORE_CHILD_RAW_BLOCKED_FLAGS", "Raw core-stage passthrough"),
    ),
)
def test_raw_passthrough_rejects_destructive_or_dashboard_owned_prefixes(
    blocked_flags_name: str,
    scope_label: str,
    raw_flag: str,
) -> None:
    app = _load_app_module()

    with pytest.raises(ValueError, match="dashboard-owned flags"):
        app._tokens_from_raw(
            raw_flag,
            blocked_flags=getattr(app, blocked_flags_name),
            scope_label=scope_label,
        )


@pytest.mark.parametrize(
    "extra_args",
    (
        ("--nuke-results",),
        ("--reset-stage", "1"),
        ("--reset-stage=1",),
        ("--clear-run-state", "all"),
        ("--clear-threshold-cache", "Hybrid"),
        ("--reset", "all"),
    ),
)
def test_exact_full_destructive_flags_are_detectable_for_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    extra_args: tuple[str, ...],
) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        resume=True,
        runner_extra_args=extra_args,
    )

    command = build_command(spec)

    assert all(token in command for token in extra_args)

    fake_st, launches = _render_launch_click(app, monkeypatch, spec)

    assert launches == []
    assert _confirmation_payload_for_spec(fake_st.session_state, spec) is not None


@pytest.mark.parametrize("extra_args", (("--maintenance-only",), ("--list-stages",), ("--yes",)))
def test_maintenance_context_flags_require_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    extra_args: tuple[str, ...],
) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        resume=True,
        runner_extra_args=extra_args,
    )

    fake_st, launches = _render_launch_click(app, monkeypatch, spec)

    assert launches == []
    payload = _confirmation_payload_for_spec(fake_st.session_state, spec)
    assert payload is not None
    assert payload["rows"][0]["Impact"] == "Changes maintenance execution or skips CLI prompts"


def test_stage10_force_passthrough_requires_destructive_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(10,),
        modes=("Hybrid",),
        ablation="both",
        resume=True,
        stage_extra_args=((10, ("--force",)),),
    )

    fake_st, launches = _render_launch_click(app, monkeypatch, spec)

    assert launches == []
    payload = _confirmation_payload_for_spec(fake_st.session_state, spec)
    assert payload is not None
    assert payload["rows"] == [
        {
            "Source": "Stage 10 child",
            "Flag": "--force",
            "Impact": "Can recompute and overwrite stage-owned outputs",
        }
    ]


def test_unscoped_force_passthrough_does_not_trigger_destructive_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(10,),
        modes=("Hybrid",),
        ablation="both",
        resume=False,
        runner_extra_args=("--force",),
    )

    fake_st, launches = _render_launch_click(app, monkeypatch, spec)

    assert launches == [spec]
    assert _confirmation_payload_for_spec(fake_st.session_state, spec) is None


def test_destructive_confirmation_delay_is_payload_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app, "MAINTENANCE_CONFIRM_DELAY_SECONDS", 3.0)
    session_state: dict[str, Any] = {}
    payload = {
        "spec": LaunchSpec(stage_ids=(10,), modes=("Hybrid",), ablation="both"),
        "rows": [{"Source": "Stage 10 child", "Flag": "--force"}],
    }

    assert app._destructive_confirmation_remaining(payload, session_state, now=10.0) == pytest.approx(3.0)
    assert app._destructive_confirmation_remaining(payload, session_state, now=11.25) == pytest.approx(1.75)
    assert app._destructive_confirmation_remaining(payload, session_state, now=13.0) == pytest.approx(0.0)

    changed_payload = {
        "spec": payload["spec"],
        "rows": [{"Source": "Runner", "Flag": "--reset"}],
    }
    assert app._destructive_confirmation_remaining(changed_payload, session_state, now=13.0) == pytest.approx(3.0)


def test_high_nm_launch_queues_safety_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(1,),
        modes=("Hybrid",),
        ablation="on",
        resume=False,
        nm_grid="2000000",
    )

    fake_st, launches = _render_launch_click(app, monkeypatch, spec)

    assert launches == []
    payload = fake_st.session_state.get("launch_safety_confirm")
    assert isinstance(payload, dict)
    assert payload["spec"] == spec


def test_release_overlap_safety_choice_enables_isi_only_for_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(1, 8),
        modes=("Hybrid",),
        ablation="on",
        enable_isi=False,
        isi_ablation=None,
        isi_parallel=True,
    )

    launch_spec, ui_state = app._apply_safety_warning_choices(
        spec,
        {"launch_enable_isi": False, "launch_isi_ablation": "both", "launch_isi_parallel": True},
        {app.RELEASE_OVERLAP_CHOICE_ID: app.RELEASE_OVERLAP_ISI_ONLY_LABEL},
    )

    command = build_command(launch_spec)
    assert launch_spec.enable_isi is True
    assert launch_spec.isi_ablation == "on"
    assert launch_spec.isi_parallel is False
    assert command[command.index("--baseline-isi") + 1] == "on"
    assert command[command.index("--isi-ablation") + 1] == "on"
    assert ui_state is not None
    assert ui_state["launch_enable_isi"] is True
    assert ui_state["launch_isi_ablation"] == "on"
    assert ui_state["launch_isi_parallel"] is False


def test_hard_safety_error_after_destructive_confirmation_returns_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _load_app_module()
    spec = LaunchSpec(
        stage_ids=(10,),
        modes=("Hybrid",),
        ablation="both",
        resume=False,
        nm_grid="1e100",
        stage_extra_args=((10, ("--force",)),),
    )
    launches: list[LaunchSpec] = []
    blocked_reports: list[object] = []

    monkeypatch.setattr(app, "_start_dashboard_run", lambda launch_spec, *, ui_state_override=None: launches.append(launch_spec))
    monkeypatch.setattr(app, "_render_launch_safety_errors", lambda report: blocked_reports.append(report))

    outcome = app._launch_or_request_review(spec, destructive_confirmed=True)

    assert outcome == "blocked"
    assert launches == []
    assert blocked_reports
